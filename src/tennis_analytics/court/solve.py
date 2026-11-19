"""Solve and refine the court homography from detected lines.

The camera this stage targets stands behind a baseline. Seen from there, the
two side lines of the court are *not* parallel in the image: they converge
towards a vanishing point and can differ in image angle by tens of degrees.
Sorting detected lines into two families of parallel directions therefore
fails on exactly the footage this code has to handle.

What holds instead is a weaker, reliable structure:

* the lines across the court (baselines, service lines, the net) are close to
  horizontal in the image;
* the lines along the court (side lines) are not, and the outermost two of
  them on either side of the near baseline are the doubles side lines.

So a fit is built from the near baseline, the near service line and the two
doubles side lines, and it is then *checked* against markings it was not built
from: the two singles side lines and the centre service line. Those are long,
sharp, in the near half of the image, and they constrain the far end because
they run the whole length of the court. A homography that lands four lines on
white pixels but puts the singles lines in the wrong place is rejected.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, permutations

import cv2
import numpy as np
from scipy.optimize import least_squares

from tennis_analytics.court.geometry import (
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    CourtLine,
    court_markings,
    sample_segment,
)
from tennis_analytics.court.homography import (
    court_to_image,
    line_from_points,
    quadrilateral_homography,
)
from tennis_analytics.court.lines import (
    InfiniteLine,
    line_angle_from_horizontal,
    line_y_intercept,
)
from tennis_analytics.court.vanishing import line_intersection

HORIZONTAL_TOL_DEG = 8.0
SUPPORT_TOLERANCE_PX = 6.0
ASSOCIATION_TOLERANCE_PX = 5.0
MIN_NEAR_WIDTH_FRACTION = 0.20
MIN_FAR_WIDTH_FRACTION = 0.03
# Perspective must not run backwards: seen from behind a baseline, the near end
# of the court is wider than the far end. The margin is small on purpose. A
# high camera looking down a long way gives a near-orthographic view, where a
# larger margin would reject a court that is merely flat rather than mislabelled.
MIN_NEAR_TO_FAR_RATIO = 1.02
MIN_AREA_FRACTION = 0.02
EVIDENCE_SAMPLES = 40
REFINE_SAMPLES = 40

# Lines trusted enough to be part of the final least-squares fit. They are the
# full painted width of the court, so each one fixes either the width or the
# length, and none of them can be confused with a shorter interior marking.
STRONG_LINE_NAMES = (
    "baseline_near",
    "baseline_far",
    "service_near",
    "service_far",
    "sideline_left",
    "sideline_right",
)
# Markings deliberately left out of the fit and used only to test it.
EVIDENCE_NAMES = ("singles_left", "singles_right", "centre_service")

_COURT_CORNERS = np.array(
    [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ],
    dtype=float,
)


@dataclass(frozen=True, eq=False)
class FitResult:
    """A fitted court homography and the evidence behind it.

    ``support`` is the fraction of samples on the held-out markings that land
    within a few pixels of a white line. ``reproj_error_px`` is the median
    distance of those samples to the nearest white pixel.
    """

    H: np.ndarray
    reproj_error_px: float
    inlier_lines: int
    support: float


def _markings_by_name() -> dict[str, CourtLine]:
    return {line.name: line for line in court_markings()}


def homography_from_line_pairs(
    pairs: Sequence[tuple[CourtLine, InfiniteLine]],
) -> np.ndarray:
    """Return ``H`` mapping court metres to pixels from line correspondences.

    Each pair contributes ``l' ~ inv(H).T @ l``. With ``M = inv(H)`` this is a
    linear system in the nine entries of ``M``; the smallest singular vector of
    the stacked constraints is the solution.
    """
    if len(pairs) < 4:
        raise ValueError("at least four line correspondences are required")

    rows: list[np.ndarray] = []
    for court_line, image_line in pairs:
        a, b, c = line_from_points(court_line.p0, court_line.p1)
        l0, l1, l2 = image_line.normal[0], image_line.normal[1], image_line.offset

        # q = M.T @ l, expanded over m = [M00, M01, M02, M10, M11, M12, M20, M21, M22].
        q0 = np.array([a, 0.0, 0.0, b, 0.0, 0.0, c, 0.0, 0.0])
        q1 = np.array([0.0, a, 0.0, 0.0, b, 0.0, 0.0, c, 0.0])
        q2 = np.array([0.0, 0.0, a, 0.0, 0.0, b, 0.0, 0.0, c])

        rows.append(l1 * q2 - l2 * q1)
        rows.append(l2 * q0 - l0 * q2)
        rows.append(l0 * q1 - l1 * q0)

    constraints = np.vstack(rows)
    _, singular_values, vh = np.linalg.svd(constraints)
    if singular_values[-2] < 1e-9:
        raise ValueError("line correspondences do not constrain a homography")
    M = vh[-1].reshape(3, 3)
    H = np.linalg.inv(M)
    if np.isclose(H[2, 2], 0.0):
        raise ValueError("degenerate homography")
    return H / H[2, 2]


def _distance_map(mask: np.ndarray) -> np.ndarray:
    """Return, for every pixel, the distance to the nearest set pixel."""
    inverted = np.where(mask > 0, 0, 255).astype(np.uint8)
    return cv2.distanceTransform(inverted, cv2.DIST_L2, 5)


def _visible_samples(H: np.ndarray, line: CourtLine, n: int) -> np.ndarray | None:
    """Project ``line`` and return the sample points that fall inside the image."""
    try:
        points = court_to_image(H, sample_segment(line.p0, line.p1, n))
    except ValueError:
        return None
    return points


def _line_evidence(
    H: np.ndarray,
    line: CourtLine,
    distance: np.ndarray,
    tolerance_px: float,
) -> tuple[float, float, int] | None:
    """Return ``(fraction near a white pixel, median distance, samples)``."""
    height, width = distance.shape
    points = _visible_samples(H, line, EVIDENCE_SAMPLES)
    if points is None:
        return None
    inside = (
        (points[:, 0] >= 1)
        & (points[:, 0] < width - 1)
        & (points[:, 1] >= 1)
        & (points[:, 1] < height - 1)
    )
    if int(inside.sum()) < 12:
        return None
    kept = points[inside]
    values = distance[np.round(kept[:, 1]).astype(int), np.round(kept[:, 0]).astype(int)]
    return float(np.mean(values <= tolerance_px)), float(np.median(values)), int(values.size)


def _line_distance(H: np.ndarray, line: CourtLine, observed: InfiniteLine) -> float | None:
    """Return the median pixel distance between a projected marking and a line."""
    points = _visible_samples(H, line, EVIDENCE_SAMPLES)
    if points is None:
        return None
    finite = np.all(np.isfinite(points), axis=1)
    if int(finite.sum()) < 12:
        return None
    coefficients = np.array([observed.normal[0], observed.normal[1], observed.offset])
    return float(np.median(np.abs(points[finite] @ coefficients[:2] + coefficients[2])))


def _corner_order_is_valid(H: np.ndarray) -> bool:
    """Check that the court is seen from behind a baseline, not from the side.

    Four outer lines leave the court's eight symmetries indistinguishable: any
    bijection of template lines to detected lines fits with zero error. The
    convention pins it down. The near baseline is the lower one in the image,
    the left side line is the left one, and the corner order near-left,
    near-right, far-right, far-left winds the same way as it does in court
    coordinates.
    """
    near_left, near_right, far_right, far_left = court_to_image(H, _COURT_CORNERS)
    corners = [near_left, near_right, far_right, far_left]
    if not np.all(np.isfinite(corners)):
        return False
    if float(near_left[1] + near_right[1]) <= float(far_left[1] + far_right[1]):
        return False
    if float(near_left[0] + far_left[0]) >= float(near_right[0] + far_right[0]):
        return False
    area = 0.0
    for index, point in enumerate(corners):
        following = corners[(index + 1) % 4]
        area += point[0] * following[1] - following[0] * point[1]
    return area < 0.0


def _is_plausible(H: np.ndarray, image_shape: tuple[int, int]) -> bool:
    """Reject homographies whose court is not a plausible court in this image."""
    height, width = image_shape
    corners = court_to_image(H, _COURT_CORNERS)
    if not np.all(np.isfinite(corners)):
        return False
    if np.any(corners < -0.5 * max(height, width)) or np.any(corners > 1.5 * max(height, width)):
        return False
    near_width = float(np.linalg.norm(corners[1] - corners[0]))
    far_width = float(np.linalg.norm(corners[2] - corners[3]))
    if near_width < MIN_NEAR_WIDTH_FRACTION * width:
        return False
    if far_width < MIN_FAR_WIDTH_FRACTION * width:
        return False
    if near_width < MIN_NEAR_TO_FAR_RATIO * far_width:
        return False
    x = corners[:, 0]
    y = corners[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return area >= MIN_AREA_FRACTION * width * height


def _evidence(H: np.ndarray, distance: np.ndarray, tolerance_px: float) -> float | None:
    """Return the mean fraction of held-out samples that land on white pixels."""
    markings = _markings_by_name()
    fractions = []
    for name in EVIDENCE_NAMES:
        evidence = _line_evidence(H, markings[name], distance, tolerance_px)
        if evidence is not None:
            fractions.append(evidence[0])
    if not fractions:
        return None
    return float(np.mean(fractions))


def _sides(near: InfiniteLine, first: InfiniteLine, second: InfiniteLine):
    """Order two side lines as (left, right) where they cross the near baseline."""
    first_hit = line_intersection(near, first)
    second_hit = line_intersection(near, second)
    if first_hit is None or second_hit is None:
        return None
    return (first, second) if first_hit[0] < second_hit[0] else (second, first)


def _associate(H: np.ndarray, lines: Sequence[InfiniteLine]) -> list[tuple[CourtLine, InfiniteLine]]:
    """Match every marking to the closest observed line, one observed line each."""
    candidates: list[tuple[float, str, int]] = []
    for name, marking in _markings_by_name().items():
        for index, observed in enumerate(lines):
            distance = _line_distance(H, marking, observed)
            if distance is not None and distance < ASSOCIATION_TOLERANCE_PX:
                candidates.append((distance, name, index))
    candidates.sort()
    pairings: list[tuple[CourtLine, InfiniteLine]] = []
    used_names: set[str] = set()
    used_lines: set[int] = set()
    markings = _markings_by_name()
    for _, name, index in candidates:
        if name in used_names or index in used_lines:
            continue
        used_names.add(name)
        used_lines.add(index)
        pairings.append((markings[name], lines[index]))
    return pairings


def _residuals(
    H: np.ndarray,
    pairs: Sequence[tuple[CourtLine, InfiniteLine]],
    n_samples: int,
) -> np.ndarray:
    values = []
    n_points = n_samples + 1
    for court_line, observed in pairs:
        try:
            points = court_to_image(H, sample_segment(court_line.p0, court_line.p1, n_points))
        except ValueError:
            return np.full(len(pairs) * n_points, 1e4)
        coefficients = np.array([observed.normal[0], observed.normal[1], observed.offset])
        values.append(points @ coefficients[:2] + coefficients[2])
    return np.concatenate(values)


def _refine(
    H: np.ndarray,
    pairs: Sequence[tuple[CourtLine, InfiniteLine]],
    n_samples: int,
) -> np.ndarray:
    """Minimise the point-line residuals over the eight corner coordinates.

    Only the lines in ``STRONG_LINE_NAMES`` take part. Each detected line
    carries one angle and one offset error, correlated along the whole line, so
    every line counts once rather than in proportion to its length, and the
    residuals are sampled finely enough to pin both down. The loss is robust
    because a strong line can still be matched to the wrong marking: on the
    tournament footage the net's white band sits about 15 pixels from the far
    baseline, and a single such mistake must not pull a fitted court over.
    """
    strong = [(line, observed) for line, observed in pairs if line.name in STRONG_LINE_NAMES]
    if len(strong) < 4:
        return H

    def residuals(corners: np.ndarray) -> np.ndarray:
        candidate = quadrilateral_homography(_COURT_CORNERS, np.asarray(corners, dtype=float).reshape(4, 2))
        return _residuals(candidate, strong, n_samples)

    result = least_squares(
        residuals,
        court_to_image(H, _COURT_CORNERS).ravel(),
        method="trf",
        loss="soft_l1",
        f_scale=2.0,
        x_scale="jac",
        xtol=1e-12,
        ftol=1e-12,
    )
    return quadrilateral_homography(_COURT_CORNERS, result.x.reshape(4, 2))


def _summarise(
    H: np.ndarray,
    distance: np.ndarray,
    tolerance_px: float,
    inlier_lines: int,
) -> FitResult:
    markings = _markings_by_name()
    fractions = []
    distances = []
    for name in EVIDENCE_NAMES:
        evidence = _line_evidence(H, markings[name], distance, tolerance_px)
        if evidence is None:
            continue
        fractions.append(evidence[0])
        distances.append(evidence[1])
    support = float(np.mean(fractions)) if fractions else 0.0
    reproj = float(np.median(distances)) if distances else float("inf")
    return FitResult(H, reproj, inlier_lines, support)


def fit_court(
    lines: Sequence[InfiniteLine],
    mask: np.ndarray,
    *,
    n_samples: int = REFINE_SAMPLES,
    tolerance_px: float = SUPPORT_TOLERANCE_PX,
) -> FitResult | None:
    """Fit the court template to detected lines, or return ``None``.

    ``None`` means the lines do not locate a court that the image can confirm:
    too few lines, every candidate assignment degenerate, or no candidate puts
    the held-out markings on white pixels.
    """
    if not lines or mask is None or not np.any(mask):
        return None

    horizontal = [line for line in lines if line_angle_from_horizontal(line) <= HORIZONTAL_TOL_DEG]
    slanted = [line for line in lines if line_angle_from_horizontal(line) > HORIZONTAL_TOL_DEG]
    if len(horizontal) < 2 or len(slanted) < 2:
        return None

    distance = _distance_map(mask)
    markings = _markings_by_name()

    best: tuple[float, np.ndarray, list[tuple[CourtLine, InfiniteLine]]] | None = None
    for near, second in permutations(horizontal, 2):
        if line_y_intercept(near) <= line_y_intercept(second):
            continue
        for first, other in combinations(slanted, 2):
            sides = _sides(near, first, other)
            if sides is None:
                continue
            seed = [
                (markings["baseline_near"], near),
                (markings["service_near"], second),
                (markings["sideline_left"], sides[0]),
                (markings["sideline_right"], sides[1]),
            ]
            try:
                H = homography_from_line_pairs(seed)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if not _corner_order_is_valid(H) or not _is_plausible(H, mask.shape):
                continue
            score = _evidence(H, distance, tolerance_px)
            if score is None:
                continue
            if best is None or score > best[0]:
                best = (score, H, seed)
    if best is None:
        return None

    _, H, seed = best
    strong = [pair for pair in _associate(H, lines) if pair[0].name in STRONG_LINE_NAMES]
    if len(strong) > len(seed):
        H = _refine(H, strong, n_samples)
    return _summarise(H, distance, tolerance_px, max(len(strong), len(seed)))
