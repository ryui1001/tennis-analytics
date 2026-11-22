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

A fit is seeded from a pair of horizontal lines and a pair of slanted ones.
The two horizontals seen in the image cannot be trusted to be the near
baseline and the near service line - a service line may be hidden, and the
net's white band looks like any other cross line - so every pair is tried
against several template assignments. Each candidate is then *checked*
against all nine painted markings, not only the four lines it was built
from: a homography that lands four lines on white pixels but puts the
singles lines or the far markings in the wrong place is rejected, and a
court that matches three or four horizontal markings always outscores a
shortened one. The winning fit is refined against every marking it can
associate with - outer lines, singles lines and the centre service line
together - jointly with one radial distortion coefficient ``k1``, and
the 14 court intersections are projected and labelled visible, occluded or
out of frame.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tennis_analytics.court import batched
from tennis_analytics.court.geometry import (
    MARKING_SAMPLES,
    MIN_SAMPLES_INSIDE,
    CourtLine,
    court_keypoints,
    court_markings,
)
from tennis_analytics.court.homography import court_to_image
from tennis_analytics.court.lines import InfiniteLine, line_angle_from_horizontal

# The solver's public face is this module. The candidate search, the
# refinement and the scalar measuring parts live in ``solve_candidates``,
# ``solve_refine`` and ``solve_measure``; the names below stay importable
# from ``solve`` so callers of the public face never see the split.
from tennis_analytics.court.solve_candidates import (
    EVIDENCE_NAMES,
    MAX_CANDIDATE_LINES_PER_FAMILY,
    SUPPORTED_LINE_SUPPORT,
    _build_candidates,
    _candidate_constraints,
    _select_best_candidate,
    homography_from_line_pairs,  # noqa: F401  re-export: solve is the solver's public face
)
from tennis_analytics.court.solve_measure import _distance_map, _visible_samples
from tennis_analytics.court.solve_refine import (
    ASSOCIATION_TOLERANCE_PX,
    FIT_LINE_NAMES,  # noqa: F401  re-export: solve is the solver's public face
    REFINE_SAMPLES,
    STRONG_LINE_NAMES,
    SUPPORT_TOLERANCE_PX,
    _associate,
    _refine,
)

HORIZONTAL_TOL_DEG = 8.0
EVIDENCE_SAMPLES = MARKING_SAMPLES
KEYPOINT_PROBE_RADIUS_PX = 6.0


@dataclass(frozen=True)
class Keypoint:
    """One court intersection projected into the image, with its visibility."""

    name: str
    court_xy_m: tuple[float, float]
    image_xy_px: tuple[float, float]
    status: str  # "visible" | "occluded" | "out_of_frame"


@dataclass(frozen=True, eq=False)
class FitResult:
    """A fitted court homography and the evidence behind it.

    ``support`` is the fraction of samples on the held-out markings that land
    within a few pixels of a white line. ``reproj_error_px`` is the median
    distance of those samples to the nearest white pixel. ``inlier_lines`` is
    how many of the nine markings the fit puts on white pixels. ``H`` maps
    court metres to ideal (undistorted) pixels; ``k1`` is the radial
    distortion that carries them onto the real image.
    """

    H: np.ndarray
    reproj_error_px: float
    inlier_lines: int
    support: float
    k1: float = 0.0
    keypoints: tuple[Keypoint, ...] = ()


def _line_evidence(
    H: np.ndarray,
    line: CourtLine,
    distance: np.ndarray,
    tolerance_px: float,
    *,
    k1: float = 0.0,
) -> tuple[float, float, int] | None:
    """Return ``(fraction near a white pixel, median distance, samples)``."""
    height, width = distance.shape
    points = _visible_samples(H, line, EVIDENCE_SAMPLES, k1=k1, image_shape=(height, width))
    if points is None:
        return None
    inside = (
        (points[:, 0] >= 1)
        & (points[:, 0] < width - 1)
        & (points[:, 1] >= 1)
        & (points[:, 1] < height - 1)
    )
    if int(inside.sum()) < MIN_SAMPLES_INSIDE:
        return None
    kept = points[inside]
    values = distance[np.round(kept[:, 1]).astype(int), np.round(kept[:, 0]).astype(int)]
    return float(np.mean(values <= tolerance_px)), float(np.median(values)), int(values.size)


def extract_keypoints(H: np.ndarray, mask: np.ndarray, *, k1: float = 0.0) -> tuple[Keypoint, ...]:
    """Project the 14 court intersections through ``(H, k1)`` and label each one.

    ``out_of_frame`` means the intersection lands outside the image, ``occluded``
    that it lands inside but no white line pixel is within the probe radius -
    the signature of a player or a shadow covering the line - and ``visible``
    that a painted line really passes under it.
    """
    height, width = mask.shape[:2]
    scale = max(1.0, width / 1920.0)
    radius = max(1, round(KEYPOINT_PROBE_RADIUS_PX * scale))
    keypoints: list[Keypoint] = []
    for template in court_keypoints():
        court_xy_m = (float(template.xy_m[0]), float(template.xy_m[1]))
        try:
            point = court_to_image(
                H, np.array([court_xy_m], dtype=float), k1=k1, image_shape=(height, width)
            )
        except ValueError:
            point = np.array([[np.nan, np.nan]])
        u, v = float(point[0, 0]), float(point[0, 1])
        if not np.isfinite(point[0]).all() or not (0.0 <= u < width) or not (0.0 <= v < height):
            status = "out_of_frame"
        elif _probe_has_white(mask, u, v, radius):
            status = "visible"
        else:
            status = "occluded"
        keypoints.append(Keypoint(template.name, court_xy_m, (u, v), status))
    return tuple(keypoints)


def _probe_has_white(mask: np.ndarray, u: float, v: float, radius: int) -> bool:
    """Return whether any white pixel lies within ``radius`` of ``(u, v)``."""
    height, width = mask.shape[:2]
    u0 = max(0, int(np.floor(u)) - radius)
    u1 = min(width, int(np.ceil(u)) + radius + 1)
    v0 = max(0, int(np.floor(v)) - radius)
    v1 = min(height, int(np.ceil(v)) + radius + 1)
    window = mask[v0:v1, u0:u1]
    ys, xs = np.mgrid[v0:v1, u0:u1]
    within = (xs - u) ** 2 + (ys - v) ** 2 <= float(radius * radius)
    return bool(np.any((window > 0) & within))


def _summarise(
    H: np.ndarray,
    distance: np.ndarray,
    tolerance_px: float,
    *,
    inlier_floor: int = 0,
    k1: float = 0.0,
    keypoints: tuple[Keypoint, ...] = (),
) -> FitResult:
    """Measure the finished fit: held-out support, per-marking inliers, keypoints."""
    fractions = []
    distances = []
    inlier_lines = 0
    for marking in court_markings():
        evidence = _line_evidence(H, marking, distance, tolerance_px, k1=k1)
        if evidence is None:
            continue
        if evidence[0] >= SUPPORTED_LINE_SUPPORT:
            inlier_lines += 1
        if marking.name in EVIDENCE_NAMES:
            fractions.append(evidence[0])
            distances.append(evidence[1])
    support = float(np.mean(fractions)) if fractions else 0.0
    reproj = float(np.median(distances)) if distances else float("inf")
    return FitResult(H, reproj, max(inlier_lines, inlier_floor), support, k1=k1, keypoints=keypoints)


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

    Pixel tolerances scale with the frame width against a 1920px reference, so
    the same thresholds mean the same thing at 1080p and at 4K.
    """
    if not lines or mask is None or not np.any(mask):
        return None

    families = _split_line_families(lines)
    if families is None:
        return None
    horizontal, slanted = families

    scale = max(1.0, mask.shape[1] / 1920.0)
    tol_px = tolerance_px * scale
    distance = _distance_map(mask)
    seeded = _search_seed(horizontal, slanted, distance, mask.shape, tol_px)
    if seeded is None:
        return None
    H, seed, supported_horizontals = seeded

    associated = _associate(H, lines, ASSOCIATION_TOLERANCE_PX * scale)
    strong = [pair for pair in associated if pair[0].name in STRONG_LINE_NAMES]
    k1 = 0.0
    if len(strong) > len(seed):
        H, k1 = _refine(H, associated, distance, n_samples)
    # The inlier floor is the fit's consensus set, RANSAC-style: the seed
    # lines are detected white that the homography explains by construction,
    # so they count even where segment sampling underreports them; a
    # refinement may only raise the floor to the full associated set.
    inlier_floor = max(len(seed), supported_horizontals)
    if len(strong) > len(seed):
        inlier_floor = max(inlier_floor, len(associated))
    keypoints = extract_keypoints(H, mask, k1=k1)
    return _summarise(H, distance, tol_px, inlier_floor=inlier_floor, k1=k1, keypoints=keypoints)


def _split_line_families(
    lines: Sequence[InfiniteLine],
) -> tuple[list[InfiniteLine], list[InfiniteLine]] | None:
    """Split into (horizontal, slanted) and keep only the fittest pool of each.

    ``None`` when either family cannot even seed one candidate. Only the
    heaviest lines enter the candidate pool, so the search stays fast on
    frames crowded with bright edges.
    """
    horizontal = [line for line in lines if line_angle_from_horizontal(line) <= HORIZONTAL_TOL_DEG]
    slanted = [line for line in lines if line_angle_from_horizontal(line) > HORIZONTAL_TOL_DEG]
    if len(horizontal) < 2 or len(slanted) < 2:
        return None
    horizontal = sorted(horizontal, key=lambda line: line.weight, reverse=True)[:MAX_CANDIDATE_LINES_PER_FAMILY]
    slanted = sorted(slanted, key=lambda line: line.weight, reverse=True)[:MAX_CANDIDATE_LINES_PER_FAMILY]
    return horizontal, slanted


def _search_seed(
    horizontal: Sequence[InfiniteLine],
    slanted: Sequence[InfiniteLine],
    distance: np.ndarray,
    image_shape: tuple[int, int],
    tol_px: float,
) -> tuple[np.ndarray, list[tuple[CourtLine, InfiniteLine]], int] | None:
    """Build, solve and score the candidate batch; return the winner's seed.

    ``seed`` pairs the four template markings of the winning assignment with
    the four detected lines it was fitted from; the caller weighs the
    refinement's consensus against its size. The third value is how many
    horizontal markings the winner puts on white pixels. ``None`` means no
    candidate survived the evidence gates.
    """
    template = court_markings()
    marking_index = {line.name: index for index, line in enumerate(template)}
    descriptors, name_indices, coefficients = _build_candidates(
        horizontal, slanted, marking_index
    )
    if not len(descriptors):
        return None

    H_batch, valid = batched.homographies_from_constraints(
        _candidate_constraints(name_indices, coefficients)
    )
    valid &= batched.corners_in_valid_order(H_batch)
    valid &= batched.plausible_courts(H_batch, image_shape)
    best_index, supported_horizontals = _select_best_candidate(
        H_batch, valid, distance, tol_px, marking_index
    )
    if best_index is None:
        return None

    near_i, upper_i, left_i, right_i = descriptors[best_index]
    seed = [
        (template[name_indices[best_index, 0]], horizontal[near_i]),
        (template[name_indices[best_index, 1]], horizontal[upper_i]),
        (template[name_indices[best_index, 2]], slanted[left_i]),
        (template[name_indices[best_index, 3]], slanted[right_i]),
    ]
    return H_batch[best_index], seed, supported_horizontals
