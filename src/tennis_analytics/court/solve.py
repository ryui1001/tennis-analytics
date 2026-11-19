"""Solve and refine the court homography from detected lines."""

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from tennis_analytics.court.geometry import (
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    CourtLine,
    court_template,
    sample_segment,
)
from tennis_analytics.court.homography import court_to_image, line_from_points
from tennis_analytics.court.lines import InfiniteLine
from tennis_analytics.court.vanishing import split_directions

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
    """A fitted court homography and the evidence behind it."""

    H: np.ndarray
    reproj_error_px: float
    inlier_lines: int



def _court_line_coefficients(line: CourtLine) -> np.ndarray:
    return line_from_points(line.p0, line.p1)


def _image_line_coefficients(line: InfiniteLine) -> np.ndarray:
    return np.array([line.normal[0], line.normal[1], line.offset], dtype=float)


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
        a, b, c = _court_line_coefficients(court_line)
        l0, l1, l2 = _image_line_coefficients(image_line)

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


def _two_per_family(family: list[InfiniteLine]) -> list[tuple[InfiniteLine, InfiniteLine]]:
    ranked = sorted(family, key=lambda line: line.weight, reverse=True)[:2]
    return [(ranked[0], ranked[1]), (ranked[1], ranked[0])]


def _is_upright(H: np.ndarray) -> bool:
    """Check the camera-behind-a-baseline convention.

    The four outer lines alone leave the court's eight symmetries
    indistinguishable: any bijection between template lines and detected lines
    yields a homography with zero reprojection error. The convention pins it
    down — the near baseline is the lower one in the image (larger ``v``), the
    left sideline is the left one (smaller ``u``), and the corner order
    near-left, near-right, far-right, far-left runs counter-clockwise on screen.

    A camera that does not stand behind a baseline, such as a pure side view,
    fails this check and the caller reports ``failed`` rather than a mislabelled
    court.
    """
    near_left, near_right, far_right, far_left = court_to_image(H, _COURT_CORNERS)
    near_v = float(near_left[1] + near_right[1]) / 2.0
    far_v = float(far_left[1] + far_right[1]) / 2.0
    left_u = float(near_left[0] + far_left[0]) / 2.0
    right_u = float(near_right[0] + far_right[0]) / 2.0

    def horizontal(a: np.ndarray, b: np.ndarray) -> bool:
        return abs(float(b[1] - a[1])) < abs(float(b[0] - a[0]))

    def vertical(a: np.ndarray, b: np.ndarray) -> bool:
        return abs(float(b[1] - a[1])) > abs(float(b[0] - a[0]))

    corners = [near_left, near_right, far_right, far_left]
    area = 0.0
    for index, point in enumerate(corners):
        following = corners[(index + 1) % 4]
        area += point[0] * following[1] - following[0] * point[1]
    return (
        area < 0.0
        and near_v > far_v
        and left_u < right_u
        and horizontal(near_left, near_right)
        and horizontal(far_left, far_right)
        and vertical(near_left, far_left)
        and vertical(near_right, far_right)
    )


def _residual_vector(
    H: np.ndarray,
    pairs: Sequence[tuple[CourtLine, InfiniteLine]],
    n_samples: int,
) -> np.ndarray:
    residuals = []
    for court_line, detected in pairs:
        points_m = sample_segment(court_line.p0, court_line.p1, n_samples)
        points_px = court_to_image(H, points_m)
        coefficients = np.array([detected.normal[0], detected.normal[1], detected.offset])
        residuals.append(points_px @ coefficients[:2] + coefficients[2])
    return np.concatenate(residuals)


def _candidate_pairs(
    family_a: list[InfiniteLine], family_b: list[InfiniteLine]
) -> list[list[tuple[CourtLine, InfiniteLine]]]:
    template = {line.name: line for line in court_template()}
    candidates = []
    for baselines, sidelines in ((family_a, family_b), (family_b, family_a)):
        for near, far in _two_per_family(baselines):
            for left, right in _two_per_family(sidelines):
                candidates.append(
                    [
                        (template["baseline_near"], near),
                        (template["baseline_far"], far),
                        (template["sideline_left"], left),
                        (template["sideline_right"], right),
                    ]
                )
    return candidates


def _refine(
    H: np.ndarray,
    pairs: Sequence[tuple[CourtLine, InfiniteLine]],
    n_samples: int,
) -> np.ndarray:
    initial = court_to_image(H, _COURT_CORNERS).ravel()
    court_corners = _COURT_CORNERS.astype(np.float32)

    def residuals(corners: np.ndarray) -> np.ndarray:
        image_corners = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        candidate = cv2.getPerspectiveTransform(court_corners, image_corners)
        return _residual_vector(candidate, pairs, n_samples)

    result = least_squares(residuals, initial, method="lm", xtol=1e-12, ftol=1e-12)
    image_corners = result.x.reshape(4, 2).astype(np.float32)
    refined = cv2.getPerspectiveTransform(court_corners, image_corners)
    return refined / refined[2, 2]


def fit_court(
    lines: Sequence[InfiniteLine],
    *,
    n_samples: int = 20,
) -> FitResult | None:
    """Fit the court template to detected lines, or return ``None``.

    ``None`` means the lines cannot fix a homography: fewer than two lines per
    direction, or every candidate assignment degenerate.
    """
    family_a, family_b = split_directions(list(lines))
    if len(family_a) < 2 or len(family_b) < 2:
        return None

    best: tuple[float, np.ndarray, list[tuple[CourtLine, InfiniteLine]]] | None = None
    for pairs in _candidate_pairs(family_a, family_b):
        try:
            H = homography_from_line_pairs(pairs)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if not _is_upright(H):
            continue
        residuals = _residual_vector(H, pairs, n_samples)
        score = float(np.sum(residuals**2))
        if not np.isfinite(score):
            continue
        if best is None or score < best[0]:
            best = (score, H, pairs)
    if best is None:
        return None

    _, H, pairs = best
    H = _refine(H, pairs, n_samples)
    residuals = _residual_vector(H, pairs, n_samples)
    return FitResult(H, float(np.median(np.abs(residuals))), len(pairs))
