"""Solve and refine the court homography from detected lines."""

from collections.abc import Sequence

import numpy as np

from tennis_analytics.court.geometry import CourtLine
from tennis_analytics.court.homography import line_from_points
from tennis_analytics.court.lines import InfiniteLine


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
