"""Scalar measuring parts shared by the solve modules.

Leaf of the solve package: these helpers import nothing from ``solve``,
``solve_candidates``, ``solve_refine`` or ``batched``, so both the public
face and the refinement pipeline can share them without a cycle. They are
the reference measurements: the white-pixel distance map, the visible
samples of a projected marking, and the median distance between a marking
and a detected line.
"""

import cv2
import numpy as np

from tennis_analytics.court.geometry import (
    MARKING_SAMPLES,
    MIN_SAMPLES_INSIDE,
    CourtLine,
    sample_segment,
)
from tennis_analytics.court.homography import court_to_image
from tennis_analytics.court.lines import InfiniteLine


def _distance_map(mask: np.ndarray) -> np.ndarray:
    """Return, for every pixel, the distance to the nearest set pixel."""
    inverted = np.where(mask > 0, 0, 255).astype(np.uint8)
    return cv2.distanceTransform(inverted, cv2.DIST_L2, 5)


def _visible_samples(
    H: np.ndarray,
    line: CourtLine,
    n: int,
    *,
    k1: float = 0.0,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray | None:
    """Project ``line`` and return its sample points, or ``None`` at the horizon."""
    try:
        points = court_to_image(H, sample_segment(line.p0, line.p1, n), k1=k1, image_shape=image_shape)
    except ValueError:
        return None
    return points


def _line_distance(H: np.ndarray, line: CourtLine, observed: InfiniteLine) -> float | None:
    """Return the median pixel distance between a projected marking and a line."""
    points = _visible_samples(H, line, MARKING_SAMPLES)
    if points is None:
        return None
    finite = np.all(np.isfinite(points), axis=1)
    if int(finite.sum()) < MIN_SAMPLES_INSIDE:
        return None
    coefficients = np.array([observed.normal[0], observed.normal[1], observed.offset])
    return float(np.median(np.abs(points[finite] @ coefficients[:2] + coefficients[2])))
