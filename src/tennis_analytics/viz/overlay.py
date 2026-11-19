"""Draw the calibrated court over a frame."""

import cv2
import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.geometry import HALF_LENGTH_M, HALF_WIDTH_M, court_template
from tennis_analytics.court.homography import court_to_image

_CORNERS_M = np.array(
    [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ],
    dtype=float,
)


def draw_court_overlay(frame: np.ndarray, cal: Calibration) -> np.ndarray:
    """Return a copy of ``frame`` with the projected court drawn on it."""
    out = frame.copy()
    for line in court_template():
        ends = court_to_image(cal.H, np.array([line.p0, line.p1], dtype=float))
        cv2.line(
            out,
            tuple(np.round(ends[0]).astype(int)),
            tuple(np.round(ends[1]).astype(int)),
            (0, 0, 255),
            2,
        )
    for corner in court_to_image(cal.H, _CORNERS_M):
        cv2.circle(out, tuple(np.round(corner).astype(int)), 5, (0, 255, 0), -1)
    return out
