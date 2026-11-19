"""Draw the calibrated court over a frame."""

import cv2
import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.geometry import (
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    court_markings,
    court_template,
    sample_segment,
)
from tennis_analytics.court.homography import court_to_image
from tennis_analytics.court.solve import Keypoint

_CORNERS_M = np.array(
    [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ],
    dtype=float,
)

_OUTER_MARKING_NAMES = frozenset(line.name for line in court_template())
_COLOUR_OUTER = (0, 0, 255)
_COLOUR_INNER = (0, 220, 255)
_COLOUR_VISIBLE = (0, 255, 0)
_COLOUR_OCCLUDED = (0, 215, 255)
# Straight in court metres, each marking becomes a polyline so the radial
# distortion bends it the way the real painted line appears in the frame.
_SAMPLES_PER_MARKING = 25
_KEYPOINT_RADIUS_PX = 5


def _draw_marking(out: np.ndarray, cal: Calibration, line, image_shape: tuple[int, int]) -> None:
    points = court_to_image(
        cal.H,
        sample_segment(line.p0, line.p1, _SAMPLES_PER_MARKING),
        k1=cal.k1,
        image_shape=image_shape,
    )
    if not np.isfinite(points).all():
        return
    colour = _COLOUR_OUTER if line.name in _OUTER_MARKING_NAMES else _COLOUR_INNER
    cv2.polylines(out, [np.round(points).astype(np.int32)], False, colour, 2)


def _draw_keypoint(out: np.ndarray, keypoint: Keypoint) -> None:
    if keypoint.status == "out_of_frame":
        return
    u, v = keypoint.image_xy_px
    if not np.isfinite((u, v)).all():
        return
    centre = (round(float(u)), round(float(v)))
    if keypoint.status == "occluded":
        cv2.circle(out, centre, _KEYPOINT_RADIUS_PX, _COLOUR_OCCLUDED, 2)
    else:
        cv2.circle(out, centre, _KEYPOINT_RADIUS_PX, _COLOUR_VISIBLE, -1)


def draw_court_overlay(frame: np.ndarray, cal: Calibration) -> np.ndarray:
    """Return a copy of ``frame`` with the projected court drawn on it.

    The four outer lines go in red and the five interior markings in yellow,
    sampled finely enough that the ``k1`` distortion bends them onto the real
    painted pixels. The court keypoints follow: ``visible`` as filled green
    circles, ``occluded`` as hollow yellow ones, ``out_of_frame`` not at all.
    A calibration that never happened draws nothing.
    """
    out = frame.copy()
    if cal.confidence == "failed":
        return out

    image_shape = (int(frame.shape[0]), int(frame.shape[1]))
    for line in court_markings():
        _draw_marking(out, cal, line, image_shape)

    if cal.keypoints:
        for keypoint in cal.keypoints:
            _draw_keypoint(out, keypoint)
    else:
        # Calibrations saved before the keypoints field still show their corners.
        corners = court_to_image(
            cal.H, _CORNERS_M, k1=cal.k1, image_shape=image_shape
        )
        for corner in corners:
            if not np.isfinite(corner).all():
                continue
            centre = (round(float(corner[0])), round(float(corner[1])))
            cv2.circle(out, centre, _KEYPOINT_RADIUS_PX, _COLOUR_VISIBLE, -1)
    return out
