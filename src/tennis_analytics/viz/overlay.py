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
# A ``low`` fit is not trustworthy, and reviewing evidence PNGs by eye must
# not require opening the JSON to know that: every line goes orange and a
# label names the state, so a low overlay can never pass for a high one.
_COLOUR_LOW = (0, 165, 255)
_LOW_LABEL = "LOW CONFIDENCE"
_LOW_LABEL_ORIGIN = (10, 32)
_LOW_LABEL_SCALE = 1.0
# Straight in court metres, each marking becomes a polyline so the radial
# distortion bends it the way the real painted line appears in the frame.
_SAMPLES_PER_MARKING = 25
_KEYPOINT_RADIUS_PX = 5


def _draw_marking(
    out: np.ndarray,
    cal: Calibration,
    line,
    image_shape: tuple[int, int],
    *,
    confidence: str,
) -> None:
    points = court_to_image(
        cal.H,
        sample_segment(line.p0, line.p1, _SAMPLES_PER_MARKING),
        k1=cal.k1,
        image_shape=image_shape,
    )
    if not np.isfinite(points).all():
        return
    if confidence == "low":
        colour = _COLOUR_LOW
    else:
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
    painted pixels. A ``low`` confidence fit is painted entirely in orange and
    stamped ``LOW CONFIDENCE`` instead, so it cannot be mistaken for a
    trustworthy one when the evidence PNGs are reviewed (C3). The court
    keypoints follow: ``visible`` as filled green circles, ``occluded`` as
    hollow yellow ones, ``out_of_frame`` not at all. A calibration that never
    happened draws nothing.
    """
    out = frame.copy()
    if cal.confidence == "failed":
        return out

    image_shape = (int(frame.shape[0]), int(frame.shape[1]))
    for line in court_markings():
        _draw_marking(out, cal, line, image_shape, confidence=cal.confidence)

    if cal.confidence == "low":
        cv2.putText(
            out,
            _LOW_LABEL,
            _LOW_LABEL_ORIGIN,
            cv2.FONT_HERSHEY_SIMPLEX,
            _LOW_LABEL_SCALE,
            _COLOUR_LOW,
            2,
        )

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
