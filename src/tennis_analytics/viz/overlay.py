"""Draw the calibrated court and detected people over a frame."""

import cv2
import numpy as np

from tennis_analytics.court.calibration import CONFIDENCE_FAILED, CONFIDENCE_LOW, Calibration
from tennis_analytics.court.geometry import (
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    court_markings,
    court_template,
    sample_segment,
)
from tennis_analytics.court.project import to_image_pixels
from tennis_analytics.court.solve import Keypoint
from tennis_analytics.detect.base import PersonObservation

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
    points = to_image_pixels(
        cal,
        sample_segment(line.p0, line.p1, _SAMPLES_PER_MARKING),
        image_shape=image_shape,
    )
    if not np.isfinite(points).all():
        return
    if confidence == CONFIDENCE_LOW:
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
    if cal.confidence == CONFIDENCE_FAILED:
        return out

    image_shape = (int(frame.shape[0]), int(frame.shape[1]))
    for line in court_markings():
        _draw_marking(out, cal, line, image_shape, confidence=cal.confidence)

    if cal.confidence == CONFIDENCE_LOW:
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
        corners = to_image_pixels(cal, _CORNERS_M, image_shape=image_shape)
        for corner in corners:
            if not np.isfinite(corner).all():
                continue
            centre = (round(float(corner[0])), round(float(corner[1])))
            cv2.circle(out, centre, _KEYPOINT_RADIUS_PX, _COLOUR_VISIBLE, -1)
    return out


PLAYER_COLOURS = [
    (80, 220, 255),
    (255, 160, 80),
    (80, 255, 120),
    (230, 80, 230),
    (60, 220, 250),
    (250, 220, 90),
]
"""Per-player box colours, cycled in draw order — the S2 showcase palette.

Both evidence renderers (acceptance CLI and showcase) paint players from this
one list so a frame from either reads identically; the court background is
too busy for a single uniform player colour.
"""


_COCO_SKELETON = (
    ("nose", "left_eye"),
    ("left_eye", "left_ear"),
    ("nose", "right_eye"),
    ("right_eye", "right_ear"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)
_POSE_LINE_PX = 2
_POSE_KEYPOINT_RADIUS_PX = 3
_POSE_KEYPOINT_CONF_MIN = 0.3


def draw_pose(out: np.ndarray, obs: PersonObservation, colour: tuple[int, int, int]) -> None:
    """Draw one detection's COCO skeleton and keypoints in ``colour``.

    Keypoints under the confidence gate stay invisible: a limb the model is
    not sure about must not look like a measurement. Same rendering the S2
    showcase established, so acceptance PNGs and showcase sheets read alike.
    """
    for key_a, key_b in _COCO_SKELETON:
        if (
            key_a in obs.key_px
            and key_b in obs.key_px
            and obs.key_conf.get(key_a, 0.0) >= _POSE_KEYPOINT_CONF_MIN
            and obs.key_conf.get(key_b, 0.0) >= _POSE_KEYPOINT_CONF_MIN
        ):
            pa = (round(float(obs.key_px[key_a][0])), round(float(obs.key_px[key_a][1])))
            pb = (round(float(obs.key_px[key_b][0])), round(float(obs.key_px[key_b][1])))
            cv2.line(out, pa, pb, colour, _POSE_LINE_PX, cv2.LINE_AA)

    for name, (u, v) in obs.key_px.items():
        if obs.key_conf.get(name, 0.0) < _POSE_KEYPOINT_CONF_MIN:
            continue
        cv2.circle(out, (round(float(u)), round(float(v))), _POSE_KEYPOINT_RADIUS_PX, colour, -1)


def draw_text(
    out: np.ndarray, label: str, org: tuple[int, int], scale: float, colour: tuple[int, int, int]
) -> None:
    """Draw readable text on arbitrary footage: black outline, then colour."""
    cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, label, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)
