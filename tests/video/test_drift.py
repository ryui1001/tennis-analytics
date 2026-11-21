"""Tests for anchor-based sub-pixel camera drift estimation.

Frames are synthetic: fixed-seed noise blurred just enough for the corner
detector and the Lucas-Kanade pyramid to have real structure to follow.
The truth matrices are hand-built similarities, so an estimate can only
pass by actually recovering the motion it was shown.
"""

import math

import cv2
import numpy as np
import pytest

from tennis_analytics.video.drift import estimate_drift


def _noise(size: tuple[int, int], seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size, dtype=np.uint8)
    return cv2.GaussianBlur(raw, (5, 5), 0)


def _similarity(angle_deg: float, scale: float, tx: float, ty: float) -> np.ndarray:
    a = math.radians(angle_deg)
    return np.array(
        [
            [scale * math.cos(a), -scale * math.sin(a), tx],
            [scale * math.sin(a), scale * math.cos(a), ty],
            [0.0, 0.0, 1.0],
        ]
    )


def _probe_points(width: int, height: int) -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0],
            [width - 1.0, 0.0],
            [width - 1.0, height - 1.0],
            [0.0, height - 1.0],
            [(width - 1.0) / 2.0, (height - 1.0) / 2.0],
        ]
    )


def _max_map_error_px(estimate: np.ndarray, truth: np.ndarray, pts: np.ndarray) -> float:
    homogeneous = np.hstack([pts, np.ones((len(pts), 1))])
    diff = estimate @ homogeneous.T - truth @ homogeneous.T
    return float(np.max(np.linalg.norm(diff, axis=0)))


def test_estimate_drift_recovers_known_motion() -> None:
    anchor = _noise((480, 640))
    truth = _similarity(0.4, 1.0005, 12.5, -7.25)
    moved = cv2.warpAffine(anchor, truth[:2], (640, 480))

    estimate = estimate_drift(anchor, moved)

    assert estimate.shape == (3, 3)
    assert _max_map_error_px(estimate, truth, _probe_points(640, 480)) < 0.75


def test_estimate_drift_ignores_moving_players() -> None:
    anchor = _noise((480, 640))
    cv2.circle(anchor, (120, 120), 30, 255, -1)
    truth = _similarity(0.4, 1.0005, 12.5, -7.25)
    moved = cv2.warpAffine(anchor, truth[:2], (640, 480))
    cv2.circle(moved, (450, 320), 30, 255, -1)
    cv2.circle(moved, (250, 90), 30, 255, -1)

    estimate = estimate_drift(anchor, moved)

    assert _max_map_error_px(estimate, truth, _probe_points(640, 480)) < 0.75


def test_estimate_drift_scales_back_to_input_pixels() -> None:
    anchor = _noise((1200, 1600))
    truth = _similarity(0.0, 1.0, 12.0, 0.0)
    moved = cv2.warpAffine(anchor, truth[:2], (1600, 1200))

    estimate = estimate_drift(anchor, moved)

    assert _max_map_error_px(estimate, truth, _probe_points(1600, 1200)) < 1.0


def test_estimate_drift_rejects_featureless_frames() -> None:
    flat = np.full((480, 640), 120, np.uint8)

    with pytest.raises(ValueError):
        estimate_drift(flat, flat.copy())


def test_estimate_drift_rejects_motion_beyond_cap() -> None:
    anchor = _noise((480, 640))
    truth = _similarity(0.0, 1.0, 300.0, 0.0)
    moved = cv2.warpAffine(anchor, truth[:2], (640, 480))

    with pytest.raises(ValueError):
        estimate_drift(anchor, moved)
