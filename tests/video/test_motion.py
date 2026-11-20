"""Tests for lightweight global motion estimation."""

import math

import cv2
import numpy as np
import pytest

from tennis_analytics.video.motion import (
    SCALE_WEIGHT,
    estimate_motion,
    motion_magnitude,
)


def _textured_frame(height: int = 360, width: int = 640, seed: int = 7) -> np.ndarray:
    """Blurred noise gives trackable gradients without any real-world content."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    return cv2.GaussianBlur(noise, (9, 9), 0.0)


def _shift(frame: np.ndarray, dx: float, dy: float) -> np.ndarray:
    matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    size = (frame.shape[1], frame.shape[0])
    return cv2.warpAffine(frame, matrix, size, borderMode=cv2.BORDER_REFLECT_101)


def test_identical_frames_report_zero_motion() -> None:
    gray = _textured_frame()
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    dx, dy, ds = estimate_motion(frame, frame.copy())
    assert (dx, dy, ds) == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)


def test_translation_is_recovered() -> None:
    frame = _textured_frame()
    shifted = _shift(frame, 12.0, -8.0)
    dx, dy, ds = estimate_motion(frame, shifted)
    assert dx == pytest.approx(12.0, abs=0.5)
    assert dy == pytest.approx(-8.0, abs=0.5)
    assert ds == pytest.approx(0.0, abs=0.01)


def test_zoom_is_recovered_as_scale_change() -> None:
    frame = _textured_frame()
    matrix = cv2.getRotationMatrix2D((320.0, 180.0), 0.0, 1.08)
    zoomed = cv2.warpAffine(frame, matrix, (640, 360), borderMode=cv2.BORDER_REFLECT_101)
    dx, dy, ds = estimate_motion(frame, zoomed)
    assert ds == pytest.approx(0.08, abs=0.01)
    assert dx == pytest.approx(0.0, abs=1.0)
    assert dy == pytest.approx(0.0, abs=1.0)


def test_translation_at_full_resolution_is_reported_in_input_pixels() -> None:
    small = _textured_frame(seed=11)
    frame = cv2.resize(small, (1280, 720), interpolation=cv2.INTER_LINEAR)
    shifted = _shift(frame, 24.0, 0.0)
    dx, dy, ds = estimate_motion(frame, shifted)
    assert dx == pytest.approx(24.0, abs=1.0)
    assert dy == pytest.approx(0.0, abs=1.0)
    assert ds == pytest.approx(0.0, abs=0.01)


def test_uniform_frames_have_no_measurable_motion() -> None:
    blank = np.full((360, 640, 3), 128, np.uint8)
    with pytest.raises(ValueError):
        estimate_motion(blank, blank.copy())


def test_mismatched_frame_shapes_raise() -> None:
    with pytest.raises(ValueError):
        estimate_motion(_textured_frame(), _textured_frame(height=300))


def test_motion_magnitude_zero() -> None:
    assert motion_magnitude(0.0, 0.0, 0.0) == 0.0


def test_motion_magnitude_is_euclidean_and_sign_symmetric() -> None:
    assert motion_magnitude(3.0, 4.0, 0.0) == pytest.approx(5.0)
    assert motion_magnitude(-3.0, -4.0, 0.0) == pytest.approx(5.0)
    assert motion_magnitude(3.0, 4.0, 0.0) == motion_magnitude(-3.0, 4.0, 0.0)


def test_motion_magnitude_weights_the_scale_term() -> None:
    assert motion_magnitude(0.0, 0.0, 0.02) == pytest.approx(SCALE_WEIGHT * 0.02)
    expected = math.hypot(5.0, SCALE_WEIGHT * 0.02)
    assert motion_magnitude(3.0, 4.0, 0.02) == pytest.approx(expected)
