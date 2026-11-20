"""Tests for sharing a computed line mask between calibration passes."""

import numpy as np
import pytest

from tennis_analytics.court import calibration


@pytest.fixture
def blank_frame() -> np.ndarray:
    return np.full((120, 160, 3), 90, dtype=np.uint8)


@pytest.fixture
def blank_mask() -> np.ndarray:
    return np.zeros((120, 160), dtype=np.uint8)


def test_calibrate_accepts_a_precomputed_mask(
    monkeypatch: pytest.MonkeyPatch, blank_frame: np.ndarray, blank_mask: np.ndarray
) -> None:
    monkeypatch.setattr(
        calibration, "court_line_mask", lambda frame: np.zeros(frame.shape[:2], np.uint8)
    )
    computed = calibration.calibrate(blank_frame, source_frame=3)
    reused = calibration.calibrate(blank_frame, source_frame=3, mask=blank_mask)
    assert computed == reused


def test_calibrate_does_not_recompute_a_supplied_mask(
    monkeypatch: pytest.MonkeyPatch, blank_frame: np.ndarray, blank_mask: np.ndarray
) -> None:
    calls = []

    def counting(frame: np.ndarray) -> np.ndarray:
        calls.append(frame)
        return np.zeros(frame.shape[:2], np.uint8)

    monkeypatch.setattr(calibration, "court_line_mask", counting)
    calibration.calibrate(blank_frame, mask=blank_mask)
    assert calls == []


def test_calibrate_video_accepts_precomputed_masks(
    monkeypatch: pytest.MonkeyPatch, blank_frame: np.ndarray, blank_mask: np.ndarray
) -> None:
    calls = []

    def counting(frame: np.ndarray) -> np.ndarray:
        calls.append(frame)
        return np.zeros(frame.shape[:2], np.uint8)

    monkeypatch.setattr(calibration, "court_line_mask", counting)
    frames = [blank_frame, blank_frame]
    computed = calibration.calibrate_video(frames, source_frames=[0, 1])
    assert len(calls) == 2
    reused = calibration.calibrate_video(
        frames, source_frames=[0, 1], masks=[blank_mask, blank_mask]
    )
    assert len(calls) == 2
    assert computed == reused
