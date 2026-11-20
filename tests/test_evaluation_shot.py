"""Shot-based acceptance measurement tests.

Task 5 (B1/C3): the acceptance success rate must credit only ``high``
calibrations - a ``low`` fit is the exact state the fake-court frames land
in, and counting it as a success is what let seven phantom courts score
1.00. And a ``low`` overlay must be visibly different from a ``high`` one
so a reviewer skimming the evidence PNGs cannot mistake the two.
"""

import numpy as np
import pytest

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.evaluation import evaluate_calibration
from tennis_analytics.court.solve import Keypoint
from tennis_analytics.viz.overlay import draw_court_overlay

_AFFINE_H = np.array([[18.0, 0.0, 320.0], [0.0, 18.0, 240.0], [0.0, 0.0, 1.0]])


def _stub(confidence: str) -> Calibration:
    return Calibration(_AFFINE_H, 1.0, 5, 0.9, 0.5, confidence, [0])


def _blank() -> np.ndarray:
    return np.zeros((1080, 1920, 3), np.uint8)


def test_success_rate_counts_only_high_confidence_frames() -> None:
    """B1: ``low`` is not a success. Only the ``high`` frame scores."""
    frames = [(0.0, _blank()), (1.0, _blank()), (2.0, _blank())]
    cals = [_stub("high"), _stub("low"), _stub("failed")]
    result = evaluate_calibration(frames, [], calibrations=cals)
    assert result["frames"] == 3
    assert result["success_rate"] == pytest.approx(1.0 / 3.0)


def test_low_only_run_has_zero_success_rate() -> None:
    """Seven low fits - the measured state of the fake-court frames - must
    score 0.0, not the 1.0 the pre-strictification rule reported."""
    frames = [(float(t), _blank()) for t in range(7)]
    cals = [_stub("low") for _ in range(7)]
    result = evaluate_calibration(frames, [], calibrations=cals)
    assert result["success_rate"] == 0.0


_NO_KEYPOINTS = tuple(
    Keypoint(f"kp_{index}", (0.0, 0.0), (320.0, 240.0), "out_of_frame")
    for index in range(14)
)


def _cal(confidence: str) -> Calibration:
    return Calibration(
        _AFFINE_H, 1.0, 4, 0.95, 0.9, confidence, [0], keypoints=_NO_KEYPOINTS
    )


def _pixel(out: np.ndarray, v: int, u: int) -> list[int]:
    return [int(value) for value in out[v, u]]


def test_overlay_low_confidence_lines_are_a_distinct_colour() -> None:
    """C3: the same court drawn from a ``low`` fit must not look like a
    ``high`` fit. Lines switch from red/yellow to orange."""
    frame = np.zeros((480, 640, 3), np.uint8)
    high = draw_court_overlay(frame, _cal("high"))
    low = draw_court_overlay(frame, _cal("low"))
    assert not np.array_equal(high, low)
    # sideline_left at court x = -5.485 m -> u = 320 - 18 * 5.485 = 221.3.
    assert _pixel(high, 240, 221) == [0, 0, 255]
    assert _pixel(low, 240, 221) == [0, 165, 255]
    # centre_service crosses the net at court (0, 0) -> pixel (320, 240).
    assert _pixel(high, 240, 320) == [0, 220, 255]
    assert _pixel(low, 240, 320) == [0, 165, 255]


def test_overlay_annotates_a_low_confidence_fit() -> None:
    """Beyond the line colour, the frame carries a ``LOW CONFIDENCE`` label
    so a screenshot alone says which fit produced it."""
    low = draw_court_overlay(np.zeros((480, 640, 3), np.uint8), _cal("low"))
    high = draw_court_overlay(np.zeros((480, 640, 3), np.uint8), _cal("high"))
    corner = low[0:40, 0:215].reshape(-1, 3)
    assert np.any((corner == np.array([0, 165, 255])).all(axis=1))
    high_corner = high[0:40, 0:215].reshape(-1, 3)
    assert not np.any((high_corner == np.array([0, 165, 255])).all(axis=1))
