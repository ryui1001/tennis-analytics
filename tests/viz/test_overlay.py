import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.viz.overlay import draw_court_overlay


def _calibration() -> Calibration:
    H = np.array([[40.0, 0.0, 320.0], [0.0, 40.0, 240.0], [0.0, 0.0, 1.0]])
    return Calibration(H, 1.0, 4, 0.95, 0.9, "high", [0])


def test_overlay_draws_something() -> None:
    frame = np.zeros((480, 640, 3), np.uint8)
    out = draw_court_overlay(frame, _calibration())
    assert out.shape == frame.shape
    assert out.sum() > 0


def test_overlay_leaves_the_input_frame_untouched() -> None:
    frame = np.zeros((480, 640, 3), np.uint8)
    draw_court_overlay(frame, _calibration())
    assert int(frame.sum()) == 0
