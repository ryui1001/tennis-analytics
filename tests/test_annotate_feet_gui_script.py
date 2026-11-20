"""Tests for the GUI annotation entry point that do not need a display."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scripts.annotate_feet_gui as gui


def test_close_windows_tolerates_a_headless_opencv_build(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_gui() -> None:
        raise cv2.error("destroyAllWindows is not implemented in this build")

    monkeypatch.setattr(gui.cv2, "destroyAllWindows", no_gui)
    gui._close_windows()  # saving must still exit successfully


def test_picker_click_is_scaled_back_to_full_frame_pixels() -> None:
    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    picker = gui._Picker(frame, "test")
    assert picker._to_frame_coords((800.0, 300.0)) == pytest.approx((1920.0, 720.0))
