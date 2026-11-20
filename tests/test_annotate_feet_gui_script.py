"""Tests for the GUI annotation entry point that do not need a display."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import scripts.annotate_feet_gui as gui
from tennis_analytics.pose.picking import PlayerPick


def test_close_windows_tolerates_a_headless_opencv_build(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_gui() -> None:
        raise cv2.error("destroyAllWindows is not implemented in this build")

    monkeypatch.setattr(gui.cv2, "destroyAllWindows", no_gui)
    gui._close_windows()  # saving must still exit successfully


def test_picker_click_is_scaled_back_to_full_frame_pixels() -> None:
    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    picker = gui._Picker(frame, "test")
    assert picker._to_frame_coords((800.0, 300.0)) == pytest.approx((1920.0, 720.0))


def test_button_hit_test_uses_inclusive_rectangle_bounds() -> None:
    rect = (100, 200, 180, 230)
    assert gui._hit_button(rect, 100, 200)
    assert gui._hit_button(rect, 180, 230)
    assert not gui._hit_button(rect, 99, 215)
    assert not gui._hit_button(rect, 140, 231)


def test_clicking_a_button_sets_an_action_instead_of_a_sole() -> None:
    picker = gui._Picker(np.zeros((400, 800, 3), np.uint8), "test")
    picker.button_rects = [((100, 200, 180, 230), "undo")]
    picker._mouse(cv2.EVENT_LBUTTONDOWN, 140, 215, 0, None)
    assert picker.ui_action == "undo"
    assert picker.click is None


def test_wait_action_takes_the_button_before_a_pending_sole(monkeypatch: pytest.MonkeyPatch) -> None:
    picker = gui._Picker(np.zeros((400, 800, 3), np.uint8), "test")
    picker.ui_action = "undo"
    picker.click = (300.0, 300.0)
    calls = 0

    def finite_wait(delay: int) -> int:
        nonlocal calls
        calls += 1
        if calls > 3:
            raise AssertionError("button was not handled before the click")
        return 255

    monkeypatch.setattr(gui.cv2, "waitKey", finite_wait)
    assert picker._wait_action({}) == ("undo", None)
    assert picker.click is None


def test_overview_offers_one_foot_and_off_screen_buttons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    picker = gui._Picker(np.zeros((400, 800, 3), np.uint8), "test")
    monkeypatch.setattr(picker, "_window", lambda *args: None)
    picker._overview("test", [], "help")
    actions = {action for _, action in picker.button_rects}
    assert {"o", "f", "undo", "skip"} <= actions


def test_refine_consumes_the_click_so_it_cannot_open_a_second_zoom(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    picker = gui._Picker(np.zeros((400, 800, 3), np.uint8), "test")
    monkeypatch.setattr(picker, "_window", lambda *args: None)
    monkeypatch.setattr(gui.cv2, "destroyWindow", lambda *args: None)
    injected = False

    def wait_with_click(delay: int) -> int:
        nonlocal injected
        if not injected:
            picker.click = (50.0, 60.0)  # the click inside the zoom window
            injected = True
        return 255

    monkeypatch.setattr(gui.cv2, "waitKey", wait_with_click)
    point = picker._refine((500.0, 600.0))
    assert point is not None
    assert picker.click is None  # the stale crop click must not leak out

    keys: list[int] = []

    def finite_wait(delay: int) -> int:
        keys.append(delay)
        if len(keys) > 3:
            raise AssertionError("stale click was returned instead of waiting")
        return ord("u")

    monkeypatch.setattr(gui.cv2, "waitKey", finite_wait)
    assert picker._wait_action({ord("u"): "u"}) == ("u", None)


def test_run_keeps_the_overview_window_open(monkeypatch: pytest.MonkeyPatch) -> None:
    picker = gui._Picker(np.zeros((400, 800, 3), np.uint8), "test")
    destroyed: list[str] = []
    monkeypatch.setattr(gui.cv2, "destroyWindow", lambda title: destroyed.append(title))
    monkeypatch.setattr(picker, "_overview", lambda *args: None)
    monkeypatch.setattr(
        picker, "_pick_one", lambda *args: PlayerPick(((10.0, 20.0), (30.0, 40.0)))
    )
    monkeypatch.setattr(picker, "_wait_action", lambda extra: ("enter", None))
    assert len(picker.run()) == 4
    assert destroyed == []
