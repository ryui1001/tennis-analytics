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


def test_window_resizes_only_on_first_creation(monkeypatch: pytest.MonkeyPatch) -> None:
    resized: list[tuple[str, int, int]] = []
    monkeypatch.setattr(gui.cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(gui.cv2, "setMouseCallback", lambda *args: None)
    monkeypatch.setattr(gui.cv2, "imshow", lambda *args: None)
    monkeypatch.setattr(gui.cv2, "resizeWindow", lambda t, w, h: resized.append((t, w, h)))

    shared_windows: set[str] = set()
    picker = gui._Picker(
        np.zeros((1080, 1920, 3), np.uint8), "test", created_windows=shared_windows
    )
    img = np.zeros((900, 1600, 3), np.uint8)
    picker._window("feet annotation", img)
    picker._window("feet annotation", img)
    assert resized == [("feet annotation", 1600, 900)]


def test_refine_upscales_zoom_window_and_maps_click_back_to_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shown: list[tuple[str, tuple[int, ...]]] = []
    resized: list[tuple[str, int, int]] = []
    monkeypatch.setattr(gui.cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(gui.cv2, "setMouseCallback", lambda *args: None)
    monkeypatch.setattr(gui.cv2, "destroyWindow", lambda *args: None)
    monkeypatch.setattr(gui.cv2, "imshow", lambda t, img: shown.append((t, img.shape)))
    monkeypatch.setattr(gui.cv2, "resizeWindow", lambda t, w, h: resized.append((t, w, h)))

    frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
    picker = gui._Picker(frame, "test")
    # Rough click at (500, 600) -> crop starts at (500 - CROP_HALF, 600 - CROP_HALF)
    x0 = 500 - gui.CROP_HALF
    y0 = 600 - gui.CROP_HALF
    zoom_scale = gui.ZOOM_DISPLAY_SIZE / (2 * gui.CROP_HALF)
    injected = False

    def wait_with_click(_delay: int) -> int:
        nonlocal injected
        if not injected:
            # Click at exact center of the upscaled zoom display
            picker.click = (gui.ZOOM_DISPLAY_SIZE / 2.0, gui.ZOOM_DISPLAY_SIZE / 2.0)
            injected = True
        return 255

    monkeypatch.setattr(gui.cv2, "waitKey", wait_with_click)
    point = picker._refine((500.0, 600.0))
    assert point == pytest.approx((x0 + gui.CROP_HALF, y0 + gui.CROP_HALF))
    assert shown[0][1][:2] == (gui.ZOOM_DISPLAY_SIZE, gui.ZOOM_DISPLAY_SIZE)
    assert resized == [(shown[0][0], gui.ZOOM_DISPLAY_SIZE, gui.ZOOM_DISPLAY_SIZE)]
    assert zoom_scale > 1.0


def test_pick_one_skip_right_foot_records_right_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    picker = gui._Picker(np.zeros((900, 1600, 3), np.uint8), "test")
    monkeypatch.setattr(picker, "_overview", lambda *args, **kwargs: None)
    monkeypatch.setattr(picker, "_refine", lambda rough: rough)
    actions = iter([("click", (100.0, 200.0)), ("skip_right", None)])
    monkeypatch.setattr(picker, "_wait_action", lambda *args, **kwargs: next(actions))

    pick = picker._pick_one("test", [])
    assert pick == PlayerPick(((100.0, 200.0),), one_foot=True, skipped_foot="right")


def test_pick_one_skip_left_foot_records_left_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    picker = gui._Picker(np.zeros((900, 1600, 3), np.uint8), "test")
    monkeypatch.setattr(picker, "_overview", lambda *args, **kwargs: None)
    monkeypatch.setattr(picker, "_refine", lambda rough: rough)
    actions = iter([("o", None), ("click", (300.0, 400.0))])
    monkeypatch.setattr(picker, "_wait_action", lambda *args, **kwargs: next(actions))

    pick = picker._pick_one("test", [])
    assert pick == PlayerPick(((300.0, 400.0),), one_foot=True, skipped_foot="left")


def test_pick_one_off_screen_ignores_button_press_before_click(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    picker = gui._Picker(np.zeros((900, 1600, 3), np.uint8), "test")
    monkeypatch.setattr(picker, "_overview", lambda *args, **kwargs: None)
    monkeypatch.setattr(picker, "_refine", lambda rough: rough)
    # Previously, pressing another button (e.g. "o" or "f") after "f" hit `assert click is not None`.
    actions = iter([("f", None), ("f", None), ("click", (120.0, 150.0))])
    monkeypatch.setattr(picker, "_wait_action", lambda *args, **kwargs: next(actions))

    pick = picker._pick_one("test", [])
    assert pick == PlayerPick(((120.0, 150.0),), out_of_frame=True)


def test_pick_one_undo_on_second_foot_resets_only_first_foot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    picker = gui._Picker(np.zeros((900, 1600, 3), np.uint8), "test")
    monkeypatch.setattr(picker, "_overview", lambda *args, **kwargs: None)
    monkeypatch.setattr(picker, "_refine", lambda rough: rough)
    actions = iter(
        [
            ("click", (100.0, 200.0)),  # wrong first foot
            ("undo", None),             # undo first foot
            ("click", (110.0, 210.0)),  # corrected first foot
            ("click", (130.0, 220.0)),  # second foot
        ]
    )
    monkeypatch.setattr(picker, "_wait_action", lambda *args, **kwargs: next(actions))

    pick = picker._pick_one("test", [])
    assert pick == PlayerPick(((110.0, 210.0), (130.0, 220.0)))


def test_pick_one_retry_in_zoom_on_second_foot_preserves_first_foot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    picker = gui._Picker(np.zeros((900, 1600, 3), np.uint8), "test")
    monkeypatch.setattr(picker, "_overview", lambda *args, **kwargs: None)
    refined = iter([(100.0, 200.0), None, (140.0, 230.0)])
    monkeypatch.setattr(picker, "_refine", lambda rough: next(refined))
    actions = iter(
        [
            ("click", (100.0, 200.0)),
            ("click", (999.0, 999.0)),  # wrong click -> zoom RETRY returns None
            ("click", (140.0, 230.0)),  # corrected second foot
        ]
    )
    monkeypatch.setattr(picker, "_wait_action", lambda *args, **kwargs: next(actions))

    pick = picker._pick_one("test", [])
    assert pick == PlayerPick(((100.0, 200.0), (140.0, 230.0)))


def test_main_replenishes_candidates_until_target_count_is_reached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    video = tmp_path / "sample1-near-1080p60.mp4"
    video.write_bytes(b"")
    out_dir = tmp_path / "annotations"
    preview_dir = tmp_path / "preview"
    cache_dir = tmp_path / "cache"

    shots = [SimpleNamespace(start_s=10.0, end_s=20.0)]
    monkeypatch.setattr(gui, "probe", lambda v: SimpleNamespace(fps=60.0))
    monkeypatch.setattr(gui, "_scan_shots", lambda v, step_s, cache_dir: shots)
    monkeypatch.setattr(gui, "shot_at", lambda v, t_s, cache_dir=None: shots[0] if 10.0 <= t_s <= 20.0 else None)
    monkeypatch.setattr(
        gui,
        "cached_shot_calibration",
        lambda v, shot, cache_dir: SimpleNamespace(confidence="high"),
    )
    monkeypatch.setattr(gui, "frame_at", lambda v, t_s: np.zeros((480, 640, 3), dtype=np.uint8))
    monkeypatch.setattr(gui, "_close_windows", lambda: None)

    picked_times: list[float] = []

    class FakePicker:
        def __init__(self, frame, progress, created_windows=None):
            self.progress = progress

        def run(self):
            # Extract t= from progress string; skip t=11.0 (occluded)
            t_str = self.progress.split("t=")[1].split()[0]
            t_val = float(t_str)
            picked_times.append(t_val)
            if t_val == 11.0:
                raise gui._SkipFrame
            return [
                PlayerPick(((10.0, 20.0), (30.0, 40.0))),
                PlayerPick(((100.0, 20.0), (120.0, 40.0))),
                PlayerPick(((200.0, 20.0), (220.0, 40.0))),
                PlayerPick(((300.0, 20.0), (320.0, 40.0))),
            ]

    monkeypatch.setattr(gui, "_Picker", FakePicker)

    exit_code = gui.main(
        [
            "--video",
            str(video),
            "--times",
            "10,11",
            "--target-count",
            "2",
            "--out",
            str(out_dir),
            "--preview-dir",
            str(preview_dir),
            "--cache-dir",
            str(cache_dir),
        ]
    )
    assert exit_code == 0
    # t=10.0 saved, t=11.0 skipped, so it should automatically fetch t=12.0 and save 2 total
    assert picked_times == [10.0, 11.0, 12.0]
    assert len(list(out_dir.glob("sample1-near-1080p60_t*.json"))) == 2


def test_pick_one_merges_close_feet_on_confirmation_instead_of_crashing_at_save(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    picker = gui._Picker(np.zeros((900, 1600, 3), np.uint8), "test")
    monkeypatch.setattr(picker, "_overview", lambda *args, **kwargs: None)
    monkeypatch.setattr(picker, "_refine", lambda rough: rough)
    # Two feet 6.0 px apart (< 8.0 px MIN_FOOT_SEPARATION_PX), then user confirms merge ("enter")
    actions = iter([("click", (100.0, 200.0)), ("click", (106.0, 200.0)), ("enter", None)])
    monkeypatch.setattr(picker, "_wait_action", lambda *args, **kwargs: next(actions))

    pick = picker._pick_one("test", [])
    assert pick == PlayerPick(((103.0, 200.0),), one_foot=True)


def test_pick_one_close_feet_can_retry_second_foot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    picker = gui._Picker(np.zeros((900, 1600, 3), np.uint8), "test")
    monkeypatch.setattr(picker, "_overview", lambda *args, **kwargs: None)
    monkeypatch.setattr(picker, "_refine", lambda rough: rough)
    # Close click, user chooses retry ("retry"), then clicks a separated second foot
    actions = iter(
        [
            ("click", (100.0, 200.0)),
            ("click", (104.0, 200.0)),
            ("retry", None),
            ("click", (120.0, 200.0)),
        ]
    )
    monkeypatch.setattr(picker, "_wait_action", lambda *args, **kwargs: next(actions))

    pick = picker._pick_one("test", [])
    assert pick == PlayerPick(((100.0, 200.0), (120.0, 200.0)))
