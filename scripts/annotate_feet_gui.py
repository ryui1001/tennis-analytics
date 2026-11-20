#!/usr/bin/env python3
"""Click shoe soles frame by frame and save feet annotations on confirmation.

Run this in a throwaway GUI environment; the project environment stays
headless. Each frame is read through ``frame_at`` and checked against a
high-confidence static shot, then the four players are clicked in order.
The overview window is created once and updated in place; only the small zoom
window opens and closes around each click.

Buttons are drawn on the overview: ONE FOOT records a single sole, OFF SCREEN
marks a player outside the frame, UNDO goes back one player, SKIP drops the
frame, SAVE writes the JSON. Keys remain available: left click = sole,
``o`` = one foot, ``f`` = off-screen, ``b`` = retry the current point,
``u`` = redo previous player, ``s`` = skip, ``q``/Esc = abort, Enter = save.
"""

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.io.video import frame_at, probe
from tennis_analytics.pose.feet_annotation import save_feet_annotation
from tennis_analytics.pose.picking import (
    PlayerPick,
    annotation_path,
    build_annotation,
    parse_times,
    preview_path,
)
from tennis_analytics.pose.shot_calibration import cached_shot_calibration, shot_at

VIEW_WIDTH = 1600.0
CROP_HALF = 110
WINDOW_TITLE = "feet annotation"
HELP = "player: click left sole then right sole | o one foot | f off screen | b retry point | u back | s skip | q abort"
SAVE_HELP = "4 players ready | SAVE writes JSON | u redo player 4 | s skip | q abort"
EDIT_BUTTONS = (
    ("UNDO (u)", "undo"),
    ("SKIP (s)", "skip"),
    ("ONE FOOT (o)", "o"),
    ("OFF SCREEN (f)", "f"),
)
SAVE_BUTTONS = (("SAVE (Enter)", "enter"), ("UNDO (u)", "undo"), ("SKIP (s)", "skip"))
RETRY_BUTTON = (("RETRY (b)", "retry"),)
_BUTTON_COLOUR = (40, 90, 40)
_BUTTON_TEXT = (255, 255, 255)


def _close_windows() -> None:
    """Close windows, tolerating headless OpenCV builds without highgui."""
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


def _hit_button(rect: tuple[int, int, int, int], x: float, y: float) -> bool:
    """Whether a click landed on a drawn button (rectangle is inclusive)."""
    x0, y0, x1, y1 = rect
    return x0 <= x <= x1 and y0 <= y <= y1


class _SkipFrame(Exception):
    """The human pressed ``s`` or clicked SKIP for the current frame."""


class _RedoPlayer(Exception):
    """The human pressed ``u`` or clicked UNDO while picking a player."""


class _Picker:
    """cv2 window state for one frame; all saved values come from clicks."""

    def __init__(self, frame: np.ndarray, progress: str) -> None:
        self.frame = frame
        self.height, self.width = frame.shape[:2]
        self.scale = min(1.0, VIEW_WIDTH / self.width)
        if self.scale < 1.0:
            self.view = cv2.resize(frame, None, fx=self.scale, fy=self.scale)
        else:
            self.view = frame.copy()
        self.progress = progress
        self.click: tuple[float, float] | None = None
        self.ui_action: str | None = None
        self.button_rects: list[tuple[tuple[int, int, int, int], str]] = []

    def _mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for rect, action in self.button_rects:
            if _hit_button(rect, x, y):
                self.ui_action = action
                return
        self.click = (float(x), float(y))

    def _to_frame_coords(self, click: tuple[float, float]) -> tuple[float, float]:
        """Convert a click on the scaled overview to full-resolution pixels."""
        return click[0] / self.scale, click[1] / self.scale

    def _window(self, title: str, image: np.ndarray) -> None:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(title, self._mouse)
        cv2.imshow(title, image)

    def _wait_action(
        self, extra_keys: Mapping[int, str]
    ) -> tuple[str, tuple[float, float] | None]:
        """Wait for a click, button, Enter or one of ``extra_keys``."""
        while True:
            if self.ui_action is not None:
                action, self.ui_action = self.ui_action, None
                self.click = None
                if action == "skip":
                    raise _SkipFrame
                return action, None
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                _close_windows()
                raise SystemExit("cancelled")
            if key == ord("s"):
                raise _SkipFrame
            if self.click is not None:
                click, self.click = self.click, None
                return "click", click
            if key in (13, 10):
                return "enter", None
            if key in extra_keys:
                return extra_keys[key], None

    def _draw_buttons(
        self, canvas: np.ndarray, buttons: Sequence[tuple[str, str]]
    ) -> None:
        """Draw right-aligned buttons above the caption and arm hit-testing."""
        self.button_rects = []
        right = canvas.shape[1] - 10
        lower = canvas.shape[0] - 42
        font = cv2.FONT_HERSHEY_SIMPLEX
        for label, action in reversed(buttons):
            (text_w, text_h), _ = cv2.getTextSize(label, font, 0.5, 1)
            left = right - text_w - 16
            rect = (left, lower - text_h - 12, right, lower)
            cv2.rectangle(canvas, (left, rect[1]), (right, lower), _BUTTON_COLOUR, -1)
            cv2.putText(
                canvas, label, (left + 8, lower - 6), font, 0.5, _BUTTON_TEXT, 1, cv2.LINE_AA
            )
            self.button_rects.append((rect, action))
            right = left - 8

    def _overview(
        self,
        title: str,
        picks: list[PlayerPick],
        help_text: str,
        buttons: Sequence[tuple[str, str]] = EDIT_BUTTONS,
    ) -> np.ndarray:
        canvas = self.view.copy()
        for index, pick in enumerate(picks, start=1):
            for u, v in pick.feet:
                cv2.drawMarker(
                    canvas,
                    (round(u * self.scale), round(v * self.scale)),
                    (0, 0, 255),
                    cv2.MARKER_CROSS,
                    10,
                    2,
                )
            if pick.feet:
                u, v = pick.feet[0]
                cv2.putText(
                    canvas, str(index), (round(u * self.scale) + 8, round(v * self.scale) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA,
                )
        caption = f"{self.progress}  {help_text}"
        cv2.putText(
            canvas, caption, (10, canvas.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
        )
        self._draw_buttons(canvas, buttons)
        self._window(title, canvas)
        return canvas

    def _refine(self, rough: tuple[float, float]) -> tuple[float, float] | None:
        """Open a zoom to place one sole; RETRY/b returns None to re-pick."""
        x, y = rough
        x0 = int(min(max(x - CROP_HALF, 0), max(self.width - 2 * CROP_HALF, 0)))
        y0 = int(min(max(y - CROP_HALF, 0), max(self.height - 2 * CROP_HALF, 0)))
        crop = self.frame[y0 : y0 + 2 * CROP_HALF, x0 : x0 + 2 * CROP_HALF].copy()
        zoom_title = f"zoom {self.progress}"
        self._draw_buttons(crop, RETRY_BUTTON)
        self._window(zoom_title, crop)
        self.click = None
        self.ui_action = None
        while True:
            if self.ui_action == "retry":
                self.ui_action = None
                cv2.destroyWindow(zoom_title)
                return None
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                _close_windows()
                raise SystemExit("cancelled")
            if key == ord("s"):
                raise _SkipFrame
            if key == ord("b"):
                cv2.destroyWindow(zoom_title)
                return None
            if self.click is not None:
                u, v = self.click
                self.click = None  # consumed here; must not become the next sole's click
                cv2.destroyWindow(zoom_title)
                return x0 + u, y0 + v

    def _pick_one(self, title: str, picks: list[PlayerPick]) -> PlayerPick:
        """Pick one player; any retry re-shows the overview before continuing."""
        action, click = self._wait_action(
            {ord("o"): "o", ord("f"): "f", ord("u"): "u", ord("b"): "retry"}
        )
        if action in ("u", "undo"):
            raise _RedoPlayer
        if action == "retry":
            self._overview(title, picks, HELP)
            return self._pick_one(title, picks)

        mode = "two" if action == "click" else action
        if click is None:
            action, click = self._wait_action({ord("b"): "retry"})
            if action == "retry":
                self._overview(title, picks, HELP)
                return self._pick_one(title, picks)
            assert click is not None
        first = self._refine(self._to_frame_coords(click))
        if first is None:
            self._overview(title, picks, HELP)
            return self._pick_one(title, picks)

        if mode == "two":
            action, second = self._wait_action({ord("b"): "retry"})
            if action == "retry" or second is None:
                self._overview(title, picks, HELP)
                return self._pick_one(title, picks)
            point = self._refine(self._to_frame_coords(second))
            if point is None:
                self._overview(title, picks, HELP)
                return self._pick_one(title, picks)
            return PlayerPick((first, point))

        while True:
            action, _ = self._wait_action({})
            if action == "enter":
                break
        return PlayerPick((first,), one_foot=mode == "o", out_of_frame=mode == "f")

    def run(self) -> list[PlayerPick]:
        """Collect four players, then wait for SAVE/Enter; keep the window open."""
        picks: list[PlayerPick] = []
        while True:
            while len(picks) < 4:
                self._overview(WINDOW_TITLE, picks, HELP)
                try:
                    picks.append(self._pick_one(WINDOW_TITLE, picks))
                except _RedoPlayer:
                    if picks:
                        picks.pop()

            self._overview(WINDOW_TITLE, picks, SAVE_HELP, SAVE_BUTTONS)
            action, _ = self._wait_action({ord("u"): "u"})
            if action == "enter":
                return picks
            if action in ("u", "undo") and picks:
                picks.pop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--times", required=True, help="comma-separated frame times in seconds")
    parser.add_argument("--out", type=Path, default=Path("datasets/annotations/feet"))
    parser.add_argument("--preview-dir", type=Path, default=Path("results/s2/feet_preview"))
    parser.add_argument("--cache-dir", type=Path, default=Path("results/s2/shot_calibration"))
    parser.add_argument("--overwrite", action="store_true", help="rewrite existing annotation files")
    args = parser.parse_args(argv)

    video = args.video
    times = parse_times(args.times)
    info = probe(video)
    for index, t_s in enumerate(times, start=1):
        progress = f"frame {index}/{len(times)} t={t_s:.1f}"
        destination = annotation_path(video, t_s, args.out)
        if destination.exists() and not args.overwrite:
            print(f"{progress}: already saved, skipping ({destination})")
            continue
        shot = shot_at(video, t_s, cache_dir=args.cache_dir)
        if shot is None:
            print(f"{progress}: no static shot, skipping")
            continue
        cal = cached_shot_calibration(video, shot, args.cache_dir)
        if cal.confidence != "high":
            print(f"{progress}: calibration confidence={cal.confidence}, skipping")
            continue
        frame = frame_at(video, t_s)
        try:
            picks = _Picker(frame, progress).run()
        except _SkipFrame:
            print(f"{progress}: skipped by human")
            continue
        ann = build_annotation(
            video.name,
            t_s,
            info.fps,
            (int(frame.shape[0]), int(frame.shape[1])),
            shot.start_s,
            shot.end_s,
            picks,
        )
        preview = preview_path(video, t_s, args.preview_dir)
        save_feet_annotation(ann, destination, preview=frame, preview_path=preview)
        print(f"{progress}: saved {destination} and {preview}")
    _close_windows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
