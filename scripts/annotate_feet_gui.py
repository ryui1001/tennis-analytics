#!/usr/bin/env python3
"""Click shoe soles frame by frame and save feet annotations on confirmation.

Run this in a throwaway GUI environment; the project environment stays
headless. Each frame is read through ``frame_at`` and checked against a
high-confidence static shot, then the four players are clicked in order.

Keys: left click = left sole, then right sole; ``o`` = one foot (click, Enter),
``f`` = off-screen (one approximate click, Enter), ``u`` = redo previous player,
``s`` = skip this frame, ``q``/Esc = abort. After four players, Enter saves the
JSON and preview PNG and advances to the next frame time.
"""

import argparse
from collections.abc import Mapping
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
HELP = "L-click: left foot then right foot | o: one foot | f: off screen | u: back | s: skip | q: abort"
SAVE_HELP = "Enter: save and continue | u: redo player 4 | s: skip | q: abort"


def _close_windows() -> None:
    """Close windows, tolerating headless OpenCV builds without highgui."""
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


class _SkipFrame(Exception):
    """The human pressed ``s`` for the current frame."""


class _RedoPlayer(Exception):
    """The human pressed ``u`` while picking a player."""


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

    def _mouse(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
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
        """Wait for a click, Enter or one of ``extra_keys``; q/s always abort."""
        self.click = None
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                _close_windows()
                raise SystemExit("cancelled")
            if key == ord("s"):
                raise _SkipFrame
            if self.click is not None:
                click, self.click = self.click, None
                return "click", click
            if key == 13 or key == 10:
                return "enter", None
            if key in extra_keys:
                return extra_keys[key], None

    def _overview(self, title: str, picks: list[PlayerPick], help_text: str) -> np.ndarray:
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
        self._window(title, canvas)
        return canvas

    def _refine(self, rough: tuple[float, float], title: str) -> tuple[float, float]:
        """Open a full-resolution zoom around a rough click and take the sole."""
        x, y = rough
        x0 = int(min(max(x - CROP_HALF, 0), max(self.width - 2 * CROP_HALF, 0)))
        y0 = int(min(max(y - CROP_HALF, 0), max(self.height - 2 * CROP_HALF, 0)))
        crop = self.frame[y0 : y0 + 2 * CROP_HALF, x0 : x0 + 2 * CROP_HALF].copy()
        zoom_title = f"zoom {self.progress}"
        self._window(zoom_title, crop)
        self.click = None
        while self.click is None:
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                _close_windows()
                raise SystemExit("cancelled")
            if key == ord("s"):
                raise _SkipFrame
        u, v = self.click
        cv2.destroyWindow(zoom_title)
        return x0 + u, y0 + v

    def _pick_one(self, title: str) -> PlayerPick:
        """Pick one player from the overview that is already showing."""
        mode_keys = {ord("o"): "o", ord("f"): "f", ord("u"): "u"}
        action, click = self._wait_action(mode_keys)
        if action == "u":
            cv2.destroyWindow(title)
            raise _RedoPlayer

        mode = "two" if action == "click" else action
        if click is None:
            _, click = self._wait_action({})
            assert click is not None
        first = self._refine(self._to_frame_coords(click), title)
        if mode == "two":
            _, second = self._wait_action({})
            assert second is not None
            return PlayerPick((first, self._refine(self._to_frame_coords(second), title)))

        self._wait_action({})  # Enter confirms the single approximate click
        return PlayerPick((first,), one_foot=mode == "o", out_of_frame=mode == "f")

    def run(self) -> list[PlayerPick]:
        """Collect four players, then wait for the human's Enter to save."""
        title = f"feet {self.progress}"
        picks: list[PlayerPick] = []
        while True:
            while len(picks) < 4:
                self._overview(title, picks, HELP)
                try:
                    picks.append(self._pick_one(title))
                except _RedoPlayer:
                    if picks:
                        picks.pop()

            self._overview(title, picks, SAVE_HELP)
            action, _ = self._wait_action({ord("u"): "u"})
            if action == "enter":
                cv2.destroyWindow(title)
                return picks
            if action == "u" and picks:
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
