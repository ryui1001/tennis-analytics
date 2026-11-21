#!/usr/bin/env python3
"""Click shoe soles frame by frame and save feet annotations on confirmation.

Run this in a throwaway GUI environment; the project environment stays
headless. Each frame is read through ``frame_at`` and checked against a
high-confidence static shot, then the four players are clicked in order.
The overview window is created once and updated in place; only the zoom
window opens and closes around each click.

Buttons are drawn on the overview: SKIP LEFT / SKIP RIGHT records a single
visible sole (recording which foot was skipped), OFF SCREEN marks a player
outside the frame, UNDO goes back one step/player, SKIP drops the frame and
advances to the next candidate, SAVE writes the JSON.
"""

import argparse
import math
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.io.video import frame_at, probe
from tennis_analytics.pose.feet_annotation import (
    MIN_FOOT_SEPARATION_PX,
    save_feet_annotation,
)
from tennis_analytics.pose.picking import (
    PlayerPick,
    annotation_path,
    build_annotation,
    parse_times,
    preview_path,
)
from tennis_analytics.pose.shot_calibration import (
    _scan_shots,
    cached_shot_calibration,
    shot_at,
)

VIEW_WIDTH = 1600.0
CROP_HALF = 110
ZOOM_DISPLAY_SIZE = 800
WINDOW_TITLE = "feet annotation"
HELP = "player: click left sole then right sole | l/o skip left | f off screen | u back | s skip | q abort"
SAVE_HELP = "4 players ready | SAVE writes JSON | u redo player 4 | s skip | q abort"
EDIT_BUTTONS = (
    ("UNDO (u)", "undo"),
    ("SKIP (s)", "skip"),
    ("SKIP LEFT (l/o)", "o"),
    ("OFF SCREEN (f)", "f"),
)
SECOND_FOOT_BUTTONS = (
    ("UNDO (u)", "undo"),
    ("SKIP (s)", "skip"),
    ("SKIP RIGHT (r/o)", "skip_right"),
)
RIGHT_ONLY_BUTTONS = (
    ("UNDO (u)", "undo"),
    ("SKIP (s)", "skip"),
)
OFF_SCREEN_BUTTONS = (
    ("UNDO (u)", "undo"),
    ("SKIP (s)", "skip"),
)
SAVE_BUTTONS = (("SAVE (Enter)", "enter"), ("UNDO (u)", "undo"), ("SKIP (s)", "skip"))
CLOSE_FEET_BUTTONS = (
    ("MERGE 1 POINT (Enter)", "enter"),
    ("RETRY 2nd (b)", "retry"),
    ("UNDO 1st (u)", "undo"),
    ("SKIP (s)", "skip"),
)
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

    def __init__(
        self,
        frame: np.ndarray,
        progress: str,
        created_windows: set[str] | None = None,
    ) -> None:
        self.frame = frame
        self.height, self.width = frame.shape[:2]
        self.scale = min(1.0, VIEW_WIDTH / self.width)
        if self.scale < 1.0:
            self.view = cv2.resize(frame, None, fx=self.scale, fy=self.scale)
        else:
            self.view = frame.copy()
        self.progress = progress
        self.created_windows = created_windows if created_windows is not None else set()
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
        if title not in self.created_windows:
            cv2.namedWindow(title, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(title, image.shape[1], image.shape[0])
            self.created_windows.add(title)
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
        in_progress_feet: Sequence[tuple[float, float]] = (),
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
                    canvas,
                    str(index),
                    (round(u * self.scale) + 8, round(v * self.scale) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
        for u, v in in_progress_feet:
            cv2.drawMarker(
                canvas,
                (round(u * self.scale), round(v * self.scale)),
                (0, 220, 0),
                cv2.MARKER_CROSS,
                12,
                2,
            )
        caption = f"{self.progress}  {help_text}"
        cv2.putText(
            canvas,
            caption,
            (10, canvas.shape[0] - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        self._draw_buttons(canvas, buttons)
        self._window(title, canvas)
        return canvas

    def _refine(self, rough: tuple[float, float]) -> tuple[float, float] | None:
        """Open a zoom window to place one sole; RETRY/b returns None to re-pick."""
        x, y = rough
        x0 = int(min(max(x - CROP_HALF, 0), max(self.width - 2 * CROP_HALF, 0)))
        y0 = int(min(max(y - CROP_HALF, 0), max(self.height - 2 * CROP_HALF, 0)))
        crop = self.frame[y0 : y0 + 2 * CROP_HALF, x0 : x0 + 2 * CROP_HALF]
        zoom_scale = ZOOM_DISPLAY_SIZE / (2 * CROP_HALF)
        display_w = max(1, round(crop.shape[1] * zoom_scale))
        display_h = max(1, round(crop.shape[0] * zoom_scale))
        display = cv2.resize(crop, (display_w, display_h), interpolation=cv2.INTER_LINEAR)

        zoom_title = f"zoom {self.progress}"
        self._draw_buttons(display, RETRY_BUTTON)
        self._window(zoom_title, display)
        self.click = None
        self.ui_action = None
        while True:
            if self.ui_action == "retry":
                self.ui_action = None
                self.created_windows.discard(zoom_title)
                cv2.destroyWindow(zoom_title)
                return None
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                _close_windows()
                raise SystemExit("cancelled")
            if key == ord("s"):
                self.created_windows.discard(zoom_title)
                cv2.destroyWindow(zoom_title)
                raise _SkipFrame
            if key == ord("b"):
                self.created_windows.discard(zoom_title)
                cv2.destroyWindow(zoom_title)
                return None
            if self.click is not None:
                u, v = self.click
                self.click = None  # consumed here; must not become the next sole's click
                self.created_windows.discard(zoom_title)
                cv2.destroyWindow(zoom_title)
                return x0 + u / zoom_scale, y0 + v / zoom_scale

    def _pick_off_screen(
        self, title: str, picks: list[PlayerPick], player_num: int
    ) -> tuple[float, float] | None:
        """Wait for one approximate click for an off-screen player, or None on undo/retry."""
        help_text = (
            f"P{player_num}/4 [OFF SCREEN] | click approximate point | u back | s skip frame"
        )
        self._overview(title, picks, help_text, OFF_SCREEN_BUTTONS)
        while True:
            action, click = self._wait_action({ord("u"): "u", ord("b"): "retry"})
            if action in ("u", "undo", "retry"):
                return None
            if action == "click" and click is not None:
                refined = self._refine(self._to_frame_coords(click))
                if refined is not None:
                    return refined
                self._overview(title, picks, help_text, OFF_SCREEN_BUTTONS)

    def _confirm_close_feet(
        self,
        title: str,
        picks: list[PlayerPick],
        player_num: int,
        left_foot: tuple[float, float],
        right_foot: tuple[float, float],
    ) -> str:
        """Ask the human whether close feet (< MIN_FOOT_SEPARATION_PX) are one contact."""
        gap = math.dist(left_foot, right_foot)
        help_text = (
            f"P{player_num}/4: feet {gap:.1f} px apart (< {MIN_FOOT_SEPARATION_PX:.0f} px) | "
            "Enter merge 1 point | b retry 2nd | u undo 1st"
        )
        self._overview(
            title,
            picks,
            help_text,
            CLOSE_FEET_BUTTONS,
            in_progress_feet=(left_foot, right_foot),
        )
        while True:
            action, _ = self._wait_action(
                {ord("m"): "enter", ord("b"): "retry", ord("u"): "undo"}
            )
            if action in ("enter", "retry", "undo", "u"):
                return "undo" if action == "u" else action

    def _pick_one(self, title: str, picks: list[PlayerPick]) -> PlayerPick:
        """Pick one player with two-step left/right sole selection and clean undo/skip."""
        player_num = len(picks) + 1
        left_foot: tuple[float, float] | None = None
        left_skipped = False

        while True:
            if not left_skipped and left_foot is None:
                help_text = (
                    f"P{player_num}/4 [1/2: LEFT foot] | click sole | "
                    "l/o skip left | f off screen | u back | s skip"
                )
                self._overview(title, picks, help_text, EDIT_BUTTONS)
                action, click = self._wait_action(
                    {
                        ord("o"): "o",
                        ord("l"): "o",
                        ord("f"): "f",
                        ord("u"): "u",
                        ord("b"): "retry",
                    }
                )
                if action in ("u", "undo"):
                    raise _RedoPlayer
                if action == "retry":
                    continue
                if action == "o":
                    left_skipped = True
                    continue
                if action == "f":
                    point = self._pick_off_screen(title, picks, player_num)
                    if point is None:
                        continue
                    return PlayerPick((point,), out_of_frame=True)
                if action == "click" and click is not None:
                    refined = self._refine(self._to_frame_coords(click))
                    if refined is not None:
                        left_foot = refined
                continue

            in_progress = (left_foot,) if left_foot is not None else ()
            if left_foot is not None:
                buttons = SECOND_FOOT_BUTTONS
                help_text = (
                    f"P{player_num}/4 [2/2: RIGHT foot] | click sole | "
                    "r/o skip right | u undo left | s skip"
                )
                extra_keys = {
                    ord("r"): "skip_right",
                    ord("o"): "skip_right",
                    ord("u"): "u",
                    ord("b"): "retry",
                }
            else:
                buttons = RIGHT_ONLY_BUTTONS
                help_text = (
                    f"P{player_num}/4 [2/2: RIGHT foot, LEFT skipped] | "
                    "click sole | u undo | s skip"
                )
                extra_keys = {ord("u"): "u", ord("b"): "retry"}

            self._overview(
                title, picks, help_text, buttons, in_progress_feet=in_progress
            )
            action, click = self._wait_action(extra_keys)
            if action in ("u", "undo", "retry"):
                left_foot = None
                left_skipped = False
                continue
            if action == "skip_right" and left_foot is not None:
                return PlayerPick((left_foot,), one_foot=True, skipped_foot="right")
            if action == "click" and click is not None:
                refined = self._refine(self._to_frame_coords(click))
                if refined is None:
                    continue
                if left_skipped:
                    return PlayerPick((refined,), one_foot=True, skipped_foot="left")
                assert left_foot is not None
                if math.dist(left_foot, refined) < MIN_FOOT_SEPARATION_PX:
                    decision = self._confirm_close_feet(
                        title, picks, player_num, left_foot, refined
                    )
                    if decision == "retry":
                        continue
                    if decision == "undo":
                        left_foot = None
                        left_skipped = False
                        continue
                    midpoint = (
                        (left_foot[0] + refined[0]) / 2.0,
                        (left_foot[1] + refined[1]) / 2.0,
                    )
                    return PlayerPick((midpoint,), one_foot=True)
                return PlayerPick((left_foot, refined))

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


def _iter_candidate_times(
    video: Path,
    initial_times: Sequence[float],
    cache_dir: Path,
    *,
    step_s: float,
    replenish: bool,
) -> Iterator[float]:
    """Yield initial times first, then step through high-confidence shots if needed."""
    seen: set[float] = set()
    for t_s in initial_times:
        key = round(t_s, 3)
        if key not in seen:
            seen.add(key)
            yield t_s

    if not replenish:
        return

    shots = _scan_shots(video, 0.5, cache_dir)
    high_shots = [
        shot
        for shot in shots
        if cached_shot_calibration(video, shot, cache_dir).confidence == "high"
    ]
    anchor = max(initial_times) + step_s if initial_times else None
    all_candidates: list[float] = []
    for shot in high_shots:
        t_s = shot.start_s + 0.5
        if initial_times and shot.start_s <= max(initial_times) <= shot.end_s:
            t_s = max(t_s, max(initial_times) + step_s)
        while t_s <= shot.end_s - 0.5 + 1e-6:
            all_candidates.append(round(t_s, 3))
            t_s += step_s
    # If anchor skipped earlier times in shots, append them at the end as fallback.
    if anchor is not None:
        for shot in high_shots:
            t_s = shot.start_s + 0.5
            while t_s <= shot.end_s - 0.5 + 1e-6:
                all_candidates.append(round(t_s, 3))
                t_s += step_s

    for key in all_candidates:
        if key not in seen:
            seen.add(key)
            yield key


def _count_saved_annotations(video: Path, out_dir: Path) -> int:
    if not out_dir.exists():
        return 0
    return len(list(out_dir.glob(f"{video.stem}_t*.json")))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--times", default=None, help="comma-separated frame times in seconds")
    parser.add_argument(
        "--target-count",
        type=int,
        default=None,
        help="keep drawing new candidate frames until this many annotations are saved",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=1.0,
        help="step in seconds when drawing replacement candidate frames (default: 1.0)",
    )
    parser.add_argument("--out", type=Path, default=Path("datasets/annotations/feet"))
    parser.add_argument("--preview-dir", type=Path, default=Path("results/s2/feet_preview"))
    parser.add_argument("--cache-dir", type=Path, default=Path("results/s2/shot_calibration"))
    parser.add_argument("--overwrite", action="store_true", help="rewrite existing annotation files")
    args = parser.parse_args(argv)

    if args.times is None and args.target_count is None:
        parser.error("either --times or --target-count is required")

    video = args.video
    initial_times = parse_times(args.times) if args.times else ()
    info = probe(video)
    shared_windows: set[str] = set()

    saved_count = 0 if args.overwrite else _count_saved_annotations(video, args.out)
    if args.target_count is not None and saved_count >= args.target_count:
        print(f"already have {saved_count}/{args.target_count} annotations for {video.name}")
        return 0

    candidates = _iter_candidate_times(
        video,
        initial_times,
        args.cache_dir,
        step_s=args.step,
        replenish=args.target_count is not None,
    )
    for index, t_s in enumerate(candidates, start=1):
        if args.target_count is not None:
            progress = f"saved {saved_count}/{args.target_count} t={t_s:.1f}"
        else:
            progress = f"frame {index}/{len(initial_times)} t={t_s:.1f}"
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
            picks = _Picker(frame, progress, created_windows=shared_windows).run()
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
        saved_count += 1
        print(f"{progress}: saved {destination} and {preview}")
        if args.target_count is not None and saved_count >= args.target_count:
            print(f"reached target count {saved_count}/{args.target_count} for {video.name}")
            break
    _close_windows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
