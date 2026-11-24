#!/usr/bin/env python3
"""Render a top-down 2D court video from a run's ``players.csv``.

The video is a review aid: the court is drawn in metres (x across, y along,
origin at the net) and every ``tracked`` / ``predicted`` row becomes a player
marker with a short fading trail; a ``lost`` row draws nothing on the court —
an empty coordinate is never drawn as a guess. Without ``--video`` the
timeline is the sorted set of distinct timestamps in the CSV, one output
frame each, so the video shows exactly the data the tracker claims and
nothing interpolated between it; ``--fps`` only sets the encoding rate.
With ``--video`` the source footage plays on the left of a fixed 1920x1080
canvas and the bird's-eye court sits on the right: output frames follow the
video frame by frame, each frame's time ``f / fps`` picks the nearest CSV
row per player (within 0.05 s, nothing close means lost), and ``--fps``
defaults to the video's own rate. The static court and panel furniture are
pre-rendered once and copied per frame.
"""

import argparse
import bisect
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.court.geometry import (
    HALF_LENGTH_M,
    HALF_SINGLES_WIDTH_M,
    HALF_WIDTH_M,
    SERVICE_LINE_Y_M,
)
from tennis_analytics.track.evaluate import load_players_csv
from tennis_analytics.track.output import TrackRow
from tennis_analytics.viz.overlay import PLAYER_COLOURS, draw_text

# The drawn world: a 15 m x 30 m window around the net centre, y up = far side.
WORLD_X_MIN_M, WORLD_X_MAX_M = -7.5, 7.5
WORLD_Y_MIN_M, WORLD_Y_MAX_M = -15.0, 15.0
WORLD_WIDTH_M = WORLD_X_MAX_M - WORLD_X_MIN_M
WORLD_HEIGHT_M = WORLD_Y_MAX_M - WORLD_Y_MIN_M
COURT_MARGIN_PX = 20
NET_OVERHANG_M = 0.9
CENTRE_MARK_M = 0.5

COLOUR_RUNOFF = (130, 70, 20)
COLOUR_INCOURT = (90, 40, 10)
COLOUR_LINE = (255, 255, 255)
COLOUR_NET = (200, 200, 200)
COLOUR_PANEL = (25, 25, 25)
COLOUR_WHITE = (255, 255, 255)
COLOUR_CARD = (45, 45, 45)
COLOUR_CARD_BORDER = (90, 90, 90)
STATUS_COLOURS = {"tracked": (0, 200, 0), "predicted": (0, 220, 255), "lost": (0, 0, 255)}

TRAIL_FRAMES = 18
PLAYER_RADIUS_PX = 14
LINE_THICKNESS = 2
DEFAULT_TEAMS = {1: "A", 2: "A", 3: "B", 4: "B"}

# The --video side-by-side canvas: raw footage left, bird's-eye court right.
SIDEBYSIDE_WIDTH, SIDEBYSIDE_HEIGHT = 1920, 1080
VIDEO_PANEL_X, VIDEO_PANEL_Y = 30, 115
VIDEO_PANEL_W, VIDEO_PANEL_H = 1360, 765
COURT_PANEL_X, COURT_PANEL_Y = 1410, 60
COURT_PANEL_W, COURT_PANEL_H = 480, 960
COURT_SCALE = COURT_PANEL_H / WORLD_HEIGHT_M  # 32.0 px/m
CARD_TOP, CARD_BOTTOM = 900, 1050
CARD_X0 = VIDEO_PANEL_X
CARD_WIDTH, CARD_GAP = 325, 20
SIDEBYSIDE_PLAYER_RADIUS_PX = 16
MATCH_TOLERANCE_S = 0.05

_COURT_LINES = (
    ((-HALF_WIDTH_M, -HALF_LENGTH_M), (HALF_WIDTH_M, -HALF_LENGTH_M)),  # baseline near
    ((-HALF_WIDTH_M, HALF_LENGTH_M), (HALF_WIDTH_M, HALF_LENGTH_M)),  # baseline far
    ((-HALF_WIDTH_M, -HALF_LENGTH_M), (-HALF_WIDTH_M, HALF_LENGTH_M)),  # doubles sideline left
    ((HALF_WIDTH_M, -HALF_LENGTH_M), (HALF_WIDTH_M, HALF_LENGTH_M)),  # doubles sideline right
    ((-HALF_SINGLES_WIDTH_M, -HALF_LENGTH_M), (-HALF_SINGLES_WIDTH_M, HALF_LENGTH_M)),
    ((HALF_SINGLES_WIDTH_M, -HALF_LENGTH_M), (HALF_SINGLES_WIDTH_M, HALF_LENGTH_M)),
    ((-HALF_SINGLES_WIDTH_M, -SERVICE_LINE_Y_M), (HALF_SINGLES_WIDTH_M, -SERVICE_LINE_Y_M)),
    ((-HALF_SINGLES_WIDTH_M, SERVICE_LINE_Y_M), (HALF_SINGLES_WIDTH_M, SERVICE_LINE_Y_M)),
    ((0.0, -SERVICE_LINE_Y_M), (0.0, SERVICE_LINE_Y_M)),  # centre service line
    ((0.0, -HALF_LENGTH_M), (0.0, -HALF_LENGTH_M + CENTRE_MARK_M)),  # centre mark near
    ((0.0, HALF_LENGTH_M), (0.0, HALF_LENGTH_M - CENTRE_MARK_M)),  # centre mark far
)


def _player_colour(player_id: int) -> tuple[int, int, int]:
    return PLAYER_COLOURS[(player_id - 1) % len(PLAYER_COLOURS)]


class _Projector:
    """Court metres -> canvas pixels for one canvas size."""

    def __init__(self, width: int, height: int) -> None:
        self.court_h_px = height - 2 * COURT_MARGIN_PX
        self.court_w_px = self.court_h_px * WORLD_WIDTH_M / WORLD_HEIGHT_M
        self.cx = width // 2
        self.cy = height // 2
        self.scale = self.court_h_px / WORLD_HEIGHT_M

    @classmethod
    def fixed(cls, cx: int, cy: int, scale: float) -> "_Projector":
        """A projector pinned to a panel centre instead of a whole canvas."""
        proj = cls.__new__(cls)
        proj.cx, proj.cy, proj.scale = cx, cy, scale
        proj.court_h_px = int(WORLD_HEIGHT_M * scale)
        proj.court_w_px = proj.court_h_px * WORLD_WIDTH_M / WORLD_HEIGHT_M
        return proj

    def px(self, x_m: float, y_m: float) -> tuple[int, int]:
        return (int(self.cx + x_m * self.scale), int(self.cy - y_m * self.scale))


def _draw_court(canvas: np.ndarray, proj: _Projector) -> None:
    """In-court rectangle, every court line and the net — one styling everywhere."""
    near_left = proj.px(-HALF_WIDTH_M, -HALF_LENGTH_M)
    far_right = proj.px(HALF_WIDTH_M, HALF_LENGTH_M)
    cv2.rectangle(canvas, near_left, far_right, COLOUR_INCOURT, -1)
    for p0, p1 in _COURT_LINES:
        cv2.line(canvas, proj.px(*p0), proj.px(*p1), COLOUR_LINE, LINE_THICKNESS, cv2.LINE_AA)
    cv2.line(
        canvas,
        proj.px(-HALF_WIDTH_M - NET_OVERHANG_M, 0.0),
        proj.px(HALF_WIDTH_M + NET_OVERHANG_M, 0.0),
        COLOUR_NET,
        LINE_THICKNESS,
        cv2.LINE_AA,
    )


def _build_background(proj: _Projector, width: int, height: int, title: str) -> np.ndarray:
    """The static frame: court, panels, header, legend and card furniture."""
    canvas = np.full((height, width, 3), COLOUR_RUNOFF, np.uint8)
    half_w = int(proj.court_w_px) // 2
    left_end = proj.cx - half_w - COURT_MARGIN_PX
    right_start = proj.cx + half_w + COURT_MARGIN_PX
    cv2.rectangle(canvas, (0, 0), (left_end - 1, height - 1), COLOUR_PANEL, -1)
    cv2.rectangle(canvas, (right_start, 0), (width - 1, height - 1), COLOUR_PANEL, -1)

    _draw_court(canvas, proj)

    draw_text(canvas, "TENNIS 2D TRACKING", (24, 48), 0.9, COLOUR_WHITE)
    draw_text(canvas, title[:34], (24, 84), 0.7, (200, 200, 200))
    for offset, state in enumerate(("tracked", "predicted", "lost")):
        colour = STATUS_COLOURS[state]
        y = 240 + offset * 32
        cv2.circle(canvas, (32, y - 6), 7, colour, -1)
        draw_text(canvas, state.upper(), (50, y), 0.6, colour)

    for card, player_id in enumerate((1, 2, 3, 4)):
        top = _card_top(card, height)
        colour = _player_colour(player_id)
        cv2.circle(canvas, (right_start + 26, top + 26), PLAYER_RADIUS_PX, colour, -1)
        draw_text(canvas, str(player_id), (right_start + 21, top + 33), 0.6, (0, 0, 0))
        team = DEFAULT_TEAMS[player_id]
        draw_text(canvas, f"Player {player_id} (Team {team})", (right_start + 48, top + 32), 0.6, colour)
    return canvas


def _card_top(card: int, height: int) -> int:
    return 10 + card * ((height - 20) // 4)


def _in_world(x_m: float | None, y_m: float | None) -> bool:
    if x_m is None or y_m is None:
        return False
    return WORLD_X_MIN_M <= x_m <= WORLD_X_MAX_M and WORLD_Y_MIN_M <= y_m <= WORLD_Y_MAX_M


def _draw_trail(frame: np.ndarray, trail: deque[tuple[int, int]], colour: tuple[int, int, int]) -> None:
    points = list(trail)
    for index in range(1, len(points)):
        fade = index / len(points)
        dim = tuple(int(channel * fade) for channel in colour)
        cv2.line(frame, points[index - 1], points[index], dim, LINE_THICKNESS, cv2.LINE_AA)


def _draw_player(frame: np.ndarray, row: TrackRow, proj: _Projector) -> None:
    if row.track_state not in ("tracked", "predicted") or not _in_world(row.x_m, row.y_m):
        return
    centre = proj.px(float(row.x_m), float(row.y_m))
    colour = _player_colour(row.player_id)
    if row.track_state == "tracked":
        cv2.circle(frame, centre, PLAYER_RADIUS_PX, colour, -1, cv2.LINE_AA)
        cv2.circle(frame, centre, PLAYER_RADIUS_PX, COLOUR_WHITE, 2, cv2.LINE_AA)
        label = f"{row.player_id}{row.team}"
    else:  # a prediction is a ring: the claim is weaker, draw it weaker
        cv2.circle(frame, centre, PLAYER_RADIUS_PX, colour, 2, cv2.LINE_AA)
        label = "P"
    ((tw, th), _) = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(
        frame,
        label,
        (centre[0] - tw // 2, centre[1] + th // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )


def _format_time(t_s: float) -> str:
    """Seconds -> ``mm:ss.ff`` for the on-screen clocks."""
    minutes, seconds = divmod(t_s, 60.0)
    centis = round((seconds - int(seconds)) * 100) % 100
    return f"{int(minutes):02d}:{int(seconds):02d}.{centis:02d}"


def _draw_left_panel(frame: np.ndarray, t_s: float, frame_no: int, total: int) -> None:
    draw_text(frame, f"TIME: {_format_time(t_s)}", (24, 140), 0.8, COLOUR_WHITE)
    draw_text(frame, f"FRAME: {frame_no} / {total}", (24, 172), 0.6, (200, 200, 200))


def _draw_cards(frame: np.ndarray, right_start: int, height: int, rows_by_id: dict[int, TrackRow]) -> None:
    for card, player_id in enumerate((1, 2, 3, 4)):
        top = _card_top(card, height)
        row = rows_by_id.get(player_id)
        if row is None or row.track_state not in ("tracked", "predicted", "lost"):
            state = "lost"
        else:
            state = row.track_state
        draw_text(frame, state.upper(), (right_start + 16, top + 70), 0.6, STATUS_COLOURS[state])
        if _in_world(row.x_m if row else None, row.y_m if row else None):
            position = f"X: {row.x_m:+.2f} m, Y: {row.y_m:+.2f} m"
        else:
            position = "X: --, Y: --"
        draw_text(frame, position, (right_start + 16, top + 100), 0.55, (220, 220, 220))
        confidence = row.confidence if row is not None else 0.0
        draw_text(frame, f"Conf: {confidence:.2f}", (right_start + 16, top + 130), 0.55, (220, 220, 220))


def _build_side_by_side_background() -> np.ndarray:
    """Static furniture of the 1920x1080 review canvas: header, court, cards."""
    canvas = np.full((SIDEBYSIDE_HEIGHT, SIDEBYSIDE_WIDTH, 3), COLOUR_PANEL, np.uint8)
    draw_text(canvas, "TENNIS 2D TRACKING REVIEW", (30, 48), 1.0, COLOUR_WHITE)

    court_end = (COURT_PANEL_X + COURT_PANEL_W - 1, COURT_PANEL_Y + COURT_PANEL_H - 1)
    cv2.rectangle(canvas, (COURT_PANEL_X, COURT_PANEL_Y), court_end, COLOUR_RUNOFF, -1)
    proj = _Projector.fixed(
        COURT_PANEL_X + COURT_PANEL_W // 2, COURT_PANEL_Y + COURT_PANEL_H // 2, COURT_SCALE
    )
    _draw_court(canvas, proj)

    for card, player_id in enumerate((1, 2, 3, 4)):
        left = CARD_X0 + card * (CARD_WIDTH + CARD_GAP)
        card_end = (left + CARD_WIDTH - 1, CARD_BOTTOM - 1)
        cv2.rectangle(canvas, (left, CARD_TOP), card_end, COLOUR_CARD, -1)
        cv2.rectangle(canvas, (left, CARD_TOP), card_end, COLOUR_CARD_BORDER, 1)
        colour = _player_colour(player_id)
        cv2.circle(canvas, (left + 26, CARD_TOP + 26), 12, colour, -1)
        draw_text(canvas, str(player_id), (left + 21, CARD_TOP + 31), 0.5, (0, 0, 0))
        team = DEFAULT_TEAMS[player_id]
        name = f"Player {player_id} (Team {team})"
        draw_text(canvas, name, (left + 48, CARD_TOP + 32), 0.6, colour)
    return canvas


def _draw_player_side_by_side(frame: np.ndarray, row: TrackRow, proj: _Projector) -> None:
    if row.track_state not in ("tracked", "predicted") or not _in_world(row.x_m, row.y_m):
        return
    centre = proj.px(float(row.x_m), float(row.y_m))
    colour = _player_colour(row.player_id)
    label = f"{row.player_id}{row.team}"
    if row.track_state == "tracked":
        cv2.circle(frame, centre, SIDEBYSIDE_PLAYER_RADIUS_PX, colour, -1, cv2.LINE_AA)
        cv2.circle(frame, centre, SIDEBYSIDE_PLAYER_RADIUS_PX, COLOUR_WHITE, 2, cv2.LINE_AA)
    else:  # a prediction is a ring with a white halo: the claim is weaker
        cv2.circle(frame, centre, SIDEBYSIDE_PLAYER_RADIUS_PX, colour, 2, cv2.LINE_AA)
        cv2.circle(frame, centre, SIDEBYSIDE_PLAYER_RADIUS_PX + 3, COLOUR_WHITE, 1, cv2.LINE_AA)
        label = f"{label}P"
    ((tw, th), _) = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.putText(
        frame,
        label,
        (centre[0] - tw // 2, centre[1] + th // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )


def _draw_cards_side_by_side(frame: np.ndarray, rows_by_id: dict[int, TrackRow | None]) -> None:
    for card, player_id in enumerate((1, 2, 3, 4)):
        left = CARD_X0 + card * (CARD_WIDTH + CARD_GAP)
        row = rows_by_id.get(player_id)
        if row is None or row.track_state not in STATUS_COLOURS:
            state = "lost"
        else:
            state = row.track_state
        draw_text(frame, state.upper(), (left + 16, CARD_TOP + 70), 0.6, STATUS_COLOURS[state])
        if row is not None and _in_world(row.x_m, row.y_m):
            position = f"X: {row.x_m:+.2f}m Y: {row.y_m:+.2f}m"
        else:
            position = "X: -- Y: --"
        draw_text(frame, position, (left + 16, CARD_TOP + 100), 0.55, (220, 220, 220))


def _rows_by_player_time(rows: list[TrackRow]) -> dict[int, tuple[list[float], list[TrackRow]]]:
    """Per-player time-sorted tables, ready for nearest-time lookup."""
    by_player: dict[int, list[TrackRow]] = {}
    for row in rows:
        by_player.setdefault(row.player_id, []).append(row)
    tables: dict[int, tuple[list[float], list[TrackRow]]] = {}
    for player_id, player_rows in by_player.items():
        player_rows.sort(key=lambda row: row.t)
        tables[player_id] = ([row.t for row in player_rows], player_rows)
    return tables


def _row_at(
    tables: dict[int, tuple[list[float], list[TrackRow]]], player_id: int, t_s: float
) -> TrackRow | None:
    """The player's row nearest ``t_s``, or ``None`` when nothing is within tolerance."""
    entry = tables.get(player_id)
    if entry is None:
        return None
    times, player_rows = entry
    index = bisect.bisect_left(times, t_s)
    best: TrackRow | None = None
    best_dt = float("inf")
    for candidate in (index - 1, index):
        if 0 <= candidate < len(times):
            dt = abs(times[candidate] - t_s)
            if dt < best_dt:
                best_dt = dt
                best = player_rows[candidate]
    if best is not None and best_dt <= MATCH_TOLERANCE_S:
        return best
    return None


def _timeline(rows: list[TrackRow]) -> list[float]:
    return sorted({row.t for row in rows})


def render(players_csv: Path, out_mp4: Path, *, fps: float, width: int, height: int, title: str) -> int:
    """Write the 2D tracking video and return the number of frames written."""
    rows = list(load_players_csv(players_csv))
    if not rows:
        raise SystemExit(f"{players_csv}: no rows to render")
    timeline = _timeline(rows)
    by_time: dict[float, dict[int, TrackRow]] = {}
    for row in rows:
        by_time.setdefault(row.t, {})[row.player_id] = row

    proj = _Projector(width, height)
    background = _build_background(proj, width, height, title)
    right_start = proj.cx + int(proj.court_w_px) // 2 + COURT_MARGIN_PX
    trails: dict[int, deque[tuple[int, int]]] = {pid: deque(maxlen=TRAIL_FRAMES) for pid in (1, 2, 3, 4)}

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise SystemExit(f"cannot open a video writer for {out_mp4}")
    try:
        for index, t_s in enumerate(timeline, start=1):
            rows_by_id = by_time[t_s]
            frame = background.copy()
            drawn: set[int] = set()
            for player_id, row in rows_by_id.items():
                if row.track_state in ("tracked", "predicted") and _in_world(row.x_m, row.y_m):
                    trails[player_id].append(proj.px(float(row.x_m), float(row.y_m)))
                    drawn.add(player_id)
            for player_id, trail in trails.items():
                # a player who is not drawn lets their trail age out, so a
                # lost player leaves nothing behind rather than a last-known dot
                if player_id not in drawn and trail:
                    trail.popleft()
                _draw_trail(frame, trail, _player_colour(player_id))
            for row in rows_by_id.values():
                _draw_player(frame, row, proj)
            _draw_left_panel(frame, t_s, index, len(timeline))
            _draw_cards(frame, right_start, height, rows_by_id)
            writer.write(frame)
    finally:
        writer.release()
    if not out_mp4.is_file():
        raise SystemExit(f"the video writer produced no file at {out_mp4}")
    return len(timeline)


def render_with_video(
    players_csv: Path, video: Path, out_mp4: Path, *, fps: float | None, title: str
) -> tuple[int, float]:
    """Write the side-by-side review video; returns frames written and the fps used.

    The output plays the source footage frame by frame: frame ``f`` sits at
    ``t_s = f / fps`` and each player shows the CSV row nearest that time,
    within ``MATCH_TOLERANCE_S``; nothing close, or a ``lost`` row, is lost.
    """
    rows = list(load_players_csv(players_csv))
    if not rows:
        raise SystemExit(f"{players_csv}: no rows to render")
    tables = _rows_by_player_time(rows)

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise SystemExit(f"cannot open the source video {video}")
    if fps is None:
        video_fps = float(capture.get(cv2.CAP_PROP_FPS))
        fps = video_fps if video_fps > 0 else 30.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    proj = _Projector.fixed(
        COURT_PANEL_X + COURT_PANEL_W // 2, COURT_PANEL_Y + COURT_PANEL_H // 2, COURT_SCALE
    )
    background = _build_side_by_side_background()
    trails: dict[int, deque[tuple[int, int]]] = {pid: deque(maxlen=TRAIL_FRAMES) for pid in (1, 2, 3, 4)}

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (SIDEBYSIDE_WIDTH, SIDEBYSIDE_HEIGHT)
    )
    if not writer.isOpened():
        capture.release()
        raise SystemExit(f"cannot open a video writer for {out_mp4}")
    written = 0
    try:
        while True:
            ok, raw = capture.read()
            if not ok:
                break
            t_s = written / fps
            frame = background.copy()
            resized = cv2.resize(raw, (VIDEO_PANEL_W, VIDEO_PANEL_H))
            frame[
                VIDEO_PANEL_Y : VIDEO_PANEL_Y + VIDEO_PANEL_H,
                VIDEO_PANEL_X : VIDEO_PANEL_X + VIDEO_PANEL_W,
            ] = resized
            cv2.rectangle(
                frame,
                (VIDEO_PANEL_X, VIDEO_PANEL_Y),
                (VIDEO_PANEL_X + VIDEO_PANEL_W - 1, VIDEO_PANEL_Y + VIDEO_PANEL_H - 1),
                COLOUR_WHITE,
                1,
            )
            rows_by_id = {pid: _row_at(tables, pid, t_s) for pid in (1, 2, 3, 4)}
            drawn: set[int] = set()
            for player_id, row in rows_by_id.items():
                if (
                    row is not None
                    and row.track_state in ("tracked", "predicted")
                    and _in_world(row.x_m, row.y_m)
                ):
                    trails[player_id].append(proj.px(float(row.x_m), float(row.y_m)))
                    drawn.add(player_id)
            for player_id, trail in trails.items():
                # a player who is not drawn lets their trail age out, so a
                # lost player leaves nothing behind rather than a last-known dot
                if player_id not in drawn and trail:
                    trail.popleft()
                _draw_trail(frame, trail, _player_colour(player_id))
            for row in rows_by_id.values():
                if row is not None:
                    _draw_player_side_by_side(frame, row, proj)
            _draw_cards_side_by_side(frame, rows_by_id)
            draw_text(
                frame,
                f"{title[:40]} | TIME: {_format_time(t_s)} | FRAME: {written} / {total_frames}",
                (30, 85),
                0.65,
                (180, 180, 180),
            )
            writer.write(frame)
            written += 1
    finally:
        capture.release()
        writer.release()
    if not out_mp4.is_file():
        raise SystemExit(f"the video writer produced no file at {out_mp4}")
    return written, fps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players-csv", required=True, type=Path, help="players.csv from track_players.py")
    parser.add_argument("--out-mp4", required=True, type=Path, help="output MP4 path")
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="frame rate (default: the source video's fps with --video, else 30.0)",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="source video MP4 played beside the court on a fixed 1920x1080 canvas",
    )
    parser.add_argument(
        "--title", default=None, help="title to display (default: the run's directory or file stem)"
    )
    parser.add_argument("--width", type=int, default=1280, help="canvas width in px (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="canvas height in px (default: 720)")
    args = parser.parse_args(argv)

    if args.fps is not None and args.fps <= 0.0:
        raise SystemExit("--fps must be positive")
    title = args.title or args.players_csv.parent.name or args.players_csv.stem

    if args.video is not None:
        count, fps = render_with_video(
            args.players_csv, args.video, args.out_mp4, fps=args.fps, title=title
        )
    else:
        if args.width <= 0 or args.height <= 0:
            raise SystemExit("--width and --height must be positive")
        fps = args.fps if args.fps is not None else 30.0
        count = render(
            args.players_csv, args.out_mp4, fps=fps, width=args.width, height=args.height, title=title
        )
    print(f"wrote {count} frames at {fps} fps to {args.out_mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
