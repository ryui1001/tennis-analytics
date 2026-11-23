#!/usr/bin/env python3
"""Render a top-down 2D court video from a run's ``players.csv``.

The video is a review aid: the court is drawn in metres (x across, y along,
origin at the net) and every ``tracked`` / ``predicted`` row becomes a player
marker with a short fading trail; a ``lost`` row draws nothing on the court —
an empty coordinate is never drawn as a guess. The timeline is the sorted set
of distinct timestamps in the CSV, one output frame each, so the video shows
exactly the data the tracker claims and nothing interpolated between it;
``--fps`` only sets the encoding rate. The static court and panel furniture
are pre-rendered once and copied per frame.
"""

import argparse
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
STATUS_COLOURS = {"tracked": (0, 200, 0), "predicted": (0, 220, 255), "lost": (0, 0, 255)}

TRAIL_FRAMES = 18
PLAYER_RADIUS_PX = 14
LINE_THICKNESS = 2
DEFAULT_TEAMS = {1: "A", 2: "A", 3: "B", 4: "B"}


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

    def px(self, x_m: float, y_m: float) -> tuple[int, int]:
        return (int(self.cx + x_m * self.scale), int(self.cy - y_m * self.scale))


def _build_background(proj: _Projector, width: int, height: int, title: str) -> np.ndarray:
    """The static frame: court, panels, header, legend and card furniture."""
    canvas = np.full((height, width, 3), COLOUR_RUNOFF, np.uint8)
    half_w = int(proj.court_w_px) // 2
    left_end = proj.cx - half_w - COURT_MARGIN_PX
    right_start = proj.cx + half_w + COURT_MARGIN_PX
    cv2.rectangle(canvas, (0, 0), (left_end - 1, height - 1), COLOUR_PANEL, -1)
    cv2.rectangle(canvas, (right_start, 0), (width - 1, height - 1), COLOUR_PANEL, -1)

    near_left = proj.px(-HALF_WIDTH_M, -HALF_LENGTH_M)
    far_right = proj.px(HALF_WIDTH_M, HALF_LENGTH_M)
    cv2.rectangle(canvas, near_left, far_right, COLOUR_INCOURT, -1)
    court_lines = (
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
    for p0, p1 in court_lines:
        cv2.line(canvas, proj.px(*p0), proj.px(*p1), COLOUR_LINE, LINE_THICKNESS, cv2.LINE_AA)
    cv2.line(
        canvas,
        proj.px(-HALF_WIDTH_M - NET_OVERHANG_M, 0.0),
        proj.px(HALF_WIDTH_M + NET_OVERHANG_M, 0.0),
        COLOUR_NET,
        LINE_THICKNESS,
        cv2.LINE_AA,
    )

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


def _draw_left_panel(frame: np.ndarray, t_s: float, frame_no: int, total: int) -> None:
    minutes, seconds = divmod(t_s, 60.0)
    centis = round((seconds - int(seconds)) * 100) % 100
    draw_text(frame, f"TIME: {int(minutes):02d}:{int(seconds):02d}.{centis:02d}", (24, 140), 0.8, COLOUR_WHITE)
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--players-csv", required=True, type=Path, help="players.csv from track_players.py")
    parser.add_argument("--out-mp4", required=True, type=Path, help="output MP4 path")
    parser.add_argument("--fps", type=float, default=30.0, help="frame rate (default: 30.0)")
    parser.add_argument(
        "--title", default=None, help="title to display (default: the run's directory or file stem)"
    )
    parser.add_argument("--width", type=int, default=1280, help="canvas width in px (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="canvas height in px (default: 720)")
    args = parser.parse_args(argv)

    if args.fps <= 0.0:
        raise SystemExit("--fps must be positive")
    if args.width <= 0 or args.height <= 0:
        raise SystemExit("--width and --height must be positive")
    title = args.title or args.players_csv.parent.name or args.players_csv.stem

    count = render(
        args.players_csv, args.out_mp4, fps=args.fps, width=args.width, height=args.height, title=title
    )
    print(f"wrote {count} frames at {args.fps} fps to {args.out_mp4}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
