"""End-to-end tests for the top-down 2D renderer ``scripts/render_2d_court.py``.

The tracks are written through ``write_tracking_results`` so the CLI eats
exactly what ``track_players.py`` produces, and the rendered MP4 is read back
frame by frame. The contract the tests pin down: one output frame per
distinct timestamp in ``players.csv``, at the requested frame rate, on the
requested canvas.
"""

import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from fixtures.synthetic_video import write_static_video

from tennis_analytics.track.output import TrackingResult, TrackRow, write_tracking_results

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "render_2d_court.py"
FPS = 30.0
N_TIMESTAMPS = 45  # 1.5 s at 30 fps


def _write_players(path: Path) -> Path:
    """Four players over ``N_TIMESTAMPS`` grid times, covering every state.

    Players 1 and 2 stay ``tracked`` (1 walks across the court), player 3
    turns ``predicted`` for the last third, and player 4 goes ``lost`` —
    empty coordinates — for the second half.
    """
    rows: list[TrackRow] = []
    for index in range(N_TIMESTAMPS):
        t = index / FPS
        rows.append(
            TrackRow(
                t=t,
                player_id=1,
                team="A",
                x_m=-4.0 + 8.0 * index / (N_TIMESTAMPS - 1),
                y_m=-10.0,
                confidence=0.9,
                track_state="tracked",
            )
        )
        rows.append(
            TrackRow(
                t=t,
                player_id=2,
                team="A",
                x_m=-2.0,
                y_m=-8.0 + 0.05 * index,
                confidence=0.85,
                track_state="tracked",
            )
        )
        predicted = index >= N_TIMESTAMPS * 2 // 3
        rows.append(
            TrackRow(
                t=t,
                player_id=3,
                team="B",
                x_m=2.0,
                y_m=8.0,
                confidence=0.4 if predicted else 0.8,
                track_state="predicted" if predicted else "tracked",
            )
        )
        lost = index >= N_TIMESTAMPS // 2
        rows.append(
            TrackRow(
                t=t,
                player_id=4,
                team="B",
                x_m=None if lost else 4.0,
                y_m=None if lost else 10.0,
                confidence=0.0 if lost else 0.8,
                track_state="lost" if lost else "tracked",
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    write_tracking_results(TrackingResult(rows=tuple(rows), quality={}), path)
    return path


def _run(players_csv: Path, out_mp4: Path, *extra: str) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        # the tree under test first: the subprocess must import THIS tree's library
        "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")]),
    }
    argv = [
        sys.executable,
        str(SCRIPT),
        "--players-csv",
        str(players_csv),
        "--out-mp4",
        str(out_mp4),
        *extra,
    ]
    return subprocess.run(argv, check=False, capture_output=True, text=True, env=env)


def _read_frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


def test_renders_one_frame_per_timestamp(tmp_path: Path) -> None:
    players = _write_players(tmp_path / "final" / "clip-30p" / "players.csv")
    out = tmp_path / "viz" / "clip-30p_2d.mp4"
    proc = _run(players, out, "--fps", "30.0")
    assert proc.returncode == 0, proc.stderr
    assert out.is_file()
    assert out.stat().st_size > 0

    frames = _read_frames(out)
    assert len(frames) == N_TIMESTAMPS
    assert frames[0].shape == (720, 1280, 3)


def test_custom_canvas_title_and_fps_are_applied(tmp_path: Path) -> None:
    players = _write_players(tmp_path / "final" / "clip-30p" / "players.csv")
    out = tmp_path / "viz" / "small.mp4"
    proc = _run(
        players, out, "--fps", "15.0", "--width", "960", "--height", "540", "--title", "My Match"
    )
    assert proc.returncode == 0, proc.stderr

    capture = cv2.VideoCapture(str(out))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    assert (width, height) == (960, 540)
    assert fps == 15.0
    # the timeline comes from the CSV, not from the frame rate
    assert len(_read_frames(out)) == N_TIMESTAMPS


def test_video_mode_plays_footage_beside_the_court(tmp_path: Path) -> None:
    """``--video`` switches to the 1920x1080 side-by-side review layout.

    The output follows the source video frame by frame at the video's own
    rate (no ``--fps`` is passed here), so the frame count matches the
    footage and the canvas is fixed at 1920x1080.
    """
    players = _write_players(tmp_path / "final" / "clip-30p" / "players.csv")
    video = tmp_path / "raw" / "clip.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    write_static_video(video, fps=FPS, frames=N_TIMESTAMPS)
    out = tmp_path / "viz" / "side_by_side.mp4"

    proc = _run(players, out, "--video", str(video))
    assert proc.returncode == 0, proc.stderr
    assert out.is_file()
    assert out.stat().st_size > 0

    capture = cv2.VideoCapture(str(out))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    assert fps == FPS  # the rate comes from the video when --fps is not passed

    frames = _read_frames(out)
    assert len(frames) == N_TIMESTAMPS
    assert frames[0].shape == (1080, 1920, 3)

    first = frames[0]
    # right panel: the court's runoff surface is painted where the court sits
    court_panel = first[60:1020, 1410:1890]
    runoff = np.array([130, 70, 20], np.int16)
    distance = np.abs(court_panel.astype(np.int16) - runoff).max(axis=2)
    assert (distance <= 40).any(), "the right-hand court panel has no runoff surface"
    # left panel: the raw footage is pasted, not the empty panel background
    video_panel = first[115:880, 30:1390]
    assert video_panel.mean() > 50.0, "the left-hand video panel looks empty"


def test_lost_players_trail_ages_off_the_court(tmp_path: Path) -> None:
    """A lost player leaves nothing behind: no marker, no orphan trail dot."""
    rows: list[TrackRow] = []
    for index in range(60):
        t = index / FPS
        lost = index >= 30  # 30 lost frames, more than the 18-frame trail
        rows.append(
            TrackRow(
                t=t,
                player_id=1,
                team="A",
                x_m=None if lost else 0.0,
                y_m=None if lost else -10.0,
                confidence=0.0 if lost else 0.9,
                track_state="lost" if lost else "tracked",
            )
        )
        rows.append(
            TrackRow(
                t=t,
                player_id=2,
                team="A",
                x_m=-2.0,
                y_m=-3.0,
                confidence=0.85,
                track_state="tracked",
            )
        )
    players = tmp_path / "final" / "clip-30p" / "players.csv"
    players.parent.mkdir(parents=True, exist_ok=True)
    write_tracking_results(TrackingResult(rows=tuple(rows), quality={}), players)
    out = tmp_path / "viz" / "age.mp4"
    proc = _run(players, out, "--fps", "30.0")
    assert proc.returncode == 0, proc.stderr

    frames = _read_frames(out)
    last = frames[-1]
    # the court window only: the right-panel badge is player 1's colour too
    court = last[20:700, 470:810]
    # Tolerance 60: a player dot survives mp4v compression within ~35 of its
    # colour, while every court surface (navy, teal, white line) stays 175+ away.
    colour = np.array([80, 220, 255], np.int16)  # player 1, BGR
    distance = np.abs(court.astype(np.int16) - colour).max(axis=2)
    assert not (distance <= 60).any(), "player 1's colour still paints the court after going lost"
    # player 2, still tracked, must remain visible
    colour_2 = np.array([255, 160, 80], np.int16)
    distance_2 = np.abs(court.astype(np.int16) - colour_2).max(axis=2)
    assert (distance_2 <= 60).any(), "the tracked player 2 vanished from the court"


def test_missing_required_argument_exits_nonzero(tmp_path: Path) -> None:
    players = _write_players(tmp_path / "final" / "clip-30p" / "players.csv")
    out = tmp_path / "viz" / "never.mp4"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")]),
    }
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--players-csv", str(players)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode != 0
    assert "--out-mp4" in proc.stderr
    assert not out.exists()


def test_video_mode_start_stop_and_max_fps_preserve_real_time(tmp_path: Path) -> None:
    """``--start-s``, ``--stop-s``, and ``--max-fps`` keep real-time alignment."""
    fps_src = 60.0
    n_src = 120  # 2.0 s at 60 fps
    rows: list[TrackRow] = []
    for index in range(n_src):
        t = index / fps_src
        rows.append(
            TrackRow(
                t=t,
                player_id=1,
                team="A",
                x_m=0.0,
                y_m=-10.0,
                confidence=0.9,
                track_state="tracked",
            )
        )
    players = tmp_path / "final" / "clip-60p" / "players.csv"
    players.parent.mkdir(parents=True, exist_ok=True)
    write_tracking_results(TrackingResult(rows=tuple(rows), quality={}), players)

    video = tmp_path / "raw" / "clip60.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    write_static_video(video, fps=fps_src, frames=n_src)
    out = tmp_path / "viz" / "clipped_30.mp4"

    proc = _run(
        players,
        out,
        "--video",
        str(video),
        "--start-s",
        "0.5",
        "--stop-s",
        "1.5",
        "--max-fps",
        "30.0",
    )
    assert proc.returncode == 0, proc.stderr
    capture = cv2.VideoCapture(str(out))
    out_fps = float(capture.get(cv2.CAP_PROP_FPS))
    capture.release()
    assert out_fps == 30.0
    frames = _read_frames(out)
    # 1.0 s window [0.5, 1.5] at 30 fps -> 30 or 31 frames
    assert 29 <= len(frames) <= 32


def test_deep_baseline_player_drawn_in_world_and_on_cards(tmp_path: Path) -> None:
    """A player at |y| = 16.5 m is inside the expanded 2D world and shown on cards."""
    rows = [
        TrackRow(
            t=index / FPS,
            player_id=1,
            team="A",
            x_m=0.0,
            y_m=-16.5,
            confidence=0.9,
            track_state="tracked",
        )
        for index in range(10)
    ]
    players = tmp_path / "final" / "deep" / "players.csv"
    players.parent.mkdir(parents=True, exist_ok=True)
    write_tracking_results(TrackingResult(rows=tuple(rows), quality={}), players)
    out = tmp_path / "viz" / "deep.mp4"

    proc = _run(players, out, "--fps", "30.0")
    assert proc.returncode == 0, proc.stderr

    frames = _read_frames(out)
    assert len(frames) == 10
    first = frames[0]
    # Player 1 colour (BGR: 80, 220, 255) must appear inside the court panel
    court = first[20:700, 470:810]
    colour = np.array([80, 220, 255], np.int16)
    distance = np.abs(court.astype(np.int16) - colour).max(axis=2)
    assert (distance <= 60).any(), "deep baseline player at y=-16.5m was clipped off 2D court"


def test_video_mode_with_observations_overlay(tmp_path: Path) -> None:
    """``--observations`` overlays BBox and contact points on the raw video panel."""
    players = _write_players(tmp_path / "final" / "clip-30p" / "players.csv")
    video = tmp_path / "raw" / "clip.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    write_static_video(video, fps=FPS, frames=15)

    obs_csv = tmp_path / "obs" / "observations.csv"
    obs_csv.parent.mkdir(parents=True, exist_ok=True)
    obs_csv.write_text(
        "t,det_index,shot,x0,y0,x1,y1,contact_u,contact_v,x_m,y_m,confidence,contact_conf,"
        "height_m,width_m,shirt_h,shirt_s,shirt_v,short_h,short_s,short_v,shoe_h,shoe_s,shoe_v\n"
        "0.000,0,0.000,100.0,100.0,160.0,260.0,130.0,255.0,0.0,-10.0,0.9,0.8,"
        "1.75,0.45,10,200,200,100,200,100,50,100,100\n",
        encoding="utf-8",
    )
    out = tmp_path / "viz" / "with_obs.mp4"
    proc = _run(players, out, "--video", str(video), "--observations", str(obs_csv))
    assert proc.returncode == 0, proc.stderr
    assert out.is_file() and out.stat().st_size > 0
