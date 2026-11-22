"""End-to-end tests for the track ground-truth annotation CLI.

The shot scan and the shot calibration are pre-placed under ``--cache-dir``, so
the runs never touch the real scanner, the calibrator or a GPU. The warning
path is exercised by putting ``--time`` outside the pre-placed static shot: the
sample must still be written, because the acceptance evaluation is what skips
times outside the measured region.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from fixtures.synthetic_video import write_static_video

from tennis_analytics.court.calibration import Calibration, save_calibration
from tennis_analytics.track.annotation import (
    OcclusionMark,
    SwitchMark,
    TrackAnnotation,
    load_track_annotation,
    save_track_annotation,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "annotate_tracks.py"
FPS = 60.0
FRAMES = 360  # 6 s at 60 fps
SHOT = (1.0, 3.0)
FOUR_POINTS = "1:100,200|2:300,180|3:400,100|4:"
TEAMS = "1=A,2=A,3=B,4=B"


def _prepare(tmp_path: Path, *, shot: tuple[float, float] = SHOT) -> Path:
    video = tmp_path / "clip-60p.mp4"
    write_static_video(video, fps=FPS, frames=FRAMES)
    cache = tmp_path / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    start_s, end_s = shot
    entries = [
        {"start_s": start_s, "end_s": end_s, "duration_s": end_s - start_s, "stability_score": 0.9}
    ]
    (cache / f"{video.stem}_shots_step0.5.json").write_text(json.dumps(entries), encoding="utf-8")
    calibration = Calibration(
        H=np.array([[20.0, 0.0, 320.0], [0.0, 20.0, 240.0], [0.0, 0.0, 1.0]]),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1],
        k1=0.0,
        image_shape=(480, 640),
    )
    stem = f"{video.stem}_shot_{start_s:.1f}_{end_s:.1f}"
    save_calibration(calibration, cache / f"{stem}.json", video=video.name)
    return video


def _run(video: Path, out: Path, *extra: str) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        # the tree under test first: the subprocess must import THIS tree's library
        "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")]),
    }
    argv = [
        sys.executable,
        str(SCRIPT),
        "--video",
        str(video),
        "--out",
        str(out),
        "--cache-dir",
        str(video.parent / "cache"),
        *extra,
    ]
    return subprocess.run(argv, check=False, capture_output=True, text=True, env=env)


def _annotation(video: Path, out: Path) -> TrackAnnotation:
    return load_track_annotation(out / f"{video.stem}.json")


def test_script_appends_one_sample_per_run(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "ann"

    first = _run(video, out, "--time", "2.0", "--points", FOUR_POINTS, "--teams", TEAMS)
    assert first.returncode == 0, first.stderr
    ann = _annotation(video, out)
    assert ann.video == "clip-60p.mp4"
    assert ann.image_shape == (480, 640)  # filled from probe, not from the human
    assert [sample.t_s for sample in ann.samples] == [2.0]
    players = ann.samples[0].players
    assert [player.label for player in players] == ["1", "2", "3", "4"]
    assert [player.team for player in players] == ["A", "A", "B", "B"]
    assert players[0].contact_px == (100.0, 200.0)
    assert players[3].contact_px is None and not players[3].visible

    # the second run brings no --teams: the file's own mapping is inherited
    second = _run(
        video, out, "--time", "1.5", "--points", "1:110,205|2:305,185|3:405,105|4:500,90"
    )
    assert second.returncode == 0, second.stderr
    ann = _annotation(video, out)
    assert [sample.t_s for sample in ann.samples] == [1.5, 2.0]  # kept ascending
    assert [player.team for player in ann.samples[1].players] == ["A", "A", "B", "B"]
    assert all(player.contact_px is not None for player in ann.samples[0].players)


def test_first_run_requires_teams(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "ann"
    proc = _run(video, out, "--time", "2.0", "--points", FOUR_POINTS)
    assert proc.returncode != 0
    assert "teams" in proc.stdout + proc.stderr
    assert not (out / "clip-60p.json").exists()


def test_static_shot_outside_warns_but_writes(tmp_path: Path) -> None:
    video = _prepare(tmp_path)  # the only pre-placed shot is 1.0..3.0 s
    out = tmp_path / "ann"
    proc = _run(video, out, "--time", "5.0", "--points", FOUR_POINTS, "--teams", TEAMS)
    assert proc.returncode == 0, proc.stderr
    assert "warning" in proc.stdout + proc.stderr
    assert "5.0" in proc.stdout + proc.stderr
    ann = _annotation(video, out)
    assert [sample.t_s for sample in ann.samples] == [5.0]


def test_occlusion_and_switch_flags_append(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "ann"
    first = _run(
        video,
        out,
        "--add-occlusion",
        "2.2,2.8,4,foreground",
        "--add-switch",
        "2.5;1,2;オーバーレイ目視で手前2人が入れ替わった疑い",
    )
    assert first.returncode == 0, first.stderr
    ann = _annotation(video, out)
    assert ann.samples == ()
    assert [(mark.start_s, mark.end_s, mark.player_label, mark.kind) for mark in ann.occlusions] == [
        (2.2, 2.8, "4", "foreground")
    ]
    assert ann.switch_events[0].labels == ("1", "2")
    assert ann.switch_events[0].evidence == "オーバーレイ目視で手前2人が入れ替わった疑い"

    second = _run(
        video,
        out,
        "--add-occlusion",
        "1.2,1.7,2,player_overlap,選手が重なった",
        "--add-occlusion",
        "2.2,2.8,4,foreground",  # the same mark again: no duplicate
    )
    assert second.returncode == 0, second.stderr
    ann = _annotation(video, out)
    assert [(mark.start_s, mark.player_label) for mark in ann.occlusions] == [
        (1.2, "2"),
        (2.2, "4"),
    ]
    assert ann.occlusions[0].note == "選手が重なった"
    assert len(ann.switch_events) == 1
    # the marks written first are still there
    assert ann.occlusions[1].end_s == 2.8


def test_broken_points_string_is_refused(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "ann"
    not_numbers = _run(
        video, out, "--time", "2.0", "--points", "1:x,y|2:300,180|3:400,100|4:", "--teams", TEAMS
    )
    assert not_numbers.returncode != 0
    assert "points" in not_numbers.stdout + not_numbers.stderr

    missing_colon = _run(
        video, out, "--time", "2.0", "--points", "1 100,200|2:300,180", "--teams", TEAMS
    )
    assert missing_colon.returncode != 0

    three_players = _run(
        video, out, "--time", "2.0", "--points", "1:100,200|2:300,180|3:400,100", "--teams", TEAMS
    )
    assert three_players.returncode != 0
    assert "4 players" in three_players.stdout + three_players.stderr
    assert not (out / "clip-60p.json").exists()


def test_broken_mark_strings_are_refused(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "ann"
    backwards = _run(video, out, "--add-occlusion", "2.8,2.2,4,foreground")
    assert backwards.returncode != 0
    assert "start_t" in backwards.stdout + backwards.stderr

    bad_kind = _run(video, out, "--add-occlusion", "2.2,2.8,4,overlap")
    assert bad_kind.returncode != 0
    assert "kind" in bad_kind.stdout + bad_kind.stderr

    no_labels = _run(video, out, "--add-switch", "2.5;")
    assert no_labels.returncode != 0
    assert not (out / "clip-60p.json").exists()


def test_re_running_the_same_time_replaces_that_sample(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "ann"
    assert _run(video, out, "--time", "2.0", "--points", FOUR_POINTS, "--teams", TEAMS).returncode == 0
    second = _run(
        video,
        out,
        "--time",
        "2.0",
        "--points",
        "1:120,210|2:310,190|3:410,110|4:520,95",
    )
    assert second.returncode == 0, second.stderr
    ann = _annotation(video, out)
    assert [sample.t_s for sample in ann.samples] == [2.0]
    assert ann.samples[0].players[0].contact_px == (120.0, 210.0)
    assert "replaced" in second.stdout


def test_teams_contradicting_the_file_are_refused(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "ann"
    assert _run(video, out, "--time", "2.0", "--points", FOUR_POINTS, "--teams", TEAMS).returncode == 0
    proc = _run(
        video,
        out,
        "--time",
        "2.5",
        "--points",
        "1:100,200|2:300,180|3:400,100|4:",
        "--teams",
        "1=B,2=B,3=A,4=A",
    )
    assert proc.returncode != 0
    assert "teams" in proc.stdout + proc.stderr
    ann = _annotation(video, out)  # the file was left as it was
    assert [sample.t_s for sample in ann.samples] == [2.0]
    assert [player.team for player in ann.samples[0].players] == ["A", "A", "B", "B"]


def test_a_file_for_another_video_is_refused(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "ann"
    out.mkdir(parents=True, exist_ok=True)
    save_track_annotation(
        TrackAnnotation(
            video="elsewhere.mp4",
            image_shape=(480, 640),
            note="",
            samples=(),
            occlusions=(OcclusionMark(start_s=1.0, end_s=2.0, player_label="1", kind="foreground"),),
            switch_events=(SwitchMark(t_s=1.5, labels=("1", "2")),),
        ),
        out / f"{video.stem}.json",
    )
    proc = _run(video, out, "--add-occlusion", "2.2,2.8,1,foreground")
    assert proc.returncode != 0
    assert "elsewhere.mp4" in proc.stdout + proc.stderr
    ann = _annotation(video, out)
    assert len(ann.occlusions) == 1
