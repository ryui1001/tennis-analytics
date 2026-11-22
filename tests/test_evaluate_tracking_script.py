"""End-to-end tests for the S3 acceptance CLI ``scripts/evaluate_tracking.py``.

The shot scan, the calibration and the drift track are pre-placed under
``--cache-dir`` (the ``export_observations`` test style), so the runs never
scan, calibrate or measure drift: the only real decoding is the overlay
frames. Ground truth is written through ``save_track_annotation`` and the
tracks through ``write_tracking_results``, so the CLI eats exactly what the
real producers write.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from fixtures.synthetic_video import write_static_video

from tennis_analytics.court.calibration import Calibration, save_calibration
from tennis_analytics.pose.shot_calibration import save_drift_track
from tennis_analytics.track.annotation import (
    OcclusionMark,
    SwitchMark,
    TrackAnnotation,
    TrackSample,
    TrackSamplePlayer,
    save_track_annotation,
)
from tennis_analytics.track.output import TrackingResult, TrackRow, write_tracking_results
from tennis_analytics.video.drift import DriftSample

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "evaluate_tracking.py"
FPS = 60.0
FRAMES = 360  # 6 s at 60 fps
SHOT = (1.0, 3.0)

# H maps court metres -> pixels as u = 20x + 320, v = 20y + 240 (k1 = 0),
# so these clicks invert to +-11 m / +-7 m — pairs far outside the 1.5 m gate.
TRUTH_PX = {"1": (100.0, 100.0), "2": (540.0, 100.0), "3": (100.0, 380.0), "4": (540.0, 380.0)}
TRUTH_M = {
    label: ((u - 320.0) / 20.0, (v - 240.0) / 20.0) for label, (u, v) in TRUTH_PX.items()
}
TEAMS = {"1": "A", "2": "A", "3": "B", "4": "B"}


def _prepare(tmp_path: Path) -> Path:
    video = tmp_path / "clip-60p.mp4"
    write_static_video(video, fps=FPS, frames=FRAMES)
    cache = tmp_path / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    start_s, end_s = SHOT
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
    samples = [
        DriftSample(t_s=t_s, matrix=np.eye(3), ok=True) for t_s in (start_s, 2.0, end_s)
    ]
    save_drift_track(samples, cache / f"{stem}_drift.json", video=video.name, anchor_t=2.0, step_s=0.3)
    return video


def _write_annotation(
    path: Path,
    *,
    video_name: str = "clip-60p.mp4",
    times: tuple[float, ...] = (2.0, 2.5),
    occlusions: tuple[OcclusionMark, ...] = (),
    switches: tuple[SwitchMark, ...] = (),
) -> Path:
    annotation = TrackAnnotation(
        video=video_name,
        image_shape=(480, 640),
        note="合成正解",
        samples=tuple(
            TrackSample(
                t_s=t_s,
                players=tuple(
                    TrackSamplePlayer(
                        label=label, team=TEAMS[label], contact_px=TRUTH_PX[label], visible=True
                    )
                    for label in sorted(TRUTH_PX)
                ),
            )
            for t_s in times
        ),
        occlusions=occlusions,
        switch_events=switches,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    save_track_annotation(annotation, path)
    return path


def _rows_at(t_s: float, *, swapped: bool) -> list[TrackRow]:
    id_of = {"1": 2, "2": 1, "3": 3, "4": 4} if swapped else {k: int(k) for k in TEAMS}
    return [
        TrackRow(
            t=t_s,
            player_id=id_of[label],
            team=TEAMS[label],
            x_m=TRUTH_M[label][0],
            y_m=TRUTH_M[label][1],
            confidence=0.9,
            track_state="tracked",
        )
        for label in sorted(TRUTH_PX)
    ]


def _write_players(path: Path, *, swap_at: float | None = None) -> Path:
    rows = _rows_at(2.0, swapped=swap_at == 2.0) + _rows_at(2.5, swapped=swap_at == 2.5)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_tracking_results(TrackingResult(rows=tuple(rows), quality={}), path)
    return path


def _run(
    players_csv: Path, annotation: Path, out: Path, *extra: str
) -> subprocess.CompletedProcess:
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
        "--annotation",
        str(annotation),
        "--cache-dir",
        str(players_csv.parents[2] / "cache"),
        "--out-dir",
        str(out),
        *extra,
    ]
    return subprocess.run(argv, check=False, capture_output=True, text=True, env=env)


def _metrics(result_dir: Path) -> dict:
    return json.loads((result_dir / "metrics.json").read_text(encoding="utf-8"))


def test_script_writes_metrics_and_overlays(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    players = _write_players(tmp_path / "final" / "clip-60p" / "players.csv")
    annotation = _write_annotation(
        tmp_path / "ann" / "clip-60p.json",
        occlusions=(OcclusionMark(start_s=2.1, end_s=2.3, player_label="1", kind="player_overlap"),),
    )
    out = tmp_path / "eval"
    proc = _run(players, annotation, out, "--video", str(video))
    assert proc.returncode == 0, proc.stderr

    result_dir = out / "clip-60p"
    names = sorted(path.name for path in result_dir.iterdir())
    assert names == ["clip-60p_t2.0.png", "clip-60p_t2.5.png", "metrics.json"]
    assert (result_dir / "clip-60p_t2.0.png").stat().st_size > 0

    metrics = _metrics(result_dir)
    assert sorted(metrics) == [
        "coverage",
        "id_switch_rate_per_10min",
        "label_to_team",
        "measured_span_s",
        "occlusion_details",
        "passes",
        "reacquisition_rate",
        "run",
        "skipped_times",
        "switch_details",
        "team_accuracy",
        "video",
    ]
    assert metrics["video"] == "clip-60p.mp4"
    assert metrics["run"] == "clip-60p"
    for criterion in (
        "id_switch_rate_per_10min",
        "team_accuracy",
        "coverage",
        "reacquisition_rate",
    ):
        verdict = metrics[criterion]
        assert sorted(verdict) == ["passes", "threshold", "value"]
        assert isinstance(verdict["value"], float)
        assert isinstance(verdict["threshold"], float)
        assert verdict["passes"] is True
    assert metrics["passes"] is True
    assert metrics["label_to_team"] == {"1": "A", "2": "A", "3": "B", "4": "B"}
    assert metrics["measured_span_s"] == 2.0
    assert metrics["skipped_times"] == []
    assert metrics["occlusion_details"][0]["recovered"] is True
    assert "PASS" in proc.stdout


def test_all_pass_stub_exits_zero_and_a_swap_run_exits_one(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    annotation = _write_annotation(
        tmp_path / "ann" / "clip-60p.json",
        occlusions=(OcclusionMark(start_s=2.1, end_s=2.3, player_label="1", kind="player_overlap"),),
    )
    good = _write_players(tmp_path / "final" / "clip-60p" / "players.csv")
    out_pass = tmp_path / "eval-pass"
    proc = _run(good, annotation, out_pass, "--video", str(video))
    assert proc.returncode == 0, proc.stderr

    bad = _write_players(
        tmp_path / "final-swap" / "clip-60p" / "players.csv", swap_at=2.5
    )
    out_fail = tmp_path / "eval-fail"
    proc = _run(bad, annotation, out_fail, "--video", str(video))
    assert proc.returncode == 1
    assert "FAIL" in proc.stdout
    metrics = _metrics(out_fail / "clip-60p")
    assert metrics["passes"] is False
    assert metrics["id_switch_rate_per_10min"]["passes"] is False
    swaps = [d for d in metrics["switch_details"] if d["kind"] == "auto_swap"]
    assert len(swaps) == 2  # label 1 went 1->2 and label 2 went 2->1


def test_metrics_include_switch_mark_misses_list(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    players = _write_players(tmp_path / "final" / "clip-60p" / "players.csv")
    annotation = _write_annotation(
        tmp_path / "ann" / "clip-60p.json",
        occlusions=(OcclusionMark(start_s=2.1, end_s=2.3, player_label="1", kind="player_overlap"),),
        switches=(SwitchMark(t_s=2.2, labels=("1", "2"), evidence="オーバーレイ目視"),),
    )
    out = tmp_path / "eval"
    proc = _run(players, annotation, out, "--video", str(video))
    assert proc.returncode == 0, proc.stderr  # the cross-check alone never fails the run
    checks = [d for d in _metrics(out / "clip-60p")["switch_details"] if d["kind"] == "mark_check"]
    assert len(checks) == 1
    assert checks[0]["t_s"] == 2.2
    assert checks[0]["detected"] is False
    assert "switch mark" in proc.stdout


def test_annotation_for_another_video_is_refused(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    players = _write_players(tmp_path / "final" / "clip-60p" / "players.csv")
    annotation = _write_annotation(
        tmp_path / "ann" / "clip-60p.json", video_name="elsewhere.mp4"
    )
    out = tmp_path / "eval"
    proc = _run(players, annotation, out, "--video", str(video))
    assert proc.returncode != 0
    assert "elsewhere.mp4" in proc.stdout + proc.stderr
    assert not (out / "clip-60p" / "metrics.json").exists()


def test_without_video_flag_writes_metrics_but_no_overlays(tmp_path: Path) -> None:
    _prepare(tmp_path)
    players = _write_players(tmp_path / "final" / "clip-60p" / "players.csv")
    annotation = _write_annotation(
        tmp_path / "ann" / "clip-60p.json",
        occlusions=(OcclusionMark(start_s=2.1, end_s=2.3, player_label="1", kind="player_overlap"),),
    )
    out = tmp_path / "eval"
    proc = _run(players, annotation, out)  # no --video at all
    assert proc.returncode == 0, proc.stderr
    result_dir = out / "clip-60p"
    names = sorted(path.name for path in result_dir.iterdir())
    assert names == ["metrics.json"]
    assert _metrics(result_dir)["passes"] is True
    assert "overlay" in proc.stdout.lower()
