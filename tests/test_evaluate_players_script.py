"""End-to-end tests for the player-detection acceptance CLI with a stub backend."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from fixtures.synthetic_video import write_static_video

from tennis_analytics.court.calibration import Calibration, save_calibration
from tennis_analytics.io.thinning import write_thinned_video
from tennis_analytics.pose.feet_annotation import (
    AnnotatedPlayer,
    FeetAnnotation,
    contact_from_feet,
    save_feet_annotation,
)
from tennis_analytics.pose.shot_calibration import shot_at

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "evaluate_players.py"
STUB_MODULE = "fixtures.s2_stub_backend"
FPS = 60.0
FRAMES = 480  # 8 s at 60 fps
TIMES = [2.5, 3.5, 4.5]
HEADER = "t,backend,det_index,x0,y0,x1,y1,contact_u,contact_v,x_m,y_m,confidence,contact_conf"


def _cal(*, confidence: str = "high") -> Calibration:
    # court metre (x, y) -> pixel (100x, 100y), no distortion
    return Calibration(
        H=np.array([[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 1.0]]),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence=confidence,
        source_frames=[1],
        k1=0.0,
        image_shape=(480, 640),
    )


def _player(label: str, u: float, v: float) -> AnnotatedPlayer:
    feet = ((u, v),)
    return AnnotatedPlayer(
        label=label,
        feet_px=feet,
        contact_px=contact_from_feet(feet),
        fully_in_frame=True,
        both_feet_visible=False,
    )


def _obs_item(u: float, v: float) -> dict:
    return {"bbox": [u - 10.0, v - 110.0, u + 10.0, v + 10.0], "contact": [u, v]}


def _prepare(tmp_path: Path, *, confidence: str = "high") -> tuple[Path, Path, Path]:
    """Write a static video, a high-confidence shot calibration cache, and 3 annotations."""
    video = tmp_path / "clip-60p.mp4"
    write_static_video(video, fps=FPS, frames=FRAMES)
    cache = tmp_path / "cache"
    cache.mkdir()
    shot = shot_at(video, TIMES[0])
    assert shot is not None
    cal_path = cache / f"{video.stem}_shot_{shot.start_s:.1f}_{shot.end_s:.1f}.json"
    save_calibration(_cal(confidence=confidence), cal_path, video=video.name)

    annotations = tmp_path / "annotations"
    for t_s in TIMES:
        ann = FeetAnnotation(
            video=video.name,
            frame_time_s=t_s,
            frame_index=round(t_s * FPS),
            image_shape=(480, 640),
            shot_start_s=shot.start_s,
            shot_end_s=shot.end_s,
            players=(_player("1", 100.0, 100.0), _player("2", 200.0, 200.0)),
        )
        save_feet_annotation(ann, annotations / f"{video.stem}_t{t_s:.1f}.json")
    return video, annotations, cache


def _run(
    video: Path,
    annotations: Path,
    out: Path,
    cache: Path,
    plan: list,
    *extra: str,
    with_module: bool = True,
) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "S2_STUB_PLAN": json.dumps(plan),
        "PYTHONPATH": str(REPO_ROOT / "tests"),
    }
    argv = [
        sys.executable,
        str(SCRIPT),
        "--video",
        str(video),
        "--annotations",
        str(annotations),
        "--backend",
        "stub",
        "--out",
        str(out),
        "--cache-dir",
        str(cache),
        *extra,
    ]
    if with_module:
        argv += ["--backend-module", STUB_MODULE]
    return subprocess.run(argv, check=False, capture_output=True, text=True, env=env)


def _perfect_plan() -> list:
    return [[_obs_item(100.0, 100.0), _obs_item(200.0, 200.0)] for _ in TIMES]


def test_script_writes_csv_metrics_and_overlays(tmp_path: Path) -> None:
    video, annotations, cache = _prepare(tmp_path)
    out = tmp_path / "out"
    proc = _run(video, annotations, out, cache, _perfect_plan())
    assert proc.returncode == 0, proc.stderr
    result_dir = out / video.stem
    metrics = json.loads((result_dir / "metrics.json").read_text())
    assert metrics["video"] == video.name
    assert metrics["run"] == "60fps"
    assert metrics["n_annotated"] == 6
    assert metrics["detection_rate"] == pytest.approx(1.0)
    assert metrics["error_median_m"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["skipped"] == []
    lines = (result_dir / "detections.csv").read_text().splitlines()
    assert len(lines) == 1 + 6
    assert sorted(result_dir.glob("*_t*.png"))
    assert len(list(result_dir.glob("*_t*.png"))) == 3


def test_csv_header_matches_the_agreed_columns(tmp_path: Path) -> None:
    video, annotations, cache = _prepare(tmp_path)
    out = tmp_path / "out"
    proc = _run(video, annotations, out, cache, _perfect_plan())
    assert proc.returncode == 0, proc.stderr
    header = (out / video.stem / "detections.csv").read_text().splitlines()[0]
    assert [column.strip() for column in header.split(",")] == HEADER.split(",")


def test_all_missed_stub_exits_nonzero(tmp_path: Path) -> None:
    video, annotations, cache = _prepare(tmp_path)
    out = tmp_path / "out"
    proc = _run(video, annotations, out, cache, [[] for _ in TIMES])
    assert proc.returncode == 1
    metrics = json.loads((out / video.stem / "metrics.json").read_text())
    assert metrics["detection_rate"] == pytest.approx(0.0)
    assert metrics["n_scored"] == 6


def test_frame_in_a_low_confidence_shot_is_skipped_with_a_reason(tmp_path: Path) -> None:
    video, annotations, cache = _prepare(tmp_path, confidence="low")
    out = tmp_path / "out"
    proc = _run(video, annotations, out, cache, _perfect_plan())
    assert proc.returncode == 1
    metrics = json.loads((out / video.stem / "metrics.json").read_text())
    assert [entry["t"] for entry in metrics["skipped"]] == TIMES
    assert {entry["reason"] for entry in metrics["skipped"]} == {"confidence=low"}


def test_backend_module_flag_registers_an_extra_backend(tmp_path: Path) -> None:
    video, annotations, cache = _prepare(tmp_path)
    out = tmp_path / "out"
    without = _run(video, annotations, out, cache, _perfect_plan(), with_module=False)
    assert without.returncode != 0
    assert "stub" in without.stdout + without.stderr


def test_timing_flag_adds_speed_and_backend_stats(tmp_path: Path) -> None:
    video, annotations, cache = _prepare(tmp_path)
    out = tmp_path / "out"
    proc = _run(video, annotations, out, cache, _perfect_plan(), "--timing", "4")
    assert proc.returncode == 0, proc.stderr
    metrics = json.loads((out / video.stem / "metrics.json").read_text())
    assert metrics["timing"]["frames"] == 4
    assert metrics["timing"]["median_latency_ms"] > 0.0
    assert metrics["backend_stats"] == {"peak_gpu_mb": 0.0}


def _foreign_annotation(annotations: Path, name: str) -> None:
    ann = FeetAnnotation(
        video=name,
        frame_time_s=1.5,
        frame_index=round(1.5 * FPS),
        image_shape=(480, 640),
        shot_start_s=0.0,
        shot_end_s=8.0,
        players=(_player("1", 300.0, 300.0), _player("2", 400.0, 400.0)),
    )
    save_feet_annotation(ann, annotations / f"{Path(name).stem}_t1.5.json")


def test_annotations_for_other_videos_are_ignored(tmp_path: Path) -> None:
    # both videos' ground truth shares one directory; each run must filter
    # by the --video name instead of refusing the whole directory.
    video, annotations, cache = _prepare(tmp_path)
    _foreign_annotation(annotations, "other-clip-60p.mp4")
    out = tmp_path / "out"
    proc = _run(video, annotations, out, cache, _perfect_plan())
    assert proc.returncode == 0, proc.stderr
    metrics = json.loads((out / video.stem / "metrics.json").read_text())
    assert metrics["video"] == video.name
    assert metrics["n_annotated"] == 6  # the two foreign players are not counted


def test_directory_with_only_foreign_annotations_exits(tmp_path: Path) -> None:
    video, annotations, cache = _prepare(tmp_path)
    for path in annotations.glob("*.json"):
        path.unlink()
    _foreign_annotation(annotations, "other-clip-60p.mp4")
    out = tmp_path / "out"
    proc = _run(video, annotations, out, cache, _perfect_plan())
    assert proc.returncode != 0
    assert "belong" in proc.stdout + proc.stderr


def test_annotation_video_flag_selects_annotations_by_source_name(tmp_path: Path) -> None:
    # a window-derived 30fps file carries its own name, but the ground truth
    # was written against the source video; --annotation-video picks them up.
    video, annotations, cache = _prepare(tmp_path)
    derived = tmp_path / "clip-30p.mp4"
    shutil.copy(video, derived)
    shot = shot_at(derived, TIMES[0])
    assert shot is not None
    save_calibration(
        _cal(), cache / f"{derived.stem}_shot_{shot.start_s:.1f}_{shot.end_s:.1f}.json",
        video=derived.name,
    )
    out = tmp_path / "out"
    proc = _run(
        derived, annotations, out, cache, _perfect_plan(), "--annotation-video", video.name
    )
    assert proc.returncode == 0, proc.stderr
    metrics = json.loads((out / derived.stem / "metrics.json").read_text())
    assert metrics["video"] == video.name
    assert metrics["n_annotated"] == 6
    assert metrics["skipped"] == []


def test_time_offset_maps_annotations_into_a_window_derived_video(tmp_path: Path) -> None:
    # the window-derived file restarts timestamps at the window start, so an
    # annotation at source t needs t - offset to locate its frame there.
    source = tmp_path / "clip-60p.mp4"
    write_static_video(source, fps=FPS, frames=1200)  # 20 s of static scene
    derived = tmp_path / "clip-30p.mp4"
    count, fps = write_thinned_video(source, derived, start_s=10.0, end_s=18.0, keep_every=2)
    assert count == 240
    assert fps == pytest.approx(30.0)
    source_shot = shot_at(source, 11.5)
    assert source_shot is not None
    cache = tmp_path / "cache"
    cache.mkdir()
    derived_shot = shot_at(derived, 0.5)
    assert derived_shot is not None
    save_calibration(
        _cal(),
        cache / f"{derived.stem}_shot_{derived_shot.start_s:.1f}_{derived_shot.end_s:.1f}.json",
        video=derived.name,
    )
    annotations = tmp_path / "annotations"
    offset_times = [11.5, 12.5]
    for t_s in offset_times:
        ann = FeetAnnotation(
            video=source.name,
            frame_time_s=t_s,
            frame_index=round(t_s * FPS),
            image_shape=(480, 640),
            shot_start_s=source_shot.start_s,
            shot_end_s=source_shot.end_s,
            players=(_player("1", 100.0, 100.0), _player("2", 200.0, 200.0)),
        )
        save_feet_annotation(ann, annotations / f"{source.stem}_t{t_s:.1f}.json")
    plan = [[_obs_item(100.0, 100.0), _obs_item(200.0, 200.0)] for _ in offset_times]
    out = tmp_path / "out"
    proc = _run(
        derived,
        annotations,
        out,
        cache,
        plan,
        "--annotation-video",
        source.name,
        "--time-offset",
        "10.0",
    )
    assert proc.returncode == 0, proc.stderr
    metrics = json.loads((out / derived.stem / "metrics.json").read_text())
    assert metrics["video"] == source.name
    assert metrics["run"] == "30fps"
    assert metrics["n_annotated"] == 4
    assert metrics["skipped"] == []
    assert metrics["derived"] == {"annotation_video": source.name, "time_offset_s": 10.0}
    # the reporting keys stay the source times of the annotations
    csv_lines = (out / derived.stem / "detections.csv").read_text().splitlines()
    times = [line.split(",")[0] for line in csv_lines[1:]]
    assert times == ["11.500", "11.500", "12.500", "12.500"]


def test_time_offset_before_the_window_fails_loudly(tmp_path: Path) -> None:
    video, annotations, cache = _prepare(tmp_path)
    out = tmp_path / "out"
    proc = _run(video, annotations, out, cache, _perfect_plan(), "--time-offset", "5.0")
    assert proc.returncode != 0
    assert "--time-offset" in proc.stdout + proc.stderr
