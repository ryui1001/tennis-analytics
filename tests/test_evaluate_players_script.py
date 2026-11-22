"""End-to-end tests for the player-detection acceptance CLI with a stub backend."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fixtures.synthetic_video import write_static_video

from tennis_analytics.court.calibration import Calibration, save_calibration
from tennis_analytics.detect.base import PersonObservation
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
        # the tree under test first: the subprocess must import THIS tree's
        # library, not whatever the venv happens to resolve
        "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")]),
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


# --- overlay states A / B / C -------------------------------------------------

_PLAYER_1 = np.array([80, 220, 255])  # palette entry 1: the state-A player
_PLAYER_2 = np.array([255, 160, 80])  # palette entry 2: the state-B player
_MARKER_A = np.array([0, 255, 255])  # ankle-contact cross
_MARKER_B = np.array([0, 165, 255])  # bbox-bottom fallback cross
_GREY = np.array([150, 150, 150])
_MAGENTA = np.array([255, 0, 255])
_LEGACY_GREEN = np.array([0, 255, 0])  # the retired uniform box colour


def _load_script_module():
    spec = importlib.util.spec_from_file_location("evaluate_players_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _zone_obs(contact_m: tuple[float, float], *, ankle_conf: float) -> PersonObservation:
    u, v = (320.0 + 20.0 * contact_m[0], 240.0 + 20.0 * contact_m[1])
    return PersonObservation(
        bbox_px=(u - 10.0, v - 110.0, u + 10.0, v + 10.0),
        key_px={"left_ankle": (u, v - 20.0), "right_ankle": (u + 4.0, v - 20.0)},
        key_conf={"left_ankle": ankle_conf, "right_ankle": ankle_conf},
        contact_px=(u, v),
        contact_m=contact_m,
        contact_conf=0.8,
        confidence=0.8,
        backend="stub",
    )


def _zone_cal() -> Calibration:
    # court metre (x, y) -> pixel (320 + 20x, 240 + 20y): the 640x480 frame
    # shows the whole court plus margins.
    return Calibration(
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


def test_obs_state_c_is_every_detection_outside_the_player_zone() -> None:
    module = _load_script_module()
    assert module._obs_state(_zone_obs((12.0, 3.0), ankle_conf=0.9), _zone_cal()) == "C"
    assert module._obs_state(_zone_obs((0.0, -25.0), ankle_conf=0.9), _zone_cal()) == "C"


def test_obs_state_splits_ankle_contacts_from_bbox_bottom_fallback() -> None:
    module = _load_script_module()
    assert module._obs_state(_zone_obs((3.0, -3.0), ankle_conf=0.9), _zone_cal()) == "A"
    # exactly the scorer's gate: below ANKLE_CONF_MIN the contact reads as a
    # bbox-bottom fallback even when the backend still returned a pixel.
    assert module._obs_state(_zone_obs((3.0, -3.0), ankle_conf=0.29), _zone_cal()) == "B"


def test_error_lines_match_the_agreed_formats() -> None:
    module = _load_script_module()
    assert module._error_lines([("1", 0.236)]) == ["0.24m"]
    assert module._error_lines([("1", 0.364)], fallback=True) == ["[FB] 0.36m"]
    assert module._error_lines([("1", 0.236), ("3", 2.654)]) == ["1: 0.24m", "3: 2.65m"]
    assert module._error_lines([("1", None)]) == []


def _prepare_states(tmp_path: Path) -> tuple[Path, Path, Path]:
    """One frame's worth of GT: two in-zone players and one guaranteed miss."""
    video = tmp_path / "clip-60p.mp4"
    write_static_video(video, fps=FPS, frames=FRAMES)
    cache = tmp_path / "cache"
    cache.mkdir()
    shot = shot_at(video, TIMES[0])
    assert shot is not None
    cal_path = cache / f"{video.stem}_shot_{shot.start_s:.1f}_{shot.end_s:.1f}.json"
    save_calibration(_zone_cal(), cal_path, video=video.name)
    annotations = tmp_path / "annotations"
    for t_s in TIMES:
        ann = FeetAnnotation(
            video=video.name,
            frame_time_s=t_s,
            frame_index=round(t_s * FPS),
            image_shape=(480, 640),
            shot_start_s=shot.start_s,
            shot_end_s=shot.end_s,
            players=(
                _player("1", 260.0, 340.0),  # (-3, 5) m: matched by the ankle obs
                _player("2", 380.0, 180.0),  # (3, -3) m: matched by the fallback obs
                _player("3", 220.0, 120.0),  # (-5, -6) m: nobody covers it -> MISS
            ),
        )
        save_feet_annotation(ann, annotations / f"{video.stem}_t{t_s:.1f}.json")
    return video, annotations, cache


def _has_colour(img: np.ndarray, rows: tuple[int, int], cols: tuple[int, int], colour: np.ndarray) -> bool:
    region = img[rows[0] : rows[1], cols[0] : cols[1]].reshape(-1, 3)
    return bool(np.any((region == colour).all(axis=1)))


def test_overlays_render_player_states_a_b_c_and_keep_gt_visible(tmp_path: Path) -> None:
    video, annotations, cache = _prepare_states(tmp_path)
    plan = [
        [
            # A: in-zone, ankle keypoints, matches GT 1.
            {"bbox": [250.0, 230.0, 270.0, 450.0], "contact": [260.0, 340.0], "ankle_conf": 0.9},
            # B: in-zone, ankle below the gate, matches GT 2.
            {"bbox": [370.0, 70.0, 390.0, 290.0], "contact": [380.0, 180.0], "ankle_conf": 0.1},
            # C: (12, 3) m outside the zone: a spectator, grey box only.
            {"bbox": [550.0, 190.0, 570.0, 410.0], "contact": [560.0, 300.0], "ankle_conf": 0.9},
        ]
        for _ in TIMES
    ]
    out = tmp_path / "out"
    proc = _run(video, annotations, out, cache, plan)
    assert proc.returncode == 1  # the missed GT 3 keeps the verdict honest
    metrics = json.loads((out / video.stem / "metrics.json").read_text())
    assert metrics["n_scored"] == 9  # three annotated frames, three players each
    assert metrics["detection_rate"] == pytest.approx(2.0 / 3.0)

    pngs = sorted((out / video.stem).glob("*_t*.png"))
    assert len(pngs) == 3
    img = cv2.imread(str(pngs[0]))
    assert img is not None
    # State A: first palette colour on obs 1's bbox edge, not the retired
    # uniform green and not the spectator grey.
    assert _has_colour(img, (300, 330), (249, 253), _PLAYER_1)
    assert not _has_colour(img, (300, 330), (249, 253), _LEGACY_GREEN)
    assert not _has_colour(img, (300, 330), (249, 253), _GREY)
    # State B: a second, distinct palette colour for the second player.
    assert _has_colour(img, (140, 170), (369, 373), _PLAYER_2)
    assert not _has_colour(img, (140, 170), (369, 373), _PLAYER_1)
    assert not _has_colour(img, (140, 170), (369, 373), _LEGACY_GREEN)
    # The fallback stays obvious: an orange cross at obs 2's bbox bottom,
    # while obs 1's ankle contact keeps the plain yellow cross.
    assert _has_colour(img, (282, 298), (372, 388), _MARKER_B)
    assert not _has_colour(img, (282, 298), (372, 388), _MARKER_A)
    assert _has_colour(img, (332, 348), (252, 268), _MARKER_A)
    # State C: grey bbox only — no palette claim on a spectator.
    assert _has_colour(img, (200, 236), (549, 553), _GREY)
    assert not _has_colour(img, (200, 236), (549, 553), _PLAYER_1)
    assert not _has_colour(img, (200, 236), (549, 553), _PLAYER_2)
    # Ground truth stays visible, including the missed player.
    assert _has_colour(img, (325, 355), (245, 275), _MAGENTA)  # GT 1
    assert _has_colour(img, (165, 195), (365, 395), _MAGENTA)  # GT 2
    assert _has_colour(img, (105, 135), (205, 235), _MAGENTA)  # GT 3 (missed)


def test_metrics_record_the_drift_mode(tmp_path: Path) -> None:
    """The default run corrects drift and says so; --no-drift says otherwise."""
    video, annotations, cache = _prepare(tmp_path)
    default_out = tmp_path / "out-default"
    plain_out = tmp_path / "out-plain"

    default_run = _run(video, annotations, default_out, cache, _perfect_plan())
    plain_run = _run(video, annotations, plain_out, cache, _perfect_plan(), "--no-drift")

    assert default_run.returncode == 0, default_run.stderr
    assert plain_run.returncode == 0, plain_run.stderr
    default_metrics = json.loads((default_out / video.stem / "metrics.json").read_text())
    plain_metrics = json.loads((plain_out / video.stem / "metrics.json").read_text())
    assert default_metrics["drift"] == {"enabled": True, "step_s": 0.3}
    assert plain_metrics["drift"] == {"enabled": False, "step_s": 0.3}
    assert list(cache.glob(f"{video.stem}_shot_*_drift.json"))  # the ON run measured a track


def test_the_drift_mode_leaves_the_verdict_numbers_alone(tmp_path: Path) -> None:
    """ON and OFF judge identically where a synthetic shot has no hand shake."""
    video, annotations, cache = _prepare(tmp_path)
    first_out = tmp_path / "out-drift-on"
    second_out = tmp_path / "out-drift-off"

    on = _run(video, annotations, first_out, cache, _perfect_plan())
    off = _run(video, annotations, second_out, cache, _perfect_plan(), "--no-drift")
    assert on.returncode == 0 and off.returncode == 0

    on_metrics = json.loads((first_out / video.stem / "metrics.json").read_text())
    off_metrics = json.loads((second_out / video.stem / "metrics.json").read_text())
    for key in ("detection_rate", "error_median_m", "error_p90_m", "ankle_rate", "skipped"):
        assert on_metrics[key] == pytest.approx(off_metrics[key]) if isinstance(
            on_metrics[key], (int, float)
        ) else on_metrics[key] == off_metrics[key]
