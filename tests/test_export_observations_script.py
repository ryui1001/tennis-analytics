"""End-to-end tests for the S3 observation-cache export CLI with a stub backend.

Everything real is pre-placed: a static synthetic scene video with two
three-band "players", a high-confidence ``Calibration`` JSON, a shots JSON and
an identity drift track under ``cache_dir``. The stub backend answers each
thinned-grid frame from ``S3_STUB_PLAN``, so the runs are deterministic and
never touch a GPU or the real shot scanner.
"""

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from tennis_analytics.court.calibration import Calibration, save_calibration
from tennis_analytics.court.project import estimate_stature_3d_m, to_court_meters
from tennis_analytics.court.rig import (
    POSE_ABSENT,
    POSE_LOCKED,
    FrameCameraPose,
    SegmentRig,
    pose_to_calibration,
)
from tennis_analytics.court.track_io import (
    CourtTrack,
    TrackSegment,
    court_track_cache_path,
    load_court_track,
    save_court_track,
)
from tennis_analytics.detect.appearance import extract_appearance
from tennis_analytics.detect.base import PersonObservation
from tennis_analytics.io.thinning import write_thinned_video
from tennis_analytics.io.video import frame_at
from tennis_analytics.pose.shot_calibration import save_drift_track
from tennis_analytics.video.drift import DriftSample

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "export_observations.py"
STUB_MODULE = "fixtures.s3_stub_backend"

FPS = 60.0
FRAMES = 360  # 6 s at 60 fps
DURATION_S = FRAMES / FPS
GRID_FRAMES = 90  # k * (4 / 60) < 6.0 for k in 0..89
FRAME_WIDTH, FRAME_HEIGHT = 640, 480

CSV_HEADER = (
    "t,det_index,shot,x0,y0,x1,y1,contact_u,contact_v,x_m,y_m,confidence,contact_conf,"
    "height_m,width_m,shirt_h,shirt_s,shirt_v,short_h,short_s,short_v,shoe_h,shoe_s,shoe_v"
)

# Two standing "players" as stub plan items. Each bbox is 40 x 200 px, and the
# scene video paints every person as three horizontal bands (shirt, shorts,
# shoes) so the appearance columns have a known answer.
_PERSON_1 = {"bbox": [80.0, 240.0, 120.0, 440.0], "contact": [100.0, 440.0]}
_PERSON_2 = {"bbox": [480.0, 240.0, 520.0, 440.0], "contact": [500.0, 440.0]}
_PERSON_BANDS = [
    ((80, 240, 120), [(0, 0, 255), (255, 0, 0), (255, 255, 255)]),  # red shirt, blue shorts
    ((480, 240, 520), [(0, 255, 255), (255, 255, 0), (255, 255, 255)]),  # yellow shirt
]
_BAND_ROWS = ((0, 100), (101, 169), (170, 199))


def _cal(*, confidence: str = "high") -> Calibration:
    # court metre (x, y) -> pixel (320 + 20x, 240 + 20y), no distortion: the
    # court quadrilateral lands in the middle of the frame, clear of the two
    # players at the edges.
    return Calibration(
        H=np.array([[20.0, 0.0, 320.0], [0.0, 20.0, 240.0], [0.0, 0.0, 1.0]]),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence=confidence,
        source_frames=[1],
        k1=0.0,
        image_shape=(FRAME_HEIGHT, FRAME_WIDTH),
    )


def _scene_frame() -> np.ndarray:
    frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 90, np.uint8)
    for (x0, y0, x1), colours in _PERSON_BANDS:
        for (row_from, row_to), colour in zip(_BAND_ROWS, colours, strict=True):
            cv2.rectangle(frame, (x0, y0 + row_from), (x1, y0 + row_to), colour, -1)
    return frame


def _write_scene_video(path: Path, *, fps: float, frames: int) -> None:
    """Static scene: every frame identical, so any decoded frame is THE frame."""
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (FRAME_WIDTH, FRAME_HEIGHT)
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open a video writer for {path}")
    frame = _scene_frame()
    try:
        for _ in range(frames):
            writer.write(frame)
    finally:
        writer.release()


def _prepare_cache(
    video: Path, cache: Path, *, shot: tuple[float, float] = (0.0, 6.0), confidence: str = "high"
) -> None:
    """Pre-place the shots JSON, the high-confidence calibration and a drift track.

    The drift samples are identity matrices with 1 s spacing (under the 2 s
    interpolation cap), so the corrected calibration is exactly the saved one.
    """
    start_s, end_s = shot
    cache.mkdir(parents=True, exist_ok=True)
    entries = [
        {"start_s": start_s, "end_s": end_s, "duration_s": end_s - start_s, "stability_score": 0.9}
    ]
    (cache / f"{video.stem}_shots_step0.5.json").write_text(json.dumps(entries), encoding="utf-8")
    stem = f"{video.stem}_shot_{start_s:.1f}_{end_s:.1f}"
    save_calibration(_cal(confidence=confidence), cache / f"{stem}.json", video=video.name)
    samples = [DriftSample(t_s=float(i), matrix=np.eye(3), ok=True) for i in range(7)]
    save_drift_track(
        samples, cache / f"{stem}_drift.json", video=video.name, anchor_t=3.0, step_s=0.3
    )


def _prepare(tmp_path: Path, *, shot: tuple[float, float] = (0.0, 6.0)) -> Path:
    video = tmp_path / "clip-60p.mp4"
    _write_scene_video(video, fps=FPS, frames=FRAMES)
    _prepare_cache(video, tmp_path / "cache", shot=shot)
    return video


def _run(
    video: Path,
    out: Path,
    cache: Path,
    plan: list,
    *extra: str,
    backend: str = "s3_stub",
    module: str = STUB_MODULE,
) -> subprocess.CompletedProcess:
    env = {
        **os.environ,
        "S3_STUB_PLAN": json.dumps(plan),
        # the tree under test first: the subprocess must import THIS tree's
        # library, not whatever the venv happens to resolve
        "PYTHONPATH": os.pathsep.join([str(REPO_ROOT / "src"), str(REPO_ROOT / "tests")]),
    }
    argv = [
        sys.executable,
        str(SCRIPT),
        "--video",
        str(video),
        "--backend",
        backend,
        "--backend-module",
        module,
        "--out",
        str(out),
        "--cache-dir",
        str(cache),
        *extra,
    ]
    return subprocess.run(argv, check=False, capture_output=True, text=True, env=env)


def _two_person_plan() -> list:
    return [[dict(_PERSON_1), dict(_PERSON_2)] for _ in range(GRID_FRAMES + 10)]


def _read_rows(result_dir: Path) -> list[dict[str, str]]:
    lines = (result_dir / "observations.csv").read_text(encoding="utf-8").splitlines()
    columns = lines[0].split(",")
    return [dict(zip(columns, line.split(","))) for line in lines[1:]]


def _times(result_dir: Path) -> list[float]:
    return [float(row["t"]) for row in _read_rows(result_dir)]


def _report(result_dir: Path) -> dict:
    return json.loads((result_dir / "export_report.json").read_text(encoding="utf-8"))


def test_csv_header_matches_the_design_columns(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "out"
    proc = _run(video, out, tmp_path / "cache", _two_person_plan())
    assert proc.returncode == 0, proc.stderr
    result_dir = out / video.stem
    header = (result_dir / "observations.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == CSV_HEADER
    report = _report(result_dir)
    assert report["frames_kept"] == GRID_FRAMES
    assert report["detections"] == 2 * GRID_FRAMES
    assert report["no_contact"] == 0
    assert report["skipped_outside_high_shot"] == 0
    assert set(report["appearance_none"]) == {"height_m", "width_m", "shirt", "short", "shoe"}
    assert all(count == 0 for count in report["appearance_none"].values())
    assert report["backend_stats"] == {"peak_gpu_mb": 0.0}


def test_stride_keeps_a_sixty_fps_video_at_fifteen_hertz(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "out"
    proc = _run(video, out, tmp_path / "cache", _two_person_plan())
    assert proc.returncode == 0, proc.stderr
    # one row per detection: count the mesh on the frame's first observation
    times = [
        float(row["t"]) for row in _read_rows(out / video.stem) if row["det_index"] == "0"
    ]
    step_s = 4 / FPS
    assert len(times) == GRID_FRAMES
    assert times[0] == pytest.approx(0.0, abs=1e-3)
    for index in range(1, len(times)):
        assert times[index] - times[index - 1] == pytest.approx(step_s, abs=1e-3)
    assert times[-1] == pytest.approx((GRID_FRAMES - 1) * step_s, abs=1e-3)


def test_thirty_fps_input_lands_on_the_same_mesh(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    derived = tmp_path / "clip-30p.mp4"
    written, out_fps = write_thinned_video(video, derived, start_s=None, end_s=None, keep_every=2)
    assert written == FRAMES // 2
    assert out_fps == pytest.approx(30.0)
    _prepare_cache(derived, tmp_path / "cache")

    plan = _two_person_plan()
    out_60 = tmp_path / "out-60"
    out_30 = tmp_path / "out-30"
    for source, out in ((video, out_60), (derived, out_30)):
        proc = _run(source, out, tmp_path / "cache", plan)
        assert proc.returncode == 0, proc.stderr

    times_60 = _times(out_60 / video.stem)
    times_30 = _times(out_30 / derived.stem)
    assert len(times_60) == len(times_30)
    tolerance = 0.5 / 30.0  # half of the coarser source's frame period
    assert all(
        abs(t_fast - t_slow) <= tolerance
        for t_fast, t_slow in zip(times_60, times_30, strict=True)
    )


def test_frames_outside_high_shots_are_skipped_with_a_count(tmp_path: Path) -> None:
    # The shot spans neither grid end: rows appear only for grid times
    # 1.0667 s (k=16) through 3.4667 s (k=52) -> 37 kept, 53 skipped.
    video = _prepare(tmp_path, shot=(1.02, 3.5))
    out = tmp_path / "out"
    proc = _run(video, out, tmp_path / "cache", _two_person_plan())
    assert proc.returncode == 0, proc.stderr
    result_dir = out / video.stem
    report = _report(result_dir)
    assert report["frames_scanned"] == GRID_FRAMES
    assert report["frames_kept"] == 37
    assert report["skipped_outside_high_shot"] == 53
    rows = _read_rows(result_dir)
    assert len(rows) == 2 * 37
    times = [float(row["t"]) for row in rows]
    assert all(1.02 - 1e-6 <= t <= 3.5 + 1e-3 for t in times)
    assert {row["shot"] for row in rows} == {"1.020"}


def test_no_contact_observations_keep_the_row_without_metres(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    plan = [[{"bbox": _PERSON_1["bbox"]}] for _ in range(GRID_FRAMES + 10)]
    out = tmp_path / "out"
    proc = _run(video, out, tmp_path / "cache", plan)
    assert proc.returncode == 0, proc.stderr
    result_dir = out / video.stem
    rows = _read_rows(result_dir)
    assert len(rows) == GRID_FRAMES
    for row in rows:
        assert row["contact_u"] == ""
        assert row["contact_v"] == ""
        assert row["x_m"] == ""
        assert row["y_m"] == ""
        # the bbox-derived columns stay: no-contact is not no-observation
        assert float(row["height_m"]) == pytest.approx(10.0, abs=1e-3)
        assert float(row["width_m"]) == pytest.approx(2.0, abs=1e-3)
        assert row["shirt_h"] != ""
    report = _report(result_dir)
    assert report["no_contact"] == GRID_FRAMES
    assert report["detections"] == GRID_FRAMES


def test_appearance_columns_follow_the_band_medians(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "out"
    proc = _run(video, out, tmp_path / "cache", _two_person_plan())
    assert proc.returncode == 0, proc.stderr
    rows = _read_rows(out / video.stem)
    frame = frame_at(video, 0.0)
    cal = _cal()
    for row, item in zip(rows[:2], (_PERSON_1, _PERSON_2), strict=True):
        bbox = tuple(float(value) for value in item["bbox"])
        contact = tuple(float(value) for value in item["contact"])
        obs = PersonObservation(
            bbox_px=bbox,
            key_px={},
            key_conf={},
            contact_px=contact,
            contact_m=None,
            contact_conf=0.8,
            confidence=0.8,
            backend="s3_stub",
        )
        features = extract_appearance(frame, obs, cal)
        assert features.height_m is not None and features.width_m is not None
        assert float(row["height_m"]) == pytest.approx(features.height_m, abs=1e-3)
        assert float(row["width_m"]) == pytest.approx(features.width_m, abs=1e-3)
        assert features.shirt_hsv is not None
        assert features.short_hsv is not None
        assert features.shoe_hsv is not None
        for band in ("shirt", "short", "shoe"):
            median = getattr(features, f"{band}_hsv")
            assert median is not None
            for channel, value in zip("hsv", median, strict=True):
                assert float(row[f"{band}_{channel}"]) == pytest.approx(value, abs=1e-3)
        x_m, y_m = ((contact[0] - 320.0) / 20.0, (contact[1] - 240.0) / 20.0)
        assert float(row["x_m"]) == pytest.approx(x_m, abs=1e-3)
        assert float(row["y_m"]) == pytest.approx(y_m, abs=1e-3)
    # the scene's own answer: person 1 wears red (hue 0), person 2 yellow (30)
    assert float(rows[0]["shirt_h"]) == pytest.approx(0.0, abs=5.0)
    assert float(rows[1]["shirt_h"]) == pytest.approx(30.0, abs=5.0)
    assert float(rows[0]["shoe_v"]) == pytest.approx(255.0, abs=5.0)


def test_limit_frames_stops_the_scan(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "out"
    proc = _run(video, out, tmp_path / "cache", _two_person_plan(), "--limit-frames", "10")
    assert proc.returncode == 0, proc.stderr
    result_dir = out / video.stem
    report = _report(result_dir)
    assert report["frames_scanned"] == 10
    assert report["frames_kept"] == 10
    assert len(_read_rows(result_dir)) == 20


def test_unknown_backend_exits_with_the_registry_message(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    proc = _run(video, tmp_path / "out", tmp_path / "cache", [], backend="nope")
    assert proc.returncode != 0
    assert "no backend" in proc.stdout + proc.stderr


def test_non_positive_target_hz_is_refused(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "out"
    proc = _run(video, out, tmp_path / "cache", [], "--target-hz", "0")
    assert proc.returncode != 0
    assert "target-hz" in proc.stdout + proc.stderr
    assert not (out / video.stem / "observations.csv").exists()


def test_missing_video_is_refused(tmp_path: Path) -> None:
    _prepare(tmp_path)  # the stub and the cache exist; only the video does not
    proc = _run(tmp_path / "missing.mp4", tmp_path / "out", tmp_path / "cache", [])
    assert proc.returncode != 0
    assert "cannot open video" in proc.stdout + proc.stderr


def test_backend_with_detect_batch_produces_the_same_cache(tmp_path: Path) -> None:
    """A detect_batch backend must yield the byte-identical observation cache.

    The batch stub has no ``detect`` at all, so this fails loudly if the
    export still calls it, and the CSV comparison pins the (timestamp,
    det_index) row order across the 8-frame batches.
    """
    video = _prepare(tmp_path)
    plan = _two_person_plan()
    out_seq = tmp_path / "out-seq"
    out_batch = tmp_path / "out-batch"
    seq = _run(video, out_seq, tmp_path / "cache", plan)
    assert seq.returncode == 0, seq.stderr
    batch = _run(
        video,
        out_batch,
        tmp_path / "cache",
        plan,
        backend="s3_batch_stub",
        module="fixtures.s3_batch_stub_backend",
    )
    assert batch.returncode == 0, batch.stderr
    assert (
        (out_batch / video.stem / "observations.csv").read_text(encoding="utf-8")
        == (out_seq / video.stem / "observations.csv").read_text(encoding="utf-8")
    )
    report = _report(out_batch / video.stem)
    assert report["frames_kept"] == GRID_FRAMES
    assert report["detections"] == 2 * GRID_FRAMES


def _load_export_module():
    spec = importlib.util.spec_from_file_location("export_observations", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prefetch_frames_preserves_the_pairs_in_order() -> None:
    """The prefetch thread must hand over every pair, unchanged and in order."""
    module = _load_export_module()
    pairs = [(i / 10.0, np.full((4, 6, 3), i % 256, np.uint8)) for i in range(40)]

    got = list(module._prefetch_frames(iter(pairs)))

    assert len(got) == len(pairs)
    for (t_got, frame_got), (t_want, frame_want) in zip(got, pairs, strict=True):
        assert t_got == t_want
        assert np.array_equal(frame_got, frame_want)


def test_prefetch_frames_reraises_source_errors() -> None:
    """A decode failure in the producer thread must reach the consumer."""
    module = _load_export_module()

    def broken():
        yield 0.0, np.zeros((2, 2, 3), np.uint8)
        raise ValueError("decode failed")

    with pytest.raises(ValueError, match="decode failed"):
        list(module._prefetch_frames(broken()))


def test_prefetch_and_batch_sizes_match_the_gpu_pipeline() -> None:
    """A deeper queue and larger batch keep the A6000 fed between decodes."""
    module = _load_export_module()
    assert module.PREFETCH_QUEUE_SIZE == 32
    assert module.BATCH_FRAMES == 16


def test_detect_batch_rejecting_cals_falls_back_to_per_frame_detect(
    tmp_path: Path,
) -> None:
    """A mock ``detect_batch(frames)`` raises TypeError on the cals argument.

    The export must notice once and keep exporting through ``detect`` rather
    than dying on the first batch.
    """
    video = _prepare(tmp_path)
    plan = _two_person_plan()
    out_seq = tmp_path / "out-seq"
    out_fallback = tmp_path / "out-fallback"
    seq = _run(video, out_seq, tmp_path / "cache", plan)
    assert seq.returncode == 0, seq.stderr
    fallback = _run(
        video,
        out_fallback,
        tmp_path / "cache",
        plan,
        backend="s3_typeerror_stub",
        module="fixtures.s3_typeerror_stub_backend",
    )
    assert fallback.returncode == 0, fallback.stderr
    assert (
        (out_fallback / video.stem / "observations.csv").read_text(encoding="utf-8")
        == (out_seq / video.stem / "observations.csv").read_text(encoding="utf-8")
    )
    report = _report(out_fallback / video.stem)
    assert report["frames_kept"] == GRID_FRAMES
    assert report["detections"] == 2 * GRID_FRAMES


def test_decoder_flag_defaults_to_opencv_and_nvdec_falls_back_cleanly(
    tmp_path: Path,
) -> None:
    """``--decoder nvdec`` without ffmpeg must still export the same cache.

    The scene video is static, so any decoder that finds the same frames
    writes the same rows; what this pins is that the nvdec path degrades to
    the OpenCV iterator instead of failing when ffmpeg is absent.
    """
    video = _prepare(tmp_path)
    plan = _two_person_plan()
    out_default = tmp_path / "out-default"
    out_nvdec = tmp_path / "out-nvdec"
    default = _run(video, out_default, tmp_path / "cache", plan)
    assert default.returncode == 0, default.stderr
    assert _report(out_default / video.stem)["decoder"] == "opencv"
    nvdec = _run(video, out_nvdec, tmp_path / "cache", plan, "--decoder", "nvdec")
    assert nvdec.returncode == 0, nvdec.stderr
    assert (
        (out_nvdec / video.stem / "observations.csv").read_text(encoding="utf-8")
        == (out_default / video.stem / "observations.csv").read_text(encoding="utf-8")
    )


# ---------------------------------------------------------------------------
# --court-mode: the S1 v2 tracked paths (track_v2 / one_pass) and legacy
# ---------------------------------------------------------------------------

# A tripod rig for the synthetic v2 track: it looks at the court from 14 m out,
# so the stub players' 200 px bboxes read as a real stature through the rig
# instead of the flat 10 m the test homography gives.
TRACK_CAM_POS_M = (0.0, -14.0, 4.0)
TRACK_TARGET_M = (0.0, -1.0, 0.0)
TRACK_FOCAL_PX = 1200.0
GRID_STEP_S = 4.0 / FPS


def _look_at_rotvec(cam_pos_m, target_m) -> np.ndarray:
    cam = np.asarray(cam_pos_m, dtype=float)
    target = np.asarray(target_m, dtype=float)
    z_axis = target - cam
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.array([1.0, 0.0, 0.0])
    x_axis = x_axis - float(x_axis @ z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.vstack([x_axis, y_axis, z_axis])
    return cv2.Rodrigues(R)[0].reshape(3)


def _track_rig(*, start_s: float = 0.0, end_s: float = DURATION_S) -> SegmentRig:
    return SegmentRig(
        segment_id=0,
        start_s=start_s,
        end_s=end_s,
        camera_pos_m=TRACK_CAM_POS_M,
        base_focal_px=TRACK_FOCAL_PX,
        k1=0.0,
        image_shape=(FRAME_HEIGHT, FRAME_WIDTH),
    )


def _track_pose(t_s: float, *, state: str = POSE_LOCKED) -> FrameCameraPose:
    return FrameCameraPose(
        t_s=float(t_s),
        segment_id=0,
        rotvec_rad=tuple(float(v) for v in _look_at_rotvec(TRACK_CAM_POS_M, TRACK_TARGET_M)),
        state=state,
    )


def _write_track_cache(
    video: Path, cache: Path, *, absent_s: tuple[float, float] | None = None
) -> CourtTrack:
    """Pre-place a v2 npz whose pose samples sit exactly on the export grid."""
    times = [k * GRID_STEP_S for k in range(GRID_FRAMES)]
    poses = [
        _track_pose(
            t,
            state=(
                POSE_ABSENT
                if absent_s is not None and absent_s[0] - 1e-9 <= t <= absent_s[1] + 1e-9
                else POSE_LOCKED
            ),
        )
        for t in times
    ]
    track = CourtTrack(
        video=video.name, segments=(TrackSegment(rig=_track_rig(), poses=tuple(poses)),)
    )
    cache.mkdir(parents=True, exist_ok=True)
    save_court_track(track, court_track_cache_path(video, cache))
    return track


def _track_projection() -> tuple[SegmentRig, FrameCameraPose, Calibration]:
    rig = _track_rig()
    pose = _track_pose(0.0)
    return rig, pose, pose_to_calibration(rig, pose)


def _expected_metres_and_stature(item: dict) -> tuple[float, float, float | None]:
    rig, pose, cal = _track_projection()
    contact = tuple(float(value) for value in item["contact"])
    bbox = tuple(float(value) for value in item["bbox"])
    foot = to_court_meters(cal, np.array(contact))
    top_uv = ((bbox[0] + bbox[2]) / 2.0, bbox[1])
    height = estimate_stature_3d_m((float(foot[0]), float(foot[1])), top_uv, rig, pose)
    return float(foot[0]), float(foot[1]), height


def test_court_mode_legacy_keeps_the_static_shot_pipeline(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    out = tmp_path / "out"
    proc = _run(video, out, tmp_path / "cache", _two_person_plan(), "--court-mode", "legacy")
    assert proc.returncode == 0, proc.stderr
    result_dir = out / video.stem
    report = _report(result_dir)
    assert report["court_mode"] == "legacy"
    assert report["frames_kept"] == GRID_FRAMES
    assert report["detections"] == 2 * GRID_FRAMES
    header = (result_dir / "observations.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == CSV_HEADER


def test_court_mode_rejects_an_unknown_choice(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    proc = _run(video, tmp_path / "out", tmp_path / "cache", [], "--court-mode", "warp")
    assert proc.returncode != 0
    assert "court-mode" in proc.stdout + proc.stderr


def test_auto_falls_back_to_legacy_when_the_scanner_sees_no_court(tmp_path: Path) -> None:
    """The new default must not change what a court-less clip answers.

    The scene video carries no court, so the v2 segment scanner finds nothing
    and ``auto`` hands the clip to the legacy shot pipeline it used before.
    """
    video = _prepare(tmp_path)
    plan = _two_person_plan()
    auto = _run(video, tmp_path / "out-auto", tmp_path / "cache", plan)
    assert auto.returncode == 0, auto.stderr
    legacy = _run(
        video, tmp_path / "out-legacy", tmp_path / "cache", plan, "--court-mode", "legacy"
    )
    assert legacy.returncode == 0, legacy.stderr
    auto_dir = tmp_path / "out-auto" / video.stem
    legacy_dir = tmp_path / "out-legacy" / video.stem
    assert _report(auto_dir)["court_mode"] == "legacy"
    assert (auto_dir / "observations.csv").read_text(
        encoding="utf-8"
    ) == (legacy_dir / "observations.csv").read_text(encoding="utf-8")


def test_auto_reads_the_cached_v2_track_and_reports_3d_stature(tmp_path: Path) -> None:
    """With a v2 npz in the cache, ``auto`` tracks through it, not the shots."""
    video = _prepare(tmp_path)
    _write_track_cache(video, tmp_path / "cache")
    out = tmp_path / "out"
    proc = _run(video, out, tmp_path / "cache", _two_person_plan())
    assert proc.returncode == 0, proc.stderr
    result_dir = out / video.stem
    report = _report(result_dir)
    assert report["court_mode"] == "track_v2"
    assert report["frames_kept"] == GRID_FRAMES
    assert report["skipped_outside_visible"] == 0
    rows = _read_rows(result_dir)
    assert len(rows) == 2 * GRID_FRAMES

    for row, item in zip(rows[:2], (_PERSON_1, _PERSON_2), strict=True):
        x_m, y_m, height = _expected_metres_and_stature(item)
        assert float(row["x_m"]) == pytest.approx(x_m, abs=1e-3)
        assert float(row["y_m"]) == pytest.approx(y_m, abs=1e-3)
        assert height is not None
        assert float(row["height_m"]) == pytest.approx(height, abs=1e-3)
        # the 3D stature replaces the flat-homography answer: a 200 px player
        # is a person here, not the 10 m the old scale produced
        assert 1.2 <= height <= 2.15
        assert float(row["height_m"]) != pytest.approx(10.0, abs=1.0)
    assert {row["shot"] for row in rows} == {"0.000"}


def test_track_v2_skips_grid_times_the_track_calls_absent(tmp_path: Path) -> None:
    video = _prepare(tmp_path)
    _write_track_cache(video, tmp_path / "cache", absent_s=(2.0, 3.0))
    out = tmp_path / "out"
    proc = _run(
        video, out, tmp_path / "cache", _two_person_plan(), "--court-mode", "track_v2"
    )
    assert proc.returncode == 0, proc.stderr
    result_dir = out / video.stem
    report = _report(result_dir)
    absent = [k for k in range(GRID_FRAMES) if 2.0 - 1e-9 <= k * GRID_STEP_S <= 3.0 + 1e-9]
    assert report["skipped_outside_visible"] == len(absent)
    assert report["frames_kept"] == GRID_FRAMES - len(absent)
    rows = _read_rows(result_dir)
    assert len(rows) == 2 * (GRID_FRAMES - len(absent))
    times = {float(row["t"]) for row in rows}
    assert all(not 2.0 - 1e-6 <= t <= 3.0 + 1e-6 for t in times)


def test_one_pass_masks_detected_bboxes_and_decodes_the_segment_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``one_pass`` interleaves detection with the corridor pass.

    Stage 1 (segment discovery, rig refinement) and the streaming tracker are
    replaced here; what this pins is the script's own contract: the segment is
    decoded once at the thinned rate, every detected player bbox is handed to
    the tracker as ``exclude_bboxes``, the legacy shot chain is never touched,
    the stream's poses are saved as the v2 cache, and the buffered rows are
    projected through the final poses with the 3D stature.
    """
    video = _prepare(tmp_path)
    cache = tmp_path / "cache"
    out = tmp_path / "out"
    monkeypatch.setenv("S3_STUB_PLAN", json.dumps(_two_person_plan()))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests"))

    module = _load_export_module()
    rig = _track_rig()
    pose_init = _track_pose(0.0)
    anchors = [_track_pose(0.0), _track_pose(DURATION_S)]

    from tennis_analytics.court.bundle import RigSegment

    monkeypatch.setattr(module, "build_initializer", lambda mode: object())
    monkeypatch.setattr(
        module,
        "discover_rig_segments",
        lambda video_, initializer: [RigSegment(0, 0.0, DURATION_S, 1.0, (rig, pose_init))],
    )
    monkeypatch.setattr(module, "refine_segment_rig", lambda frames, r, p: (r, anchors))

    filtered_calls: list[dict] = []
    window_calls: list[dict] = []
    real_filtered = module.iter_frames_filtered
    real_window = module.iter_frames_window

    def counting_filtered(path, **kwargs):
        filtered_calls.append(kwargs)
        return real_filtered(path, **kwargs)

    def counting_window(path, **kwargs):
        window_calls.append(kwargs)
        return real_window(path, **kwargs)

    monkeypatch.setattr(module, "iter_frames_filtered", counting_filtered)
    monkeypatch.setattr(module, "iter_frames_window", counting_window)
    legacy_calls: list[str] = []
    for name in ("scan_shots", "cached_shot_calibration", "cached_shot_drift"):
        def poisoned(*args, _name=name, **kwargs):
            legacy_calls.append(_name)
            raise AssertionError(f"{_name} must not run in one_pass")

        monkeypatch.setattr(module, name, poisoned)

    seen: list[tuple[float, list[tuple[float, ...]]]] = []

    def fake_streaming(source, rig_, anchor_poses, **kwargs):
        poses = []
        for t, frame, bboxes in source:
            seen.append((float(t), [tuple(float(v) for v in b) for b in bboxes]))
            poses.append(_track_pose(t))
        return poses

    monkeypatch.setattr(module, "track_segment_rotations_streaming", fake_streaming)

    code = module.main(
        [
            "--video",
            str(video),
            "--backend",
            "s3_stub",
            "--backend-module",
            STUB_MODULE,
            "--out",
            str(out),
            "--cache-dir",
            str(cache),
            "--court-mode",
            "one_pass",
        ]
    )
    assert code == 0

    # Stage 1 samples the segment once at 1 Hz; the detection pass decodes it
    # once at the thinned rate, and the corridor pass saw every detection.
    assert len(window_calls) == 1
    assert window_calls[0]["step_s"] == pytest.approx(1.0)
    assert len(filtered_calls) == 1
    assert filtered_calls[0]["step_s"] == pytest.approx(GRID_STEP_S)
    assert len(seen) == GRID_FRAMES
    want = [(80.0, 240.0, 120.0, 440.0), (480.0, 240.0, 520.0, 440.0)]
    assert [b for _, b in seen] == [want for _ in range(GRID_FRAMES)]
    assert legacy_calls == []

    # the stream's poses were saved as the v2 cache
    track = load_court_track(court_track_cache_path(video, cache))
    assert len(track.segments) == 1
    assert len(track.segments[0].poses) == GRID_FRAMES

    result_dir = out / video.stem
    report = _report(result_dir)
    assert report["court_mode"] == "one_pass"
    assert report["frames_kept"] == GRID_FRAMES
    header = (result_dir / "observations.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header == CSV_HEADER
    rows = _read_rows(result_dir)
    assert len(rows) == 2 * GRID_FRAMES
    for row, item in zip(rows[:2], (_PERSON_1, _PERSON_2), strict=True):
        x_m, y_m, height = _expected_metres_and_stature(item)
        assert float(row["x_m"]) == pytest.approx(x_m, abs=1e-3)
        assert float(row["y_m"]) == pytest.approx(y_m, abs=1e-3)
        assert height is not None
        assert float(row["height_m"]) == pytest.approx(height, abs=1e-3)


def test_one_pass_anchor_sampling_caps_a_long_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``one_pass`` Stage 1 must not load a long segment's anchors at 1 Hz.

    The 45 GB regression: a 588 s segment sampled at ``ANCHOR_STEP_S`` = 1.0
    handed ``refine_segment_rig`` ~589 4K frames, which needs at most ~48 well
    spread ones. The step must widen with the segment exactly as
    ``ensure_court_track`` does, so the anchor pool stays capped at 49 frames.
    """
    video = _prepare(tmp_path)
    cache = tmp_path / "cache"
    out = tmp_path / "out"
    long_end_s = 588.0
    monkeypatch.setenv("S3_STUB_PLAN", json.dumps(_two_person_plan()))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests"))

    module = _load_export_module()
    rig = _track_rig()
    pose_init = _track_pose(0.0)
    anchors = [_track_pose(0.0), _track_pose(DURATION_S)]

    from tennis_analytics.court.bundle import RigSegment

    monkeypatch.setattr(module, "build_initializer", lambda mode: object())
    monkeypatch.setattr(
        module,
        "discover_rig_segments",
        lambda video_, initializer: [RigSegment(0, 0.0, long_end_s, 1.0, (rig, pose_init))],
    )

    window_steps: list[float] = []
    anchor_counts: list[int] = []

    def fake_window(path, *, start_s, stop_s, step_s):
        # The same grid iter_frames_window walks, on a video long enough to
        # cover the whole requested window.
        window_steps.append(float(step_s))
        k_min = math.ceil((start_s - 1e-9) / step_s)
        k_max = math.floor((stop_s + 1e-9) / step_s)
        return iter(
            [
                (k * step_s, np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), np.uint8))
                for k in range(k_min, k_max + 1)
            ]
        )

    monkeypatch.setattr(module, "iter_frames_window", fake_window)

    def fake_refine(frames, rig_, pose_):
        anchor_counts.append(len(frames))
        return rig_, anchors

    monkeypatch.setattr(module, "refine_segment_rig", fake_refine)

    def fake_streaming(source, rig_, anchor_poses, **kwargs):
        return [_track_pose(t) for t, _frame, _bboxes in source]

    monkeypatch.setattr(module, "track_segment_rotations_streaming", fake_streaming)

    code = module.main(
        [
            "--video",
            str(video),
            "--backend",
            "s3_stub",
            "--backend-module",
            STUB_MODULE,
            "--out",
            str(out),
            "--cache-dir",
            str(cache),
            "--court-mode",
            "one_pass",
        ]
    )
    assert code == 0

    assert window_steps == [pytest.approx(long_end_s / 48.0)]
    assert anchor_counts == [49]


# ---------------------------------------------------------------------------
# one_pass speed-ups: batch detection, retained Stage 1 frames, the decoder
# ---------------------------------------------------------------------------


def _patch_one_pass_stage1(
    module: object,
    monkeypatch: pytest.MonkeyPatch,
    *,
    retained_frames: tuple[tuple[float, np.ndarray], ...] = (),
    anchor_inits: tuple[FrameCameraPose, ...] = (),
    discover_calls: list[dict] | None = None,
    seen: list[tuple[float, np.ndarray, list[tuple[float, ...]]]] | None = None,
) -> None:
    """Replace Stage 1 and the corridor pass with fixed stand-ins.

    The segment is the whole clip; ``retained_frames`` / ``anchor_inits`` ride
    on it as ``collect_frames=True`` would deliver them. When ``seen`` is
    given, the fake corridor pass records every ``(t, frame, bboxes)`` the
    script streams to it.
    """
    rig = _track_rig()
    pose_init = _track_pose(0.0)
    anchors = [_track_pose(0.0), _track_pose(DURATION_S)]

    from tennis_analytics.court.bundle import RigSegment

    def fake_discover(video_, initializer, **kwargs):
        if discover_calls is not None:
            discover_calls.append(kwargs)
        return [
            RigSegment(
                0,
                0.0,
                DURATION_S,
                1.0,
                (rig, pose_init),
                anchor_inits=anchor_inits,
                retained_frames=retained_frames,
            )
        ]

    monkeypatch.setattr(module, "build_initializer", lambda mode: object())
    monkeypatch.setattr(module, "discover_rig_segments", fake_discover)
    monkeypatch.setattr(module, "refine_segment_rig", lambda frames, r, p, **kw: (r, anchors))

    def fake_streaming(source, rig_, anchor_poses, **kwargs):
        poses = []
        for t, frame, bboxes in source:
            if seen is not None:
                seen.append((float(t), frame, [tuple(float(v) for v in b) for b in bboxes]))
            poses.append(_track_pose(t))
        return poses

    monkeypatch.setattr(module, "track_segment_rotations_streaming", fake_streaming)


def _run_one_pass(
    module: object,
    video: Path,
    out: Path,
    cache: Path,
    *extra: str,
    backend: str = "s3_stub",
    module_name: str = STUB_MODULE,
) -> int:
    return module.main(
        [
            "--video",
            str(video),
            "--backend",
            backend,
            "--backend-module",
            module_name,
            "--out",
            str(out),
            "--cache-dir",
            str(cache),
            "--court-mode",
            "one_pass",
            *extra,
        ]
    )


def test_one_pass_uses_detect_batch_when_the_backend_offers_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``one_pass`` must feed a batching backend through ``detect_batch``.

    The batch stub has no ``detect`` at all, so a one-pass export that still
    calls it per frame dies here; the CSV comparison pins that the batched
    pass writes the same rows in the same order as the per-frame one. The
    corridor pass must receive grey frames, not BGR, so its buffer stays a
    third of the size.
    """
    video = _prepare(tmp_path)
    cache = tmp_path / "cache"
    monkeypatch.setenv("S3_STUB_PLAN", json.dumps(_two_person_plan()))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests"))

    module = _load_export_module()
    seen: list[tuple[float, np.ndarray, list[tuple[float, ...]]]] = []
    _patch_one_pass_stage1(module, monkeypatch, seen=seen)

    out_seq = tmp_path / "out-seq"
    assert _run_one_pass(module, video, out_seq, cache) == 0

    seen.clear()
    out_batch = tmp_path / "out-batch"
    assert (
        _run_one_pass(
            module,
            video,
            out_batch,
            cache,
            backend="s3_batch_stub",
            module_name="fixtures.s3_batch_stub_backend",
        )
        == 0
    )
    assert (
        (out_batch / video.stem / "observations.csv").read_text(encoding="utf-8")
        == (out_seq / video.stem / "observations.csv").read_text(encoding="utf-8")
    )
    assert len(seen) == GRID_FRAMES
    assert all(frame.ndim == 2 and frame.dtype == np.uint8 for _, frame, _ in seen)


def test_one_pass_reuses_retained_frames_without_a_second_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage 1's retained frames are the anchors: no second 1 Hz decode.

    ``discover_rig_segments(collect_frames=True)`` already thinned and kept
    the segment's frames with their lock poses; re-decoding them through
    ``iter_frames_window`` is the second full pass this removes. The retained
    frames and their poses must reach ``refine_segment_rig`` as
    ``init_poses`` instead.
    """
    video = _prepare(tmp_path)
    cache = tmp_path / "cache"
    monkeypatch.setenv("S3_STUB_PLAN", json.dumps(_two_person_plan()))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests"))

    module = _load_export_module()
    retained = tuple(
        (k * 1.0, np.full((FRAME_HEIGHT, FRAME_WIDTH), k % 256, np.uint8)) for k in range(5)
    )
    anchor_inits = (_track_pose(0.0), _track_pose(4.0))
    discover_calls: list[dict] = []
    _patch_one_pass_stage1(
        module,
        monkeypatch,
        retained_frames=retained,
        anchor_inits=anchor_inits,
        discover_calls=discover_calls,
    )

    def poisoned_window(*args, **kwargs):
        raise AssertionError("iter_frames_window must not re-decode retained anchors")

    monkeypatch.setattr(module, "iter_frames_window", poisoned_window)

    refine_calls: list[tuple[int, tuple[FrameCameraPose, ...] | None]] = []
    anchors = [_track_pose(0.0), _track_pose(DURATION_S)]

    def recording_refine(frames, rig_, pose_, *, init_poses=None):
        refine_calls.append((len(frames), init_poses))
        return rig_, anchors

    monkeypatch.setattr(module, "refine_segment_rig", recording_refine)

    out = tmp_path / "out"
    assert _run_one_pass(module, video, out, cache) == 0

    assert discover_calls == [{"collect_frames": True}]
    assert refine_calls == [(5, anchor_inits)]
    assert _report(out / video.stem)["frames_kept"] == GRID_FRAMES


def test_one_pass_honours_the_decoder_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--decoder nvdec`` must route the one-pass detection decode to nvdec.

    Without ffmpeg the nvdec iterator falls back to OpenCV internally, so the
    rows stay identical; what this pins is that the script asks for the
    hardware iterator once per segment instead of always taking the OpenCV
    one.
    """
    video = _prepare(tmp_path)
    cache = tmp_path / "cache"
    monkeypatch.setenv("S3_STUB_PLAN", json.dumps(_two_person_plan()))
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tests"))

    module = _load_export_module()
    _patch_one_pass_stage1(module, monkeypatch)

    nvdec_calls: list[dict] = []
    filtered_calls: list[dict] = []
    real_nvdec = module.iter_frames_nvdec_segments
    real_filtered = module.iter_frames_filtered

    def counting_nvdec(path, **kwargs):
        nvdec_calls.append(kwargs)
        return real_nvdec(path, **kwargs)

    def counting_filtered(path, **kwargs):
        filtered_calls.append(kwargs)
        return real_filtered(path, **kwargs)

    monkeypatch.setattr(module, "iter_frames_nvdec_segments", counting_nvdec)
    monkeypatch.setattr(module, "iter_frames_filtered", counting_filtered)

    out = tmp_path / "out"
    assert _run_one_pass(module, video, out, cache, "--decoder", "nvdec") == 0

    assert len(nvdec_calls) == 1
    assert nvdec_calls[0]["step_s"] == pytest.approx(GRID_STEP_S)
    assert filtered_calls == []
    assert _report(out / video.stem)["frames_kept"] == GRID_FRAMES
