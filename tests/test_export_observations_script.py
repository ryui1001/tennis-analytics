"""End-to-end tests for the S3 observation-cache export CLI with a stub backend.

Everything real is pre-placed: a static synthetic scene video with two
three-band "players", a high-confidence ``Calibration`` JSON, a shots JSON and
an identity drift track under ``cache_dir``. The stub backend answers each
thinned-grid frame from ``S3_STUB_PLAN``, so the runs are deterministic and
never touch a GPU or the real shot scanner.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from tennis_analytics.court.calibration import Calibration, save_calibration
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
