"""End-to-end smoke test for the acceptance script itself.

The script keeps frames as ``(timestamp, frame)`` tuples, and every pass over
them must unpack before handing a frame to OpenCV.
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.video.shots import Shot

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "evaluate_calibration.py"


def _tiny_blank_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for _ in range(4):
        writer.write(np.full((48, 64, 3), 90, np.uint8))
    writer.release()


def test_script_unpacks_timed_frames_and_writes_its_evidence(tmp_path: Path) -> None:
    """Regression: the pooled-mask pass once fed ``(timestamp, frame)`` tuples
    straight into ``court_line_mask`` and died with ``cv2.error`` before
    writing any evidence."""
    video = tmp_path / "tiny.mp4"
    _tiny_blank_video(video)
    out = tmp_path / "out"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--video",
            str(video),
            "--mode",
            "frame",
            "--step",
            "0.05",
            "--max",
            "2",
            "--out",
            str(out),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert "Traceback" not in proc.stderr, proc.stderr
    summary = out / "tiny.json"
    assert summary.exists(), f"script exited {proc.returncode}: {proc.stderr}"
    payload = json.loads(summary.read_text())
    assert payload["frames"] == 2


def _load_script_module():
    spec = importlib.util.spec_from_file_location("evaluate_calibration_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Worker processes must be able to import the module by name to unpickle
    # the worker function.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_frame_collection_rejects_nonpositive_step(tmp_path: Path) -> None:
    module = _load_script_module()
    video = tmp_path / "tiny.mp4"
    _tiny_blank_video(video)
    with pytest.raises(ValueError, match="step_s must be positive"):
        module.collect_calibrations(video, 0.0, 3, tmp_path / "out", workers=1)


@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_worker_count_is_clamped_to_cpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_script_module()
    video = tmp_path / "tiny.mp4"
    _tiny_blank_video(video)
    real_pool = module.ProcessPoolExecutor
    seen: dict[str, int] = {}

    class SpyPool(real_pool):  # type: ignore[valid-type, misc]
        def __init__(self, **kwargs: object) -> None:
            seen["max_workers"] = int(kwargs["max_workers"])
            super().__init__(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(module, "ProcessPoolExecutor", SpyPool)
    monkeypatch.setattr(module.os, "cpu_count", lambda: 2)
    module.collect_calibrations(video, 0.02, 5, tmp_path / "out", workers=50)
    assert seen["max_workers"] == 2


@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_parallel_frame_collection_matches_serial(tmp_path: Path) -> None:
    module = _load_script_module()
    video = tmp_path / "tiny.mp4"
    _tiny_blank_video(video)
    serial_out = tmp_path / "serial"
    parallel_out = tmp_path / "parallel"

    serial = module.collect_calibrations(video, 0.05, 2, serial_out, workers=1)
    parallel = module.collect_calibrations(video, 0.05, 2, parallel_out, workers=2)

    assert serial[0] == parallel[0]
    assert all(a == b for a, b in zip(serial[1], parallel[1]))
    assert all(np.array_equal(a, b) for a, b in zip(serial[2], parallel[2]))
    assert sorted(p.name for p in serial_out.glob("*.png")) == sorted(
        p.name for p in parallel_out.glob("*.png")
    )


def test_report_survives_failed_video_calibration_with_negative_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression: the summary once died formatting a failed pooled
    calibration's unset measurements with ``float``-style specs.

    The failing state is built directly: the video-level calibration is
    ``failed`` with ``None`` support, ``k1``, reprojection error and
    coverage, there is no annotation to score (corner error ``None``) and one
    negative frame was requested - the exact shape a zooming camera like
    sample2 produces with ``--negative 0.0``. Formatting those ``None`` values
    raised ``TypeError: float() argument must be a string or a real number,
    not 'NoneType'`` after every 4K frame had been decoded and measured, so
    one unformattable field lost the whole ~25-minute run. The report must
    print ``n/a`` instead, and still exit non-zero on its failing verdicts.
    """
    module = _load_script_module()
    monkeypatch.setattr(module, "probe", lambda path: SimpleNamespace(fps=60.0))
    monkeypatch.setattr(module, "temporal_consensus_mask", lambda masks: None)
    failed_video_cal = Calibration(
        np.eye(3),
        None,
        0,
        None,
        None,
        "failed",
        [0, 1],
        image_shape=(48, 64),
    )
    masks = [np.zeros((48, 64), np.uint8), np.zeros((48, 64), np.uint8)]
    monkeypatch.setattr(
        module,
        "collect_calibrations",
        lambda video, step_s, max_frames, out_dir, workers=None: (
            [0.0, 12.0],
            [failed_video_cal, failed_video_cal],
            masks,
        ),
    )
    monkeypatch.setattr(
        module,
        "calibrate_video",
        lambda frames, *, source_frames=None, masks=None: failed_video_cal,
    )
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--video",
            "constructed.mp4",
            "--mode",
            "frame",
            "--step",
            "12",
            "--max",
            "2",
            "--negative",
            "0.0",
            "--out",
            str(out),
        ],
    )

    with pytest.raises(SystemExit) as exit_info:
        module.main()

    printed = capsys.readouterr().out
    # The run ends in a non-zero verdict, but only after printing the report.
    assert exit_info.value.code == 1
    assert "video calibration: failed" in printed
    assert "support=n/a" in printed
    assert "negative frames: 0" in printed
    payload = json.loads((out / "constructed.json").read_text())
    assert payload["negative_frames"] == 1
    assert payload["median_corner_error_px"] is None


def _fake_shot_mode(module, monkeypatch: pytest.MonkeyPatch, cals: list[Calibration]) -> list[int]:
    """Wire the script's shot pipeline to canned shots, calibrations and frames.

    Detecting and calibrating real shots needs minutes of footage; the script
    imports both steps by name, so the seams are patched. The recorded
    ``num_samples`` values prove the script drives ``calibrate_shot`` with the
    ten-sample pooling the design fixes.
    """
    monkeypatch.setattr(module, "probe", lambda path: SimpleNamespace(fps=30.0))
    shots = [Shot(2.0, 12.0, 10.0, 0.9), Shot(20.0, 26.0, 6.0, 0.8)]
    monkeypatch.setattr(module, "detect_static_shots", lambda video, workers=None: shots)
    remaining = list(cals)
    samples: list[int] = []

    def fake_calibrate_shot(video: Path, shot: Shot, *, num_samples: int = 10) -> Calibration:
        samples.append(num_samples)
        return remaining.pop(0)

    monkeypatch.setattr(module, "calibrate_shot", fake_calibrate_shot)
    monkeypatch.setattr(
        module, "frame_at", lambda video, timestamp: np.zeros((48, 64, 3), np.uint8)
    )
    return samples


def _run_shot_mode(module, monkeypatch: pytest.MonkeyPatch, out: Path) -> None:
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "--video", "clip.mp4", "--mode", "shot", "--out", str(out)]
    )
    module.main()


def test_shot_mode_defaults_to_high_rate_verdict_and_writes_per_shot_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--mode shot: one high and one low fit score 0.5, below the 0.9 bar,
    so the run writes its evidence and exits 1."""
    module = _load_script_module()
    high = Calibration(np.eye(3), 1.0, 5, 0.9, 0.8, "high", [0])
    low = Calibration(np.eye(3), 1.0, 5, 0.9, 0.8, "low", [0])
    samples = _fake_shot_mode(module, monkeypatch, [high, low])
    out = tmp_path / "out"

    with pytest.raises(SystemExit) as exit_info:
        _run_shot_mode(module, monkeypatch, out)

    assert exit_info.value.code == 1
    assert samples == [10, 10]
    payload = json.loads((out / "clip_shots.json").read_text())
    assert payload["success_rate"] == pytest.approx(0.5)
    assert [shot["start_s"] for shot in payload["shots"]] == [2.0, 20.0]
    assert [shot["duration_s"] for shot in payload["shots"]] == [10.0, 6.0]
    assert [cal["confidence"] for cal in payload["shot_calibrations"]] == ["high", "low"]
    # One overlay per shot, at the interval's middle timestamp.
    assert sorted(p.name for p in out.glob("clip_shot*.png")) == [
        "clip_shot00_t00007.0.png",
        "clip_shot01_t00023.0.png",
    ]
    printed = capsys.readouterr().out
    assert "shots: 2" in printed


def test_shot_mode_exits_zero_when_every_shot_is_high(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _load_script_module()
    high = Calibration(np.eye(3), 1.0, 5, 0.9, 0.8, "high", [0])
    _fake_shot_mode(module, monkeypatch, [high, high])
    out = tmp_path / "out"

    _run_shot_mode(module, monkeypatch, out)  # must not raise SystemExit

    payload = json.loads((out / "clip_shots.json").read_text())
    assert payload["success_rate"] == pytest.approx(1.0)
    assert "S1 acceptance: passed" in capsys.readouterr().out


def test_shot_mode_is_the_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without --mode the script runs the shot pipeline, not the frame sweep."""
    module = _load_script_module()
    high = Calibration(np.eye(3), 1.0, 5, 0.9, 0.8, "high", [0])
    _fake_shot_mode(module, monkeypatch, [high, high])
    monkeypatch.setattr(module, "detect_static_shots", lambda video, workers=None: [])
    out = tmp_path / "out"
    monkeypatch.setattr(
        sys, "argv", [str(SCRIPT), "--video", "clip.mp4", "--out", str(out)]
    )

    with pytest.raises(SystemExit) as exit_info:
        module.main()

    # No shots detected: the run fails rather than reporting an empty pass,
    # and the shot summary - not the frame summary - is what it writes.
    assert exit_info.value.code == 1
    assert (out / "clip_shots.json").exists()
    assert not (out / "clip.json").exists()


def test_shot_mode_forwards_workers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--mode shot must hand --workers to detect_static_shots.

    The flag existed only for the frame sweep, so a shot run silently ignored
    it and detected on a single process. The recorded value is the whole
    contract: whatever the user asked for reaches the detector.
    """
    module = _load_script_module()
    monkeypatch.setattr(module, "probe", lambda path: SimpleNamespace(fps=30.0))
    seen: dict[str, object] = {}

    def fake_detect(video: Path, *, workers: int | None = None) -> list[Shot]:
        seen["workers"] = workers
        return []

    monkeypatch.setattr(module, "detect_static_shots", fake_detect)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPT),
            "--video",
            "clip.mp4",
            "--mode",
            "shot",
            "--workers",
            "5",
            "--out",
            str(tmp_path / "out"),
        ],
    )

    with pytest.raises(SystemExit) as exit_info:  # no shots found exits 1
        module.main()

    assert exit_info.value.code == 1
    assert seen["workers"] == 5
