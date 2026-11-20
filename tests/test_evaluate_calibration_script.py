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
    spec.loader.exec_module(module)
    return module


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
    blank = np.full((48, 64, 3), 90, np.uint8)
    monkeypatch.setattr(module, "probe", lambda path: SimpleNamespace(fps=60.0))
    monkeypatch.setattr(
        module,
        "iter_frames",
        lambda path, *, step_s: iter([(0.0, blank), (12.0, blank)]),
    )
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
