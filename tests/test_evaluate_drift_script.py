"""Smoke test for the drift acceptance script itself.

The script must degrade to a clean NOT-passed report on a video that holds
no static shot at all, instead of dying inside OpenCV after minutes of
decoding - the failure path is what tells a human why the run measured
nothing.
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "evaluate_drift.py"


def _tiny_blank_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    for _ in range(4):
        writer.write(np.full((48, 64, 3), 90, np.uint8))
    writer.release()


def test_script_reports_no_shot_without_a_traceback(tmp_path: Path) -> None:
    video = tmp_path / "tiny.mp4"
    _tiny_blank_video(video)
    out = tmp_path / "out"

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--video",
            str(video),
            "--shot-start",
            "0.0",
            "--shot-end",
            "0.1",
            "--out",
            str(out),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert "Traceback" not in proc.stderr, proc.stderr
    assert proc.returncode == 1
    assert "drift acceptance: NOT passed" in proc.stdout
    summary = json.loads((out / "tiny_shot_0.0_0.1_drift_eval.json").read_text(encoding="utf-8"))
    assert summary["per_frame"] == []
    assert summary["corrected"] is None
