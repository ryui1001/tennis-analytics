"""End-to-end smoke test for the acceptance script itself.

The script keeps frames as ``(timestamp, frame)`` tuples, and every pass over
them must unpack before handing a frame to OpenCV.
"""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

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
