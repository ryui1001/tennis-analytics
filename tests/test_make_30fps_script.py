"""Tests for the frame-thinned video writer used by the 30 fps checks."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fixtures.synthetic_video import write_static_video

from tennis_analytics.io.thinning import write_thinned_video

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "make_30fps.py"


def _read_frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    return frames


def _mean_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    small_a = cv2.resize(a, (160, 120))
    small_b = cv2.resize(b, (160, 120))
    return float(np.abs(small_a.astype(float) - small_b.astype(float)).mean())


def test_thinned_video_has_half_the_frames_at_half_the_rate(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    write_static_video(source, fps=60.0, frames=60, marker_speed_px=16.0)
    out = tmp_path / "thin.mp4"
    count, fps = write_thinned_video(source, out, start_s=None, end_s=None)
    assert count == 30
    assert fps == pytest.approx(30.0)
    assert len(_read_frames(out)) == 30


def test_thinned_frame_matches_the_even_source_frame(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    write_static_video(source, fps=30.0, frames=30, marker_speed_px=16.0)
    out = tmp_path / "thin.mp4"
    write_thinned_video(source, out, start_s=None, end_s=None)
    thinned = _read_frames(out)
    source_frames = _read_frames(source)
    frame = thinned[5]
    even = _mean_abs_diff(frame, source_frames[10])
    odd_before = _mean_abs_diff(frame, source_frames[9])
    odd_after = _mean_abs_diff(frame, source_frames[11])
    assert even < odd_before
    assert even < odd_after


def test_window_flags_limit_the_written_range(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    write_static_video(source, fps=60.0, frames=60, marker_speed_px=16.0)
    out = tmp_path / "thin.mp4"
    count, fps = write_thinned_video(source, out, start_s=0.2, end_s=0.6)
    # source frames 12..35 cover [0.2, 0.6) s: 24 frames, half kept.
    assert count == 12
    assert fps == pytest.approx(30.0)
    thinned = _read_frames(out)
    source_frames = _read_frames(source)
    assert _mean_abs_diff(thinned[0], source_frames[12]) < _mean_abs_diff(
        thinned[0], source_frames[13]
    )
    assert _mean_abs_diff(thinned[-1], source_frames[34]) < _mean_abs_diff(
        thinned[-1], source_frames[33]
    )


def test_keep_every_other_than_two_is_applied(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    write_static_video(source, fps=30.0, frames=30, marker_speed_px=16.0)
    out = tmp_path / "thin.mp4"
    count, fps = write_thinned_video(source, out, start_s=None, end_s=None, keep_every=3)
    assert count == 10
    assert fps == pytest.approx(10.0)


def test_script_writes_the_thinned_video(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    write_static_video(source, fps=60.0, frames=60, marker_speed_px=16.0)
    out = tmp_path / "thin.mp4"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(source),
            "--out",
            str(out),
            "--keep-every",
            "2",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "30 frames" in proc.stdout
    assert len(_read_frames(out)) == 30


def test_full_length_derivation_needs_no_window(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    write_static_video(source, fps=60.0, frames=120, marker_speed_px=16.0)
    out = tmp_path / "full_thin.mp4"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(source),
            "--out",
            str(out),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "60 frames" in proc.stdout
    thinned = _read_frames(out)
    assert len(thinned) == 60
    source_frames = _read_frames(source)
    # verify even-frame correspondence across full length
    assert _mean_abs_diff(thinned[15], source_frames[30]) < _mean_abs_diff(
        thinned[15], source_frames[29]
    )
    assert _mean_abs_diff(thinned[45], source_frames[90]) < _mean_abs_diff(
        thinned[45], source_frames[91]
    )

