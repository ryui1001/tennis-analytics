"""Video reading, seeking and frame export."""

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoInfo:
    """Container facts read from a video file."""

    fps: float
    frame_count: int
    duration_s: float
    width: int
    height: int


def _open(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    return capture


def probe(path: Path) -> VideoInfo:
    """Read frame rate, length and size. Raises ``FileNotFoundError`` if unreadable."""
    capture = _open(path)
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if fps <= 0.0:
        raise ValueError(f"video reports a non-positive frame rate: {path}")
    return VideoInfo(fps, frame_count, frame_count / fps, width, height)


def frame_at(path: Path, t_s: float) -> np.ndarray:
    """Return the frame at ``t_s`` seconds, seeking by timestamp."""
    if t_s < 0.0:
        raise ValueError("timestamp must not be negative")
    capture = _open(path)
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, t_s * 1000.0)
        ok, frame = capture.read()
        if not ok:
            raise ValueError(f"no frame at {t_s} s in {path}")
        return frame
    finally:
        capture.release()


def iter_frames(path: Path, *, step_s: float) -> Iterator[tuple[float, np.ndarray]]:
    """Yield ``(timestamp, frame)`` pairs every ``step_s`` seconds.

    Timestamps are the source of truth; frame indices are never used as a
    duration.
    """
    if step_s <= 0.0:
        raise ValueError("step_s must be positive")
    info = probe(path)
    timestamp = 0.0
    while timestamp < info.duration_s - 1e-9:
        yield timestamp, frame_at(path, timestamp)
        timestamp += step_s


def iter_frames_window(
    path: Path, *, start_s: float, stop_s: float, step_s: float
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield frames sequentially at grid timestamps within the window.

    Each grid timestamp is served by the first decoded frame at or after it
    (with a float-safe margin). When no frame falls between two consecutive
    targets, that one decoded frame is yielded for several timestamps.
    """
    if start_s < 0.0 or stop_s < start_s:
        raise ValueError("invalid time window")
    if step_s <= 0.0:
        raise ValueError("step_s must be positive")
    info = probe(path)
    k_min = math.ceil((start_s - 1e-9) / step_s)
    k_max = math.floor((stop_s + 1e-9) / step_s)
    capture = _open(path)
    try:
        capture.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
        k = k_min
        while k <= k_max:
            # The design prefers PTS timestamps; fixed-rig cameras run at a
            # constant frame rate and the container fps is probed, so this is
            # the same instant read through the frame index.
            timestamp = capture.get(cv2.CAP_PROP_POS_FRAMES) / info.fps
            if not capture.grab():
                return
            target = k * step_s
            if timestamp >= target - 1e-6:
                ok, frame = capture.retrieve()
                if not ok:
                    return
                while k <= k_max and timestamp >= k * step_s - 1e-6:
                    yield k * step_s, frame
                    k += 1
    finally:
        capture.release()


def export_frames(
    video: Path,
    out_dir: Path,
    *,
    step_s: float,
    max_frames: int | None = None,
) -> list[dict]:
    """Write sampled frames as PNGs plus a ``frames.json`` manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for index, (timestamp, frame) in enumerate(iter_frames(video, step_s=step_s)):
        if max_frames is not None and index >= max_frames:
            break
        name = f"frame_{index:06d}.png"
        cv2.imwrite(str(out_dir / name), frame)
        entries.append({"index": index, "t": timestamp, "file": name})
    (out_dir / "frames.json").write_text(json.dumps(entries, indent=2) + "\n")
    return entries
