"""Synthetic videos shared by tests that need a real mp4 file on disk.

Frames are a fixed court-like pattern: grey background, white boundary and
net lines, and one dark marker band. ``marker_speed_px`` shifts the marker by
that many pixels per frame while leaving the lines untouched, so ``0.0``
gives a perfectly static shot and a positive value lets thinning and
frame-correspondence tests tell frames apart.
"""

from pathlib import Path

import cv2
import numpy as np

FRAME_WIDTH = 640
FRAME_HEIGHT = 480


def _frame(index: int, *, marker_speed_px: float, marker_offset: int) -> np.ndarray:
    frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 90, np.uint8)
    corners = [(60, 60), (580, 60), (580, 420), (60, 420)]
    for start, end in zip(corners, corners[1:] + corners[:1], strict=True):
        cv2.line(frame, start, end, (235, 235, 235), 3)
    cv2.line(frame, (320, 60), (320, 420), (235, 235, 235), 2)
    x = int(120.0 + marker_speed_px * (index + marker_offset)) % FRAME_WIDTH
    cv2.rectangle(frame, (x, 200), (x + 24, 280), (15, 15, 15), -1)
    return frame


def write_static_video(
    path: Path,
    *,
    fps: float,
    frames: int,
    marker_offset: int = 0,
    marker_speed_px: float = 0.0,
) -> None:
    """Write ``frames`` frames at ``fps`` to ``path`` with the mp4v codec."""
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (FRAME_WIDTH, FRAME_HEIGHT)
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open a video writer for {path}")
    try:
        for index in range(frames):
            frame = _frame(index, marker_speed_px=marker_speed_px, marker_offset=marker_offset)
            writer.write(frame)
    finally:
        writer.release()
    if not path.is_file():
        raise RuntimeError(f"the video writer produced no file at {path}")
