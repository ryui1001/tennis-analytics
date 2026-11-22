"""Write a frame-thinned copy of a video for the 30 fps acceptance runs.

The acceptance evaluation must run at both 60 fps and 30 fps per video, but
re-shooting the footage is not an option: the 30 fps version is derived by
keeping every ``keep_every``-th frame and lowering the frame rate by the same
factor, so each kept frame still shows the exact moment it showed in the
source. ``start_s`` / ``end_s`` cut the work down to one window (design §4,
bounding the derivation cost); inside a window the counting restarts, so the
first frame in is always kept. Audio is out of scope.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from tennis_analytics.io.video import probe


def write_thinned_video(
    input_path: Path,
    out_path: Path,
    *,
    start_s: float | None,
    end_s: float | None,
    keep_every: int = 2,
) -> tuple[int, float]:
    """Thin ``input_path`` into ``out_path``; return frames written and out fps.

    Frames with timestamp ``t`` outside ``[start_s, end_s)`` are skipped.
    Of the rest every ``keep_every``-th frame is written, and the writer runs
    at the source fps divided by ``keep_every`` so the output's timestamps
    match the source's.
    """
    if keep_every < 1:
        raise ValueError(f"keep_every must be at least 1, got {keep_every}")
    if start_s is not None and end_s is not None and end_s <= start_s:
        raise ValueError(f"end_s {end_s} must come after start_s {start_s}")
    info = probe(Path(input_path))
    out_fps = info.fps / keep_every

    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError(f"cannot open {input_path}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (info.width, info.height)
    )
    if not writer.isOpened():
        capture.release()
        raise ValueError(f"cannot open a video writer for {out_path}")

    try:
        written = _copy_kept_frames(
            capture,
            writer,
            fps=info.fps,
            start_s=start_s,
            end_s=end_s,
            keep_every=keep_every,
        )
    finally:
        capture.release()
        writer.release()
    return written, out_fps


def _copy_kept_frames(
    capture: cv2.VideoCapture,
    writer: cv2.VideoWriter,
    *,
    fps: float,
    start_s: float | None,
    end_s: float | None,
    keep_every: int,
) -> int:
    """Copy kept frames from capture to writer; return the frames written.

    ``seen`` restarts counting inside the window, so the first frame in is
    always kept, and ``index`` counts source frames to rebuild timestamps.
    """
    written = 0
    seen = 0
    index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        timestamp = index / fps
        index += 1
        if start_s is not None and timestamp < start_s:
            continue
        if end_s is not None and timestamp >= end_s:
            break
        if seen % keep_every == 0:
            writer.write(frame)
            written += 1
        seen += 1
    return written
