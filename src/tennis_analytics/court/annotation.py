"""The four manually marked court corners, used as ground truth."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CornerAnnotation:
    """Four court corners in image pixels.

    The order is near-left, near-right, far-right, far-left. A file with any
    other order, or with a non-convex quad, is rejected when it is read, because
    a silent swap would corrupt every later measurement.
    """

    video: str
    frame_index: int
    frame_time_s: float
    corners_px: list[list[float]]


def _validate(corners) -> np.ndarray:
    points = np.asarray(corners, dtype=float)
    if points.shape != (4, 2):
        raise ValueError(f"expected four 2D corners, got shape {points.shape}")
    crosses = []
    for index in range(4):
        a, b, c = points[index], points[(index + 1) % 4], points[(index + 2) % 4]
        first = b - a
        second = c - b
        crosses.append(float(first[0] * second[1] - first[1] * second[0]))
    if not (all(value > 0.0 for value in crosses) or all(value < 0.0 for value in crosses)):
        raise ValueError("corners must form a convex quad in near-left, near-right, far-right, far-left order")
    return points


def parse_corners(text: str) -> list[list[float]]:
    """Parse ``"x1,y1;x2,y2;x3,y3;x4,y4"`` and validate the order."""
    try:
        corners = [
            [float(value) for value in pair.split(",")] for pair in text.strip().split(";")
        ]
    except ValueError as error:
        raise ValueError(f"could not parse corners: {text!r}") from error
    _validate(corners)
    return corners


def save_annotation(annotation: CornerAnnotation, path: Path) -> None:
    """Validate and write the annotation as JSON."""
    _validate(annotation.corners_px)
    payload = {
        "video": annotation.video,
        "frame_index": annotation.frame_index,
        "frame_time_s": annotation.frame_time_s,
        "corners_px": [[float(value) for value in corner] for corner in annotation.corners_px],
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")


def load_annotation(path: Path) -> CornerAnnotation:
    """Read and validate an annotation file."""
    payload = json.loads(Path(path).read_text())
    corners = [[float(value) for value in corner] for corner in payload["corners_px"]]
    _validate(corners)
    return CornerAnnotation(
        video=str(payload["video"]),
        frame_index=int(payload["frame_index"]),
        frame_time_s=float(payload["frame_time_s"]),
        corners_px=corners,
    )
