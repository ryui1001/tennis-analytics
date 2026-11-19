"""White line detection: mask, segments and collinear clustering."""

from dataclasses import dataclass

import cv2
import numpy as np


def white_line_mask(
    frame: np.ndarray,
    *,
    lightness_min: int = 180,
    chroma_max: float = 40.0,
) -> np.ndarray:
    """Return a 0/255 mask of bright, unsaturated pixels."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0].astype(np.float32)
    a = lab[:, :, 1].astype(np.float32) - 128.0
    b = lab[:, :, 2].astype(np.float32) - 128.0
    chroma = np.hypot(a, b)
    keep = (lightness >= lightness_min) & (chroma <= chroma_max)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    mask[keep] = 255
    return mask


@dataclass(frozen=True, eq=False)
class Segment:
    """A detected straight segment, in pixels."""

    p0: np.ndarray
    p1: np.ndarray

    @property
    def length(self) -> float:
        return float(np.linalg.norm(self.p1 - self.p0))


@dataclass(frozen=True, eq=False)
class InfiniteLine:
    """A line ``normal @ x + offset == 0`` with a unit normal.

    ``weight`` is the total length of the segments merged into the line, and is
    used to rank lines when only two per direction are needed.
    """

    normal: np.ndarray
    offset: float
    weight: float = 0.0


def _canonical(normal: np.ndarray, offset: float) -> tuple[np.ndarray, float]:
    """Normalise the normal and make its first non-zero component positive."""
    normal = np.asarray(normal, dtype=float)
    norm = np.linalg.norm(normal)
    if np.isclose(norm, 0.0):
        raise ValueError("line has no direction")
    normal = normal / norm
    first_nonzero = np.flatnonzero(np.abs(normal) > 1e-12)[0]
    if normal[first_nonzero] < 0:
        normal = -normal
        offset = -offset
    return normal, float(offset)


def detect_segments(mask: np.ndarray, *, min_length_px: float = 40.0) -> list[Segment]:
    """Detect straight segments with a probabilistic Hough transform."""
    found = cv2.HoughLinesP(
        mask,
        1,
        np.pi / 180.0,
        threshold=max(20, int(min_length_px * 0.5)),
        minLineLength=min_length_px,
        maxLineGap=8,
    )
    if found is None:
        return []
    segments = []
    for x0, y0, x1, y1 in np.asarray(found).reshape(-1, 4):
        segment = Segment(np.array([x0, y0], float), np.array([x1, y1], float))
        if segment.length >= min_length_px:
            segments.append(segment)
    return segments


def segment_to_line(segment: Segment) -> InfiniteLine:
    """Return the infinite line that carries the segment."""
    direction = segment.p1 - segment.p0
    normal, _ = _canonical(np.array([-direction[1], direction[0]]), 0.0)
    return InfiniteLine(normal, -float(normal @ segment.p0))


def cluster_collinear(
    segments: list[Segment],
    *,
    angle_tol_deg: float = 3.0,
    offset_tol_px: float = 4.0,
) -> list[InfiniteLine]:
    """Merge segments that share a direction and an offset within tolerance."""
    groups: list[dict] = []
    for segment in segments:
        line = segment_to_line(segment)
        weight = segment.length
        match = None
        for group in groups:
            cosine = float(group["normal"] @ line.normal)
            angle = float(np.degrees(np.arccos(np.clip(abs(cosine), 0.0, 1.0))))
            sign = 1.0 if cosine >= 0.0 else -1.0
            offset = sign * line.offset
            if angle <= angle_tol_deg and abs(offset - group["offset"]) <= offset_tol_px:
                match = (group, sign, offset)
                break
        if match is None:
            groups.append(
                {
                    "weight": weight,
                    "normal_sum": line.normal * weight,
                    "offset_sum": line.offset * weight,
                    "normal": line.normal,
                    "offset": line.offset,
                }
            )
            continue
        group, sign, offset = match
        group["weight"] += weight
        group["normal_sum"] = group["normal_sum"] + sign * line.normal * weight
        group["offset_sum"] += offset * weight
        normal, canonical_offset = _canonical(
            group["normal_sum"], group["offset_sum"] / group["weight"]
        )
        group["normal"] = normal
        group["offset"] = canonical_offset
    return [InfiniteLine(group["normal"], group["offset"], group["weight"]) for group in groups]
