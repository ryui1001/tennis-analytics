"""Court line detection: surface region, white-line mask, segments and clustering.

The mask is built in two steps. ``court_region`` isolates the playing surface by
its colour family, which survives the shadows and cloud cover that move its
absolute colour strength, so bright structures outside the court can never
contribute a line. ``court_line_mask`` then keeps pixels that are locally
brighter than that surface and close to white. A global brightness threshold
cannot do this job: the blue surface itself is bright, and shadows move the line
brightness by tens of levels.
"""

from dataclasses import dataclass

import cv2
import numpy as np

COURT_SEED_CHROMA_MIN = 30.0
COURT_CHROMA_MIN = 12.0
COURT_HUE_TOL_DEG = 30.0
LINE_TOPHAT_MIN = 18
LINE_CHROMA_MAX = 22.0


def court_region(
    frame: np.ndarray,
    *,
    seed_chroma_min: float = COURT_SEED_CHROMA_MIN,
    chroma_min: float = COURT_CHROMA_MIN,
    hue_tol_deg: float = COURT_HUE_TOL_DEG,
    close_px: int = 25,
    grow_px: int = 10,
) -> np.ndarray:
    """Return a 0/255 mask of the playing surface.

    The surface is found by colour *family*, not by colour strength. A strongly
    chromatic patch seeds the search, and the region then grows to every pixel
    whose L*a*b* chroma direction lies within ``hue_tol_deg`` of that seed's
    average. The reason is illumination: cloud and shadow move the surface
    chroma from 39 down to 33 on a frame, which straddles any fixed threshold,
    while its hue stays inside a few degrees. A threshold that chases brightness
    therefore keeps the lit half of the court and throws away every line painted
    on the shaded half.

    Filling the outer contour of the largest region recovers the surface under
    the net, the players and the shadows that would otherwise split it.
    """
    seed = _seed_surface_hue(frame, seed_chroma_min=seed_chroma_min, close_px=close_px)
    if seed is None:
        return np.zeros(frame.shape[:2], dtype=np.uint8)
    return _grow_surface(*seed, chroma_min=chroma_min, hue_tol_deg=hue_tol_deg, grow_px=grow_px)


def _seed_surface_hue(
    frame: np.ndarray, *, seed_chroma_min: float, close_px: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Find the seed's chroma direction: ``(a, b, chroma, reference, kernel)``.

    ``reference`` is the average L*a*b* chroma vector of the largest strongly
    chromatic patch; ``None`` when no such patch exists or it has no direction.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = lab[:, :, 1] - 128.0
    b = lab[:, :, 2] - 128.0
    chroma = np.hypot(a, b)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px))

    seed = np.where(chroma >= seed_chroma_min, 255, 0).astype(np.uint8)
    seed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed, 8)
    if count <= 1:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    reference = np.array([a[labels == largest].mean(), b[labels == largest].mean()])
    if float(np.linalg.norm(reference)) < 1e-6:
        return None
    return a, b, chroma, reference, kernel


def _grow_surface(
    a: np.ndarray,
    b: np.ndarray,
    chroma: np.ndarray,
    reference: np.ndarray,
    kernel: np.ndarray,
    *,
    chroma_min: float,
    hue_tol_deg: float,
    grow_px: int,
) -> np.ndarray:
    """Grow every pixel of the seed's colour family and fill its largest blob."""
    # cos of the angle between a pixel's chroma direction and the seed's average.
    cosine = (a * reference[0] + b * reference[1]) / (np.maximum(chroma, 1e-6) * np.linalg.norm(reference))
    surface = np.where((chroma >= chroma_min) & (cosine >= np.cos(np.radians(hue_tol_deg))), 255, 0).astype(
        np.uint8
    )
    surface = cv2.morphologyEx(surface, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(surface, 8)
    if count <= 1:
        return np.zeros(a.shape, dtype=np.uint8)
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    blob = np.where(labels == largest, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(blob)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return cv2.dilate(
        filled, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow_px, grow_px))
    )


def court_line_mask(
    frame: np.ndarray,
    *,
    tophat_min: int = LINE_TOPHAT_MIN,
    chroma_max: float = LINE_CHROMA_MAX,
    tophat_px: int | None = None,
) -> np.ndarray:
    """Return a 0/255 mask of white lines painted on the court surface.

    One top-hat kernel cannot fit every line: a line shrinks with distance
    and grows with frame width, so the 21px kernel that matches a near line
    at 1080p erases a 24px line at 4K, while a kernel small enough for a 1px
    far line misses the thick one. With ``tophat_px=None`` the response is
    the maximum of a fine and a coarse top-hat, both scaled to the frame
    width against a 1920px reference. Passing an explicit size keeps the
    single-kernel behaviour.
    """
    region = court_region(frame)
    if not region.any():
        return np.zeros(frame.shape[:2], dtype=np.uint8)
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[:, :, 0].astype(np.uint8)
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)
    if tophat_px is None:
        scale = max(1.0, frame.shape[1] / 1920.0)
        fine_px = max(7, round(9 * scale) | 1)
        coarse_px = max(21, round(31 * scale) | 1)
        kernel_px = (fine_px, coarse_px)
    else:
        kernel_px = (tophat_px,)
    raised: np.ndarray | None = None
    for size in kernel_px:
        tophat = cv2.morphologyEx(
            lightness,
            cv2.MORPH_TOPHAT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)),
        )
        raised = tophat if raised is None else np.maximum(raised, tophat)
    keep = (raised >= tophat_min) & (chroma <= chroma_max)
    mask = np.where(keep, 255, 0).astype(np.uint8)
    return cv2.bitwise_and(mask, region)


def line_angle_from_horizontal(line: "InfiniteLine") -> float:
    """Return the angle between the line and the image's horizontal, in degrees."""
    direction = np.array([-line.normal[1], line.normal[0]])
    angle = float(np.degrees(np.arctan2(direction[1], direction[0])) % 180.0)
    return min(angle, 180.0 - angle)


def line_y_intercept(line: "InfiniteLine") -> float:
    """Return the image ``v`` where the line crosses ``u = 0``."""
    return float(-line.offset / line.normal[1])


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


@dataclass
class _Group:
    """Accumulated state of one collinear cluster while segments merge in."""

    weight: float
    normal_sum: np.ndarray
    offset_sum: float
    normal: np.ndarray
    offset: float


def cluster_collinear(
    segments: list[Segment],
    *,
    angle_tol_deg: float = 3.0,
    offset_tol_px: float = 4.0,
) -> list[InfiniteLine]:
    """Merge segments that share a direction and an offset within tolerance."""
    groups: list[_Group] = []
    for segment in segments:
        line = segment_to_line(segment)
        weight = segment.length
        match = None
        for group in groups:
            cosine = float(group.normal @ line.normal)
            angle = float(np.degrees(np.arccos(np.clip(abs(cosine), 0.0, 1.0))))
            sign = 1.0 if cosine >= 0.0 else -1.0
            offset = sign * line.offset
            if angle <= angle_tol_deg and abs(offset - group.offset) <= offset_tol_px:
                match = (group, sign, offset)
                break
        if match is None:
            groups.append(
                _Group(
                    weight=weight,
                    normal_sum=line.normal * weight,
                    offset_sum=line.offset * weight,
                    normal=line.normal,
                    offset=line.offset,
                )
            )
            continue
        group, sign, offset = match
        group.weight += weight
        candidate_sum = group.normal_sum + sign * line.normal * weight
        if np.isclose(np.linalg.norm(candidate_sum), 0.0):
            # The incoming segment cancels the accumulator to zero, which
            # means the group's canonical normal already points the other
            # way: flip the running sums so they stay aligned with it and
            # the norm guard inside _canonical never trips. Flipping on
            # every canonical flip instead would reweight ordinary merges
            # and change the solver's golden fits.
            group.normal_sum = -group.normal_sum
            group.offset_sum = -group.offset_sum
            candidate_sum = group.normal_sum + sign * line.normal * weight
        group.normal_sum = candidate_sum
        group.offset_sum += offset * weight
        normal, canonical_offset = _canonical(
            group.normal_sum, group.offset_sum / group.weight
        )
        group.normal = normal
        group.offset = canonical_offset
    return [InfiniteLine(group.normal, group.offset, group.weight) for group in groups]


def line_intersection(a: InfiniteLine, b: InfiniteLine) -> np.ndarray | None:
    """Return the finite intersection of two lines, or ``None`` if parallel.

    Lives here because the two-family vanishing-point design that once owned it
    was abandoned; only this helper of plain line geometry remains in use.
    """
    line_a = np.array([a.normal[0], a.normal[1], a.offset])
    line_b = np.array([b.normal[0], b.normal[1], b.offset])
    point = np.cross(line_a, line_b)
    if abs(point[2]) <= 1e-9 * np.linalg.norm(point):
        return None
    return point[:2] / point[2]
