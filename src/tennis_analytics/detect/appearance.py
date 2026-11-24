"""Court-projected appearance features for one person bbox (S2 side, design §5.2).

A detection is described to tracking by the median colour of three body bands —
shirt, shorts, shoes — and by a rough court-projected height and width. Nothing
here opens a video or runs a model: it reads pixels already inside a bbox and a
calibration, and it never guesses. A band whose usable pixels are too few, or a
projection that falls off the frame, comes back as ``None`` so the tracker can
tell "not measurable" from "measured".
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.geometry import COURT_CORNERS_M, court_markings
from tennis_analytics.court.project import to_court_meters, to_image_pixels
from tennis_analytics.detect.base import PersonObservation

# Body bands as fractions of the bbox height, top to bottom (design §5.2 table).
SHIRT_BAND = (0.20, 0.45)
SHORT_BAND = (0.45, 0.70)
SHOE_BAND = (0.85, 1.00)

# A band with fewer usable pixels than this fraction of the bbox is unreliable.
MIN_BAND_AREA_RATIO = 0.05

# HSV distance within which a court-region pixel counts as court surface, and so
# is dropped before the band median. Provisional (§9); change with a note.
COURT_COLOUR_MAX_DIST = 40.0


@dataclass(frozen=True)
class AppearanceFeatures:
    """Court-projected physique and the three band medians, each ``None`` if not measurable."""

    height_m: float | None
    width_m: float | None
    shirt_hsv: tuple[float, float, float] | None
    short_hsv: tuple[float, float, float] | None
    shoe_hsv: tuple[float, float, float] | None


@dataclass(frozen=True)
class AppearanceContext:
    """Precomputed per-frame appearance caches (HSV, court and line masks, surface colour).

    The full-frame exclusion mask is deliberately *not* materialised: a
    frame-wide ``_hsv_distance`` costs 44 ms at 1080p and 176 ms at 4K for what
    ``extract_appearance`` only ever reads inside a bbox, so the court-colour
    test runs on each bbox crop instead. ``exclude`` stays available for a
    caller that genuinely wants the whole mask, computed on demand.
    """

    hsv: np.ndarray
    court_u8: np.ndarray
    line_u8: np.ndarray
    surface_hsv: tuple[float, float, float] | None

    @property
    def exclude(self) -> np.ndarray:
        """Full-frame exclusion mask, assembled from the stored parts."""
        return _exclusion_from_parts(
            self.hsv, self.court_u8, self.line_u8, self.surface_hsv
        )


@dataclass(frozen=True)
class FastAppearanceContext:
    """Court/line masks and surface colour with no full-frame HSV array.

    ``hsv`` is always ``None``: ``extract_appearance`` converts only the bbox
    crop it actually reads, which is what keeps a 4K frame affordable when
    every frame of a shot pays for the masks only once.
    """

    hsv: None
    court_u8: np.ndarray
    line_u8: np.ndarray
    surface_hsv: tuple[float, float, float] | None


class AppearanceMaskCache:
    """Per-shot court/line masks and surface colour, reused across frames.

    The masks depend only on the calibration's *rounded* pixel geometry, so
    consecutive frames of one drifting shot whose projection rounds identically
    share one pair of arrays. The surface colour is measured on a strided
    sample of the court's bounding box and reused for ``SURFACE_REUSE_S``
    within the same shot: lighting moves slowly, and a full-resolution median
    per frame is not worth the last decimal.
    """

    SURFACE_REUSE_S = 0.5
    SURFACE_STRIDE = 2

    def __init__(self) -> None:
        self._masks: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        self._surface_shot: float | None = None
        self._surface_time: float | None = None
        self._surface: tuple[float, float, float] | None = None

    def prepare(
        self,
        frame_bgr: np.ndarray,
        cal: Calibration,
        *,
        shot_start_s: float,
        timestamp: float,
    ) -> FastAppearanceContext:
        """Return the frame's masks and surface colour, reusing what still fits."""
        key = _rounded_court_geometry(cal)
        entry = self._masks.get(key)
        if entry is None:
            if len(self._masks) >= 4:
                self._masks.clear()
            entry = _court_and_line_masks_u8(cal, frame_bgr.shape)
            self._masks[key] = entry
        court_u8, line_u8 = entry

        reusable = (
            self._surface is not None
            and self._surface_shot == shot_start_s
            and self._surface_time is not None
            and abs(timestamp - self._surface_time) <= self.SURFACE_REUSE_S
        )
        if not reusable:
            self._surface = (
                _court_surface_colour_strided(
                    frame_bgr, court_u8, line_u8, self.SURFACE_STRIDE
                )
                if court_u8.any()
                else None
            )
            self._surface_shot = shot_start_s
            self._surface_time = timestamp
        return FastAppearanceContext(
            hsv=None, court_u8=court_u8, line_u8=line_u8, surface_hsv=self._surface
        )


def _rounded_court_geometry(cal: Calibration) -> tuple:
    """Hashable rounded-pixel identity of a calibration's court projection."""
    parts: list[object] = []
    polygon = to_image_pixels(cal, COURT_CORNERS_M)
    if np.all(np.isfinite(polygon)):
        parts.append(tuple(np.round(polygon).astype(np.int64).ravel().tolist()))
    else:
        parts.append(None)
    ends_list: list[tuple] = []
    for line in court_markings():
        ends = to_image_pixels(cal, np.array([line.p0, line.p1], dtype=float))
        if np.all(np.isfinite(ends)):
            ends_list.append(tuple(np.round(ends).astype(np.int64).ravel().tolist()))
    parts.append(tuple(ends_list))
    return tuple(parts)


def prepare_appearance_context(
    frame_bgr: np.ndarray, cal: Calibration
) -> AppearanceContext:
    """Precompute the frame-wide HSV, court/line masks and surface colour once."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    court_u8, line_u8 = _court_and_line_masks_u8(cal, frame_bgr.shape)
    surface = (
        _court_surface_colour_u8(hsv, court_u8, line_u8)
        if court_u8.any()
        else None
    )
    return AppearanceContext(
        hsv=hsv, court_u8=court_u8, line_u8=line_u8, surface_hsv=surface
    )


def extract_appearance(
    frame_bgr: np.ndarray,
    obs: PersonObservation,
    cal: Calibration,
    *,
    context: AppearanceContext | FastAppearanceContext | None = None,
) -> AppearanceFeatures:
    """Return the appearance features for ``obs``'s bbox, or ``None`` per feature.

    Court surface and painted lines are masked out (projected through the
    calibration) so they cannot pollute a band median. A projection that breaks
    (a point at or beyond the horizon, or a non-finite result) yields ``None``
    for that measurement rather than raising.
    """
    x0, y0, x1, y1 = (float(v) for v in obs.bbox_px)
    if x1 <= x0 or y1 <= y0:
        return AppearanceFeatures(None, None, None, None, None)
    height_m, width_m = _physique_meters(cal, (x0, y0, x1, y1))

    xi0 = max(0, int(np.floor(min(x0, x1))))
    xi1 = min(frame_bgr.shape[1], int(np.ceil(max(x0, x1))))
    yi0 = max(0, int(np.floor(min(y0, y1))))
    yi1 = min(frame_bgr.shape[0], int(np.ceil(max(y0, y1))))
    if xi1 <= xi0 or yi1 <= yi0:
        return AppearanceFeatures(height_m, width_m, None, None, None)

    if context is None:
        context = prepare_appearance_context(frame_bgr, cal)
    if context.hsv is None:
        hsv_crop = cv2.cvtColor(frame_bgr[yi0:yi1, xi0:xi1], cv2.COLOR_BGR2HSV)
    else:
        hsv_crop = context.hsv[yi0:yi1, xi0:xi1]
    court_crop = context.court_u8[yi0:yi1, xi0:xi1] > 0
    exclude_crop = context.line_u8[yi0:yi1, xi0:xi1] > 0
    if context.surface_hsv is not None and court_crop.any():
        near_court = _hsv_distance(hsv_crop, context.surface_hsv) <= COURT_COLOUR_MAX_DIST
        exclude_crop = exclude_crop | (court_crop & near_court)

    bbox_area = float((xi1 - xi0) * (yi1 - yi0))
    crop_bbox = (0, 0, xi1 - xi0, yi1 - yi0)
    shirt = _band_median(hsv_crop, exclude_crop, crop_bbox, SHIRT_BAND, bbox_area)
    short = _band_median(hsv_crop, exclude_crop, crop_bbox, SHORT_BAND, bbox_area)
    shoe = _band_median(hsv_crop, exclude_crop, crop_bbox, SHOE_BAND, bbox_area)
    return AppearanceFeatures(height_m, width_m, shirt, short, shoe)


def _physique_meters(
    cal: Calibration, bbox: tuple[float, float, float, float]
) -> tuple[float | None, float | None]:
    """Project the bbox top/bottom midpoints and the two bottom corners to metres."""
    x0, y0, x1, y1 = bbox
    mid_x = (x0 + x1) / 2.0
    height = _metres_distance(cal, (mid_x, y0), (mid_x, y1))
    width = _metres_distance(cal, (x0, y1), (x1, y1))
    return height, width


def _metres_distance(
    cal: Calibration, p_px: tuple[float, float], q_px: tuple[float, float]
) -> float | None:
    """Court-plane distance between two pixels, or ``None`` if either breaks."""
    points = np.array([p_px, q_px], dtype=float)
    if not np.all(np.isfinite(points)):
        return None
    try:
        metres = np.asarray(to_court_meters(cal, points), dtype=float)
    except (ValueError, FloatingPointError):
        return None
    if metres.shape != (2, 2) or not np.all(np.isfinite(metres)):
        return None
    return float(np.linalg.norm(metres[1] - metres[0]))


def _uint8_hist_median_3ch(
    hsv_roi: np.ndarray, mask_u8: np.ndarray, n: int
) -> tuple[float, float, float]:
    """Exact channel-wise median of ``hsv_roi`` where ``mask_u8`` is non-zero."""
    medians: list[float] = []
    idx1 = (n - 1) // 2 + 1
    idx2 = n // 2 + 1
    for channel in range(3):
        hist = cv2.calcHist([hsv_roi], [channel], mask_u8, [256], [0, 256]).ravel()
        cdf = np.cumsum(hist.astype(np.int64))
        v1 = int(np.searchsorted(cdf, idx1))
        v2 = int(np.searchsorted(cdf, idx2))
        medians.append((v1 + v2) / 2.0)
    return (medians[0], medians[1], medians[2])


def _band_median(
    hsv: np.ndarray,
    exclude: np.ndarray,
    bbox: tuple[int, int, int, int],
    band: tuple[float, float],
    bbox_area: float,
) -> tuple[float, float, float] | None:
    """Median HSV of the usable pixels in one band, or ``None`` if too few remain."""
    xi0, yi0, xi1, yi1 = bbox
    span = yi1 - yi0
    top = yi0 + round(band[0] * span)
    bottom = yi0 + round(band[1] * span)
    if bottom <= top:
        return None
    region = slice(top, bottom), slice(xi0, xi1)
    kept_u8 = (~exclude[region]).astype(np.uint8)
    n = int(cv2.countNonZero(kept_u8))
    if n / bbox_area < MIN_BAND_AREA_RATIO:
        return None
    return _uint8_hist_median_3ch(hsv[region], kept_u8, n)


def _exclusion_mask(cal: Calibration, shape: tuple[int, ...], hsv: np.ndarray) -> np.ndarray:
    """Pixels that are court surface, a painted line, or off the calibrated court."""
    court_u8, line_u8 = _court_and_line_masks_u8(cal, shape)
    surface = (
        _court_surface_colour_u8(hsv, court_u8, line_u8) if court_u8.any() else None
    )
    return _exclusion_from_parts(hsv, court_u8, line_u8, surface)


def _exclusion_from_parts(
    hsv: np.ndarray,
    court_u8: np.ndarray,
    line_u8: np.ndarray,
    surface: tuple[float, float, float] | None,
) -> np.ndarray:
    """Full-frame exclusion from precomputed masks and the surface colour."""
    exclude = line_u8 > 0
    if surface is not None and court_u8.any():
        near_court = _hsv_distance(hsv, surface) <= COURT_COLOUR_MAX_DIST
        exclude = exclude | ((court_u8 > 0) & near_court)
    return exclude


def _court_and_line_masks(
    cal: Calibration, shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks for the projected court quadrilateral and its painted lines."""
    court_u8, line_u8 = _court_and_line_masks_u8(cal, shape)
    return court_u8 > 0, line_u8 > 0


def _court_and_line_masks_u8(
    cal: Calibration, shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """uint8 (0 or 255) masks for the court quadrilateral and its painted lines.

    The dilation runs only on the padded bounding box of the drawn endpoints:
    every painted pixel lies within ``thickness`` of an endpoint and the kernel
    grows it by ``radius``, so a crop padded by both (plus two) keeps a zero
    border identical to the full frame's and dilates to bit-identical output
    without touching the blank rest of the frame.
    """
    height, width = shape[0], shape[1]
    court_u8 = np.zeros((height, width), dtype=np.uint8)
    line_u8 = np.zeros((height, width), dtype=np.uint8)
    try:
        polygon = to_image_pixels(cal, COURT_CORNERS_M)
        if np.all(np.isfinite(polygon)):
            cv2.fillConvexPoly(court_u8, np.round(polygon).astype(np.int32), 255)

        endpoints = []
        for line in court_markings():
            ends = to_image_pixels(cal, np.array([line.p0, line.p1], dtype=float))
            if np.all(np.isfinite(ends)):
                endpoints.append(ends)
        if endpoints:
            thickness = max(3, round(width * 0.01))
            radius = max(2, round(width * 0.004))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            xs = np.concatenate([ends[:, 0] for ends in endpoints])
            ys = np.concatenate([ends[:, 1] for ends in endpoints])
            pad = thickness + radius + 2
            bx0 = max(0, int(np.floor(xs.min())) - pad)
            bx1 = min(width, int(np.ceil(xs.max())) + pad + 1)
            by0 = max(0, int(np.floor(ys.min())) - pad)
            by1 = min(height, int(np.ceil(ys.max())) + pad + 1)
            if bx1 > bx0 and by1 > by0:
                # The layer is allocated at the padded endpoint box, not the
                # frame: every drawn pixel lies inside it, so the crop holds
                # the full frame's content and the dilation sees the same zeros.
                layer = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
                for ends in endpoints:
                    p0 = (round(ends[0][0]) - bx0, round(ends[0][1]) - by0)
                    p1 = (round(ends[1][0]) - bx0, round(ends[1][1]) - by0)
                    cv2.line(layer, p0, p1, 255, thickness)
                line_u8[by0:by1, bx0:bx1] = cv2.dilate(layer, kernel)
    except (ValueError, cv2.error):
        pass
    return court_u8, line_u8


def _court_surface_colour_u8(
    hsv: np.ndarray, court_u8: np.ndarray, line_u8: np.ndarray
) -> tuple[float, float, float] | None:
    """Median HSV of the court surface from uint8 (0/255) court and line masks."""
    x, y, w, h = cv2.boundingRect(court_u8)
    if w == 0 or h == 0:
        return None
    roi_court = court_u8[y : y + h, x : x + w]
    roi_line = line_u8[y : y + h, x : x + w]
    roi_mask = cv2.bitwise_and(roi_court, cv2.bitwise_not(roi_line))
    n = int(cv2.countNonZero(roi_mask))
    if n == 0:
        return None
    roi_hsv = hsv[y : y + h, x : x + w]
    return _uint8_hist_median_3ch(roi_hsv, roi_mask, n)


def _court_surface_colour_strided(
    frame_bgr: np.ndarray,
    court_u8: np.ndarray,
    line_u8: np.ndarray,
    stride: int,
) -> tuple[float, float, float] | None:
    """Median HSV of the court surface from a strided sample of its bounding box.

    The surface colour gates a 40-unit colour test, so a median over every
    other pixel of the court's bounding box answers it as well as the full
    median while converting a fraction of the frame.
    """
    x, y, w, h = cv2.boundingRect(court_u8)
    if w == 0 or h == 0:
        return None
    roi_court = court_u8[y : y + h, x : x + w][::stride, ::stride]
    roi_line = line_u8[y : y + h, x : x + w][::stride, ::stride]
    roi_mask = cv2.bitwise_and(roi_court, cv2.bitwise_not(roi_line))
    n = int(cv2.countNonZero(roi_mask))
    if n == 0:
        return None
    crop = frame_bgr[y : y + h, x : x + w][::stride, ::stride]
    roi_hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return _uint8_hist_median_3ch(roi_hsv, roi_mask, n)


def _court_surface_colour(
    hsv: np.ndarray, court_region: np.ndarray, line_mask: np.ndarray
) -> tuple[float, float, float] | None:
    """Median HSV of the court surface, excluding its own painted lines."""
    court_u8 = np.where(court_region, np.uint8(255), np.uint8(0))
    line_u8 = np.where(line_mask, np.uint8(255), np.uint8(0))
    return _court_surface_colour_u8(hsv, court_u8, line_u8)


def _hsv_distance(hsv: np.ndarray, target: tuple[float, float, float]) -> np.ndarray:
    """Per-pixel float32 distance to a target HSV, hue circular over 0..180.

    8-bit channels span at most ~372 units of distance, far inside float32's
    exact-integer range, so the wider type would only double the bandwidth of
    the one test that runs on every bbox pixel.
    """
    hue = hsv[:, :, 0].astype(np.float32)
    hue_delta = np.abs(hue - np.float32(target[0]))
    hue_delta = np.minimum(hue_delta, np.float32(180.0) - hue_delta)
    sat_delta = hsv[:, :, 1].astype(np.float32) - np.float32(target[1])
    val_delta = hsv[:, :, 2].astype(np.float32) - np.float32(target[2])
    return np.sqrt(hue_delta * hue_delta + sat_delta * sat_delta + val_delta * val_delta)
