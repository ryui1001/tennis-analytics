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
    """Precomputed per-frame appearance caches (HSV and court exclusion mask)."""

    hsv: np.ndarray
    exclude: np.ndarray


def prepare_appearance_context(
    frame_bgr: np.ndarray, cal: Calibration
) -> AppearanceContext:
    """Precompute the frame-wide HSV and exclusion mask once per frame."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    exclude = _exclusion_mask(cal, frame_bgr.shape, hsv)
    return AppearanceContext(hsv=hsv, exclude=exclude)


def extract_appearance(
    frame_bgr: np.ndarray,
    obs: PersonObservation,
    cal: Calibration,
    *,
    context: AppearanceContext | None = None,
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
    hsv = context.hsv
    exclude = context.exclude

    bbox_area = float((xi1 - xi0) * (yi1 - yi0))
    shirt = _band_median(hsv, exclude, (xi0, yi0, xi1, yi1), SHIRT_BAND, bbox_area)
    short = _band_median(hsv, exclude, (xi0, yi0, xi1, yi1), SHORT_BAND, bbox_area)
    shoe = _band_median(hsv, exclude, (xi0, yi0, xi1, yi1), SHOE_BAND, bbox_area)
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
    kept = ~exclude[region]
    if kept.sum() / bbox_area < MIN_BAND_AREA_RATIO:
        return None
    pixels = hsv[region][kept]
    h, s, v = np.median(pixels.astype(np.float64), axis=0)
    return (float(h), float(s), float(v))


def _exclusion_mask(cal: Calibration, shape: tuple[int, ...], hsv: np.ndarray) -> np.ndarray:
    """Pixels that are court surface, a painted line, or off the calibrated court."""
    court_region, line_mask = _court_and_line_masks(cal, shape)
    exclude = line_mask
    if court_region.any():
        surface = _court_surface_colour(hsv, court_region, line_mask)
        if surface is not None:
            near_court = _hsv_distance(hsv, surface) <= COURT_COLOUR_MAX_DIST
            exclude = exclude | (court_region & near_court)
    return exclude


def _court_and_line_masks(
    cal: Calibration, shape: tuple[int, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks for the projected court quadrilateral and its painted lines."""
    height, width = shape[0], shape[1]
    court_region = np.zeros((height, width), dtype=bool)
    line_mask = np.zeros((height, width), dtype=bool)
    try:
        polygon = to_image_pixels(cal, COURT_CORNERS_M)
        if np.all(np.isfinite(polygon)):
            cv2.fillConvexPoly(court_region, np.round(polygon).astype(np.int32), True)

        endpoints = []
        for line in court_markings():
            ends = to_image_pixels(cal, np.array([line.p0, line.p1], dtype=float))
            if np.all(np.isfinite(ends)):
                endpoints.append(ends)
        if endpoints:
            layer = np.zeros((height, width), dtype=np.uint8)
            thickness = max(3, round(width * 0.01))
            for ends in endpoints:
                p0 = (round(ends[0][0]), round(ends[0][1]))
                p1 = (round(ends[1][0]), round(ends[1][1]))
                cv2.line(layer, p0, p1, 255, thickness)
            radius = max(2, round(width * 0.004))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
            line_mask = cv2.dilate(layer, kernel) > 0
    except (ValueError, cv2.error):
        pass
    return court_region, line_mask


def _court_surface_colour(
    hsv: np.ndarray, court_region: np.ndarray, line_mask: np.ndarray
) -> tuple[float, float, float] | None:
    """Median HSV of the court surface, excluding its own painted lines."""
    sample = court_region & ~line_mask
    if not sample.any():
        return None
    h, s, v = np.median(hsv[sample].astype(np.float64), axis=0)
    return (float(h), float(s), float(v))


def _hsv_distance(hsv: np.ndarray, target: tuple[float, float, float]) -> np.ndarray:
    """Per-pixel distance to a target HSV, treating hue as a circle over 0..180."""
    hue = hsv[:, :, 0].astype(np.float64)
    hue_delta = np.abs(hue - target[0])
    hue_delta = np.minimum(hue_delta, 180.0 - hue_delta)
    sat_delta = hsv[:, :, 1].astype(np.float64) - target[1]
    val_delta = hsv[:, :, 2].astype(np.float64) - target[2]
    return np.sqrt(hue_delta**2 + sat_delta**2 + val_delta**2)
