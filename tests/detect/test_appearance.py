"""Tests for the court-projected appearance features drawn from a bbox.

A synthetic frame paints a uniform green court, one white court line, and a
person split into three colour bands (shirt red, shorts blue, shoes white), so
the three band medians are known exactly. A second calibration gives a known
pixel-to-metre scale for ``height_m``, and a third puts the bbox's top edge on
the horizon so the projection must fail rather than guess.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.geometry import COURT_CORNERS_M, court_markings
from tennis_analytics.court.homography import quadrilateral_homography
from tennis_analytics.court.project import to_court_meters, to_image_pixels
from tennis_analytics.detect.appearance import (
    MIN_BAND_AREA_RATIO,
    SHIRT_BAND,
    AppearanceFeatures,
    extract_appearance,
    prepare_appearance_context,
)
from tennis_analytics.detect.base import PersonObservation

FRAME_H, FRAME_W = 1080, 1920

COURT_GREEN_BGR = (60, 140, 60)
SHIRT_RED_BGR = (40, 40, 220)
SHORT_BLUE_BGR = (220, 80, 40)
SHOE_WHITE_BGR = (245, 245, 245)
LINE_WHITE_BGR = (240, 240, 240)


def _hsv(bgr: tuple[int, int, int]) -> tuple[float, float, float]:
    """Return the OpenCV HSV of one BGR colour, the same scale S3 reads."""
    pixel = np.array([[[*bgr]]], dtype=np.uint8)
    h, s, v = cv2.cvtColor(pixel, cv2.COLOR_BGR2HSV)[0][0]
    return (float(h), float(s), float(v))


def _observation(bbox_px: tuple[float, float, float, float]) -> PersonObservation:
    return PersonObservation(
        bbox_px=bbox_px,
        key_px={},
        key_conf={},
        contact_px=None,
        contact_m=None,
        contact_conf=0.0,
        confidence=0.5,
        backend="stub",
    )


def _court_calibration() -> Calibration:
    """A perspective court filling the frame, its near edge wide at the bottom."""
    dst = np.array(
        [[160.0, 1040.0], [1760.0, 1040.0], [1180.0, 470.0], [740.0, 470.0]],
        dtype=float,
    )
    H = quadrilateral_homography(COURT_CORNERS_M, dst)
    return Calibration(
        H=H,
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1],
        k1=0.0,
        image_shape=(FRAME_H, FRAME_W),
    )


def _scale_calibration(m_per_px: float) -> Calibration:
    """A distortion-free calibration with a known pixel-to-metre scale."""
    scale = 1.0 / m_per_px
    H = np.array(
        [[scale, 0.0, 960.0], [0.0, scale, 540.0], [0.0, 0.0, 1.0]], dtype=float
    )
    return Calibration(
        H=H,
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1],
        k1=0.0,
        image_shape=(FRAME_H, FRAME_W),
    )


def _projected_geometry(
    cal: Calibration,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the court polygon and every marking as pixel polylines."""
    polygon = to_image_pixels(cal, COURT_CORNERS_M)
    lines: list[np.ndarray] = []
    for line in court_markings():
        ends = to_image_pixels(cal, np.array([line.p0, line.p1], dtype=float))
        ts = np.linspace(0.0, 1.0, 40)[:, None]
        lines.append(ends[0] + ts * (ends[1] - ends[0]))
    return polygon, np.vstack(lines)


def _paint_court(cal: Calibration, *, with_markings: bool) -> np.ndarray:
    frame = np.full((FRAME_H, FRAME_W, 3), COURT_GREEN_BGR, dtype=np.uint8)
    if not with_markings:
        return frame
    for line in court_markings():
        ends = to_image_pixels(cal, np.array([line.p0, line.p1], dtype=float))
        p0 = (round(ends[0][0]), round(ends[0][1]))
        p1 = (round(ends[1][0]), round(ends[1][1]))
        cv2.line(frame, p0, p1, LINE_WHITE_BGR, 3)
    return frame


def _paint_person(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float],
    *,
    shirt: tuple[int, int, int],
    short: tuple[int, int, int],
    shoe: tuple[int, int, int],
) -> None:
    x0, y0, x1, y1 = (round(v) for v in bbox)
    height = y1 - y0
    bands = (
        (0.20, 0.45, shirt),
        (0.45, 0.70, short),
        (0.85, 1.00, shoe),
    )
    for top_frac, bottom_frac, colour in bands:
        ta = y0 + round(top_frac * height)
        tb = y0 + round(bottom_frac * height)
        frame[ta:tb, x0:x1] = colour


def _rect_is_clear(
    box: tuple[int, int, int, int],
    polygon: np.ndarray,
    lines: np.ndarray,
    margin: float,
) -> bool:
    """True when ``box`` lies inside the court and far from every marking."""
    bx0, by0, bx1, by1 = box
    for u, v in ((bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1)):
        if cv2.pointPolygonTest(polygon.reshape(-1, 1, 2).astype(np.int32), (u, v), False) < 0:
            return False
    us = np.linspace(bx0, bx1, 8)
    vs = np.linspace(by0, by1, 8)
    grid = np.array([(u, v) for u in us for v in vs], dtype=float)
    diff = grid[:, None, :] - lines[None, :, :]
    nearest = np.sqrt((diff**2).sum(-1)).min()
    return nearest > margin


def _open_bbox(
    cal: Calibration,
    *,
    width: float,
    height: float,
    margin: float = 8.0,
) -> tuple[float, float, float, float]:
    """Find a bbox of the given size inside the court, clear of every marking."""
    polygon, lines = _projected_geometry(cal)
    for feet_u in range(400, 1700, 20):
        for feet_v in range(720, 1000, 20):
            bbox = (feet_u - width / 2, feet_v - height, feet_u + width / 2, feet_v)
            x0, y0, x1, y1 = bbox
            top = y0 + round(SHIRT_BAND[1] * (y1 - y0))
            box = (int(x0) + 2, int(y0) + 2, int(x1) - 2, top)
            if _rect_is_clear(box, polygon, lines, margin):
                return bbox
    raise AssertionError("no court-clear spot found for the synthetic person")


def test_band_medians_are_the_three_stripe_colours() -> None:
    cal = _court_calibration()
    frame = _paint_court(cal, with_markings=True)
    bbox = (180, 120, 320, 420)  # in the green apron outside the court quad
    _paint_person(
        frame,
        bbox,
        shirt=SHIRT_RED_BGR,
        short=SHORT_BLUE_BGR,
        shoe=SHOE_WHITE_BGR,
    )

    features = extract_appearance(frame, _observation(bbox), cal)

    assert features.shirt_hsv == pytest.approx(_hsv(SHIRT_RED_BGR), abs=1.0)
    assert features.short_hsv == pytest.approx(_hsv(SHORT_BLUE_BGR), abs=1.0)
    assert features.shoe_hsv == pytest.approx(_hsv(SHOE_WHITE_BGR), abs=1.0)


def test_court_and_line_coloured_pixels_are_excluded_from_the_median() -> None:
    cal = _court_calibration()
    frame = _paint_court(cal, with_markings=True)
    polygon, _ = _projected_geometry(cal)
    marking = to_image_pixels(
        cal, np.array([court_markings()[4].p0, court_markings()[4].p1], dtype=float)
    )

    # A shirt band that is court green crossed by a fat court line holds nothing
    # but court colour and paint. Both must be excluded, leaving too few usable
    # pixels, so the band reports None. Leave either exclusion out and the
    # surviving green or white would win the median instead.
    width, height = 120.0, 220.0
    centre = marking.mean(axis=0)
    poly = polygon.reshape(-1, 1, 2).astype(np.int32)
    bbox = None
    for top_y in range(int(centre[1]) - 200, int(centre[1]) + 1, 10):
        x0 = round(min(max(centre[0] - width / 2, 6.0), FRAME_W - width - 6.0))
        x1, bottom = x0 + int(width), top_y + int(height)
        shirt_top = top_y + round(SHIRT_BAND[0] * (bottom - top_y))
        shirt_bottom = top_y + round(SHIRT_BAND[1] * (bottom - top_y))
        crosses = shirt_top <= centre[1] <= shirt_bottom
        inside = all(
            cv2.pointPolygonTest(poly, (int(u), int(v)), False) >= 0
            for u, v in ((x0, shirt_top), (x1, shirt_top), (x0, shirt_bottom), (x1, shirt_bottom))
        )
        if crosses and inside:
            bbox = (float(x0), float(top_y), float(x1), float(bottom))
            frame[shirt_top:shirt_bottom, x0:x1] = COURT_GREEN_BGR
            cv2.line(
                frame,
                (round(marking[0][0]), round(marking[0][1])),
                (round(marking[1][0]), round(marking[1][1])),
                LINE_WHITE_BGR,
                18,
            )
            break
    assert bbox is not None, "no court-green shirt band found for the line crossing"

    # The fat line really does cross the band, so this scenario depends on the
    # line exclusion and is not just an all-court-colour band.
    span = bbox[3] - bbox[1]
    band_region = frame[
        round(bbox[1] + SHIRT_BAND[0] * span) : round(bbox[1] + SHIRT_BAND[1] * span),
        int(bbox[0]) : int(bbox[2]),
    ]
    assert (band_region.min(axis=2) > 200).sum() > 0

    features = extract_appearance(frame, _observation(bbox), cal)

    assert features.shirt_hsv is None


def test_band_below_five_percent_valid_pixels_is_none() -> None:
    cal = _court_calibration()
    frame = _paint_court(cal, with_markings=True)
    bbox = _open_bbox(cal, width=100.0, height=220.0)
    x0, y0, x1, y1 = (round(v) for v in bbox)
    frame[y0:y1, x0:x1] = COURT_GREEN_BGR  # the whole person is court colour

    features = extract_appearance(frame, _observation(bbox), cal)

    assert features.shirt_hsv is None
    assert MIN_BAND_AREA_RATIO == 0.05


def test_height_m_is_the_bbox_projection_distance_in_metres() -> None:
    m_per_px = 1.7 / 170.0  # a 170 px bbox is 1.7 m of court-plane length
    cal = _scale_calibration(m_per_px)
    frame = np.full((FRAME_H, FRAME_W, 3), COURT_GREEN_BGR, dtype=np.uint8)
    bbox = (900.0, 600.0, 980.0, 770.0)

    features = extract_appearance(frame, _observation(bbox), cal)

    assert features.height_m == pytest.approx(1.7, abs=0.1)


def test_projections_that_miss_the_frame_return_none_not_a_guess() -> None:
    # A calibration whose image-to-court horizon sits inside the frame at v = 500.
    inverse = np.array(
        [[0.01, 0.0, -0.3], [0.0, 0.01, -0.2], [0.0, 0.002, -1.0]], dtype=float
    )
    cal = Calibration(
        H=np.linalg.inv(inverse),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1],
        k1=0.0,
        image_shape=(FRAME_H, FRAME_W),
    )
    frame = np.full((FRAME_H, FRAME_W, 3), COURT_GREEN_BGR, dtype=np.uint8)

    # Walk down column 940 to find where the ground projection breaks.
    horizon_v = None
    for v in range(1, FRAME_H - 1):
        try:
            point = to_court_meters(cal, np.array([940.0, float(v)]))
        except ValueError:
            horizon_v = v
            break
        if not np.all(np.isfinite(point)):
            horizon_v = v
            break
    assert horizon_v is not None, "calibration must place a horizon inside the frame"

    bbox = (900.0, float(horizon_v), 980.0, float(horizon_v) + 150.0)
    features = extract_appearance(frame, _observation(bbox), cal)

    assert features.height_m is None


def test_extract_never_raises_on_a_one_pixel_bbox() -> None:
    cal = _court_calibration()
    frame = np.full((FRAME_H, FRAME_W, 3), COURT_GREEN_BGR, dtype=np.uint8)

    features = extract_appearance(frame, _observation((900.0, 600.0, 900.0, 600.0)), cal)

    assert isinstance(features, AppearanceFeatures)
    assert features.height_m is None
    assert features.width_m is None
    assert features.shirt_hsv is None
    assert features.short_hsv is None
    assert features.shoe_hsv is None


def test_extract_with_precomputed_context_matches_default() -> None:
    cal = _court_calibration()
    frame = np.full((FRAME_H, FRAME_W, 3), COURT_GREEN_BGR, dtype=np.uint8)
    _paint_person(
        frame,
        (900, 500, 980, 700),
        shirt=SHIRT_RED_BGR,
        short=SHORT_BLUE_BGR,
        shoe=SHOE_WHITE_BGR,
    )
    obs = _observation((900.0, 500.0, 980.0, 700.0))

    direct = extract_appearance(frame, obs, cal)
    context = prepare_appearance_context(frame, cal)
    cached = extract_appearance(frame, obs, cal, context=context)

    assert cached == direct
