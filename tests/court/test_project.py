"""Tests for the one projection funnel between image pixels and court metres."""

import re
from pathlib import Path

import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.homography import image_to_court
from tennis_analytics.court.project import to_court_meters, to_image_pixels

SRC = Path(__file__).resolve().parents[2] / "src" / "tennis_analytics"


def _cal(k1: float) -> Calibration:
    return Calibration(
        H=np.array([[1640.0, 954.0, 19743.1], [0.0, 538.7, 13697.4], [0.0, 1.0, 20.695]]),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1],
        k1=k1,
        image_shape=(1080, 1920),
    )


COURT_PTS_M = np.array([[0.0, 0.0], [5.0, 10.0], [-5.4, 11.0], [-3.0, -11.0]])


def test_round_trip_through_project_recovers_court_points() -> None:
    cal = _cal(k1=-0.2)
    pixels = to_image_pixels(cal, COURT_PTS_M)
    back = to_court_meters(cal, pixels)
    assert np.allclose(back, COURT_PTS_M, atol=1e-6)


def test_project_applies_distortion_that_the_bare_homography_does_not() -> None:
    cal = _cal(k1=-0.2)
    pixels = to_image_pixels(cal, COURT_PTS_M)
    projected = to_court_meters(cal, pixels)
    bare = image_to_court(cal.H, pixels)
    assert not np.allclose(projected, bare, atol=1e-3)


def test_single_point_keeps_its_shape() -> None:
    cal = _cal(k1=0.0)
    pixels = to_image_pixels(cal, np.array([0.0, 0.0]))
    assert pixels.shape == (2,)
    assert to_court_meters(cal, pixels).shape == (2,)


def test_only_project_calls_the_bare_conversion_functions() -> None:
    offenders: list[str] = []
    for module in sorted(SRC.rglob("*.py")):
        if module.relative_to(SRC).parts[0] == "court":
            continue
        if re.search(r"\b(image_to_court|court_to_image)\s*\(", module.read_text()):
            offenders.append(str(module.relative_to(SRC)))
    assert offenders == []
