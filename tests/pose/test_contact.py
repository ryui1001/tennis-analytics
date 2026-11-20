"""Tests for the ground-contact geometry, including shadow rejection."""

import numpy as np

from tennis_analytics.pose.contact import (
    MIN_CONTACT_CONF,
    estimate_contact,
)

COURT_BLUE = (140, 80, 40)
FRAME_H = 600
FRAME_W = 800


def _court_frame() -> np.ndarray:
    return np.full((FRAME_H, FRAME_W, 3), COURT_BLUE, dtype=np.uint8)


def test_contact_sits_at_the_shoe_bottom_under_the_ankle() -> None:
    result = estimate_contact(_court_frame(), [(500.0, 400.0)], 430.0)
    assert result.reason == "ok"
    assert result.px == (500.0, 430.0)
    assert result.conf >= MIN_CONTACT_CONF


def test_two_ankles_average_to_the_midpoint() -> None:
    result = estimate_contact(_court_frame(), [(490.0, 400.0), (510.0, 400.0)], 430.0)
    assert result.px == (500.0, 430.0)
    assert result.reason == "ok"


def test_one_ankle_is_used_as_is() -> None:
    result = estimate_contact(_court_frame(), [(300.0, 250.0)], 280.0)
    assert result.px == (300.0, 280.0)
    assert result.conf >= MIN_CONTACT_CONF


def test_no_ankles_reports_no_feet_visible_with_zero_confidence() -> None:
    result = estimate_contact(_court_frame(), [], 430.0)
    assert result.px is None
    assert result.conf == 0.0
    assert result.reason == "no_feet_visible"


def test_long_uniform_shadow_is_not_taken_as_the_contact_point() -> None:
    frame = _court_frame()
    shadow = tuple(int(channel * 0.3) for channel in COURT_BLUE)
    frame[424:700, 488:512] = shadow
    result = estimate_contact(frame, [(500.0, 400.0)], 430.0)
    assert result.reason == "in_shadow"
    assert result.px is None
    assert result.conf == 0.0


def test_a_compact_dark_patch_is_not_called_a_shadow() -> None:
    frame = _court_frame()
    shadow = tuple(int(channel * 0.3) for channel in COURT_BLUE)
    frame[424:454, 486:516] = shadow
    result = estimate_contact(frame, [(500.0, 400.0)], 430.0)
    assert result.reason == "ok"
    assert result.px == (500.0, 430.0)


def test_contact_below_the_image_edge_is_reported_off_frame() -> None:
    result = estimate_contact(_court_frame(), [(500.0, 580.0)], 700.0)
    assert result.px is None
    assert result.reason == "off_frame"
    assert result.conf == 0.0


def test_confidence_is_zero_when_px_is_none() -> None:
    frame = _court_frame()
    shadow = tuple(int(channel * 0.3) for channel in COURT_BLUE)
    frame[424:700, 488:512] = shadow
    cases = [
        estimate_contact(frame, [], 430.0),
        estimate_contact(frame, [(500.0, 400.0)], 430.0),
        estimate_contact(frame, [(500.0, 580.0)], 700.0),
    ]
    for result in cases:
        assert result.px is None
        assert result.conf == 0.0
