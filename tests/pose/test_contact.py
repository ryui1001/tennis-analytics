"""Tests for the ground-contact geometry, including shadow rejection."""

import cv2
import numpy as np
import pytest

from tennis_analytics.pose import contact
from tennis_analytics.pose.contact import (
    MIN_CONTACT_CONF,
    estimate_contact,
)

COURT_BLUE = (140, 80, 40)
FRAME_H = 600
FRAME_W = 800
LARGE_H = 2160
LARGE_W = 3840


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


# --- local-ROI reading on a full-resolution frame -------------------------
#
# estimate_contact runs per detected person per frame, so it must never
# convert (or otherwise read) the whole 4K frame: only the court ring
# around the candidate and, when darkness suggests a shadow, the vertical
# strip below the feet.

LARGE_U = 1900.0
LARGE_BOTTOM = 1200.0


def _large_court_frame() -> np.ndarray:
    frame = np.full((LARGE_H, LARGE_W, 3), COURT_BLUE, dtype=np.uint8)
    shadow = tuple(int(channel * 0.3) for channel in COURT_BLUE)
    frame[int(LARGE_BOTTOM) - 6 : LARGE_H, int(LARGE_U) - 12 : int(LARGE_U) + 12] = shadow
    return frame


def test_estimate_contact_converts_only_local_regions_on_a_large_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frame = _large_court_frame()
    converted: list[tuple[int, int]] = []
    real_cvtColor = cv2.cvtColor

    def recording_cvtColor(img: np.ndarray, code: int) -> np.ndarray:
        converted.append(img.shape[:2])
        return real_cvtColor(img, code)

    monkeypatch.setattr(contact.cv2, "cvtColor", recording_cvtColor)

    result = estimate_contact(frame, [(LARGE_U, 1000.0)], LARGE_BOTTOM)

    assert result.reason == "in_shadow"
    assert converted, "no grayscale conversion was recorded"
    full_area = LARGE_H * LARGE_W
    for height, width in converted:
        assert height * width < full_area / 8, (
            f"a {height}x{width} grayscale conversion reads most of the frame"
        )


def test_pixels_outside_the_local_roi_cannot_change_the_contact_result() -> None:
    # Everything outside the court ring (rows +/-60, cols +/-100 of the
    # candidate) and the body strip (rows bottom-10..end, cols +/-120) is
    # overwritten with extreme values: any result that survives unchanged
    # proves those pixels were never read.
    def far_pixels_only(frame: np.ndarray, u: float) -> None:
        frame[0 : int(LARGE_BOTTOM) - 60, :] = 255
        frame[int(LARGE_BOTTOM) - 60 :, 0 : int(u) - 120] = 0
        frame[int(LARGE_BOTTOM) - 60 :, int(u) + 120 :] = 255

    for ankles, bottom, expected in (
        ([(LARGE_U, 1000.0)], LARGE_BOTTOM, "in_shadow"),
        ([(LARGE_U, 1000.0), (LARGE_U + 8.0, 1010.0)], LARGE_BOTTOM, "in_shadow"),
    ):
        original = _large_court_frame()
        untouched = estimate_contact(original, ankles, bottom)
        assert untouched.reason == expected
        overwritten = original.copy()
        far_pixels_only(overwritten, sum(x for x, _ in ankles) / len(ankles))
        assert estimate_contact(overwritten, ankles, bottom) == untouched

    plain = np.full((LARGE_H, LARGE_W, 3), COURT_BLUE, dtype=np.uint8)
    ok_before = estimate_contact(plain, [(LARGE_U, 1000.0)], LARGE_BOTTOM)
    assert ok_before.reason == "ok"
    far_pixels_only(plain, LARGE_U)
    assert estimate_contact(plain, [(LARGE_U, 1000.0)], LARGE_BOTTOM) == ok_before
