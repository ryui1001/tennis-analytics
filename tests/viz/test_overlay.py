import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.solve import Keypoint
from tennis_analytics.viz.overlay import draw_court_overlay

_AFFINE_H = np.array([[18.0, 0.0, 320.0], [0.0, 18.0, 240.0], [0.0, 0.0, 1.0]])


def _calibration() -> Calibration:
    H = np.array([[40.0, 0.0, 320.0], [0.0, 40.0, 240.0], [0.0, 0.0, 1.0]])
    return Calibration(H, 1.0, 4, 0.95, 0.9, "high", [0])


def _no_keypoints_in_frame() -> tuple[Keypoint, ...]:
    """14 dummy keypoints, none of which the overlay is allowed to draw."""
    return tuple(
        Keypoint(f"kp_{index}", (0.0, 0.0), (320.0, 240.0), "out_of_frame")
        for index in range(14)
    )


def _pixel(out: np.ndarray, v: int, u: int) -> list[int]:
    return [int(value) for value in out[v, u]]


def test_overlay_draws_something() -> None:
    frame = np.zeros((480, 640, 3), np.uint8)
    out = draw_court_overlay(frame, _calibration())
    assert out.shape == frame.shape
    assert out.sum() > 0


def test_overlay_leaves_the_input_frame_untouched() -> None:
    frame = np.zeros((480, 640, 3), np.uint8)
    draw_court_overlay(frame, _calibration())
    assert int(frame.sum()) == 0


def test_overlay_draws_inner_markings_in_yellow() -> None:
    cal = Calibration(
        _AFFINE_H, 1.0, 4, 0.95, 0.9, "high", [0], keypoints=_no_keypoints_in_frame()
    )
    out = draw_court_overlay(np.zeros((480, 640, 3), np.uint8), cal)
    # centre_service crosses the net at court (0, 0) -> pixel (320, 240).
    assert _pixel(out, 240, 320) == [0, 220, 255]
    # service_near sits at y = -5.485 m -> v = 240 - 18 * 5.485 = 141.3.
    assert _pixel(out, 141, 320) == [0, 220, 255]


def test_overlay_draws_outer_boundary_in_red() -> None:
    cal = Calibration(
        _AFFINE_H, 1.0, 4, 0.95, 0.9, "high", [0], keypoints=_no_keypoints_in_frame()
    )
    out = draw_court_overlay(np.zeros((480, 640, 3), np.uint8), cal)
    # sideline_left runs at x = -5.485 m -> u = 320 - 18 * 5.485 = 221.3.
    assert _pixel(out, 240, 221) == [0, 0, 255]
    # the near-left corner, where baseline_near meets sideline_left.
    assert _pixel(out, 26, 221) == [0, 0, 255]


def test_overlay_draws_keypoints_by_status() -> None:
    keypoints = (
        Keypoint("centre_near", (0.0, 0.0), (320.0, 240.0), "visible"),
        Keypoint("singles_right_far", (2.0, 2.0), (356.0, 276.0), "occluded"),
        Keypoint("service_near_right", (3.0, 3.0), (374.0, 294.0), "out_of_frame"),
    )
    cal = Calibration(_AFFINE_H, 1.0, 4, 0.95, 0.9, "high", [0], keypoints=keypoints)
    out = draw_court_overlay(np.zeros((480, 640, 3), np.uint8), cal)

    assert _pixel(out, 240, 320) == [0, 255, 0]
    ring = out[268:285, 348:365].reshape(-1, 3)
    assert np.any((ring == np.array([0, 215, 255])).all(axis=1))
    skipped = out[286:303, 366:383].reshape(-1, 3)
    assert not np.any((skipped == np.array([0, 255, 0])).all(axis=1))
    assert not np.any((skipped == np.array([0, 215, 255])).all(axis=1))


def test_overlay_falls_back_to_corners_when_keypoints_empty() -> None:
    """Calibrations from before the keypoints field still show their four corners."""
    H = np.array([[16.0, 0.0, 320.0], [0.0, 16.0, 240.0], [0.0, 0.0, 1.0]])
    cal = Calibration(H, 1.0, 4, 0.95, 0.9, "high", [0])
    out = draw_court_overlay(np.zeros((480, 640, 3), np.uint8), cal)
    # court (-5.485, +11.885) -> (320 - 87.8, 240 + 190.2) = (232, 430)
    assert _pixel(out, 430, 232) == [0, 255, 0]
    # court (+5.485, +11.885) -> (408, 430)
    assert _pixel(out, 430, 408) == [0, 255, 0]


def test_overlay_skips_a_failed_calibration() -> None:
    frame = np.full((480, 640, 3), 7, np.uint8)
    cal = Calibration(_AFFINE_H, 0.0, 0, 0.0, 0.0, "failed", [0])
    out = draw_court_overlay(frame, cal)
    assert np.array_equal(out, frame)
