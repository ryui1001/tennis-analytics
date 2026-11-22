import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.solve import Keypoint
from tennis_analytics.detect.base import PersonObservation
from tennis_analytics.viz.overlay import PLAYER_COLOURS, draw_court_overlay, draw_pose, draw_text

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
    # service_near sits at y = -6.40 m -> v = 240 - 18 * 6.40 = 124.8.
    assert _pixel(out, 125, 320) == [0, 220, 255]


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


def _obs_pose() -> PersonObservation:
    return PersonObservation(
        bbox_px=(280.0, 260.0, 320.0, 390.0),
        key_px={
            "left_hip": (300.0, 300.0),
            "left_knee": (300.0, 340.0),
            "left_ankle": (300.0, 380.0),
            "right_wrist": (100.0, 100.0),
        },
        key_conf={
            "left_hip": 0.9,
            "left_knee": 0.9,
            "left_ankle": 0.9,
            "right_wrist": 0.1,
        },
        contact_px=(300.0, 380.0),
        contact_m=None,
        contact_conf=0.9,
        confidence=0.9,
        backend="stub",
    )


def test_draw_pose_renders_skeleton_and_keypoints_above_the_confidence_gate() -> None:
    out = np.zeros((480, 640, 3), np.uint8)
    draw_pose(out, _obs_pose(), (0, 255, 0))
    # hip -> knee and knee -> ankle segments of the vertical leg chain.
    assert _pixel(out, 320, 300) == [0, 255, 0]
    assert _pixel(out, 360, 300) == [0, 255, 0]
    # the ankle keypoint is a filled dot, not only its line ends.
    dot = out[377:384, 297:304].reshape(-1, 3)
    assert np.any((dot == np.array([0, 255, 0])).all(axis=1))


def test_draw_pose_skips_keypoints_below_the_gate() -> None:
    out = np.zeros((480, 640, 3), np.uint8)
    draw_pose(out, _obs_pose(), (0, 255, 0))
    around_wrist = out[92:109, 92:109].reshape(-1, 3)
    assert not np.any((around_wrist == np.array([0, 255, 0])).all(axis=1))


def test_draw_text_draws_readable_text_with_an_outline() -> None:
    out = np.zeros((480, 640, 3), np.uint8)
    draw_text(out, "0.24m", (100, 200), 0.8, (0, 255, 255))
    region = out[180:210, 100:220].reshape(-1, 3)
    assert np.any((region == np.array([0, 255, 255])).all(axis=1))


def test_player_palette_is_the_shared_showcase_palette() -> None:
    """Every S2 evidence overlay colours players from this one palette."""
    assert PLAYER_COLOURS == [
        (80, 220, 255),
        (255, 160, 80),
        (80, 255, 120),
        (230, 80, 230),
        (60, 220, 250),
        (250, 220, 90),
    ]
