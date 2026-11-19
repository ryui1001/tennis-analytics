import cv2
import numpy as np

from tennis_analytics.court.annotation import CornerAnnotation
from tennis_analytics.court.calibration import Calibration, calibrate
from tennis_analytics.court.evaluation import (
    corner_drift_median_px,
    evaluate_calibration,
    high_confidence_rate,
    per_marking_median_distance_px,
    threshold_failures,
    video_calibration_summary,
)
from tennis_analytics.court.geometry import HALF_LENGTH_M, HALF_WIDTH_M, court_markings
from tennis_analytics.court.homography import court_to_image, quadrilateral_homography
from tennis_analytics.court.lines import court_line_mask

CORNERS_M = np.array(
    [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ]
)
SURROUND = (90, 110, 90)
SURFACE = (200, 120, 60)


def synthetic_H() -> np.ndarray:
    """A camera close behind the near baseline, in a 1920x1080 frame."""
    return np.array(
        [
            [1640.0, 954.0, 19743.1],
            [0.0, 538.7, 13697.4],
            [0.0, 1.0, 20.695],
        ]
    )


def _render_court(H: np.ndarray, size: tuple[int, int] = (1080, 1920)) -> np.ndarray:
    frame = np.full((*size, 3), SURROUND, np.uint8)
    cv2.fillConvexPoly(frame, np.round(court_to_image(H, CORNERS_M)).astype(np.int32), SURFACE)
    for line in court_markings():
        ends = court_to_image(H, np.array([line.p0, line.p1], dtype=float))
        cv2.line(
            frame,
            tuple(int(value) for value in np.round(ends[0])),
            tuple(int(value) for value in np.round(ends[1])),
            (255, 255, 255),
            3,
        )
    return frame


def test_evaluate_reports_required_keys() -> None:
    assert set(evaluate_calibration([], [])) == {
        "frames",
        "success_rate",
        "median_corner_error_px",
        "false_success_on_negative",
    }


def test_evaluate_without_annotations_has_no_corner_error() -> None:
    frame = _render_court(synthetic_H())
    result = evaluate_calibration([(0.0, frame)], [])
    assert result["frames"] == 1
    assert result["success_rate"] == 1.0
    assert result["median_corner_error_px"] is None


def test_matching_annotation_gives_a_small_corner_error() -> None:
    """A hand-marked frame is scored by its worst of four corners.

    The rendered lines are 3 pixels wide, so a few pixels of corner error is
    the noise floor of this scene, and the acceptance limit for real footage is
    10 pixels.
    """
    H = synthetic_H()
    frame = _render_court(H)
    annotation = CornerAnnotation("x.mp4", 0, 0.0, court_to_image(H, CORNERS_M).tolist())
    result = evaluate_calibration([(0.0, frame)], [annotation])
    assert result["median_corner_error_px"] < 5.0


def test_blank_negative_frame_is_not_a_false_success() -> None:
    blank = np.full((1080, 1920, 3), SURROUND, np.uint8)
    result = evaluate_calibration([(0.0, blank)], [], negatives=[0.0])
    assert result["success_rate"] == 0.0
    assert result["false_success_on_negative"] == 0


def test_court_frame_marked_negative_is_a_false_success() -> None:
    frame = _render_court(synthetic_H())
    result = evaluate_calibration([(0.0, frame)], [], negatives=[0.0])
    assert result["false_success_on_negative"] == 1


def test_threshold_failures_are_reported() -> None:
    failing = {
        "frames": 10,
        "success_rate": 0.8,
        "median_corner_error_px": 12.0,
        "false_success_on_negative": 1,
    }
    reported = threshold_failures(failing)
    assert len(reported) == 3
    passing = {
        "frames": 10,
        "success_rate": 0.95,
        "median_corner_error_px": 4.0,
        "false_success_on_negative": 0,
    }
    assert threshold_failures(passing) == []


def _blank() -> np.ndarray:
    return np.full((1080, 1920, 3), SURROUND, np.uint8)


def test_evaluate_can_reuse_precomputed_calibrations() -> None:
    """A caller that already calibrated each frame gets the same measurement.

    The acceptance script calibrates every frame anyway to draw its overlays,
    so evaluate_calibration can take those results instead of paying for a
    second full pass over 4K footage.
    """
    frame = _render_court(synthetic_H())
    frames = [(0.0, frame), (1.0, _blank())]
    cals = [calibrate(frame, source_frame=0), calibrate(frames[1][1], source_frame=1)]
    assert evaluate_calibration(frames, [], calibrations=cals) == evaluate_calibration(frames, [])


def test_high_confidence_rate_counts_only_high() -> None:
    def stub(confidence: str) -> Calibration:
        return Calibration(np.eye(3), 1.0, 5, 0.9, 0.2, confidence, [0])

    assert high_confidence_rate([stub("high"), stub("high"), stub("low"), stub("failed")]) == 0.5
    assert high_confidence_rate([]) == 0.0


def test_corner_drift_is_zero_for_one_calibration_and_none_without_any() -> None:
    cal = calibrate(_render_court(synthetic_H()))
    assert corner_drift_median_px([cal]) is not None
    assert np.allclose(corner_drift_median_px([cal]), 0.0)
    assert corner_drift_median_px([calibrate(_blank())]) is None


def test_corner_drift_reports_the_typical_wobble_of_each_corner() -> None:
    """With frames wobbling +-2 px, half the frames sit 2 px from the median."""
    corners_in = np.array([[200.0, 1000.0], [1720.0, 1000.0], [1300.0, 250.0], [620.0, 250.0]])
    H = quadrilateral_homography(CORNERS_M, corners_in)
    cals = []
    for shift in (0.0, 0.0, 2.0, -2.0):
        translate = np.array([[1.0, 0.0, shift], [0.0, 1.0, shift], [0.0, 0.0, 1.0]])
        cals.append(calibrate(_render_court(translate @ H)))
    drift = np.asarray(corner_drift_median_px(cals))
    assert drift.shape == (4,)
    assert np.all(np.abs(drift - 1.0) < 0.7)


def test_video_calibration_summary_reports_documented_fields() -> None:
    cal = calibrate(_render_court(synthetic_H()))
    summary = video_calibration_summary(cal)
    assert set(summary) == {
        "confidence",
        "reproj_error_px",
        "inlier_lines",
        "support",
        "court_coverage",
        "k1",
        "visible_keypoints",
        "occluded_keypoints",
        "out_of_frame_keypoints",
        "corner_drift_px",
    }
    assert summary["confidence"] == cal.confidence
    assert summary["k1"] == cal.k1
    assert summary["corner_drift_px"] == [0.0, 0.0, 0.0, 0.0]
    assert (
        summary["visible_keypoints"]
        + summary["occluded_keypoints"]
        + summary["out_of_frame_keypoints"]
        == 14
    )


def test_video_calibration_summary_can_add_marking_errors() -> None:
    cal = calibrate(_render_court(synthetic_H()))
    marking_errors = {"baseline_near": 0.4, "sideline_left": 0.7}
    summary = video_calibration_summary(
        cal, per_marking_median_distance_px=marking_errors
    )
    assert summary["per_marking_median_distance_px"] == marking_errors


def test_per_marking_median_distance_is_small_on_a_rendered_court() -> None:
    frame = _render_court(synthetic_H())
    cal = calibrate(frame)
    errors = per_marking_median_distance_px(cal, court_line_mask(frame))
    # Markings fully off frame are skipped; everything that projects inside
    # must sit on its painted pixels (the rendered lines are 3 px wide).
    assert errors
    assert max(errors.values()) < 2.0
    assert set(errors) <= {line.name for line in court_markings()}
