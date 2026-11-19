import cv2
import numpy as np

from tennis_analytics.court.annotation import CornerAnnotation
from tennis_analytics.court.calibration import Calibration, calibrate
from tennis_analytics.court.evaluation import (
    acceptance_verdict,
    corner_drift_median_px,
    evaluate_calibration,
    high_confidence_rate,
    per_marking_median_distance_px,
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
        "negative_frames",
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


def test_annotations_from_other_videos_are_ignored() -> None:
    """Timestamps collide between two videos; only the annotated video scores.

    The acceptance run loads every annotation file in one directory, so a
    sample2 mark at the same timestamp as a sample1 frame must not score it.
    """
    H = synthetic_H()
    frame = _render_court(H)
    annotation = CornerAnnotation(
        "sample2-wide.mp4", 0, 0.0, court_to_image(H, CORNERS_M).tolist()
    )
    result = evaluate_calibration([(0.0, frame)], [annotation], video="sample1-near.mp4")
    assert result["median_corner_error_px"] is None


def test_annotation_of_the_same_video_is_still_scored() -> None:
    H = synthetic_H()
    frame = _render_court(H)
    annotation = CornerAnnotation("x.mp4", 0, 0.0, court_to_image(H, CORNERS_M).tolist())
    result = evaluate_calibration([(0.0, frame)], [annotation], video="x.mp4")
    assert result["median_corner_error_px"] < 5.0


def test_failed_calibration_is_not_scored_against_annotations() -> None:
    """A failed calibration carries an identity matrix; its "corner error"
    measures the identity, not the fit, and must not enter the median."""
    annotation = CornerAnnotation(
        "x.mp4", 0, 0.0, court_to_image(synthetic_H(), CORNERS_M).tolist()
    )
    result = evaluate_calibration([(0.0, _blank())], [annotation])
    assert result["median_corner_error_px"] is None


def test_negative_frames_are_not_in_the_success_rate_denominator() -> None:
    """Negative frames are expected to fail; counting them as failures would
    punish a run for the very evidence the criterion asks for."""
    frame = _render_court(synthetic_H())
    frames = [(0.0, frame), (1.0, frame), (2.0, _blank())]
    result = evaluate_calibration(frames, [], negatives=[2.0])
    assert result["frames"] == 3
    assert result["negative_frames"] == 1
    assert result["success_rate"] == 1.0


def test_failed_video_calibration_summary_carries_no_pretended_measurements() -> None:
    """A failed pooled calibration has no lines to measure; reporting zero
    drift or per-marking distances for it would dress up a failure."""
    failed = Calibration(np.eye(3), 0.0, 0, 0.0, 0.0, "failed", [0])
    summary = video_calibration_summary(
        failed, per_marking_median_distance_px={"baseline_near": 12.0}
    )
    assert summary["confidence"] == "failed"
    assert "per_marking_median_distance_px" not in summary
    assert summary["corner_drift_px"] is None


def test_white_band_near_the_far_lines_cannot_hijack_the_fit() -> None:
    """Regression (final review C2): a 10 px banner drawn between the far
    service line and the far baseline pulled the court onto itself while the
    fit still reported high confidence - measured at 4b70ad4 with corner
    errors of 65/228/84 px at y=650/670/730. The seeded assignments and the
    full-court evidence score must now refuse the banner-eating candidate at
    high confidence; a frame the scene genuinely overpowers may survive only
    as ``failed`` or ``low``.
    """
    H = synthetic_H()
    truth = court_to_image(H, CORNERS_M)
    for y in (650, 670, 730):
        frame = _render_court(H)
        cv2.rectangle(frame, (540, y), (1370, y + 10), (255, 255, 255), -1)
        cal = calibrate(frame)
        if cal.confidence != "high":
            continue
        pred = court_to_image(cal.H, CORNERS_M, k1=cal.k1, image_shape=cal.image_shape)
        error = float(np.max(np.linalg.norm(pred - truth, axis=1)))
        assert error < 12.0, f"band at y={y}: conf={cal.confidence} error={error:.1f} px"


def _passing_result() -> dict:
    return {
        "frames": 20,
        "success_rate": 0.95,
        "negative_frames": 3,
        "median_corner_error_px": 4.0,
        "false_success_on_negative": 0,
        "per_frame_corner_drift_median_px": [1.0, 1.2, 0.8, 1.5],
        "video_calibration": {
            "confidence": "high",
            "per_marking_median_distance_px": {
                "baseline_near": 3.0,
                "baseline_far": 4.0,
                "service_near": 2.0,
                "service_far": 3.5,
            },
        },
    }


def test_verdict_passes_every_criterion_with_full_evidence() -> None:
    verdict = acceptance_verdict(_passing_result())
    assert verdict == {
        "success_rate": "pass",
        "corner_accuracy": "pass",
        "line_reprojection": "pass",
        "negative_false_successes": "pass",
        "corner_drift": "pass",
        "video_calibration": "pass",
    }


def test_verdict_marks_missing_evidence_unmeasured() -> None:
    """No annotations and no negative frames is missing evidence, not a pass."""
    result = _passing_result()
    result["median_corner_error_px"] = None
    result["negative_frames"] = 0
    result["per_frame_corner_drift_median_px"] = None
    result["video_calibration"] = {"confidence": "failed"}
    verdict = acceptance_verdict(result)
    assert verdict["corner_accuracy"] == "unmeasured"
    assert verdict["negative_false_successes"] == "unmeasured"
    assert verdict["corner_drift"] == "unmeasured"
    assert verdict["line_reprojection"] == "unmeasured"
    assert verdict["video_calibration"] == "fail"


def test_verdict_fails_each_breached_criterion() -> None:
    result = _passing_result()
    result["success_rate"] = 0.8
    result["median_corner_error_px"] = 12.0
    result["false_success_on_negative"] = 1
    result["per_frame_corner_drift_median_px"] = [1.0, 6.0, 0.8, 1.5]
    result["video_calibration"]["per_marking_median_distance_px"]["service_far"] = 25.0
    verdict = acceptance_verdict(result)
    assert verdict["success_rate"] == "fail"
    assert verdict["corner_accuracy"] == "fail"
    assert verdict["line_reprojection"] == "fail"
    assert verdict["negative_false_successes"] == "fail"
    assert verdict["corner_drift"] == "fail"
    assert verdict["video_calibration"] == "pass"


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


def test_per_marking_distance_skips_samples_that_round_onto_the_edge() -> None:
    """A sample at ``width - 0.2`` passes the bounds check but its rounded
    column equals ``width``; indexing the distance map with it raised
    IndexError. Such samples must be skipped, not measured off the edge."""
    mask = np.zeros((240, 100), np.uint8)
    mask[:, 40:70] = 255
    h_affine = np.array([[10.0, 0.0, 58.65], [0.0, 10.0, 120.0], [0.0, 0.0, 1.0]])
    cal = Calibration(h_affine, 1.0, 4, 0.9, 0.5, "high", [0])
    errors = per_marking_median_distance_px(cal, mask)
    assert errors
    assert set(errors) <= {line.name for line in court_markings()}
