"""Acceptance measurement for S1 court calibration."""

from collections.abc import Iterable, Sequence

import cv2
import numpy as np

from tennis_analytics.court.annotation import CornerAnnotation
from tennis_analytics.court.calibration import (
    CONFIDENCE_FAILED,
    CONFIDENCE_HIGH,
    Calibration,
    calibrate,
)
from tennis_analytics.court.geometry import (
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    court_markings,
    sample_segment,
)
from tennis_analytics.court.homography import court_to_image

MARKING_EVIDENCE_SAMPLES = 40
MIN_MARKING_SAMPLES = 12

MIN_SUCCESS_RATE = 0.9
MAX_MEDIAN_CORNER_ERROR_PX = 10.0
MAX_MEDIAN_LINE_REPROJ_PX = 8.0
MAX_MAX_LINE_REPROJ_PX = 20.0
MAX_CORNER_DRIFT_PX = 5.0
ANNOTATION_TOLERANCE_S = 0.5

_CORNERS_M = np.array(
    [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ],
    dtype=float,
)


def _nearest_annotation(
    annotations: Sequence[CornerAnnotation], t_s: float, video: str | None = None
) -> CornerAnnotation | None:
    best = None
    for annotation in annotations:
        if video is not None and annotation.video != video:
            continue
        distance = abs(annotation.frame_time_s - t_s)
        if distance > ANNOTATION_TOLERANCE_S:
            continue
        if best is None or distance < abs(best.frame_time_s - t_s):
            best = annotation
    return best


def _corner_error_px(cal: Calibration, annotation: CornerAnnotation) -> float:
    expected = np.asarray(annotation.corners_px, dtype=float)
    predicted = court_to_image(
        cal.H, _CORNERS_M, k1=cal.k1, image_shape=cal.image_shape
    )
    return float(np.max(np.linalg.norm(predicted - expected, axis=1)))


def evaluate_calibration(
    frames: Sequence[tuple[float, np.ndarray]],
    annotations: Sequence[CornerAnnotation],
    *,
    video: str | None = None,
    negatives: Iterable[float] = (),
    calibrations: Sequence[Calibration] | None = None,
) -> dict:
    """Measure calibration over sampled frames.

    ``video`` names the video under evaluation: annotations carry their own
    video name, and timestamps collide between videos, so only annotations
    recorded for this video may score its frames.

    ``negatives`` are timestamps at which the court is known to be absent; a
    non-``failed`` result there is a false success and is counted separately.
    Negative frames are kept out of the success-rate denominator because a
    correct ``failed`` there is the expected answer, not a miss. A frame
    counts as a success only when its calibration is ``high``: a ``low`` fit
    is what the phantom-court frames produce, and crediting it let seven
    fake courts report a success rate of 1.00 (B1). The corner
    error is the largest of the four corners per frame, then the median
    across annotated frames that produced a usable calibration: a failed
    calibration holds an identity matrix, and scoring it would measure the
    identity instead of the fit.

    ``calibrations`` may carry the result of ``calibrate`` for each frame, in
    order: a caller that calibrated the frames anyway (to draw overlays, say)
    does not pay for a second pass over the footage.
    """
    annotations = list(annotations)
    negative_times = [float(value) for value in negatives]
    if calibrations is not None and len(calibrations) != len(frames):
        raise ValueError("calibrations must hold one result per frame")

    successes = 0
    positives = 0
    negative_frames = 0
    corner_errors = []
    false_successes = 0
    for index, (t_s, frame) in enumerate(frames):
        if calibrations is None:
            cal = calibrate(frame, source_frame=index)
        else:
            cal = calibrations[index]
        is_negative = any(
            abs(t_s - negative) <= ANNOTATION_TOLERANCE_S for negative in negative_times
        )
        if is_negative:
            negative_frames += 1
            if cal.confidence != CONFIDENCE_FAILED:
                false_successes += 1
            continue
        positives += 1
        if cal.confidence == CONFIDENCE_HIGH:
            successes += 1
            annotation = _nearest_annotation(annotations, t_s, video)
            if annotation is not None:
                corner_errors.append(_corner_error_px(cal, annotation))

    return {
        "frames": len(frames),
        "success_rate": successes / positives if positives else 0.0,
        "median_corner_error_px": float(np.median(corner_errors)) if corner_errors else None,
        "false_success_on_negative": false_successes,
        "negative_frames": negative_frames,
    }


def high_confidence_rate(cals: Sequence[Calibration]) -> float:
    """Return the fraction of calibrations reported with confidence ``high``."""
    if not cals:
        return 0.0
    return sum(1 for cal in cals if cal.confidence == CONFIDENCE_HIGH) / len(cals)


def corner_drift_median_px(cals: Sequence[Calibration]) -> list[float] | None:
    """Median distance of each court corner from its median position.

    For the corners near-left, near-right, far-right, far-left the drift is
    how far one frame's corner typically sits from the corner position the
    other frames agree on: the wobble a per-frame calibration adds even
    though the camera never moved. ``None`` when no frame calibrated.
    """
    positions = [
        court_to_image(cal.H, _CORNERS_M, k1=cal.k1, image_shape=cal.image_shape)
        for cal in cals
        if cal.confidence != CONFIDENCE_FAILED
    ]
    if not positions:
        return None
    stack = np.stack(positions)
    centre = np.median(stack, axis=0)
    return [
        float(np.median(np.linalg.norm(stack[:, corner] - centre[corner], axis=1)))
        for corner in range(4)
    ]


def per_marking_median_distance_px(cal: Calibration, mask: np.ndarray) -> dict[str, float]:
    """Median distance, in pixels, from each projected marking to a white pixel.

    Only samples that land inside the image count, and a marking that never
    enters the frame is skipped rather than guessed at. This is the raw
    measurement behind ``support``: where the fit's lines really sit against
    the painted ones.
    """
    inverted = np.where(mask > 0, 0, 255).astype(np.uint8)
    distance = cv2.distanceTransform(inverted, cv2.DIST_L2, 5)
    height, width = distance.shape
    errors: dict[str, float] = {}
    for marking in court_markings():
        try:
            points = court_to_image(
                cal.H,
                sample_segment(marking.p0, marking.p1, MARKING_EVIDENCE_SAMPLES),
                k1=cal.k1,
                image_shape=(height, width),
            )
        except ValueError:
            continue
        inside = (
            np.all(np.isfinite(points), axis=1)
            & (points[:, 0] >= 0.0)
            & (points[:, 0] < width)
            & (points[:, 1] >= 0.0)
            & (points[:, 1] < height)
        )
        if int(inside.sum()) < MIN_MARKING_SAMPLES:
            continue
        kept = points[inside]
        columns = np.round(kept[:, 0]).astype(int)
        rows = np.round(kept[:, 1]).astype(int)
        # A sample inside the image can still round onto the far edge
        # (``width - 0.2`` rounds to ``width``): measure only what lands on
        # a real pixel, and skip the marking entirely if nothing does.
        on_image = (columns < width) & (rows < height)
        if not on_image.any():
            continue
        values = distance[rows[on_image], columns[on_image]]
        errors[marking.name] = float(np.median(values))
    return errors


def video_calibration_summary(
    cal: Calibration,
    *,
    per_marking_median_distance_px: dict[str, float] | None = None,
) -> dict:
    """Summarise a pooled (video-level) calibration for the evidence JSON.

    ``corner_drift_px`` is zero by definition: one pooled calibration is one
    answer and cannot drift against itself; what moves is measured against it
    by ``corner_drift_median_px`` over the single-frame results. A failed
    calibration reports no drift and no per-marking distances: it has no
    court to measure, and invented zeros would dress the failure up as a
    result.
    """
    counts = {"visible": 0, "occluded": 0, "out_of_frame": 0}
    for keypoint in cal.keypoints:
        counts[keypoint.status] = counts.get(keypoint.status, 0) + 1
    summary = {
        "confidence": cal.confidence,
        "reproj_error_px": cal.reproj_error_px,
        "inlier_lines": cal.inlier_lines,
        "support": cal.support,
        "court_coverage": cal.court_coverage,
        "k1": cal.k1,
        "visible_keypoints": counts["visible"],
        "occluded_keypoints": counts["occluded"],
        "out_of_frame_keypoints": counts["out_of_frame"],
        "corner_drift_px": None if cal.confidence == CONFIDENCE_FAILED else [0.0, 0.0, 0.0, 0.0],
    }
    if per_marking_median_distance_px is not None and cal.confidence != CONFIDENCE_FAILED:
        summary["per_marking_median_distance_px"] = per_marking_median_distance_px
    return summary


def acceptance_verdict(result: dict) -> dict[str, str]:
    """Classify every S1 acceptance criterion as pass, fail or unmeasured.

    ``unmeasured`` means the run did not produce the evidence a criterion
    needs - no hand-marked frames, no negative frames, no usable pooled
    calibration - and it is deliberately not a pass, so a run that measured
    nothing cannot look like a run that passed everything.
    """
    verdict: dict[str, str] = {}
    verdict["success_rate"] = (
        "pass" if result["success_rate"] >= MIN_SUCCESS_RATE else "fail"
    )
    corner_error = result["median_corner_error_px"]
    if corner_error is None:
        verdict["corner_accuracy"] = "unmeasured"
    else:
        verdict["corner_accuracy"] = (
            "pass" if corner_error <= MAX_MEDIAN_CORNER_ERROR_PX else "fail"
        )
    summary = result.get("video_calibration") or {}
    if "confidence" not in summary:
        verdict["video_calibration"] = "unmeasured"
    else:
        verdict["video_calibration"] = (
            "fail" if summary["confidence"] == CONFIDENCE_FAILED else "pass"
        )
    marking_errors = summary.get("per_marking_median_distance_px")
    if not marking_errors:
        verdict["line_reprojection"] = "unmeasured"
    else:
        medians = list(marking_errors.values())
        # Each value is already a median over its marking's samples, so this
        # checks the roadmap's 8 px median line error and 20 px worst line;
        # the true per-sample maximum is hidden inside the medians.
        median_of_medians = float(np.median(medians))
        worst_marking = float(max(medians))
        verdict["line_reprojection"] = (
            "pass"
            if median_of_medians <= MAX_MEDIAN_LINE_REPROJ_PX
            and worst_marking <= MAX_MAX_LINE_REPROJ_PX
            else "fail"
        )
    if result["negative_frames"] == 0:
        verdict["negative_false_successes"] = "unmeasured"
    else:
        verdict["negative_false_successes"] = (
            "pass" if result["false_success_on_negative"] == 0 else "fail"
        )
    drift = result["per_frame_corner_drift_median_px"]
    if drift is None:
        verdict["corner_drift"] = "unmeasured"
    else:
        verdict["corner_drift"] = (
            "pass" if float(max(drift)) <= MAX_CORNER_DRIFT_PX else "fail"
        )
    return verdict
