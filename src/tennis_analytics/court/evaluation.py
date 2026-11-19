"""Acceptance measurement for S1 court calibration."""

from collections.abc import Iterable, Sequence

import numpy as np

from tennis_analytics.court.annotation import CornerAnnotation
from tennis_analytics.court.calibration import Calibration, calibrate
from tennis_analytics.court.geometry import HALF_LENGTH_M, HALF_WIDTH_M
from tennis_analytics.court.homography import court_to_image

MIN_SUCCESS_RATE = 0.9
MAX_MEDIAN_CORNER_ERROR_PX = 10.0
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
    annotations: Sequence[CornerAnnotation], t_s: float
) -> CornerAnnotation | None:
    best = None
    for annotation in annotations:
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
    negatives: Iterable[float] = (),
) -> dict:
    """Measure calibration over sampled frames.

    ``negatives`` are timestamps at which the court is known to be absent; a
    non-``failed`` result there is a false success and is counted separately.
    The corner error is the largest of the four corners per frame, then the
    median across annotated frames.
    """
    annotations = list(annotations)
    negative_times = [float(value) for value in negatives]

    successes = 0
    corner_errors = []
    false_successes = 0
    for index, (t_s, frame) in enumerate(frames):
        cal = calibrate(frame, source_frame=index)
        if cal.confidence != "failed":
            successes += 1
        is_negative = any(
            abs(t_s - negative) <= ANNOTATION_TOLERANCE_S for negative in negative_times
        )
        if is_negative and cal.confidence != "failed":
            false_successes += 1
        annotation = _nearest_annotation(annotations, t_s)
        if annotation is not None:
            corner_errors.append(_corner_error_px(cal, annotation))

    total = len(frames)
    return {
        "frames": total,
        "success_rate": successes / total if total else 0.0,
        "median_corner_error_px": float(np.median(corner_errors)) if corner_errors else None,
        "false_success_on_negative": false_successes,
    }


def threshold_failures(result: dict) -> list[str]:
    """Return the S1 criteria this result misses, in words."""
    failures = []
    if result["success_rate"] < MIN_SUCCESS_RATE:
        failures.append(
            f"success rate {result['success_rate']:.2f} is below {MIN_SUCCESS_RATE:.2f}"
        )
    median_error = result["median_corner_error_px"]
    if median_error is not None and median_error > MAX_MEDIAN_CORNER_ERROR_PX:
        failures.append(
            f"median corner error {median_error:.1f} px exceeds {MAX_MEDIAN_CORNER_ERROR_PX:.1f} px"
        )
    if result["false_success_on_negative"] > 0:
        failures.append(
            f"{result['false_success_on_negative']} false success(es) on negative frames"
        )
    return failures
