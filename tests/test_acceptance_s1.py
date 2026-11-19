import cv2
import numpy as np

from tennis_analytics.court.annotation import CornerAnnotation
from tennis_analytics.court.evaluation import evaluate_calibration, threshold_failures
from tennis_analytics.court.geometry import HALF_LENGTH_M, HALF_WIDTH_M, court_template
from tennis_analytics.court.homography import court_to_image

CORNERS_M = np.array(
    [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ]
)


def synthetic_H() -> np.ndarray:
    return np.array([[16.0, 2.0, 320.0], [1.0, -12.0, 230.0], [0.004, 0.005, 1.0]])


def _render_court(H: np.ndarray, size: tuple[int, int] = (480, 640)) -> np.ndarray:
    height, width = size
    frame = np.full((height, width, 3), (40, 90, 40), np.uint8)
    for line in court_template():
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
    H = synthetic_H()
    frame = _render_court(H)
    annotation = CornerAnnotation("x.mp4", 0, 0.0, court_to_image(H, CORNERS_M).tolist())
    result = evaluate_calibration([(0.0, frame)], [annotation])
    assert result["median_corner_error_px"] < 3.0


def test_blank_negative_frame_is_not_a_false_success() -> None:
    blank = np.full((480, 640, 3), (40, 90, 40), np.uint8)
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
