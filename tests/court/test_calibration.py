import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tennis_analytics.court.calibration import (
    Calibration,
    calibrate,
    classify_confidence,
    court_coverage,
    load_calibration,
    save_calibration,
)
from tennis_analytics.court.geometry import court_template
from tennis_analytics.court.homography import court_to_image


def test_confidence_levels() -> None:
    assert classify_confidence(reproj_error_px=2.0, inlier_lines=4, coverage=0.8) == "high"
    assert classify_confidence(reproj_error_px=25.0, inlier_lines=4, coverage=0.8) == "low"
    assert classify_confidence(reproj_error_px=2.0, inlier_lines=3, coverage=0.8) == "failed"
    assert classify_confidence(reproj_error_px=2.0, inlier_lines=4, coverage=0.2) == "low"


def test_coverage_is_full_when_court_fills_image() -> None:
    # 60 画素/メートルなら、コートの幅が画像幅を覆い、高さは上下とも画面外に出る。
    H = np.array([[60.0, 0.0, 320.0], [0.0, 60.0, 240.0], [0.0, 0.0, 1.0]])
    assert court_coverage(H, (480, 640)) > 0.9


def test_coverage_is_zero_when_court_is_outside_the_image() -> None:
    H = np.array([[10.0, 0.0, 5000.0], [0.0, 10.0, 5000.0], [0.0, 0.0, 1.0]])
    assert court_coverage(H, (480, 640)) == 0.0


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    cal = Calibration(np.eye(3), 1.5, 4, 0.7, "high", [0])
    path = tmp_path / "calibration.json"
    save_calibration(cal, path, video="x.mp4")
    assert load_calibration(path) == cal


def test_saved_file_matches_the_documented_shape(tmp_path: Path) -> None:
    cal = Calibration(np.eye(3), 1.5, 4, 0.7, "high", [0])
    path = tmp_path / "calibration.json"
    save_calibration(cal, path, video="x.mp4")
    payload = json.loads(path.read_text())
    assert payload["video"] == "x.mp4"
    assert np.asarray(payload["H"]).shape == (3, 3)
    assert payload["confidence"] == "high"


def test_load_rejects_a_homography_that_is_not_3x3(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text(
        json.dumps(
            {
                "video": "x.mp4",
                "H": [[1.0, 0.0], [0.0, 1.0]],
                "reproj_error_px": 1.0,
                "inlier_lines": 4,
                "court_coverage": 0.5,
                "confidence": "high",
                "source_frames": [0],
            }
        )
    )
    with pytest.raises(ValueError):
        load_calibration(path)


def synthetic_H() -> np.ndarray:
    return np.array([[16.0, 2.0, 320.0], [1.0, -12.0, 230.0], [0.004, 0.005, 1.0]])


def _render_court(H: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    height, width = size
    frame = np.full((height, width, 3), (40, 90, 40), np.uint8)
    for line in court_template():
        ends = court_to_image(H, np.array([line.p0, line.p1], dtype=float))
        cv2.line(
            frame,
            tuple(np.round(ends[0]).astype(int)),
            tuple(np.round(ends[1]).astype(int)),
            (255, 255, 255),
            3,
        )
    return frame


def test_calibrate_succeeds_on_rendered_court() -> None:
    frame = _render_court(synthetic_H(), size=(480, 640))
    cal = calibrate(frame, source_frame=0)
    assert cal.confidence in {"high", "low"}
    assert cal.inlier_lines >= 4
    assert cal.source_frames == [0]


def test_calibrate_fails_on_blank_frame() -> None:
    frame = np.full((480, 640, 3), (40, 90, 40), np.uint8)
    cal = calibrate(frame)
    assert cal.confidence == "failed"
    assert cal.inlier_lines == 0
    assert cal.source_frames == [0]
