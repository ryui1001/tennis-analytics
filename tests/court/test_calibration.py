import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tennis_analytics.court.calibration import (
    CONFIDENCE_FAILED,
    CONFIDENCE_HIGH,
    CONFIDENCE_LOW,
    Calibration,
    calibrate,
    calibrate_video,
    classify_confidence,
    court_coverage,
    load_calibration,
    save_calibration,
    temporal_consensus_mask,
)
from tennis_analytics.court.geometry import court_markings
from tennis_analytics.court.homography import court_to_image, quadrilateral_homography
from tennis_analytics.court.solve import Keypoint


def test_confidence_levels() -> None:
    args = {"reproj_error_px": 2.0, "inlier_lines": 4, "coverage": 0.8, "support": 0.95}
    assert classify_confidence(**args) == "high"
    assert classify_confidence(**{**args, "reproj_error_px": 25.0}) == "low"
    assert classify_confidence(**{**args, "inlier_lines": 3}) == "failed"
    # The revised floor is 10% of the image (S1 design section 5): the standard
    # fixed-camera compositions cover 0.13 - 0.28, so only extreme pull-backs
    # or spurious detections may sit below it.
    assert classify_confidence(**{**args, "coverage": 0.13}) == "high"
    assert classify_confidence(**{**args, "coverage": 0.05}) == "low"


def test_weak_held_out_support_is_a_failure() -> None:
    """Markings the fit was not built from must confirm it, or the fit is out.

    Four lines always admit a homography; what makes a fit trustworthy is that
    the singles and centre lines the solver never saw land on painted white.
    """
    args = {"reproj_error_px": 2.0, "inlier_lines": 6, "coverage": 0.8}
    assert classify_confidence(**{**args, "support": 0.95}) == "high"
    assert classify_confidence(**{**args, "support": 0.5}) == "low"
    assert classify_confidence(**{**args, "support": 0.2}) == "failed"


def test_coverage_is_full_when_court_fills_image() -> None:
    # At 60 px per metre the court spans the frame width and both ends leave the image.
    H = np.array([[60.0, 0.0, 320.0], [0.0, 60.0, 240.0], [0.0, 0.0, 1.0]])
    assert court_coverage(H, (480, 640)) > 0.9


def test_coverage_is_zero_when_court_is_outside_the_image() -> None:
    H = np.array([[10.0, 0.0, 5000.0], [0.0, 10.0, 5000.0], [0.0, 0.0, 1.0]])
    assert court_coverage(H, (480, 640)) == 0.0


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    cal = Calibration(np.eye(3), 1.5, 4, 0.95, 0.7, "high", [0])
    path = tmp_path / "calibration.json"
    save_calibration(cal, path, video="x.mp4")
    assert load_calibration(path) == cal


def test_round_trip_keeps_distortion_image_shape_and_keypoints(tmp_path: Path) -> None:
    keypoints = (
        Keypoint("baseline_far_left", (-5.485, 11.885), (230.5, 100.25), "visible"),
        Keypoint("centre_near", (0.0, -5.485), (320.0, 250.75), "occluded"),
    )
    cal = Calibration(
        np.eye(3),
        1.5,
        4,
        0.95,
        0.7,
        "high",
        [0, 5],
        k1=-0.037,
        image_shape=(720, 1280),
        keypoints=keypoints,
    )
    path = tmp_path / "calibration.json"
    save_calibration(cal, path, video="x.mp4")
    assert load_calibration(path) == cal

    payload = json.loads(path.read_text())
    assert payload["k1"] == -0.037
    assert payload["image_shape"] == [720, 1280]
    assert payload["keypoints"][0] == {
        "name": "baseline_far_left",
        "court_xy_m": [-5.485, 11.885],
        "image_xy_px": [230.5, 100.25],
        "status": "visible",
    }
    assert payload["keypoints"][1]["status"] == "occluded"


def test_load_fills_defaults_for_files_without_the_new_fields(tmp_path: Path) -> None:
    """Calibrations saved before the k1 / image_shape / keypoints fields exist."""
    path = tmp_path / "old.json"
    path.write_text(
        json.dumps(
            {
                "video": "x.mp4",
                "H": np.eye(3).tolist(),
                "reproj_error_px": 1.0,
                "inlier_lines": 4,
                "court_coverage": 0.5,
                "confidence": "high",
                "source_frames": [0],
            }
        )
    )
    cal = load_calibration(path)
    assert cal.k1 == 0.0
    assert cal.image_shape == (1080, 1920)
    assert cal.keypoints == ()
    assert cal.support == 0.0


def test_saved_file_matches_the_documented_shape(tmp_path: Path) -> None:
    cal = Calibration(np.eye(3), 1.5, 4, 0.95, 0.7, "high", [0])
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


SURROUND = (90, 110, 90)
SURFACE = (200, 120, 60)
FRAME_SIZE = (1080, 1920)
_COURT_CORNERS = np.array(
    [[-5.485, -11.885], [5.485, -11.885], [5.485, 11.885], [-5.485, 11.885]]
)


def synthetic_H() -> np.ndarray:
    """A camera standing close behind the near baseline of a 1920x1080 frame.

    This is the view the tournament footage is shot in: the near baseline spans
    the frame, the far end is compressed to a few hundred pixels, and the two
    side lines differ in image angle by roughly 40 degrees.
    """
    return np.array(
        [
            [1640.0, 954.0, 19743.1],
            [0.0, 538.7, 13697.4],
            [0.0, 1.0, 20.695],
        ]
    )


def _synthetic_H() -> np.ndarray:
    """The same behind-the-baseline view fitted into a 640x480 frame.

    Solving from four chosen corner pixels keeps every marking far enough from
    its neighbours that the collinear clustering cannot merge two lines, which
    a uniform down-scale of ``synthetic_H`` would at this frame size.
    """
    return quadrilateral_homography(
        _COURT_CORNERS,
        np.array([[5.0, 445.0], [635.0, 445.0], [410.0, 100.0], [230.0, 100.0]]),
    )


def _render_court(H: np.ndarray, size: tuple[int, int] = FRAME_SIZE) -> np.ndarray:
    """Paint a court-coloured surface and its markings as a camera would see them."""
    frame = np.full((*size, 3), SURROUND, np.uint8)
    corners = np.round(court_to_image(H, _COURT_CORNERS)).astype(np.int32)
    cv2.fillConvexPoly(frame, corners, SURFACE)
    for line in court_markings():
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
    frame = _render_court(synthetic_H())
    cal = calibrate(frame, source_frame=0)
    assert cal.confidence in {"high", "low"}
    assert cal.inlier_lines >= 4
    assert cal.source_frames == [0]
    assert cal.image_shape == FRAME_SIZE
    assert len(cal.keypoints) == 14
    error = np.linalg.norm(
        court_to_image(cal.H, _COURT_CORNERS) - court_to_image(synthetic_H(), _COURT_CORNERS),
        axis=1,
    )
    assert float(np.median(error)) < 5.0


def test_calibrate_fails_on_a_bright_surface_that_is_not_a_court() -> None:
    """A painted rectangle is not a court.

    Four white lines always admit a homography. What makes a fit trustworthy is
    that the singles and centre markings the solver never used land on painted
    white as well, and an arbitrary quadrangle has none of them.
    """
    frame = np.full((*FRAME_SIZE, 3), SURROUND, np.uint8)
    quad = np.array([[300, 400], [1500, 400], [1700, 950], [150, 950]], np.int32)
    cv2.fillConvexPoly(frame, quad, SURFACE)
    for p0, p1 in ((quad[0], quad[1]), (quad[1], quad[2]), (quad[2], quad[3]), (quad[3], quad[0])):
        cv2.line(frame, tuple(p0), tuple(p1), (255, 255, 255), 5)
    for x in (700, 1100):
        cv2.line(frame, (x, 400), (x + 60, 950), (255, 255, 255), 5)
    cal = calibrate(frame)
    assert cal.confidence == "failed"
    assert cal.support < 0.2


def test_calibrate_fails_on_blank_frame() -> None:
    frame = np.full((*FRAME_SIZE, 3), SURROUND, np.uint8)
    cal = calibrate(frame)
    assert cal.confidence == "failed"
    assert cal.inlier_lines == 0
    assert cal.source_frames == [0]
    assert cal.image_shape == FRAME_SIZE


def test_calibrate_video_eliminates_transient_occlusions_and_stabilises_corners() -> None:
    H = _synthetic_H()
    base = _render_court(H, size=(480, 640))
    frames = []
    for i in range(6):
        f = base.copy()
        # Simulate a moving player occluding a different part of the lines on each frame
        cv2.rectangle(f, (80 + i * 70, 150), (140 + i * 70, 380), (40, 90, 40), -1)
        frames.append(f)
    cal = calibrate_video(frames)
    assert cal.confidence == "high"
    assert len(cal.keypoints) == 14
    assert cal.source_frames == [0, 1, 2, 3, 4, 5]


def test_calibrate_video_fails_when_frames_have_no_court() -> None:
    blank = np.full((480, 640, 3), (40, 90, 40), np.uint8)
    cal = calibrate_video([blank, blank, blank])
    assert cal.confidence == "failed"


def test_calibrate_video_fails_without_any_frames() -> None:
    cal = calibrate_video([])
    assert cal.confidence == "failed"
    assert cal.source_frames == []


def test_calibrate_video_needs_courts_not_white_pixels_to_pass_its_gate() -> None:
    """The majority gate once counted any frame with any white pixel.

    Three frames showing only a banner - white paint that is not a court -
    plus two court frames used to satisfy the gate; the pool then voted the
    banners away, and the fit rode on two frames' worth of court out of
    five. A frame counts toward the majority only when its own mask holds
    line families a court could explain.
    """
    H = _synthetic_H()
    court_frame = _render_court(H, size=(480, 640))
    frames = [court_frame.copy(), court_frame.copy()]
    for row in (60, 200, 350):
        banner = np.full((480, 640, 3), (40, 90, 40), np.uint8)
        cv2.rectangle(banner, (100, row), (500, row + 18), (255, 255, 255), -1)
        frames.append(banner)
    cal = calibrate_video(frames)
    assert cal.confidence == "failed"


def test_calibrate_video_falls_back_to_frame_when_consensus_is_degraded() -> None:
    # Six frames where camera drift shifts the court across frames: each frame
    # holds a clean court, but unaligned temporal consensus erases the lines.
    # The video calibration must fall back to the cleanest candidate frame.
    H = _synthetic_H()
    base = _render_court(H, size=(480, 640))
    frames = []
    for i in range(6):
        # Shift each frame by 25px so consensus cannot agree
        M = np.float32([[1, 0, (i - 3) * 25], [0, 1, 0]])
        shifted = cv2.warpAffine(base, M, (640, 480))
        frames.append(shifted)
    cal = calibrate_video(frames)
    assert cal.confidence == "high"
    assert cal.inlier_lines >= 4



def test_temporal_consensus_mask_keeps_paint_and_drops_a_moving_player() -> None:
    paint = np.zeros((60, 80), np.uint8)
    paint[30, :] = 255
    masks = []
    for i in range(6):
        masks.append(cv2.circle(paint.copy(), (10 + i * 10, 10), 4, 255, -1))
    pooled = temporal_consensus_mask(masks)
    assert np.all(pooled[30, :] == 255)
    assert int(pooled[:20].sum()) == 0
    assert temporal_consensus_mask([np.zeros((8, 8), np.uint8)]) is None


def test_temporal_consensus_mask_keeps_a_jittery_thin_line() -> None:
    """A thin 4K line lands on a different pixel row in every frame.

    Compression noise and the frame-adaptive threshold move a 1 px line by a
    row or two between frames, so pixel-exact agreement erased the far lines
    of the 4K footage although every frame saw them, and the pooled fit died
    with no lines at all. The vote must agree within a pixel tolerance -
    while the pooled mask itself keeps only pixels some frame really saw as
    white, so no painted line is inflated into a band.
    """
    masks = []
    for row in (30, 31, 32, 31, 32, 30):
        m = np.zeros((60, 80), np.uint8)
        m[row, 10:70] = 255
        masks.append(m)
    pooled = temporal_consensus_mask(masks)
    assert int(pooled[:, 10:70].sum()) > 0
    assert set(np.nonzero(pooled)[0]) <= {30, 31, 32}


def test_temporal_consensus_mask_centers_a_line_jittering_at_the_tolerance() -> None:
    """A line drifting by the full vote tolerance must not pool into a band.

    The 50-frame sample1 pool left the near baseline as a 7 px band because
    frames put the line from 3 px above to 3 px below its true row. Line
    clustering cut that band into short fragments, the true baseline lost its
    weight to a phantom line drawn through fence blobs, and the fit locked a
    squashed half-court onto the net band. The pooled line must collapse onto
    the frames' median row, keeping the paint detectable as one strong line.
    """
    masks = []
    for row in range(28, 35):
        m = np.zeros((60, 80), np.uint8)
        m[row, 10:70] = 255
        masks.append(m)
    pooled = temporal_consensus_mask(masks)
    assert set(np.nonzero(pooled)[0]) == {31}
    assert np.all(pooled[31, 10:70] == 255)


def test_temporal_consensus_mask_keeps_a_sideline_path_with_jitter() -> None:
    """A jittering diagonal sideline must survive as its own path, not a blob.

    The vote collapse works along image rows, so it must not cut a line that
    crosses many rows per column: every column of a slanted line keeps its
    own centre, and the pooled path stays connected.
    """
    masks = []
    for shift in (-2, -1, 0, 1, 2, 0):
        m = np.zeros((80, 80), np.uint8)
        for x in range(10, 70):
            m[10 + x // 3 + shift, x] = 255
        masks.append(m)
    pooled = temporal_consensus_mask(masks)
    for x in range(12, 68):
        rows = np.nonzero(pooled[:, x])[0]
        assert len(rows) >= 1
        assert rows.max() - rows.min() <= 2
        assert abs(round(float(np.median(rows))) - (10 + x // 3)) <= 1


def test_confidence_constants_keep_serialized_values() -> None:
    assert (CONFIDENCE_HIGH, CONFIDENCE_LOW, CONFIDENCE_FAILED) == ("high", "low", "failed")
