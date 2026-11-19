import cv2
import numpy as np

from tennis_analytics.court.lines import (
    InfiniteLine,
    Segment,
    cluster_collinear,
    detect_segments,
    segment_to_line,
    white_line_mask,
)


def test_white_line_is_kept_and_background_is_dropped() -> None:
    frame = np.full((200, 200, 3), (60, 120, 60), np.uint8)
    cv2.line(frame, (10, 100), (190, 100), (255, 255, 255), 3)
    mask = white_line_mask(frame)
    assert mask[100, 100] == 255
    assert mask[10, 10] == 0


def test_empty_scene_returns_empty_mask() -> None:
    frame = np.full((50, 50, 3), (60, 120, 60), np.uint8)
    assert int(white_line_mask(frame).sum()) == 0


def test_mask_is_single_channel_uint8() -> None:
    frame = np.full((20, 30, 3), (60, 120, 60), np.uint8)
    mask = white_line_mask(frame)
    assert mask.shape == (20, 30)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 255}


def test_detect_segments_keeps_long_lines_and_drops_short_ones() -> None:
    mask = np.zeros((200, 200), np.uint8)
    cv2.line(mask, (10, 50), (190, 50), 255, 2)
    cv2.line(mask, (10, 150), (28, 150), 255, 2)
    segments = detect_segments(mask, min_length_px=40)
    assert segments
    assert all(np.linalg.norm(seg.p1 - seg.p0) >= 40 for seg in segments)


def test_segment_to_line_has_unit_normal_and_zero_residual() -> None:
    line = segment_to_line(Segment(np.array([3.0, 7.0]), np.array([23.0, 7.0])))
    assert np.isclose(np.hypot(line.normal[0], line.normal[1]), 1.0)
    for point in ((3.0, 7.0), (13.0, 7.0), (23.0, 7.0)):
        assert np.isclose(line.normal @ np.array(point) + line.offset, 0.0)


def test_collinear_segments_merge_into_one_line() -> None:
    segs = [
        Segment(np.array([0.0, 0.0]), np.array([20.0, 0.0])),
        Segment(np.array([40.0, 1.5]), np.array([80.0, 1.5])),
    ]
    lines = cluster_collinear(segs, offset_tol_px=3.0)
    assert len(lines) == 1
    assert isinstance(lines[0], InfiniteLine)


def test_parallel_but_offset_segments_stay_separate() -> None:
    segs = [
        Segment(np.array([0.0, 0.0]), np.array([20.0, 0.0])),
        Segment(np.array([0.0, 30.0]), np.array([20.0, 30.0])),
    ]
    assert len(cluster_collinear(segs, offset_tol_px=3.0)) == 2


def test_cluster_records_total_segment_length() -> None:
    segs = [
        Segment(np.array([0.0, 0.0]), np.array([20.0, 0.0])),
        Segment(np.array([40.0, 0.0]), np.array([80.0, 0.0])),
    ]
    lines = cluster_collinear(segs)
    assert len(lines) == 1
    assert np.isclose(lines[0].weight, 60.0)
