import cv2
import numpy as np

from tennis_analytics.court.lines import (
    InfiniteLine,
    Segment,
    cluster_collinear,
    court_line_mask,
    court_region,
    detect_segments,
    line_angle_from_horizontal,
    line_intersection,
    line_y_intercept,
    segment_to_line,
)

SURROUND = (90, 110, 90)
COURT_BLUE = (200, 120, 60)
# The same surface a shadow crosses: halving BGR keeps the L*a*b* hue within a
# degree of the lit colour (-82 deg) while halving chroma, which is exactly what
# a fixed camera sees when clouds move over a court.
COURT_IN_SHADOW = (80, 48, 24)
COURT_QUAD = np.array([[120, 200], [520, 200], [600, 460], [40, 460]], dtype=np.int32)


def _scene() -> np.ndarray:
    frame = np.full((480, 640, 3), SURROUND, np.uint8)
    cv2.fillConvexPoly(frame, COURT_QUAD, COURT_BLUE)
    return frame


def test_court_region_covers_the_blue_surface_only() -> None:
    region = court_region(_scene())
    assert region.shape == (480, 640)
    assert region[330, 320] == 255
    assert region[20, 20] == 0


def test_court_region_is_empty_when_there_is_no_court() -> None:
    frame = np.full((480, 640, 3), SURROUND, np.uint8)
    assert int(court_region(frame).sum()) == 0


def test_court_region_spans_a_shadow_across_the_surface() -> None:
    """A shadow must not cut the surface in half.

    Sun and cloud move the surface chroma by more than a third while its hue
    stays put, so a fixed chroma floor keeps the lit half and throws away every
    line painted on the shaded one.
    """
    frame = np.full((480, 640, 3), SURROUND, np.uint8)
    cv2.fillConvexPoly(frame, COURT_QUAD, COURT_BLUE)
    shaded = COURT_QUAD.copy()
    shaded[1, 0] = shaded[2, 0] = 320
    cv2.fillConvexPoly(frame, shaded, COURT_IN_SHADOW)

    region = court_region(frame)
    assert region[400, 80] == 255, "shaded half of the surface"
    assert region[400, 300] == 255, "shaded half of the surface"
    assert region[400, 560] == 255, "lit half of the surface"
    assert region[20, 20] == 0


def test_court_region_does_not_grow_into_an_object_of_another_hue() -> None:
    """Growing the surface by colour must stop at objects that are merely loud.

    A red van parked beside the fence is far more chromatic than the court, and
    touching the surface in the image, but it is not the surface.
    """
    frame = np.full((480, 640, 3), SURROUND, np.uint8)
    cv2.fillConvexPoly(frame, COURT_QUAD, COURT_BLUE)
    cv2.rectangle(frame, (600, 300), (639, 460), (40, 40, 200), -1)

    region = court_region(frame)
    assert region[430, 620] == 0, "the van is not surface"
    assert region[430, 570] == 255, "the court beside it is"


def test_court_line_mask_keeps_a_line_on_the_court() -> None:
    frame = _scene()
    cv2.line(frame, (150, 300), (500, 300), (255, 255, 255), 4)
    mask = court_line_mask(frame)
    assert mask[300, 320] == 255


def test_court_line_mask_drops_a_bright_object_off_the_court() -> None:
    frame = _scene()
    cv2.line(frame, (20, 100), (600, 100), (255, 255, 255), 4)
    mask = court_line_mask(frame)
    assert int(mask[95:106, 200:400].sum()) == 0


def test_court_line_mask_is_empty_without_a_court() -> None:
    frame = np.full((480, 640, 3), SURROUND, np.uint8)
    cv2.line(frame, (20, 300), (600, 300), (255, 255, 255), 4)
    assert int(court_line_mask(frame).sum()) == 0


def test_court_line_mask_is_single_channel_uint8() -> None:
    mask = court_line_mask(_scene())
    assert mask.shape == (480, 640)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 255}


def test_court_line_mask_keeps_both_thin_far_line_and_thick_near_line_at_4k() -> None:
    frame = np.full((2160, 3840, 3), (170, 110, 50), np.uint8)
    # 1px thin line in shaded far court, and 24px thick line in lit near court
    cv2.line(frame, (800, 600), (3000, 600), (215, 215, 215), 1)
    cv2.line(frame, (400, 1800), (3400, 1800), (240, 240, 240), 24)
    mask = court_line_mask(frame)
    assert mask[600, 1900] == 255
    assert mask[1800, 1900] == 255


def test_angle_from_horizontal_ignores_line_direction() -> None:
    horizontal = InfiniteLine(np.array([0.0, 1.0]), -100.0)
    vertical = InfiniteLine(np.array([1.0, 0.0]), -100.0)
    slant = InfiniteLine(np.array([np.sin(np.radians(20)), -np.cos(np.radians(20))]), 0.0)
    assert np.isclose(line_angle_from_horizontal(horizontal), 0.0)
    assert np.isclose(line_angle_from_horizontal(vertical), 90.0)
    assert np.isclose(line_angle_from_horizontal(slant), 20.0)


def test_line_y_intercept_is_where_the_line_crosses_x_zero() -> None:
    assert np.isclose(line_y_intercept(InfiniteLine(np.array([0.0, 1.0]), -100.0)), 100.0)
    slant = InfiniteLine(np.array([0.5, 1.0]) / np.hypot(0.5, 1.0), 0.0)
    assert np.isclose(line_y_intercept(slant), 0.0)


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


def test_cluster_collinear_survives_a_canonical_normal_flip() -> None:
    """A canonical flip must not leave the running sums pointing the other way.

    Hough returns segment endpoints in an arbitrary order, so pieces of one
    line can carry opposite normals. When _canonical flips the group's normal
    and offset, normal_sum and offset_sum must flip with them; otherwise the
    next segment cancels normal_sum to zero and the cluster raises
    ValueError("line has no direction").
    """
    segs = [
        Segment(np.array([0.0, 0.0]), np.array([-20.0, -2e-10])),
        Segment(np.array([0.0, 0.0]), np.array([20.0, -2e-10])),
        Segment(np.array([0.0, 0.0]), np.array([40.0, -4e-10])),
    ]
    lines = cluster_collinear(segs)
    assert len(lines) == 1
    assert np.allclose(lines[0].normal, (0.0, 1.0))
    assert np.isclose(lines[0].offset, 0.0)
    assert np.isclose(lines[0].weight, 80.0)


def test_line_intersection_of_crossing_lines() -> None:
    horizontal = InfiniteLine(np.array([0.0, 1.0]), -20.0)
    vertical = InfiniteLine(np.array([1.0, 0.0]), -10.0)
    intersection = line_intersection(vertical, horizontal)
    assert intersection is not None
    assert np.allclose(intersection, (10.0, 20.0))


def test_line_intersection_returns_none_for_parallel_lines() -> None:
    first = InfiniteLine(np.array([0.0, 1.0]), -5.0)
    second = InfiniteLine(np.array([0.0, 1.0]), -9.0)
    assert line_intersection(first, second) is None
