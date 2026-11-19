import math
import warnings

import cv2
import numpy as np
import pytest

from tennis_analytics.court.homography import (
    court_to_image,
    distort_points,
    image_to_court,
    line_from_points,
    point_line_distance,
    quadrilateral_homography,
    transfer_line,
    undistort_points,
)

H = np.array([[0.01, 0.0, 100.0], [0.0, 0.01, 50.0], [0.0, 0.0, 1.0]])


def test_round_trip_is_exact() -> None:
    pts = np.array([[0.0, 0.0], [5.485, 11.885], [-5.485, -11.885]])
    assert np.allclose(image_to_court(H, court_to_image(H, pts)), pts, atol=1e-9)


def test_court_to_image_maps_origin_to_translation() -> None:
    assert np.allclose(court_to_image(H, np.array([[0.0, 0.0]]))[0], (100.0, 50.0))


def test_line_from_points_has_unit_normal() -> None:
    line = line_from_points((0.0, 0.0), (0.0, 5.0))
    assert np.isclose(np.hypot(line[0], line[1]), 1.0)
    assert np.isclose(abs(line[0]), 1.0)
    assert np.isclose(line[2], 0.0)


def test_transfer_line_maps_court_line_to_image_line() -> None:
    axis = np.array([0.0, 1.0, 0.0])
    image_line = transfer_line(H, axis)
    assert np.allclose(image_line, (0.0, 1.0, -50.0))


def test_point_line_distance_is_perpendicular_distance() -> None:
    pts = np.array([[0.0, 50.0], [10.0, 60.0]])
    assert np.allclose(point_line_distance(pts, np.array([0.0, 1.0, -50.0])), (0.0, 10.0))


COURT_CORNERS = np.array(
    [[-5.485, -11.885], [5.485, -11.885], [5.485, 11.885], [-5.485, 11.885]]
)
STEEP_CAMERA = np.array(
    [[1640.0, 954.0, 19743.1], [0.0, 538.7, 13697.4], [0.0, 1.0, 20.695]]
)


def test_quadrilateral_homography_maps_every_corner_exactly() -> None:
    """A corner-to-corner solve must round-trip to a fraction of a pixel.

    The solver refines the four court corners, so it needs a quadrilateral
    homography in float64: the finite-difference Jacobian it evaluates moves
    the corners by around 1e-4 pixels, below the resolution a float32 mapping
    can express.
    """
    dst = court_to_image(STEEP_CAMERA, COURT_CORNERS)
    H = quadrilateral_homography(COURT_CORNERS, dst)
    assert np.max(np.linalg.norm(court_to_image(H, COURT_CORNERS) - dst, axis=1)) < 1e-6


def test_quadrilateral_homography_agrees_with_openCV_on_a_mild_view() -> None:
    src = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    dst = np.array([[10.0, 20.0], [110.0, 21.0], [115.0, 130.0], [8.0, 128.0]])
    expected = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    H = quadrilateral_homography(src, dst)
    assert np.allclose(H / H[2, 2], expected / expected[2, 2], atol=1e-6)


def test_distort_and_undistort_round_trip() -> None:
    shape = (1080, 1920)
    pts = np.array([[100.0, 200.0], [960.0, 540.0], [1800.0, 950.0]])
    for k1 in (-0.08, 0.0, 0.06):
        undist = undistort_points(pts, k1, shape)
        recovered = distort_points(undist, k1, shape)
        assert np.allclose(recovered, pts, atol=1e-5)


def test_court_and_image_round_trip_with_radial_distortion() -> None:
    H = np.array([[100.0, 0.0, 960.0], [0.0, 80.0, 540.0], [0.0, 0.0, 1.0]])
    shape = (1080, 1920)
    pts_m = np.array([[-5.485, -11.885], [0.0, 0.0], [5.485, 5.485]])
    px = court_to_image(H, pts_m, k1=-0.05, image_shape=shape)
    back = image_to_court(H, px, k1=-0.05, image_shape=shape)
    assert np.allclose(back, pts_m, atol=1e-6)


def test_undistort_points_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
        undistort_points(np.array([100.0, 200.0]), -0.08, (1080, 1920))


def test_distort_points_rejects_bad_shape() -> None:
    with pytest.raises(ValueError, match=r"shape \(n, 2\)"):
        distort_points(np.array([[100.0, 200.0, 1.0]]), -0.08, (1080, 1920))


def test_distort_points_stays_finite_and_silent_for_astronomical_trial_steps() -> None:
    """A least-squares trial step can map a court point astronomically far
    off-frame. Squaring such an offset overflowed float64 and emitted
    ``RuntimeWarning: overflow encountered in square``; the Newton iteration
    must stay finite and silent however far the trial point strays."""
    shape = (1080, 1920)
    pts = np.array([[1e200, -1e199], [-1e200, 1e200], [1e308, 0.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = distort_points(pts, -0.08, shape)
    assert np.all(np.isfinite(out))


def test_undistort_points_saturates_beyond_the_distortion_fold() -> None:
    """Beyond the fold r(1 + k1 r^2) has no real inverse. The old fixed-point
    iteration diverged to +/-inf; the inversion must instead saturate at the
    fold radius and stay finite, because solver trial points routinely live
    there."""
    shape = (1080, 1920)
    k1 = -0.25
    centre, f = np.array([960.0, 540.0]), 1920.0
    pts = np.array([[6160.0, 540.0], [-3200.0, 1900.0], [1e6, 1e6]])
    assert np.all(np.hypot(*(pts - centre).T) / f > math.sqrt(-1.0 / (3.0 * k1)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out = undistort_points(pts, k1, shape)
    assert np.all(np.isfinite(out))
    radii = np.hypot(*(out - centre).T) / f
    r_fold = math.sqrt(-1.0 / (3.0 * k1))
    assert np.all(radii <= r_fold + 1e-9)
    round_trip = distort_points(out, k1, shape)
    assert np.all(np.isfinite(round_trip))
    assert np.all(np.hypot(*(round_trip - centre).T) / f <= r_fold + 1e-9)
