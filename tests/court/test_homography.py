import numpy as np

from tennis_analytics.court.homography import (
    court_to_image,
    image_to_court,
    line_from_points,
    point_line_distance,
    transfer_line,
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
