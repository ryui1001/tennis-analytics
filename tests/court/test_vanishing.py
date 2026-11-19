import numpy as np

from tennis_analytics.court.lines import InfiniteLine
from tennis_analytics.court.vanishing import line_intersection, split_directions, vanishing_point


def line(normal, offset):
    normal = np.asarray(normal, float)
    return InfiniteLine(normal / np.linalg.norm(normal), offset)


def test_split_directions_separates_orthogonal_families() -> None:
    horizontal = [line([0.0, 1.0], -100.0), line([0.0, 1.0], -300.0)]
    vertical = [line([1.0, 0.0], -200.0), line([1.0, 0.0], -500.0)]
    a, b = split_directions(horizontal + vertical)
    assert len(a) == 2 and len(b) == 2
    assert {id(item) for item in a} & {id(item) for item in b} == set()


def test_vanishing_point_of_parallel_lines_lies_at_infinity() -> None:
    lines = [line([0.0, 1.0], -100.0), line([0.0, 1.0], -300.0)]
    vp = vanishing_point(lines)
    assert np.isclose(vp[2], 0.0, atol=1e-9)


def test_vanishing_point_direction_is_parallel_to_the_lines() -> None:
    lines = [line([1.0, 0.0], -10.0), line([1.0, 0.0], -20.0)]
    vp = vanishing_point(lines)
    assert np.isclose(vp[2], 0.0)
    assert np.allclose(vp[:2] / np.linalg.norm(vp[:2]), (0.0, 1.0))


def test_line_intersection_of_crossing_lines() -> None:
    intersection = line_intersection(line([1.0, 0.0], -10.0), line([0.0, 1.0], -20.0))
    assert intersection is not None
    assert np.allclose(intersection, (10.0, 20.0))


def test_line_intersection_returns_none_for_parallel_lines() -> None:
    assert line_intersection(line([0.0, 1.0], -5.0), line([0.0, 1.0], -9.0)) is None
