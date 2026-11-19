import numpy as np

from tennis_analytics.court.geometry import court_template, sample_segment


def test_template_has_four_outer_lines() -> None:
    names = {line.name for line in court_template()}
    assert names == {"baseline_near", "baseline_far", "sideline_left", "sideline_right"}


def test_template_dimensions_are_correct() -> None:
    lines = {line.name: line for line in court_template()}
    baseline = lines["baseline_near"]
    sideline = lines["sideline_left"]
    assert np.isclose(abs(baseline.p0[0] - baseline.p1[0]), 10.97)
    assert np.isclose(abs(sideline.p0[1] - sideline.p1[1]), 23.77)
    assert np.isclose(baseline.p0[1], -11.885)


def test_sample_segment_includes_both_endpoints() -> None:
    pts = sample_segment((0.0, 0.0), (3.0, 4.0), 5)
    assert pts.shape == (5, 2)
    assert np.allclose(pts[0], (0.0, 0.0))
    assert np.allclose(pts[-1], (3.0, 4.0))
    assert np.allclose(pts[1], (0.75, 1.0))
