import numpy as np

from tennis_analytics.court import batched, evaluation, solve
from tennis_analytics.court.geometry import (
    COURT_CORNERS_M,
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    MARKING_SAMPLES,
    MIN_SAMPLES_INSIDE,
    CourtKeypoint,
    court_keypoints,
    court_markings,
    court_template,
    sample_segment,
)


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


def test_court_corners_m_template() -> None:
    assert COURT_CORNERS_M.shape == (4, 2)
    assert COURT_CORNERS_M.dtype == np.float64
    assert COURT_CORNERS_M.tolist() == [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ]


def test_sample_constants_have_a_single_source() -> None:
    assert (MARKING_SAMPLES, MIN_SAMPLES_INSIDE) == (40, 12)
    assert solve.EVIDENCE_SAMPLES == MARKING_SAMPLES
    assert batched.EVIDENCE_SAMPLES == MARKING_SAMPLES
    assert evaluation.MARKING_EVIDENCE_SAMPLES == MARKING_SAMPLES
    assert batched.MIN_INSIDE_SAMPLES == MIN_SAMPLES_INSIDE
    assert evaluation.MIN_MARKING_SAMPLES == MIN_SAMPLES_INSIDE


def test_markings_name_every_painted_line() -> None:
    names = {line.name for line in court_markings()}
    assert names == {
        "baseline_near",
        "baseline_far",
        "sideline_left",
        "sideline_right",
        "service_near",
        "service_far",
        "singles_left",
        "singles_right",
        "centre_service",
    }


def test_service_lines_are_6_40_metres_from_the_net() -> None:
    """The rulebook measure is net-to-service-line: 6.40 m.

    The service centre line spans the two service lines and is 12.80 m long
    (ISTF/ASTF rules), so each service line sits y = ±6.40 in a net-centred
    frame. 5.485 m is the baseline-to-service-line distance, not the y value.
    """
    lines = {line.name: line for line in court_markings()}
    assert np.isclose(lines["service_near"].p0[1], -6.40)
    assert np.isclose(lines["service_far"].p0[1], 6.40)


def test_singles_sidelines_sit_1_37_metres_inside_the_doubles_sidelines() -> None:
    lines = {line.name: line for line in court_markings()}
    assert np.isclose(lines["singles_left"].p0[0], -4.115)
    assert np.isclose(lines["singles_right"].p0[0], 4.115)


def test_service_lines_span_only_the_singles_width() -> None:
    lines = {line.name: line for line in court_markings()}
    for name in ("service_near", "service_far"):
        assert np.isclose(abs(lines[name].p1[0] - lines[name].p0[0]), 8.23)


def test_centre_service_line_runs_between_the_service_lines() -> None:
    lines = {line.name: line for line in court_markings()}
    centre = lines["centre_service"]
    assert np.isclose(centre.p0[0], 0.0)
    assert np.isclose(centre.p1[0], 0.0)
    assert np.isclose(abs(centre.p1[1] - centre.p0[1]), 2 * 6.40)


def test_court_keypoints_has_fourteen_named_intersections() -> None:
    kps = court_keypoints()
    assert len(kps) == 14
    assert all(isinstance(kp, CourtKeypoint) for kp in kps)
    names = [kp.name for kp in kps]
    assert names[:4] == [
        "baseline_far_left",
        "baseline_far_right",
        "baseline_near_left",
        "baseline_near_right",
    ]
    by_name = {kp.name: kp.xy_m for kp in kps}
    assert np.allclose(by_name["baseline_far_left"], (-5.485, 11.885))
    assert np.allclose(by_name["service_near_left"], (-4.115, -6.40))
    assert np.allclose(by_name["centre_near"], (0.0, -6.40))

