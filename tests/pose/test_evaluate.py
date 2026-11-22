"""Tests for player matching and the S2 acceptance metrics."""


import numpy as np
import pytest

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.geometry import HALF_LENGTH_M, HALF_WIDTH_M
from tennis_analytics.detect.base import PersonObservation
from tennis_analytics.pose.evaluate import (
    ANKLE_CONF_MIN,
    ANKLE_RATE_MIN,
    BBOX_EXPAND_RATIO,
    COURT_MARGIN_X_M,
    COURT_MARGIN_Y_M,
    DETECTION_RATE_MIN,
    ERROR_MEDIAN_MAX_M,
    ERROR_P90_MAX_M,
    FrameReport,
    PlayerMeasurement,
    VideoSummary,
    candidate_court_point,
    match_frames,
    passes,
    summarise,
    within_court_zone,
)
from tennis_analytics.pose.feet_annotation import AnnotatedPlayer, FeetAnnotation, contact_from_feet

VIDEO = "clip-60p.mp4"


def _cal(scale: float = 100.0) -> Calibration:
    # court metre (x, y) -> pixel (scale*x, scale*y), no distortion
    return Calibration(
        H=np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]]),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1],
        k1=0.0,
        image_shape=(1080, 1920),
    )


def _truth(label: str, contact_px: tuple[float, float], *, fully: bool = True) -> AnnotatedPlayer:
    feet = (contact_px,)
    return AnnotatedPlayer(
        label=label,
        feet_px=feet,
        contact_px=contact_from_feet(feet),
        fully_in_frame=fully,
        both_feet_visible=False,
    )


def _annotation(*players: AnnotatedPlayer, t_s: float = 1.0) -> FeetAnnotation:
    return FeetAnnotation(
        video=VIDEO,
        frame_time_s=t_s,
        frame_index=60,
        image_shape=(1080, 1920),
        shot_start_s=0.0,
        shot_end_s=10.0,
        players=players,
    )


def _obs(
    truth_px: tuple[float, float],
    contact_m: tuple[float, float] | None,
    *,
    ankle_conf: float = 0.9,
    contact_conf: float = 0.8,
) -> PersonObservation:
    u, v = truth_px
    return PersonObservation(
        bbox_px=(u - 10.0, v - 110.0, u + 10.0, v + 10.0),
        key_px={"left_ankle": (u, v - 20.0), "right_ankle": (u + 4.0, v - 20.0)},
        key_conf={"left_ankle": ankle_conf, "right_ankle": ankle_conf},
        contact_px=(u, v),
        contact_m=contact_m,
        contact_conf=contact_conf,
        confidence=0.8,
        backend="stub",
    )


def _one_player_frame(**kwargs) -> tuple[list, dict, dict]:
    player = _truth("1", (100.0, 100.0))
    annotation = _annotation(player)
    observation = _obs((100.0, 100.0), (1.0, 1.0), **kwargs)
    return [annotation], {1.0: [observation]}, {1.0: _cal()}


def test_error_is_the_metric_distance_between_truth_and_output() -> None:
    truth = _truth("1", (100.0, 100.0))
    annotation = _annotation(truth)
    obs = _obs((100.0, 100.0), (1.0, 1.5))
    reports = match_frames([annotation], {1.0: [obs]}, {1.0: _cal()})
    (player,) = reports[0].players
    assert player.detected
    assert player.error_m == pytest.approx(0.5)
    (summary,) = summarise(reports)
    assert summary.error_median_m == pytest.approx(0.5)


def test_missed_player_counts_against_detection_rate_only() -> None:
    near = _truth("1", (100.0, 100.0))
    # (700, 900) px -> (7, 9) m: inside the court, so the margin rule keeps
    # this player in the denominator.
    far = _truth("2", (700.0, 900.0))
    annotation = _annotation(near, far)
    obs = _obs((100.0, 100.0), (1.0, 1.0))
    reports = match_frames([annotation], {1.0: [obs]}, {1.0: _cal()})
    players = {player.label: player for player in reports[0].players}
    assert players["1"].detected and players["1"].error_m is not None
    assert not players["2"].detected and players["2"].error_m is None
    (summary,) = summarise(reports)
    assert summary.detection_rate == pytest.approx(0.5)
    assert summary.error_median_m == pytest.approx(0.0, abs=1e-9)


def test_player_not_fully_in_frame_leaves_the_denominator() -> None:
    a = _truth("1", (100.0, 100.0))
    b = _truth("2", (200.0, 200.0))
    c = _truth("3", (1500.0, 900.0), fully=False)
    annotation = _annotation(a, b, c)
    obs = [_obs((100.0, 100.0), (1.0, 1.0)), _obs((200.0, 200.0), (2.0, 2.0))]
    reports = match_frames([annotation], {1.0: obs}, {1.0: _cal()})
    (summary,) = summarise(reports)
    assert summary.n_annotated == 3
    assert summary.n_scored == 2
    assert summary.detection_rate == pytest.approx(1.0)


def test_one_bbox_covering_two_players_marks_both_shared() -> None:
    a = _truth("1", (100.0, 100.0))
    b = _truth("2", (120.0, 100.0))
    annotation = _annotation(a, b)
    merged = PersonObservation(
        bbox_px=(80.0, -10.0, 140.0, 110.0),
        key_px={},
        key_conf={},
        contact_px=(110.0, 100.0),
        contact_m=(1.1, 1.0),
        contact_conf=0.5,
        confidence=0.9,
        backend="stub",
    )
    reports = match_frames([annotation], {1.0: [merged]}, {1.0: _cal()})
    assert all(player.detected and player.shared for player in reports[0].players)
    (summary,) = summarise(reports)
    assert summary.detection_rate == pytest.approx(1.0)
    assert summary.shared_count == 1


def test_umpire_outside_the_court_margin_is_off_court_spurious() -> None:
    players = _annotation(_truth("1", (100.0, 100.0)), _truth("2", (200.0, 200.0)))
    umpire = PersonObservation(
        bbox_px=(1000.0, 500.0, 1040.0, 700.0),
        key_px={},
        key_conf={},
        contact_px=(1020.0, 700.0),
        contact_m=(10.2, 7.0),
        contact_conf=0.9,
        confidence=0.9,
        backend="stub",
    )
    obs = [
        _obs((100.0, 100.0), (1.0, 1.0)),
        _obs((200.0, 200.0), (2.0, 2.0)),
        umpire,
    ]
    reports = match_frames([players], {1.0: obs}, {1.0: _cal()})
    assert reports[0].unmatched_off_court == 1
    assert reports[0].unmatched_on_court == 0
    (summary,) = summarise(reports)
    assert summary.detection_rate == pytest.approx(1.0)
    assert summary.spurious_off_court == 1
    assert summary.spurious_on_court == 0


def test_low_contact_confidence_is_still_counted_as_detected() -> None:
    annotation, observations, cals = _one_player_frame(contact_conf=0.05)
    reports = match_frames(annotation, observations, cals)
    (player,) = reports[0].players
    assert player.detected
    assert player.error_m is not None


def test_detection_without_contact_is_detected_without_error() -> None:
    annotation = _annotation(_truth("1", (100.0, 100.0)))
    blind = PersonObservation(
        bbox_px=(90.0, -10.0, 110.0, 110.0),
        key_px={},
        key_conf={},
        contact_px=None,
        contact_m=None,
        contact_conf=0.0,
        confidence=0.7,
        backend="stub",
    )
    reports = match_frames([annotation], {1.0: [blind]}, {1.0: _cal()})
    (player,) = reports[0].players
    assert player.detected
    assert player.error_m is None
    (summary,) = summarise(reports)
    assert summary.error_median_m is None


def test_ankle_below_confidence_threshold_is_not_visible() -> None:
    annotation, low_obs, cals = _one_player_frame(ankle_conf=0.29)
    (player,) = match_frames(annotation, low_obs, cals)[0].players
    assert player.ankle_visible is False
    annotation, good_obs, cals = _one_player_frame(ankle_conf=0.31)
    (player,) = match_frames(annotation, good_obs, cals)[0].players
    assert player.ankle_visible is True


def _measured(i: int, error_m: float) -> PlayerMeasurement:
    return PlayerMeasurement(
        video=VIDEO,
        frame_time_s=float(i),
        label=str(i),
        detected=True,
        error_m=error_m,
        ankle_visible=True,
        shared=False,
        in_denominator=True,
    )


def test_p90_is_the_ceil_ten_percent_th_from_the_top() -> None:
    """Design §2: at 40 errors it is the 4th from the top — the
    ceil(10 %)-th largest. The nearest-rank ceil(90 %) reading would be one
    place more lenient at n=40, which can flip the acceptance verdict."""
    players_a = tuple(_measured(i, 0.1 * (i + 1)) for i in range(5))
    players_b = tuple(_measured(i + 5, 0.1 * (i + 6)) for i in range(5))
    reports = [
        FrameReport(VIDEO, 1.0, players_a, 0, 0),
        FrameReport(VIDEO, 2.0, players_b, 0, 0),
    ]
    (summary,) = summarise(reports)
    # errors 0.1 .. 1.0, n=10 -> ceil(0.1*10)=1 -> the largest value.
    assert summary.error_p90_m == pytest.approx(1.0)
    assert summary.error_p90_m != pytest.approx(0.9)  # the nearest-rank reading


def test_p90_at_the_acceptance_size_is_the_fourth_from_the_top() -> None:
    players = tuple(_measured(i, 0.1 * (i + 1)) for i in range(40))
    reports = [FrameReport(VIDEO, 1.0, players, 0, 0)]
    (summary,) = summarise(reports)
    errors = sorted(0.1 * (i + 1) for i in range(40))
    assert summary.error_p90_m == pytest.approx(errors[36])  # ascending 37th
    assert summary.error_p90_m == pytest.approx(3.7)
    assert summary.error_p90_m != pytest.approx(3.6)  # the lenient reading


def _summary(**overrides) -> VideoSummary:
    fields = {
        "video": VIDEO,
        "n_annotated": 40,
        "n_scored": 40,
        "detection_rate": 1.0,
        "error_median_m": 0.3,
        "error_p90_m": 0.8,
        "ankle_rate": 1.0,
        "spurious_on_court": 0,
        "spurious_off_court": 0,
        "shared_count": 0,
    }
    fields.update(overrides)
    return VideoSummary(**fields)


def test_passes_requires_all_three_thresholds_for_one_video() -> None:
    assert passes(_summary())
    assert not passes(_summary(detection_rate=DETECTION_RATE_MIN - 0.01))
    assert not passes(_summary(error_median_m=ERROR_MEDIAN_MAX_M + 0.01))
    assert not passes(_summary(error_p90_m=ERROR_P90_MAX_M + 0.01))
    assert not passes(_summary(ankle_rate=ANKLE_RATE_MIN - 0.01))
    assert not passes(_summary(error_median_m=None, error_p90_m=None))


def test_thresholds_are_the_agreed_numbers() -> None:
    """The human-set acceptance numbers; changing one must break this test."""
    assert DETECTION_RATE_MIN == 0.95
    assert ERROR_MEDIAN_MAX_M == 0.5
    assert ERROR_P90_MAX_M == 1.0
    assert ANKLE_RATE_MIN == 0.9
    assert ANKLE_CONF_MIN == 0.3
    assert BBOX_EXPAND_RATIO == 0.05
    assert COURT_MARGIN_X_M == 2.0
    assert COURT_MARGIN_Y_M == 5.5


def test_bbox_padding_is_five_percent_of_height_not_width() -> None:
    # 40 px wide, 200 px tall bbox -> pad = 10 px. Five percent of the width
    # would be 2 px and must NOT be what expands the box.
    annotation = _annotation(
        _truth("1", (100.0, 308.0)),  # 8 px below the bottom edge: inside pad
        _truth("2", (129.0, 200.0)),  # 9 px right of the edge: inside pad
        _truth("3", (100.0, 315.0)),  # 15 px below: outside pad
    )
    tall = PersonObservation(
        bbox_px=(80.0, 100.0, 120.0, 300.0),
        key_px={},
        key_conf={},
        contact_px=(100.0, 300.0),
        contact_m=(1.0, 3.0),
        contact_conf=0.8,
        confidence=0.8,
        backend="stub",
    )
    reports = match_frames([annotation], {1.0: [tall]}, {1.0: _cal()})
    players = {player.label: player for player in reports[0].players}
    assert players["1"].detected and players["2"].detected
    assert not players["3"].detected


def test_confidence_tie_breaks_on_contact_confidence() -> None:
    """Equal detection confidence must not fall through to list order."""
    annotation = _annotation(_truth("1", (100.0, 100.0)))
    far = _obs((100.0, 100.0), (5.0, 5.0), contact_conf=0.3)
    near = _obs((100.0, 100.0), (1.0, 1.0), contact_conf=0.9)
    reports = match_frames([annotation], {1.0: [far, near]}, {1.0: _cal()})
    (player,) = reports[0].players
    assert player.error_m == pytest.approx(0.0)


def test_unprojectable_detection_maps_to_off_court_instead_of_crashing() -> None:
    # A homography whose third row is zero sends every pixel to the horizon;
    # the projection raises and the evaluation must survive it.
    horizon_cal = Calibration(
        H=np.array([[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 0.0]]),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1],
        k1=0.0,
        image_shape=(1080, 1920),
    )
    annotation = _annotation(_truth("1", (100.0, 100.0)))
    ghost = PersonObservation(
        bbox_px=(90.0, 190.0, 110.0, 210.0),
        key_px={},
        key_conf={},
        contact_px=None,
        contact_m=None,
        contact_conf=0.0,
        confidence=0.9,
        backend="stub",
    )
    reports = match_frames([annotation], {1.0: [ghost]}, {1.0: horizon_cal})
    assert reports[0].unmatched_off_court == 1
    assert reports[0].unmatched_on_court == 0
    (player,) = reports[0].players
    assert not player.detected
    (summary,) = summarise(reports)
    assert summary.detection_rate == pytest.approx(0.0)


def test_missing_observations_for_an_annotated_frame_is_an_error() -> None:
    """Silently scoring a frame as all-missed would fake an acceptance run."""
    annotation = _annotation(_truth("1", (100.0, 100.0)))
    with pytest.raises(KeyError):
        match_frames([annotation], {}, {1.0: _cal()})


def test_annotation_and_calibration_image_shape_must_match() -> None:
    annotation = _annotation(_truth("1", (100.0, 100.0)))
    wrong_size = Calibration(
        H=np.array([[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 1.0]]),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1],
        k1=0.0,
        image_shape=(2160, 3840),
    )
    with pytest.raises(ValueError, match="image_shape"):
        match_frames([annotation], {1.0: []}, {1.0: wrong_size})


def test_truth_outside_the_court_margin_leaves_the_denominator() -> None:
    # (1500, 900) px -> (15, 9) m: 7.5 m outside the sideline, a spectator.
    annotation = _annotation(_truth("1", (100.0, 100.0)), _truth("2", (1500.0, 900.0)))
    obs = _obs((100.0, 100.0), (1.0, 1.0))
    reports = match_frames([annotation], {1.0: [obs]}, {1.0: _cal()})
    players = {player.label: player for player in reports[0].players}
    assert players["2"].in_denominator is False
    (summary,) = summarise(reports)
    assert summary.n_annotated == 2
    assert summary.n_scored == 1
    assert summary.detection_rate == pytest.approx(1.0)


def test_player_zone_reaches_five_and_a_half_metres_past_the_baselines_two_at_sides() -> None:
    """Measured revision of 2026-11-22 (+5.5 m ends, +2 m sides, human-approved).

    sample2's far-back waiting players project at y = 16.35/16.65 m (truth)
    and their detections reach 17.03 m once the drift correction is composed
    on - inside a +5.5 m end margin (|y| ≤ 17.385) though outside the older
    +5 m. The nearest non-player in the sideline band sits at y = 28.9 m
    (sample1 t=164) and the sample2 spectators at y ≥ 37.5 m, so they all
    stay out. The end-zone observations must also be match candidates, not
    off-court spurious.
    """
    cal = _cal(scale=60.0)
    annotation = _annotation(
        _truth("1", (78.6, 999.0)),  # sample2 t=82 GT (1.31, 16.65) m
        _truth("2", (447.0, 46.0)),  # spectator band (7.45, 0.77): inside x, fine
        _truth("3", (342.0, 1068.6)),  # (5.7, 17.81) m: beyond +5.5 m, stays out
    )
    obs_far = _obs((78.6, 1006.4), (1.284, 16.774))  # t=82 detection metres
    obs_spectator = _obs((447.0, 2274.6), (7.45, 37.91))  # y = 37.9 m: out
    reports = match_frames([annotation], {1.0: [obs_far, obs_spectator]}, {1.0: cal})
    players = {player.label: player for player in reports[0].players}
    assert players["1"].in_denominator
    assert players["1"].detected
    assert players["3"].in_denominator is False
    (report,) = reports
    assert report.unmatched_off_court == 1  # the 37.9 m spectator is spurious off-court
    assert report.unmatched_on_court == 0


def test_within_court_zone_boundaries_are_inclusive() -> None:
    end_edge = HALF_LENGTH_M + COURT_MARGIN_Y_M
    side_edge = HALF_WIDTH_M + COURT_MARGIN_X_M
    assert within_court_zone((0.0, end_edge))  # exactly the 5.5 m end boundary
    assert within_court_zone((side_edge, 0.0))  # exactly the 2 m side boundary
    assert not within_court_zone((0.0, end_edge + 0.01))
    assert not within_court_zone((side_edge + 0.01, 0.0))


def test_candidate_court_point_falls_back_to_the_bbox_bottom() -> None:
    """The public helper the overlay drawing uses to place a detection."""
    cal = _cal(scale=100.0)
    blind = PersonObservation(
        bbox_px=(90.0, -10.0, 110.0, 110.0),
        key_px={},
        key_conf={},
        contact_px=None,
        contact_m=None,
        contact_conf=0.0,
        confidence=0.7,
        backend="stub",
    )
    assert candidate_court_point(blind, cal) == pytest.approx((1.0, 1.1))


def test_player_measurement_records_the_matched_observation_index() -> None:
    """Rendering looks the error up per detection, so the match must name it."""
    annotation = _annotation(_truth("1", (100.0, 100.0)), _truth("2", (700.0, 900.0)))
    obs_a = _obs((100.0, 100.0), (1.0, 1.0))
    obs_b = _obs((700.0, 900.0), (7.0, 9.0))
    reports = match_frames([annotation], {1.0: [obs_a, obs_b]}, {1.0: _cal()})
    players = {player.label: player for player in reports[0].players}
    assert players["1"].obs_index == 0
    assert players["2"].obs_index == 1
    reports = match_frames([annotation], {1.0: [obs_a]}, {1.0: _cal()})
    players = {player.label: player for player in reports[0].players}
    assert players["2"].obs_index is None


def test_two_annotation_files_for_one_frame_time_are_rejected() -> None:
    first = _annotation(_truth("1", (100.0, 100.0)))
    second = _annotation(_truth("2", (700.0, 900.0)))
    with pytest.raises(ValueError, match="duplicate"):
        match_frames([first, second], {1.0: []}, {1.0: _cal()})


def test_median_of_two_errors_is_the_average_of_the_middle_pair() -> None:
    reports = [
        FrameReport(VIDEO, 1.0, (_measured(0, 0.2), _measured(1, 0.8)), 0, 0),
    ]
    (summary,) = summarise(reports)
    assert summary.error_median_m == pytest.approx(0.5)
    assert summary.error_p90_m == pytest.approx(0.8)


def test_runs_of_one_video_are_summarised_apart() -> None:
    """The 60 fps and 30 fps runs must never merge into one verdict."""
    reports = [
        FrameReport(VIDEO, 1.0, (_measured(0, 0.1),), 0, 0, run="60fps"),
        FrameReport(VIDEO, 1.0, (_measured(0, 0.9),), 0, 0, run="30fps"),
    ]
    summaries = summarise(reports)
    assert [summary.run for summary in summaries] == ["30fps", "60fps"]
    assert summaries[0].error_median_m == pytest.approx(0.9)
    assert summaries[1].error_median_m == pytest.approx(0.1)


def test_summary_reports_the_error_sample_size() -> None:
    missed = PlayerMeasurement(
        video=VIDEO,
        frame_time_s=0.0,
        label="missed",
        detected=False,
        error_m=None,
        ankle_visible=None,
        shared=False,
        in_denominator=True,
    )
    reports = [FrameReport(VIDEO, 1.0, (_measured(0, 0.1), missed), 0, 0)]
    (summary,) = summarise(reports)
    assert summary.n_scored == 2
    assert summary.n_errors == 1
    assert passes(_summary(n_errors=1))


def test_overlapping_boxes_prefer_closer_foot_over_higher_confidence() -> None:
    """A tall near-side bbox covering a far-side truth must not steal the match."""
    far_truth = _truth("3", (100.0, 120.0))
    far_obs = PersonObservation(
        bbox_px=(85.0, 60.0, 115.0, 122.0),
        key_px={},
        key_conf={},
        contact_px=(100.0, 121.0),
        contact_m=(1.0, 10.0),
        contact_conf=0.8,
        confidence=0.45,
        backend="stub",
    )
    near_obs = PersonObservation(
        bbox_px=(70.0, 100.0, 130.0, 320.0),
        key_px={},
        key_conf={},
        contact_px=(100.0, 315.0),
        contact_m=(1.0, -5.0),
        contact_conf=0.9,
        confidence=0.92,
        backend="stub",
    )
    annotation = _annotation(far_truth)
    reports = match_frames([annotation], {1.0: [near_obs, far_obs]}, {1.0: _cal()})
    (player,) = reports[0].players
    assert player.detected
    # Must match far_obs (truth_m=(1.0, 1.2) vs far_obs=(1.0, 10.0)), NOT near_obs (-5.0)
    assert player.error_m == pytest.approx(8.8)
