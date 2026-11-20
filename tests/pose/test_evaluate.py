"""Tests for player matching and the S2 acceptance metrics."""

import math

import numpy as np
import pytest

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.detect.base import PersonObservation
from tennis_analytics.pose.evaluate import (
    ANKLE_RATE_MIN,
    DETECTION_RATE_MIN,
    ERROR_MEDIAN_MAX_M,
    ERROR_P90_MAX_M,
    FrameReport,
    PlayerMeasurement,
    VideoSummary,
    match_frames,
    passes,
    summarise,
)
from tennis_analytics.pose.feet_annotation import AnnotatedPlayer, FeetAnnotation, contact_from_feet

VIDEO = "clip-60p.mp4"


def _cal() -> Calibration:
    # court metre (x, y) -> pixel (100x, 100y), no distortion
    return Calibration(
        H=np.array([[100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 1.0]]),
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
    far = _truth("2", (1500.0, 900.0))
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


def test_p90_uses_the_agreed_percentile_of_the_error_list() -> None:
    players_a = tuple(_measured(i, 0.1 * (i + 1)) for i in range(5))
    players_b = tuple(_measured(i + 5, 0.1 * (i + 6)) for i in range(5))
    reports = [
        FrameReport(VIDEO, 1.0, players_a, 0, 0),
        FrameReport(VIDEO, 2.0, players_b, 0, 0),
    ]
    (summary,) = summarise(reports)
    errors = sorted(p.error_m for p in players_a + players_b)
    assert errors == [pytest.approx(value) for value in [0.1 * i for i in range(1, 11)]]
    assert summary.error_p90_m == pytest.approx(errors[math.ceil(0.9 * len(errors)) - 1])
    assert summary.error_p90_m == pytest.approx(0.9)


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
