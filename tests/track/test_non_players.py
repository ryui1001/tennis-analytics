"""Tests for the stationary non-player filter.

Crowd, umpires and ball kids sit or stand in one spot for tens of seconds
just outside the court lines, inside the S2 court-zone margin - so they pass
the frozen zone gate and pollute the anchor search and reacquisition. The
filter drops detections that hold one tight spot for long, and never touches
observations inside the lines (players own the court) or short clips.
"""

from tennis_analytics.track.non_players import filter_stationary_non_players
from tennis_analytics.track.observation import AppearanceSample, TrackObservation

_KIT = AppearanceSample(
    height_m=1.60,
    width_m=0.40,
    shirt_hsv=(30.0, 60.0, 60.0),
    short_hsv=(0.0, 0.0, 40.0),
    shoe_hsv=(90.0, 50.0, 50.0),
)


def _obs(t_s: float, x_m: float, y_m: float, det_index: int = 0) -> TrackObservation:
    return TrackObservation(
        t_s=t_s,
        det_index=det_index,
        shot_start_s=0.0,
        contact_m=(x_m, y_m),
        confidence=0.7,
        contact_conf=0.7,
        appearance=_KIT,
    )


def test_empty_input_passes_through() -> None:
    kept, dropped = filter_stationary_non_players([])
    assert kept == []
    assert dropped == 0


def test_short_observation_sets_pass_through() -> None:
    """Under 10 s of evidence nobody can be called a non-player."""
    observations = [_obs(0.5 * k, 6.5, 14.0) for k in range(20)]  # span 9.5 s

    kept, dropped = filter_stationary_non_players(observations)

    assert kept == observations
    assert dropped == 0


def test_long_stationary_detection_outside_the_lines_is_dropped() -> None:
    """A spectator holding one spot outside the lines for 20 s is not a player."""
    observations = [_obs(0.5 * k, 6.5, 14.0) for k in range(40)]  # span 19.5 s

    kept, dropped = filter_stationary_non_players(observations)

    assert kept == []
    assert dropped == 40


def test_stationary_observations_inside_the_lines_are_kept() -> None:
    """Players stand still between rallies: the court interior is never judged."""
    observations = [_obs(0.5 * k, 2.0, 3.0) for k in range(40)]

    kept, dropped = filter_stationary_non_players(observations)

    assert kept == observations
    assert dropped == 0


def test_moving_detections_are_kept() -> None:
    """A ball kid walking the fence line is not stationary, even over 20 s."""
    observations = [_obs(0.5 * k, 6.0 + 0.3 * k, 14.0) for k in range(40)]

    kept, dropped = filter_stationary_non_players(observations)

    assert kept == observations
    assert dropped == 0


def test_sparse_flicker_at_one_spot_is_not_enough_evidence() -> None:
    """Four hits over 20 s at one place: too few samples to call anyone out."""
    observations = [_obs(6.0 * k, 6.5, 14.0) for k in range(4)]

    kept, dropped = filter_stationary_non_players(observations)

    assert kept == observations
    assert dropped == 0


def test_mixed_crowd_and_players_drop_only_the_crowd() -> None:
    crowd = [_obs(0.5 * k, 6.5, 14.0, det_index=9) for k in range(40)]
    players = [_obs(0.5 * k, 2.0 + 0.1 * k, -3.0) for k in range(40)]

    kept, dropped = filter_stationary_non_players([*players, *crowd])

    assert dropped == 40
    assert kept == players
