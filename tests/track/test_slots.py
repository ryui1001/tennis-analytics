"""Tests for the four-slot state machine `track/slots.py`.

The state machine owns what assignment (Task 7) leaves open: what becomes of a
slot nothing matched (predict, then lose it after ``PREDICT_MAX_S`` seconds),
what becomes of a lost player who shows up again (bring them back, or report
the ambiguity instead of forcing a swap), and whether all four players crossed
``y = 0`` together (an end switch).

Every window is in seconds and every distance in metres. Players 1-2 are one
pair and 3-4 the other: an observation that both members of a pair could claim
within ``AMBIGUITY_SCORE_MARGIN`` is reported as ambiguous, never asserted.
"""

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np
import pytest

from tennis_analytics.track.anchor import SlotInit
from tennis_analytics.track.assoc import DEFAULT_MAHALANOBIS_GATE, assign_slots
from tennis_analytics.track.features import team_appearance_distance
from tennis_analytics.track.kalman import KalmanState, init_kalman, mahalanobis_distance
from tennis_analytics.track.observation import AppearanceSample, TrackObservation
from tennis_analytics.track.slots import (
    AMBIGUITY_SCORE_MARGIN,
    END_SWITCH_MAX_DURATION_S,
    MAX_PLAYER_SPEED_M_S,
    PREDICT_MAX_S,
    STATE_LOST,
    STATE_PREDICTED,
    STATE_TRACKED,
    PlayerSlot,
    advance_slots,
    apply_assignment,
    detect_end_switch,
    reacquire_lost_slots,
    slots_from_anchor,
)

STEP_S = 1.0 / 30.0  # the §8 confirmed 30 fps-equivalent output grid


def _appearance(
    shoe: tuple[float, float, float] = (200.0, 120.0, 90.0),
    height_m: float = 1.70,
) -> AppearanceSample:
    return AppearanceSample(
        height_m=height_m,
        width_m=0.45,
        shirt_hsv=(10.0, 100.0, 100.0),
        short_hsv=(200.0, 100.0, 100.0),
        shoe_hsv=shoe,
    )


_KIT_A = ((10.0, 200.0, 220.0), (200.0, 200.0, 80.0))
_KIT_B = ((90.0, 60.0, 120.0), (45.0, 240.0, 200.0))
_SHOE_LIGHT = (200.0, 120.0, 90.0)
_SHOE_DARK = (20.0, 20.0, 20.0)


def _kit(
    shirt: tuple[float, float, float],
    short: tuple[float, float, float],
    *,
    shoe: tuple[float, float, float] = _SHOE_LIGHT,
    height_m: float = 1.70,
    width_m: float = 0.45,
) -> AppearanceSample:
    return AppearanceSample(
        height_m=height_m,
        width_m=width_m,
        shirt_hsv=shirt,
        short_hsv=short,
        shoe_hsv=shoe,
    )


def _observation(
    x_m: float | None,
    y_m: float | None,
    *,
    det_index: int = 0,
    confidence: float = 0.9,
    contact_conf: float = 0.8,
    appearance: AppearanceSample | None = None,
) -> TrackObservation:
    contact = None if x_m is None or y_m is None else (x_m, y_m)
    return TrackObservation(
        t_s=1.0,
        det_index=det_index,
        shot_start_s=0.0,
        contact_m=contact,
        confidence=confidence,
        contact_conf=contact_conf,
        appearance=appearance if appearance is not None else _appearance(),
    )


def _moving_state(x_m: float, y_m: float, vx_m_s: float = 0.0) -> KalmanState:
    state = init_kalman(x_m, y_m)
    mean = state.mean.copy()
    mean[2] = vx_m_s
    return KalmanState(mean=mean, covariance=state.covariance)


def _slot(
    slot_id: int,
    x_m: float = 0.0,
    y_m: float = 0.0,
    *,
    team: str | None = None,
    vx_m_s: float = 0.0,
    track_state: str = STATE_TRACKED,
    time_since_update_s: float = 0.0,
    confidence: float = 1.0,
    last_observation: TrackObservation | None = None,
) -> PlayerSlot:
    """Slot ``slot_id`` is player ``slot_id + 1``; players 1-2 are team A."""
    return PlayerSlot(
        slot_id=slot_id,
        player_id=slot_id + 1,
        team=team if team is not None else ("A" if slot_id < 2 else "B"),
        state=_moving_state(x_m, y_m, vx_m_s),
        track_state=track_state,
        time_since_update_s=time_since_update_s,
        last_observation=_observation(x_m, y_m, det_index=slot_id)
        if last_observation is None
        else last_observation,
        confidence=confidence,
    )


def _lost_slot(slot_id: int, x_m: float = 0.0, y_m: float = 0.0) -> PlayerSlot:
    return _slot(slot_id, x_m, y_m, track_state=STATE_LOST, time_since_update_s=2.0)


def _team_b() -> list[PlayerSlot]:
    """The two team B players, parked out of every pair's way."""
    return [_slot(2, -6.0, 6.0), _slot(3, 6.0, 6.0)]


def _slot_init(slot_id: int, x_m: float, y_m: float, *, vx_m_s: float = 0.0) -> SlotInit:
    return SlotInit(
        slot_id=slot_id,
        player_id=slot_id + 1,
        team="A" if slot_id < 2 else "B",
        initial_state=_moving_state(x_m, y_m, vx_m_s),
        initial_observation=_observation(x_m, y_m, det_index=slot_id),
    )


def _anchor_inits() -> list[SlotInit]:
    return [
        _slot_init(0, -2.0, -4.0, vx_m_s=0.5),
        _slot_init(1, 2.0, -5.0),
        _slot_init(2, -1.0, 4.0),
        _slot_init(3, 3.0, 5.0),
    ]


def _positions(slots: list[PlayerSlot]) -> list[tuple[float, float]]:
    return [(float(s.state.mean[0]), float(s.state.mean[1])) for s in slots]


def _states(slots: list[PlayerSlot]) -> list[str]:
    return [s.track_state for s in slots]


# --------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------


def test_the_state_machine_windows_are_the_confirmed_design_values() -> None:
    assert PREDICT_MAX_S == 1.6
    assert AMBIGUITY_SCORE_MARGIN == 0.15
    assert END_SWITCH_MAX_DURATION_S == 60.0
    assert (STATE_TRACKED, STATE_PREDICTED, STATE_LOST) == ("tracked", "predicted", "lost")


# --------------------------------------------------------------------------
# slots_from_anchor
# --------------------------------------------------------------------------


def test_the_anchor_starts_four_tracked_slots_at_full_confidence() -> None:
    slots = slots_from_anchor(_anchor_inits())

    assert [(s.slot_id, s.player_id, s.team) for s in slots] == [
        (0, 1, "A"),
        (1, 2, "A"),
        (2, 3, "B"),
        (3, 4, "B"),
    ]
    assert _states(slots) == [STATE_TRACKED] * 4
    assert [s.time_since_update_s for s in slots] == [0.0, 0.0, 0.0, 0.0]
    assert [s.confidence for s in slots] == [1.0, 1.0, 1.0, 1.0]
    assert [s.ambiguous_with for s in slots] == [None, None, None, None]


def test_the_anchor_state_and_observation_are_adopted_unchanged() -> None:
    inits = _anchor_inits()

    slots = slots_from_anchor(inits)

    assert np.array_equal(slots[0].state.mean, inits[0].initial_state.mean)
    assert np.array_equal(slots[2].state.covariance, inits[2].initial_state.covariance)
    assert slots[3].last_observation is inits[3].initial_observation


# --------------------------------------------------------------------------
# advance_slots
# --------------------------------------------------------------------------


def test_advancing_carries_the_position_along_the_velocity_for_dt_seconds() -> None:
    slots = [_slot(0, 0.0, 0.0, vx_m_s=3.0)]

    advanced = advance_slots(slots, 1.0)

    assert _positions(advanced) == [(3.0, 0.0)]
    assert _states(advanced) == [STATE_PREDICTED]


def test_a_negative_dt_rewinds_the_position_for_the_backwards_scan() -> None:
    slots = [_slot(0, 0.0, 0.0, vx_m_s=3.0)]

    rewound = advance_slots(slots, -1.0)

    assert _positions(rewound) == [(-3.0, 0.0)]
    assert _states(rewound) == [STATE_PREDICTED]


def test_the_clock_ages_by_the_elapsed_seconds_whichever_way_the_scan_runs() -> None:
    slots = [_slot(0, 0.0, 0.0, time_since_update_s=0.3), _slot(1, 1.0, 1.0)]

    forward = advance_slots(slots, 0.4)
    backward = advance_slots(forward, -0.2)

    assert [s.time_since_update_s for s in forward] == pytest.approx([0.7, 0.4])
    assert [s.time_since_update_s for s in backward] == pytest.approx([0.9, 0.6])


def test_a_slot_stays_predicted_up_to_predict_max_and_is_lost_beyond_it() -> None:
    slots = [_slot(0, 0.0, 0.0, vx_m_s=4.0)]

    inside = advance_slots(slots, 1.5)
    past = advance_slots(inside, 0.2)

    assert _states(inside) == [STATE_PREDICTED]
    assert _states(past) == [STATE_LOST]


def test_going_lost_throws_the_velocity_away_and_keeps_the_position() -> None:
    slots = [_slot(0, 0.0, 0.0, vx_m_s=4.0)]

    lost = advance_slots(slots, PREDICT_MAX_S + 0.1)

    assert _states(lost) == [STATE_LOST]
    assert float(lost[0].state.mean[0]) == pytest.approx(4.0 * 1.7)
    assert float(lost[0].state.mean[2]) == pytest.approx(0.0)
    assert float(lost[0].state.mean[3]) == pytest.approx(0.0)


def test_a_lost_slot_is_never_extrapolated_further() -> None:
    slots = [_lost_slot(0, 0.0, 0.0)]

    advanced = advance_slots(slots, 1.0)

    assert _states(advanced) == [STATE_LOST]
    assert _positions(advanced) == [(0.0, 0.0)]
    assert [s.time_since_update_s for s in advanced] == [2.0]


def test_prediction_leaves_the_stored_confidence_and_ambiguity_alone() -> None:
    slots = [_slot(0, 0.0, 0.0, track_state=STATE_PREDICTED, confidence=0.6)]

    advanced = advance_slots(slots, 0.2)

    # The output layer decays display confidence; the state machine does not.
    assert advanced[0].confidence == pytest.approx(0.6)
    assert advanced[0].last_observation is slots[0].last_observation


def test_advance_does_not_modify_the_slots_it_is_given() -> None:
    slots = [_slot(0, 0.0, 0.0, vx_m_s=3.0)]

    advanced = advance_slots(slots, 1.0)

    assert _positions(slots) == [(0.0, 0.0)]
    assert _states(slots) == [STATE_TRACKED]
    assert advanced[0] is not slots[0]


# --------------------------------------------------------------------------
# apply_assignment
# --------------------------------------------------------------------------


def test_a_matched_slot_is_updated_tracked_and_its_clock_resets() -> None:
    slots = [_slot(0, 0.0, 0.0, vx_m_s=3.0, time_since_update_s=1.0)]
    observations = [_observation(1.0, 0.0, det_index=0, confidence=0.8, contact_conf=0.5)]

    assignment = assign_slots(slots, observations)
    updated = apply_assignment(slots, observations, assignment)

    assert assignment.matches == ((0, 0),)
    assert _states(updated) == [STATE_TRACKED]
    assert updated[0].time_since_update_s == 0.0
    assert updated[0].last_observation is observations[0]
    # Fused, not replaced: the state moves towards the measurement.
    assert 0.0 < float(updated[0].state.mean[0]) < 1.0


def test_a_clean_update_is_reported_at_the_observation_confidence() -> None:
    slots = [_slot(0, 0.0, 0.0)]
    observations = [_observation(0.0, 0.0, confidence=0.8, contact_conf=0.5)]

    updated = apply_assignment(slots, observations, assign_slots(slots, observations))

    assert updated[0].confidence == pytest.approx(0.8 * 0.5)
    assert updated[0].ambiguous_with is None


def test_an_unmatched_slot_falls_to_predicted_and_keeps_its_predicted_place() -> None:
    slots = [_slot(0, 0.0, 0.0), _slot(1, 5.0, 5.0)]
    observations = [_observation(0.1, 0.0, det_index=0)]  # one box, two slots

    assignment = assign_slots(slots, observations)
    updated = apply_assignment(slots, observations, assignment)

    assert assignment.unmatched_slots == (1,)
    assert _states(updated)[1] == STATE_PREDICTED
    assert float(updated[1].state.mean[0]) == pytest.approx(5.0)
    assert updated[1].last_observation is slots[1].last_observation


def test_a_shared_observation_never_updates_two_slots() -> None:
    slots = [_slot(0, 0.0, 0.0), _slot(1, 0.2, 0.0)]
    shared = [_observation(0.1, 0.0, det_index=0)]

    updated = apply_assignment(slots, shared, assign_slots(slots, shared))

    assert _states(updated).count(STATE_TRACKED) == 1
    assert _states(updated).count(STATE_PREDICTED) == 1


def test_an_assignment_does_not_reopen_a_lost_slot() -> None:
    slots = [_lost_slot(0, 0.0, 0.0), _slot(1, 1.0, 1.0)]
    observations = [_observation(1.0, 1.0, det_index=0)]

    assignment = assign_slots(slots, observations)
    updated = apply_assignment(slots, observations, assignment)

    assert assignment.matches == ((1, 0),)
    assert _states(updated) == [STATE_LOST, STATE_TRACKED]


def test_an_observation_without_contact_never_updates_a_slot() -> None:
    slots = [_slot(0, 0.0, 0.0)]
    observations = [_observation(None, None, det_index=0)]

    assignment = assign_slots(slots, observations)
    updated = apply_assignment(slots, observations, assignment)

    assert assignment.unmatched_observations == (0,)
    assert _states(updated) == [STATE_PREDICTED]
    assert updated[0].last_observation is slots[0].last_observation


def test_a_pair_contest_inside_the_margin_is_reported_ambiguous() -> None:
    # Players 1 and 2 are one pair and the box sits between them, so the two
    # assignment costs are within the margin: neither may be asserted.
    slots = [_slot(0, 0.0, 0.0), _slot(1, 0.1, 0.0)]
    observations = [_observation(0.02, 0.0, det_index=0, confidence=0.8, contact_conf=0.5)]

    assignment = assign_slots(slots, observations)
    updated = apply_assignment(slots, observations, assignment)

    winner = next(s for s in updated if s.track_state == STATE_TRACKED)
    loser = next(s for s in updated if s.track_state == STATE_PREDICTED)
    assert winner.ambiguous_with == loser.player_id
    assert winner.confidence == pytest.approx(0.8 * 0.5 * 0.5)


def test_a_contest_between_the_two_teams_is_not_an_ambiguity() -> None:
    # Same geometry, different teams: the kit colour already tells them apart.
    slots = [_slot(0, 0.0, 0.0, team="A"), _slot(1, 0.1, 0.0, team="B")]
    observations = [_observation(0.02, 0.0, det_index=0, confidence=0.8, contact_conf=0.5)]

    assignment = assign_slots(slots, observations)
    updated = apply_assignment(slots, observations, assignment)

    winner = next(s for s in updated if s.track_state == STATE_TRACKED)
    assert winner.ambiguous_with is None
    assert winner.confidence == pytest.approx(0.8 * 0.5)


def test_apply_assignment_does_not_modify_the_slots_it_is_given() -> None:
    slots = [_slot(0, 0.0, 0.0), _slot(1, 0.1, 0.0)]
    observations = [_observation(0.02, 0.0, det_index=0)]

    apply_assignment(slots, observations, assign_slots(slots, observations))

    assert _states(slots) == [STATE_TRACKED, STATE_TRACKED]
    assert [s.ambiguous_with for s in slots] == [None, None]


def test_an_unmatched_predicted_slot_has_its_velocity_damped() -> None:
    # A player nobody has seen for longer than the coasting window keeps the
    # Kalman position but loses part of the speed: a run that left the frame
    # is not still sprinting much later.
    slots = [_slot(0, 0.0, 0.0, vx_m_s=4.0, time_since_update_s=0.6), _slot(1, 5.0, 5.0)]
    observations = [_observation(5.0, 5.0, det_index=0)]  # only slot 1's box

    assignment = assign_slots(slots, observations)
    updated = apply_assignment(slots, observations, assignment)

    assert assignment.matches == ((1, 0),)
    assert _states(updated)[0] == STATE_PREDICTED
    assert float(updated[0].state.mean[2]) == pytest.approx(4.0 * 0.65)
    assert float(updated[0].state.mean[3]) == pytest.approx(0.0)
    # The damping scales the velocity only: the position stays where the
    # prediction left it.
    assert float(updated[0].state.mean[0]) == pytest.approx(0.0)
    assert float(updated[0].state.mean[1]) == pytest.approx(0.0)


def test_a_slot_unmatched_only_this_mesh_keeps_its_coasting_velocity() -> None:
    # Inside the coasting window the velocity must survive intact: an
    # occluded player has to reach their own box at the speed they left at,
    # or a shared-box encounter re-associates the pair onto the wrong ids.
    slots = [_slot(0, 0.0, 0.0, vx_m_s=4.0, time_since_update_s=0.1), _slot(1, 5.0, 5.0)]
    observations = [_observation(5.0, 5.0, det_index=0)]

    updated = apply_assignment(slots, observations, assign_slots(slots, observations))

    assert _states(updated)[0] == STATE_PREDICTED
    assert float(updated[0].state.mean[2]) == pytest.approx(4.0)


def test_the_coasting_window_constant_is_what_starts_the_damping(monkeypatch) -> None:
    # The named constant — not a hard-coded copy of it — decides when the
    # damping starts, so tuning it actually tunes the tracker.
    monkeypatch.setattr("tennis_analytics.track.slots._DAMP_AFTER_UNMATCHED_S", 0.0)
    slots = [_slot(0, 0.0, 0.0, vx_m_s=4.0, time_since_update_s=0.1), _slot(1, 5.0, 5.0)]
    observations = [_observation(5.0, 5.0, det_index=0)]

    updated = apply_assignment(slots, observations, assign_slots(slots, observations))

    assert float(updated[0].state.mean[2]) == pytest.approx(4.0 * 0.65)


def test_a_matched_slots_velocity_is_clamped_to_the_human_speed_limit() -> None:
    # A bogus association can leave the filter believing 6 m/s; no soft
    # tennis player runs that fast, so the fused state must not keep it.
    slot = _slot(0, 0.0, 0.0)
    mean = slot.state.mean.copy()
    mean[2], mean[3] = 4.8, 3.6  # |v| = 6.0 m/s
    slot.state = KalmanState(mean=mean, covariance=slot.state.covariance)
    observations = [_observation(1.0, 0.0, det_index=0)]

    updated = apply_assignment([slot], observations, assign_slots([slot], observations))

    assert _states(updated) == [STATE_TRACKED]
    vx_m_s = float(updated[0].state.mean[2])
    vy_m_s = float(updated[0].state.mean[3])
    assert math.hypot(vx_m_s, vy_m_s) == pytest.approx(MAX_PLAYER_SPEED_M_S)
    # Clamped along the direction, not zeroed: (4.8, 3.6) * 5/6 = (4.0, 3.0).
    assert vx_m_s == pytest.approx(4.0)
    assert vy_m_s == pytest.approx(3.0)


# --------------------------------------------------------------------------
# reacquire_lost_slots
# --------------------------------------------------------------------------


def test_a_reappearing_player_comes_back_under_the_same_id_and_team() -> None:
    # Player 1 has been lost at the origin; the pair-mate is tracked far away
    # and already has its own box, so the box at (0.1, 0) can only be player 1.
    slots = [_lost_slot(0, 0.0, 0.0), _slot(1, 4.0, 4.0), *_team_b()]
    candidate = _observation(0.1, 0.0, det_index=9)
    mesh = [_observation(4.0, 4.0, det_index=1), candidate]

    reacquired = reacquire_lost_slots(slots, [candidate], mesh)

    assert reacquired[0].track_state == STATE_TRACKED
    assert reacquired[0].player_id == 1
    assert reacquired[0].team == "A"
    assert reacquired[0].time_since_update_s == 0.0
    assert reacquired[0].ambiguous_with is None
    assert 0.0 < float(reacquired[0].state.mean[0]) < 0.1
    assert reacquired[0].last_observation is candidate
    assert reacquired[0].confidence == pytest.approx(0.9 * 0.8)


def test_a_box_a_lost_pair_both_could_claim_is_returned_ambiguously() -> None:
    # Players 1 and 2 were both lost side by side and both match the single
    # box inside the margin: the pair comes back, but not as two names.
    slots = [_lost_slot(0, 0.0, 0.0), _lost_slot(1, 0.1, 0.0), *_team_b()]
    candidate = _observation(0.05, 0.0, det_index=9)

    returned = reacquire_lost_slots(slots, [candidate], [candidate])

    back = [slot for slot in returned[:2] if slot.track_state == STATE_TRACKED]
    assert len(back) == 1
    partner = next(player_id for player_id in (1, 2) if player_id != back[0].player_id)
    assert back[0].ambiguous_with == partner
    assert back[0].confidence == pytest.approx(0.9 * 0.8 * 0.5)


def test_a_box_the_live_pair_mate_is_waiting_for_does_not_return_anyone() -> None:
    # The tracked pair-mate is standing on the box with nothing else in view,
    # so that box is its own measurement and not the missing player's.
    slots = [_lost_slot(0, 0.0, 0.0), _slot(1, 0.05, 0.0), *_team_b()]
    candidate = _observation(0.0, 0.0, det_index=9)

    held = reacquire_lost_slots(slots, [candidate], [candidate])

    assert held[0].track_state == STATE_LOST
    assert held[0].player_id == 1
    assert held[0].last_observation is slots[0].last_observation
    assert held[0].time_since_update_s == pytest.approx(2.0)


def test_a_box_beyond_the_position_gate_is_not_a_return() -> None:
    slots = [_lost_slot(0, 0.0, 0.0), _slot(1, 4.0, 4.0), *_team_b()]
    far = _observation(12.0, 9.0, det_index=9)

    held = reacquire_lost_slots(slots, [far], [far])

    assert held[0].track_state == STATE_LOST


def test_a_player_coming_back_in_someone_elses_kit_is_doubtful() -> None:
    slots = [_lost_slot(0, 0.0, 0.0), _slot(1, 4.0, 4.0), *_team_b()]
    impostor = _observation(
        0.0,
        0.0,
        det_index=9,
        appearance=_appearance(shoe=(20.0, 20.0, 20.0), height_m=2.10),
    )
    mesh = [_observation(4.0, 4.0, det_index=1), impostor]

    returned = reacquire_lost_slots(slots, [impostor], mesh)[0]

    assert returned.track_state == STATE_TRACKED
    assert returned.confidence == pytest.approx(0.9 * 0.8 * 0.5)


def test_two_lost_players_cannot_be_brought_back_by_one_observation() -> None:
    slots = [_lost_slot(0, 0.0, 0.0), _lost_slot(1, 0.1, 0.0), *_team_b()]
    candidate = _observation(0.0, 0.0, det_index=9)

    returned = reacquire_lost_slots(slots, [candidate], [candidate])

    assert [s.track_state for s in returned[:2]].count(STATE_TRACKED) == 1


def test_reacquire_does_not_modify_the_slots_it_is_given() -> None:
    slots = [_lost_slot(0, 0.0, 0.0), _slot(1, 4.0, 4.0), *_team_b()]
    candidate = _observation(0.0, 0.0, det_index=9)
    mesh = [_observation(4.0, 4.0, det_index=1), candidate]

    reacquired = reacquire_lost_slots(slots, [candidate], mesh)

    assert _states(slots) == [STATE_LOST, STATE_TRACKED, STATE_TRACKED, STATE_TRACKED]
    assert reacquired[0] is not slots[0]


def test_a_lost_slot_that_walked_off_its_gate_on_its_own_half_comes_back() -> None:
    # Player 1 was lost at (0,-8) with a frozen (small) covariance, so its
    # Mahalanobis gate is tiny. The box at (0,-3) is ~5 m away — outside that
    # gate — but on the team's own half, so the same-side fallback still
    # brings the player back, reset cleanly at the box.
    slots = [_lost_slot(0, 0.0, -8.0), _slot(1, 2.0, -6.0), _slot(2, -2.0, 6.0), _slot(3, 2.0, 6.0)]
    candidate = _observation(0.0, -3.0, det_index=9)
    mesh = [
        _observation(2.0, -6.0, det_index=1),
        _observation(-2.0, 6.0, det_index=2),
        _observation(2.0, 6.0, det_index=3),
        candidate,
    ]

    returned = reacquire_lost_slots(slots, [candidate], mesh)

    assert returned[0].track_state == STATE_TRACKED
    # The jump is too far to fuse: the state restarts at the box, at rest.
    assert float(returned[0].state.mean[0]) == pytest.approx(0.0)
    assert float(returned[0].state.mean[1]) == pytest.approx(-3.0)
    assert float(returned[0].state.mean[2]) == pytest.approx(0.0)
    assert float(returned[0].state.mean[3]) == pytest.approx(0.0)
    assert returned[0].last_observation is candidate


def test_a_box_on_the_opponents_half_never_returns_a_lost_slot() -> None:
    # Same frozen slot, but the box is on the far side of the net: whatever
    # the fallback can do for its own half, a cross-net return is not a
    # player coming back — it is somebody else.
    slots = [_lost_slot(0, 0.0, -8.0), _slot(1, 2.0, -6.0), _slot(2, -2.0, 6.0), _slot(3, 2.0, 6.0)]
    candidate = _observation(0.0, 4.0, det_index=9)
    mesh = [
        _observation(2.0, -6.0, det_index=1),
        _observation(-2.0, 6.0, det_index=2),
        _observation(2.0, 6.0, det_index=3),
        candidate,
    ]

    held = reacquire_lost_slots(slots, [candidate], mesh)

    assert held[0].track_state == STATE_LOST


def test_a_box_inside_a_live_teammates_territory_does_not_resurrect_a_slot() -> None:
    # The box at (2.6,-6.4) sits right next to the tracked pair-mate and far
    # from the lost slot: it is the pair-mate's measurement, not the missing
    # player's return — even though the same-side fallback alone would score
    # it positively for the lost slot.
    slots = [_lost_slot(0, 0.0, -8.0), _slot(1, 2.0, -6.0), _slot(2, -2.0, 6.0), _slot(3, 2.0, 6.0)]
    candidate = _observation(2.6, -6.4, det_index=9)
    mesh = [
        _observation(2.0, -6.0, det_index=1),  # the pair-mate's own better box
        _observation(-2.0, 6.0, det_index=2),
        _observation(2.0, 6.0, det_index=3),
        candidate,
    ]

    held = reacquire_lost_slots(slots, [candidate], mesh)

    assert held[0].track_state == STATE_LOST


# --------------------------------------------------------------------------
# detect_end_switch
# --------------------------------------------------------------------------


def _y_trace(
    cross_s: Sequence[float], *, start_y: float = -4.0, frames_s: float = 200.0
) -> list[float]:
    """y flipping sign at each of ``cross_s``, sampled every STEP_S."""
    frames = round(frames_s / STEP_S)
    trace: list[float] = []
    level = start_y
    previous = 0
    for second in cross_s:
        index = round(second / STEP_S)
        trace.extend([level] * (index - previous))
        previous = index
        level = -level
    trace.extend([level] * (frames - previous))
    return trace


def test_all_four_crossing_y_zero_inside_the_window_is_an_end_switch() -> None:
    histories = {
        1: _y_trace([2.0]),
        2: _y_trace([10.0]),
        3: _y_trace([20.0], start_y=4.0),
        4: _y_trace([30.0], start_y=4.0),
    }

    assert detect_end_switch(histories) is True


def test_two_players_crossing_alone_is_not_an_end_switch() -> None:
    histories = {
        1: _y_trace([2.0]),
        2: _y_trace([5.0], start_y=4.0),
        3: _y_trace([]),
        4: _y_trace([], start_y=4.0),
    }

    assert detect_end_switch(histories) is False


def test_a_player_who_never_crosses_is_not_an_end_switch() -> None:
    histories = {
        1: _y_trace([2.0]),
        2: _y_trace([5.0], start_y=4.0),
        3: _y_trace([8.0], start_y=4.0),
        4: _y_trace([], start_y=4.0),
    }

    assert detect_end_switch(histories) is False


def test_crossings_spread_over_more_than_the_window_are_not_one_switch() -> None:
    histories = {
        1: _y_trace([2.0]),
        2: _y_trace([10.0]),
        3: _y_trace([20.0], start_y=4.0),
        4: _y_trace([90.0], start_y=4.0),
    }

    assert detect_end_switch(histories) is False


def test_the_last_player_may_cross_exactly_at_the_window_edge() -> None:
    histories = {
        1: _y_trace([1.0]),
        2: _y_trace([21.0]),
        3: _y_trace([41.0], start_y=4.0),
        4: _y_trace([61.0], start_y=4.0),
    }

    assert detect_end_switch(histories) is True


def test_a_tighter_window_rejects_what_the_sixty_second_window_accepts() -> None:
    histories = {
        1: _y_trace([2.0]),
        2: _y_trace([10.0]),
        3: _y_trace([20.0], start_y=4.0),
        4: _y_trace([30.0], start_y=4.0),
    }

    assert detect_end_switch(histories, window_s=END_SWITCH_MAX_DURATION_S) is True
    assert detect_end_switch(histories, window_s=25.0) is False


def test_the_window_is_measured_in_seconds_not_in_samples() -> None:
    # Read on the 30 fps grid these four traces cross inside one second; the
    # very same sample positions on a 10 s grid span more than five minutes.
    histories = {
        player_id: [-4.0] * cross_index + [4.0] * 5
        for player_id, cross_index in {1: 10, 2: 20, 3: 30, 4: 40}.items()
    }

    assert detect_end_switch(histories, step_s=STEP_S) is True
    assert detect_end_switch(histories, step_s=10.0) is False


def test_two_end_switches_are_found_from_their_closest_crossings() -> None:
    # Players 1-3 cross at about 10 s and again near 100 s, player 4 only at
    # 120 s: the 10 s group has no fourth player, the 100 s group has all four.
    histories = {
        1: _y_trace([10.0, 100.0]),
        2: _y_trace([10.0, 102.0]),
        3: _y_trace([10.5, 104.0], start_y=4.0),
        4: _y_trace([120.0, 190.0], start_y=4.0),
    }

    assert detect_end_switch(histories) is True


def test_a_player_standing_exactly_on_the_line_has_crossed() -> None:
    index = round(5.0 / STEP_S)
    on_the_line = [-4.0] * (index - 1) + [0.0] + [4.0] * (round(200.0 / STEP_S) - index)
    histories = {
        1: _y_trace([5.0]),
        2: _y_trace([6.0], start_y=4.0),
        3: _y_trace([7.0], start_y=4.0),
        4: on_the_line,
    }

    assert detect_end_switch(histories) is True


def test_fewer_than_four_tracked_players_can_never_be_an_end_switch() -> None:
    histories = {1: _y_trace([2.0]), 2: _y_trace([5.0]), 3: _y_trace([8.0])}

    assert detect_end_switch(histories) is False


def test_reacquire_handles_infeasible_candidate_matrix_without_raising() -> None:
    # 2 lost slots, 3 candidates: slot 0 matches candidate 0, slot 1 has no valid match
    slots = [
        _slot(0, 0.0, -4.0, track_state="lost"),
        _slot(1, 100.0, 100.0, track_state="lost"),
    ]
    obs = [_observation(0.0, -4.0), _observation(50.0, 50.0), _observation(60.0, 60.0)]
    reacquired = reacquire_lost_slots(slots, unassigned_obs=obs, observations=obs)
    assert reacquired[0].track_state == "tracked"
    assert reacquired[1].track_state == "lost"


# --------------------------------------------------------------------------
# multi-shot: long inter-shot gaps
# --------------------------------------------------------------------------


def test_a_long_gap_extrapolates_a_moving_slot_only_for_the_prediction_window() -> None:
    slots = [_slot(0, 0.0, 0.0, vx_m_s=5.0)]

    advanced = advance_slots(slots, 300.0)

    assert _states(advanced) == [STATE_LOST]
    # 5 m/s carries the slot for at most the prediction window, never for
    # the whole inter-shot gap: 8 m, not 1500 m off the court.
    assert float(advanced[0].state.mean[0]) == pytest.approx(5.0 * PREDICT_MAX_S)
    assert float(advanced[0].state.mean[2]) == pytest.approx(0.0)
    assert float(advanced[0].state.mean[3]) == pytest.approx(0.0)
    assert advanced[0].time_since_update_s == pytest.approx(300.0)
    # The uncertainty still grows across the whole gap.
    assert float(advanced[0].state.covariance[0, 0]) > 10.0


def test_a_long_gap_expands_a_lost_slots_uncertainty_without_moving_it() -> None:
    slots = [_lost_slot(0, 0.0, 0.0)]

    advanced = advance_slots(slots, 300.0)

    assert _states(advanced) == [STATE_LOST]
    assert _positions(advanced) == [(0.0, 0.0)]
    assert advanced[0].time_since_update_s == pytest.approx(2.0)
    assert float(advanced[0].state.covariance[0, 0]) > 10.0
    # Wide enough that a player across the court is inside the gate again.
    assert mahalanobis_distance(advanced[0].state, 5.0, 10.0) <= DEFAULT_MAHALANOBIS_GATE


def _full_court_slots() -> list[PlayerSlot]:
    """Four tracked slots, two per team, each remembering its own kit."""
    return [
        _slot(
            0,
            -2.0,
            -4.0,
            last_observation=_observation(-2.0, -4.0, det_index=0, appearance=_kit(*_KIT_A)),
        ),
        _slot(
            1,
            2.0,
            -5.0,
            last_observation=_observation(
                2.0, -5.0, det_index=1, appearance=_kit(*_KIT_A, shoe=_SHOE_DARK, height_m=1.90)
            ),
        ),
        _slot(
            2,
            -1.0,
            4.0,
            last_observation=_observation(-1.0, 4.0, det_index=2, appearance=_kit(*_KIT_B)),
        ),
        _slot(
            3,
            3.0,
            5.0,
            last_observation=_observation(
                3.0, 5.0, det_index=3, appearance=_kit(*_KIT_B, shoe=_SHOE_DARK, height_m=1.90)
            ),
        ),
    ]


def test_a_full_court_reacquisition_follows_kit_and_ignores_the_sideline_official() -> None:
    # All four players were lost across the inter-shot gap and the new shot
    # adds an official standing outside the sideline. The far-side physiques
    # are measured badly, but the kit still tells the two teams apart.
    before = _full_court_slots()
    slots = advance_slots(before, 302.6)
    assert _states(slots) == [STATE_LOST] * 4

    obs_a0 = _observation(-2.5, -4.5, det_index=0, appearance=_kit(*_KIT_A, height_m=1.78))
    obs_a1 = _observation(
        2.0, -5.0, det_index=1, appearance=_kit(*_KIT_A, shoe=_SHOE_DARK, height_m=1.78)
    )
    obs_b0 = _observation(-1.5, 4.5, det_index=2, appearance=_kit(*_KIT_B, height_m=1.70))
    obs_b1 = _observation(
        3.0, 5.0, det_index=3, appearance=_kit(*_KIT_B, shoe=_SHOE_DARK, height_m=1.70)
    )
    official = _observation(7.45, 0.0, det_index=4, appearance=_kit(*_KIT_A))
    candidates = [obs_a0, obs_a1, obs_b0, obs_b1, official]

    returned = reacquire_lost_slots(slots, candidates, candidates)

    assert _states(returned) == [STATE_TRACKED] * 4
    for slot, prior, obs in zip(returned, before, [obs_a0, obs_a1, obs_b0, obs_b1], strict=True):
        assert slot.last_observation is obs
        # The box the slot took on belongs to the team the slot remembers.
        assert team_appearance_distance(prior.last_observation, obs) == pytest.approx(0.0)
        # Reacquired across a huge covariance: a clean rest at the box,
        # not a bogus velocity injected by the old cross-covariances.
        assert float(slot.state.mean[0]) == pytest.approx(obs.contact_m[0])
        assert float(slot.state.mean[1]) == pytest.approx(obs.contact_m[1])
        assert float(slot.state.mean[2]) == pytest.approx(0.0)
        assert float(slot.state.mean[3]) == pytest.approx(0.0)


def test_the_anchor_observation_is_preserved_on_slots() -> None:
    inits = _anchor_inits()
    slots = slots_from_anchor(inits)
    for slot, init in zip(slots, inits, strict=True):
        assert slot.anchor_observation is init.initial_observation

    # advance_slots preserves anchor_observation
    advanced = advance_slots(slots, 0.1)
    for slot, init in zip(advanced, inits, strict=True):
        assert slot.anchor_observation is init.initial_observation

    # apply_assignment preserves anchor_observation
    mesh = [init.initial_observation for init in inits]
    from tennis_analytics.track.assoc import AssignmentResult

    assignment = AssignmentResult(
        matches=((0, 0), (1, 1), (2, 2), (3, 3)),
        unmatched_slots=(),
        unmatched_observations=(),
        costs={},
    )
    assigned = apply_assignment(advanced, mesh, assignment)
    for slot, init in zip(assigned, inits, strict=True):
        assert slot.anchor_observation is init.initial_observation


def test_best_one_to_one_handles_empty_scores_gracefully() -> None:
    from tennis_analytics.track.slots import _best_one_to_one

    slots = [_lost_slot(0, 0.0, 0.0)]
    assert _best_one_to_one(slots, {}) == {}


def test_team_pair_reacquisition_distinguishes_roles_across_walk_and_talk() -> None:
    from dataclasses import replace

    # Slot 0 is Net player (anchor y = -2.0), Slot 1 is Baseliner (anchor y = -12.0)
    obs_anchor_net = _observation(-1.0, -2.0, det_index=0, appearance=_kit(*_KIT_A))
    obs_anchor_base = _observation(1.0, -12.0, det_index=1, appearance=_kit(*_KIT_A))
    slots = [
        _slot(0, -1.0, -2.0, last_observation=obs_anchor_net),
        _slot(1, 1.0, -12.0, last_observation=obs_anchor_base),
        *_team_b(),
    ]
    slots[0] = replace(slots[0], anchor_observation=obs_anchor_net)
    slots[1] = replace(slots[1], anchor_observation=obs_anchor_base)

    # During walk-and-talk, both players gathered near the net (y = -4.0) and lost tracking
    obs_walk = _observation(0.0, -4.0, det_index=9, appearance=_kit(*_KIT_A))
    lost_slots = [
        replace(
            slots[0], track_state=STATE_LOST, time_since_update_s=2.0, last_observation=obs_walk
        ),
        replace(
            slots[1], track_state=STATE_LOST, time_since_update_s=2.0, last_observation=obs_walk
        ),
        slots[2],
        slots[3],
    ]

    # At the start of the next rally, one candidate is at Net (y = -3.5) and one at Baseline (y = -12.5)
    cand_base = _observation(2.0, -12.5, det_index=0, appearance=_kit(*_KIT_A))
    cand_net = _observation(-1.5, -3.5, det_index=1, appearance=_kit(*_KIT_A))
    candidates = [cand_base, cand_net]

    reacquired = reacquire_lost_slots(lost_slots, candidates, candidates)

    assert reacquired[0].track_state == STATE_TRACKED
    assert reacquired[1].track_state == STATE_TRACKED
    # Slot 0 (Net anchor) must reacquire cand_net, NOT cand_base
    assert reacquired[0].last_observation is cand_net
    # Slot 1 (Baseline anchor) must reacquire cand_base, NOT cand_net
    assert reacquired[1].last_observation is cand_base


def test_a_lost_pair_never_reacquires_on_the_live_opponents_half() -> None:
    """Team A is live on y < 0 and both Team B slots are lost on y > 0. The
    only unassigned boxes sit on Team A's half (none at y >= -1.0), so the
    pair-level kit scoring — which carries no side guard of its own — must
    not resurrect Team B across the net: a box on the live opponents' half
    is somebody else, however well the kit fits."""
    slots = [
        _slot(0, -2.0, -4.0),
        _slot(1, 2.0, -6.0),
        replace(
            _lost_slot(2, -3.0, 5.0),
            last_observation=_observation(-3.0, 5.0, det_index=2, appearance=_kit(*_KIT_B)),
        ),
        replace(
            _lost_slot(3, 3.0, 7.0),
            last_observation=_observation(3.0, 7.0, det_index=3, appearance=_kit(*_KIT_B)),
        ),
    ]
    cand_1 = _observation(-2.0, -4.0, det_index=0, appearance=_kit(*_KIT_B))
    cand_2 = _observation(2.0, -6.0, det_index=1, appearance=_kit(*_KIT_B))
    candidates = [cand_1, cand_2]

    held = reacquire_lost_slots(slots, candidates, candidates)

    assert held[2].track_state == STATE_LOST
    assert held[3].track_state == STATE_LOST


# --------------------------------------------------------------------------
# per-observation covariance
# --------------------------------------------------------------------------


def test_apply_assignment_fuses_with_the_observation_covariance() -> None:
    """A trusted box snaps the state onto it; a noisy one barely moves it."""
    slots = [_slot(0, 0.0, 0.0)]
    observations = [_observation(1.0, 0.0)]
    key = (observations[0].t_s, observations[0].det_index)

    trusted = apply_assignment(
        slots, observations, assign_slots(slots, observations), obs_covs={key: 1e-8 * np.eye(2)}
    )
    doubtful = apply_assignment(
        slots, observations, assign_slots(slots, observations), obs_covs={key: 1e6 * np.eye(2)}
    )

    assert float(trusted[0].state.mean[0]) > 0.9
    assert float(doubtful[0].state.mean[0]) < 0.1


# --------------------------------------------------------------------------
# end-switch parity and the loss-length-aware reacquire bounds
# --------------------------------------------------------------------------


def _switch_court(parity: int, *, lost_s: float = 2.0) -> list[PlayerSlot]:
    """Team A's slot 0 lost (given parity and loss length), partner live at
    ``(4, -4)``, the far pair parked out of the way."""
    lost = replace(
        _lost_slot(0, 0.0, -4.0), end_switch_parity=parity, time_since_update_s=lost_s
    )
    return [lost, _slot(1, 4.0, -4.0), *_team_b()]


def test_player_slots_start_with_zero_end_switch_parity() -> None:
    assert _slot(0).end_switch_parity == 0


def _stale_switch_court(parity: int) -> list[PlayerSlot]:
    """Every side prediction here is stale: both teams' live players hug the
    net (too close to the net to say which half is theirs), so only the lost
    slots remember the pre-changeover halves. ``parity`` says whether the
    players have since changed ends."""
    lost_a = replace(_lost_slot(0, 0.0, -4.0), end_switch_parity=parity)
    lost_b = replace(_lost_slot(2, 0.0, 4.0), end_switch_parity=parity)
    return [lost_a, _slot(1, 0.5, 0.5), lost_b, _slot(3, -0.5, -0.5)]


def test_a_switched_slot_returns_from_the_new_half_when_side_evidence_is_stale() -> None:
    """The remembered halves predate the changeover: parity flips them."""
    mesh = [_observation(0.0, 5.0, det_index=0), _observation(0.6, 0.6, det_index=1)]

    kept = reacquire_lost_slots(_stale_switch_court(0), mesh, mesh)
    brought = reacquire_lost_slots(_stale_switch_court(1), mesh, mesh)

    assert kept[0].track_state == STATE_LOST
    assert brought[0].track_state == STATE_TRACKED


def test_a_switched_slot_still_rejects_a_box_across_the_new_net_side() -> None:
    """The guard flips with the switch; it never disappears."""
    mesh = [_observation(0.0, -5.0, det_index=0), _observation(0.6, 0.6, det_index=1)]

    kept = reacquire_lost_slots(_stale_switch_court(1), mesh, mesh)

    assert kept[0].track_state == STATE_LOST


def test_a_long_full_court_loss_reaches_deeper_boxes() -> None:
    """After > 4 s away a player may have walked deep; a fresh loss may not."""
    from tennis_analytics.court.geometry import HALF_LENGTH_M
    from tennis_analytics.track.slots import _full_reacquire_score

    obs = _observation(0.0, -(HALF_LENGTH_M + 8.0))  # inside +9.5, outside +6

    short = _lost_slot(0, 0.0, -4.0)  # time_since_update_s = 2.0
    long = replace(short, time_since_update_s=6.0)

    assert _full_reacquire_score(short, obs) == 0.0
    assert _full_reacquire_score(long, obs) > 0.0


def test_a_long_continuous_loss_reaches_deeper_boxes_on_its_own_side() -> None:
    from tennis_analytics.court.geometry import HALF_LENGTH_M

    deep = _observation(0.0, -(HALF_LENGTH_M + 5.0))  # inside +9.5, outside +3
    obs_partner = _observation(4.2, -4.2)
    mesh = [deep, obs_partner]

    kept = reacquire_lost_slots(_switch_court(0, lost_s=2.0), mesh, mesh)
    brought = reacquire_lost_slots(_switch_court(0, lost_s=6.0), mesh, mesh)

    assert kept[0].track_state == STATE_LOST
    assert brought[0].track_state == STATE_TRACKED


def test_full_reacquire_weights_do_not_shift_with_the_loss_length() -> None:
    """The sample2-wide acceptance run showed why: a fresh loss that weighs
    the court role above the kit takes an opponent's box across the net.
    The kit-heavy weights are the same whatever the loss length - only the
    depth bound widens for a long one."""
    from tennis_analytics.track.slots import (
        _FULL_PAIR_WEIGHT,
        _FULL_ROLE_WEIGHT,
        _FULL_TEAM_WEIGHT,
        _full_reacquire_score,
    )

    assert (_FULL_TEAM_WEIGHT, _FULL_PAIR_WEIGHT, _FULL_ROLE_WEIGHT) == (0.6, 0.2, 0.2)

    baseliner = _lost_slot(0, 0.0, -4.0)
    fresh = replace(baseliner, time_since_update_s=2.0)
    stale = replace(baseliner, time_since_update_s=6.0)
    right_role = _observation(0.0, -4.0)
    wrong_role = _observation(0.0, 17.0)

    fresh_gap = _full_reacquire_score(fresh, right_role) - _full_reacquire_score(
        fresh, wrong_role
    )
    stale_gap = _full_reacquire_score(stale, right_role) - _full_reacquire_score(
        stale, wrong_role
    )
    assert fresh_gap == pytest.approx(stale_gap)
