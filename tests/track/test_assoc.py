"""Tests for the one-to-one assignment of slot predictions to observations.

The cost is ``DEFAULT_POS_WEIGHT`` times the Mahalanobis innovation distance
plus ``DEFAULT_APP_WEIGHT`` times the within-pair appearance distance, with a
soft penalty on pairs that would cross the net. A cell whose position cost
exceeds the gate is never assigned, and a fifth person (an umpire) can never
take one of the four slots.
"""

import numpy as np
import pytest

from tennis_analytics.track.assoc import (
    DEFAULT_APP_WEIGHT,
    DEFAULT_MAHALANOBIS_GATE,
    DEFAULT_POS_WEIGHT,
    NET_CROSS_SOFT_PENALTY,
    SlotContext,
    assign_slots,
)
from tennis_analytics.track.features import (
    NEUTRAL_APPEARANCE_DISTANCE,
    pairwise_player_distance,
)
from tennis_analytics.track.kalman import init_kalman, mahalanobis_distance
from tennis_analytics.track.observation import AppearanceSample, TrackObservation


def _appearance(
    height_m: float | None = 1.70,
    width_m: float | None = 0.45,
    shoe: tuple[float, float, float] | None = None,
) -> AppearanceSample:
    return AppearanceSample(
        height_m=height_m,
        width_m=width_m,
        shirt_hsv=None,
        short_hsv=None,
        shoe_hsv=shoe,
    )


def _observation(
    x_m: float | None = 0.0,
    y_m: float | None = 0.0,
    *,
    det_index: int = 0,
    appearance: AppearanceSample | None = None,
) -> TrackObservation:
    contact = None if x_m is None or y_m is None else (x_m, y_m)
    return TrackObservation(
        t_s=1.0,
        det_index=det_index,
        shot_start_s=0.0,
        contact_m=contact,
        confidence=0.9,
        contact_conf=0.9,
        appearance=appearance if appearance is not None else _appearance(),
    )


def _slot(
    slot_id: int,
    x_m: float,
    y_m: float,
    *,
    last: TrackObservation | None = None,
) -> SlotContext:
    return SlotContext(
        slot_id=slot_id,
        player_id=slot_id + 1,
        team="A",
        state=init_kalman(x_m, y_m),
        last_observation=last,
    )


def test_default_weights_and_gate_follow_the_spec() -> None:
    assert DEFAULT_POS_WEIGHT == 0.6
    assert DEFAULT_APP_WEIGHT == 0.4
    assert DEFAULT_MAHALANOBIS_GATE == 4.0
    assert NET_CROSS_SOFT_PENALTY == 2.0


def test_cost_mixes_mahalanobis_and_appearance_with_the_default_weights() -> None:
    last = _observation(0.0, 0.0, appearance=_appearance(shoe=(10.0, 200.0, 200.0)))
    slot = _slot(0, 0.0, 0.0, last=last)
    obs = _observation(0.5, 0.0, appearance=_appearance(shoe=(30.0, 200.0, 200.0)))

    result = assign_slots([slot], [obs])

    pos_cost = mahalanobis_distance(slot.state, 0.5, 0.0)
    app_cost = pairwise_player_distance(last, obs)
    assert result.costs[(0, 0)] == pytest.approx(0.6 * pos_cost + 0.4 * app_cost)
    assert result.matches == ((0, 0),)
    assert result.unmatched_slots == ()
    assert result.unmatched_observations == ()


def test_slot_without_a_last_observation_pays_the_neutral_appearance_cost() -> None:
    slot = _slot(0, 0.0, 0.0)
    obs = _observation(0.3, 0.0)

    result = assign_slots([slot], [obs])

    pos_cost = mahalanobis_distance(slot.state, 0.3, 0.0)
    assert result.costs[(0, 0)] == pytest.approx(
        0.6 * pos_cost + 0.4 * NEUTRAL_APPEARANCE_DISTANCE
    )


def test_each_slot_and_observation_is_used_at_most_once() -> None:
    slots = [_slot(0, 0.0, 0.0), _slot(1, 1.0, 0.0)]
    observations = [_observation(0.0, 0.0), _observation(1.0, 0.0)]

    result = assign_slots(slots, observations)

    assert result.matches == ((0, 0), (1, 1))
    slot_ids = [slot_id for slot_id, _ in result.matches]
    obs_indices = [obs_index for _, obs_index in result.matches]
    assert len(set(slot_ids)) == len(slot_ids)
    assert len(set(obs_indices)) == len(obs_indices)


def test_a_single_observation_updates_only_one_slot() -> None:
    slots = [_slot(0, 0.0, 0.0), _slot(1, 0.1, 0.0)]
    shared = _observation(0.02, 0.0)

    result = assign_slots(slots, [shared])

    # The closer slot wins the contested observation; the other stays free.
    assert result.matches == ((0, 0),)
    assert result.unmatched_slots == (1,)
    assert result.unmatched_observations == ()


def test_appearance_tips_the_balance_for_a_near_tie() -> None:
    # Positions alone would pair slot 0 with the observation at (0, 0), but
    # the observation sitting at slot 1's position wears slot 0's shoes and
    # physique, so the weighted cost swaps them.
    # Height and width both saturate the physique distance, so a mismatched
    # pairing pays the full appearance cost of 1.0 and beats the 0.1 m gap.
    slot_a = _slot(
        0, 0.0, 0.0, last=_observation(appearance=_appearance(height_m=1.70, width_m=0.45))
    )
    slot_b = _slot(
        1, 0.1, 0.0, last=_observation(0.1, 0.0, appearance=_appearance(height_m=2.20, width_m=0.90))
    )
    obs_at_a = _observation(0.0, 0.0, appearance=_appearance(height_m=2.20, width_m=0.90))
    obs_at_b = _observation(0.1, 0.0, appearance=_appearance(height_m=1.70, width_m=0.45))

    weighted = assign_slots([slot_a, slot_b], [obs_at_a, obs_at_b])
    position_only = assign_slots(
        [slot_a, slot_b], [obs_at_a, obs_at_b], pos_weight=1.0, app_weight=0.0
    )

    assert weighted.matches == ((0, 1), (1, 0))
    assert position_only.matches == ((0, 0), (1, 1))


def test_observation_beyond_the_gate_is_left_unmatched() -> None:
    slot = _slot(0, 0.0, 0.0)
    far = _observation(3.0, 0.0)  # about 8.9 innovation sigmas > gate 4.0

    result = assign_slots([slot], [far])

    assert result.matches == ()
    assert result.unmatched_slots == (0,)
    assert result.unmatched_observations == (0,)
    assert result.costs == {}


def test_the_net_penalty_adds_a_fixed_amount_for_a_crossing_pair() -> None:
    slot = _slot(0, 0.0, 0.5)
    same_side = _observation(0.0, 1.4)  # 0.9 m away, both north of the net
    other_side = _observation(0.0, -0.4)  # 0.9 m away, across the net

    result = assign_slots([slot], [same_side, other_side])

    assert result.costs[(0, 1)] - result.costs[(0, 0)] == pytest.approx(NET_CROSS_SOFT_PENALTY)
    # The penalty is soft: the cheaper, non-crossing cell still wins.
    assert result.matches == ((0, 0),)


def test_a_crossing_observation_within_the_gate_is_still_assigned() -> None:
    slot = _slot(0, 0.0, 0.4)
    crossing = _observation(0.0, -0.4)  # 0.8 m away > net, about 2.4 sigmas

    result = assign_slots([slot], [crossing])

    assert result.matches == ((0, 0),)
    pos_cost = mahalanobis_distance(slot.state, 0.0, -0.4)
    app_cost = NEUTRAL_APPEARANCE_DISTANCE
    assert result.costs[(0, 0)] == pytest.approx(0.6 * pos_cost + 0.4 * app_cost + 2.0)


def test_four_slots_take_four_of_the_five_observations() -> None:
    positions = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)]
    slots = [_slot(i, x, y) for i, (x, y) in enumerate(positions)]
    observations = [_observation(x, y, det_index=i) for i, (x, y) in enumerate(positions)]
    observations.append(_observation(0.5, 0.5, det_index=4))  # a fifth person

    result = assign_slots(slots, observations)

    assert result.matches == ((0, 0), (1, 1), (2, 2), (3, 3))
    assert result.unmatched_slots == ()
    assert result.unmatched_observations == (4,)


def test_observation_without_contact_is_never_assigned() -> None:
    slot = _slot(0, 0.0, 0.0)
    no_contact = _observation(None, None, det_index=0)
    real = _observation(0.1, 0.0, det_index=1)

    result = assign_slots([slot], [no_contact, real])

    assert result.matches == ((0, 1),)
    assert result.unmatched_slots == ()
    assert result.unmatched_observations == (0,)
    assert (0, 0) not in result.costs


def test_no_slots_leaves_every_observation_unmatched() -> None:
    observations = [_observation(0.0, 0.0), _observation(1.0, 1.0)]

    result = assign_slots([], observations)

    assert result.matches == ()
    assert result.unmatched_slots == ()
    assert result.unmatched_observations == (0, 1)
    assert result.costs == {}


def test_no_observations_leaves_every_slot_unmatched() -> None:
    slots = [_slot(2, 0.0, 0.0), _slot(5, 1.0, 1.0)]

    result = assign_slots(slots, [])

    assert result.matches == ()
    assert result.unmatched_slots == (2, 5)
    assert result.unmatched_observations == ()


# --------------------------------------------------------------------------
# per-observation covariance
# --------------------------------------------------------------------------


def test_a_box_the_default_noise_gates_in_passes_with_a_noisier_shot() -> None:
    """1.5 m is outside the gate for a sharp shot but inside a blurry one."""
    slot = _slot(0, 0.0, 0.0)
    obs = _observation(1.5, 0.0)

    default = assign_slots([slot], [obs])
    blurry = assign_slots([slot], [obs], obs_covs={(obs.t_s, obs.det_index): 4.0 * np.eye(2)})

    assert default.matches == ()
    assert blurry.matches == ((0, 0),)


def test_a_sharp_observation_covariance_gates_what_the_default_in_passes() -> None:
    slot = _slot(0, 0.0, 0.0)
    obs = _observation(1.0, 0.0)

    default = assign_slots([slot], [obs])
    sharp = assign_slots([slot], [obs], obs_covs={(obs.t_s, obs.det_index): 1e-4 * np.eye(2)})

    assert default.matches == ((0, 0),)
    assert sharp.matches == ()
