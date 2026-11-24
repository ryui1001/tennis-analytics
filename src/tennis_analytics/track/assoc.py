"""One-to-one assignment of the four slot predictions to court observations.

The Hungarian method (``scipy.optimize.linear_sum_assignment``) minimises the
total cost of a one-to-one pairing, so a contested observation — one box
covering two players — can only ever update one slot. The cost of a pair is

``pos_weight * mahalanobis + app_weight * pairwise_player_distance``

with the Mahalanobis term taken against the slot's current (already
predicted) state, and the appearance term against the slot's last
observation. When the last observation is missing the appearance cost is the
neutral value from :mod:`tennis_analytics.track.features`: "not seen" is
never read as "different person".

Two extra rules keep the assignment honest:

* a cell whose *position* cost exceeds the gate is never assigned — the
  observation is too far to be this player, and the pair falls through to
  ``unmatched_slots`` / ``unmatched_observations`` instead of forcing a match;
* a pair whose slot-predicted ``y`` and observation ``y`` have opposite signs
  would cross the net, so it pays ``net_penalty``. It is a soft penalty
  added to the cost, not a gate: a player legitimately running a wide shot
  near the net can still be assigned.

Observations without ground contact (``contact_m is None``) never enter the
cost matrix and always land in ``unmatched_observations``. With four slots
fixed, a fifth person (an umpire) can never take a slot.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from tennis_analytics.track.features import (
    NEUTRAL_APPEARANCE_DISTANCE,
    pairwise_player_distance,
)
from tennis_analytics.track.kalman import KalmanState, mahalanobis_distance
from tennis_analytics.track.observation import TrackObservation

#: Weight of the Mahalanobis position cost (design §5.5 initial value).
DEFAULT_POS_WEIGHT = 0.6
#: Weight of the within-pair appearance cost (design §5.5 initial value).
DEFAULT_APP_WEIGHT = 0.4
#: Position cost above which a pair is not assigned (provisional).
DEFAULT_MAHALANOBIS_GATE = 4.0
#: Cost added to a pair that would cross the net (soft, not a gate).
NET_CROSS_SOFT_PENALTY = 2.0

# Stands in for "this cell must not be assigned" inside the cost matrix;
# any real cost stays orders of magnitude below it.
_BIG_COST = 1e9


@dataclass(frozen=True)
class SlotContext:
    """One of the four player slots, as far as assignment is concerned.

    ``state`` is the slot's Kalman state *already predicted* to the
    observation times, ``last_observation`` is the most recent observation
    this slot was updated with (``None`` before the first update).
    """

    slot_id: int
    player_id: int
    team: str
    state: KalmanState
    last_observation: TrackObservation | None


@dataclass(frozen=True)
class AssignmentResult:
    """The chosen pairing plus everything it left on the bench.

    ``matches`` holds ``(slot_id, observation index)`` pairs sorted by slot,
    and ``costs`` records the finite cost of every cell the gate let through,
    keyed the same way, for the quality report.
    """

    matches: tuple[tuple[int, int], ...]
    unmatched_slots: tuple[int, ...]
    unmatched_observations: tuple[int, ...]
    costs: dict[tuple[int, int], float]


def assign_slots(
    slots: Sequence[SlotContext],
    observations: Sequence[TrackObservation],
    *,
    pos_weight: float = DEFAULT_POS_WEIGHT,
    app_weight: float = DEFAULT_APP_WEIGHT,
    gate: float = DEFAULT_MAHALANOBIS_GATE,
    net_penalty: float = NET_CROSS_SOFT_PENALTY,
    obs_covs: Mapping[tuple[float, int], np.ndarray] | None = None,
) -> AssignmentResult:
    """Pair slots with observations one-to-one, minimising the total cost.

    Empty inputs are handled without exceptions: no slots leaves every
    observation unmatched, no observations leaves every slot unmatched.
    ``obs_covs``, when given, replaces the scalar observation noise for the
    Mahalanobis term of the rows the noise model could place (keyed by
    ``(t_s, det_index)``); rows it missed keep the scalar default.
    """
    all_obs_indices = tuple(range(len(observations)))

    # An observation without metres cannot be placed; it is reported, never
    # guessed into the matrix.
    eligible: list[tuple[int, float, float, TrackObservation]] = []
    for index, obs in enumerate(observations):
        if obs.contact_m is not None:
            x_m, y_m = obs.contact_m
            eligible.append((index, x_m, y_m, obs))

    costs: dict[tuple[int, int], float] = {}
    if not slots or not eligible:
        return AssignmentResult(
            matches=(),
            unmatched_slots=tuple(slot.slot_id for slot in slots),
            unmatched_observations=all_obs_indices,
            costs=costs,
        )

    matrix = np.full((len(slots), len(eligible)), _BIG_COST, dtype=np.float64)
    for row, slot in enumerate(slots):
        predicted_y = float(slot.state.mean[1])
        for column, (obs_index, x_m, y_m, obs) in enumerate(eligible):
            obs_cov = None if obs_covs is None else obs_covs.get((obs.t_s, obs.det_index))
            pos_cost = mahalanobis_distance(slot.state, x_m, y_m, obs_cov=obs_cov)
            if pos_cost > gate:
                continue  # leave the cell at BIG: this pair must not be chosen
            if slot.last_observation is None:
                app_cost = NEUTRAL_APPEARANCE_DISTANCE
            else:
                app_cost = pairwise_player_distance(slot.last_observation, obs)
            cost = pos_weight * pos_cost + app_weight * app_cost
            if predicted_y * y_m < 0.0:
                cost += net_penalty
            costs[(slot.slot_id, obs_index)] = cost
            matrix[row, column] = cost

    rows, columns = linear_sum_assignment(matrix)

    matches: list[tuple[int, int]] = []
    matched_slot_ids: set[int] = set()
    for row, column in zip(rows, columns, strict=True):
        if matrix[row, column] >= _BIG_COST:
            continue  # the only cell left for this line was gated out
        slot = slots[row]
        matches.append((slot.slot_id, eligible[column][0]))
        matched_slot_ids.add(slot.slot_id)

    matched_obs_indices = {obs_index for _, obs_index in matches}
    return AssignmentResult(
        matches=tuple(sorted(matches)),
        unmatched_slots=tuple(
            slot.slot_id for slot in slots if slot.slot_id not in matched_slot_ids
        ),
        unmatched_observations=tuple(
            index for index in all_obs_indices if index not in matched_obs_indices
        ),
        costs=costs,
    )
