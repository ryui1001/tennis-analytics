"""Four player slots through occlusion, loss, reacquisition and end switches.

Assignment (Task 7) pairs the four slot predictions with one mesh of
observations one-to-one; this module decides what each slot *becomes* after
that pairing, mesh by mesh:

* ``tracked`` — an observation updated it on this mesh;
* ``predicted`` — nothing matched it, so the Kalman state carries it for at
  most ``PREDICT_MAX_S`` seconds. Confidence decay is not this module's job
  (the output layer scales it by how long a position has been predicted);
* ``lost`` — the prediction window ran out. Going lost throws the velocity
  away: a player who walked behind the umpire is not still running at 5 m/s,
  and a lost slot is never extrapolated again. It is only a position without
  a claim, until an observation brings it back.

Reappearance is scored against the *pair*, not against the field. Players 1-2
wear the same kit by design, so the shoes, physique and entry order are all
that separates them; when two candidates for one box score within
``AMBIGUITY_SCORE_MARGIN`` of each other, the module hands back the box with
``ambiguous_with`` naming the partner and a halved confidence instead of
picking a side. A box that a live pair-mate is plainly waiting for is left to
that player — one measurement never becomes two people's evidence.

All windows are seconds and all distances metres, so the same code runs on a
60 fps original and its 30 fps derivative.
"""

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import linear_sum_assignment

from tennis_analytics.court.geometry import HALF_LENGTH_M, HALF_WIDTH_M
from tennis_analytics.track.anchor import SlotInit
from tennis_analytics.track.assoc import DEFAULT_MAHALANOBIS_GATE, AssignmentResult
from tennis_analytics.track.features import (
    NEUTRAL_APPEARANCE_DISTANCE,
    pairwise_player_distance,
    team_appearance_distance,
)
from tennis_analytics.track.kalman import (
    DEFAULT_PROCESS_NOISE_SD_M,
    KalmanState,
    init_kalman,
    mahalanobis_distance,
    predict,
    update,
)
from tennis_analytics.track.observation import TrackObservation

#: The slot was updated by an observation on this mesh.
STATE_TRACKED = "tracked"
#: The slot is held by the Kalman prediction only.
STATE_PREDICTED = "predicted"
#: The slot gave up its prediction; it holds a position with no claim to it.
STATE_LOST = "lost"

#: How long a slot may be predicted without an observation (§8 confirmed).
PREDICT_MAX_S = 1.6
#: Speed ceiling for a fused player [m/s]: no soft tennis player runs faster,
#: so a larger estimate is an artefact of a bad association and must not
#: survive the update.
MAX_PLAYER_SPEED_M_S = 5.0
#: Velocity decay applied per unmatched mesh once a slot has gone unseen for
#: ``_DAMP_AFTER_UNMATCHED_S`` seconds: a run that left the frame is not
#: still sprinting at full speed much later.
_PREDICT_VELOCITY_DAMPING = 0.65
#: How long an unmatched slot coasts at full speed before the damping starts.
#: Without this window the per-mesh decay (mesh-rate dependent) would kill
#: the velocity within a few tenths of a second and an occluded player could
#: no longer coast to their own box when the boxes split again.
_DAMP_AFTER_UNMATCHED_S = 0.2
#: Score gap below which the two players of a pair are not told apart (§8).
AMBIGUITY_SCORE_MARGIN = 0.15
#: Confidence factor for a slot whose identity inside its pair is not settled.
AMBIGUITY_CONFIDENCE_FACTOR = 0.5
#: Within-pair appearance distance above which a return is only provisional
#: (§9 provisional: a player coming back in someone else's kit is doubted).
REAPPEAR_APPEARANCE_MAX = 0.35
#: All four players must cross ``y = 0`` within this to be one end switch (§8).
END_SWITCH_MAX_DURATION_S = 60.0
#: Default sampling step of the y histories: the §8 confirmed 30 fps grid.
#: Callers on another grid pass their own ``step_s`` so the window stays seconds.
HISTORY_STEP_S = 1.0 / 30.0

# Half the score comes from where the box is, half from who is wearing it.
_SCORE_POSITION_WEIGHT = 0.5
_SCORE_APPEARANCE_WEIGHT = 0.5

#: A step longer than this is an inter-shot gap, not one prediction window.
_LONG_GAP_S = 2.0 * PREDICT_MAX_S
#: Sideline margin [m] inside which a candidate counts as an in-play player.
_IN_PLAY_MARGIN_M = 1.5
#: Distance beyond which a reacquired slot restarts at the box: fusing a
#: jump that wide through the old cross-covariances would invent a velocity.
_REACQUIRE_RESET_DIST_M = 2.0
#: Position variance a reacquired slot restarts with at the box.
_REACQUIRE_RESET_INIT_VAR_M2 = 0.5
# Full-court reacquisition after a gap: position carries no signal under the
# huge covariance, so the kit decides the team, shoes and physique the player
# inside the pair, and the distance from the net the near/far role.
_FULL_TEAM_WEIGHT = 0.6
_FULL_PAIR_WEIGHT = 0.2
_FULL_ROLE_WEIGHT = 0.2
#: A slot lost for longer than this may have walked deep (or changed ends):
#: the in-play depth bound widens to ``_FULL_LONG_LOSS_Y_MARGIN_M`` past the
#: baseline. The score weights stay kit-heavy for every loss length - the
#: sample2-wide acceptance run showed a fresh loss that weights the court
#: role above the kit takes an opponent's box across the net.
_FULL_LOST_LONG_S = 4.0
_FULL_LONG_LOSS_Y_MARGIN_M = 9.5
#: Net-distance scale over which two boxes stop looking like the same role.
_FULL_ROLE_SCALE_M = 14.0

# Guards so a window exactly at the limit, or a cost difference exactly at the
# margin, is read as inside / ambiguous rather than lost on float round-off.
_WINDOW_TOLERANCE_S = 1e-9
_MARGIN_TOLERANCE = 1e-9

# Stands for "this slot cannot use this observation" in the score matrix.
_NOT_AVAILABLE = -1.0


@dataclass
class PlayerSlot:
    """One of the four player tracks, as the state machine holds it.

    ``state`` is the Kalman belief as of the last advance (predicted or
    updated), ``time_since_update_s`` is the elapsed time since the last
    observation that actually updated the slot, and ``last_observation`` is
    that observation — the reference the next appearance comparison is made
    against. ``ambiguous_with`` names the partner this slot currently cannot
    be told apart from, or ``None``. ``anchor_observation`` holds the initial
    trusted observation from the consensus formation anchor.
    ``end_switch_parity`` counts the end switches this scan has closed since
    the anchor: odd means the players changed ends, so the side a box must
    sit on to be "this player's half" is the opposite one.
    """

    slot_id: int
    player_id: int
    team: str
    state: KalmanState
    track_state: str
    time_since_update_s: float
    last_observation: TrackObservation | None
    confidence: float
    ambiguous_with: int | None = None
    anchor_observation: TrackObservation | None = None
    end_switch_parity: int = 0


def slots_from_anchor(inits: Sequence[SlotInit]) -> list[PlayerSlot]:
    """Open the four slots on the anchor's trusted states.

    The anchor already checked the formation, so its slots start fully trusted:
    ``tracked``, a clock of zero and confidence 1.0. The initial state and the
    observation it came from are adopted as they are.
    """
    return [
        PlayerSlot(
            slot_id=init.slot_id,
            player_id=init.player_id,
            team=init.team,
            state=init.initial_state,
            track_state=STATE_TRACKED,
            time_since_update_s=0.0,
            last_observation=init.initial_observation,
            confidence=1.0,
            anchor_observation=init.initial_observation,
        )
        for init in inits
    ]


def advance_slots(
    slots: Sequence[PlayerSlot],
    dt_s: float,
    *,
    process_noise_sd: float = DEFAULT_PROCESS_NOISE_SD_M,
) -> list[PlayerSlot]:
    """Predict every slot ``dt_s`` seconds forward and age its clock.

    A negative ``dt_s`` runs the same machinery backwards for the scan in front
    of the anchor: the position rewinds along the velocity while the clock —
    time without observations — still runs forward by ``abs(dt_s)``. A slot that
    has been predicted for more than ``PREDICT_MAX_S`` seconds becomes ``lost``
    and gives up its velocity; a ``lost`` slot is left exactly as it was.

    A step longer than ``_LONG_GAP_S`` is an inter-shot gap, not one
    prediction: see :func:`_advance_over_long_gap`.
    """
    advanced: list[PlayerSlot] = []
    for slot in slots:
        if abs(dt_s) > _LONG_GAP_S:
            advanced.append(_advance_over_long_gap(slot, dt_s, process_noise_sd))
            continue
        if slot.track_state == STATE_LOST:
            advanced.append(replace(slot))
            continue
        predicted = predict(slot.state, dt_s, process_noise_sd=process_noise_sd)
        clock = slot.time_since_update_s + abs(dt_s)
        if clock > PREDICT_MAX_S:
            advanced.append(
                replace(
                    slot,
                    state=_without_velocity(predicted),
                    track_state=STATE_LOST,
                    time_since_update_s=clock,
                )
            )
        else:
            advanced.append(
                replace(
                    slot,
                    state=predicted,
                    track_state=STATE_PREDICTED,
                    time_since_update_s=clock,
                )
            )
    return advanced


def apply_assignment(
    slots: Sequence[PlayerSlot],
    observations: Sequence[TrackObservation],
    assignment: AssignmentResult,
    *,
    obs_covs: Mapping[tuple[float, int], np.ndarray] | None = None,
) -> list[PlayerSlot]:
    """Fuse the assignment into the slots.

    A matched slot is Kalman-updated, becomes ``tracked``, its clock resets and
    its confidence is the observation's own (detection × contact). An unmatched
    slot stays where its prediction left it and drops to ``predicted``; a
    ``lost`` slot is never reopened here — only :func:`reacquire_lost_slots`
    brings a lost player back, because that needs the pair comparison below.
    ``obs_covs``, when given, weights each fused observation by the noise
    model's court covariance for that row.

    When a second slot of the *same team* could have taken the same observation
    within ``AMBIGUITY_SCORE_MARGIN``, the update is kept but reported:
    ``ambiguous_with`` names the partner and the confidence is halved. Position
    may pick a winner; the kit does not, and a swap must not hide under a
    confidence figure.
    """
    by_slot_id = {slot.slot_id: slot for slot in slots}
    matched = dict(assignment.matches)
    updated: list[PlayerSlot] = []
    for slot in slots:
        if slot.track_state == STATE_LOST:
            updated.append(replace(slot))
            continue
        obs_index = matched.get(slot.slot_id)
        obs = None if obs_index is None else observations[obs_index]
        if obs is None or obs.contact_m is None:
            if slot.time_since_update_s > _DAMP_AFTER_UNMATCHED_S:
                mean = slot.state.mean.copy()
                mean[2] *= _PREDICT_VELOCITY_DAMPING
                mean[3] *= _PREDICT_VELOCITY_DAMPING
                damped = KalmanState(mean=mean, covariance=slot.state.covariance)
                updated.append(replace(slot, state=damped, track_state=STATE_PREDICTED))
            else:
                updated.append(replace(slot, track_state=STATE_PREDICTED))
            continue

        state, _ = update(
            slot.state,
            obs.contact_m[0],
            obs.contact_m[1],
            obs_cov=None if obs_covs is None else obs_covs.get((obs.t_s, obs.det_index)),
        )
        spd = math.hypot(float(state.mean[2]), float(state.mean[3]))
        if spd > MAX_PLAYER_SPEED_M_S:
            mean = state.mean.copy()
            mean[2] *= MAX_PLAYER_SPEED_M_S / spd
            mean[3] *= MAX_PLAYER_SPEED_M_S / spd
            state = KalmanState(mean=mean, covariance=state.covariance)
        rival_id = _contested_partner(slot, obs_index, assignment, by_slot_id)
        confidence = obs.confidence * obs.contact_conf
        if rival_id is not None:
            confidence *= AMBIGUITY_CONFIDENCE_FACTOR
        updated.append(
            replace(
                slot,
                state=state,
                track_state=STATE_TRACKED,
                time_since_update_s=0.0,
                last_observation=obs,
                confidence=_clamped(confidence),
                ambiguous_with=rival_id,
            )
        )
    return updated


def reacquire_lost_slots(
    slots: Sequence[PlayerSlot],
    unassigned_obs: Sequence[TrackObservation],
    observations: Sequence[TrackObservation],
    *,
    margin: float = AMBIGUITY_SCORE_MARGIN,
    obs_covs: Mapping[tuple[float, int], np.ndarray] | None = None,
) -> list[PlayerSlot]:
    """Try to bring ``lost`` slots back with the observations nobody took.

    Every candidate is scored for how well it fits a slot — position inside the
    assignment gate, and the within-pair appearance distance against what the
    slot last saw. Candidates are then handed to slots one-to-one, minimising
    total cost, so one box can never resurrect two players.

    A return is reported at full confidence only when the box is clearly this
    player's: no partner of the same team scores within ``margin`` of it, and
    the kit matches what the slot last saw. Otherwise the slot still reopens —
    the measurement is real — but with ``ambiguous_with`` naming the partner
    and a halved confidence. A box a *live* pair-mate is itself waiting for
    (nothing else in ``observations`` fits that player as well) is left to
    them, and the lost slot stays lost rather than being invented back.
    """
    lost = [slot for slot in slots if slot.track_state == STATE_LOST]
    candidates = [obs for obs in unassigned_obs if obs.contact_m is not None]
    if not lost or not candidates:
        return [replace(slot) for slot in slots]

    if len(candidates) > len(lost):
        # Spectators and umpires standing outside the sideline are not players
        # looking for a track: prefer in-play boxes whenever there are enough.
        in_play = [
            obs
            for obs in candidates
            if obs.contact_m is not None
            and abs(obs.contact_m[0]) <= HALF_WIDTH_M + _IN_PLAY_MARGIN_M
        ]
        if len(in_play) >= len(lost):
            candidates = in_play

    full_court = len(lost) == 4
    team_a_lost = [s for s in lost if s.team == "A"]
    team_b_lost = [s for s in lost if s.team == "B"]

    # With at least one player still live the halves are known, so a box on
    # the opponents' half is never this player's return. Under a full-court
    # loss nobody is live to pin the halves, and the paired assignment below
    # reads the sides from the kit instead, so the guard stays off there.
    sides: dict[int, int | None] = {
        slot.slot_id: None
        if full_court
        else _team_side(slot.team, slots, flipped=slot.end_switch_parity % 2 == 1)
        for slot in lost
    }

    scores: dict[tuple[int, int], float] = {}
    for slot in lost:
        team_lost_count = len(team_a_lost) if slot.team == "A" else len(team_b_lost)
        use_full = full_court or team_lost_count == 2
        side = sides[slot.slot_id]
        for index, obs in enumerate(candidates):
            if not use_full:
                scores[(slot.slot_id, index)] = _continuous_reacquire_score(slot, obs, slots)
            elif side is not None and obs.contact_m is not None and side * obs.contact_m[1] < -1.0:
                # The kit-driven pair scoring carries no side guard of its
                # own: with live opponents holding that half, a box there is
                # somebody else whatever the kit says.
                scores[(slot.slot_id, index)] = 0.0
            else:
                scores[(slot.slot_id, index)] = _full_reacquire_score(slot, obs)

    if full_court and len(candidates) >= 4:
        taken: dict[int, int] = _best_team_paired_one_to_one(lost, candidates, scores)
    else:
        taken = {}
        remaining_lost = list(lost)
        for team_lost in (team_a_lost, team_b_lost):
            if len(team_lost) == 2 and len(candidates) >= 2:
                anchor_obs = team_lost[0].anchor_observation
                if anchor_obs is not None and anchor_obs.contact_m is not None:
                    sign = 1 if anchor_obs.contact_m[1] > 0 else -1
                else:
                    sign = _team_side(team_lost[0].team, slots) or (
                        1 if team_lost[0].team == "B" else -1
                    )
                side_indices = [
                    idx
                    for idx, c in enumerate(candidates)
                    if c.contact_m is not None and c.contact_m[1] * sign >= -1.0
                ]
                if len(side_indices) >= 2:
                    _, best_map = _best_pair_assignment(team_lost, side_indices, scores)
                    taken.update(best_map)
                    for s in team_lost:
                        if s.slot_id in best_map and s in remaining_lost:
                            remaining_lost.remove(s)

        if remaining_lost:
            used_cands = set(taken.values())
            remaining_ids = {s.slot_id for s in remaining_lost}
            avail_scores: dict[tuple[int, int], float] = {}
            for (slot_id, index), value in scores.items():
                if slot_id not in remaining_ids or index in used_cands:
                    continue
                side = sides.get(slot_id)
                obs = candidates[index]
                if (
                    side is not None
                    and obs.contact_m is not None
                    and side * obs.contact_m[1] < -1.0
                ):
                    value = 0.0
                avail_scores[(slot_id, index)] = value
            more_taken = _best_one_to_one(remaining_lost, avail_scores)
            taken.update(more_taken)

    reacquired: list[PlayerSlot] = []
    for slot in lost:
        obs_index = taken.get(slot.slot_id)
        if obs_index is None:
            reacquired.append(replace(slot))
            continue
        obs = candidates[obs_index]
        if _live_partner_is_waiting_for(slot, obs, slots, observations, margin):
            reacquired.append(replace(slot))
            continue

        rival_id, rival_score = _best_partner_score(slot, obs, slots)
        ours = scores.get((slot.slot_id, obs_index), 0.0)
        ambiguous = rival_id is not None and rival_score >= ours - margin - _MARGIN_TOLERANCE
        doubtful = ambiguous or _appearance_distance(slot, obs) > REAPPEAR_APPEARANCE_MAX

        d_reacq = math.hypot(
            obs.contact_m[0] - float(slot.state.mean[0]),
            obs.contact_m[1] - float(slot.state.mean[1]),
        )
        if float(slot.state.covariance[0, 0]) > 0.1 or d_reacq > _REACQUIRE_RESET_DIST_M:
            # The belief is spread wide, or the box is a jump across the
            # court: fusing through the old cross-covariances would invent a
            # velocity from the discontinuity.
            state = init_kalman(
                obs.contact_m[0], obs.contact_m[1], pos_var=_REACQUIRE_RESET_INIT_VAR_M2
            )
        else:
            state, _ = update(
                slot.state,
                obs.contact_m[0],
                obs.contact_m[1],
                obs_cov=None
                if obs_covs is None
                else obs_covs.get((obs.t_s, obs.det_index)),
            )
        confidence = obs.confidence * obs.contact_conf
        if doubtful:
            confidence *= AMBIGUITY_CONFIDENCE_FACTOR
        reacquired.append(
            replace(
                slot,
                state=state,
                track_state=STATE_TRACKED,
                time_since_update_s=0.0,
                last_observation=obs,
                confidence=_clamped(confidence),
                ambiguous_with=rival_id if ambiguous else None,
            )
        )
    return _merge_back(slots, reacquired)


def detect_end_switch(
    y_histories: Mapping[int, Sequence[float]],
    window_s: float = END_SWITCH_MAX_DURATION_S,
    *,
    step_s: float = HISTORY_STEP_S,
) -> bool:
    """True when all four players crossed ``y = 0`` inside one ``window_s``.

    ``y_histories`` maps ``player_id`` to that player's y positions on the
    shared output grid, sampled every ``step_s`` seconds; the crossing times
    come from the sample index times that step, so the window stays a duration
    whatever the sampling rate. The histories may cross several times (end
    switches recur) and the test is whether *some* window of ``window_s``
    seconds holds a crossing from every player.

    Fewer than four players, or any player who never crossed, is not a switch:
    a half-court movement is not the sides changing ends.
    """
    if len(y_histories) < 4:
        return False

    events: list[tuple[float, int]] = []
    for player_id, ys in y_histories.items():
        crossings = _crossing_times(ys, step_s)
        if not crossings:
            return False
        events.extend((time_s, player_id) for time_s in crossings)
    events.sort()

    seen: Counter[int] = Counter()
    covered = 0
    left = 0
    for time_s, player_id in events:
        if seen[player_id] == 0:
            covered += 1
        seen[player_id] += 1
        while covered == len(y_histories):
            if time_s - events[left][0] <= window_s + _WINDOW_TOLERANCE_S:
                return True
            leaving = events[left][1]
            seen[leaving] -= 1
            if seen[leaving] == 0:
                covered -= 1
            left += 1
    return False


# --------------------------------------------------------------------------
# internals
# --------------------------------------------------------------------------


def _without_velocity(state: KalmanState) -> KalmanState:
    """The same position and uncertainty, standing still."""
    mean = state.mean.copy()
    mean[2] = 0.0
    mean[3] = 0.0
    return KalmanState(mean=mean, covariance=state.covariance.copy())


def _advance_over_long_gap(
    slot: PlayerSlot,
    dt_s: float,
    process_noise_sd: float,
) -> PlayerSlot:
    """Carry a slot across an inter-shot gap without flying off the court.

    A live slot runs along its velocity only for the rest of its prediction
    window, then stands still while the covariance grows over the rest of the
    gap — a player who left the frame is not still sprinting five minutes
    later. A slot already lost keeps its position and its clock but widens
    its uncertainty across the gap, so the new shot can find it again instead
    of failing the Mahalanobis gate forever.
    """
    if slot.track_state == STATE_LOST:
        state = _without_velocity(
            predict(_without_velocity(slot.state), dt_s, process_noise_sd=process_noise_sd)
        )
        return replace(slot, state=state)
    rem_s = max(0.0, PREDICT_MAX_S - slot.time_since_update_s)
    step1 = math.copysign(rem_s, dt_s)
    partial = predict(slot.state, step1, process_noise_sd=process_noise_sd)
    state = predict(_without_velocity(partial), dt_s - step1, process_noise_sd=process_noise_sd)
    return replace(
        slot,
        state=state,
        track_state=STATE_LOST,
        time_since_update_s=slot.time_since_update_s + abs(dt_s),
    )


def _clamped(confidence: float) -> float:
    return max(0.0, min(1.0, confidence))


def _appearance_distance(slot: PlayerSlot, obs: TrackObservation) -> float:
    """How far this observation's kit is from what the slot last saw."""
    if slot.last_observation is None:
        return NEUTRAL_APPEARANCE_DISTANCE
    return pairwise_player_distance(slot.last_observation, obs)


def _fit_score(slot: PlayerSlot, obs: TrackObservation) -> float:
    """How well one observation fits one slot, 1.0 down to 0.0.

    ``0.0`` means it cannot be this player: the box is outside the position
    gate. Half the score is position, half is the within-pair appearance —
    shoes and physique, which are the only things separating a pair.
    """
    if obs.contact_m is None:
        return 0.0
    distance = mahalanobis_distance(slot.state, obs.contact_m[0], obs.contact_m[1])
    if distance > DEFAULT_MAHALANOBIS_GATE:
        return 0.0
    position = 1.0 - distance / DEFAULT_MAHALANOBIS_GATE
    appearance = 1.0 - min(_appearance_distance(slot, obs), 1.0)
    return _SCORE_POSITION_WEIGHT * position + _SCORE_APPEARANCE_WEIGHT * appearance


def _team_side(
    team: str, slots: Sequence[PlayerSlot], *, flipped: bool = False
) -> int | None:
    """Which side of the net (the sign of y) this team is on, or None.

    The team's own live players decide first; when they all hug the net the
    opposing team's live players pin the side from the other direction; as a
    last resort the team's own lost slots — holding the last trusted
    positions — still say where the team was. ``flipped`` marks a closed
    end switch: live evidence already speaks for the present and is left
    alone, but the remembered halves predate the changeover, so that one
    fallback is read from the other side.
    """

    def side_of(candidates: Sequence[PlayerSlot]) -> int | None:
        ys = [float(s.state.mean[1]) for s in candidates if abs(float(s.state.mean[1])) > 1.0]
        if ys and all(y > 0.0 for y in ys):
            return 1
        if ys and all(y < 0.0 for y in ys):
            return -1
        return None

    side = side_of([s for s in slots if s.team == team and s.track_state != STATE_LOST])
    if side is not None:
        return side
    side = side_of([s for s in slots if s.team != team and s.track_state != STATE_LOST])
    if side is not None:
        return -side
    side = side_of([s for s in slots if s.team == team])
    if side is not None and flipped:
        return -side
    return side


def _continuous_reacquire_score(
    slot: PlayerSlot,
    obs: TrackObservation,
    slots: Sequence[PlayerSlot],
) -> float:
    """How well one observation returns one lost slot during continuous play.

    Inside a shot the court sides are known, so two guards come before the
    fit: a box on the opponents' half is never this player's return, and a
    box a live pair-mate is standing on — or plainly owns — is that player's
    measurement, not a resurrection. When both guards pass the ordinary fit
    score decides; and when a frozen covariance has shrunk the gate around a
    stale prediction, a same-side fallback on kit and distance still lets
    the player come back.
    """
    if obs.contact_m is None:
        return 0.0
    # Live players always speak for the present, so a closed end switch
    # cannot stale them; only the last-trusted fallback remembers the
    # pre-changeover halves, and an odd parity flips that one piece of
    # evidence. The guard itself never disappears - after a switch the
    # far half is still not this player's return, it is simply the other
    # far half (sample2-wide acceptance: dropping the guard let a lost
    # player take an opponent's box across the net).
    side = _team_side(slot.team, slots, flipped=slot.end_switch_parity % 2 == 1)
    if side is not None and side * obs.contact_m[1] < -1.0:
        return 0.0
    d_self = math.hypot(
        obs.contact_m[0] - float(slot.state.mean[0]),
        obs.contact_m[1] - float(slot.state.mean[1]),
    )
    for other in slots:
        if (
            other.slot_id == slot.slot_id
            or other.team != slot.team
            or other.track_state == STATE_LOST
        ):
            continue
        d_other = math.hypot(
            obs.contact_m[0] - float(other.state.mean[0]),
            obs.contact_m[1] - float(other.state.mean[1]),
        )
        if d_self > 1.5 and (d_other < 0.85 or (d_self > 3.5 and d_other * 2.0 < d_self)):
            return 0.0
    base = _fit_score(slot, obs)
    if base > 0.0:
        return base
    depth_margin = (
        _FULL_LONG_LOSS_Y_MARGIN_M
        if slot.time_since_update_s > _FULL_LOST_LONG_S
        else 3.0
    )
    if (
        side is not None
        and side * obs.contact_m[1] >= -0.5
        and abs(obs.contact_m[0]) <= HALF_WIDTH_M + _IN_PLAY_MARGIN_M
        and abs(obs.contact_m[1]) <= HALF_LENGTH_M + depth_margin
    ):
        pos_s = 1.0 - min(d_self / 25.0, 0.9)
        if slot.last_observation is None:
            team_d = NEUTRAL_APPEARANCE_DISTANCE
        else:
            team_d = team_appearance_distance(slot.last_observation, obs)
        pair_d = _appearance_distance(slot, obs)
        app_s = 0.5 * (1.0 - min(team_d, 1.0)) + 0.5 * (1.0 - min(pair_d, 1.0))
        return 0.2 * pos_s + 0.4 * app_s
    return 0.0


def _full_reacquire_score(slot: PlayerSlot, obs: TrackObservation) -> float:
    """How well one observation fits one slot when the whole court is lost.

    After a long gap or loss, every slot's covariance is large or its
    position is stale (from walk-and-talk). The kit colour decides the team;
    shoes and physique nudge inside the pair; and the distance from the net
    keeps a baseliner from taking a net player's box, referenced to the
    trusted anchor observation.
    """
    if obs.contact_m is None:
        return 0.0
    long_loss = slot.time_since_update_s > _FULL_LOST_LONG_S
    depth_margin = _FULL_LONG_LOSS_Y_MARGIN_M if long_loss else 6.0
    if (
        abs(obs.contact_m[0]) > HALF_WIDTH_M + _IN_PLAY_MARGIN_M
        or abs(obs.contact_m[1]) > HALF_LENGTH_M + depth_margin
    ):
        return 0.0

    ref_obs = (
        slot.anchor_observation if slot.anchor_observation is not None else slot.last_observation
    )
    if ref_obs is None:
        team_sim = 1.0 - NEUTRAL_APPEARANCE_DISTANCE
        ref_y = float(slot.state.mean[1])
    else:
        team_sim = 1.0 - min(team_appearance_distance(ref_obs, obs), 1.0)
        ref_y = (
            float(ref_obs.contact_m[1])
            if ref_obs.contact_m is not None
            else float(slot.state.mean[1])
        )
    pair_sim = 1.0 - min(_appearance_distance(slot, obs), 1.0)
    role_sim = 1.0 - min(abs(abs(ref_y) - abs(obs.contact_m[1])) / _FULL_ROLE_SCALE_M, 1.0)
    return (
        _FULL_TEAM_WEIGHT * team_sim + _FULL_PAIR_WEIGHT * pair_sim + _FULL_ROLE_WEIGHT * role_sim
    )


def _best_pair_assignment(
    pair_slots: Sequence[PlayerSlot],
    side_indices: Sequence[int],
    scores: Mapping[tuple[int, int], float],
) -> tuple[float, dict[int, int]]:
    """Best one-to-one assignment of one team's two slots onto one court side."""
    if len(pair_slots) != 2 or len(side_indices) < 2:
        return -1.0, {}
    s0, s1 = pair_slots[0].slot_id, pair_slots[1].slot_id
    best_total = -1.0
    best_map: dict[int, int] = {}
    for i in range(len(side_indices)):
        for j in range(len(side_indices)):
            if i == j:
                continue
            c0, c1 = side_indices[i], side_indices[j]
            v0 = scores.get((s0, c0), 0.0)
            v1 = scores.get((s1, c1), 0.0)
            if v0 <= 0.0 or v1 <= 0.0:
                continue
            total = v0 + v1
            if total > best_total:
                best_total = total
                best_map = {s0: c0, s1: c1}
    return best_total, best_map


def _best_team_paired_one_to_one(
    lost: Sequence[PlayerSlot],
    candidates: Sequence[TrackObservation],
    scores: Mapping[tuple[int, int], float],
) -> dict[int, int]:
    """Assign 4 lost slots by keeping each team's pair on the same side of the net (§5.6-2)."""
    ordered = sorted(
        range(len(candidates)),
        key=lambda idx: candidates[idx].contact_m[1] if candidates[idx].contact_m else 0.0,
    )
    mid = len(ordered) // 2
    near_side = ordered[:mid]
    far_side = ordered[mid:]
    team_a = [s for s in lost if s.team == "A"]
    team_b = [s for s in lost if s.team == "B"]
    if len(team_a) != 2 or len(team_b) != 2:
        return _best_one_to_one(lost, scores)

    score_a_near, map_a_near = _best_pair_assignment(team_a, near_side, scores)
    score_b_far, map_b_far = _best_pair_assignment(team_b, far_side, scores)
    normal_total = score_a_near + score_b_far if score_a_near > 0.0 and score_b_far > 0.0 else -1.0

    score_a_far, map_a_far = _best_pair_assignment(team_a, far_side, scores)
    score_b_near, map_b_near = _best_pair_assignment(team_b, near_side, scores)
    switched_total = (
        score_a_far + score_b_near if score_a_far > 0.0 and score_b_near > 0.0 else -1.0
    )

    if normal_total < 0.0 and switched_total < 0.0:
        return _best_one_to_one(lost, scores)
    if normal_total >= switched_total:
        return {**map_a_near, **map_b_far}
    return {**map_a_far, **map_b_near}


_BIG_COST = 1e6


def _best_one_to_one(
    lost: Sequence[PlayerSlot],
    scores: Mapping[tuple[int, int], float],
) -> dict[int, int]:
    """Pair lost slots with candidates one-to-one, best total score first."""
    if not scores:
        return {}
    candidates = max(index for _, index in scores) + 1
    matrix = np.full((len(lost), candidates), _BIG_COST, dtype=np.float64)
    for row, slot in enumerate(lost):
        for index in range(candidates):
            score = scores.get((slot.slot_id, index), _NOT_AVAILABLE)
            if score > 0.0:
                matrix[row, index] = 1.0 - score

    if np.all(matrix >= _BIG_COST):
        return {}  # every candidate is outside every slot's gate

    rows, columns = linear_sum_assignment(matrix)
    return {
        lost[row].slot_id: int(column)
        for row, column in zip(rows, columns, strict=True)
        if matrix[row, column] < _BIG_COST
    }


def _best_partner_score(
    slot: PlayerSlot,
    obs: TrackObservation,
    slots: Sequence[PlayerSlot],
) -> tuple[int | None, float]:
    """The rival of the same pair who wants this observation most."""
    best_id: int | None = None
    best_score = 0.0
    for other in slots:
        if other.slot_id == slot.slot_id or other.team != slot.team:
            continue
        score = _fit_score(other, obs)
        if score > best_score:
            best_id, best_score = other.player_id, score
    return best_id, best_score


def _live_partner_is_waiting_for(
    slot: PlayerSlot,
    obs: TrackObservation,
    slots: Sequence[PlayerSlot],
    observations: Sequence[TrackObservation],
    margin: float,
) -> bool:
    """True when a live pair-mate has nothing else that fits it as well.

    A tracked player of the same pair who is short of measurements would take
    this box for itself, so it is that player's evidence — handing it to the
    missing one would leave the tracked player predicted and fabricate the
    missing one. When that player has a better-fitting box in this mesh, it is
    not waiting and the return can go ahead.
    """
    for other in slots:
        if other.slot_id == slot.slot_id or other.team != slot.team:
            continue
        if other.track_state == STATE_LOST:
            continue
        best_for_other = max((_fit_score(other, o) for o in observations), default=0.0)
        if _fit_score(other, obs) >= best_for_other - margin - _MARGIN_TOLERANCE:
            return True
    return False


def _contested_partner(
    slot: PlayerSlot,
    obs_index: int,
    assignment: AssignmentResult,
    by_slot_id: Mapping[int, PlayerSlot],
) -> int | None:
    """The partner whose assignment cost for this box is inside the margin."""
    chosen = assignment.costs.get((slot.slot_id, obs_index))
    if chosen is None:
        return None
    closest_id: int | None = None
    closest_gap = math.inf
    for (other_slot_id, other_index), cost in assignment.costs.items():
        if other_index != obs_index or other_slot_id == slot.slot_id:
            continue
        other = by_slot_id[other_slot_id]
        if other.team != slot.team:
            continue  # the other team's kit already tells them apart
        gap = abs(cost - chosen)
        if gap < closest_gap:
            closest_id, closest_gap = other.player_id, gap
    if closest_gap < AMBIGUITY_SCORE_MARGIN + _MARGIN_TOLERANCE:
        return closest_id
    return None


def _crossing_times(ys: Sequence[float], step_s: float) -> list[float]:
    """When this y trace crossed the net, in seconds from the grid start.

    A sign change is a crossing at the first sample on the far side; a sample
    sitting exactly on the line is a crossing at that sample.
    """
    times: list[float] = []
    sign = 0
    for index, y_m in enumerate(ys):
        if y_m == 0.0:
            times.append(index * step_s)
            continue
        current = 1 if y_m > 0.0 else -1
        if sign != 0 and current != sign:
            times.append(index * step_s)
        sign = current
    return times


def _merge_back(
    slots: Sequence[PlayerSlot],
    changed: Sequence[PlayerSlot],
) -> list[PlayerSlot]:
    """The full four-slot list with the reacquired slots swapped in."""
    by_slot_id = {slot.slot_id: slot for slot in changed}
    return [by_slot_id.get(slot.slot_id, replace(slot)) for slot in slots]
