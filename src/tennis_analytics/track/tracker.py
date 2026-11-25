"""Orchestrate the four player tracks from the observation cache, video-free.

``run_tracking`` is the whole of design §5 in one pass: filter the cache by
the shared S2 court gate, find the consensus anchor (and fail, never guess,
if the four never line up), open the four slots there, then walk the meshes
**forward** from the anchor to the end of the video and **backward** from the
anchor to its start with negative ``dt`` — the same state machine rewinding
the Kalman means (design §5.4/§9). Mesh by mesh each scan repeats
:func:`advance_slots` → :func:`assign_slots` → :func:`apply_assignment` →
:func:`reacquire_lost_slots`; only live slots enter the cost matrix, so the
box of a ``lost`` player stays unassigned for the reacquisition instead of
being silently dropped by the update.

While all four y traces show a crossing inside one end-switch window, the
process noise is loosened for the next step (design §5.6-4: predictions are
doubtful at the departure and arrival of a changeover). Every mesh records
the four slot states; the rows for the ``output_step_s`` grid extrapolate
the nearest mesh's states by Kalman, ``lost`` rows carry no coordinates, and
the quality sidecar (§5.8) reports the anchor, the team judgement, and every
ambiguous, lost, reacquired and switched interval.
"""

import bisect
import dataclasses
import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from tennis_analytics.track.anchor import AnchorNotFoundError, SlotInit, find_anchor
from tennis_analytics.track.assoc import AssignmentResult, assign_slots
from tennis_analytics.track.kalman import (
    DEFAULT_PROCESS_NOISE_SD_M,
    KalmanState,
    predict,
    rts_smooth_states,
)
from tennis_analytics.track.noise_model import estimate_observation_covariances
from tennis_analytics.track.non_players import filter_stationary_non_players
from tennis_analytics.track.observation import TrackObservation, filter_court_zone
from tennis_analytics.track.output import (
    DEFAULT_OUTPUT_STEP_S,
    TrackingResult,
    TrackRow,
)
from tennis_analytics.track.slots import (
    END_SWITCH_MAX_DURATION_S,
    PREDICT_MAX_S,
    STATE_LOST,
    STATE_TRACKED,
    PlayerSlot,
    advance_slots,
    apply_assignment,
    detect_end_switch,
    reacquire_lost_slots,
    slots_from_anchor,
)
from tennis_analytics.track.zones import within_continuation_zone

# Court-plane acceleration process noise during rally tracking [m/s^2] (§9:
# real players decelerate and reverse at 3-5 m/s^2, where the 0.5 m/s^2 Kalman
# unit-test default under-weights velocity changes and drops turning players).
TRACKER_PROCESS_NOISE_SD_M = 4.0 * DEFAULT_PROCESS_NOISE_SD_M
# A changeover doubles the process noise while the switch window is detected
# (§9 provisional: how far to doubt the prediction is the implementer's call).
_SWITCH_PROCESS_NOISE_FACTOR = 2.0
# Mahalanobis gate for the continuous-scan assignment: wider than the assoc
# default so a turning or briefly occluded player is not dropped — the step
# guards below replace what the tighter gate used to catch.
_TRACKER_MAHALANOBIS_GATE = 5.5
# Euclidean step above which a match is rejected outright: no player moves
# that far between two meshes.
_MAX_ASSIGN_STEP_M = 4.0
# A step longer than this may not take a box that an unmatched slot stands
# closer to — that box is the unmatched player's evidence, not a swallow.
_SWALLOW_STEP_M = 2.5
_SWALLOW_MARGIN_M = 0.5
# A live slot whose prediction has walked this deep (toward the fence or along
# the sideline) is matched from the continuation zone instead of the court
# zone: its player has likely chased the ball past the court-zone edge.
_DEEP_PRED_Y_M = 14.5
_DEEP_PRED_X_M = 4.8
# Guards so a grid point exactly at a mesh time, or a window exactly at its
# limit, reads as inside rather than outside on float round-off.
_TIME_TOLERANCE_S = 1e-9


class AnchorNotFound(ValueError):
    """No consensus anchor in this video: initialising anyway would be a guess."""


def run_tracking(
    observations: Sequence[TrackObservation],
    *,
    output_step_s: float = DEFAULT_OUTPUT_STEP_S,
) -> TrackingResult:
    """Track the four players through a whole video's worth of observations.

    ``observations`` is the court-zone-filterable cache (rows without a
    court position are reported, never placed). Raises :class:`AnchorNotFound`
    when the four players never form a stable two-versus-two.
    """
    if output_step_s <= 0.0:
        raise ValueError(f"output_step_s must be positive, got {output_step_s}")

    with_contact = [obs for obs in observations if obs.contact_m is not None]
    no_contact_count = len(observations) - len(with_contact)
    with_contact, stationary_dropped = filter_stationary_non_players(with_contact)
    inside, out_of_zone = filter_court_zone(with_contact)
    try:
        anchor = find_anchor(inside)
    except AnchorNotFoundError as error:
        raise AnchorNotFound(f"cannot initialise the tracker: {error}") from error

    meshes = _meshes_by_time(inside)
    continuation_meshes = _meshes_by_time(
        [obs for obs in with_contact if within_continuation_zone(obs.contact_m)]
    )
    # The scan grid is the continuation mesh times: a superset of the court
    # mesh times, so a deep slot's out-of-zone observations are still walked.
    times = sorted(continuation_meshes)
    anchor_t = anchor.slots[0].initial_observation.t_s
    mesh_step_s = _mesh_step(times)
    covariances = estimate_observation_covariances(with_contact)

    records: dict[float, tuple[PlayerSlot, ...]] = {}
    switch_events, unassigned_in_zone = _scan_both_ways(
        anchor.slots,
        times,
        meshes,
        continuation_meshes,
        covariances,
        anchor_t,
        records,
        mesh_step_s,
    )

    rows = _build_rows(records, times, output_step_s, anchor_t)
    ambiguous, lost, reacquisitions = _interval_reports(records)
    quality: dict[str, Any] = {
        "anchor": {
            "start_t": anchor.start_t,
            "end_t": anchor.end_t,
            "team_color_match": anchor.team_color_match,
        },
        "team": dataclasses.asdict(anchor.team_judgement),
        "ambiguous_intervals": ambiguous,
        "lost_intervals": lost,
        "reacquisitions": reacquisitions,
        "switch_events": switch_events,
        "zone_report": {"out_of_zone": out_of_zone, "unassigned_in_zone": unassigned_in_zone},
        "no_contact_count": no_contact_count,
        "stationary_filtered": stationary_dropped,
        "end_switch_parity": _max_end_switch_parity(records),
    }
    return TrackingResult(rows=rows, quality=quality)


# --------------------------------------------------------------------------
# the scans
# --------------------------------------------------------------------------


def _meshes_by_time(
    inside: Sequence[TrackObservation],
) -> dict[float, list[TrackObservation]]:
    """In-court observations grouped by their mesh time, det order within."""
    meshes: dict[float, list[TrackObservation]] = {}
    for obs in sorted(inside, key=lambda o: (o.t_s, o.det_index)):
        assert obs.contact_m is not None  # filter_court_zone guarantees this
        meshes.setdefault(obs.t_s, []).append(obs)
    return meshes


def _mesh_step(times: Sequence[float]) -> float:
    """The thinning-grid period: the smallest positive gap between meshes."""
    gaps = [
        second - first
        for first, second in itertools.pairwise(times)
        if second - first > _TIME_TOLERANCE_S
    ]
    return min(gaps) if gaps else DEFAULT_OUTPUT_STEP_S


def _scan_both_ways(
    inits: Sequence[SlotInit],
    times: Sequence[float],
    meshes: Mapping[float, list[TrackObservation]],
    continuation_meshes: Mapping[float, list[TrackObservation]],
    covariances: Mapping[tuple[float, int], np.ndarray],
    anchor_t: float,
    records: dict[float, tuple[PlayerSlot, ...]],
    mesh_step_s: float,
) -> tuple[list[dict[str, float]], int]:
    """Walk forward from the anchor, then backward, recording every mesh."""
    events: list[dict[str, float]] = []
    unassigned = 0

    forward_times = [t_s for t_s in times if t_s > anchor_t + _TIME_TOLERANCE_S]
    forward_events, forward_unassigned = _scan(
        slots_from_anchor(inits),
        anchor_t,
        forward_times,
        meshes,
        continuation_meshes,
        covariances,
        records,
        mesh_step_s,
    )
    events.extend(forward_events)
    unassigned += forward_unassigned

    backward_times = [t_s for t_s in reversed(times) if t_s < anchor_t - _TIME_TOLERANCE_S]
    backward_events, backward_unassigned = _scan(
        slots_from_anchor(inits),
        anchor_t,
        backward_times,
        meshes,
        continuation_meshes,
        covariances,
        records,
        mesh_step_s,
    )
    events.extend(backward_events)
    unassigned += backward_unassigned

    events.sort(key=lambda event: event["start_t"])
    return events, unassigned


def _filter_swallowed_matches(
    live: Sequence[PlayerSlot],
    mesh: Sequence[TrackObservation],
    assignment: AssignmentResult,
) -> AssignmentResult:
    """Reject matches where a wide slot takes a box a nearer slot waits for.

    A slot whose covariance has spread can win the Hungarian pairing for a
    box that sits on an unmatched slot: the wide slot swallows the tighter
    one's measurement and both players end up wrong. Any match that steps
    further than a player can move between meshes, or further than an
    unmatched slot by more than the margin, is unmade — the slot and the
    box both go back to the unmatched side for reacquisition to judge.
    """
    by_slot_id = {slot.slot_id: slot for slot in live}
    rejected_slots: set[int] = set()
    rejected_obs: set[int] = set()
    for slot_id, obs_index in assignment.matches:
        obs = mesh[obs_index]
        if obs.contact_m is None:
            continue
        slot = by_slot_id[slot_id]
        d_self = math.hypot(
            obs.contact_m[0] - float(slot.state.mean[0]),
            obs.contact_m[1] - float(slot.state.mean[1]),
        )
        if d_self > _MAX_ASSIGN_STEP_M:
            rejected_slots.add(slot_id)
            rejected_obs.add(obs_index)
            continue
        if d_self > _SWALLOW_STEP_M:
            for other_id in assignment.unmatched_slots:
                other = by_slot_id[other_id]
                d_other = math.hypot(
                    obs.contact_m[0] - float(other.state.mean[0]),
                    obs.contact_m[1] - float(other.state.mean[1]),
                )
                if d_other + _SWALLOW_MARGIN_M < d_self:
                    rejected_slots.add(slot_id)
                    rejected_obs.add(obs_index)
                    break
    if not rejected_slots:
        return assignment
    return AssignmentResult(
        matches=tuple(m for m in assignment.matches if m[0] not in rejected_slots),
        unmatched_slots=tuple(sorted(set(assignment.unmatched_slots) | rejected_slots)),
        unmatched_observations=tuple(
            sorted(set(assignment.unmatched_observations) | rejected_obs)
        ),
        costs=assignment.costs,
    )


def _scan(
    slots: list[PlayerSlot],
    start_t: float,
    ordered_times: Sequence[float],
    meshes: Mapping[float, list[TrackObservation]],
    continuation_meshes: Mapping[float, list[TrackObservation]],
    covariances: Mapping[tuple[float, int], np.ndarray],
    records: dict[float, tuple[PlayerSlot, ...]],
    mesh_step_s: float,
) -> tuple[list[dict[str, float]], int]:
    """Walk the given mesh times once, in scan order, filling ``records``.

    ``ordered_times`` is ascending for the forward scan and descending (so
    ``dt`` is negative) for the backward scan — the same machinery rewinds
    the positions while the no-observation clock still runs forward. When a
    live slot stands deep, its mesh is taken from the continuation zone so
    the player chasing a ball past the court-zone edge keeps being seen.
    ``covariances`` weights each fused observation by the noise model's
    court covariance where it could place the row.
    """
    watcher = _EndSwitchWatcher(mesh_step_s)
    records[start_t] = tuple(slots)
    watcher.observe(start_t, _ys_of(slots))
    unassigned_count = 0

    prev_t = start_t
    for t_s in ordered_times:
        dt_s = t_s - prev_t
        slots = advance_slots(
            slots,
            dt_s,
            process_noise_sd=TRACKER_PROCESS_NOISE_SD_M
            * (_SWITCH_PROCESS_NOISE_FACTOR if watcher.active else 1.0),
        )
        mesh = meshes.get(t_s, [])
        live = [slot for slot in slots if slot.track_state != STATE_LOST]
        if any(_is_deep(slot) for slot in live):
            mesh = continuation_meshes.get(t_s, mesh)
        assignment = assign_slots(live, mesh, gate=_TRACKER_MAHALANOBIS_GATE, obs_covs=covariances)
        assignment = _filter_swallowed_matches(live, mesh, assignment)
        unassigned_count += len(assignment.unmatched_observations)
        slots = apply_assignment(slots, mesh, assignment, obs_covs=covariances)
        if assignment.unmatched_observations:
            unassigned = [mesh[index] for index in assignment.unmatched_observations]
            slots = reacquire_lost_slots(slots, unassigned, mesh, obs_covs=covariances)
        records[t_s] = tuple(slots)
        was_active = watcher.active
        watcher.observe(t_s, _ys_of(slots))
        if watcher.active and not was_active:
            # The end switch just became real (all four crossed inside one
            # window): from here on the players hold the opposite halves,
            # and every slot's side expectation flips.
            slots = [
                dataclasses.replace(slot, end_switch_parity=slot.end_switch_parity + 1)
                for slot in slots
            ]
        prev_t = t_s

    watcher.close(prev_t)
    return watcher.events, unassigned_count


def _is_deep(slot: PlayerSlot) -> bool:
    """Has a live slot's prediction walked near the fence or the sideline?"""
    mean = slot.state.mean
    return abs(float(mean[1])) >= _DEEP_PRED_Y_M or abs(float(mean[0])) >= _DEEP_PRED_X_M


def _max_end_switch_parity(records: Mapping[float, tuple[PlayerSlot, ...]]) -> dict[int, int]:
    """How many end-switch intervals each player's scan closed, by player id."""
    parity: dict[int, int] = {}
    for mesh_slots in records.values():
        for slot in mesh_slots:
            current = parity.get(slot.player_id, 0)
            parity[slot.player_id] = max(current, slot.end_switch_parity)
    return parity


def _ys_of(slots: Sequence[PlayerSlot]) -> dict[int, float]:
    return {slot.player_id: float(slot.state.mean[1]) for slot in slots}


class _EndSwitchWatcher:
    """Open and close end-switch intervals from the trailing y histories.

    Each mesh feeds its four slot positions into short per-player histories
    and asks :func:`detect_end_switch` whether some ``window_s`` inside the
    trailing samples holds a crossing from every player. While that holds,
    the switch interval stays open; when the crossings age out of the window
    the interval closes and the process noise returns to normal.
    """

    def __init__(self, step_s: float) -> None:
        self._step_s = step_s
        self._keep = max(8, math.ceil(END_SWITCH_MAX_DURATION_S / step_s) + 2)
        self._ys: dict[int, list[float]] = {}
        self.active = False
        self.events: list[dict[str, float]] = []
        self._open_start: float | None = None

    def observe(self, t_s: float, y_by_player: Mapping[int, float]) -> None:
        for player_id, y_m in y_by_player.items():
            self._ys.setdefault(player_id, []).append(y_m)
        window = {pid: ys[-self._keep :] for pid, ys in self._ys.items()}
        self.active = detect_end_switch(window, step_s=self._step_s)
        if self.active and self._open_start is None:
            self._open_start = t_s
        elif not self.active and self._open_start is not None:
            self.events.append({"start_t": self._open_start, "end_t": t_s})
            self._open_start = None

    def close(self, t_s: float) -> None:
        """Close an interval still open when the scan ends."""
        if self._open_start is not None:
            self.events.append({"start_t": self._open_start, "end_t": t_s})
            self._open_start = None


# --------------------------------------------------------------------------
# the output grid
# --------------------------------------------------------------------------


def _build_rows(
    records: Mapping[float, tuple[PlayerSlot, ...]],
    times: Sequence[float],
    step_s: float,
    anchor_t: float,
) -> tuple[TrackRow, ...]:
    """Four rows per grid second, extrapolating the nearest mesh's slot state.

    Each player's runs of consecutive ``tracked`` meshes are RTS-smoothed
    first - the forward side in scan order, the backward side in its own
    (reversed) scan order - so a row reports the best estimate the whole
    scan held at that moment, not only what the causal filter knew then.
    Predicted and lost meshes keep their raw states: there is no measurement
    to refine.
    """
    smoothed = _smoothed_tracked_states(records, anchor_t)
    t_first, t_last = times[0], times[-1]
    count = math.floor((t_last - t_first) / step_s + _TIME_TOLERANCE_S) + 1
    rows: list[TrackRow] = []
    for index in range(count):
        t_s = t_first + index * step_s
        mesh_t = _nearest_mesh(times, t_s)
        for slot in records[mesh_t]:
            rows.append(_row_at(t_s, mesh_t, slot, smoothed.get((mesh_t, slot.player_id))))
    return tuple(rows)


def _smoothed_tracked_states(
    records: Mapping[float, tuple[PlayerSlot, ...]],
    anchor_t: float,
) -> dict[tuple[float, int], KalmanState]:
    """RTS-smooth every run of consecutive tracked meshes, per player."""
    times = sorted(records)
    forward = [t_s for t_s in times if t_s >= anchor_t - _TIME_TOLERANCE_S]
    backward = [t_s for t_s in times if t_s < anchor_t - _TIME_TOLERANCE_S]
    player_ids = sorted({slot.player_id for slots in records.values() for slot in slots})

    smoothed: dict[tuple[float, int], KalmanState] = {}
    for player_id in player_ids:
        for run_times, reversed_scan in ((forward, False), (backward, True)):
            for run in _tracked_runs(run_times, player_id, records):
                states = [_slot_of(records[t_s], player_id).state for t_s in run]
                dts = [b - a for a, b in itertools.pairwise(run)]
                if reversed_scan:
                    states = states[::-1]
                    dts = [-d for d in dts[::-1]]
                result = rts_smooth_states(
                    states, dts, process_noise_sd=TRACKER_PROCESS_NOISE_SD_M
                )
                if reversed_scan:
                    result = result[::-1]
                for t_s, state in zip(run, result, strict=True):
                    smoothed[(t_s, player_id)] = state
    return smoothed


def _tracked_runs(
    times: Sequence[float],
    player_id: int,
    records: Mapping[float, tuple[PlayerSlot, ...]],
) -> list[list[float]]:
    """Maximal runs of at least two meshes where this player was ``tracked``.

    ``times`` is the scan grid in the direction the scan ran, so adjacency
    in the list is adjacency in time.
    """
    runs: list[list[float]] = []
    current: list[float] = []
    for t_s in times:
        slot = _slot_of(records[t_s], player_id)
        if slot is not None and slot.track_state == STATE_TRACKED:
            current.append(t_s)
        else:
            if len(current) >= 2:
                runs.append(current)
            current = []
    if len(current) >= 2:
        runs.append(current)
    return runs


def _slot_of(slots: Sequence[PlayerSlot], player_id: int) -> PlayerSlot | None:
    return next((slot for slot in slots if slot.player_id == player_id), None)


def _nearest_mesh(times: Sequence[float], t_s: float) -> float:
    index = bisect.bisect_left(times, t_s)
    candidates = [times[j] for j in (index - 1, index) if 0 <= j < len(times)]
    return min(candidates, key=lambda mesh: (abs(mesh - t_s), mesh))


def _row_at(
    grid_t: float,
    mesh_t: float,
    slot: PlayerSlot,
    smoothed_state: KalmanState | None = None,
) -> TrackRow:
    if slot.track_state == STATE_LOST:
        # A position with no claim to it: who is missing, but no coordinates.
        return TrackRow(
            t=grid_t,
            player_id=slot.player_id,
            team=slot.team,
            x_m=None,
            y_m=None,
            confidence=0.0,
            track_state=STATE_LOST,
        )
    base = smoothed_state if smoothed_state is not None else slot.state
    state = predict(base, grid_t - mesh_t)
    confidence = slot.confidence
    if slot.track_state != STATE_TRACKED:
        # Predicted: the longer the position has stood on the Kalman alone,
        # the less the row may claim it (always under the tracked value).
        age_s = slot.time_since_update_s + abs(grid_t - mesh_t)
        confidence = slot.confidence * max(0.0, 1.0 - age_s / PREDICT_MAX_S)
    return TrackRow(
        t=grid_t,
        player_id=slot.player_id,
        team=slot.team,
        x_m=float(state.mean[0]),
        y_m=float(state.mean[1]),
        confidence=confidence,
        track_state=slot.track_state,
    )


# --------------------------------------------------------------------------
# the quality intervals (§5.8)
# --------------------------------------------------------------------------


def _interval_reports(
    records: Mapping[float, tuple[PlayerSlot, ...]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Ambiguous, lost and reacquisition intervals from the mesh records."""
    times = sorted(records)
    ambiguous = _ambiguous_intervals(times, records)
    lost = _lost_intervals(times, records)
    reacquisitions = _reacquisitions(times, records)
    return ambiguous, lost, reacquisitions


def _ambiguous_intervals(
    times: Sequence[float],
    records: Mapping[float, tuple[PlayerSlot, ...]],
) -> list[dict[str, Any]]:
    """Which two players could not be told apart from when to when, how low.

    A flagged mesh opens the pair's interval, and the interval runs on while
    the pair stays unseparated — until a mesh where both players are again
    ``tracked`` by *distinct* observations. That is the honest duration of
    "indistinguishable": one shared box cannot re-distinguish a pair, so the
    per-mesh cost-margin flag flickering (winner tight, loser wide) must not
    chop the encounter into fragments that miss the closest moment.
    """
    open_by_pair: dict[tuple[int, int], dict[str, Any]] = {}
    closed: list[dict[str, Any]] = []
    for t_s in times:
        by_id = {slot.player_id: slot for slot in records[t_s]}
        for key in [key for key in open_by_pair if _pair_distinguished(by_id, key)]:
            closed.append(open_by_pair.pop(key))
        flagged: dict[tuple[int, int], float] = {}
        for slot in records[t_s]:
            if slot.ambiguous_with is None:
                continue
            key = (
                min(slot.player_id, slot.ambiguous_with),
                max(slot.player_id, slot.ambiguous_with),
            )
            flagged[key] = min(flagged.get(key, 1.0), slot.confidence)
        for key, confidence in flagged.items():
            entry = open_by_pair.get(key)
            if entry is None:
                entry = {
                    "player_ids": list(key),
                    "start_t": t_s,
                    "end_t": t_s,
                    "min_confidence": confidence,
                }
                open_by_pair[key] = entry
            entry["end_t"] = t_s
            entry["min_confidence"] = min(entry["min_confidence"], confidence)
        for key, entry in open_by_pair.items():
            if key not in flagged:  # still one shared measurement this mesh
                entry["end_t"] = t_s
    closed.extend(open_by_pair.values())
    closed.sort(key=lambda entry: entry["start_t"])
    return closed


def _pair_distinguished(
    by_id: Mapping[int, PlayerSlot],
    key: tuple[int, int],
) -> bool:
    """True when both players of the pair were just measured apart."""
    first, second = (by_id[player_id] for player_id in key)
    if first.track_state != STATE_TRACKED or second.track_state != STATE_TRACKED:
        return False
    if first.last_observation is None or second.last_observation is None:
        return False
    return first.last_observation.contact_m != second.last_observation.contact_m


def _lost_intervals(
    times: Sequence[float],
    records: Mapping[float, tuple[PlayerSlot, ...]],
) -> list[dict[str, Any]]:
    """Each player's runs of consecutive ``lost`` meshes."""
    open_by_player: dict[int, dict[str, Any]] = {}
    closed: list[dict[str, Any]] = []
    for t_s in times:
        lost_now = {
            slot.player_id for slot in records[t_s] if slot.track_state == STATE_LOST
        }
        for player_id in lost_now:
            entry = open_by_player.get(player_id)
            if entry is None:
                entry = {"player_id": player_id, "start_t": t_s, "end_t": t_s}
                open_by_player[player_id] = entry
            entry["end_t"] = t_s
        for player_id in [pid for pid in open_by_player if pid not in lost_now]:
            closed.append(open_by_player.pop(player_id))
    closed.extend(open_by_player.values())
    closed.sort(key=lambda entry: entry["start_t"])
    return closed


def _reacquisitions(
    times: Sequence[float],
    records: Mapping[float, tuple[PlayerSlot, ...]],
) -> list[dict[str, Any]]:
    """Each mesh where a ``lost`` slot came back ``tracked``, with its doubt."""
    events: list[dict[str, Any]] = []
    for previous, current in itertools.pairwise(times):
        for before, after in zip(records[previous], records[current], strict=True):
            if before.track_state != STATE_LOST or after.track_state != STATE_TRACKED:
                continue
            events.append(
                {
                    "player_id": after.player_id,
                    "t_s": current,
                    "ambiguous": after.ambiguous_with is not None,
                    "confidence": after.confidence,
                }
            )
    return events
