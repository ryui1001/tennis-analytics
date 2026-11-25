"""Consensus anchor: delay initialisation until the four players are stable.

The tracker must not initialise on "the first four detections" — during
entrances and warmups four bodies appear long before the pair-per-side
formation holds, and a bad initialisation poisons every later ID (design
§5.4). So initialisation waits for a *consensus window*: starting from an
observation time, **every** mesh inside ``window_s`` shows exactly four
in-court observations, two in front (``y < 0``) and two behind (``y > 0``),
the pair on each side at least ``min_sep_y_m`` apart along y. The first
window that holds wins, which keeps the choice deterministic.

The window then yields the four slot initialisations: near pair first by
ascending x as players 1 and 2 of team ``A``, far pair likewise as players
3 and 4 of team ``B``. Each state starts at the last mesh of the window,
moving with the head-to-tail displacement of that player divided by the
elapsed seconds (a rank-paired proxy for identity, since nothing has been
tracked yet). The kit colours are judged at the mesh nearest the window
centre; a split that disagrees with the near/far grouping only sets
``team_color_match`` to False — the initialisation is never withdrawn.

Back-wiring before the anchor is not this module's job: the tracker rewinds
the same machinery with negative ``dt`` (Task 10).
"""

import bisect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from tennis_analytics.track.kalman import KalmanState, init_kalman
from tennis_analytics.track.observation import TrackObservation
from tennis_analytics.track.team import TeamJudgement, judge_teams_from_anchor

#: Length of the stability window every mesh inside must hold (§8 confirmed).
ANCHOR_STABILITY_WINDOW_S = 1.2
#: Minimum y separation between the two players of one side (§8 confirmed).
ANCHOR_MIN_SEPARATION_Y_M = 1.0
#: Minimum x separation for the parallel pass: partners standing abreast,
#: parallel to the net, separate along x instead of along y.
ANCHOR_MIN_SEPARATION_X_M = 1.0

NEAR_TEAM = "A"
FAR_TEAM = "B"

# Float guards so a mesh exactly at the window edge, or a gap exactly at the
# minimum separation, still counts as inside / far enough.
_MESH_TOLERANCE_S = 1e-6
_SEPARATION_TOLERANCE_M = 1e-9


@dataclass(frozen=True)
class SlotInit:
    """One slot's first trusted state, plus the observation it came from."""

    slot_id: int
    player_id: int
    team: str
    initial_state: KalmanState
    initial_observation: TrackObservation


@dataclass(frozen=True)
class AnchorResult:
    """The consensus window and the four slot initialisations it defines."""

    start_t: float
    end_t: float
    slots: tuple[SlotInit, SlotInit, SlotInit, SlotInit]
    team_judgement: TeamJudgement
    team_color_match: bool


class AnchorNotFoundError(RuntimeError):
    """No window ever showed a stable two-versus-two formation."""


def find_anchor(
    observations: Sequence[TrackObservation],
    *,
    window_s: float = ANCHOR_STABILITY_WINDOW_S,
    min_sep_y_m: float = ANCHOR_MIN_SEPARATION_Y_M,
    min_sep_x_m: float = ANCHOR_MIN_SEPARATION_X_M,
) -> AnchorResult:
    """Return the first window in which the four players are stably aligned.

    Observations without a court position (``contact_m is None``) take no
    part in the consensus — "not measured" never counts towards "four in
    range".

    The search is two-pass: first the stacked formation (each pair one at
    the net, one at the baseline, separated along y) over every window, and
    only if that never holds, the parallel formation (partners abreast,
    separated along x). The stacked pass wins wherever it exists, so the
    accepted anchors of earlier stages cannot move.

    Raises:
        AnchorNotFoundError: when no window ever holds a formation, stacked
            or parallel. The tracker must then fail rather than initialise
            on a guess.
    """
    meshes = _meshes_by_time(observations)
    times = sorted(meshes)
    if not times:
        raise AnchorNotFoundError("no in-court observations to build an anchor from")

    found = _first_holding_window(
        times, meshes, window_s, lambda mesh: _two_by_two(mesh, min_sep_y_m)
    )
    if found is None:
        found = _first_holding_window(
            times, meshes, window_s, lambda mesh: _two_by_two_parallel(mesh, min_sep_x_m)
        )
    if found is None:
        raise AnchorNotFoundError(
            f"no window of {window_s}s showed two-versus-two players separated by "
            f"at least {min_sep_y_m} m anywhere in {times[0]}..{times[-1]}s"
        )
    start_t, window_times, line_ups = found
    return _anchor_from(start_t, window_s, window_times, line_ups)


def _first_holding_window(
    times: Sequence[float],
    meshes: Mapping[float, list[TrackObservation]],
    window_s: float,
    line_up_of: Callable[[Sequence[TrackObservation]], list[TrackObservation] | None],
) -> tuple[float, list[float], list[list[TrackObservation]]] | None:
    """The first window whose every mesh passes ``line_up_of``, or ``None``."""
    for index, start_t in enumerate(times):
        stop = bisect.bisect_right(times, start_t + window_s + _MESH_TOLERANCE_S)
        window_times = times[index:stop]
        line_ups = [line_up_of(meshes[t]) for t in window_times]
        if any(line_up is None for line_up in line_ups):
            continue
        return start_t, window_times, line_ups
    return None


def _meshes_by_time(
    observations: Sequence[TrackObservation],
) -> dict[float, list[TrackObservation]]:
    """Group in-court observations by their exact mesh time."""
    meshes: dict[float, list[TrackObservation]] = {}
    for obs in observations:
        if obs.contact_m is None:
            continue
        meshes.setdefault(obs.t_s, []).append(obs)
    return meshes


def _two_by_two(
    mesh: Sequence[TrackObservation],
    min_sep_y_m: float,
) -> list[TrackObservation] | None:
    """The mesh as four slot-ordered observations (near by x, then far by x).

    ``None`` unless it is exactly four in-court observations, two with
    ``y < 0`` and two with ``y > 0``, each pair ``min_sep_y_m`` apart along y.
    A fifth body (an umpire stepping in) or a lopsided side split rejects
    the whole mesh.
    """
    if len(mesh) != 4:
        return None
    near = sorted((o for o in mesh if o.contact_m[1] < 0.0), key=lambda o: o.contact_m[0])
    far = sorted((o for o in mesh if o.contact_m[1] > 0.0), key=lambda o: o.contact_m[0])
    if len(near) != 2 or len(far) != 2:
        return None
    for pair in (near, far):
        gap = abs(pair[1].contact_m[1] - pair[0].contact_m[1])
        if gap < min_sep_y_m - _SEPARATION_TOLERANCE_M:
            return None
    return [*near, *far]


def _two_by_two_parallel(
    mesh: Sequence[TrackObservation],
    min_sep_x_m: float,
) -> list[TrackObservation] | None:
    """The parallel formation: teams still split by the net, partners abreast.

    Doubles partners standing side by side (parallel to the net) separate
    along x, not along y, so the stacked check misses them. This pass keeps
    every other rule — exactly four, two per side, a trusted gap — and
    measures that gap along x instead.
    """
    if len(mesh) != 4:
        return None
    near = sorted((o for o in mesh if o.contact_m[1] < 0.0), key=lambda o: o.contact_m[0])
    far = sorted((o for o in mesh if o.contact_m[1] > 0.0), key=lambda o: o.contact_m[0])
    if len(near) != 2 or len(far) != 2:
        return None
    for pair in (near, far):
        gap = abs(pair[1].contact_m[0] - pair[0].contact_m[0])
        if gap < min_sep_x_m - _SEPARATION_TOLERANCE_M:
            return None
    return [*near, *far]


def _anchor_from(
    start_t: float,
    window_s: float,
    window_times: Sequence[float],
    line_ups: Sequence[list[TrackObservation]],
) -> AnchorResult:
    """Turn a validated window into the slot initialisations and team check."""
    head_t, anchor_t = window_times[0], window_times[-1]
    span_s = anchor_t - head_t
    head_line_up, anchor_line_up = line_ups[0], line_ups[-1]

    slots: list[SlotInit] = []
    for slot_id, (obs, head_obs) in enumerate(zip(anchor_line_up, head_line_up, strict=True)):
        x_m, y_m = obs.contact_m
        if span_s > 0.0:
            delta_x = (x_m - head_obs.contact_m[0]) / span_s
            delta_y = (y_m - head_obs.contact_m[1]) / span_s
            velocity = (delta_x, delta_y)
        else:  # a single-mesh window carries no evidence of motion
            velocity = (0.0, 0.0)
        slots.append(
            SlotInit(
                slot_id=slot_id,
                player_id=slot_id + 1,
                team=NEAR_TEAM if slot_id < 2 else FAR_TEAM,
                initial_state=_moving_state(x_m, y_m, *velocity),
                initial_observation=obs,
            )
        )

    centre_t = start_t + window_s / 2.0
    judgement_index = min(
        range(len(window_times)),
        key=lambda i: (abs(window_times[i] - centre_t), window_times[i]),
    )
    judgement = judge_teams_from_anchor(line_ups[judgement_index])
    return AnchorResult(
        start_t=start_t,
        end_t=start_t + window_s,
        slots=tuple(slots),
        team_judgement=judgement,
        team_color_match=_split_matches_the_sides(judgement),
    )


def _moving_state(x_m: float, y_m: float, vx_m_s: float, vy_m_s: float) -> KalmanState:
    """``init_kalman``'s covariance at ``(x_m, y_m)`` moving at ``(vx, vy)``."""
    state = init_kalman(x_m, y_m)
    mean = state.mean.copy()
    mean[2] = vx_m_s
    mean[3] = vy_m_s
    return KalmanState(mean=mean, covariance=state.covariance)


def _split_matches_the_sides(judgement: TeamJudgement) -> bool:
    """True when the colour split is exactly the near pair and the far pair."""
    colour_groups = {
        frozenset(judgement.team_a_indices),
        frozenset(judgement.team_b_indices),
    }
    return colour_groups == {frozenset({0, 1}), frozenset({2, 3})}
