"""Deterministic integration tests for ``track/tracker.py`` (``run_tracking``).

The tracker is pure data: ``TrackObservation`` meshes go in, a
:class:`TrackingResult` of ``players.csv`` rows plus the quality sidecar come
out, and the same input must always produce the same output (design §6).
Each test lays four runners onto a 16 Hz mesh — straight runs, a crossing, a
shared-box occlusion, a long absence, identical kits, an end switch, a late
fifth body — and checks the ids, teams, states and reported intervals.

Mesh times are multiples of 0.0625 s so every sequence time is exact in
binary floating point; ``output_step_s`` defaults to the 30 fps-equivalent
grid, which lands on every other mesh here.
"""

import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

from tennis_analytics.track.assoc import AssignmentResult
from tennis_analytics.track.kalman import init_kalman
from tennis_analytics.track.observation import AppearanceSample, TrackObservation
from tennis_analytics.track.slots import STATE_TRACKED, PlayerSlot
from tennis_analytics.track.tracker import (
    _MAX_ASSIGN_STEP_M,
    _SWALLOW_MARGIN_M,
    _SWALLOW_STEP_M,
    _TRACKER_MAHALANOBIS_GATE,
    AnchorNotFound,
    _filter_swallowed_matches,
    run_tracking,
)

MESH_S = 0.0625  # 16 Hz: exact in binary floats, close to the 15 Hz thinning
CONFIDENCE = 0.9
CONTACT_CONF = 0.9
CLEAN_CONFIDENCE = CONFIDENCE * CONTACT_CONF

RED_SHIRT = (0.0, 200.0, 200.0)
BLUE_SHIRT = (120.0, 200.0, 200.0)
BLACK_SHORTS = (0.0, 0.0, 40.0)
SHOE_A = (10.0, 120.0, 90.0)
SHOE_B = (120.0, 120.0, 90.0)

Position = Callable[[float], tuple[float, float] | None]


@dataclass(frozen=True)
class _Runner:
    """One synthetic player: where it stands at t (``None`` = not seen), kit."""

    path: Position
    shirt: tuple[float, float, float] = RED_SHIRT
    shoe: tuple[float, float, float] = SHOE_A
    height_m: float = 1.70


def _times(last_s: float, start_s: float = 0.0) -> list[float]:
    count = round((last_s - start_s) / MESH_S) + 1
    return [start_s + MESH_S * i for i in range(count)]


def _meshes(runners: Sequence[_Runner], times: Sequence[float]) -> list[TrackObservation]:
    observations: list[TrackObservation] = []
    for t_s in times:
        det_index = 0
        for runner in runners:
            position = runner.path(t_s)
            if position is None:
                continue  # not seen at this mesh: no row, not a guessed one
            observations.append(
                TrackObservation(
                    t_s=t_s,
                    det_index=det_index,
                    shot_start_s=0.0,
                    contact_m=position,
                    confidence=CONFIDENCE,
                    contact_conf=CONTACT_CONF,
                    appearance=AppearanceSample(
                        height_m=runner.height_m,
                        width_m=0.45,
                        shirt_hsv=runner.shirt,
                        short_hsv=BLACK_SHORTS,
                        shoe_hsv=runner.shoe,
                    ),
                )
            )
            det_index += 1
    return observations


def _straight(start: tuple[float, float], velocity: tuple[float, float]) -> Position:
    def path(t_s: float) -> tuple[float, float]:
        return start[0] + velocity[0] * t_s, start[1] + velocity[1] * t_s

    return path


def _row_for(result, player_id: int, t_s: float):
    """The row of ``player_id`` on the grid time nearest ``t_s``."""
    return min(
        (row for row in result.rows if row.player_id == player_id),
        key=lambda row: abs(row.t - t_s),
    )


def _id_near(result, x_m: float, y_m: float, t_s: float, radius: float = 0.6) -> int:
    """The id of the single track sitting near ``(x_m, y_m)`` at ``t_s``."""
    candidates = [
        row
        for row in result.rows
        if abs(row.t - t_s) < 1e-6
        and row.x_m is not None
        and (row.x_m - x_m) ** 2 + (row.y_m - y_m) ** 2 < radius * radius
    ]
    assert candidates, f"no track near ({x_m}, {y_m}) at {t_s}s"
    ids = {row.player_id for row in candidates}
    assert len(ids) == 1, f"tracks {ids} all sit near ({x_m}, {y_m}) at {t_s}s"
    return ids.pop()


# --------------------------------------------------------------------------
# crossing
# --------------------------------------------------------------------------


def _crossing_runners() -> list[_Runner]:
    """The near pair swaps places through a 0.4 m close encounter at t=3 s.

    They are one team, so only shoes and a 0.1 m height difference tell them
    apart — exactly where a lagged position alone would swap them.
    """
    return [
        _Runner(_straight((-3.0, -3.2), (1.0, -0.4)), shoe=SHOE_A, height_m=1.80),
        _Runner(_straight((3.0, -5.2), (-1.0, 0.4)), shoe=SHOE_B, height_m=1.70),
        _Runner(_straight((-1.0, 3.0), (0.0, 0.0)), shirt=BLUE_SHIRT),
        _Runner(_straight((2.0, 6.0), (0.0, 0.0)), shirt=BLUE_SHIRT, shoe=SHOE_B),
    ]


def test_straight_runners_keep_ids_through_a_crossing() -> None:
    observations = _meshes(_crossing_runners(), _times(6.0))

    result = run_tracking(observations)

    left_id = _id_near(result, -2.5, -3.4, 0.5)  # runner A heading +x
    right_id = _id_near(result, 2.5, -5.0, 0.5)  # runner B heading -x
    assert left_id != right_id
    # After the encounter the pair has swapped places: the ids went with the
    # runners, not with the places.
    end_a = _row_for(result, left_id, 5.5)
    end_b = _row_for(result, right_id, 5.5)
    assert end_a.x_m is not None and end_b.x_m is not None
    assert (end_a.x_m - 2.5) ** 2 + (end_a.y_m + 5.4) ** 2 < 0.81
    assert (end_b.x_m + 2.5) ** 2 + (end_b.y_m + 3.0) ** 2 < 0.81
    # Neither runner was ever lost.
    ids = {left_id, right_id}
    assert all(row.track_state == "tracked" for row in result.rows if row.player_id in ids)


# --------------------------------------------------------------------------
# short occlusion: one shared box, 0.8 s
# --------------------------------------------------------------------------


def _b_path(t_s: float) -> tuple[float, float]:
    return 2.0 + 0.2625 * t_s, -5.5 + 0.1875 * t_s


def _occlusion_runners() -> list[_Runner]:
    """Runner B walks behind runner A between 8 s and 8.8 s (only A's box)."""
    def b_visible(t_s: float) -> bool:
        return not (8.0 <= t_s <= 8.8)

    return [
        _Runner(_straight((-2.0, -4.0), (0.8, 0.0))),
        _Runner(lambda t_s: _b_path(t_s) if b_visible(t_s) else None, shoe=SHOE_B),
        _Runner(_straight((-1.0, 3.0), (0.0, 0.0)), shirt=BLUE_SHIRT),
        _Runner(_straight((2.0, 6.0), (0.0, 0.0)), shirt=BLUE_SHIRT, shoe=SHOE_B),
    ]


def test_full_occlusion_predicts_then_returns_the_same_id() -> None:
    observations = _meshes(_occlusion_runners(), _times(10.0))

    result = run_tracking(observations)

    b_id = _id_near(result, 2.13, -5.41, 0.5)
    hidden = [row for row in result.rows if row.player_id == b_id and 8.1 <= row.t <= 8.7]
    assert hidden, "the occluded runner has no rows during the occlusion"
    assert all(row.track_state == "predicted" for row in hidden)
    assert all(row.x_m is not None for row in hidden)  # predicted keeps a position
    assert all(row.confidence < CLEAN_CONFIDENCE - 1e-9 for row in hidden)  # but doubts it

    after = _row_for(result, b_id, 9.5)
    assert after.track_state == "tracked"
    assert after.x_m is not None and after.y_m is not None
    expected = _b_path(after.t)
    assert (after.x_m - expected[0]) ** 2 + (after.y_m - expected[1]) ** 2 < 0.36
    # 0.8 s is inside PREDICT_MAX_S: nobody went lost and no interval is filed.
    assert not [i for i in result.quality["lost_intervals"] if i["player_id"] == b_id]


# --------------------------------------------------------------------------
# long absence: lost, then reappearance under the same id
# --------------------------------------------------------------------------


def _absence_runners() -> list[_Runner]:
    """Runner B is unseen between 6 s and 8.2 s (> PREDICT_MAX_S), standing."""
    def b_path(t_s: float) -> tuple[float, float] | None:
        if 6.0 < t_s < 8.2:
            return None
        return 2.0, -5.5

    return [
        _Runner(_straight((-2.0, -4.0), (0.2, 0.0))),
        _Runner(b_path, shoe=SHOE_B),
        _Runner(_straight((-1.0, 3.0), (0.0, 0.0)), shirt=BLUE_SHIRT),
        _Runner(_straight((2.0, 6.0), (0.0, 0.0)), shirt=BLUE_SHIRT, shoe=SHOE_B),
    ]


def test_longer_gap_than_predict_max_goes_lost_and_reappearance_restores_the_id() -> None:
    observations = _meshes(_absence_runners(), _times(10.0))

    result = run_tracking(observations)

    b_id = _id_near(result, 2.0, -5.5, 0.5)
    during = _row_for(result, b_id, 7.9)
    assert during.track_state == "lost"
    assert during.x_m is None and during.y_m is None
    assert during.confidence == pytest.approx(0.0)
    assert during.team == "A"  # the row still says who is missing

    after = _row_for(result, b_id, 8.5)
    assert after.track_state == "tracked"
    assert after.x_m is not None and after.y_m is not None
    assert (after.x_m - 2.0) ** 2 + (after.y_m + 5.5) ** 2 < 0.36

    lost = [i for i in result.quality["lost_intervals"] if i["player_id"] == b_id]
    assert len(lost) == 1
    assert 7.6 < lost[0]["start_t"] < 7.8
    assert 8.0 < lost[0]["end_t"] < 8.2
    back = [i for i in result.quality["reacquisitions"] if i["player_id"] == b_id]
    assert len(back) == 1
    assert 8.1 < back[0]["t_s"] <= 8.26
    assert back[0]["ambiguous"] is False


# --------------------------------------------------------------------------
# identical kits: report the ambiguity, do not force a swap
# --------------------------------------------------------------------------


def _shared_pair_a(t_s: float) -> tuple[float, float] | None:
    if 2.5 <= t_s <= 3.5:
        return None  # one shared box (appended by _identical_meshes)
    return -3.0 + t_s, -4.0


def _shared_pair_b(t_s: float) -> tuple[float, float] | None:
    if 2.5 <= t_s <= 3.5:
        return None
    return 3.0 - t_s, -5.5 + 0.3 * t_s


def _identical_runners() -> list[_Runner]:
    """Four runners in one kit: same shirt, shorts, shoes and physique."""
    return [
        _Runner(_shared_pair_a),
        _Runner(_shared_pair_b),
        _Runner(_straight((-1.0, 3.0), (0.0, 0.0))),
        _Runner(_straight((2.0, 6.0), (0.0, 0.0))),
    ]


def _identical_meshes(times: Sequence[float]) -> list[TrackObservation]:
    """The identical-kit sequence plus one shared box across 2.5..3.5 s."""
    observations = _meshes(_identical_runners(), times)
    for t_s in times:
        if 2.5 <= t_s <= 3.5:
            a = (-3.0 + t_s, -4.0)
            b = (3.0 - t_s, -5.5 + 0.3 * t_s)
            observations.append(
                TrackObservation(
                    t_s=t_s,
                    det_index=9,
                    shot_start_s=0.0,
                    contact_m=((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0),
                    confidence=CONFIDENCE,
                    contact_conf=CONTACT_CONF,
                    appearance=AppearanceSample(
                        height_m=1.70,
                        width_m=0.45,
                        shirt_hsv=RED_SHIRT,
                        short_hsv=BLACK_SHORTS,
                        shoe_hsv=SHOE_A,
                    ),
                )
            )
    return observations


def test_identical_uniforms_report_ambiguity_not_a_forced_swap() -> None:
    observations = _identical_meshes(_times(6.0))

    result = run_tracking(observations)

    a_id = _id_near(result, -2.0, -4.0, 1.0)  # before the encounter
    b_id = _id_near(result, 2.0, -5.2, 1.0)
    assert a_id != b_id

    intervals = result.quality["ambiguous_intervals"]
    inside = [i for i in intervals if i["start_t"] <= 3.0 <= i["end_t"]]
    assert inside, f"no ambiguous interval covers the shared box: {intervals}"
    assert sorted(inside[0]["player_ids"]) == sorted([a_id, b_id])
    assert inside[0]["min_confidence"] <= CLEAN_CONFIDENCE * 0.5 + 1e-9
    # With one kit for all four, the colours cannot split the teams either:
    # reported low confidence, not a coin flip (design §5.7).
    assert result.quality["team"]["confidence"] == "low"
    # No forced swap: after the encounter each id still sits on its runner's
    # own path (A heading +x, B heading -x).
    end_a = _row_for(result, a_id, 5.5)
    end_b = _row_for(result, b_id, 5.5)
    assert end_a.x_m is not None and end_b.x_m is not None
    assert (end_a.x_m - 2.5) ** 2 + (end_a.y_m + 4.0) ** 2 < 0.81
    assert (end_b.x_m + 2.5) ** 2 + (end_b.y_m + 3.85) ** 2 < 0.81


# --------------------------------------------------------------------------
# end switch: all four cross y = 0 inside one window
# --------------------------------------------------------------------------


def _switch_runners() -> list[_Runner]:
    """Every player crosses y = 0 between 14 s and 17 s, each at their own x."""
    def crossing(x_m: float, start_y: float, move_t: float, speed: float) -> Position:
        def path(t_s: float) -> tuple[float, float]:
            y_m = start_y if t_s <= move_t else start_y + speed * (t_s - move_t)
            return x_m, y_m

        return path

    return [
        _Runner(crossing(-4.5, -4.0, 10.0, 1.0)),
        _Runner(crossing(-1.5, -6.0, 11.0, 1.2), shoe=SHOE_B),
        _Runner(crossing(1.5, 6.0, 12.0, -1.2), shirt=BLUE_SHIRT),
        _Runner(crossing(4.5, 4.0, 13.0, -1.0), shirt=BLUE_SHIRT, shoe=SHOE_B),
    ]


def test_end_switch_keeps_ids_and_teams_across_y_zero() -> None:
    observations = _meshes(_switch_runners(), _times(24.0))

    result = run_tracking(observations)

    events = result.quality["switch_events"]
    assert len(events) == 1, f"expected one end-switch event, got {events}"
    assert events[0]["start_t"] < events[0]["end_t"]

    early_one = _row_for(result, 1, 5.0)
    late_one = _row_for(result, 1, 23.5)
    assert early_one.y_m is not None and late_one.y_m is not None
    assert early_one.y_m < 0.0 < late_one.y_m  # player 1 changed ends
    assert late_one.x_m is not None
    assert abs(late_one.x_m - (-4.5)) < 1.0
    assert abs(late_one.y_m - 9.5) < 1.5

    # Teams are pinned for the whole video and no track blinked.
    teams = {pid: {r.team for r in result.rows if r.player_id == pid} for pid in (1, 2, 3, 4)}
    assert teams == {1: {"A"}, 2: {"A"}, 3: {"B"}, 4: {"B"}}
    assert all(row.track_state != "lost" for row in result.rows)


# --------------------------------------------------------------------------
# backward wiring: the fourth player joins after the anchor
# --------------------------------------------------------------------------


def _late_fourth_runners() -> list[_Runner]:
    def fourth(t_s: float) -> tuple[float, float] | None:
        return None if t_s < 5.0 else (2.5, 6.0)

    return [
        _Runner(_straight((-2.0, -4.0), (0.3, 0.0))),
        _Runner(_straight((1.5, -5.5), (0.1, 0.0)), shoe=SHOE_B),
        _Runner(_straight((-1.0, 3.0), (0.2, 0.0)), shirt=BLUE_SHIRT),
        _Runner(fourth, shirt=BLUE_SHIRT, shoe=SHOE_B),
    ]


def test_late_fourth_reappears_before_the_anchor_as_lost() -> None:
    observations = _meshes(_late_fourth_runners(), _times(8.0))

    result = run_tracking(observations)

    # The runner seen from the start is wired backwards all the way to t=0.
    first = _row_for(result, 1, 0.05)
    assert first.track_state == "tracked"
    assert first.x_m is not None and first.y_m is not None
    assert abs(first.x_m - (-2.0)) < 0.3 and abs(first.y_m - (-4.0)) < 0.3
    # The fourth body does not exist before 5 s: lost rows, coordinates empty.
    early = _row_for(result, 4, 0.05)
    assert early.track_state == "lost"
    assert early.x_m is None and early.y_m is None
    assert early.team == "B"
    # ...and tracked again from the anchor side onwards.
    late = _row_for(result, 4, 5.5)
    assert late.track_state == "tracked"
    assert late.x_m is not None and abs(late.x_m - 2.5) < 0.5


# --------------------------------------------------------------------------
# failure and extra-person reporting
# --------------------------------------------------------------------------


def _calm_runners() -> list[_Runner]:
    """Near pair (red) and far pair (blue), standing still in a stable 2v2."""
    return [
        _Runner(_straight((-2.0, -4.0), (0.0, 0.0))),
        _Runner(_straight((1.5, -5.5), (0.0, 0.0)), shoe=SHOE_B),
        _Runner(_straight((-1.0, 3.0), (0.0, 0.0)), shirt=BLUE_SHIRT),
        _Runner(_straight((2.0, 6.0), (0.0, 0.0)), shirt=BLUE_SHIRT, shoe=SHOE_B),
    ]


def test_anchor_not_found_raises() -> None:
    runners = _calm_runners()[:3]  # the far pair never completes: no 2v2 ever

    with pytest.raises(AnchorNotFound):
        run_tracking(_meshes(runners, _times(5.0)))


def test_fifth_person_never_occupies_a_slot_and_is_reported() -> None:
    times = _times(6.0)
    observations = _meshes(_calm_runners(), times)
    umpire = AppearanceSample(
        height_m=1.60,
        width_m=0.40,
        shirt_hsv=(30.0, 60.0, 60.0),
        short_hsv=BLACK_SHORTS,
        shoe_hsv=(90.0, 50.0, 50.0),
    )
    for t_s in times:
        if 3.0 <= t_s <= 4.0:
            observations.append(
                TrackObservation(
                    t_s=t_s,
                    det_index=9,
                    shot_start_s=0.0,
                    contact_m=(4.4, 16.5),
                    confidence=0.7,
                    contact_conf=0.7,
                    appearance=umpire,
                )
            )

    result = run_tracking(observations)

    assert {row.player_id for row in result.rows} == {1, 2, 3, 4}
    zone_report = result.quality["zone_report"]
    assert zone_report["unassigned_in_zone"] >= 10  # the umpire's boxes, unassigned
    assert zone_report["out_of_zone"] == 0
    assert all(row.track_state == "tracked" for row in result.rows)


# --------------------------------------------------------------------------
# determinism and the no-video boundary
# --------------------------------------------------------------------------


def test_two_runs_produce_the_identical_csv() -> None:
    observations = _meshes(_switch_runners(), _times(12.0))

    first = run_tracking(observations)
    second = run_tracking(observations)

    assert first.rows == second.rows
    assert first.quality == second.quality


TRACK_ROOT = Path(__file__).resolve().parents[2] / "src" / "tennis_analytics" / "track"
_FORBIDDEN_ROOTS = ("cv2", "tennis_analytics.io.video", "tennis_analytics.court.calibration")
_FORBIDDEN_SUBSTRINGS = ("io.video", "court.calibration", "video.shots")


def test_track_package_never_opens_videos_or_calibration_matrices() -> None:
    """S3 is pure data: no module under track/ may import a video or a matrix."""
    for module in sorted(TRACK_ROOT.glob("*.py")):
        tree = ast.parse(module.read_text(encoding="utf-8"), filename=str(module))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert not any(name.startswith(root) for root in _FORBIDDEN_ROOTS), (
                    f"{module.name} imports {name}"
                )
                assert not any(bad in name for bad in _FORBIDDEN_SUBSTRINGS), (
                    f"{module.name} imports {name}"
                )
        source = module.read_text(encoding="utf-8")
        assert "VideoCapture" not in source, f"{module.name} touches VideoCapture"


# --------------------------------------------------------------------------
# anti-swallowing assignment filter
# --------------------------------------------------------------------------


def _slot_at(slot_id: int, x_m: float, y_m: float, *, pos_var: float = 0.05) -> PlayerSlot:
    return PlayerSlot(
        slot_id=slot_id,
        player_id=slot_id + 1,
        team="A" if slot_id < 2 else "B",
        state=init_kalman(x_m, y_m, pos_var=pos_var),
        track_state=STATE_TRACKED,
        time_since_update_s=0.0,
        last_observation=None,
        confidence=1.0,
    )


def _box_at(x_m: float, y_m: float, det_index: int = 0) -> TrackObservation:
    return TrackObservation(
        t_s=1.0,
        det_index=det_index,
        shot_start_s=0.0,
        contact_m=(x_m, y_m),
        confidence=CONFIDENCE,
        contact_conf=CONTACT_CONF,
        appearance=AppearanceSample(
            height_m=1.70,
            width_m=0.45,
            shirt_hsv=RED_SHIRT,
            short_hsv=BLACK_SHORTS,
            shoe_hsv=SHOE_A,
        ),
    )


def test_the_continuous_scan_gates_are_the_planned_values() -> None:
    assert _TRACKER_MAHALANOBIS_GATE == 5.5
    assert _MAX_ASSIGN_STEP_M == 4.0
    assert _SWALLOW_STEP_M == 2.5
    assert _SWALLOW_MARGIN_M == 0.5


def test_a_wide_slot_cannot_swallow_a_box_a_nearer_slot_is_waiting_for() -> None:
    # The wide slot's spread covariance wins the Hungarian pairing, but the
    # box sits on the tight slot: that box is the tight slot's measurement.
    wide = _slot_at(0, 0.0, 0.0, pos_var=25.0)
    tight = _slot_at(1, 3.0, 0.0)
    box = _box_at(3.2, 0.0)
    assignment = AssignmentResult(
        matches=((0, 0),),
        unmatched_slots=(1,),
        unmatched_observations=(),
        costs={(0, 0): 1.0, (1, 0): 0.5},
    )

    filtered = _filter_swallowed_matches([wide, tight], [box], assignment)

    assert filtered.matches == ()
    assert filtered.unmatched_slots == (0, 1)
    assert filtered.unmatched_observations == (0,)


def test_a_box_more_than_the_max_step_away_is_never_a_match() -> None:
    # No player crosses 4 m between two meshes: whatever the Hungarian
    # pairing says, a step that long is not the same person.
    slot = _slot_at(0, 0.0, 0.0, pos_var=25.0)
    box = _box_at(4.5, 0.0)
    assignment = AssignmentResult(
        matches=((0, 0),),
        unmatched_slots=(),
        unmatched_observations=(),
        costs={(0, 0): 2.0},
    )

    filtered = _filter_swallowed_matches([slot], [box], assignment)

    assert filtered.matches == ()
    assert filtered.unmatched_slots == (0,)
    assert filtered.unmatched_observations == (0,)


def test_a_normal_step_is_kept_even_when_another_slot_is_closer() -> None:
    # 2.0 m is a legal step: the swallow guard only questions long steps.
    first = _slot_at(0, 0.0, 0.0)
    second = _slot_at(1, 0.5, 0.0)
    box = _box_at(2.0, 0.0)
    assignment = AssignmentResult(
        matches=((0, 0),),
        unmatched_slots=(1,),
        unmatched_observations=(),
        costs={(0, 0): 1.0, (1, 0): 0.8},
    )

    filtered = _filter_swallowed_matches([first, second], [box], assignment)

    assert filtered.matches == ((0, 0),)
    assert filtered.unmatched_slots == (1,)
    assert filtered.unmatched_observations == ()


def test_a_long_step_is_kept_when_no_unmatched_slot_is_much_closer() -> None:
    # 3.0 m is a long step, but the unmatched slot is barely nearer (2.8 m):
    # the margin does not condemn the match.
    first = _slot_at(0, 0.0, 0.0, pos_var=9.0)
    second = _slot_at(1, 0.2, 0.0)
    box = _box_at(3.0, 0.0)
    assignment = AssignmentResult(
        matches=((0, 0),),
        unmatched_slots=(1,),
        unmatched_observations=(),
        costs={(0, 0): 1.5, (1, 0): 1.4},
    )

    filtered = _filter_swallowed_matches([first, second], [box], assignment)

    assert filtered.matches == ((0, 0),)
    assert filtered.unmatched_slots == (1,)


# --------------------------------------------------------------------------
# stationary crowd and the deep continuation zone
# --------------------------------------------------------------------------


def test_stationary_crowd_beyond_the_court_zone_is_filtered() -> None:
    """A spectator holding one spot past the court zone for 10 s never
    reaches the deep-slot matching; inside the zone nobody is judged."""
    times = _times(20.0)
    observations = _meshes(_calm_runners(), times)
    spectator = AppearanceSample(
        height_m=1.60,
        width_m=0.40,
        shirt_hsv=(30.0, 60.0, 60.0),
        short_hsv=BLACK_SHORTS,
        shoe_hsv=(90.0, 50.0, 50.0),
    )
    for t_s in times:
        if t_s >= 10.0:  # stands at (6.5, 19.0): past the zone, in the ring
            observations.append(
                TrackObservation(
                    t_s=t_s,
                    det_index=9,
                    shot_start_s=0.0,
                    contact_m=(6.5, 19.0),
                    confidence=0.7,
                    contact_conf=0.7,
                    appearance=spectator,
                )
            )

    result = run_tracking(observations)

    assert result.quality["stationary_filtered"] >= 10
    assert {row.player_id for row in result.rows} == {1, 2, 3, 4}
    assert all(row.track_state == "tracked" for row in result.rows)


def _deep_runners() -> list[_Runner]:
    """Runner 4 chases a ball deep past the court-zone edge and stops there."""

    def deep(t_s: float) -> tuple[float, float]:
        return 2.5, min(6.0 + 0.8 * t_s, 19.0)

    return [
        _Runner(_straight((-2.0, -4.0), (0.2, 0.0))),
        _Runner(_straight((1.5, -5.5), (-0.15, 0.0)), shoe=SHOE_B),
        _Runner(_straight((-1.0, 3.0), (0.0, 0.2)), shirt=BLUE_SHIRT),
        _Runner(deep, shirt=BLUE_SHIRT, shoe=SHOE_B),
    ]


def test_deep_slot_keeps_tracking_beyond_the_court_zone() -> None:
    """Past y = 17.385 the court meshes run dry; the continuation zone does not.

    The runner leaves the court zone around t = 14.2 s. Without the deep-slot
    continuation meshes the slot would go lost shortly after; with them it
    keeps updating from the wider ring all the way to y = 19 m.
    """
    observations = _meshes(_deep_runners(), _times(20.0))

    result = run_tracking(observations)

    deep_id = _id_near(result, 2.5, 6.4, 0.5)
    late = _row_for(result, deep_id, 19.5)
    assert late.track_state == "tracked"
    assert late.y_m is not None and abs(late.y_m - 19.0) < 0.5


def test_pixel_bearing_observations_track_with_the_modelled_noise() -> None:
    """Rows carrying pixels get a per-shot noise model; tracking still holds.

    The cache's pixel/metres pairs let the noise model refit the shot's own
    mapping (here a plain 10 px/m affine), so every fusion is weighted by a
    court covariance instead of the scalar default. The crossing pair must
    still come through with ids following the runners.
    """
    from dataclasses import replace

    times = _times(6.0)
    observations = [
        replace(
            obs,
            contact_px=(obs.contact_m[0] * 10.0 + 640.0, obs.contact_m[1] * 10.0 + 360.0),
        )
        if obs.contact_m is not None
        else obs
        for obs in _meshes(_crossing_runners(), times)
    ]

    result = run_tracking(observations)

    assert {row.player_id for row in result.rows} == {1, 2, 3, 4}
    assert all(row.track_state == "tracked" for row in result.rows)
    left_id = _id_near(result, -3.0, -3.2, 0.5)
    end = _row_for(result, left_id, 5.5)
    assert end.x_m is not None and end.x_m > 0.0  # id followed the runner across


def test_end_switch_flips_the_slot_parity_reported_in_quality() -> None:
    observations = _meshes(_switch_runners(), _times(24.0))

    result = run_tracking(observations)

    assert result.quality["switch_events"], "the fixture must contain a switch"
    assert result.quality["end_switch_parity"] == {1: 1, 2: 1, 3: 1, 4: 1}


def test_a_video_without_a_switch_keeps_every_parity_zero() -> None:
    observations = _meshes(_crossing_runners(), _times(6.0))

    result = run_tracking(observations)

    assert result.quality["end_switch_parity"] == {1: 0, 2: 0, 3: 0, 4: 0}
