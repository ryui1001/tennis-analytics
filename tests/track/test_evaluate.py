"""The four S3 acceptance criteria, measured on synthetic tracks.

Design §7.2 fixes the measurement rules; the human partner fixed the
constants and the report shape. Everything here is video-free by
construction: the ground-truth pixels reach the evaluator through an
injected ``contact_to_m`` callable, and the tracks are the ``TrackRow``
values the ``players.csv`` contract carries.
"""

import dataclasses
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from tennis_analytics.track.annotation import (
    OcclusionMark,
    SwitchMark,
    TrackAnnotation,
    TrackSample,
    TrackSamplePlayer,
)
from tennis_analytics.track.evaluate import (
    COVERAGE_MIN,
    MATCH_GATE_M,
    REACQUISITION_RATE_MIN,
    SWITCH_RATE_MAX_PER_10MIN,
    TEAM_ACCURACY_MIN,
    MetricVerdict,
    S3EvaluationReport,
    evaluate_tracking,
    load_players_csv,
    majority_team_by_label,
    measured_span_total_s,
    merge_measured_spans,
)
from tennis_analytics.track.output import TrackingResult, TrackRow, write_tracking_results

# Four labels on a 4 m x 4 m square: every pair is far outside the 1.5 m
# gate, so a match only happens when the test places a row on purpose.
POS: Mapping[str, tuple[float, float]] = {
    "1": (1.0, 1.0),
    "2": (5.0, 1.0),
    "3": (1.0, 5.0),
    "4": (5.0, 5.0),
}
TEAMS: Mapping[str, str] = {"1": "A", "2": "A", "3": "B", "4": "B"}
IDENTITY: Mapping[str, int] = {"1": 1, "2": 2, "3": 3, "4": 4}


def _identity_m(t_s: float, contact_px: tuple[float, float]) -> tuple[float, float]:
    """The test world measures in the same units as the tracks: identity."""
    return float(contact_px[0]), float(contact_px[1])


def _sample(
    t_s: float,
    *,
    invisible: Sequence[str] = (),
    teams: Mapping[str, str] | None = None,
) -> TrackSample:
    players = tuple(
        TrackSamplePlayer(
            label=label,
            team=(teams or TEAMS)[label],
            contact_px=None if label in invisible else POS[label],
            visible=label not in invisible,
        )
        for label in sorted(POS)
    )
    return TrackSample(t_s=t_s, players=players)


def _annotation(
    *samples: TrackSample,
    occlusions: Sequence[OcclusionMark] = (),
    switches: Sequence[SwitchMark] = (),
) -> TrackAnnotation:
    return TrackAnnotation(
        video="clip-60p.mp4",
        image_shape=(480, 480),
        note="",
        samples=samples,
        occlusions=tuple(occlusions),
        switch_events=tuple(switches),
    )


def _mark(start_s: float, end_s: float, label: str) -> OcclusionMark:
    return OcclusionMark(
        start_s=start_s, end_s=end_s, player_label=label, kind="player_overlap"
    )


def _rows(
    t_s: float,
    id_of_label: Mapping[str, int],
    *,
    state: str = "tracked",
    team_flip: Sequence[str] = (),
) -> tuple[TrackRow, ...]:
    """One grid instant's rows: label->player_id, positions fixed to POS.

    ``team_flip`` names labels whose row carries the other team, never both
    the right team and a flipped one.
    """
    rows = []
    for label, player_id in id_of_label.items():
        team = TEAMS[label]
        if label in team_flip:
            team = "B" if team == "A" else "A"
        x_m, y_m = POS[label]
        rows.append(
            TrackRow(
                t=t_s,
                player_id=player_id,
                team=team,
                x_m=x_m,
                y_m=y_m,
                confidence=0.9,
                track_state=state,
            )
        )
    return tuple(rows)


def _rows_at(
    times: Sequence[float],
    team_flip_at: Mapping[float, Sequence[str]] | None = None,
) -> tuple[TrackRow, ...]:
    rows: list[TrackRow] = []
    for t_s in times:
        flip = (team_flip_at or {}).get(t_s, ())
        rows.extend(_rows(t_s, IDENTITY, team_flip=flip))
    return tuple(rows)


def _evaluate(
    annotation: TrackAnnotation,
    rows: Sequence[TrackRow],
    *,
    spans: Sequence[tuple[float, float]] = ((0.0, 600.0),),
) -> S3EvaluationReport:
    return evaluate_tracking(
        annotation,
        rows,
        run="unit-run",
        measured_spans_s=spans,
        contact_to_m=_identity_m,
    )


def _baseline() -> tuple[TrackAnnotation, tuple[TrackRow, ...]]:
    """A scene where every one of the four criteria passes."""
    times = (1.0, 2.0, 3.0, 4.0, 5.0)
    annotation = _annotation(
        *(_sample(t) for t in times),
        occlusions=(_mark(1.5, 2.5, "3"),),
    )
    return annotation, _rows_at(times)


# ---------------------------------------------------------------------------
# the accepted constants and report shape (pinned so nobody relaxes them)
# ---------------------------------------------------------------------------


def test_constants_are_the_accepted_thresholds() -> None:
    assert MATCH_GATE_M == 1.5
    assert SWITCH_RATE_MAX_PER_10MIN == 2.0
    assert TEAM_ACCURACY_MIN == 0.99
    assert COVERAGE_MIN == 0.95
    assert REACQUISITION_RATE_MIN == 0.90


def test_report_has_the_accepted_schema() -> None:
    assert [field.name for field in dataclasses.fields(S3EvaluationReport)] == [
        "video",
        "run",
        "id_switch_rate_per_10min",
        "team_accuracy",
        "coverage",
        "reacquisition_rate",
        "passes",
        "switch_details",
        "occlusion_details",
    ]
    assert [field.name for field in dataclasses.fields(MetricVerdict)] == [
        "value",
        "threshold",
        "passes",
    ]
    assert dataclasses.fields(S3EvaluationReport) and S3EvaluationReport.__dataclass_params__.frozen
    assert MetricVerdict.__dataclass_params__.frozen


# ---------------------------------------------------------------------------
# 1. ID switch rate
# ---------------------------------------------------------------------------


def _swap_scene() -> tuple[TrackAnnotation, tuple[TrackRow, ...]]:
    """t=2.0: player ids 1 and 2 trade positions (labels 1 and 2 swap IDs)."""
    times = (1.0, 2.0, 3.0, 4.0)
    swapped = {"1": 2, "2": 1, "3": 3, "4": 4}
    rows = (
        _rows(1.0, IDENTITY)
        + _rows(2.0, swapped)
        + _rows(3.0, swapped)
        + _rows(4.0, IDENTITY)
    )
    annotation = _annotation(
        *(_sample(t) for t in times), occlusions=(_mark(3.5, 3.9, "3"),)
    )
    return annotation, rows


def test_two_swaps_in_ten_minutes_pass_at_the_boundary() -> None:
    annotation, rows = _swap_scene()
    # 4 label-level switches over a 1200 s region = exactly 2 per 10 min.
    report = _evaluate(annotation, rows, spans=((0.0, 1200.0),))
    assert report.id_switch_rate_per_10min.value == pytest.approx(2.0)
    assert report.id_switch_rate_per_10min.passes is True


def test_single_swap_in_255_seconds_exceeds_the_limit() -> None:
    # The sample2 case: a 25.5 s measured region makes one swap fatal.
    annotation = _annotation(_sample(80.0), _sample(90.0))
    # label 1 moved from id 1 to id 2; the old id 1 vanished (lost), so
    # label 2 has no valid match at t=90 — exactly one label-level switch.
    rows = _rows(80.0, IDENTITY) + _rows(90.0, {"1": 2, "3": 3, "4": 4})
    report = _evaluate(annotation, rows, spans=((78.95, 104.45),))
    assert report.id_switch_rate_per_10min.value == pytest.approx(1.0 / (25.5 / 600.0))
    assert report.id_switch_rate_per_10min.passes is False


def test_swap_counts_once_across_a_matching_gap() -> None:
    # Label 1: id 1 at t=1, no valid match at t=2, id 2 at t=3 — one switch,
    # not two, and the gap itself is not a switch either.
    annotation = _annotation(_sample(1.0), _sample(2.0), _sample(3.0))
    rows = (
        _rows(1.0, IDENTITY)
        + _rows(2.0, {"3": 3, "4": 4})
        + _rows(3.0, {"1": 2, "3": 3, "4": 4})
    )
    report = _evaluate(annotation, rows)
    auto = [d for d in report.switch_details if d["kind"] == "auto_swap"]
    assert len(auto) == 1
    assert auto[0]["label"] == "1"
    assert auto[0]["from_player_id"] == 1
    assert auto[0]["to_player_id"] == 2
    assert auto[0]["across_gap"] is True
    assert report.id_switch_rate_per_10min.value == pytest.approx(1.0)


def test_stable_ids_never_produce_switches() -> None:
    annotation, rows = _baseline()
    report = _evaluate(annotation, rows)
    assert report.switch_details == []
    assert report.id_switch_rate_per_10min.value == 0.0
    assert report.id_switch_rate_per_10min.passes is True


# ---------------------------------------------------------------------------
# 2. team accuracy
# ---------------------------------------------------------------------------


def test_label_team_map_is_the_majority_vote() -> None:
    red = {"1": "A", "2": "A", "3": "A", "4": "B"}
    swapped_3 = {"1": "A", "2": "A", "3": "B", "4": "B"}
    annotation = _annotation(
        _sample(1.0, teams=red),
        _sample(2.0, teams=red),
        _sample(3.0, teams=red),
        _sample(4.0, teams=swapped_3),  # label 3 flips once: the vote still says A
    )
    assert majority_team_by_label(annotation) == {"1": "A", "2": "A", "3": "A", "4": "B"}


def test_team_accuracy_only_counts_tracked_matches() -> None:
    # t=5.0 is predicted with every team wrong: it must not touch the team
    # criterion (it would drop 16/16 to 16/20 = 0.8 if it were counted),
    # while coverage still counts it as covered.
    times = (1.0, 2.0, 3.0, 4.0, 5.0)
    annotation = _annotation(
        *(_sample(t) for t in times),
        occlusions=(_mark(1.5, 2.5, "3"),),
    )
    rows = _rows_at((1.0, 2.0, 3.0, 4.0)) + _rows(
        5.0, IDENTITY, state="predicted", team_flip=("1", "2", "3", "4")
    )
    report = _evaluate(annotation, rows)
    assert report.team_accuracy.value == pytest.approx(1.0)
    assert report.team_accuracy.passes is True
    assert report.coverage.value == pytest.approx(1.0)


def test_team_accuracy_at_ninety_nine_percent_passes() -> None:
    # Exactly 0.99: 25 samples x 4 labels = 100 tracked matches, one of
    # them (label 1 at t=1.0) on a flipped team.
    times = [float(t) for t in range(1, 26)]
    annotation = _annotation(
        *(_sample(t) for t in times), occlusions=(_mark(0.9, 1.4, "3"),)
    )
    report = _evaluate(annotation, _rows_at(times, {1.0: ("1",)}))
    assert report.team_accuracy.value == pytest.approx(99.0 / 100.0)
    assert report.team_accuracy.passes is True


def test_team_accuracy_below_ninety_nine_fails() -> None:
    times = [float(t) for t in range(1, 26)]
    annotation = _annotation(
        *(_sample(t) for t in times), occlusions=(_mark(0.9, 1.4, "3"),)
    )
    rows = _rows_at(times, {1.0: ("1", "2"), 2.0: ("1",)})  # 3 wrong of 100
    report = _evaluate(annotation, rows)
    assert report.team_accuracy.value == pytest.approx(97.0 / 100.0)
    assert report.team_accuracy.passes is False


# ---------------------------------------------------------------------------
# 3. coverage
# ---------------------------------------------------------------------------


def _coverage_scene(
    missing: Mapping[float, Sequence[str]],
) -> tuple[TrackAnnotation, tuple[TrackRow, ...]]:
    times = (1.0, 2.0, 3.0, 4.0, 5.0)
    annotation = _annotation(
        *(_sample(t) for t in times),
        occlusions=(_mark(1.2, 1.4, "3"),),
    )
    rows: list[TrackRow] = []
    for t_s in times:
        id_of = {
            label: pid
            for label, pid in IDENTITY.items()
            if label not in missing.get(t_s, ())
        }
        rows.extend(_rows(t_s, id_of))
    return annotation, tuple(rows)


def test_coverage_at_ninety_five_percent_passes() -> None:
    annotation, rows = _coverage_scene({1.0: ("1",)})  # 19/20 covered
    report = _evaluate(annotation, rows)
    assert report.coverage.value == pytest.approx(19.0 / 20.0)
    assert report.coverage.passes is True


def test_coverage_below_ninety_five_fails() -> None:
    annotation, rows = _coverage_scene({1.0: ("1",), 2.0: ("1",)})  # 18/20
    report = _evaluate(annotation, rows)
    assert report.coverage.value == pytest.approx(18.0 / 20.0)
    assert report.coverage.passes is False


def test_visible_player_without_track_lowers_coverage() -> None:
    annotation = _annotation(_sample(1.0))
    report = _evaluate(annotation, ())
    assert report.coverage.value == 0.0
    assert report.coverage.passes is False


def test_invisible_player_does_not_need_a_track() -> None:
    annotation = _annotation(
        _sample(1.0, invisible=("1",)), occlusions=(_mark(1.2, 1.4, "3"),)
    )
    rows = _rows(1.0, {"2": 2, "3": 3, "4": 4})
    report = _evaluate(annotation, rows)
    assert report.coverage.value == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# the position gate
# ---------------------------------------------------------------------------


def _row_at(t_s: float, player_id: int, team: str, x_m: float, y_m: float) -> TrackRow:
    return TrackRow(
        t=t_s,
        player_id=player_id,
        team=team,
        x_m=x_m,
        y_m=y_m,
        confidence=0.9,
        track_state="tracked",
    )


def test_gate_rejects_a_two_metre_match() -> None:
    annotation = _annotation(_sample(1.0), occlusions=(_mark(1.2, 1.4, "3"),))
    far = _row_at(1.0, 1, "A", POS["1"][0], POS["1"][1] + 2.0)
    rows = (far,) + _rows(1.0, {"2": 2, "3": 3, "4": 4})
    report = _evaluate(annotation, rows)
    assert report.coverage.value == pytest.approx(3.0 / 4.0)  # label 1 unmatched
    assert report.team_accuracy.value == pytest.approx(1.0)  # and not counted wrong


def test_match_at_the_gate_edge_is_taken() -> None:
    annotation = _annotation(_sample(1.0), occlusions=(_mark(1.2, 1.4, "3"),))
    edge = _row_at(1.0, 1, "A", POS["1"][0], POS["1"][1] + MATCH_GATE_M)
    rows = (edge,) + _rows(1.0, {"2": 2, "3": 3, "4": 4})
    report = _evaluate(annotation, rows)
    assert report.coverage.value == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. occlusion recovery
# ---------------------------------------------------------------------------


def test_occlusion_id_returning_within_2_s_counts_recovered() -> None:
    # mark 1 ends at 3.0 with a match 1.0 s later; mark 2 ends at 7.0 and the
    # next match sits exactly at the 2.0 s limit — both are recoveries.
    annotation = _annotation(
        _sample(1.0),
        _sample(4.0),
        _sample(9.0),
        occlusions=(_mark(2.0, 3.0, "1"), _mark(6.0, 7.0, "2")),
    )
    report = _evaluate(annotation, _rows_at((1.0, 4.0, 9.0)))
    assert all(d["recovered"] for d in report.occlusion_details)
    assert report.reacquisition_rate.value == pytest.approx(1.0)
    assert report.reacquisition_rate.passes is True


def test_occlusion_with_different_id_after_end_is_a_miss() -> None:
    annotation = _annotation(_sample(1.0), _sample(4.0), occlusions=(_mark(2.0, 3.0, "1"),))
    rows = _rows_at((1.0,)) + _rows(4.0, {"1": 2, "2": 1, "3": 3, "4": 4})
    report = _evaluate(annotation, rows)
    assert report.occlusion_details[0]["recovered"] is False
    assert report.reacquisition_rate.value == pytest.approx(0.0)
    assert report.reacquisition_rate.passes is False


def test_occlusion_without_any_match_after_end_is_a_miss() -> None:
    annotation = _annotation(
        _sample(1.0),
        _sample(5.6),  # 5.6 is 2.6 s after end_t = 3.0: outside the window
        occlusions=(_mark(2.0, 3.0, "1"),),
    )
    report = _evaluate(annotation, _rows_at((1.0, 5.6)))
    assert report.occlusion_details[0]["recovered"] is False
    assert report.reacquisition_rate.passes is False


def test_occlusion_without_any_match_before_start_is_a_miss() -> None:
    annotation = _annotation(_sample(4.0), occlusions=(_mark(2.0, 3.0, "1"),))
    report = _evaluate(annotation, _rows_at((4.0,)))
    assert report.occlusion_details[0]["recovered"] is False
    assert report.reacquisition_rate.passes is False


def _occlusion_boundary_scene(n_recovered: int) -> S3EvaluationReport:
    """20 marks: the first ``n_recovered`` come back with the same ID, the
    rest alternate between a wrong ID and no valid match after the end."""
    samples: list[TrackSample] = []
    rows: list[TrackRow] = []
    marks: list[OcclusionMark] = []
    for i in range(20):
        base = 100.0 * i
        marks.append(_mark(base + 2.0, base + 3.0, "1"))
        samples.append(_sample(base + 1.0))
        rows.extend(_rows(base + 1.0, IDENTITY))
        if i < n_recovered:
            after = IDENTITY
        elif (i - n_recovered) % 2 == 0:
            after = {"1": 2, "2": 1, "3": 3, "4": 4}
        else:
            continue  # no sample inside the 2 s return window: a miss
        samples.append(_sample(base + 4.0))
        rows.extend(_rows(base + 4.0, after))
    annotation = _annotation(*samples, occlusions=marks)
    return _evaluate(annotation, rows, spans=((0.0, 2000.0),))


def test_reacquisition_at_ninety_percent_passes() -> None:
    report = _occlusion_boundary_scene(n_recovered=18)  # 18/20
    assert report.reacquisition_rate.value == pytest.approx(0.9)
    assert report.reacquisition_rate.passes is True
    assert report.occlusion_details[0]["recovered"] is True
    assert report.occlusion_details[19]["recovered"] is False


def test_reacquisition_below_ninety_percent_fails() -> None:
    report = _occlusion_boundary_scene(n_recovered=17)  # 17/20
    assert report.reacquisition_rate.value == pytest.approx(0.85)
    assert report.reacquisition_rate.passes is False


def test_without_occlusion_marks_the_criterion_fails() -> None:
    # 20 marks per video is the premise of the criterion; zero marks means
    # the premise broke, and the evaluator may not report that as a pass.
    annotation = _annotation(_sample(1.0), _sample(2.0))
    report = _evaluate(annotation, _rows_at((1.0, 2.0)))
    assert report.reacquisition_rate.value == 0.0
    assert report.reacquisition_rate.passes is False


# ---------------------------------------------------------------------------
# the measured region
# ---------------------------------------------------------------------------


def test_sample_outside_the_high_shots_is_skipped_not_counted() -> None:
    # t=20.0 is outside the measured region and has no rows at all: counting
    # it would drag coverage down, so it must be skipped whole.
    annotation = _annotation(
        _sample(2.0),
        _sample(3.5),
        _sample(20.0),
        occlusions=(_mark(2.2, 2.6, "4"),),
    )
    report = _evaluate(annotation, _rows_at((2.0, 3.5)), spans=((0.0, 10.0),))
    assert report.coverage.value == pytest.approx(1.0)
    assert report.team_accuracy.value == pytest.approx(1.0)


def test_measured_span_merging_and_total() -> None:
    merged = merge_measured_spans(((5.0, 6.0), (1.0, 3.0), (2.0, 4.0)))
    assert merged == ((1.0, 4.0), (5.0, 6.0))
    assert measured_span_total_s(merged) == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# the human switch marks (cross-check only)
# ---------------------------------------------------------------------------


def test_switch_mark_without_auto_detection_lands_in_misses() -> None:
    annotation, rows = _baseline()
    annotation = dataclasses.replace(
        annotation, switch_events=(SwitchMark(t_s=4.5, labels=("1", "2")),)
    )
    report = _evaluate(annotation, rows)
    checks = [d for d in report.switch_details if d["kind"] == "mark_check"]
    assert len(checks) == 1
    assert checks[0]["t_s"] == 4.5
    assert checks[0]["detected"] is False
    # the cross-check never flips the verdict on its own:
    assert report.passes is True


def test_switch_mark_near_an_auto_swap_is_confirmed() -> None:
    annotation, rows = _swap_scene()
    annotation = dataclasses.replace(
        annotation, switch_events=(SwitchMark(t_s=2.5, labels=("1", "2")),)
    )
    report = _evaluate(annotation, rows, spans=((0.0, 600.0),))
    checks = [d for d in report.switch_details if d["kind"] == "mark_check"]
    assert len(checks) == 1
    assert checks[0]["detected"] is True
    assert checks[0]["auto_swap_t_s"] == 2.0


# ---------------------------------------------------------------------------
# the conjunction
# ---------------------------------------------------------------------------


def _verdict_of(report: S3EvaluationReport, name: str) -> MetricVerdict:
    attribute = {
        "switch": "id_switch_rate_per_10min",
        "team": "team_accuracy",
        "coverage": "coverage",
        "reacquisition": "reacquisition_rate",
    }[name]
    return getattr(report, attribute)


def test_passes_requires_all_four_criteria() -> None:
    annotation, rows = _baseline()
    assert _evaluate(annotation, rows).passes is True

    def fails_exactly(name: str, report: S3EvaluationReport) -> None:
        assert _verdict_of(report, name).passes is False, name
        assert report.passes is False, name
        others = {"switch", "team", "coverage", "reacquisition"} - {name}
        assert all(_verdict_of(report, key).passes for key in others), name

    # switch rate: ids trade once at t=2.0 inside a short measured region.
    times = (1.0, 2.0, 3.0, 4.0, 5.0)
    annotation_sw = _annotation(
        *(_sample(t) for t in times), occlusions=(_mark(1.5, 2.5, "3"),)
    )
    rows_sw = (
        _rows(1.0, IDENTITY)
        + _rows(2.0, {"1": 2, "2": 1, "3": 3, "4": 4})
        + _rows(3.0, IDENTITY)
        + _rows(4.0, IDENTITY)
        + _rows(5.0, IDENTITY)
    )
    fails_exactly("switch", _evaluate(annotation_sw, rows_sw, spans=((0.0, 100.0),)))

    # team: labels 1 and 2 walk with the wrong team on two instants (4/20).
    annotation_tm, _ = _baseline()
    rows_tm = _rows_at(times, {1.0: ("1", "2"), 2.0: ("1", "2")})
    fails_exactly("team", _evaluate(annotation_tm, rows_tm))

    # coverage: label 1 has no row at two of five instants (18/20).
    annotation_cv, rows_cv = _coverage_scene({1.0: ("1",), 2.0: ("1",)})
    fails_exactly("coverage", _evaluate(annotation_cv, rows_cv))

    # reacquisition: the mark's return window holds no valid match.
    annotation_oc, rows_oc = _baseline()
    annotation_oc = dataclasses.replace(
        annotation_oc, occlusions=(_mark(1.5, 5.5, "3"),)  # last sample is 5.0
    )
    fails_exactly("reacquisition", _evaluate(annotation_oc, rows_oc))


# ---------------------------------------------------------------------------
# players.csv loading (the CLI's input path)
# ---------------------------------------------------------------------------


def test_load_players_csv_round_trips_the_contract(tmp_path: Path) -> None:
    rows = (
        TrackRow(
            t=1.0, player_id=1, team="A", x_m=-2.5, y_m=4.25,
            confidence=0.9, track_state="tracked",
        ),
        TrackRow(
            t=1.0, player_id=2, team="A", x_m=None, y_m=None,
            confidence=0.0, track_state="lost",
        ),
    )
    path = tmp_path / "players.csv"
    write_tracking_results(TrackingResult(rows=rows, quality={}), path)

    loaded = load_players_csv(path)
    assert [row.player_id for row in loaded] == [1, 2]
    assert loaded[0].track_state == "tracked"
    assert loaded[0].x_m == pytest.approx(-2.5)
    assert loaded[0].y_m == pytest.approx(4.25)
    assert loaded[1].track_state == "lost"
    assert loaded[1].x_m is None and loaded[1].y_m is None


def test_load_players_csv_rejects_a_foreign_header(tmp_path: Path) -> None:
    path = tmp_path / "players.csv"
    path.write_text("t,player_id,team,x,y,confidence,track_state\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        load_players_csv(path)
