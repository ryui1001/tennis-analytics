"""Measure the four S3 acceptance criteria against the human track answers.

Design §7.2 fixes how each criterion is read off the annotation samples and
the ``players.csv`` tracks:

* **ID switch rate** — every sample time pairs the truth metres with the
  ``tracked``/``predicted`` track positions by Hungarian one-to-one
  assignment through a 1.5 m gate; per label the *valid* (``tracked``)
  matches form a series of player ids, and an id change between two
  consecutive valid matches counts as one switch, one across a matching
  gap too. The total is normalised per ten minutes of the measured region
  (the union of the high-confidence static shots, passed in by the caller);
* **team accuracy** — among the valid matches, the share whose track team
  equals the label's team, with label→A/B decided once by a majority vote
  over the samples (the same once-per-video fixity the anchor rule uses);
* **coverage** — of the visible truth players, the share a
  ``tracked``/``predicted`` track reached in the same assignment;
* **reacquisition** — of the human occlusion marks, the share whose label
  carries the same valid-match id from just before ``start_t`` into a valid
  match within 2.0 s after ``end_t``; a mark whose return window holds no
  valid match counts as a miss, and zero marks breaks the 20-marks-per-video
  premise, so it fails rather than passing vacuously.

The evaluator stays video-free like the rest of ``track/``: truth pixels
become metres through the injected ``contact_to_m`` callable, and the
measured spans arrive as plain intervals. A ratio with no denominator —
no measured span, no match, no mark — reports 0.0 and fails; the evaluator
never trades a missing premise for a pass.
"""

from __future__ import annotations

import csv
import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from tennis_analytics.track.annotation import TEAMS, TrackAnnotation
from tennis_analytics.track.output import PLAYERS_CSV_HEADER, TrackRow

MATCH_GATE_M = 1.5
"""The §8 confirmed position gate: a truth point this far from every track
is not that track's, however plausible it looks."""
SWITCH_RATE_MAX_PER_10MIN = 2.0
TEAM_ACCURACY_MIN = 0.99
COVERAGE_MIN = 0.95
REACQUISITION_RATE_MIN = 0.90
REACQUIRE_AFTER_S = 2.0
"""How long after an occlusion's end the same id must reappear."""
SWITCH_MARK_TOLERANCE_S = 2.0
"""A human switch mark counts as cross-checked when an automatic switch of
one of its labels falls within this window."""
ROW_NEAR_TOLERANCE_S = 0.1
"""How close a ``players.csv`` row must be to a sample time to stand in for
it: the output grid is a 1/30 s grid, so a real sample is always nearer."""

_TOLERANCE = 1e-9
_BIG_COST = 1e6

ContactToMetres = Callable[[float, tuple[float, float]], "tuple[float, float] | None"]


@dataclass(frozen=True)
class MetricVerdict:
    """One criterion's measured value, the human-set threshold, the verdict.

    ``passes`` is False whenever the measurement had no premise to stand on
    (no measured span, no valid match, no occlusion mark): a ratio nobody
    could compute is not a pass.
    """

    value: float
    threshold: float
    passes: bool


@dataclass(frozen=True)
class S3EvaluationReport:
    """The acceptance numbers for one run of one video."""

    video: str
    run: str
    id_switch_rate_per_10min: MetricVerdict
    team_accuracy: MetricVerdict
    coverage: MetricVerdict
    reacquisition_rate: MetricVerdict
    passes: bool
    switch_details: list[dict[str, Any]]
    occlusion_details: list[dict[str, Any]]


@dataclass(frozen=True)
class _Match:
    """One label's position match at one sample time."""

    player_id: int
    team: str
    state: str
    distance_m: float


def merge_measured_spans(spans: Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    """Sort and merge overlapping intervals; touching ends merge too."""
    ordered = sorted((float(start), float(end)) for start, end in spans)
    merged: list[tuple[float, float]] = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


def measured_span_total_s(spans: Sequence[tuple[float, float]]) -> float:
    """The total length of the (already merged) measured region, in seconds."""
    return sum(float(end) - float(start) for start, end in spans)


def _in_spans(t_s: float, merged: Sequence[tuple[float, float]]) -> bool:
    return any(start - _TOLERANCE <= t_s <= end + _TOLERANCE for start, end in merged)


def majority_team_by_label(annotation: TrackAnnotation) -> dict[str, str]:
    """Each label's team by a majority vote over every sample of it.

    Decided once for the whole video, like the anchor's A/B assignment. A
    label whose samples split evenly contradicts the labelling guide (teams
    are fixed in the anchor frame); ``TEAMS`` order breaks that tie
    deterministically, and the acceptance record is where a human notices.
    """
    votes: dict[str, dict[str, int]] = {}
    for sample in annotation.samples:
        for player in sample.players:
            if player.team not in TEAMS:
                continue
            by_team = votes.setdefault(player.label, dict.fromkeys(TEAMS, 0))
            by_team[player.team] += 1
    return {
        label: max(TEAMS, key=lambda team, counts=counts: (counts[team], team == TEAMS[0]))
        for label, counts in votes.items()
    }


def evaluate_tracking(
    annotation: TrackAnnotation,
    rows: Sequence[TrackRow],
    *,
    run: str,
    measured_spans_s: Sequence[tuple[float, float]],
    contact_to_m: ContactToMetres,
    gate_m: float = MATCH_GATE_M,
) -> S3EvaluationReport:
    """Score one run's tracks against one video's ground truth.

    ``measured_spans_s`` is the union of the high-confidence static shots
    (samples outside it are skipped, not counted); ``contact_to_m`` is the
    caller's calibrated pixel→metre funnel for a given time.
    """
    spans = merge_measured_spans(measured_spans_s)
    span_total_s = measured_span_total_s(spans)
    team_of_label = majority_team_by_label(annotation)
    rows_by_player: dict[int, list[TrackRow]] = {}
    for row in rows:
        rows_by_player.setdefault(int(row.player_id), []).append(row)

    series: dict[str, list[tuple[float, int, str]]] = {}  # label -> (t, id, team)
    sample_times: list[float] = []
    coverage_total = 0
    coverage_hit = 0
    for sample in sorted(annotation.samples, key=lambda s: s.t_s):
        if not _in_spans(sample.t_s, spans):
            continue
        sample_times.append(sample.t_s)
        measurable, matches = _match_sample(sample, rows_by_player, contact_to_m, gate_m)
        coverage_total += len(measurable)
        coverage_hit += len(matches)  # every candidate row is tracked or predicted
        for label, match in matches.items():
            if match.state == "tracked":
                series.setdefault(label, []).append((sample.t_s, match.player_id, match.team))

    switch_details = _switch_details(series, sample_times)
    switches = len([d for d in switch_details if d["kind"] == "auto_swap"])
    switch_details.extend(_mark_checks(annotation, switch_details))

    team_total = sum(len(entries) for entries in series.values())
    team_correct = sum(
        1
        for label, entries in series.items()
        for _, _, team in entries
        if team_of_label.get(label, "") == team
    )

    occlusion_details, occlusion_hits = _occlusion_details(annotation, series)

    switch_value = switches / (span_total_s / 600.0) if span_total_s > 0.0 else 0.0
    verdicts = (
        MetricVerdict(
            value=switch_value,
            threshold=SWITCH_RATE_MAX_PER_10MIN,
            passes=span_total_s > 0.0 and switch_value <= SWITCH_RATE_MAX_PER_10MIN + _TOLERANCE,
        ),
        MetricVerdict(
            value=team_correct / team_total if team_total else 0.0,
            threshold=TEAM_ACCURACY_MIN,
            passes=team_total > 0
            and team_correct / team_total >= TEAM_ACCURACY_MIN - _TOLERANCE,
        ),
        MetricVerdict(
            value=coverage_hit / coverage_total if coverage_total else 0.0,
            threshold=COVERAGE_MIN,
            passes=coverage_total > 0
            and coverage_hit / coverage_total >= COVERAGE_MIN - _TOLERANCE,
        ),
        MetricVerdict(
            value=occlusion_hits / len(occlusion_details) if occlusion_details else 0.0,
            threshold=REACQUISITION_RATE_MIN,
            passes=bool(occlusion_details)
            and occlusion_hits / len(occlusion_details) >= REACQUISITION_RATE_MIN - _TOLERANCE,
        ),
    )
    return S3EvaluationReport(
        video=annotation.video,
        run=run,
        id_switch_rate_per_10min=verdicts[0],
        team_accuracy=verdicts[1],
        coverage=verdicts[2],
        reacquisition_rate=verdicts[3],
        passes=all(verdict.passes for verdict in verdicts),
        switch_details=switch_details,
        occlusion_details=occlusion_details,
    )


def _match_sample(
    sample,
    rows_by_player: Mapping[int, list[TrackRow]],
    contact_to_m: ContactToMetres,
    gate_m: float,
) -> tuple[set[str], dict[str, _Match]]:
    """One-to-one position match for one sample time (design §7.2-1).

    Returns the labels that could be measured in metres at all (the coverage
    denominator) and the labels that won a match within the gate.
    """
    truth: dict[str, tuple[float, float]] = {}
    for player in sample.players:
        if not player.visible or player.contact_px is None:
            continue
        metres = contact_to_m(sample.t_s, (float(player.contact_px[0]), float(player.contact_px[1])))
        if metres is None or not math.isfinite(metres[0]) or not math.isfinite(metres[1]):
            continue  # no trustworthy metres: neither credit nor blame
        truth[player.label] = (float(metres[0]), float(metres[1]))

    candidates: dict[int, TrackRow] = {}
    for player_id, player_rows in rows_by_player.items():
        best: tuple[float, TrackRow] | None = None
        for row in player_rows:
            if row.track_state not in ("tracked", "predicted") or row.x_m is None or row.y_m is None:
                continue
            distance = abs(float(row.t) - sample.t_s)
            if distance <= ROW_NEAR_TOLERANCE_S and (best is None or distance < best[0]):
                best = (distance, row)
        if best is not None:
            candidates[player_id] = best[1]

    if not truth or not candidates:
        return set(truth), {}
    labels = sorted(truth)
    ids = sorted(candidates)
    cost = np.full((len(labels), len(ids)), _BIG_COST, dtype=float)
    for i, label in enumerate(labels):
        tx_m, ty_m = truth[label]
        for j, player_id in enumerate(ids):
            row = candidates[player_id]
            distance = math.hypot(float(row.x_m) - tx_m, float(row.y_m) - ty_m)
            if distance <= gate_m + _TOLERANCE:
                cost[i, j] = distance
    matches: dict[str, _Match] = {}
    for i, j in zip(*linear_sum_assignment(cost), strict=True):
        if cost[i, j] >= _BIG_COST:
            continue
        row = candidates[ids[j]]
        matches[labels[i]] = _Match(
            player_id=ids[j],
            team=row.team,
            state=row.track_state,
            distance_m=float(cost[i, j]),
        )
    return set(truth), matches


def _switch_details(
    series: Mapping[str, list[tuple[float, int, str]]],
    sample_times: Sequence[float],
) -> list[dict[str, Any]]:
    """Per-label id changes: one per consecutive change, gap-bridged or not."""
    details: list[dict[str, Any]] = []
    for label in sorted(series):
        entries = series[label]
        valid_times = {t_s for t_s, _, _ in entries}
        for (t_prev, id_prev, _), (t_next, id_next, _) in itertools.pairwise(entries):
            if id_prev == id_next:
                continue
            across_gap = any(
                t_prev < t_s < t_next and t_s not in valid_times for t_s in sample_times
            )
            details.append(
                {
                    "kind": "auto_swap",
                    "label": label,
                    "from_player_id": id_prev,
                    "to_player_id": id_next,
                    "from_t_s": t_prev,
                    "to_t_s": t_next,
                    "across_gap": across_gap,
                }
            )
    return details


def _mark_checks(
    annotation: TrackAnnotation,
    auto_swaps: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Cross-check every human switch mark against the automatic count."""
    checks: list[dict[str, Any]] = []
    for mark in sorted(annotation.switch_events, key=lambda m: m.t_s):
        hits = sorted(
            (
                swap["to_t_s"]
                for swap in auto_swaps
                if swap["label"] in mark.labels
                and abs(swap["to_t_s"] - mark.t_s) <= SWITCH_MARK_TOLERANCE_S + _TOLERANCE
            ),
            key=lambda t_s: abs(t_s - mark.t_s),
        )
        checks.append(
            {
                "kind": "mark_check",
                "t_s": float(mark.t_s),
                "labels": list(mark.labels),
                "detected": bool(hits),
                "auto_swap_t_s": hits[0] if hits else None,
            }
        )
    return checks


def _occlusion_details(
    annotation: TrackAnnotation,
    series: Mapping[str, list[tuple[float, int, str]]],
) -> tuple[list[dict[str, Any]], int]:
    """Per mark: did the id before ``start_t`` reappear within 2 s of ``end_t``?"""
    details: list[dict[str, Any]] = []
    hits = 0
    for mark in sorted(annotation.occlusions, key=lambda m: m.start_s):
        entries = series.get(mark.player_label, [])
        before = [(t_s, pid) for t_s, pid, _ in entries if t_s <= mark.start_s + _TOLERANCE]
        window_end = mark.end_s + REACQUIRE_AFTER_S + _TOLERANCE
        after = [
            (t_s, pid)
            for t_s, pid, _ in entries
            if mark.end_s - _TOLERANCE <= t_s <= window_end
        ]
        before_id = before[-1][1] if before else None
        after_id = after[0][1] if after else None
        if before_id is None:
            reason = "no valid tracked correspondence before start_t"
        elif after_id is None:
            reason = f"no valid correspondence within {REACQUIRE_AFTER_S} s after end_t"
        elif after_id != before_id:
            reason = f"player id {after_id} after the end, not {before_id}"
        else:
            reason = "same player id before and after"
        recovered = before_id is not None and after_id == before_id
        hits += int(recovered)
        details.append(
            {
                "label": mark.player_label,
                "start_t": float(mark.start_s),
                "end_t": float(mark.end_s),
                "kind": mark.kind,
                "before_player_id": before_id,
                "before_t_s": before[-1][0] if before else None,
                "after_player_id": after_id,
                "after_t_s": after[0][0] if after else None,
                "recovered": recovered,
                "reason": reason,
            }
        )
    return details, hits


def load_players_csv(path: Path) -> tuple[TrackRow, ...]:
    """Read the seven-column ``players.csv`` contract back into rows."""
    text = Path(path).read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or lines[0].strip() != PLAYERS_CSV_HEADER:
        raise ValueError(
            f"{path}: the header must be the contract "
            f"{PLAYERS_CSV_HEADER!r}, got {lines[0] if lines else ''!r}"
        )
    rows: list[TrackRow] = []
    reader = csv.reader(lines[1:])
    for number, fields in enumerate(reader, start=2):
        if not fields or (len(fields) == 1 and not fields[0].strip()):
            continue
        if len(fields) != 7:
            raise ValueError(f"{path}: row {number} needs 7 columns, got {len(fields)}")
        try:
            rows.append(
                TrackRow(
                    t=float(fields[0]),
                    player_id=int(fields[1]),
                    team=fields[2],
                    x_m=None if not fields[3].strip() else float(fields[3]),
                    y_m=None if not fields[4].strip() else float(fields[4]),
                    confidence=float(fields[5]),
                    track_state=fields[6],
                )
            )
        except ValueError as error:
            raise ValueError(f"{path}: row {number} is not readable: {error}") from error
    return tuple(rows)
