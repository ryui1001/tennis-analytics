"""Match detections against the ground truth and score S2's three criteria.

The rules are fixed by ``docs/designs/s2-player-pose-design.md`` §6.6: a
player counts as detected when a candidate observation's bbox — expanded by
5 % of its height — contains the truth contact point; the error is the
metre distance on the court plane; the numerator and denominator count only
players whose truth contact maps inside the court plus its margins (+2 m at
the sidelines, +5.5 m past the baselines — measured revision of 2026-11-22,
see ``COURT_MARGIN_Y_M`` — and fully in frame for the detection rate);
people outside those margins are never mistakes, only reported as spurious.
One observation covering two players counts both as detected and shows up in
``shared_count``. Summaries group by (run, video) so a 60 fps and a 30 fps
run of one video stay separate verdicts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.geometry import HALF_LENGTH_M, HALF_WIDTH_M
from tennis_analytics.court.project import to_court_meters
from tennis_analytics.detect.base import (
    ANKLE_KEYS,
    PersonObservation,
    bbox_bottom_center,
)
from tennis_analytics.pose.feet_annotation import AnnotatedPlayer, FeetAnnotation

DETECTION_RATE_MIN = 0.95
ERROR_MEDIAN_MAX_M = 0.5
ERROR_P90_MAX_M = 1.0
ANKLE_RATE_MIN = 0.9
ANKLE_CONF_MIN = 0.3
BBOX_EXPAND_RATIO = 0.05
COURT_MARGIN_X_M = 2.0
"""Sideline margin beyond which a person is not a player (yet)."""
COURT_MARGIN_Y_M = 5.5
"""Baseline margin. Measured revisions of 2026-11-22 (+2 m uniform → +4 m →
+5 m → +5.5 m, each human-approved). +5 m (|y| ≤ 16.885 m) admitted sample2's
farthest far-back player at y = 16.77 m with no non-player added, but under
drift correction that far depth resolves roughly 0.2 m per pixel and the same
player moved across the boundary (t=82.0 label 4: 16.82 m uncorrected,
17.03 m corrected). +5.5 m (|y| ≤ 17.385 m) keeps every playing position
inside; the nearest non-player inside the sideline band is still at 28.9 m
(sample1 t=164) and the spectators at ≥ 37.5 m, so the margin stays ~11 m
below the first non-player and admits no one new.
"""


@dataclass(frozen=True)
class PlayerMeasurement:
    """What one ground-truth player did against one run's detections."""

    video: str
    frame_time_s: float
    label: str
    detected: bool
    error_m: float | None
    ankle_visible: bool | None
    shared: bool
    in_denominator: bool
    obs_index: int | None = None
    """Position of the matched observation in the frame's detection list.

    ``None`` when the player was missed. Overlay rendering looks the error up
    per detection through this index instead of repeating the match logic.
    """


@dataclass(frozen=True)
class FrameReport:
    """One annotated frame's measurements and its unmatched detections."""

    video: str
    frame_time_s: float
    players: tuple[PlayerMeasurement, ...]
    unmatched_on_court: int
    unmatched_off_court: int
    shared_bboxes: int = 0
    run: str = ""


@dataclass(frozen=True)
class VideoSummary:
    """The acceptance numbers for one video at one run (video x frame rate)."""

    video: str
    n_annotated: int
    n_scored: int
    detection_rate: float
    error_median_m: float | None
    error_p90_m: float | None
    ankle_rate: float
    spurious_on_court: int
    spurious_off_court: int
    shared_count: int
    n_errors: int = 0
    run: str = ""


def match_frames(
    annotations: Sequence[FeetAnnotation],
    observations: Mapping[float, Sequence[PersonObservation]],
    cals: Mapping[float, Calibration],
    *,
    run: str = "",
) -> list[FrameReport]:
    """Score each annotated frame against the observations at its timestamp.

    ``cals`` must carry a calibration for every annotated frame time — truth
    pixels become metres through it, so a frame measured with a different
    camera fit is a programming error, not a fallback. ``observations`` is
    indexed the same way: a frame the run never processed raises instead of
    being scored as all-missed. Two annotation files for one frame time are
    rejected rather than counted twice.
    """
    reports = []
    seen: set[tuple[str, float]] = set()
    for ann in sorted(annotations, key=lambda a: a.frame_time_s):
        key = (ann.video, ann.frame_time_s)
        if key in seen:
            raise ValueError(
                f"duplicate annotations for {ann.video} at t={ann.frame_time_s}; "
                "one annotation file per frame time is the contract"
            )
        seen.add(key)
        reports.append(_match_one(ann, observations[ann.frame_time_s], cals[ann.frame_time_s], run))
    return reports


def summarise(reports: Sequence[FrameReport]) -> list[VideoSummary]:
    """Aggregate frame reports into one summary per (run, video)."""
    by_run_video: dict[tuple[str, str], list[FrameReport]] = {}
    for report in reports:
        by_run_video.setdefault((report.run, report.video), []).append(report)
    summaries = []
    for run, video in sorted(by_run_video):
        frame_reports = by_run_video[(run, video)]
        players = [player for report in frame_reports for player in report.players]
        scored = [player for player in players if player.in_denominator]
        detected = [player for player in scored if player.detected]
        errors = sorted(p.error_m for p in scored if p.error_m is not None)
        summaries.append(
            VideoSummary(
                video=video,
                n_annotated=len(players),
                n_scored=len(scored),
                detection_rate=len(detected) / len(scored) if scored else 0.0,
                error_median_m=float(np.median(errors)) if errors else None,
                error_p90_m=_p90(errors) if errors else None,
                ankle_rate=(
                    sum(1 for p in detected if p.ankle_visible) / len(detected)
                    if detected
                    else 0.0
                ),
                spurious_on_court=sum(r.unmatched_on_court for r in frame_reports),
                spurious_off_court=sum(r.unmatched_off_court for r in frame_reports),
                shared_count=sum(r.shared_bboxes for r in frame_reports),
                n_errors=len(errors),
                run=run,
            )
        )
    return summaries


def passes(summary: VideoSummary) -> bool:
    """True only when every S2 criterion holds for this summary."""
    return (
        summary.n_scored > 0
        and summary.detection_rate >= DETECTION_RATE_MIN
        and summary.error_median_m is not None
        and summary.error_median_m <= ERROR_MEDIAN_MAX_M
        and summary.error_p90_m is not None
        and summary.error_p90_m <= ERROR_P90_MAX_M
        and summary.ankle_rate >= ANKLE_RATE_MIN
    )


def _match_one(
    ann: FeetAnnotation,
    observations: Sequence[PersonObservation],
    cal: Calibration,
    run: str,
) -> FrameReport:
    if tuple(cal.image_shape) != tuple(ann.image_shape):
        raise ValueError(
            f"{ann.video} t={ann.frame_time_s}: calibration image_shape "
            f"{tuple(cal.image_shape)} does not match the annotation's "
            f"{tuple(ann.image_shape)}"
        )
    candidates, off_court = _select_court_candidates(observations, cal)
    chosen_for, chosen_count = _assign_observations(ann, candidates)
    measurements, shared_bboxes, unmatched_on_court = _frame_measurements(
        ann, observations, candidates, chosen_for, chosen_count, cal
    )
    return FrameReport(
        video=ann.video,
        frame_time_s=ann.frame_time_s,
        players=tuple(measurements),
        unmatched_on_court=unmatched_on_court,
        unmatched_off_court=off_court,
        shared_bboxes=shared_bboxes,
        run=run,
    )


def _select_court_candidates(
    observations: Sequence[PersonObservation], cal: Calibration
) -> tuple[list[PersonObservation], int]:
    """Keep detections standing in the court zone; count the rest off-court."""
    candidates: list[PersonObservation] = []
    off_court = 0
    for obs in observations:
        point = candidate_court_point(obs, cal)
        if point is not None and within_court_zone(point):
            candidates.append(obs)
        else:
            off_court += 1
    return candidates, off_court


def _assign_observations(
    ann: FeetAnnotation, candidates: Sequence[PersonObservation]
) -> tuple[dict[str, PersonObservation | None], dict[int, int]]:
    """Pick the best candidate per player, keeping per-observation choice counts.

    Choice counts are keyed by ``id(obs)``: two players sharing one bbox must
    be detected as sharing the very same object, so identity, not equality,
    is the rule and iteration order decides which detection is preferred.
    """
    chosen_for: dict[str, PersonObservation | None] = {}
    chosen_count: dict[int, int] = {}
    for player in ann.players:
        matches = [obs for obs in candidates if _bbox_covers(obs, player.contact_px)]
        # Closest foot/contact wins so a tall near-side bbox cannot steal a
        # far-side player's match; equal-distance ties fall through to confidence.
        best = (
            min(
                matches,
                key=lambda obs: (
                    _foot_distance(obs, player.contact_px),
                    -obs.confidence,
                    -obs.contact_conf,
                ),
            )
            if matches
            else None
        )
        chosen_for[player.label] = best
        if best is not None:
            chosen_count[id(best)] = chosen_count.get(id(best), 0) + 1
    return chosen_for, chosen_count


def _frame_measurements(
    ann: FeetAnnotation,
    observations: Sequence[PersonObservation],
    candidates: Sequence[PersonObservation],
    chosen_for: dict[str, PersonObservation | None],
    chosen_count: dict[int, int],
    cal: Calibration,
) -> tuple[list[PlayerMeasurement], int, int]:
    """Build per-player measurements plus the frame's shared/unmatched counts."""
    index_by_id = {id(obs): index for index, obs in enumerate(observations)}
    truths = {player.label: _truth_point(player, cal) for player in ann.players}
    measurements = []
    for player in ann.players:
        best = chosen_for[player.label]
        truth_m = truths[player.label]
        error_m = None
        ankle_visible: bool | None = None
        if best is not None:
            if best.contact_m is not None and truth_m is not None:
                error_m = math.dist(truth_m, best.contact_m)
            ankle_visible = any(
                best.key_conf.get(key, 0.0) >= ANKLE_CONF_MIN for key in ANKLE_KEYS
            )
        # §6.6: only people whose contact point sits within the court margins
        # (2 m at the sidelines, 5 m past the baselines) are players at all;
        # the detection rate additionally requires fully_in_frame. A truth
        # pixel the calibration cannot project maps to the horizon — a broken
        # fit — so that player is unmeasurable and leaves the denominator
        # rather than lending a fake vote.
        in_denominator = (
            player.fully_in_frame and truth_m is not None and within_court_zone(truth_m)
        )
        measurements.append(
            PlayerMeasurement(
                video=ann.video,
                frame_time_s=ann.frame_time_s,
                label=player.label,
                detected=best is not None,
                error_m=error_m,
                ankle_visible=ankle_visible,
                shared=best is not None and chosen_count[id(best)] >= 2,
                in_denominator=in_denominator,
                obs_index=None if best is None else index_by_id[id(best)],
            )
        )
    shared_bboxes = sum(1 for count in chosen_count.values() if count >= 2)
    unmatched_on_court = sum(1 for obs in candidates if id(obs) not in chosen_count)
    return measurements, shared_bboxes, unmatched_on_court


def candidate_court_point(obs: PersonObservation, cal: Calibration) -> tuple[float, float] | None:
    """Where this detection stands on the court, or ``None`` past the horizon.

    The contact metres the backend produced win; without them the bbox bottom
    centre is projected, because that is what a contact estimate would have
    been built from. Public so overlay drawing classifies detections with the
    very rule the scorer uses.
    """
    if obs.contact_m is not None:
        return obs.contact_m
    foot_px = np.array(bbox_bottom_center(obs.bbox_px))
    try:
        metres = to_court_meters(cal, foot_px)
    except ValueError:  # the bbox bottom sits on or beyond the horizon
        return None
    return float(metres[0]), float(metres[1])


def _truth_point(player: AnnotatedPlayer, cal: Calibration) -> tuple[float, float] | None:
    try:
        metres = to_court_meters(cal, np.asarray(player.contact_px, dtype=float))
    except ValueError:  # the clicked pixel maps to the horizon: unmeasurable
        return None
    return float(metres[0]), float(metres[1])


def within_court_zone(point_m: tuple[float, float]) -> bool:
    """True when a court-metre point is a player position (court + margins).

    Public for the same reason as :func:`candidate_court_point`: the overlay
    drawing must classify with exactly the scorer's rule, never a copy.
    """
    return (
        abs(point_m[0]) <= HALF_WIDTH_M + COURT_MARGIN_X_M
        and abs(point_m[1]) <= HALF_LENGTH_M + COURT_MARGIN_Y_M
    )


def _foot_distance(obs: PersonObservation, contact_px: tuple[float, float]) -> float:
    if obs.contact_px is not None:
        return math.dist(obs.contact_px, contact_px)
    return math.dist(bbox_bottom_center(obs.bbox_px), contact_px)


def _bbox_covers(obs: PersonObservation, contact_px: tuple[float, float]) -> bool:
    x0, y0, x1, y1 = obs.bbox_px
    pad = BBOX_EXPAND_RATIO * (y1 - y0)
    return x0 - pad <= contact_px[0] <= x1 + pad and y0 - pad <= contact_px[1] <= y1 + pad


def _p90(errors: Sequence[float]) -> float:
    """Design §2, ruling of 2026-11-20: the ``ceil(0.1 * n)``-th largest value.

    At the acceptance size n=40 this is the 4th from the top, exactly as the
    design text says. The common nearest-rank reading (``ceil(0.9 * n)``-th
    smallest) returns the 5th from the top there — one place more lenient,
    enough to flip a verdict, so it is deliberately not used.
    """
    rank_from_top = math.ceil(0.1 * len(errors))
    return errors[len(errors) - rank_from_top]
