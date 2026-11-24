#!/usr/bin/env python3
"""Score one run's ``players.csv`` against the track ground truth.

The four S3 acceptance criteria (design §7.2 — ID switches per ten minutes,
team accuracy, coverage, occlusion reacquisition) are measured by
``tennis_analytics.track.evaluate``; this CLI only wires the world to it:
truth pixels go through the cached, drift-corrected calibration, the
measured region is the union of the high-confidence static shots, and the
tracks come from ``track_players.py``'s ``players.csv``. The result is
``<out>/<video stem>/metrics.json`` plus one overlay PNG per sample time
(only when ``--video`` names the file to read frames from): the projected
court, and for every ``tracked``/``predicted`` row a circle in
``PLAYER_COLOURS`` with its ``id:team`` and, for a prediction, a ``P``
marker. ``lost`` rows draw nothing — an empty coordinate is never drawn as
a guess. Exit code 1 whenever a criterion fails, so the shell can gate on
it; a human switch mark the automatic count missed only prints a note.
"""

import argparse
import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.project import to_court_meters, to_image_pixels
from tennis_analytics.io.video import frame_at
from tennis_analytics.pose.shot_calibration import (
    cached_shot_calibration,
    calibration_at,
    scan_shots,
)
from tennis_analytics.track.annotation import AnnotationFileError, load_track_annotation
from tennis_analytics.track.evaluate import (
    ROW_NEAR_TOLERANCE_S,
    S3EvaluationReport,
    evaluate_tracking,
    load_players_csv,
    majority_team_by_label,
    measured_span_total_s,
    merge_measured_spans,
)
from tennis_analytics.track.output import TrackRow
from tennis_analytics.viz.overlay import PLAYER_COLOURS, draw_court_overlay, draw_text

DEFAULT_CACHE_DIR = Path("results/s2/shot_calibration")
DEFAULT_OUT_DIR = Path("results/s3/final")
SCAN_STEP_S = 0.5
_TOLERANCE = 1e-9


def _nearest_rows(rows: list[TrackRow], t_s: float) -> dict[int, TrackRow]:
    """Each player's closest drawn row to ``t_s`` (lost rows never draw)."""
    best: dict[int, tuple[float, TrackRow]] = {}
    for row in rows:
        if row.track_state == "lost" or row.x_m is None or row.y_m is None:
            continue
        distance = abs(row.t - t_s)
        if distance <= ROW_NEAR_TOLERANCE_S and (
            row.player_id not in best or distance < best[row.player_id][0]
        ):
            best[row.player_id] = (distance, row)
    return {player_id: row for player_id, (_, row) in best.items()}


def _draw_overlay(
    video: Path, t_s: float, cal: Calibration, rows: list[TrackRow], out_path: Path
) -> None:
    """One sample instant in the acceptance language: court + four tracks."""
    canvas = draw_court_overlay(frame_at(video, t_s), cal)
    scale = max(1.0, canvas.shape[1] / 1600.0)
    radius = max(6, round(14 * scale))
    for player_id, row in sorted(_nearest_rows(rows, t_s).items()):
        point = to_image_pixels(cal, np.asarray([row.x_m, row.y_m], dtype=float))
        if not np.isfinite(point).all():
            continue
        centre = (round(float(point[0])), round(float(point[1])))
        colour = PLAYER_COLOURS[(player_id - 1) % len(PLAYER_COLOURS)]
        if row.track_state == "tracked":
            cv2.circle(canvas, centre, radius, colour, -1, cv2.LINE_AA)
        else:  # a prediction is a ring: the claim is weaker, draw it weaker
            cv2.circle(canvas, centre, radius, colour, 2, cv2.LINE_AA)
        label = f"{player_id}:{row.team}" + ("" if row.track_state == "tracked" else " P")
        draw_text(
            canvas,
            label,
            (centre[0] + radius + 4, max(20, centre[1] - radius)),
            0.9 * scale,
            colour,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), canvas):
        raise SystemExit(f"could not write the overlay PNG to {out_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--players-csv", required=True, type=Path, help="players.csv from track_players.py"
    )
    parser.add_argument(
        "--annotation", required=True, type=Path, help="track ground-truth JSON"
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"shot/calibration cache (default: {DEFAULT_CACHE_DIR})",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"results go to <out-dir>/<video stem>/ (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="the video file: needed only for overlay frames when the cache is complete",
    )
    args = parser.parse_args(argv)

    try:
        annotation = load_track_annotation(args.annotation)
    except (AnnotationFileError, OSError, ValueError) as error:
        raise SystemExit(f"cannot read the annotation: {error}") from error
    stem = Path(annotation.video).stem
    if args.video is not None and args.video.stem != stem:
        raise SystemExit(
            f"the annotation belongs to {annotation.video}, not to {args.video.name}"
        )
    if (
        args.video is None
        and args.players_csv.name == "players.csv"
        and args.players_csv.parent.name != stem
    ):
        raise SystemExit(
            f"the tracks live under {args.players_csv.parent.name} but the annotation "
            f"belongs to {annotation.video}; pass --video to decide"
        )
    video_ref = args.video if args.video is not None else Path(annotation.video)

    try:
        rows = list(load_players_csv(args.players_csv))
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot read the tracks: {error}") from error

    try:
        shots = scan_shots(video_ref, SCAN_STEP_S, args.cache_dir)
    except (OSError, ValueError) as error:
        raise SystemExit(
            f"cannot reach the static shots of {video_ref} through {args.cache_dir} "
            f"(pass --video so the scan can run): {error}"
        ) from error

    spans: list[tuple[float, float]] = []
    for shot in shots:
        cal = cached_shot_calibration(video_ref, shot, args.cache_dir)
        if cal.confidence == "high":
            spans.append((float(shot.start_s), float(shot.end_s)))
        else:
            print(
                f"warning: shot {shot.start_s:.1f}..{shot.end_s:.1f} s has "
                f"confidence={cal.confidence}: outside the measured region"
            )

    cal_by_t: dict[float, Calibration | None] = {}

    def calibration(t_s: float) -> Calibration | None:
        if t_s not in cal_by_t:
            try:
                cal_by_t[t_s] = calibration_at(video_ref, t_s, cache_dir=args.cache_dir)
            except (OSError, ValueError) as error:
                print(f"warning: no usable calibration at {t_s:.3f} s: {error}")
                cal_by_t[t_s] = None
        return cal_by_t[t_s]

    def contact_to_m(t_s: float, contact_px: tuple[float, float]) -> tuple[float, float] | None:
        cal = calibration(t_s)
        if cal is None or cal.confidence != "high":
            return None
        metres = to_court_meters(cal, np.asarray(contact_px, dtype=float))
        if not np.isfinite(metres).all():
            return None
        return float(metres[0]), float(metres[1])

    merged = merge_measured_spans(spans)
    skipped: list[list] = []
    for sample in sorted(annotation.samples, key=lambda s: s.t_s):
        t_s = sample.t_s
        if not any(start - _TOLERANCE <= t_s <= end + _TOLERANCE for start, end in merged):
            skipped.append([t_s, "outside the measured region (high-confidence shots)"])
        elif calibration(t_s) is None:
            skipped.append([t_s, "no high-confidence static-shot calibration"])

    report: S3EvaluationReport = evaluate_tracking(
        annotation,
        rows,
        run=video_ref.stem,
        measured_spans_s=spans,
        contact_to_m=contact_to_m,
    )

    result_dir = args.out_dir / video_ref.stem
    result_dir.mkdir(parents=True, exist_ok=True)
    metrics = dataclasses.asdict(report)
    metrics["measured_span_s"] = measured_span_total_s(merged)
    metrics["skipped_times"] = skipped
    metrics["label_to_team"] = majority_team_by_label(annotation)
    (result_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if args.video is None:
        print("no --video: skipping the overlay PNGs (metrics only)")
    else:
        for sample in sorted(annotation.samples, key=lambda s: s.t_s):
            cal = calibration(sample.t_s)
            if cal is None:
                continue
            _draw_overlay(
                args.video,
                sample.t_s,
                cal,
                rows,
                result_dir / f"{video_ref.stem}_t{sample.t_s:.1f}.png",
            )

    verdicts = (
        report.id_switch_rate_per_10min,
        report.team_accuracy,
        report.coverage,
        report.reacquisition_rate,
    )
    print(
        f"{report.video} [{report.run}] switch={verdicts[0].value:.3f}/10min "
        f"team={verdicts[1].value:.3f} coverage={verdicts[2].value:.3f} "
        f"reacquisition={verdicts[3].value:.3f} "
        f"span={metrics['measured_span_s']:.1f}s skipped={len(skipped)} -> "
        f"{'PASS' if report.passes else 'FAIL'}"
    )
    for detail in report.switch_details:
        if detail["kind"] == "mark_check" and not detail["detected"]:
            print(f"note: switch mark at {detail['t_s']} s not confirmed by the automatic count")
    return 0 if report.passes else 1


if __name__ == "__main__":
    raise SystemExit(main())
