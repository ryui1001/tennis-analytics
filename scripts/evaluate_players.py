#!/usr/bin/env python3
"""Score a person-detection backend against the foot-contact ground truth.

For every annotated frame: find its static shot and the calibration valid at
that time (cached, drift-corrected by default, ``--no-drift`` for the plain
representative matrix), refuse frames whose calibration is not ``high``, run
the backend once per frame, project contacts to court metres, match and
aggregate with ``tennis_analytics.pose.evaluate``, and write ``detections.csv``,
``metrics.json`` and one overlay PNG per measured frame under
``<out>/<video stem>/``. The overlay speaks the established S2 language: each
in-zone player takes the next colour of the shared ``PLAYER_COLOURS``
palette (box and skeleton together); an ankle-keypoint contact adds a yellow
cross and its error in metres, a bbox-bottom fallback instead adds an orange
cross and an ``[FB]``-prefixed error; detections outside the player zone get
a grey box and nothing else; and a magenta ground-truth marker names its
``MISS``. Exit code 1 whenever the acceptance criteria are not met, so the
shell can gate on it.
"""

import argparse
import dataclasses
import importlib
import json
import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.detect.base import (
    ANKLE_KEYS,
    PersonObservation,
    get_backend,
    with_court_position,
)
from tennis_analytics.io.video import frame_at, iter_frames, probe
from tennis_analytics.pose.evaluate import (
    ANKLE_CONF_MIN,
    FrameReport,
    VideoSummary,
    candidate_court_point,
    match_frames,
    passes,
    summarise,
    within_court_zone,
)
from tennis_analytics.pose.feet_annotation import FeetAnnotation, load_feet_annotation
from tennis_analytics.pose.shot_calibration import calibration_for_time
from tennis_analytics.viz.overlay import (
    PLAYER_COLOURS,
    draw_court_overlay,
    draw_pose,
    draw_text,
)

CSV_HEADER = "t,backend,det_index,x0,y0,x1,y1,contact_u,contact_v,x_m,y_m,confidence,contact_conf"

# Drift grid passed to ``calibration_for_time``; recorded in metrics.json so a
# reader can tell which grid produced the corrected matrices.
DRIFT_STEP_S = 0.3

_COLOUR_CONTACT = (0, 255, 255)
"""Yellow: the cross and error of a player whose contact is ankle-keypoint based."""
_COLOUR_FALLBACK = (0, 165, 255)
"""Orange: the cross and ``[FB]`` error of a bbox-bottom fallback contact."""
_COLOUR_C = (150, 150, 150)
"""Detection outside the player zone: box only, no claims."""
_COLOUR_GT = (255, 0, 255)


def _fmt(value: float | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.3f}"


def _obs_state(obs: PersonObservation, cal: Calibration) -> str:
    """Classify one detection as "A" / "B" / "C" with the scorer's own rule."""
    point = candidate_court_point(obs, cal)
    if point is None or not within_court_zone(point):
        return "C"
    if any(obs.key_conf.get(key, 0.0) >= ANKLE_CONF_MIN for key in ANKLE_KEYS):
        return "A"
    return "B"


def _error_lines(
    entries: Sequence[tuple[str, float | None]], *, fallback: bool = False
) -> list[str]:
    """Render the matched players' errors under one detection's box.

    ``X.XXm`` for a single player, ``[FB] X.XXm`` for a bbox-bottom contact,
    and one ``label: ...`` line each when a shared box answers for two.
    """
    lines = []
    named = len(entries) >= 2
    for label, error_m in entries:
        if error_m is None:
            continue
        body = f"[FB] {error_m:.2f}m" if fallback else f"{error_m:.2f}m"
        lines.append(f"{label}: {body}" if named else body)
    return lines


def _draw_overlay(
    frame: np.ndarray,
    cal: Calibration,
    observations: list[PersonObservation],
    ann: FeetAnnotation,
    report: FrameReport,
    out_path: Path,
) -> None:
    """Draw one measured frame in the A/B/C language and write the PNG.

    In-zone players (states A and B) take the next colour of the shared
    ``PLAYER_COLOURS`` palette, cycled in detection order; state B stays
    unmistakable through its orange cross, orange ``[FB]`` error and
    bbox-bottom marker position. The per-player errors come from ``report`` —
    the same ``match_frames`` pass the acceptance summary scores — so the
    numbers under the boxes are the numbers in ``metrics.json``, never a
    second, drifting opinion.
    """
    canvas = draw_court_overlay(frame, cal)
    scale = max(1.0, canvas.shape[1] / 1600.0)
    errors_by_index: dict[int, list[tuple[str, float | None]]] = {}
    for player in report.players:
        if player.obs_index is not None:
            errors_by_index.setdefault(player.obs_index, []).append(
                (player.label, player.error_m)
            )
    palette_slot = 0
    for index, obs in enumerate(observations):
        x0, y0, x1, y1 = (round(float(value)) for value in obs.bbox_px)
        state = _obs_state(obs, cal)
        if state == "C":
            cv2.rectangle(canvas, (x0, y0), (x1, y1), _COLOUR_C, 2, cv2.LINE_AA)
            continue
        colour = PLAYER_COLOURS[palette_slot % len(PLAYER_COLOURS)]
        palette_slot += 1
        cv2.rectangle(canvas, (x0, y0), (x1, y1), colour, 2, cv2.LINE_AA)
        if state == "A":
            draw_pose(canvas, obs, colour)
            marker, marker_colour = obs.contact_px, _COLOUR_CONTACT
        else:
            marker, marker_colour = ((x0 + x1) / 2.0, float(y1)), _COLOUR_FALLBACK
        if marker is not None:
            size = round(10 * scale)
            cv2.drawMarker(
                canvas,
                (round(float(marker[0])), round(float(marker[1]))),
                marker_colour,
                cv2.MARKER_CROSS,
                2 * size,
                max(1, round(scale)),
            )
        lines = _error_lines(errors_by_index.get(index, []), fallback=state == "B")
        for offset, line in enumerate(lines):
            draw_text(
                canvas,
                line,
                (
                    x0,
                    min(canvas.shape[0] - 6, y1 + round(24 * scale) + offset * round(22 * scale)),
                ),
                0.9 * scale,
                marker_colour,
            )
    by_label = {player.label: player for player in report.players}
    for player in ann.players:
        u, v = (round(float(c)) for c in player.contact_px)
        size = round(11 * scale)
        cv2.drawMarker(
            canvas, (u, v), _COLOUR_GT, cv2.MARKER_TILTED_CROSS, 2 * size, max(2, round(2 * scale))
        )
        detected = getattr(by_label.get(player.label), "detected", False)
        note = player.label if detected else f"{player.label}: MISS"
        draw_text(canvas, note, (u + size, max(0, v - size)), 1.0 * scale, _COLOUR_GT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), canvas):
        raise SystemExit(f"could not write the overlay PNG to {out_path}")


def _empty_metrics(video_name: str, run: str) -> dict:
    return dataclasses.asdict(
        VideoSummary(
            video=video_name,
            n_annotated=0,
            n_scored=0,
            detection_rate=0.0,
            error_median_m=None,
            error_p90_m=None,
            ankle_rate=0.0,
            spurious_on_court=0,
            spurious_off_court=0,
            shared_count=0,
            n_errors=0,
            run=run,
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--annotations", type=Path, default=Path("datasets/annotations/feet"))
    parser.add_argument("--backend", required=True, help="registered backend name")
    parser.add_argument(
        "--backend-module", default="", help="module to import for its register_backend side effect"
    )
    parser.add_argument(
        "--annotation-video",
        default="",
        help="video file name the annotations were written against "
        "(pass the 60fps source when evaluating a window-derived 30fps file)",
    )
    parser.add_argument(
        "--time-offset",
        type=float,
        default=0.0,
        help="subtract from annotation frame_time_s to locate frames inside a "
        "window-derived file whose timestamps restart at the window start",
    )
    parser.add_argument("--out", type=Path, default=Path("results/s2/final"))
    parser.add_argument("--cache-dir", type=Path, default=Path("results/s2/shot_calibration"))
    parser.add_argument(
        "--no-drift",
        dest="drift",
        action="store_false",
        help="use the shot's representative matrix instead of the drift-corrected one "
        "(the default applies the in-shot drift correction)",
    )
    parser.add_argument(
        "--timing",
        type=int,
        default=0,
        help="additionally push this many frames through the backend and record speed",
    )
    args = parser.parse_args(argv)

    if args.backend_module:
        importlib.import_module(args.backend_module)
    try:
        backend = get_backend(args.backend)
    except KeyError as error:
        raise SystemExit(str(error)) from error

    video = args.video
    run = f"{round(probe(video).fps)}fps"
    annotation_paths = sorted(args.annotations.glob("*.json"))
    if not annotation_paths:
        raise SystemExit(f"no annotation JSONs under {args.annotations}")
    all_annotations = [load_feet_annotation(path) for path in annotation_paths]
    # One directory holds every video's ground truth; each run evaluates one
    # video and ignores the rest (the acceptance loop passes the same dir).
    # A window-derived 30fps file is evaluated against the source video's
    # annotations via --annotation-video plus --time-offset.
    annotation_video = args.annotation_video or video.name
    annotations = [a for a in all_annotations if a.video == annotation_video]
    if not annotations:
        raise SystemExit(f"no annotations under {args.annotations} belong to {annotation_video}")
    ignored = len(all_annotations) - len(annotations)
    if ignored:
        print(f"ignoring {ignored} annotation(s) that belong to other videos")
    if args.time_offset:
        too_early = [
            a.frame_time_s
            for a in annotations
            if a.frame_time_s - args.time_offset < -1e-9
        ]
        if too_early:
            raise SystemExit(
                f"--time-offset {args.time_offset} s puts annotation times {too_early} "
                f"before the start of {video.name}"
            )

    result_dir = args.out / video.stem
    result_dir.mkdir(parents=True, exist_ok=True)

    skipped: list[dict] = []
    observations_by_t: dict[float, list[PersonObservation]] = {}
    cals_by_t: dict[float, Calibration] = {}
    kept: list[FeetAnnotation] = []
    csv_rows: list[str] = []
    for ann in sorted(annotations, key=lambda a: a.frame_time_s):
        t_s = ann.frame_time_s
        file_t_s = t_s - args.time_offset
        cal = calibration_for_time(
            video, file_t_s, cache_dir=args.cache_dir, use_drift=args.drift, step_s=DRIFT_STEP_S
        )
        if cal is None:
            skipped.append({"t": t_s, "reason": "no static shot"})
            continue
        if cal.confidence != "high":
            skipped.append({"t": t_s, "reason": f"confidence={cal.confidence}"})
            continue
        frame = frame_at(video, file_t_s)
        observations = [with_court_position(obs, cal) for obs in backend.detect(frame)]
        observations_by_t[t_s] = observations
        cals_by_t[t_s] = cal
        kept.append(ann)
        for det_index, obs in enumerate(observations):
            x0, y0, x1, y1 = obs.bbox_px
            contact_u, contact_v = obs.contact_px if obs.contact_px else (None, None)
            x_m, y_m = obs.contact_m if obs.contact_m else (None, None)
            csv_rows.append(
                ",".join(
                    _fmt(value)
                    for value in (
                        t_s,
                        obs.backend,
                        det_index,
                        x0,
                        y0,
                        x1,
                        y1,
                        contact_u,
                        contact_v,
                        x_m,
                        y_m,
                        obs.confidence,
                        obs.contact_conf,
                    )
                )
            )
        # Score this frame once up front: the overlay then shows exactly the
        # matches and errors the run summary will report, not a second guess.
        report = match_frames([ann], {t_s: observations}, {t_s: cal}, run=run)[0]
        _draw_overlay(
            frame, cal, observations, ann, report, result_dir / f"{video.stem}_t{t_s:.1f}.png"
        )

    reports = match_frames(kept, observations_by_t, cals_by_t, run=run) if kept else []
    summaries = summarise(reports)
    if len(summaries) > 1:
        raise SystemExit(
            f"annotations describe {len(summaries)} run/video units for one video; "
            "evaluate one at a time"
        )
    metrics = dataclasses.asdict(summaries[0]) if summaries else _empty_metrics(video.name, run)
    metrics["skipped"] = skipped
    metrics["drift"] = {"enabled": args.drift, "step_s": DRIFT_STEP_S}
    if args.annotation_video or args.time_offset:
        metrics["derived"] = {
            "annotation_video": annotation_video,
            "time_offset_s": args.time_offset,
        }

    (result_dir / "detections.csv").write_text(
        "\n".join([CSV_HEADER, *csv_rows]) + "\n", encoding="utf-8"
    )

    if args.timing > 0:
        latencies_ms: list[float] = []
        for index, (_, frame) in enumerate(iter_frames(video, step_s=1.0)):
            if index >= args.timing:
                break
            started = time.perf_counter()
            backend.detect(frame)
            latencies_ms.append((time.perf_counter() - started) * 1000.0)
        metrics["timing"] = {
            "frames": len(latencies_ms),
            "median_latency_ms": float(np.median(latencies_ms)) if latencies_ms else None,
        }
        metrics["backend_stats"] = backend.stats()

    (result_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if summaries:
        summary = summaries[0]
        print(
            f"{summary.video} [{summary.run}] detection={summary.detection_rate:.3f} "
            f"median={summary.error_median_m} p90={summary.error_p90_m} "
            f"ankle={summary.ankle_rate:.3f} skipped={len(skipped)} -> "
            f"{'PASS' if passes(summary) else 'FAIL'}"
        )
    else:
        print(f"{video.name}: nothing was measured ({len(skipped)} frames skipped) -> FAIL")
    return 0 if summaries and all(passes(summary) for summary in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
