#!/usr/bin/env python3
"""Measure in-shot drift correction against the painted lines.

For one static shot the script walks the drift grid, measures how far the
pooled shot calibration and the drift-corrected calibration each sit from
the frame's white-line mask, and judges the corrected series against the
acceptance thresholds. Everything it measures lands in the evidence JSON;
overlay PNGs at the requested timestamps show what the numbers look like.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.evaluation import per_marking_median_distance_px
from tennis_analytics.court.lines import court_line_mask
from tennis_analytics.io.video import frame_at, iter_frames_window
from tennis_analytics.pose.shot_calibration import (
    cached_shot_calibration,
    cached_shot_drift,
    corrected_calibration,
    drift_track_metadata,
    shot_at,
    shot_drift_path,
)
from tennis_analytics.video.drift import DriftSample
from tennis_analytics.viz.overlay import draw_court_overlay

MAX_CORRECTED_MEDIAN_PX = 1.0
MAX_CORRECTED_MAX_PX = 2.0


def _marking_statistics(cal: Calibration, mask: np.ndarray) -> tuple[float | None, float | None]:
    """One frame's (max, median) over the per-marking median distances.

    The max is the worst line the frame sees; the median across markings
    is what a viewer reads as "the overlay sits on the lines". Both are
    reported so the acceptance definition stays the human partner's call.
    """
    if not mask.any():
        return None, None
    errors = per_marking_median_distance_px(cal, mask)
    if not errors:
        return None, None
    values = list(errors.values())
    return float(max(values)), float(np.median(values))


def _statistics(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "median_px": float(np.median(values)),
        "p95_px": float(np.percentile(values, 95)),
        "max_px": float(max(values)),
    }


def _track_summary(samples: list[DriftSample], image_shape: tuple[int, int]) -> dict:
    """Summarise the track: trusted share and typical anchor displacement."""
    height, width = image_shape
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    displacements = [
        float(
            np.hypot(
                sample.matrix[0, 0] * cx + sample.matrix[0, 1] * cy + sample.matrix[0, 2] - cx,
                sample.matrix[1, 0] * cx + sample.matrix[1, 1] * cy + sample.matrix[1, 2] - cy,
            )
        )
        for sample in samples
        if sample.ok
    ]
    return {
        "n_samples": len(samples),
        "ok_fraction": (sum(1 for s in samples if s.ok) / len(samples)) if samples else 0.0,
        "center_displacement_median_px": (
            float(np.median(displacements)) if displacements else None
        ),
    }


def run(args: argparse.Namespace) -> int:
    cache_dir = args.cache_dir if args.cache_dir is not None else args.out
    args.out.mkdir(parents=True, exist_ok=True)
    evidence_path = (
        args.out / f"{args.video.stem}_shot_{args.shot_start:.1f}_{args.shot_end:.1f}_drift_eval.json"
    )
    payload: dict = {
        "video": str(args.video),
        "shot": [args.shot_start, args.shot_end],
        "thresholds": {
            "max_corrected_median_px": MAX_CORRECTED_MEDIAN_PX,
            "max_corrected_max_px": MAX_CORRECTED_MAX_PX,
        },
        "calibration": None,
        "track": None,
        "per_frame": [],
        "raw": None,
        "corrected": None,
        "raw_median_over_markings": None,
        "corrected_median_over_markings": None,
    }

    def report(passed: bool) -> int:
        evidence_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        raw, corrected = payload["raw"], payload["corrected"]
        print(f"video: {args.video}")
        print(f"shot: {args.shot_start:.1f} .. {args.shot_end:.1f} s")
        if payload["track"] is not None:
            track = payload["track"]
            print(
                f"track: {track['n_samples']} samples ok={track['ok_fraction']:.2f} "
                f"center_displacement_median={track['center_displacement_median_px']}"
            )
        series = (
            ("raw (worst marking)", raw),
            ("corrected (worst marking)", corrected),
            ("raw (median over markings)", payload["raw_median_over_markings"]),
            ("corrected (median over markings)", payload["corrected_median_over_markings"]),
        )
        for name, stats in series:
            if stats is None:
                print(f"{name}: n/a")
            else:
                print(
                    f"{name}: median={stats['median_px']:.2f}px "
                    f"p95={stats['p95_px']:.2f}px max={stats['max_px']:.2f}px"
                )
        print(f"evidence: {evidence_path}")
        print(f"drift acceptance: {'passed' if passed else 'NOT passed'}")
        return 0 if passed else 1

    shot = shot_at(args.video, (args.shot_start + args.shot_end) / 2.0, cache_dir=cache_dir)
    if shot is None:
        print("no static shot contains the interval midpoint")
        return report(False)
    payload["shot"] = [shot.start_s, shot.end_s]

    cal = cached_shot_calibration(args.video, shot, cache_dir)
    payload["calibration"] = {
        "confidence": cal.confidence,
        "support": cal.support,
        "reproj_error_px": cal.reproj_error_px,
    }
    if cal.confidence != "high":
        print(f"shot calibration confidence is {cal.confidence}, need high")
        return report(False)

    samples = cached_shot_drift(args.video, shot, cache_dir, cal=cal, step_s=args.step)
    payload["track"] = _track_summary(samples, cal.image_shape)
    payload["track"].update(drift_track_metadata(shot_drift_path(args.video, shot, cache_dir)))

    raw_values: list[float] = []
    corrected_values: list[float] = []
    raw_marking_values: list[float] = []
    corrected_marking_values: list[float] = []
    for timestamp, frame in iter_frames_window(
        args.video, start_s=shot.start_s, stop_s=shot.end_s, step_s=args.step
    ):
        mask = court_line_mask(frame)
        corrected = corrected_calibration(cal, samples, timestamp)
        raw_worst, raw_across = _marking_statistics(cal, mask)
        corrected_worst, corrected_across = _marking_statistics(corrected, mask)
        payload["per_frame"].append(
            {
                "t": timestamp,
                "raw_max_median_px": raw_worst,
                "corrected_max_median_px": corrected_worst,
                "raw_median_marking_px": raw_across,
                "corrected_median_marking_px": corrected_across,
                "raw_error": None if mask.any() else "empty mask",
            }
        )
        for value, values in (
            (raw_worst, raw_values),
            (corrected_worst, corrected_values),
            (raw_across, raw_marking_values),
            (corrected_across, corrected_marking_values),
        ):
            if value is not None:
                values.append(value)

    payload["raw"] = _statistics(raw_values)
    payload["corrected"] = _statistics(corrected_values)
    payload["raw_median_over_markings"] = _statistics(raw_marking_values)
    payload["corrected_median_over_markings"] = _statistics(corrected_marking_values)

    for timestamp in args.overlay_times:
        if not shot.start_s <= timestamp <= shot.end_s:
            continue
        frame = frame_at(args.video, timestamp)
        corrected = corrected_calibration(cal, samples, timestamp)
        base = args.out / f"{args.video.stem}_t{timestamp:07.1f}"
        cv2.imwrite(str(base.with_name(base.name + "_raw.png")), draw_court_overlay(frame, cal))
        cv2.imwrite(
            str(base.with_name(base.name + "_corrected.png")),
            draw_court_overlay(frame, corrected),
        )

    corrected_stats = payload["corrected"]
    passed = (
        corrected_stats is not None
        and corrected_stats["median_px"] <= MAX_CORRECTED_MEDIAN_PX
        and corrected_stats["max_px"] <= MAX_CORRECTED_MAX_PX
    )
    return report(passed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--shot-start", type=float, required=True)
    parser.add_argument("--shot-end", type=float, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/s2/drift"))
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="cache of shots, shot calibrations and drift tracks (defaults to --out)",
    )
    parser.add_argument("--step", type=float, default=0.3, help="drift grid step in seconds")
    parser.add_argument(
        "--overlay-times",
        type=float,
        nargs="*",
        default=[],
        help="timestamps to write raw/corrected overlay PNG pairs for",
    )
    args = parser.parse_args()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
