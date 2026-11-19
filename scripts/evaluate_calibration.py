#!/usr/bin/env python3
"""Measure S1 court calibration on a video and record the evidence."""

import argparse
import json
import sys
from pathlib import Path

import cv2

from tennis_analytics.court.annotation import load_annotation
from tennis_analytics.court.calibration import calibrate
from tennis_analytics.court.evaluation import evaluate_calibration, threshold_failures
from tennis_analytics.io.video import iter_frames, probe
from tennis_analytics.viz.overlay import draw_court_overlay


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=None, help="directory of corner JSON files")
    parser.add_argument("--step", type=float, default=60.0, help="seconds between samples")
    parser.add_argument("--max", type=int, default=20, dest="max_frames")
    parser.add_argument(
        "--negative",
        type=float,
        action="append",
        default=[],
        help="timestamp with no court visible; repeatable",
    )
    parser.add_argument("--out", type=Path, default=Path("results/s1"))
    args = parser.parse_args()

    info = probe(args.video)
    frames = []
    for index, (timestamp, frame) in enumerate(iter_frames(args.video, step_s=args.step)):
        if args.max_frames is not None and index >= args.max_frames:
            break
        frames.append((timestamp, frame))

    annotations = []
    if args.annotations is not None:
        annotations = [load_annotation(path) for path in sorted(args.annotations.glob("*.json"))]

    result = evaluate_calibration(frames, annotations, negatives=args.negative)

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {"video": str(args.video), "fps": info.fps, **result}
    summary_path = args.out / f"{args.video.stem}.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n")

    for index, (timestamp, frame) in enumerate(frames):
        cal = calibrate(frame, source_frame=index)
        overlay = draw_court_overlay(frame, cal)
        cv2.imwrite(str(args.out / f"{args.video.stem}_t{timestamp:07.1f}.png"), overlay)

    print(f"video: {args.video}")
    print(f"frames: {result['frames']}")
    print(f"success rate: {result['success_rate']:.2f}")
    median_error = result["median_corner_error_px"]
    print(f"median corner error: {'n/a' if median_error is None else f'{median_error:.1f} px'}")
    print(f"false successes on negative frames: {result['false_success_on_negative']}")
    print(f"evidence: {summary_path}")

    failures = threshold_failures(result)
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        sys.exit(1)


if __name__ == "__main__":
    main()
