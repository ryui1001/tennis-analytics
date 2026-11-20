#!/usr/bin/env python3
"""Measure S1 court calibration on a video and record the evidence."""

import argparse
import json
import sys
from pathlib import Path

import cv2

from tennis_analytics.court.annotation import load_annotation
from tennis_analytics.court.calibration import (
    calibrate,
    calibrate_video,
    save_calibration,
    temporal_consensus_mask,
)
from tennis_analytics.court.evaluation import (
    acceptance_verdict,
    corner_drift_median_px,
    evaluate_calibration,
    high_confidence_rate,
    per_marking_median_distance_px,
    video_calibration_summary,
)
from tennis_analytics.court.lines import court_line_mask
from tennis_analytics.io.video import iter_frames, probe
from tennis_analytics.viz.overlay import draw_court_overlay


def _fmt(value: float | None, spec: str, suffix: str = "") -> str:
    """Render a measurement with a float spec, or ``n/a`` when it is unset.

    A failed calibration leaves its measurements unset, and every frame is
    decoded and measured before the report prints a single line: applying a
    float spec to ``None`` there kills the run with a ``TypeError`` and loses
    minutes of measurement. An unset field must print as ``n/a``, not crash.
    """
    return "n/a" if value is None else f"{value:{spec}}{suffix}"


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
    parser.add_argument(
        "--video-overlay-times",
        type=float,
        nargs="+",
        default=[56.0, 60.0, 300.0, 600.0],
        help="timestamps drawn with the video-level calibration (nearest sampled frame each)",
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

    # One mask pass feeds the per-frame calibration, the pooled calibration and
    # the temporal vote: at 4K a frame costs seconds, and each mask is identical
    # in all three uses.
    masks = [court_line_mask(frame) for _, frame in frames]
    cals = [
        calibrate(frame, source_frame=index, mask=masks[index])
        for index, (_, frame) in enumerate(frames)
    ]
    result = evaluate_calibration(
        frames,
        annotations,
        video=args.video.name,
        negatives=args.negative,
        calibrations=cals,
    )
    result["high_confidence_rate"] = high_confidence_rate(cals)
    result["per_frame_corner_drift_median_px"] = corner_drift_median_px(cals)

    # A fixed camera has one answer for the whole video. The pooled calibration
    # is that answer: it drops moving players through temporal consensus and
    # cannot drift frame by frame, so its own corner drift is zero.
    video_cal = calibrate_video(
        [frame for _, frame in frames], source_frames=list(range(len(frames))), masks=masks
    )
    pooled = temporal_consensus_mask(masks)
    # A failed pooled calibration has no court to measure: reprojecting its
    # identity matrix would print hundreds of pixels of nonsense.
    marking_errors = (
        None
        if pooled is None or video_cal.confidence == "failed"
        else per_marking_median_distance_px(video_cal, pooled)
    )
    result["video_calibration"] = video_calibration_summary(
        video_cal, per_marking_median_distance_px=marking_errors
    )

    args.out.mkdir(parents=True, exist_ok=True)
    payload = {"video": str(args.video), "fps": info.fps, **result}
    summary_path = args.out / f"{args.video.stem}.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n")
    calibration_path = args.out / "calibration.json"
    save_calibration(video_cal, calibration_path, video=str(args.video))

    for index, (timestamp, frame) in enumerate(frames):
        overlay = draw_court_overlay(frame, cals[index])
        cv2.imwrite(str(args.out / f"{args.video.stem}_t{timestamp:07.1f}.png"), overlay)

    drawn_times: set[float] = set()
    if frames and video_cal.confidence != "failed":
        for wanted in args.video_overlay_times:
            index = min(range(len(frames)), key=lambda i: abs(frames[i][0] - wanted))
            timestamp = frames[index][0]
            if timestamp in drawn_times:
                continue
            drawn_times.add(timestamp)
            overlay = draw_court_overlay(frames[index][1], video_cal)
            cv2.imwrite(
                str(args.out / f"{args.video.stem}_t{timestamp:07.1f}_video.png"), overlay
            )

    print(f"video: {args.video}")
    print(f"frames: {result['frames']}")
    print(f"success rate: {_fmt(result['success_rate'], '.2f')}")
    median_error = result["median_corner_error_px"]
    print(f"median corner error: {_fmt(median_error, '.1f', ' px')}")
    print(f"false successes on negative frames: {result['false_success_on_negative']}")
    print(f"high confidence rate: {_fmt(result['high_confidence_rate'], '.2f')}")
    drift = result["per_frame_corner_drift_median_px"]
    drift_text = "n/a" if drift is None else " ".join(_fmt(d, ".1f") for d in drift)
    print(f"per-frame corner drift [nearL nearR farR farL] px: {drift_text}")
    summary = result["video_calibration"]
    print(
        f"video calibration: {summary['confidence']} "
        f"support={_fmt(summary['support'], '.2f')} "
        f"k1={_fmt(summary['k1'], '+.4f')} "
        f"reproj={_fmt(summary['reproj_error_px'], '.1f', 'px')} "
        f"inlier_lines={summary['inlier_lines']} "
        f"coverage={_fmt(summary['court_coverage'], '.2f')} "
        f"keypoints visible={summary['visible_keypoints']} "
        f"occluded={summary['occluded_keypoints']} "
        f"out_of_frame={summary['out_of_frame_keypoints']}"
    )
    if marking_errors:
        for name, error in sorted(marking_errors.items()):
            print(f"  marking {name}: {_fmt(error, '.1f', ' px')}")
    print(f"calibration: {calibration_path}")
    print(f"evidence: {summary_path}")

    verdict = acceptance_verdict(result)
    for criterion, state in verdict.items():
        print(f"verdict {criterion}: {state}")
    if any(state != "pass" for state in verdict.values()):
        print("S1 acceptance: NOT passed (fail or unmeasured criteria above)")
        sys.exit(1)
    print("S1 acceptance: passed")


if __name__ == "__main__":
    main()
