#!/usr/bin/env python3
"""Measure S1 court calibration on a video and record the evidence."""

import argparse
import json
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.court.annotation import load_annotation
from tennis_analytics.court.calibration import (
    Calibration,
    calibrate,
    calibrate_shot,
    calibrate_video,
    save_calibration,
    temporal_consensus_mask,
)
from tennis_analytics.court.evaluation import (
    MIN_SUCCESS_RATE,
    acceptance_verdict,
    corner_drift_median_px,
    evaluate_calibration,
    high_confidence_rate,
    per_marking_median_distance_px,
    video_calibration_summary,
)
from tennis_analytics.court.lines import court_line_mask
from tennis_analytics.io.video import frame_at, probe
from tennis_analytics.video.shots import detect_static_shots
from tennis_analytics.viz.overlay import draw_court_overlay

SHOT_SAMPLES = 10
"""Frames pooled per shot by ``calibrate_shot``; the design fixes ten."""


def _fmt(value: float | None, spec: str, suffix: str = "") -> str:
    """Render a measurement with a float spec, or ``n/a`` when it is unset.

    A failed calibration leaves its measurements unset, and every frame is
    decoded and measured before the report prints a single line: applying a
    float spec to ``None`` there kills the run with a ``TypeError`` and loses
    minutes of measurement. An unset field must print as ``n/a``, not crash.
    """
    return "n/a" if value is None else f"{value:{spec}}{suffix}"


_WORKER_INPUT: tuple[Path, Path] | None = None


def _init_worker(video: Path, out_dir: Path) -> None:
    """Set the worker state once; frames are inherited, never pickled."""
    global _WORKER_INPUT
    _WORKER_INPUT = (video, out_dir)


def _process_frame(item: tuple[int, float]) -> tuple[int, Calibration, np.ndarray]:
    """Seek, decode, mask, calibrate and write one frame's overlay."""
    if _WORKER_INPUT is None:
        raise RuntimeError("worker was not initialised")
    index, timestamp = item
    video, out_dir = _WORKER_INPUT
    frame = frame_at(video, timestamp)
    mask = court_line_mask(frame)
    cal = calibrate(frame, source_frame=index, mask=mask)
    overlay = draw_court_overlay(frame, cal)
    cv2.imwrite(str(out_dir / f"{video.stem}_t{timestamp:07.1f}.png"), overlay)
    return index, cal, mask


def collect_calibrations(
    video: Path,
    step_s: float,
    max_frames: int | None,
    out_dir: Path,
    workers: int | None = None,
) -> tuple[list[float], list[Calibration], list[np.ndarray]]:
    """Sample a video and calibrate each frame in independent worker processes.

    Seeking a 4K video costs seconds, so the sample timestamps are independent
    work items. Each worker opens its own capture and returns only the small
    results; the frames themselves stay in the worker that produced them.
    """
    if step_s <= 0.0:
        raise ValueError("step_s must be positive")
    info = probe(video)
    timestamps: list[float] = []
    timestamp = 0.0
    while timestamp < info.duration_s - 1e-9:
        if max_frames is not None and len(timestamps) >= max_frames:
            break
        timestamps.append(timestamp)
        timestamp += step_s
    out_dir.mkdir(parents=True, exist_ok=True)

    cpus = os.cpu_count() or 1
    if workers is None:
        workers = min(8, cpus)
    workers = max(1, min(workers, cpus, len(timestamps) or 1))
    context = mp.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_init_worker,
        initargs=(video, out_dir),
    ) as pool:
        results = []
        for done, result in enumerate(pool.map(_process_frame, enumerate(timestamps)), start=1):
            results.append(result)
            if done == len(timestamps) or done % 10 == 0:
                print(f"[s1] calibrated {done}/{len(timestamps)} frames", flush=True)
    results.sort(key=lambda item: item[0])
    return timestamps, [item[1] for item in results], [item[2] for item in results]


def run_shot_mode(args: argparse.Namespace) -> None:
    """Calibrate each static shot once and judge the run by its high rate.

    A fixed rig pans, tilts and zooms, so the frame sweep measures one camera
    that is not the same camera twice. A static shot is the unit the pooled
    calibration is valid for, so the shot replaces the frame as denominator:
    each shot gets one ``calibrate_shot`` fit over ``SHOT_SAMPLES`` pooled
    frames, its overlay at the interval's middle timestamp, and only a
    ``high`` verdict counts as a success (B1). A run with no shots found, or
    with the high rate under the acceptance bar, exits 1.
    """
    shots = detect_static_shots(args.video, workers=args.workers)
    info = probe(args.video)
    args.out.mkdir(parents=True, exist_ok=True)

    shot_rows: list[dict] = []
    calibration_rows: list[dict] = []
    highs = 0
    for index, shot in enumerate(shots):
        cal = calibrate_shot(args.video, shot, num_samples=SHOT_SAMPLES)
        timestamp = (shot.start_s + shot.end_s) / 2.0
        frame = frame_at(args.video, timestamp)
        overlay = draw_court_overlay(frame, cal)
        cv2.imwrite(
            str(args.out / f"{args.video.stem}_shot{index:02d}_t{timestamp:07.1f}.png"),
            overlay,
        )
        if cal.confidence == "high":
            highs += 1
        shot_rows.append(
            {
                "index": index,
                "start_s": shot.start_s,
                "end_s": shot.end_s,
                "duration_s": shot.duration_s,
                "stability_score": shot.stability_score,
            }
        )
        calibration_rows.append(
            {"index": index, "timestamp_s": timestamp, **video_calibration_summary(cal)}
        )

    success_rate = highs / len(shots) if shots else 0.0
    payload = {
        "video": str(args.video),
        "fps": info.fps,
        "mode": "shot",
        "shots": shot_rows,
        "shot_calibrations": calibration_rows,
        "success_rate": success_rate,
    }
    summary_path = args.out / f"{args.video.stem}_shots.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"video: {args.video}")
    print("mode: shot")
    print(f"shots: {len(shots)}")
    print(f"success rate (high only): {_fmt(success_rate, '.2f')}")
    for shot_row, cal_row in zip(shot_rows, calibration_rows, strict=True):
        print(
            f"shot {shot_row['index']:02d}: t={cal_row['timestamp_s']:07.1f} s "
            f"duration={_fmt(shot_row['duration_s'], '.1f')} s "
            f"stability={_fmt(shot_row['stability_score'], '.2f')} "
            f"confidence={cal_row['confidence']}"
        )
    print(f"evidence: {summary_path}")

    if not shots:
        print("S1 acceptance: NOT passed (no static shots found)")
        sys.exit(1)
    if success_rate < MIN_SUCCESS_RATE:
        print("S1 acceptance: NOT passed (high-confidence shot rate below threshold)")
        sys.exit(1)
    print("S1 acceptance: passed")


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
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="worker processes (defaults: frame mode min(8, CPUs), shot mode min(16, CPUs))",
    )
    parser.add_argument(
        "--mode",
        choices=["frame", "shot"],
        default="shot",
        help="evaluate per static shot (default) or per sampled frame (legacy sweep)",
    )
    args = parser.parse_args()

    if args.mode == "shot":
        run_shot_mode(args)
        return

    timestamps, cals, masks = collect_calibrations(
        args.video, args.step, args.max_frames, args.out, workers=args.workers
    )
    # evaluate_calibration only reads the timestamps when calibrations are
    # supplied; the decoded frames stayed in the workers that produced them.
    frames: list[tuple[float, np.ndarray | None]] = [
        (timestamp, None) for timestamp in timestamps
    ]

    annotations = []
    if args.annotations is not None:
        annotations = [load_annotation(path) for path in sorted(args.annotations.glob("*.json"))]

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
    info = probe(args.video)
    payload = {"video": str(args.video), "fps": info.fps, **result}
    summary_path = args.out / f"{args.video.stem}.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n")
    calibration_path = args.out / "calibration.json"
    save_calibration(video_cal, calibration_path, video=str(args.video))

    drawn_times: set[float] = set()
    if timestamps and video_cal.confidence != "failed":
        for wanted in args.video_overlay_times:
            index = min(range(len(timestamps)), key=lambda i: abs(timestamps[i] - wanted))
            timestamp = timestamps[index]
            if timestamp in drawn_times:
                continue
            drawn_times.add(timestamp)
            # Only a few frames are needed here; re-reading them in the parent
            # avoids shipping every 4K frame back from the workers.
            frame = frame_at(args.video, timestamp)
            overlay = draw_court_overlay(frame, video_cal)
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
