#!/usr/bin/env python3
"""Export the S3 observation cache: thinned detections with appearance features.

The tracker (``src/tennis_analytics/track/``) never opens a video; this is the
S2-side exporter that reads one and writes what it may read instead. Only
frames inside ``high``-confidence static shots are measured: the frame time is
resolved through the drift-corrected ``calibration_for_time``, and a frame the
calibration refuses (no shot, or ``low`` confidence) is counted and skipped —
never measured with a borrowed matrix. Frames are thinned to ``--target-hz``
(default 15 Hz) with ``stride = max(1, round(fps / target_hz))`` so a 60 fps
original and its 30 fps derivation land on the same time mesh; every window,
threshold and thinning rule here is defined in seconds, never frame counts.

Per kept detection one CSV row: the S2 ``detections.csv`` columns through
``contact_conf``, the shot start second, then the court-projected physique and
the three HSV band medians from ``extract_appearance``. An observation without
a ground-contact pixel keeps its row with empty ``contact_u/v`` and ``x_m/y_m``
so the cache says "no contact" rather than losing the observation. Batch
inference is the backend's own business (the yolo_pose pose stage already
batches its crops); no second batching mechanism is added here.

Writes ``observations.csv`` and ``export_report.json`` under
``<out>/<video stem>/``.
"""

import argparse
import importlib
import json
from pathlib import Path

from tennis_analytics.detect.appearance import (
    extract_appearance,
    prepare_appearance_context,
)
from tennis_analytics.detect.base import get_backend, with_court_position
from tennis_analytics.io.video import iter_frames_window, probe
from tennis_analytics.pose.shot_calibration import calibration_for_time, shot_at

CSV_HEADER = (
    "t,det_index,shot,x0,y0,x1,y1,contact_u,contact_v,x_m,y_m,confidence,contact_conf,"
    "height_m,width_m,shirt_h,shirt_s,shirt_v,short_h,short_s,short_v,shoe_h,shoe_s,shoe_v"
)

DEFAULT_BACKEND = "yolo_pose"
DEFAULT_BACKEND_MODULE = "tennis_analytics.detect.yolo_pose"
DEFAULT_TARGET_HZ = 15.0

# Drift grid passed to ``calibration_for_time``; recorded in the report so a
# reader can tell which grid produced the corrected matrices.
DRIFT_STEP_S = 0.3


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.3f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        help=f"registered backend name (default: {DEFAULT_BACKEND})",
    )
    parser.add_argument(
        "--backend-module",
        action="append",
        default=[],
        help="module to import for its register_backend side effect, repeatable "
        f"(default: {DEFAULT_BACKEND_MODULE})",
    )
    parser.add_argument("--out", type=Path, default=Path("results/s3/observations"))
    parser.add_argument("--cache-dir", type=Path, default=Path("results/s2/shot_calibration"))
    parser.add_argument(
        "--target-hz",
        "--target-fps",
        dest="target_hz",
        type=float,
        default=DEFAULT_TARGET_HZ,
        help="thinning target in hertz; stride = max(1, round(fps / target)) "
        f"(default: {DEFAULT_TARGET_HZ})",
    )
    parser.add_argument(
        "--limit-frames",
        type=int,
        default=0,
        help="stop after this many thinned grid frames, 0 = no limit (dry runs and tests)",
    )
    args = parser.parse_args(argv)

    if args.target_hz <= 0.0:
        raise SystemExit("--target-hz must be positive")
    if args.limit_frames < 0:
        raise SystemExit("--limit-frames must not be negative")

    for module_name in args.backend_module or [DEFAULT_BACKEND_MODULE]:
        importlib.import_module(module_name)
    try:
        backend = get_backend(args.backend)
    except KeyError as error:
        raise SystemExit(str(error)) from error

    video = args.video
    try:
        info = probe(video)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
    stride = max(1, round(info.fps / args.target_hz))

    result_dir = args.out / video.stem
    result_dir.mkdir(parents=True, exist_ok=True)

    rows: list[str] = []
    frames_scanned = frames_kept = detections = no_contact = skipped = 0
    appearance_none = {"height_m": 0, "width_m": 0, "shirt": 0, "short": 0, "shoe": 0}
    for timestamp, frame in iter_frames_window(
        video, start_s=0.0, stop_s=info.duration_s, step_s=stride / info.fps
    ):
        if args.limit_frames and frames_scanned >= args.limit_frames:
            break
        frames_scanned += 1
        cal = calibration_for_time(
            video, timestamp, cache_dir=args.cache_dir, use_drift=True, step_s=DRIFT_STEP_S
        )
        if cal is None or cal.confidence != "high":
            skipped += 1
            continue
        shot = shot_at(video, timestamp, cache_dir=args.cache_dir)
        if shot is None:  # unreachable: a calibration implies its shot
            skipped += 1
            continue
        frames_kept += 1
        observations = [with_court_position(obs, cal) for obs in backend.detect(frame)]
        context = prepare_appearance_context(frame, cal) if observations else None
        for det_index, obs in enumerate(observations):
            detections += 1
            if obs.contact_px is None:
                no_contact += 1
            features = extract_appearance(frame, obs, cal, context=context)
            if features.height_m is None:
                appearance_none["height_m"] += 1
            if features.width_m is None:
                appearance_none["width_m"] += 1
            if features.shirt_hsv is None:
                appearance_none["shirt"] += 1
            if features.short_hsv is None:
                appearance_none["short"] += 1
            if features.shoe_hsv is None:
                appearance_none["shoe"] += 1
            contact_u, contact_v = obs.contact_px if obs.contact_px else (None, None)
            x_m, y_m = obs.contact_m if obs.contact_m else (None, None)
            rows.append(
                ",".join(
                    _fmt(value)
                    for value in (
                        timestamp,
                        det_index,
                        shot.start_s,
                        *obs.bbox_px,
                        contact_u,
                        contact_v,
                        x_m,
                        y_m,
                        obs.confidence,
                        obs.contact_conf,
                        features.height_m,
                        features.width_m,
                        *(features.shirt_hsv or (None, None, None)),
                        *(features.short_hsv or (None, None, None)),
                        *(features.shoe_hsv or (None, None, None)),
                    )
                )
            )

    (result_dir / "observations.csv").write_text(
        "\n".join([CSV_HEADER, *rows]) + "\n", encoding="utf-8"
    )
    report = {
        "video": video.name,
        "fps": info.fps,
        "stride": stride,
        "target_hz": args.target_hz,
        "drift": {"enabled": True, "step_s": DRIFT_STEP_S},
        "frames_scanned": frames_scanned,
        "frames_kept": frames_kept,
        "detections": detections,
        "no_contact": no_contact,
        "skipped_outside_high_shot": skipped,
        "appearance_none": appearance_none,
        "backend_stats": backend.stats(),
    }
    (result_dir / "export_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"{video.name} [{round(info.fps)}fps stride {stride}]: {frames_kept}/{frames_scanned} "
        f"grid frames kept, {detections} detections, {no_contact} without contact, "
        f"{skipped} skipped outside high shots -> {result_dir / 'observations.csv'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
