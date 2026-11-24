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
so the cache says "no contact" rather than losing the observation. The shots
are pre-resolved from the cache, so the frame iterator steps over grid time
outside a ``high`` shot with a bare grab (or a seek across a long gap) instead
of a decode, and decoding runs ahead in a daemon thread so the GPU never waits
on the next read. A backend that exposes ``detect_batch`` receives the kept
frames in batches of sixteen; a backend without it — or whose ``detect_batch``
refuses the calibrations with ``TypeError`` — is called per frame instead.
Appearance and row building run on one post-processing thread bounded by a
two-slot semaphore, so the GPU works on the next batch while the CPU finishes
the last one, and the single worker keeps the row order deterministic.

Writes ``observations.csv`` and ``export_report.json`` under
``<out>/<video stem>/``.
"""

import argparse
import importlib
import json
import queue
import threading
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.detect.appearance import (
    AppearanceMaskCache,
    extract_appearance,
)
from tennis_analytics.detect.base import (
    PersonObservation,
    get_backend,
    with_court_position,
)
from tennis_analytics.io.video import (
    iter_frames_filtered,
    iter_frames_nvdec_segments,
    probe,
)
from tennis_analytics.pose.shot_calibration import (
    cached_shot_calibration,
    cached_shot_drift,
    corrected_calibration,
    scan_shots,
)
from tennis_analytics.video.drift import DriftSample
from tennis_analytics.video.shots import Shot

CSV_HEADER = (
    "t,det_index,shot,x0,y0,x1,y1,contact_u,contact_v,x_m,y_m,confidence,contact_conf,"
    "height_m,width_m,shirt_h,shirt_s,shirt_v,short_h,short_s,short_v,shoe_h,shoe_s,shoe_v"
)

DEFAULT_BACKEND = "yolo_pose"
DEFAULT_BACKEND_MODULE = "tennis_analytics.detect.yolo_pose"
DEFAULT_TARGET_HZ = 15.0

# Drift grid the pre-resolved tracks are read at; recorded in the report so a
# reader can tell which grid produced the corrected matrices.
DRIFT_STEP_S = 0.3

# Shot scan step the pre-resolved shot list is read at (``detect_static_shots``
# default; the only step that reproduces the shots S1 recorded).
SHOT_SCAN_STEP_S = 0.5

# Frames decoded ahead of inference, and kept frames per ``detect_batch`` call.
PREFETCH_QUEUE_SIZE = 32
BATCH_FRAMES = 16

# Post-processing tasks allowed in flight, so frames awaiting the appearance
# thread cannot pile up faster than the GPU produces them.
POST_INFLIGHT = 2


def _fmt(value: float | None) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    return f"{float(value):.3f}"


def _prefetch_frames(
    source: Iterator[tuple[float, np.ndarray]], *, maxsize: int = PREFETCH_QUEUE_SIZE
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield the same ``(timestamp, frame)`` pairs as ``source``, one step ahead.

    Decoding runs in a daemon thread into a bounded queue, so the next frames
    are already in memory while the GPU works on the current one. An error
    from the source is re-raised to the consumer at its position. Closing the
    generator (or letting it die) sets the stop flag: a producer left blocked
    on a full queue at interpreter shutdown aborts the process.
    """
    box: queue.Queue[object] = queue.Queue(maxsize=maxsize)
    stop = threading.Event()
    end = object()

    def offer(item: object) -> bool:
        """Put ``item`` unless the consumer has gone; False means abandon."""
        while not stop.is_set():
            try:
                box.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def pump() -> None:
        try:
            for item in source:
                if not offer(item):
                    return
        except Exception as error:  # noqa: BLE001 - re-raised in the consumer, its real user
            offer(error)
            return
        finally:
            close = getattr(source, "close", None)
            if callable(close):
                close()
        offer(end)

    thread = threading.Thread(target=pump, daemon=True)
    thread.start()
    try:
        while True:
            item = box.get()
            if item is end:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        # A daemon thread still inside OpenCV decoding when the interpreter
        # finalises aborts the process; wait for it to notice the stop flag.
        thread.join(timeout=5.0)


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
    parser.add_argument(
        "--decoder",
        choices=("auto", "opencv", "nvdec"),
        default="opencv",
        help="frame decoder: opencv (default), nvdec via ffmpeg (falls back "
        "to opencv when ffmpeg or CUDA is absent), or auto",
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

    # Pre-resolve the shots once: a grid time is kept iff it lies inside a
    # high-confidence static shot, so the frame loop never re-reads the shot
    # scan or a calibration JSON, and the filtered iterator can step over
    # rejected time with a bare grab (or a seek across a long gap) instead
    # of a decode.
    high_shots: list[tuple[Shot, Calibration, list[DriftSample]]] = []
    for shot in scan_shots(video, SHOT_SCAN_STEP_S, args.cache_dir):
        base_cal = cached_shot_calibration(video, shot, args.cache_dir)
        if base_cal.confidence != "high":
            continue
        track = cached_shot_drift(
            video, shot, args.cache_dir, cal=base_cal, step_s=DRIFT_STEP_S
        )
        high_shots.append((shot, base_cal, track))

    def keep_time(timestamp: float) -> bool:
        return any(shot.start_s <= timestamp <= shot.end_s for shot, _, _ in high_shots)

    def resolve(timestamp: float) -> tuple[Shot, Calibration] | None:
        """The shot containing ``timestamp`` and its drift-corrected matrix."""
        for shot, base_cal, track in high_shots:
            if shot.start_s <= timestamp <= shot.end_s:
                return shot, corrected_calibration(base_cal, track, timestamp)
        return None

    mask_cache = AppearanceMaskCache()

    def measure_frame(
        timestamp: float,
        frame: np.ndarray,
        cal: Calibration,
        shot: Shot,
        raw_observations: list[PersonObservation],
    ) -> None:
        """Append one kept frame's detection rows, in ``det_index`` order."""
        nonlocal detections, no_contact
        observations = [with_court_position(obs, cal) for obs in raw_observations]
        context = (
            mask_cache.prepare(
                frame, cal, shot_start_s=shot.start_s, timestamp=timestamp
            )
            if observations
            else None
        )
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

    # One post-processing worker keeps the row order deterministic; the
    # bounded semaphore stops the GPU running further than POST_INFLIGHT
    # batches ahead of the appearance pass.
    executor = ThreadPoolExecutor(max_workers=1)
    inflight = threading.BoundedSemaphore(POST_INFLIGHT)
    futures: list[Future] = []

    def submit_post(
        timestamp: float,
        frame: np.ndarray,
        cal: Calibration,
        shot: Shot,
        observations: list[PersonObservation],
    ) -> None:
        """Queue one frame's appearance pass; block while two are already in."""
        inflight.acquire()

        def run() -> None:
            try:
                measure_frame(timestamp, frame, cal, shot, observations)
            finally:
                inflight.release()

        futures.append(executor.submit(run))

    batched = hasattr(backend, "detect_batch")
    pending: list[tuple[float, np.ndarray, Calibration, Shot]] = []

    def flush_batch() -> None:
        """Run the kept frames collected so far through ``detect_batch``."""
        nonlocal batched
        if not pending:
            return
        batch_frames = [item[1] for item in pending]
        batch_cals = [item[2] for item in pending]
        try:
            rows_per_frame = backend.detect_batch(batch_frames, batch_cals)
        except TypeError:
            # A mock or legacy ``detect_batch(frames)`` cannot take the cals
            # argument: fall back to per-frame detect for the rest of the run.
            batched = False
            rows_per_frame = None
        if rows_per_frame is not None:
            for (timestamp, frame, cal, shot), frame_observations in zip(
                pending, rows_per_frame, strict=True
            ):
                submit_post(timestamp, frame, cal, shot, frame_observations)
        else:
            for timestamp, frame, cal, shot in pending:
                submit_post(
                    timestamp, frame, cal, shot, backend.detect(frame)
                )
        pending.clear()

    grid_step_s = stride / info.fps
    if args.decoder == "opencv":
        grid_frames: Iterator[tuple[float, np.ndarray | None]] = iter_frames_filtered(
            video,
            start_s=0.0,
            stop_s=info.duration_s,
            step_s=grid_step_s,
            keep_time=keep_time,
        )
    else:  # nvdec and auto both try the hardware path, which falls back cleanly
        grid_frames = iter_frames_nvdec_segments(
            video,
            start_s=0.0,
            stop_s=info.duration_s,
            step_s=grid_step_s,
            keep_time=keep_time,
        )
    frames = _prefetch_frames(grid_frames)
    try:
        for timestamp, frame in frames:
            if args.limit_frames and frames_scanned >= args.limit_frames:
                break
            frames_scanned += 1
            if frame is None:  # grid time outside every high shot
                skipped += 1
                continue
            resolved = resolve(timestamp)
            if resolved is None:  # unreachable: keep_time gates on high shots
                skipped += 1
                continue
            shot, cal = resolved
            frames_kept += 1
            if batched:
                pending.append((timestamp, frame, cal, shot))
                if len(pending) >= BATCH_FRAMES:
                    flush_batch()
            else:
                submit_post(
                    timestamp, frame, cal, shot, backend.detect(frame)
                )
    finally:
        frames.close()
    flush_batch()
    executor.shutdown(wait=True)
    for future in futures:
        future.result()  # re-raise a post-processing failure at its position

    (result_dir / "observations.csv").write_text(
        "\n".join([CSV_HEADER, *rows]) + "\n", encoding="utf-8"
    )
    report = {
        "video": video.name,
        "fps": info.fps,
        "stride": stride,
        "target_hz": args.target_hz,
        "decoder": args.decoder,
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
