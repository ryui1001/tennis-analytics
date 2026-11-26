#!/usr/bin/env python3
"""Export the S3 observation cache: thinned detections with appearance features.

The tracker (``src/tennis_analytics/track/``) never opens a video; this is the
S2-side exporter that reads one and writes what it may read instead. Frames
are thinned to ``--target-hz`` (default 15 Hz) with
``stride = max(1, round(fps / target_hz))`` so a 60 fps original and its
30 fps derivation land on the same time mesh; every window, threshold and
thinning rule here is defined in seconds, never frame counts.

Which calibration answers a grid time is the ``--court-mode`` choice:

``legacy``
    Only frames inside ``high``-confidence static shots are measured: the
    frame time is resolved through the drift-corrected
    ``calibration_for_time``, and a frame the calibration refuses (no shot,
    or ``low`` confidence) is counted and skipped — never measured with a
    borrowed matrix. The shots are pre-resolved from the cache, so the frame
    iterator steps over grid time outside a ``high`` shot with a bare grab
    (or a seek across a long gap) instead of a decode.
``track_v2``
    The continuous S1 v2 court track (``*_court_track_v2.npz``) answers every
    grid time through ``CourtTrack.calibration_at``; grid times the track
    calls ``absent`` are counted in ``skipped_outside_visible`` and skipped.
``one_pass``
    Stage 1 (segment discovery + rig refinement) runs at 1 Hz, then the
    segment is decoded exactly once at the thinned rate: every frame feeds
    both the detector and the streaming corridor tracker, the detected
    player boxes reach the tracker as ``exclude_bboxes`` so a white kit
    never poses as a line, and the finished track is saved as the v2 cache.
``auto`` (default)
    The cached v2 track when one exists, otherwise ``one_pass``; a video
    whose Stage 1 finds no refined court segment falls back to ``legacy``.

Per kept detection one CSV row: the S2 ``detections.csv`` columns through
``contact_conf``, the shot (or segment) start second, then the court-projected
physique and the three HSV band medians from ``extract_appearance``. An
observation without a ground-contact pixel keeps its row with empty
``contact_u/v`` and ``x_m/y_m`` so the cache says "no contact" rather than
losing the observation. On the v2 paths ``height_m`` is the 3D stature from
``estimate_stature_3d_m`` through the per-frame pose, not the flat-homography
scale; a stature the geometry refuses stays empty.

Decoding runs ahead in a daemon thread so the GPU never waits on the next
read. A backend that exposes ``detect_batch`` receives the kept frames in
batches of sixteen; a backend without it — or whose ``detect_batch`` refuses
the calibrations with ``TypeError`` — is called per frame instead. Appearance
and row building run on one post-processing thread bounded by a two-slot
semaphore, so the GPU works on the next batch while the CPU finishes the last
one, and the single worker keeps the row order deterministic.

Writes ``observations.csv`` and ``export_report.json`` under
``<out>/<video stem>/``.
"""

import argparse
import importlib
import json
import queue
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.court.bundle import discover_rig_segments, refine_segment_rig
from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.initializers import build_initializer
from tennis_analytics.court.project import estimate_stature_3d_m
from tennis_analytics.court.rig import FrameCameraPose, SegmentRig, pose_to_calibration
from tennis_analytics.court.track_io import (
    CourtTrack,
    TrackSegment,
    court_track_cache_path,
    save_court_track,
)
from tennis_analytics.court.trajectory import track_segment_rotations_streaming
from tennis_analytics.detect.appearance import (
    AppearanceFeatures,
    AppearanceMaskCache,
    extract_appearance,
)
from tennis_analytics.detect.base import (
    PersonObservation,
    get_backend,
    with_court_position,
)
from tennis_analytics.io.video import (
    VideoInfo,
    iter_frames_filtered,
    iter_frames_nvdec_segments,
    iter_frames_window,
    probe,
)
from tennis_analytics.pose.shot_calibration import (
    cached_shot_calibration,
    cached_shot_drift,
    corrected_calibration,
    ensure_court_track,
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

# Anchor sampling step for the one-pass rig refinement: the corridor bundle
# needs only a handful of well-spread frames, and 1 Hz is what S1 records at.
# A long segment widens the step so the pool never exceeds ANCHOR_MAX_FRAMES:
# loading a 10-minute 4K segment at 1 Hz is tens of gigabytes for a refinement
# that reads at most ~48 of them (the same cap ``ensure_court_track`` uses).
ANCHOR_STEP_S = 1.0
ANCHOR_MAX_FRAMES = 48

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


class _Counters:
    """Run tallies; every path fills the same fields so the report is uniform."""

    def __init__(self) -> None:
        self.frames_scanned = 0
        self.frames_kept = 0
        self.detections = 0
        self.no_contact = 0
        self.skipped_outside_high_shot = 0
        self.skipped_outside_visible = 0
        self.appearance_none = {
            "height_m": 0,
            "width_m": 0,
            "shirt": 0,
            "short": 0,
            "shoe": 0,
        }


def _prefetch_frames(
    source: Iterator[tuple[float, np.ndarray | None]], *, maxsize: int = PREFETCH_QUEUE_SIZE
) -> Iterator[tuple[float, np.ndarray | None]]:
    """Yield the same ``(timestamp, frame | None)`` pairs as ``source``, ahead.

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


def _format_row(
    timestamp: float,
    det_index: int,
    shot_start_s: float,
    obs: PersonObservation,
    features: AppearanceFeatures,
    height_m: float | None,
) -> str:
    """One CSV line: detection geometry, court position, physique, HSV bands."""
    contact_u, contact_v = obs.contact_px if obs.contact_px else (None, None)
    x_m, y_m = obs.contact_m if obs.contact_m else (None, None)
    return ",".join(
        _fmt(value)
        for value in (
            timestamp,
            det_index,
            shot_start_s,
            *obs.bbox_px,
            contact_u,
            contact_v,
            x_m,
            y_m,
            obs.confidence,
            obs.contact_conf,
            height_m,
            features.width_m,
            *(features.shirt_hsv or (None, None, None)),
            *(features.short_hsv or (None, None, None)),
            *(features.shoe_hsv or (None, None, None)),
        )
    )


def _stature_m(
    obs: PersonObservation, rig: SegmentRig, pose: FrameCameraPose
) -> float | None:
    """The 3D stature of a projected observation, or None when geometry refuses."""
    if obs.contact_m is None:
        return None
    top_uv = ((obs.bbox_px[0] + obs.bbox_px[2]) / 2.0, obs.bbox_px[1])
    return estimate_stature_3d_m(obs.contact_m, top_uv, rig, pose)


def _grid_pass(
    video: Path,
    args: argparse.Namespace,
    backend: object,
    info: VideoInfo,
    grid_step_s: float,
    keep_time: Callable[[float], bool],
    resolve: Callable[
        [float], tuple[float, Calibration, SegmentRig | None, FrameCameraPose | None] | None
    ],
    counters: _Counters,
    rows: list[str],
    *,
    legacy: bool,
) -> None:
    """Walk the thinned grid once, detect every kept frame, append its rows.

    ``resolve(timestamp)`` answers the frame's shot start, calibration and —
    on the v2 paths — the rig and pose behind it (``None, None`` on the
    legacy path, whose height stays the flat-homography answer). ``legacy``
    decides which skip counter a rejected grid time feeds.
    """
    mask_cache = AppearanceMaskCache()

    def measure_frame(
        timestamp: float,
        frame: np.ndarray,
        shot_start_s: float,
        cal: Calibration,
        rig: SegmentRig | None,
        pose: FrameCameraPose | None,
        raw_observations: list[PersonObservation],
    ) -> None:
        """Append one kept frame's detection rows, in ``det_index`` order."""
        observations = [with_court_position(obs, cal) for obs in raw_observations]
        context = (
            mask_cache.prepare(
                frame, cal, shot_start_s=shot_start_s, timestamp=timestamp
            )
            if observations
            else None
        )
        for det_index, obs in enumerate(observations):
            counters.detections += 1
            if obs.contact_px is None:
                counters.no_contact += 1
            features = extract_appearance(frame, obs, cal, context=context)
            if features.width_m is None:
                counters.appearance_none["width_m"] += 1
            if features.shirt_hsv is None:
                counters.appearance_none["shirt"] += 1
            if features.short_hsv is None:
                counters.appearance_none["short"] += 1
            if features.shoe_hsv is None:
                counters.appearance_none["shoe"] += 1
            height_m = (
                _stature_m(obs, rig, pose) if rig is not None else features.height_m
            )
            if height_m is None:
                counters.appearance_none["height_m"] += 1
            rows.append(
                _format_row(timestamp, det_index, shot_start_s, obs, features, height_m)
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
        shot_start_s: float,
        cal: Calibration,
        rig: SegmentRig | None,
        pose: FrameCameraPose | None,
        observations: list[PersonObservation],
    ) -> None:
        """Queue one frame's appearance pass; block while two are already in."""
        inflight.acquire()

        def run() -> None:
            try:
                measure_frame(
                    timestamp, frame, shot_start_s, cal, rig, pose, observations
                )
            finally:
                inflight.release()

        futures.append(executor.submit(run))

    batched = hasattr(backend, "detect_batch")
    pending: list[
        tuple[float, np.ndarray, float, Calibration, SegmentRig | None, FrameCameraPose | None]
    ] = []

    def flush_batch() -> None:
        """Run the kept frames collected so far through ``detect_batch``."""
        nonlocal batched
        if not pending:
            return
        batch_frames = [item[1] for item in pending]
        batch_cals = [item[3] for item in pending]
        try:
            rows_per_frame = backend.detect_batch(batch_frames, batch_cals)
        except TypeError:
            # A mock or legacy ``detect_batch(frames)`` cannot take the cals
            # argument: fall back to per-frame detect for the rest of the run.
            batched = False
            rows_per_frame = None
        if rows_per_frame is not None:
            for item, frame_observations in zip(pending, rows_per_frame, strict=True):
                timestamp, frame, shot_start_s, cal, rig, pose = item
                submit_post(
                    timestamp, frame, shot_start_s, cal, rig, pose, frame_observations
                )
        else:
            for timestamp, frame, shot_start_s, cal, rig, pose in pending:
                submit_post(
                    timestamp, frame, shot_start_s, cal, rig, pose, backend.detect(frame)
                )
        pending.clear()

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
            if args.limit_frames and counters.frames_scanned >= args.limit_frames:
                break
            counters.frames_scanned += 1
            if frame is None:  # grid time rejected by keep_time
                if legacy:
                    counters.skipped_outside_high_shot += 1
                else:
                    counters.skipped_outside_visible += 1
                continue
            resolved = resolve(timestamp)
            if resolved is None:  # unreachable: keep_time gates on the same spans
                if legacy:
                    counters.skipped_outside_high_shot += 1
                else:
                    counters.skipped_outside_visible += 1
                continue
            shot_start_s, cal, rig, pose = resolved
            counters.frames_kept += 1
            if batched:
                pending.append((timestamp, frame, shot_start_s, cal, rig, pose))
                if len(pending) >= BATCH_FRAMES:
                    flush_batch()
            else:
                submit_post(
                    timestamp, frame, shot_start_s, cal, rig, pose, backend.detect(frame)
                )
    finally:
        frames.close()
    flush_batch()
    executor.shutdown(wait=True)
    for future in futures:
        future.result()  # re-raise a post-processing failure at its position


def _legacy_paths(
    video: Path, args: argparse.Namespace
) -> tuple[Callable[[float], bool], Callable[[float], tuple[float, Calibration, None, None] | None]]:
    """Pre-resolve the high-confidence shots into keep/resolve closures.

    A grid time is kept iff it lies inside a ``high`` static shot, so the
    frame loop never re-reads the shot scan or a calibration JSON, and the
    filtered iterator can step over rejected time with a bare grab instead
    of a decode.
    """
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

    def resolve(timestamp: float) -> tuple[float, Calibration, None, None] | None:
        """The shot containing ``timestamp`` and its drift-corrected matrix."""
        for shot, base_cal, track in high_shots:
            if shot.start_s <= timestamp <= shot.end_s:
                return shot.start_s, corrected_calibration(base_cal, track, timestamp), None, None
        return None

    return keep_time, resolve


def _track_paths(
    track: CourtTrack,
) -> tuple[
    Callable[[float], bool],
    Callable[[float], tuple[float, Calibration, SegmentRig, FrameCameraPose] | None],
]:
    """Keep/resolve closures backed by a continuous v2 court track."""
    intervals = track.visible_intervals()

    def keep_time(timestamp: float) -> bool:
        return any(shot.start_s <= timestamp <= shot.end_s for shot in intervals)

    def resolve(timestamp: float) -> tuple[float, Calibration, SegmentRig, object] | None:
        found = track.pose_at(timestamp)
        if found is None:
            return None
        rig, pose = found
        cal = pose_to_calibration(rig, pose)
        shot_start_s = next(
            (
                shot.start_s
                for shot in intervals
                if shot.start_s <= timestamp <= shot.end_s
            ),
            0.0,
        )
        return shot_start_s, cal, rig, pose

    return keep_time, resolve


def _one_pass_track(
    video: Path,
    args: argparse.Namespace,
    backend: object,
    grid_step_s: float,
    counters: _Counters,
    rows: list[str],
) -> CourtTrack | None:
    """Build the v2 track and the rows in one detection pass per segment.

    Stage 1 (``discover_rig_segments`` + ``refine_segment_rig``) samples the
    video at 1 Hz, widened on a long segment so at most ``ANCHOR_MAX_FRAMES``
    anchors are ever held in RAM; with ``collect_frames=True`` Stage 1 hands
    those thinned frames and their lock poses over directly, so no second
    decode is needed. Then each refined segment is decoded exactly once at the
    thinned rate — through the decoder ``--decoder`` selects — and every frame
    feeds both the detector and the streaming corridor tracker: the detected
    player boxes reach the tracker as ``exclude_bboxes`` so a white kit riding
    a line never poses as it, and the tracker may ask ``relock_fn`` for a
    fresh pose when its odometry loses the court. The tracker's frames are
    measured on one bounded post-processing thread and dropped on the spot, so
    the pass holds only the small buffered observations; once the stream's
    poses are solved, the buffer is projected through them and the track is
    returned for the v2 cache.

    Returns None when the video holds no refined court segment — the honest
    signal for the caller to fall back to the legacy shot pipeline.
    """
    initializer = build_initializer("auto")
    try:
        segments = discover_rig_segments(video, initializer, collect_frames=True)
    except TypeError:  # a Stage 1 that predates collect_frames
        segments = discover_rig_segments(video, initializer)
    segments = [s for s in segments if s.rig_init is not None]
    if not segments:
        return None

    built: list[TrackSegment] = []
    for segment in segments:
        rig_init, pose_init = segment.rig_init
        if segment.retained_frames:
            anchor_frames = list(segment.retained_frames)
        else:
            span_s = segment.end_s - segment.start_s
            anchor_step_s = max(ANCHOR_STEP_S, span_s / ANCHOR_MAX_FRAMES)
            anchor_frames = list(
                iter_frames_window(
                    video,
                    start_s=segment.start_s,
                    stop_s=segment.end_s,
                    step_s=anchor_step_s,
                )
            )
        try:
            rig, anchors = refine_segment_rig(
                anchor_frames, rig_init, pose_init, init_poses=segment.anchor_inits
            )
        except TypeError:  # a refine that predates init_poses
            rig, anchors = refine_segment_rig(anchor_frames, rig_init, pose_init)
        if not anchors:
            continue

        buffered: list[tuple[float, int, PersonObservation, AppearanceFeatures]] = []
        mask_cache = AppearanceMaskCache()

        def stream(
            segment=segment,
            rig=rig,
            anchors=anchors,
            buffered=buffered,
            mask_cache=mask_cache,
        ) -> Iterator[tuple[float, np.ndarray, list[tuple[float, float, float, float]]]]:
            """Decode the segment once, detecting in batches and measuring behind."""
            if args.decoder == "opencv":
                grid_frames: Iterator[tuple[float, np.ndarray | None]] = iter_frames_filtered(
                    video,
                    start_s=segment.start_s,
                    stop_s=segment.end_s,
                    step_s=grid_step_s,
                    keep_time=lambda timestamp: True,
                )
            else:  # nvdec and auto both try the hardware path, which falls back cleanly
                grid_frames = iter_frames_nvdec_segments(
                    video,
                    start_s=segment.start_s,
                    stop_s=segment.end_s,
                    step_s=grid_step_s,
                    keep_time=lambda timestamp: True,
                )
            frames = _prefetch_frames(grid_frames)

            # One post-processing worker keeps the buffered rows in frame
            # order; the bounded semaphore keeps at most POST_INFLIGHT frames'
            # pixels alive beyond the detector while the tracker consumes the
            # stream.
            executor = ThreadPoolExecutor(max_workers=1)
            inflight = threading.BoundedSemaphore(POST_INFLIGHT)
            futures: list[Future] = []

            def _nearest_cal(timestamp: float) -> Calibration:
                anchor_pose = min(anchors, key=lambda p: abs(float(p.t_s) - timestamp))
                return pose_to_calibration(rig, anchor_pose)

            def submit_post(
                timestamp: float,
                frame: np.ndarray,
                observations: list[PersonObservation],
                cal: Calibration | None = None,
            ) -> None:
                """Queue one frame's appearance pass; block while two are already in."""
                inflight.acquire()
                frame_cal = _nearest_cal(timestamp) if cal is None else cal

                def run() -> None:
                    try:
                        # Appearance only needs a nearby calibration: the
                        # nearest anchor's, while the final poses are still
                        # being solved.
                        context = (
                            mask_cache.prepare(
                                frame, frame_cal, shot_start_s=segment.start_s, timestamp=timestamp
                            )
                            if observations
                            else None
                        )
                        for det_index, obs in enumerate(observations):
                            features = extract_appearance(
                                frame, obs, frame_cal, context=context
                            )
                            buffered.append((timestamp, det_index, obs, features))
                    finally:
                        inflight.release()

                futures.append(executor.submit(run))

            batched = hasattr(backend, "detect_batch")
            pending: list[tuple[float, np.ndarray]] = []

            def flush_batch() -> Iterator[
                tuple[float, np.ndarray, list[tuple[float, float, float, float]]]
            ]:
                """Detect the frames held so far and hand them to the tracker."""
                nonlocal batched
                if not pending:
                    return
                batch_frames = [frame for _, frame in pending]
                batch_cals = [_nearest_cal(timestamp) for timestamp, _ in pending]
                try:
                    rows_per_frame = backend.detect_batch(batch_frames, batch_cals)
                except TypeError:
                    # A mock or legacy ``detect_batch(frames)`` cannot take the
                    # cals argument: per-frame detect for the rest of the run.
                    batched = False
                    rows_per_frame = None
                if rows_per_frame is None:
                    rows_per_frame = [backend.detect(frame) for frame in batch_frames]
                for (timestamp, frame), cal, observations in zip(
                    pending, batch_cals, rows_per_frame, strict=True
                ):
                    submit_post(timestamp, frame, observations, cal=cal)
                    # The corridor tracker works in grey: hand it the third-
                    # sized array and keep the BGR frame only until measuring.
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                    yield timestamp, gray, [obs.bbox_px for obs in observations]
                pending.clear()

            try:
                for timestamp, frame in frames:
                    if args.limit_frames and counters.frames_scanned >= args.limit_frames:
                        break
                    counters.frames_scanned += 1
                    if frame is None:  # grid time the nvdec path rejected
                        continue
                    counters.frames_kept += 1
                    if batched:
                        pending.append((timestamp, frame))
                        if len(pending) >= BATCH_FRAMES:
                            yield from flush_batch()
                    else:
                        observations = backend.detect(frame)
                        submit_post(timestamp, frame, observations)
                        gray = (
                            cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                            if frame.ndim == 3
                            else frame
                        )
                        yield timestamp, gray, [obs.bbox_px for obs in observations]
                yield from flush_batch()
            finally:
                frames.close()
                executor.shutdown(wait=True)
            for future in futures:
                future.result()  # re-raise a measuring failure at its position

        def relock(
            t_s: float, gray: np.ndarray
        ) -> FrameCameraPose | None:
            """Ask the initializer for a fresh pose on a frame the tracker lost."""
            for proposal in initializer.propose([(t_s, gray)]):
                if proposal.rig_init is not None:
                    return proposal.rig_init[1]
            return None

        try:
            poses = track_segment_rotations_streaming(stream(), rig, anchors, relock_fn=relock)
        except TypeError:  # a tracker that predates relock_fn
            buffered.clear()
            poses = track_segment_rotations_streaming(stream(), rig, anchors)
        if not poses:
            continue
        rig = replace(rig, start_s=segment.start_s, end_s=segment.end_s)
        built.append(TrackSegment(rig=rig, poses=tuple(poses)))

        # Project the buffered detections through the solved poses.
        segment_track = CourtTrack(video=video.name, segments=(built[-1],))
        for timestamp, det_index, obs, features in buffered:
            counters.detections += 1
            if obs.contact_px is None:
                counters.no_contact += 1
            found = segment_track.pose_at(timestamp)
            if found is None:
                counters.skipped_outside_visible += 1
                continue
            rig_solved, pose_solved = found
            cal_solved = pose_to_calibration(rig_solved, pose_solved)
            projected = with_court_position(obs, cal_solved)
            height_m = _stature_m(projected, rig_solved, pose_solved)
            if features.width_m is None:
                counters.appearance_none["width_m"] += 1
            if features.shirt_hsv is None:
                counters.appearance_none["shirt"] += 1
            if features.short_hsv is None:
                counters.appearance_none["short"] += 1
            if features.shoe_hsv is None:
                counters.appearance_none["shoe"] += 1
            if height_m is None:
                counters.appearance_none["height_m"] += 1
            rows.append(
                _format_row(
                    timestamp, det_index, segment.start_s, projected, features, height_m
                )
            )

    if not built:
        return None
    return CourtTrack(video=video.name, segments=tuple(built))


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
    parser.add_argument(
        "--court-mode",
        choices=("auto", "track_v2", "one_pass", "legacy"),
        default="auto",
        help="which calibration answers a grid time: auto (default) reads the "
        "cached v2 track, else builds one in a single detection pass, else "
        "falls back to legacy; track_v2 requires the cached track, one_pass "
        "rebuilds it, legacy keeps the static-shot + drift pipeline",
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
    counters = _Counters()
    grid_step_s = stride / info.fps

    mode = args.court_mode
    if mode in ("auto", "track_v2") and court_track_cache_path(video, args.cache_dir).is_file():
        mode = "track_v2"
    if mode == "track_v2":
        track = ensure_court_track(video, args.cache_dir, target_hz=args.target_hz)
        if not track.segments:
            raise SystemExit(
                f"{video.name}: no cached v2 court track to read — run with "
                "--court-mode one_pass (or auto) to build one"
            )
        keep_time, resolve = _track_paths(track)
        _grid_pass(
            video,
            args,
            backend,
            info,
            grid_step_s,
            keep_time,
            resolve,
            counters,
            rows,
            legacy=False,
        )
    elif mode in ("auto", "one_pass"):
        track = _one_pass_track(video, args, backend, grid_step_s, counters, rows)
        if track is not None:
            mode = "one_pass"
            save_court_track(track, court_track_cache_path(video, args.cache_dir))
        elif args.court_mode == "one_pass":
            raise SystemExit(
                f"{video.name}: no court segment refined — run with --court-mode legacy"
            )
        else:
            mode = "legacy"

    if mode == "legacy":
        keep_time, resolve = _legacy_paths(video, args)
        _grid_pass(
            video, args, backend, info, grid_step_s, keep_time, resolve, counters, rows, legacy=True
        )

    (result_dir / "observations.csv").write_text(
        "\n".join([CSV_HEADER, *rows]) + "\n", encoding="utf-8"
    )
    report = {
        "video": video.name,
        "fps": info.fps,
        "stride": stride,
        "target_hz": args.target_hz,
        "decoder": args.decoder,
        "court_mode": mode,
        "drift": {"enabled": mode == "legacy", "step_s": DRIFT_STEP_S},
        "frames_scanned": counters.frames_scanned,
        "frames_kept": counters.frames_kept,
        "detections": counters.detections,
        "no_contact": counters.no_contact,
        "skipped_outside_high_shot": counters.skipped_outside_high_shot,
        "skipped_outside_visible": counters.skipped_outside_visible,
        "appearance_none": counters.appearance_none,
        "backend_stats": backend.stats(),
    }
    (result_dir / "export_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"{video.name} [{round(info.fps)}fps stride {stride} {mode}]: "
        f"{counters.frames_kept}/{counters.frames_scanned} grid frames kept, "
        f"{counters.detections} detections, {counters.no_contact} without contact, "
        f"{counters.skipped_outside_high_shot + counters.skipped_outside_visible} "
        f"skipped outside the measured spans -> {result_dir / 'observations.csv'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
