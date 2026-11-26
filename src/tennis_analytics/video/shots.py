"""Deprecated by tennis_analytics.court.trajectory (S1 v2).

The static-shot gate dropped any rally where the camera moved at all, so the
continuous rig tracker replaced it; this module is kept only so the existing
tests keep guarding the old behaviour.

Frames are decoded sequentially within a window, sampled every
``sample_interval_s``, and consecutive pairs are
scored with :func:`~tennis_analytics.video.motion.estimate_motion`. The
resulting magnitude series is median-smoothed so handheld jitter stays below
the threshold (safeguard 1), runs of calm intervals are grouped and runs
separated by a brief negligible gap are merged (safeguard 2), candidates
shorter than ``min_duration_s`` are dropped (safeguard 3) and at most
``max_shots`` survive, keeping the longest and most stable (safeguard 4).
Intervals whose motion cannot be trusted (``ValueError`` from the estimator,
e.g. a hard cut) act as non-stationary breaks; the detector never guesses.
"""

import math
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.io.video import iter_frames_window, probe
from tennis_analytics.video.motion import estimate_motion, motion_magnitude

SMOOTH_WINDOW = 3
"""Median-filter length in samples; absorbs isolated hand-shake spikes."""

MERGE_GAP_SAMPLES = 4
"""Gaps up to this many samples between calm runs are negligible."""

MIN_PAIRS_PER_WINDOW = 30
"""Smallest window, in sampled pairs, that is worth its own worker process."""

DEFAULT_MOTION_THRESHOLD = 4.0
"""Threshold for Full HD and below; also the sentinel for "caller left it default"."""

UHD_MOTION_THRESHOLD = 20.0
"""Threshold applied above 1080p when the caller left the default.

Motion magnitude is measured in pixels, so the same handheld shake and the
same moving players produce proportionally larger values the more pixels a
frame has: ``sample2`` at 2160p carries rally intervals around 10-15 that
4.0 shreds into fragments, while the camera-still intervals stay well under
20.0. A threshold passed explicitly is never rescaled (one exactly equal to
the default is indistinguishable from leaving it).
"""

DEFAULT_HARD_CUT_THRESHOLD = 50.0
"""Motion magnitude above which an interval is a camera pan/cut, not a wobble."""



@dataclass(frozen=True)
class Shot:
    """A time range in which the camera held still."""

    start_s: float
    end_s: float
    duration_s: float
    stability_score: float


def _median_smooth(values: list[float], window: int) -> list[float]:
    """Apply a median filter, padding the edges with the boundary values."""
    if len(values) < window:
        return list(values)
    half = window // 2
    padded = [values[0]] * half + values + [values[-1]] * half
    return [float(np.median(padded[i : i + window])) for i in range(len(values))]


def _stationary_runs(stationary: list[bool]) -> list[tuple[int, int]]:
    """Return ``[first, last]`` index pairs of maximal True runs."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, flag in enumerate(stationary):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index - 1))
            start = None
    if start is not None:
        runs.append((start, len(stationary) - 1))
    return runs


def _merge_runs(
    runs: list[tuple[int, int]],
    trusted: list[bool],
    max_gap: int,
    magnitudes: list[float] | None = None,
    max_gap_motion: float | None = None,
) -> list[tuple[int, int]]:
    """Join runs separated by at most ``max_gap`` non-stationary samples.

    An interval whose motion could not be measured (a cut) is a hard
    boundary: merging never bridges one. Gaps containing a large camera pan
    jump (at or above ``max_gap_motion``) also break the merge.
    """
    if not runs:
        return []
    merged = [list(runs[0])]
    for start, end in runs[1:]:
        gap = range(merged[-1][1] + 1, start)
        if (
            len(gap) <= max_gap
            and all(trusted[i] for i in gap)
            and (
                magnitudes is None
                or max_gap_motion is None
                or all(magnitudes[i] < max_gap_motion for i in gap)
            )
        ):
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _stability(magnitudes: list[float], threshold: float) -> float:
    """Score calmness of a run in [0, 1]; 1.0 is perfectly still.

    An interval whose motion could not be measured makes the run untrusted,
    scoring zero rather than a guess.
    """
    mean = float(np.mean(magnitudes))
    if not math.isfinite(mean):
        return 0.0
    return max(0.0, min(1.0, 1.0 - mean / threshold))


def measure_magnitudes(
    video_path: Path,
    *,
    start_s: float,
    stop_s: float,
    sample_interval_s: float,
) -> tuple[list[float], list[float]]:
    """Collect grid timestamps and adjacent motion magnitudes in one window.

    Only estimator failures become infinite magnitudes; decoding failures
    propagate to the caller. Frames are consumed sequentially, retaining only
    the preceding sample for motion estimation.
    """
    timestamps: list[float] = []
    magnitudes: list[float] = []
    prev_frame = None
    for timestamp, frame in iter_frames_window(
        video_path, start_s=start_s, stop_s=stop_s, step_s=sample_interval_s
    ):
        timestamps.append(timestamp)
        if prev_frame is not None:
            try:
                dx, dy, ds = estimate_motion(prev_frame, frame)
            except ValueError:
                magnitudes.append(math.inf)
            else:
                magnitudes.append(motion_magnitude(dx, dy, ds))
        prev_frame = frame
    return timestamps, magnitudes


def _measure_window_task(task: tuple[Path, float, float, float]) -> tuple[list[float], list[float]]:
    """Unpack a picklable window task for a worker process."""
    # Child-side hardening after fork: OpenCV's internal thread pools belong
    # to the parent and are dead here; 0 keeps the child single-threaded,
    # which is what the tiny 360p motion math wants anyway.
    cv2.setNumThreads(0)
    path, start_s, stop_s, interval_s = task
    return measure_magnitudes(
        path, start_s=start_s, stop_s=stop_s, sample_interval_s=interval_s
    )


def detect_static_shots(
    video_path: Path,
    *,
    min_duration_s: float = 5.0,
    sample_interval_s: float = 0.5,
    max_shots: int = 30,
    motion_threshold: float = DEFAULT_MOTION_THRESHOLD,
    workers: int | None = None,
) -> list[Shot]:
    """Return the static shots of ``video_path``, ordered by start time.

    Probes the duration and samples frames sequentially every
    ``sample_interval_s`` seconds, treating an interval as stationary while
    the smoothed motion magnitude stays under
    ``motion_threshold``. Fewer than two samples yield no shots.

    The default ``motion_threshold`` adapts to the frame height: videos
    above 1080p get :data:`UHD_MOTION_THRESHOLD`, because pixel motion
    scales with resolution and a fixed 4.0 fragments every 4K rally. An
    explicitly passed threshold is used as given.

    ``workers`` defaults to ``min(16, cpus)`` and splits the series into
    windows of at least ``MIN_PAIRS_PER_WINDOW`` pairs, each measured in a
    forked worker process; ``workers == 1`` runs in-process.
    """
    if sample_interval_s <= 0.0:
        raise ValueError("sample_interval_s must be positive")
    if min_duration_s < 0.0:
        raise ValueError("min_duration_s must not be negative")
    if max_shots < 1:
        raise ValueError("max_shots must be at least 1")
    if motion_threshold <= 0.0:
        raise ValueError("motion_threshold must be positive")
    if workers is not None and workers < 1:
        raise ValueError("workers must be at least 1")

    info = probe(Path(video_path))
    if motion_threshold == DEFAULT_MOTION_THRESHOLD and info.height > 1080:
        motion_threshold = UHD_MOTION_THRESHOLD
    sample_count = int(math.floor((info.duration_s - 1e-9) / sample_interval_s)) + 1  # noqa: RUF046
    if sample_count < 2:
        return []
    timestamps, magnitudes = _measure_series(
        Path(video_path), sample_interval_s=sample_interval_s,
        pairs=sample_count - 1, workers=workers,
    )
    hard_cut_threshold = DEFAULT_HARD_CUT_THRESHOLD * max(1.0, info.height / 1080.0)
    return _build_shots(
        timestamps,
        magnitudes,
        min_duration_s=min_duration_s,
        max_shots=max_shots,
        motion_threshold=motion_threshold,
        hard_cut_threshold=hard_cut_threshold,
    )


def _measure_series(
    video_path: Path,
    *,
    sample_interval_s: float,
    pairs: int,
    workers: int | None,
) -> tuple[list[float], list[float]]:
    """Measure the motion-magnitude series of ``pairs`` sample pairs.

    Plans the worker windows, runs each window (forked unless only one is
    needed) and stitches the windows into one timestamp/magnitude series.
    """
    effective_workers = workers if workers is not None else min(16, os.cpu_count() or 1)
    window_count = max(1, min(effective_workers, math.ceil(pairs / MIN_PAIRS_PER_WINDOW)))
    if window_count == 1:
        timestamps, magnitudes = measure_magnitudes(
            Path(video_path),
            start_s=0.0,
            stop_s=pairs * sample_interval_s,
            sample_interval_s=sample_interval_s,
        )
    else:
        bounds = [round(i * pairs / window_count) for i in range(window_count + 1)]
        tasks = [
            (Path(video_path), bounds[i] * sample_interval_s,
             bounds[i + 1] * sample_interval_s, sample_interval_s)
            for i in range(window_count)
        ]
        # fork + OpenCV: children inherit the parent's internal thread pools,
        # which are dead in a fork, and per-child pools inflate use past the
        # core count (~27 cores observed). Cap the parent at 0 around the pool
        # so children inherit that; single-threaded is what the tiny 360p
        # motion math wants anyway. Restore the parent's value afterwards.
        parent_threads = cv2.getNumThreads()
        cv2.setNumThreads(0)
        try:
            with ProcessPoolExecutor(
                max_workers=window_count, mp_context=mp.get_context("fork")
            ) as pool:
                windows = list(pool.map(_measure_window_task, tasks))
        finally:
            cv2.setNumThreads(parent_threads)
        timestamps, magnitudes = windows[0]
        for window_timestamps, window_magnitudes in windows[1:]:
            timestamps.extend(window_timestamps[1:])
            magnitudes.extend(window_magnitudes)
    if len(magnitudes) != pairs:
        raise RuntimeError("incomplete magnitude series")
    return timestamps, magnitudes


def _build_shots(
    timestamps: list[float],
    magnitudes: list[float],
    *,
    min_duration_s: float,
    max_shots: int,
    motion_threshold: float,
    hard_cut_threshold: float | None = None,
) -> list[Shot]:
    """Turn a measured series into the best ``max_shots`` static shots."""
    # A cut stays a break even when smoothing would hide it: only measured
    # intervals can be stationary, and merging never bridges an unmeasured one.
    trusted = [math.isfinite(value) for value in magnitudes]
    smoothed = _median_smooth(magnitudes, SMOOTH_WINDOW)
    stationary = [
        value < motion_threshold
        and (hard_cut_threshold is None or raw < hard_cut_threshold)
        and ok
        for value, raw, ok in zip(smoothed, magnitudes, trusted, strict=True)
    ]
    runs = _merge_runs(
        _stationary_runs(stationary),
        trusted,
        MERGE_GAP_SAMPLES,
        magnitudes=magnitudes,
        max_gap_motion=hard_cut_threshold,
    )

    candidates: list[Shot] = []
    for first, last in runs:
        start_s = timestamps[first]
        end_s = timestamps[last + 1]
        duration_s = end_s - start_s
        if duration_s < min_duration_s:
            continue
        candidates.append(
            Shot(
                start_s=start_s,
                end_s=end_s,
                duration_s=duration_s,
                stability_score=_stability(smoothed[first : last + 1], motion_threshold),
            )
        )

    candidates.sort(key=lambda shot: (-shot.duration_s, -shot.stability_score))
    return sorted(candidates[:max_shots], key=lambda shot: shot.start_s)
