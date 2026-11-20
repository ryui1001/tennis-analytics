"""Detect static-camera shots in a fixed-rig video with four safeguards.

Frames are sampled every ``sample_interval_s`` and consecutive pairs are
scored with :func:`~tennis_analytics.video.motion.estimate_motion`. The
resulting magnitude series is median-smoothed so handheld jitter stays below
the threshold (safeguard 1), runs of calm intervals are grouped and runs
separated by a brief negligible gap are merged (safeguard 2), candidates
shorter than ``min_duration_s`` are dropped (safeguard 3) and at most
``max_shots`` survive, keeping the longest and most stable (safeguard 4).
Intervals whose motion cannot be trusted (``ValueError`` from the estimator,
e.g. a hard cut) act as non-stationary breaks; the detector never guesses.
"""

import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from tennis_analytics.io.video import iter_frames
from tennis_analytics.video.motion import estimate_motion, motion_magnitude

SMOOTH_WINDOW = 3
"""Median-filter length in samples; absorbs isolated hand-shake spikes."""

MERGE_GAP_SAMPLES = 4
"""Gaps up to this many samples between calm runs are negligible."""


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
    runs: list[tuple[int, int]], trusted: list[bool], max_gap: int
) -> list[tuple[int, int]]:
    """Join runs separated by at most ``max_gap`` non-stationary samples.

    An interval whose motion could not be measured (a cut) is a hard
    boundary: merging never bridges one.
    """
    if not runs:
        return []
    merged = [list(runs[0])]
    for start, end in runs[1:]:
        gap = range(merged[-1][1] + 1, start)
        if len(gap) <= max_gap and all(trusted[i] for i in gap):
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


def detect_static_shots(
    video_path: Path,
    *,
    min_duration_s: float = 5.0,
    sample_interval_s: float = 0.5,
    max_shots: int = 15,
    motion_threshold: float = 4.0,
) -> list[Shot]:
    """Return the static shots of ``video_path``, ordered by start time.

    Samples frames every ``sample_interval_s`` seconds and treats an interval
    as stationary while the smoothed motion magnitude stays under
    ``motion_threshold``. Fewer than two samples yield no shots.
    """
    if sample_interval_s <= 0.0:
        raise ValueError("sample_interval_s must be positive")
    if min_duration_s < 0.0:
        raise ValueError("min_duration_s must not be negative")
    if max_shots < 1:
        raise ValueError("max_shots must be at least 1")
    if motion_threshold <= 0.0:
        raise ValueError("motion_threshold must be positive")

    samples = list(iter_frames(Path(video_path), step_s=sample_interval_s))
    if len(samples) < 2:
        return []
    timestamps = [timestamp for timestamp, _ in samples]

    magnitudes: list[float] = []
    for (_, prev), (_, curr) in itertools.pairwise(samples):
        try:
            dx, dy, ds = estimate_motion(prev, curr)
            magnitudes.append(motion_magnitude(dx, dy, ds))
        except ValueError:
            magnitudes.append(math.inf)

    # A cut stays a break even when smoothing would hide it: only measured
    # intervals can be stationary, and merging never bridges an unmeasured one.
    trusted = [math.isfinite(value) for value in magnitudes]
    smoothed = _median_smooth(magnitudes, SMOOTH_WINDOW)
    stationary = [
        value < motion_threshold and ok
        for value, ok in zip(smoothed, trusted, strict=True)
    ]
    runs = _merge_runs(_stationary_runs(stationary), trusted, MERGE_GAP_SAMPLES)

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
