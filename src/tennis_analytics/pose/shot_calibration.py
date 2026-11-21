"""Bind a frame time to its static shot and that shot's court calibration.

Both lookups are cached under a caller-chosen directory so annotating ten
frames of a video scans and calibrates each shot once, not ten times.

On top of the per-shot representative matrix, a drift track (see
:mod:`tennis_analytics.video.drift`) lets a caller ask for the calibration
*at a time*: the track is interpolated to that instant and composed onto the
shot's ``H``, so a hand-shaken interval projects through the camera pose its
pixels were shot with instead of the interval's average.
"""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from tennis_analytics.court.calibration import (
    Calibration,
    calibrate_shot,
    load_calibration,
    save_calibration,
)
from tennis_analytics.court.solve import Keypoint
from tennis_analytics.video.drift import DriftSample
from tennis_analytics.video.shots import Shot, detect_static_shots

MAX_GAP_S = 2.0
"""Longest run of untrusted grid points an interpolation may bridge.

A longer gap means the camera went somewhere the track never measured;
falling back to the uncorrected shot matrix states that honestly instead
of extrapolating a pose.
"""


def shot_at(
    video: Path,
    t_s: float,
    *,
    step_s: float = 0.5,
    cache_dir: Path | None = None,
) -> Shot | None:
    """Return the static shot containing ``t_s``, or ``None`` when no shot does.

    The default step matches ``detect_static_shots``: at 1 s the moving
    players of ``sample2`` push single intervals above the motion threshold
    and whole shots vanish, so 0.5 s is the only step that reproduces the
    shots S1 recorded.

    With ``cache_dir`` the scan result is stored as JSON and re-read on later
    calls for the same video and scan step.
    """
    video = Path(video)
    shots = _scan_shots(video, step_s, cache_dir)
    for shot in shots:
        if shot.start_s <= t_s <= shot.end_s:
            return shot
    return None


def cached_shot_calibration(
    video: Path, shot: Shot, cache_dir: Path, *, num_samples: int = 10
) -> Calibration:
    """Return the shot's calibration, computing it only if the cache is empty.

    The cached file is written through ``save_calibration``, so a rerun reads
    exactly what the first run decided, confidence included.
    """
    video = Path(video)
    cache_dir = Path(cache_dir)
    path = cache_dir / f"{video.stem}_shot_{shot.start_s:.1f}_{shot.end_s:.1f}.json"
    if path.is_file():
        return load_calibration(path)
    cal = calibrate_shot(video, shot, num_samples=num_samples)
    cache_dir.mkdir(parents=True, exist_ok=True)
    save_calibration(cal, path, video=video.name)
    return cal


def drift_at(samples: list[DriftSample] | tuple[DriftSample, ...], t_s: float) -> np.ndarray | None:
    """Return the drift matrix at ``t_s`` by interpolating trusted samples.

    Interpolation is linear per matrix element, which is exact for the
    translation-dominated maps a handheld static shot produces. ``None`` -
    not a guess - when ``t_s`` lies outside the trusted span, when the
    bracketing trusted pair is further apart than ``MAX_GAP_S``, or when no
    sample is trusted.
    """
    trusted = sorted((sample for sample in samples if sample.ok), key=lambda s: s.t_s)
    if not trusted:
        return None
    times = [sample.t_s for sample in trusted]
    if t_s < times[0] - 1e-9 or t_s > times[-1] + 1e-9:
        return None
    upper = min((index for index, time in enumerate(times) if time >= t_s - 1e-9), default=None)
    if upper is None:
        upper = len(times) - 1
    lower = max((index for index, time in enumerate(times) if time <= t_s + 1e-9), default=0)
    if lower == upper:
        return np.asarray(trusted[lower].matrix, dtype=float).copy()
    if times[upper] - times[lower] > MAX_GAP_S:
        return None
    weight = (t_s - times[lower]) / (times[upper] - times[lower])
    first = np.asarray(trusted[lower].matrix, dtype=float)
    second = np.asarray(trusted[upper].matrix, dtype=float)
    return (1.0 - weight) * first + weight * second


def corrected_calibration(
    cal: Calibration, samples: list[DriftSample] | tuple[DriftSample, ...], t_s: float
) -> Calibration:
    """Rebind ``cal``'s homography to the camera pose ``t_s`` was filmed at.

    ``H' = D @ H`` composes the interpolated drift onto the shot's
    representative matrix; where the track cannot be trusted ``D`` is the
    identity, which reproduces the uncorrected shot calibration exactly.
    Only ``H`` and the keypoints' image coordinates move - the confidence,
    support and other evidence still belong to the fit of the whole
    interval, and a few pixels of drift change no keypoint's visibility.
    The input calibration is never mutated.
    """
    matrix = drift_at(samples, t_s)
    if matrix is None:
        matrix = np.eye(3)
    keypoints = tuple(
        Keypoint(
            keypoint.name,
            keypoint.court_xy_m,
            (
                matrix[0, 0] * keypoint.image_xy_px[0]
                + matrix[0, 1] * keypoint.image_xy_px[1]
                + matrix[0, 2],
                matrix[1, 0] * keypoint.image_xy_px[0]
                + matrix[1, 1] * keypoint.image_xy_px[1]
                + matrix[1, 2],
            ),
            keypoint.status,
        )
        for keypoint in cal.keypoints
    )
    return replace(cal, H=matrix @ cal.H, keypoints=keypoints)


def _scan_shots(video: Path, step_s: float, cache_dir: Path | None) -> list[Shot]:
    if cache_dir is None:
        return detect_static_shots(video, sample_interval_s=step_s)
    cache_dir = Path(cache_dir)
    path = cache_dir / f"{video.stem}_shots_step{step_s:g}.json"
    if path.is_file():
        return [Shot(**entry) for entry in json.loads(path.read_text(encoding="utf-8"))]
    shots = detect_static_shots(video, sample_interval_s=step_s)
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = [asdict(shot) for shot in shots]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return shots
