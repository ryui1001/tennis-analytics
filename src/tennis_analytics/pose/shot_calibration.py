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
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.court.calibration import (
    Calibration,
    calibrate_shot,
    load_calibration,
    save_calibration,
)
from tennis_analytics.court.evaluation import per_marking_median_distance_px
from tennis_analytics.court.lines import court_line_mask
from tennis_analytics.court.solve import Keypoint
from tennis_analytics.io.video import frame_at
from tennis_analytics.video.drift import DriftSample, measure_drift_track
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
    shots = scan_shots(video, step_s, cache_dir)
    for shot in shots:
        if shot.start_s <= t_s <= shot.end_s:
            return shot
    return None


def _shot_cache_stem(video: Path, shot: Shot) -> str:
    """Base file name every cache artifact of one shot shares."""
    return f"{Path(video).stem}_shot_{shot.start_s:.1f}_{shot.end_s:.1f}"


def cached_shot_calibration(
    video: Path, shot: Shot, cache_dir: Path, *, num_samples: int = 10
) -> Calibration:
    """Return the shot's calibration, computing it only if the cache is empty.

    The cached file is written through ``save_calibration``, so a rerun reads
    exactly what the first run decided, confidence included.
    """
    video = Path(video)
    cache_dir = Path(cache_dir)
    path = cache_dir / f"{_shot_cache_stem(video, shot)}.json"
    if path.is_file():
        return load_calibration(path)
    cal = calibrate_shot(video, shot, num_samples=num_samples)
    cache_dir.mkdir(parents=True, exist_ok=True)
    save_calibration(cal, path, video=video.name)
    return cal


def save_drift_track(
    samples: Sequence[DriftSample],
    path: Path,
    *,
    video: str,
    anchor_t: float,
    step_s: float,
) -> None:
    """Write a drift track, untrusted points included (carrying identity)."""
    payload = {
        "video": video,
        "anchor_t": anchor_t,
        "step_s": step_s,
        "samples": [
            {
                "t": sample.t_s,
                "ok": bool(sample.ok),
                "matrix": np.asarray(sample.matrix, dtype=float).tolist(),
            }
            for sample in samples
        ],
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")


def load_drift_track(path: Path) -> list[DriftSample]:
    """Read a drift track written by ``save_drift_track``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        DriftSample(
            t_s=float(sample["t"]),
            matrix=np.asarray(sample["matrix"], dtype=float),
            ok=bool(sample["ok"]),
        )
        for sample in payload["samples"]
    ]


def shot_drift_path(video: Path, shot: Shot, cache_dir: Path) -> Path:
    """The cache file a shot's drift track lives in."""
    name = f"{_shot_cache_stem(video, shot)}_drift.json"
    return Path(cache_dir) / name


def drift_track_metadata(path: Path) -> dict:
    """The ``video``/``anchor_t``/``step_s`` a saved track was measured with."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "video": str(payload["video"]),
        "anchor_t": float(payload["anchor_t"]),
        "step_s": float(payload["step_s"]),
    }


def cached_shot_drift(
    video: Path,
    shot: Shot,
    cache_dir: Path,
    *,
    cal: Calibration | None = None,
    anchor_t: float | None = None,
    step_s: float = 0.3,
) -> list[DriftSample]:
    """Return the shot's drift track, measuring it only if the cache is empty.

    The track is one decode-and-estimate pass over the whole shot, so it is
    worth the file: every later frame of the shot asks only for an
    interpolation. A cached track answers for its own anchor and grid step -
    re-probing or re-measuring per call would defeat the cache - unless the
    requested ``step_s`` differs, which needs a different pass and is done.
    On a miss the anchor is ``anchor_t`` when given, else the frame best
    matching ``cal`` (``pick_drift_anchor``), else the midpoint.
    """
    video = Path(video)
    cache_dir = Path(cache_dir)
    path = shot_drift_path(video, shot, cache_dir)
    if path.is_file() and drift_track_metadata(path)["step_s"] == step_s:
        return load_drift_track(path)
    if anchor_t is None:
        anchor_time = (
            pick_drift_anchor(video, shot, cal) if cal is not None
            else (shot.start_s + shot.end_s) / 2.0
        )
    else:
        anchor_time = anchor_t
    samples = measure_drift_track(video, shot, anchor_t=anchor_time, step_s=step_s)
    cache_dir.mkdir(parents=True, exist_ok=True)
    save_drift_track(samples, path, video=video.name, anchor_t=anchor_time, step_s=step_s)
    return samples


def pick_drift_anchor(
    video: Path, shot: Shot, cal: Calibration, *, probes: int = 8
) -> float:
    """Choose the grid-free anchor whose lines best match ``cal``.

    Drift correction is exact relative to its anchor: whatever offset the
    anchor frame itself carries against the pooled calibration becomes a
    constant every corrected frame inherits. The midpoint is therefore not
    the safe default it looks like - a frame the camera happened to sit
    still in is. So ``probes`` timestamps across the shot are decoded,
    their white-line distances measured against ``cal``, and the best is
    the anchor. When nothing can be measured the midpoint answers - the
    old behaviour, never a guess of a better one.
    """
    midpoint = (shot.start_s + shot.end_s) / 2.0
    if probes < 2:
        return midpoint
    # Stay a tenth of the duration inside both ends: a frame at the very
    # edge of a shot can already belong to the neighbouring camera move,
    # and an anchor so far from the middle halves would strand the other
    # end's grid points beyond the displacement cap.
    inset = 0.1 * (shot.end_s - shot.start_s)
    lo, hi = shot.start_s + inset, shot.end_s - inset
    if lo >= hi:
        return midpoint
    best_t: float | None = None
    best_error = float("inf")
    for timestamp in np.linspace(lo, hi, probes):
        try:
            mask = court_line_mask(frame_at(Path(video), float(timestamp)))
        except (OSError, ValueError, cv2.error):
            continue
        if not mask.any():
            continue
        errors = per_marking_median_distance_px(cal, mask)
        if not errors:
            continue
        error = max(errors.values())
        if error < best_error:
            best_error = error
            best_t = float(timestamp)
    return midpoint if best_t is None else best_t


def calibration_for_time(
    video: Path,
    t_s: float,
    *,
    cache_dir: Path,
    use_drift: bool = True,
    scan_step_s: float = 0.5,
    step_s: float = 0.3,
) -> Calibration | None:
    """Return the calibration valid at ``t_s``, with the drift mode chosen.

    ``use_drift`` decides whether the shot's representative matrix passes
    through the drift track: ``True`` composes the interpolated drift onto
    it, ``False`` answers with the representative matrix itself. ``None``
    when ``t_s`` lies in no static shot - the same explicit failure as
    :func:`shot_at`, never a calibration borrowed from a neighbouring
    shot. Everything else is cache-backed: the shot scan, the pooled
    calibration and (for the corrected mode) the drift track are each
    computed at most once.
    """
    shot = shot_at(video, t_s, step_s=scan_step_s, cache_dir=cache_dir)
    if shot is None:
        return None
    cal = cached_shot_calibration(video, shot, cache_dir)
    if not use_drift:
        return cal
    track = cached_shot_drift(video, shot, cache_dir, cal=cal, step_s=step_s)
    return corrected_calibration(cal, track, t_s)


def calibration_at(
    video: Path,
    t_s: float,
    *,
    cache_dir: Path,
    scan_step_s: float = 0.5,
    step_s: float = 0.3,
) -> Calibration | None:
    """Return the calibration valid at ``t_s``, drift correction included.

    A thin wrapper over :func:`calibration_for_time` kept for the callers
    that always want the corrected matrix.
    """
    return calibration_for_time(
        video, t_s, cache_dir=cache_dir, scan_step_s=scan_step_s, step_s=step_s
    )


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
    # The affine expansion below is exact: a drift matrix always carries the
    # bottom row [0, 0, 1], so no homogeneous division is needed, and the
    # homography helpers carry distortion semantics a pixel-to-pixel drift
    # must not pick up.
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


def scan_shots(video: Path, step_s: float, cache_dir: Path | None) -> list[Shot]:
    """Return the static shots of ``video``, cached as a JSON list under ``cache_dir``."""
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
