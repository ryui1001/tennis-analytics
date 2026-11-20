"""Bind a frame time to its static shot and that shot's court calibration.

Both lookups are cached under a caller-chosen directory so annotating ten
frames of a video scans and calibrates each shot once, not ten times.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from tennis_analytics.court.calibration import (
    Calibration,
    calibrate_shot,
    load_calibration,
    save_calibration,
)
from tennis_analytics.video.shots import Shot, detect_static_shots


def shot_at(
    video: Path,
    t_s: float,
    *,
    step_s: float = 1.0,
    cache_dir: Path | None = None,
) -> Shot | None:
    """Return the static shot containing ``t_s``, or ``None`` when no shot does.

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
