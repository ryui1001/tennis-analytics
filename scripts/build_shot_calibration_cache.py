#!/usr/bin/env python3
"""Warm the per-shot calibration and drift caches for one video.

Annotation and tracking ask for the calibration valid at a frame time; the
first touch of each shot would otherwise pay the pooled fit and the whole
drift pass inside the interaction. Running this once per video turns every
later lookup into a cache read, and the printed lines double as the record
that both files exist for every shot.
"""

import argparse
import sys
from pathlib import Path

from tennis_analytics.pose.shot_calibration import (
    cached_shot_calibration,
    cached_shot_drift,
    scan_shots,
    shot_calibration_path,
    shot_drift_path,
)


def build_cache(
    video: Path,
    cache_dir: Path,
    *,
    scan_step_s: float = 0.5,
    drift_step_s: float = 0.3,
    rescan: bool = False,
) -> int:
    """Calibrate and measure every static shot of ``video`` into ``cache_dir``.

    Returns the number of shots processed. ``rescan`` discards the cached
    shot list first so changed detection parameters take effect; without it
    a previously scanned list is replayed. A shot whose cache file is still
    absent afterwards is an explicit failure, never a silent skip.
    """
    video = Path(video)
    cache_dir = Path(cache_dir)
    if rescan:
        stale = cache_dir / f"{video.stem}_shots_step{scan_step_s:g}.json"
        if stale.is_file():
            stale.unlink()
    shots = scan_shots(video, scan_step_s, cache_dir)
    if not shots:
        print(f"no static shots found in {video}")
        return 0
    for index, shot in enumerate(shots, start=1):
        cal = cached_shot_calibration(video, shot, cache_dir)
        cached_shot_drift(video, shot, cache_dir, cal=cal, step_s=drift_step_s)
        cal_path = shot_calibration_path(video, shot, cache_dir)
        drift_path = shot_drift_path(video, shot, cache_dir)
        missing = [
            label
            for label, path in (("calibration", cal_path), ("drift", drift_path))
            if not path.is_file()
        ]
        if missing:
            raise RuntimeError(
                f"shot {index} ({shot.start_s:.1f}-{shot.end_s:.1f} s) is missing its "
                + " and ".join(missing)
                + f" cache file under {cache_dir}"
            )
        print(
            f"shot {index}/{len(shots)}: {shot.start_s:.1f}-{shot.end_s:.1f} s "
            f"confidence={cal.confidence} calibration={cal_path.name} "
            f"drift={drift_path.name}",
            flush=True,
        )
    return len(shots)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument(
        "--cache-dir", type=Path, default=Path("results/s2/shot_calibration"),
        help="directory the shot, calibration and drift caches live in",
    )
    parser.add_argument("--scan-step", type=float, default=0.5, help="shot scan step in seconds")
    parser.add_argument(
        "--drift-step", type=float, default=0.3, help="drift track step in seconds"
    )
    parser.add_argument(
        "--rescan",
        action="store_true",
        help="discard the cached shot list first so changed detection parameters apply",
    )
    args = parser.parse_args()
    count = build_cache(
        args.video,
        args.cache_dir,
        scan_step_s=args.scan_step,
        drift_step_s=args.drift_step,
        rescan=args.rescan,
    )
    if count == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
