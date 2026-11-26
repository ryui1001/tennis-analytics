#!/usr/bin/env python3
"""Build the continuous per-frame court trajectory cache for one video.

One pass of first lock, pooled rig refinement and per-frame odometry writes
a single ``*_court_track_v2.npz`` that answers every later "where was the
camera at time t" question, replacing the per-shot calibration and drift
warm-up for tracked videos. With ``--annotations`` the track is also scored
against the corner ground truth and the report is written next to the cache.
"""

import argparse
import json
import sys
from pathlib import Path

from tennis_analytics.court.annotation import load_annotation
from tennis_analytics.court.evaluation import evaluate_court_track
from tennis_analytics.court.rig import POSE_ABSENT
from tennis_analytics.court.track_io import court_track_cache_path, save_court_track
from tennis_analytics.pose import shot_calibration


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="video to track")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("results/s2/shot_calibration"),
        help="directory the *_court_track_v2.npz lives in",
    )
    parser.add_argument(
        "--output-npz", type=Path, default=None, help="also copy the track to this file"
    )
    parser.add_argument("--hz", type=float, default=30.0, help="pose grid rate")
    parser.add_argument(
        "--initializer", choices=("auto", "geometric", "yolo"), default="auto",
        help="first-lock backend",
    )
    parser.add_argument(
        "--allow-zoom", action="store_true", help="let the smoother track zoom changes"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="ignore an existing cache and rebuild the track",
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=None,
        help="directory of corner annotations; scores the track when given",
    )
    args = parser.parse_args(argv)

    track = shot_calibration.ensure_court_track(
        args.video,
        args.cache_dir,
        target_hz=args.hz,
        initializer_mode=args.initializer,
        allow_zoom=args.allow_zoom,
        force=args.force,
    )
    if not track.segments:
        print(f"no court segment could be tracked in {args.video}")
        return 1

    path = court_track_cache_path(args.video, args.cache_dir)
    if not path.is_file():
        # The build pass writes the cache itself; only cover a pipeline that
        # came back without one.
        save_court_track(track, path)
    poses = [pose for segment in track.segments for pose in segment.poses]
    visible = sum(1 for pose in poses if pose.state != POSE_ABSENT)
    print(
        f"{args.video.name}: {len(track.segments)} segments, {len(poses)} poses, "
        f"locked-or-coasting {visible / max(len(poses), 1):.1%} -> {path}"
    )
    if args.output_npz is not None:
        save_court_track(track, args.output_npz)
        print(f"copied to {args.output_npz}")

    if args.annotations is not None:
        annotations = [load_annotation(p) for p in sorted(args.annotations.glob("*.json"))]
        report = evaluate_court_track(track, annotations, video=args.video)
        out = path.with_name(f"{args.video.stem}_court_track_eval.json")
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
