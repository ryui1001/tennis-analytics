#!/usr/bin/env python3
"""Export frames sampled by timestamp from a video."""

import argparse
from pathlib import Path

from tennis_analytics.io.video import export_frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", type=float, default=1.0, help="seconds between frames")
    parser.add_argument("--max", type=int, default=None, dest="max_frames")
    args = parser.parse_args()
    entries = export_frames(args.video, args.out, step_s=args.step, max_frames=args.max_frames)
    print(f"wrote {len(entries)} frames to {args.out}")


if __name__ == "__main__":
    main()
