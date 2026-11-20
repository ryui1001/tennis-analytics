#!/usr/bin/env python3
"""Derive a frame-thinned video (e.g. 60 fps -> 30 fps) for acceptance runs."""

import argparse
from pathlib import Path

from tennis_analytics.io.thinning import write_thinned_video


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--start-s", type=float, default=None, help="window start in seconds")
    parser.add_argument("--end-s", type=float, default=None, help="window end in seconds")
    parser.add_argument(
        "--keep-every",
        type=int,
        default=2,
        help="keep every n-th frame; 2 halves a 60 fps video to 30 fps",
    )
    args = parser.parse_args(argv)
    count, fps = write_thinned_video(
        args.input,
        args.out,
        start_s=args.start_s,
        end_s=args.end_s,
        keep_every=args.keep_every,
    )
    print(f"wrote {count} frames at {fps:.3f} fps to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
