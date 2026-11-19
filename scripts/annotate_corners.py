#!/usr/bin/env python3
"""Record the four court corners of one frame as ground truth."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.court.annotation import CornerAnnotation, parse_corners, save_annotation
from tennis_analytics.io.video import frame_at, probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--time", type=float, required=True, help="frame timestamp in seconds")
    parser.add_argument(
        "--corners",
        required=True,
        help="x1,y1;x2,y2;x3,y3;x4,y4 in near-left, near-right, far-right, far-left order",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview", type=Path, default=None, help="write a marked-up frame here")
    args = parser.parse_args()

    info = probe(args.video)
    if not 0.0 <= args.time < info.duration_s:
        raise SystemExit(f"--time must be between 0 and {info.duration_s:.1f} s")

    corners = parse_corners(args.corners)
    annotation = CornerAnnotation(
        video=args.video.name,
        frame_index=round(args.time * info.fps),
        frame_time_s=args.time,
        corners_px=corners,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_annotation(annotation, args.out)

    if args.preview is not None:
        frame = frame_at(args.video, args.time)
        for index, corner in enumerate(corners):
            point = tuple(int(value) for value in np.round(corner))
            cv2.circle(frame, point, 6, (0, 255, 0), -1)
            cv2.putText(
                frame,
                str(index),
                (point[0] + 8, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.preview), frame)

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
