#!/usr/bin/env python3
"""Write one foot-contact ground-truth file from clicked sole points.

The frame time must sit inside a static shot, so the same frame can be
re-read exactly when the acceptance evaluation runs. ``--write-frame``
exports the frame PNG for clicking before any annotation is written.
"""

import argparse
import sys
from pathlib import Path

import cv2

from tennis_analytics.io.video import frame_at, probe
from tennis_analytics.pose.feet_annotation import (
    AnnotatedPlayer,
    FeetAnnotation,
    contact_from_feet,
    save_feet_annotation,
)
from tennis_analytics.pose.shot_calibration import cached_shot_calibration, shot_at


def _parse_labels(text: str) -> set[str]:
    return {part.strip() for part in text.split(",") if part.strip()}


def _parse_points(text: str) -> list[tuple[tuple[float, float], ...]]:
    players = []
    for group in text.split("|"):
        feet = []
        for item in group.split(";"):
            x_text, comma, y_text = item.strip().partition(",")
            if not comma:
                raise SystemExit(f"point {item!r} must be written as x,y")
            try:
                feet.append((float(x_text), float(y_text)))
            except ValueError:
                raise SystemExit(f"point {item!r} is not a pair of numbers") from None
        players.append(tuple(feet))
    return players


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--time", required=True, type=float, help="frame time in seconds")
    parser.add_argument(
        "--points",
        default="",
        help='clicked sole points: players split by "|", feet by ";" (x,y pairs)',
    )
    parser.add_argument("--out-of-frame", default="", help="labels not fully inside the frame")
    parser.add_argument("--one-foot", default="", help="labels with one visible sole")
    parser.add_argument("--out", type=Path, default=Path("datasets/annotations/feet"))
    parser.add_argument("--frame-dir", type=Path, default=Path("results/s2/frames"))
    parser.add_argument("--preview", type=Path, default=Path("results/s2/feet_preview.png"))
    parser.add_argument("--cache-dir", type=Path, default=Path("results/s2/shot_calibration"))
    parser.add_argument(
        "--write-frame",
        action="store_true",
        help="export the frame PNG to --frame-dir and exit without annotating",
    )
    args = parser.parse_args(argv)
    if not args.write_frame and not args.points:
        parser.error("--points is required unless --write-frame is set")

    video = args.video
    info = probe(video)
    shot = shot_at(video, args.time, cache_dir=args.cache_dir)
    if shot is None:
        raise SystemExit(f"no static shot contains {args.time:.1f} s in {video.name}")
    frame = frame_at(video, args.time)

    if args.write_frame:
        out = args.frame_dir / f"{video.stem}_t{args.time:.1f}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(out), frame):
            raise SystemExit(f"could not write the frame PNG to {out}")
        print(f"exported {out} shape={frame.shape}")
        return 0

    cal = cached_shot_calibration(video, shot, args.cache_dir)
    if cal.confidence != "high":
        print(
            f"warning: shot calibration confidence is {cal.confidence!r}; "
            "the acceptance evaluation will skip this frame unless the shot "
            "is recalibrated",
            file=sys.stderr,
        )

    out_of_frame = _parse_labels(args.out_of_frame)
    one_foot = _parse_labels(args.one_foot)
    players = []
    for index, feet in enumerate(_parse_points(args.points), start=1):
        label = str(index)
        if label in one_foot and len(feet) != 1:
            raise SystemExit(f"label {label} is flagged --one-foot but has {len(feet)} clicks")
        players.append(
            AnnotatedPlayer(
                label=label,
                feet_px=feet,
                contact_px=contact_from_feet(feet),
                fully_in_frame=label not in out_of_frame,
                both_feet_visible=len(feet) == 2,
            )
        )
    ann = FeetAnnotation(
        video=video.name,
        frame_time_s=args.time,
        frame_index=round(args.time * info.fps),
        image_shape=(info.height, info.width),
        shot_start_s=shot.start_s,
        shot_end_s=shot.end_s,
        players=tuple(players),
    )
    out_path = args.out / f"{video.stem}_t{args.time:.1f}.json"
    save_feet_annotation(ann, out_path, preview=frame, preview_path=args.preview)
    print(f"wrote {out_path} with {len(players)} players")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
