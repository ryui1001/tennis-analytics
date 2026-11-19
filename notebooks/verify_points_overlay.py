#!/usr/bin/env python3
"""Visual error check: overwrite estimated court intersections in red.

For each sampled frame, output a two-panel PNG:
  left  = classical pipeline (homography -> 14 template intersections in red)
  right = TennisCourtDetector pretrained model (raw 14 keypoints in red)
Red circles sit on top of the real painted court, so the offset of each
numbered point from the real line crossings is the error, visibly. The banner
repeats the measured distance (px) from each set of points to the real white
lines. Green = projected court outline (orientation aid only).

Run with the stage-A torch venv (not a project dependency):
  OMP_NUM_THREADS=4 <venv>/bin/python notebooks/verify_points_overlay.py \
      --weights /tmp/opencode/stagea/court_weights.pth \
      --out results/s1/verify_points
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

NOTEBOOKS = Path(__file__).resolve().parent
PROJECT = NOTEBOOKS.parent
sys.path.insert(0, str(NOTEBOOKS))
sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, "/tmp/opencode/stagea")
sys.path.insert(0, "/tmp/opencode/stagea/TennisCourtDetector")

from stagea_tcd_probe import (  # noqa: E402
    TEMPLATE_M,
    distance_map,
    load_model,
    predict_keypoints,
    project,
)
from tennis_analytics.court.calibration import calibrate  # noqa: E402
from tennis_analytics.court.lines import court_line_mask  # noqa: E402
from tennis_analytics.io.video import frame_at  # noqa: E402
from tennis_analytics.court.geometry import HALF_LENGTH_M, HALF_WIDTH_M  # noqa: E402

_OUTLINE_M = np.array(
    [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ]
)


def panel(img: np.ndarray, pts: list[tuple[float, float] | None], title: str) -> np.ndarray:
    """Draw numbered red circles for valid points, plus a title banner."""
    out = img.copy()
    h, w = out.shape[:2]
    s = max(0.5, w / 1600.0)
    lw = max(2, int(round(3 * s)))
    drawn, dists = 0, []
    mask = court_line_mask(img)
    dist = distance_map(mask)
    for i, p in enumerate(pts):
        if p is None or not (0 <= p[0] < w and 0 <= p[1] < h):
            continue
        u, v = int(round(p[0])), int(round(p[1]))
        cv2.circle(out, (u, v), int(14 * s), (0, 0, 255), lw)
        cv2.putText(out, str(i), (u + int(16 * s), v - int(12 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 * s, (0, 0, 255), max(1, int(2 * s)))
        drawn += 1
        dists.append(float(dist[v, u]))
    banner = title if drawn == 0 else f"{title} | n={drawn} to-line px med={np.median(dists):.0f} max={max(dists):.0f}"
    cv2.rectangle(out, (0, 0), (w, int(44 * s)), (0, 0, 0), -1)
    cv2.putText(out, banner[:150], (int(10 * s), int(30 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                0.7 * s, (255, 255, 255), max(1, int(2 * s)))
    return out


def with_outline(img: np.ndarray, H: np.ndarray | None) -> np.ndarray:
    if H is None:
        return img
    poly = project(H, _OUTLINE_M).round().astype(np.int32)
    out = img.copy()
    cv2.polylines(out, [poly.reshape(-1, 1, 2)], True, (0, 255, 0), 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panel-width", type=int, default=1600)
    args = parser.parse_args()

    model = load_model(str(args.weights))
    jobs = [
        (PROJECT / "datasets/samples/sample1-near-1080p60.mp4", "sample1",
         [0.0, 120.0, 360.0, 600.0, 840.0, 1080.0, 1320.0]),
        (PROJECT / "datasets/samples/sample2-wide-2160p60.mp4", "sample2",
         [0.0, 120.0, 240.0, 360.0, 480.0, 588.0]),
    ]
    for video, tag, times in jobs:
        outdir = args.out / tag
        outdir.mkdir(parents=True, exist_ok=True)
        for t in times:
            frame = frame_at(str(video), t)
            cal = calibrate(frame, source_frame=int(t * 60))
            if cal.confidence != "failed":
                cpts = [tuple(p) for p in project(cal.H, TEMPLATE_M)]
                outline = with_outline(frame, cal.H)
                left_title = f"t={t:.0f}s classical [{cal.confidence} support={cal.support:.2f}]"
            else:
                cpts = [None] * 14
                outline = frame
                left_title = f"t={t:.0f}s classical [FAILED - no calibration]"
            kps = predict_keypoints(model, frame)
            n_valid = sum(p is not None for p in kps)
            right_title = f"t={t:.0f}s TCD pretrained model [{n_valid}/14 responded]"

            scale = args.panel_width / frame.shape[1]
            left = panel(outline, cpts, left_title)
            right = panel(frame, kps, right_title)
            if scale < 1.0:
                size = (args.panel_width, int(frame.shape[0] * scale))
                left = cv2.resize(left, size, interpolation=cv2.INTER_AREA)
                right = cv2.resize(right, size, interpolation=cv2.INTER_AREA)
            sep = np.full((left.shape[0], 8, 3), 255, np.uint8)
            cv2.imwrite(str(outdir / f"points_t{int(t):04d}.png"), np.hstack([left, sep, right]))
            print(f"{tag} t={t:6.1f} classical={'ok' if cal.confidence != 'failed' else 'FAILED'} model={n_valid}/14")
    print("done:", args.out)


if __name__ == "__main__":
    main()
