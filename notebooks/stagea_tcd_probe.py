#!/usr/bin/env python3
"""Stage A probe: apply pretrained TennisCourtDetector weights to our footage.

No training, no classical keypoint refinement. Measures, on identical frames,
what the pretrained broadcast-tennis keypoint model achieves on our fixed
soft-tennis cameras:

- keypoint validity (heatmap peak),
- homography fit quality (RANSAC inliers, RMS over inliers),
- distance from projected markings to real white pixels (same metric as the
  classical pipeline),
- corner drift across the video (same metric as the classical pipeline).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import sys

sys.path.insert(0, "/tmp/opencode/stagea/TennisCourtDetector")
sys.path.insert(0, "/home/inui/デスクトップ/interests/tennis_yolo/src")

from tracknet import BallTrackerNet  # noqa: E402
from tennis_analytics.court.geometry import (  # noqa: E402
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    HALF_SINGLES_WIDTH_M,
    SERVICE_LINE_Y_M,
    court_markings,
    sample_segment,
)
from tennis_analytics.io.video import iter_frames  # noqa: E402

HW, HL, SW, SL = HALF_WIDTH_M, HALF_LENGTH_M, HALF_SINGLES_WIDTH_M, SERVICE_LINE_Y_M

# 14 keypoints in court metres, in the model's channel order. Verified against
# court_reference.py: x_ref 286..1379 is left->right, y_ref 561 (far) .. 2935
# (near), net at y_ref 1748. We use exact rule dimensions, not their rounded px.
TEMPLATE_M = np.array(
    [
        [-HW, HL], [HW, HL],           # 0,1 far baseline left/right
        [-HW, -HL], [HW, -HL],         # 2,3 near baseline left/right
        [-SW, HL], [-SW, -HL],         # 4,5 left singles sideline far/near end
        [SW, HL], [SW, -HL],           # 6,7 right singles sideline far/near end
        [-SW, SL], [SW, SL],           # 8,9 far service line left/right
        [-SW, -SL], [SW, -SL],         # 10,11 near service line left/right
        [0.0, SL], [0.0, -SL],         # 12,13 centre service line far/near end
    ],
    dtype=float,
)
KP_NAMES = [
    "baseline_far_left", "baseline_far_right",
    "baseline_near_left", "baseline_near_right",
    "singles_left_far", "singles_left_near",
    "singles_right_far", "singles_right_near",
    "service_far_left", "service_far_right",
    "service_near_left", "service_near_right",
    "centre_far", "centre_near",
]

_MODEL: BallTrackerNet | None = None


def load_model(weights: str) -> BallTrackerNet:
    global _MODEL
    if _MODEL is None:
        model = BallTrackerNet(out_channels=15)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model.eval()
        _MODEL = model
    return _MODEL


def predict_keypoints(model: BallTrackerNet, frame: np.ndarray) -> list[tuple[float, float] | None]:
    """Return 14 (u, v) points at full frame resolution, or None per point."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (640, 360))
    inp = torch.from_numpy(np.rollaxis(small.astype(np.float32) / 255.0, 2, 0)).unsqueeze(0)
    with torch.no_grad():
        heat = F.sigmoid(model(inp)[0]).numpy()  # 15 x 360 x 640
    points: list[tuple[float, float] | None] = []
    for c in range(14):
        hm = heat[c]
        peak = float(hm.max())
        if peak < 0.5:
            points.append(None)
            continue
        vy, vx = np.unravel_index(int(np.argmax(hm)), hm.shape)
        # weighted centroid of the blob around the argmax
        r = 6
        y0, y1 = max(0, vy - r), min(hm.shape[0], vy + r + 1)
        x0, x1 = max(0, vx - r), min(hm.shape[1], vx + r + 1)
        blob = hm[y0:y1, x0:x1]
        blob = np.where(blob > 0.5 * peak, blob, 0.0)
        total = float(blob.sum())
        if total <= 0:
            cx, cy = float(vx), float(vy)
        else:
            ys, xs = np.mgrid[y0:y1, x0:x1]
            cx = float((blob * xs).sum() / total)
            cy = float((blob * ys).sum() / total)
        points.append((cx / 640.0 * w, cy / 360.0 * h))
    return points


def fit_homography(points: list[tuple[float, float] | None]) -> tuple[np.ndarray, list[int], float] | None:
    valid = [(i, p) for i, p in enumerate(points) if p is not None]
    if len(valid) < 4:
        return None
    src = TEMPLATE_M[[i for i, _ in valid]]
    dst = np.array([p for _, p in valid], dtype=float)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if H is None or mask is None:
        return None
    keep = mask.ravel().astype(bool)
    inliers = [i for (i, _), m in zip(valid, keep) if m]
    if len(inliers) < 4:
        return None
    pred = project(H, src[keep])
    rms = float(np.sqrt(np.mean(np.sum((dst[keep] - pred) ** 2, axis=1))))
    return H, inliers, rms


def project(H: np.ndarray, pts_m: np.ndarray) -> np.ndarray:
    pts = np.c_[pts_m, np.ones(len(pts_m))] @ H.T
    return pts[:, :2] / pts[:, 2:3]


def distance_map(mask: np.ndarray) -> np.ndarray:
    inv = np.where(mask > 0, 0, 255).astype(np.uint8)
    return cv2.distanceTransform(inv, cv2.DIST_L2, 3)


def marking_errors(H: np.ndarray, dist: np.ndarray) -> dict[str, float]:
    h, w = dist.shape
    out: dict[str, float] = {}
    for m in court_markings():
        pts = project(H, sample_segment(m.p0, m.p1, 60))
        ok = (pts[:, 0] >= 1) & (pts[:, 0] < w - 1) & (pts[:, 1] >= 1) & (pts[:, 1] < h - 1)
        if ok.sum() < 10:
            continue
        d = dist[np.round(pts[ok, 1]).astype(int), np.round(pts[ok, 0]).astype(int)]
        out[m.name] = float(np.median(d))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--step", type=float, default=28.0)
    parser.add_argument("--max", type=int, default=50, dest="max_frames")
    args = parser.parse_args()

    model = load_model(str(args.weights))
    args.out.mkdir(parents=True, exist_ok=True)

    corners_m = np.array([[-HW, -HL], [HW, -HL], [HW, HL], [-HW, HL]])
    rows = []
    reference: np.ndarray | None = None
    for i, (t, frame) in enumerate(iter_frames(str(args.video), step_s=args.step)):
        if i >= args.max_frames:
            break
        kps = predict_keypoints(model, frame)
        peaks = []
        fit = fit_homography(kps)
        n_valid = sum(p is not None for p in kps)
        row: dict = {"t_s": t, "keypoints_valid": n_valid}
        if fit is None:
            row["usable"] = False
            rows.append(row)
            print(f"t={t:7.1f} kps={n_valid:2d}/14 -> no fit")
            continue
        H, inliers, rms = fit
        # measurement only (not detection): the classical mask is the yardstick
        from tennis_analytics.court.lines import court_line_mask

        lmask = court_line_mask(frame)
        dist = distance_map(lmask)
        errs = marking_errors(H, dist)
        corners = project(H, corners_m)
        drift = None
        if reference is None:
            reference = corners
        else:
            drift = np.linalg.norm(corners - reference, axis=1).round(1).tolist()
        row.update(
            {
                "usable": True,
                "inliers": len(inliers),
                "fit_rms_px": round(rms, 2),
                "marking_median_px": {k: round(v, 1) for k, v in errs.items()},
                "corners": corners.round(1).tolist(),
                "corner_drift_px": drift,
            }
        )
        rows.append(row)
        in_frame = [round(i) for i in inliers]
        print(
            f"t={t:7.1f} kps={n_valid:2d}/14 inl={len(inliers):2d} rms={rms:5.1f} "
            f"near_sv={errs.get('service_near', float('nan')):5.1f} far_sv={errs.get('service_far', float('nan')):5.1f} "
            f"far_base={errs.get('baseline_far', float('nan')):5.1f} drift={drift}"
        )
        if i % 5 == 0:
            overlay = frame.copy()
            for m in court_markings():
                p = project(H, sample_segment(m.p0, m.p1, 2))
                cv2.line(overlay, tuple(p[0].round().astype(int)), tuple(p[1].round().astype(int)), (0, 255, 0), 2)
            for p in kps:
                if p is not None:
                    cv2.circle(overlay, tuple(np.round(p).astype(int)), 6, (0, 0, 255), 2)
            cv2.imwrite(str(args.out / f"overlay_t{int(t)}.png"), overlay)

    usable = [r for r in rows if r["usable"]]
    summary = {
        "video": str(args.video),
        "model": "TennisCourtDetector pretrained (no finetune, no refine)",
        "frames": len(rows),
        "usable": len(usable),
        "usable_rate": round(len(usable) / max(len(rows), 1), 3),
        "median_fit_rms_px": round(float(np.median([r["fit_rms_px"] for r in usable])), 2) if usable else None,
        "median_inliers": int(np.median([r["inliers"] for r in usable])) if usable else None,
        "per_frame": rows,
    }
    (args.out / "stagea.json").write_text(json.dumps(summary, indent=2))
    print(f"summary: {args.out / 'stagea.json'}")
    print(f"usable rate: {summary['usable_rate']} median inliers: {summary['median_inliers']} median rms: {summary['median_fit_rms_px']} px")


if __name__ == "__main__":
    main()

# --- Stage A record (2026-11-19) -------------------------------------------------
# Reproduce with a SEPARATE venv (torch CPU only; not a project dependency):
#   uv venv /tmp/opencode/stagea/.venv-tf
#   uv pip install --python <venv> "torch==2.5.*" --index-url \
#       https://download.pytorch.org/whl/cpu
#   uv pip install --python <venv> opencv-python-headless scipy
# Weights: TennisCourtDetector pretrained (42 MB, not committed):
#   gdown 1f-Co64ehgq4uddcQm1aFBDtbnyZhQvgG -O court_weights.pth
# Repo (architecture only, no LICENSE file in it):
#   github.com/yastrebksv/TennisCourtDetector
#
# Result: the pretrained broadcast-tennis model is NOT applicable as-is.
#   sample1 (near view):  0/14 keypoints ever respond (training filtered to
#           frames with all 14 points visible; our near view crops them).
#   sample2 (wide view):  13-14/14 keypoints respond confidently (peak 1.0),
#           but they land 17-123 px off any white line (4K scale), giving
#           30-107 px marking error, vs 0-12 px for the classical fit.
#   Peak strength is not evidence of correctness on this domain.
