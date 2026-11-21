"""Feasibility probe: tiled (grid) detection for spike B on 1080p/4K frames.

Reuses the decoding/NMS/landmark functions of spikes.s2_b.torchfree_backend,
but feeds each grid tile through the 224px detector instead of the whole
frame. Reports truth-contact coverage and per-frame latency on the annotated
20 frames. Throwaway — nothing here enters the repository.
"""

import time
from pathlib import Path

import cv2
import numpy as np

from spikes.s2_b.torchfree_backend import (
    ANKLE_PRESENT_CONF,
    LANDMARK_SIZE,
    PRESENCE_THRESHOLD,
    TorchFreeBackend,
    _letterbox,
    _remove_letterbox,
    crop_matrix,
    decode_detector,
    roi_from_keypoints,
    weighted_nms,
)
from tennis_analytics.io.video import frame_at
from tennis_analytics.pose.contact import estimate_contact
from tennis_analytics.pose.evaluate import BBOX_EXPAND_RATIO
from tennis_analytics.pose.feet_annotation import load_feet_annotation


def detect_tiled(backend: TorchFreeBackend, frame_bgr, grid: int, overlap: float = 0.15):
    h, w = frame_bgr.shape[:2]
    step_x = w * (1.0 - overlap) / grid
    step_y = h * (1.0 - overlap) / grid
    all_boxes, all_scores, all_kps = [], [], []
    for gy in range(grid):
        for gx in range(grid):
            x0 = int(max(0, min(w - 64, round(gx * step_x))))
            y0 = int(max(0, min(h - 64, round(gy * step_y))))
            x1 = int(min(w, x0 + w * (1.0 - overlap) + 1))
            y1 = int(min(h, y0 + h * (1.0 - overlap) + 1))
            tile = frame_bgr[y0:y1, x0:x1]
            if tile.shape[0] < 64 or tile.shape[1] < 64:
                continue
            tensor, scale, pad_left, pad_top = _letterbox(tile)
            boxes, scores, kps = decode_detector(
                *backend._invoke(backend._detector, {backend._det_input: tensor[None, ...]})[:2],
                backend._anchors,
            )
            for box, kp in zip(boxes, kps):
                # normalized yxyy inside letterboxed tile -> full-frame pixels
                y_min = _remove_letterbox(box[0], scale, pad_top) + y0
                x_min = _remove_letterbox(box[1], scale, pad_left) + x0
                y_max = _remove_letterbox(box[2], scale, pad_top) + y0
                x_max = _remove_letterbox(box[3], scale, pad_left) + x0
                all_boxes.append(np.array([y_min, x_min, y_max, x_max], np.float32))
                kp_px = np.stack(
                    [
                        np.array(
                            [
                                _remove_letterbox(kp[k][0], scale, pad_left) + x0,
                                _remove_letterbox(kp[k][1], scale, pad_top) + y0,
                            ]
                        )
                        for k in range(4)
                    ]
                )
                all_kps.append(kp_px)
            all_scores.extend(scores)
    if not all_boxes:
        return []
    merged = weighted_nms(all_boxes, all_scores, all_kps)
    observations = []
    for box, score, kps in merged:
        center, side_px, rotation = roi_from_keypoints(kps[0], kps[1])
        if side_px < 8.0:
            continue
        forward = crop_matrix(center, side_px, rotation)
        crop = cv2.warpAffine(
            frame_bgr,
            cv2.invertAffineTransform(forward),
            (LANDMARK_SIZE, LANDMARK_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        landmark_out = backend._invoke(backend._landmarker, {backend._land_input: rgb[None, ...]})
        presence = float(np.asarray(landmark_out[1]).reshape(-1)[0])
        if presence < PRESENCE_THRESHOLD:
            continue
        flat = np.asarray(landmark_out[0]).reshape(-1)
        landmarks = flat[: 33 * 5].reshape(33, 5)
        x_norm = landmarks[:, 0] / LANDMARK_SIZE
        y_norm = landmarks[:, 1] / LANDMARK_SIZE
        visibility = 1.0 / (1.0 + np.exp(-landmarks[:, 3]))
        homogeneous = np.stack(
            [x_norm * LANDMARK_SIZE, y_norm * LANDMARK_SIZE, np.ones_like(x_norm)], axis=1
        )
        image_xy = homogeneous @ forward.T
        ankles = [
            (float(image_xy[i, 0]), float(image_xy[i, 1]))
            for i in (27, 28)
            if visibility[i] >= ANKLE_PRESENT_CONF
        ]
        xs, ys = image_xy[:, 0], image_xy[:, 1]
        body_height = float(ys.max() - ys.min())
        person_bottom = float(ys.max()) + 0.04 * body_height
        margin = 0.05 * body_height
        bbox = (float(xs.min()) - margin, float(ys.min()), float(xs.max()) + margin, person_bottom)
        estimate = estimate_contact(frame_bgr, ankles, person_bottom)
        observations.append((bbox, estimate.px, float(score)))
    return observations


def main() -> None:
    backend = TorchFreeBackend()
    for grid in (2, 3):
        for name in ("sample1-near-1080p60.mp4", "sample2-wide-2160p60.mp4"):
            video = Path("datasets/samples") / name
            anns = [
                a
                for p in sorted(Path("datasets/annotations/feet").glob("*.json"))
                if (a := load_feet_annotation(p)).video == name
            ]
            covered = total = 0
            lat = []
            for ann in anns:
                frame = frame_at(video, ann.frame_time_s)
                t0 = time.perf_counter()
                obs = detect_tiled(backend, frame, grid)
                lat.append((time.perf_counter() - t0) * 1000.0)
                for player in ann.players:
                    total += 1
                    u, v = player.contact_px
                    for bbox, contact_px, _ in obs:
                        pad = BBOX_EXPAND_RATIO * (bbox[3] - bbox[1])
                        if (
                            bbox[0] - pad <= u <= bbox[2] + pad
                            and bbox[1] - pad <= v <= bbox[3] + pad
                        ):
                            covered += 1
                            break
            print(
                f"grid {grid}x{grid} {name[:8]}: カバー {covered}/{total} "
                f"フレーム中央値 {np.median(lat):.0f} ms 観測/フレーム 平均 {len(obs) if lat else 0:.1f}"
            )


if __name__ == "__main__":
    main()
