"""Quick probe: MoveNet MultiPose Lightning tflite, person-box coverage only.

Runs the NMS-bundled multipose lite model (input resized; output [1, 6, 56]
= 17 keypoints (y, x, score) + box y_min,x_min,y_max,x_max normalized +
person score) on the 20 ground-truth frames and reports how many truth
contact points fall inside a detected person box (same 5% bbox padding rule
as evaluate.py). Throwaway — nothing here enters the package.

Run from the repo root with the s2_b venv:
  PYTHONPATH=. spikes/s2_b/.venv/bin/python spikes/s2_b/multipose_probe.py
"""

import time
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

from tennis_analytics.io.video import frame_at
from tennis_analytics.pose.evaluate import BBOX_EXPAND_RATIO
from tennis_analytics.pose.feet_annotation import load_feet_annotation

MODEL = "weights/movenet_multipose_lightning_fp16.tflite"
NUM_KEYPOINTS = 17


def run(interp: Interpreter, frame_bgr: np.ndarray, size: tuple[int, int]):
    h_src, w_src = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = size
    inp = cv2.resize(rgb, (w, h))
    input_details = interp.get_input_details()[0]
    if tuple(input_details["shape"][1:3]) != (h, w):
        interp.resize_tensor_input(input_details["index"], (1, h, w, 3))
        interp.allocate_tensors()
        input_details = interp.get_input_details()[0]
    interp.set_tensor(input_details["index"], inp[None, ...])
    interp.invoke()
    out = np.asarray(interp.get_tensor(interp.get_output_details()[0]["index"]))
    persons = []
    sx, sy = w_src / w, h_src / h
    for row in out[0]:
        y0 = float(row[51]) * h * sy
        x0 = float(row[52]) * w * sx
        y1 = float(row[53]) * h * sy
        x1 = float(row[54]) * w * sx
        person_score = float(row[55])
        if y1 <= y0 or x1 <= x0:
            continue
        persons.append((x0, y0, x1, y1, person_score))
    return persons


def main() -> None:
    interp = Interpreter(model_path=MODEL)
    interp.allocate_tensors()
    for name in ("sample1-near-1080p60.mp4", "sample2-wide-2160p60.mp4"):
        video = Path("datasets/samples") / name
        anns = [
            a
            for p in sorted(Path("datasets/annotations/feet").glob("*.json"))
            if (a := load_feet_annotation(p)).video == name
        ]
        for size in ((192, 192), (256, 256), (384, 384), (448, 448), (512, 512)):
            covered = {0.05: 0, 0.1: 0, 0.3: 0}
            total = 0
            lat = []
            persons_per_frame = []
            for ann in anns:
                frame = frame_at(video, ann.frame_time_s)
                t0 = time.perf_counter()
                persons = run(interp, frame, size)
                lat.append((time.perf_counter() - t0) * 1000.0)
                persons_per_frame.append(len(persons))
                for player in ann.players:
                    total += 1
                    u, v = player.contact_px
                    for thr in (0.05, 0.1, 0.3):
                        for x0, y0, x1, y1, score in persons:
                            if score < thr:
                                continue
                            pad = BBOX_EXPAND_RATIO * (y1 - y0)
                            if x0 - pad <= u <= x1 + pad and y0 - pad <= v <= y1 + pad:
                                covered[thr] += 1
                                break
            print(
                f"{name[:8]} size={size[0]}: カバー thr0.05 {covered[0.05]}/{total} "
                f"thr0.1 {covered[0.1]}/{total} thr0.3 {covered[0.3]}/{total} "
                f"フレーム中央値 {np.median(lat):.0f} ms"
            )


if __name__ == "__main__":
    main()
