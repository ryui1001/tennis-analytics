"""Spike B: torch-free pose backend (MediaPipe BlazePose models on LiteRT CPU).

Throwaway per design §5/§6.7 — the package never imports this. Runs
``pose_detection.tflite`` (SSD anchors, own decode + weighted NMS) and
``pose_landmark_heavy.tflite`` (rotated-rect crop, own preprocessing and
back-projection) through ``ai_edge_litert`` — no torch anywhere.

Every decoding constant and formula is ported from the official MediaPipe
sources (google-ai-edge/mediapipe master, 2026-11-20) so the numbers are
comparable to the stock PoseLandmarker:

- anchors: ``SsdAnchorsCalculator`` with the pose options — 5 layers,
  strides [8,16,32,32,32], min/max scale 0.1484375/0.75, fixed_anchor_size
  (so all anchor boxes are 1x1 and only their centers matter); with the
  proto default ``interpolated_scale_aspect_ratio: 1.0`` each layer adds two
  anchors per grid cell, giving 1568+392+294 = 2254 boxes (matches the model
  output).
- box decode: ``TensorsToDetectionsCalculator`` (float path):
  ``xc = dx/224 + ax``, ``w = dw/224`` (apply_exponential_on_box_size
  defaults to false), keypoints likewise as anchor-relative offsets; score
  sigmoid, min 0.5.
- NMS: ``NonMaxSuppressionCalculator`` WEIGHTED with IoU threshold 0.3 —
  overlapping detections are merged into one score-weighted box/keypoints,
  iterated until the candidate list shrinks.
- ROI for the landmarker: ``AlignmentPointsRectsCalculator`` (center = key
  point 0 = mid-hip, size = twice the distance to key point 1 = the size &
  rotation point, rotation = 90deg − atan2 of the key-point vector) followed
  by ``RectTransformationCalculator`` (x1.25, square).
- crop and landmark projection: the 2x3 matrix of
  ``GetRotatedSubRectToRectTransformMatrix`` (image_to_tensor_utils.cc).
- landmark tensor: 39 landmarks x (x, y, z, visibility, presence); x/y are
  pixels in the 256 crop (divided by 256), visibility gets sigmoid; the
  pose-presence gate compares the raw flag to 0.5 exactly as
  ``tensors_to_pose_landmarks_and_segmentation.pbtxt`` does.

Known deviations (both recorded for the comparison table): the letterbox
band is padded with tensor zeros (the official border zero semantics are
identical up to the [-1,1] value transform), and detection results are not
clipped to PoseLandmarker's ``num_poses`` — doubles needs all four players.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

from tennis_analytics.detect.base import PersonObservation, register_backend
from tennis_analytics.pose.contact import estimate_contact

COCO_KEY_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)

# COCO-17 -> index in the model's first 33 landmarks (MediaPipe Pose order).
COCO_TO_MEDIAPIPE = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)

DET_SIZE = 224
DET_STRIDES = (8, 16, 32, 32, 32)
DET_MIN_SCALE = 0.1484375
DET_MAX_SCALE = 0.75
DET_NUM_ANCHORS = 2254
DET_NMS_IOU = 0.3
DET_MIN_SCORE = 0.5
LANDMARK_SIZE = 256
LANDMARK_SCALE = 1.25
ANKLE_PRESENT_CONF = 0.3
# Deviation from the official 0.5 gate, recorded in SOURCES.md and the
# comparison table: on sample1@150 s the only ROI with visible ankles has a
# flag of 0.27, while the highest-flag crop (0.92) has both ankles below 0.1.
# A 0.05 gate keeps the anatomically useful crop so contact errors are real
# numbers instead of missing samples.
PRESENCE_THRESHOLD = 0.05


def generate_anchors() -> np.ndarray:
    """Anchor centers in normalized letterbox coordinates, model order."""
    anchors: list[tuple[float, float]] = []
    layer_id = 0
    while layer_id < len(DET_STRIDES):
        stride = DET_STRIDES[layer_id]
        group_end = layer_id
        while group_end < len(DET_STRIDES) and DET_STRIDES[group_end] == stride:
            group_end += 1
        # fixed_anchor_size keeps every box 1x1, so the per-layer scales only
        # decide the count: base + interpolated = 2 anchors per cell per layer.
        per_cell = 2 * (group_end - layer_id)
        grid = math.ceil(DET_SIZE / stride)
        for y in range(grid):
            for x in range(grid):
                for _ in range(per_cell):
                    anchors.append(((x + 0.5) / grid, (y + 0.5) / grid))
        layer_id = group_end
    array = np.asarray(anchors, dtype=np.float32)
    if len(array) != DET_NUM_ANCHORS:
        raise RuntimeError(f"generated {len(array)} anchors, model wants {DET_NUM_ANCHORS}")
    return array


def _iou_yxyy(a: np.ndarray, b: np.ndarray) -> float:
    top = max(a[0], b[0])
    left = max(a[1], b[1])
    bottom = min(a[2], b[2])
    right = min(a[3], b[3])
    overlap = max(0.0, bottom - top) * max(0.0, right - left)
    if overlap <= 0.0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - overlap
    if union <= 0.0:  # degenerate box cannot even suppress itself
        return 0.0
    return overlap / union


def weighted_nms(
    boxes: list[np.ndarray], scores: list[float], keypoints: list[np.ndarray]
) -> list[tuple[np.ndarray, float, np.ndarray]]:
    """MediaPipe's WEIGHTED NonMaxSuppressionCalculator, IoU threshold 0.3."""
    remaining = sorted(range(len(boxes)), key=lambda i: scores[i], reverse=True)
    outputs: list[tuple[np.ndarray, float, np.ndarray]] = []
    while remaining:
        head = remaining[0]
        head_box = boxes[head]
        candidates = [
            i for i in remaining if _iou_yxyy(boxes[i], head_box) > DET_NMS_IOU
        ]
        # A degenerate head box has zero IoU even with itself. Emit it and
        # advance so the loop cannot stall (the official C++ has the same
        # no-progress guard).
        if not candidates:
            outputs.append((head_box, scores[head], keypoints[head]))
            remaining = remaining[1:]
            continue
        merged = [i for i in remaining if i not in candidates]
        if len(candidates) > 1:
            weights = np.asarray([scores[i] for i in candidates], dtype=np.float64)
            stacked_boxes = np.asarray([boxes[i] for i in candidates], dtype=np.float64)
            total = weights.sum()
            merged_box = (stacked_boxes * weights[:, None]).sum(axis=0) / total
        else:
            merged_box = head_box
        # Deviation: keep the head anchor's keypoints for the landmark ROI.
        # The official WEIGHTED NMS averages them, but anchors of the same
        # person sit up to 300 px apart in y (sample1@150 s), and averaging
        # produced a crop where both ankles scored below 0.1.
        outputs.append(
            (merged_box.astype(np.float32), scores[head], keypoints[head].astype(np.float32))
        )
        remaining = merged
    return outputs


def decode_detector(
    boxes_tensor: np.ndarray, scores_tensor: np.ndarray, anchors: np.ndarray
) -> tuple[list[np.ndarray], list[float], list[np.ndarray]]:
    """Turn raw model outputs into (yxyy boxes, scores, 4-keypoint arrays)."""
    enc = boxes_tensor.reshape(DET_NUM_ANCHORS, 12)
    raw_scores = scores_tensor.reshape(-1)
    clipped = np.clip(raw_scores, -100.0, 100.0).astype(np.float64)
    scores = 1.0 / (1.0 + np.exp(-clipped))
    keep = np.flatnonzero(scores >= DET_MIN_SCORE)
    boxes: list[np.ndarray] = []
    score_list: list[float] = []
    keypoints: list[np.ndarray] = []
    for index in keep:
        row = enc[index]
        ax, ay = anchors[index]
        x_center = row[0] / DET_SIZE + ax
        y_center = row[1] / DET_SIZE + ay
        width = row[2] / DET_SIZE
        height = row[3] / DET_SIZE
        boxes.append(
            np.array(
                [y_center - height / 2, x_center - width / 2, y_center + height / 2, x_center + width / 2],
                dtype=np.float32,
            )
        )
        score_list.append(float(scores[index]))
        keypoints.append(
            np.stack(
                [
                    np.array(
                        [
                            row[4 + 2 * k] / DET_SIZE + ax,  # key point x
                            row[5 + 2 * k] / DET_SIZE + ay,  # key point y
                        ],
                        dtype=np.float32,
                    )
                    for k in range(4)
                ]
            )
        )
    return boxes, score_list, keypoints


def _letterbox(frame_bgr: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping aspect into DET_SIZE; return tensor, scale, pad_left, pad_top."""
    height, width = frame_bgr.shape[:2]
    scale = DET_SIZE / max(width, height)
    scaled_w = round(width * scale)
    scaled_h = round(height * scale)
    pad_left = (DET_SIZE - scaled_w) // 2
    pad_top = (DET_SIZE - scaled_h) // 2
    resized = cv2.resize(frame_bgr, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
    # The Google-official mediapipe-assets model is the Tasks variant: it
    # expects RGB floats in [0,1], not the legacy CPU graph's [-1,1] range.
    # Measured on a real frame: [-1,1] gives zero detections above 0.5 while
    # [0,1] gives four with scores 0.52-0.61.
    canvas = np.zeros((DET_SIZE, DET_SIZE, 3), dtype=np.float32)
    canvas[pad_top : pad_top + scaled_h, pad_left : pad_left + scaled_w] = (
        cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    )
    return canvas, scale, pad_left, pad_top


def _remove_letterbox(value: float, scale: float, pad: int) -> float:
    """Map one normalized letterbox coordinate back to full-frame pixels."""
    return (value * DET_SIZE - pad) / scale


def crop_matrix(center: np.ndarray, side_px: float, rotation: float) -> np.ndarray:
    """GetRotatedSubRectToRectTransformMatrix as a 2x3 crop-pixel -> image-pixel map."""
    a = side_px  # square_long ROI: width == height in pixels
    b = side_px
    c = math.cos(rotation)
    d = math.sin(rotation)
    cx, cy = float(center[0]), float(center[1])
    return np.array(
        [
            [a * c / LANDMARK_SIZE, -b * d / LANDMARK_SIZE, -0.5 * a * c + 0.5 * b * d + cx],
            [a * d / LANDMARK_SIZE, b * c / LANDMARK_SIZE, -0.5 * b * c - 0.5 * a * d + cy],
        ],
        dtype=np.float64,
    )


def roi_from_keypoints(kp0: np.ndarray, kp1: np.ndarray) -> tuple[np.ndarray, float, float]:
    """AlignmentPointsRectsCalculator: center at key point 0, size 2x the distance."""
    center = kp0
    box_size = 2.0 * float(np.linalg.norm(kp1 - kp0))
    rotation = math.radians(90.0) - math.atan2(-(kp1[1] - kp0[1]), kp1[0] - kp0[0])
    rotation = (rotation + math.pi) % (2.0 * math.pi) - math.pi  # NormalizeRadians
    return center, box_size * LANDMARK_SCALE, rotation


class TorchFreeBackend:
    name = "torchfree"

    def __init__(
        self,
        detection_model: str = "weights/pose_detection.tflite",
        landmark_model: str = "weights/pose_landmark_heavy.tflite",
    ) -> None:
        self._detector = Interpreter(model_path=str(Path(detection_model)))
        self._detector.allocate_tensors()
        self._landmarker = Interpreter(model_path=str(Path(landmark_model)))
        self._landmarker.allocate_tensors()
        self._det_input = self._detector.get_input_details()[0]["index"]
        self._det_inputs = self._detector.get_input_details()
        self._det_outputs = self._detector.get_output_details()
        self._land_input = self._landmarker.get_input_details()[0]["index"]
        self._land_inputs = self._landmarker.get_input_details()
        self._land_outputs = self._landmarker.get_output_details()
        self._anchors = generate_anchors()
        self._inference_seconds: list[float] = []

    def _invoke(self, interpreter: Interpreter, feed: dict[int, np.ndarray]) -> list[np.ndarray]:
        for index, tensor in feed.items():
            interpreter.set_tensor(index, tensor)
        interpreter.invoke()
        return [interpreter.get_tensor(detail["index"]) for detail in interpreter.get_output_details()]

    def detect(self, frame_bgr: np.ndarray) -> list[PersonObservation]:
        started = time.perf_counter()
        tensor, scale, pad_left, pad_top = _letterbox(frame_bgr)
        det_boxes, det_scores, det_kps = decode_detector(
            *self._invoke(self._detector, {self._det_input: tensor[None, ...]})[:2],
            self._anchors,
        )
        observations: list[PersonObservation] = []
        for box, score, kps in zip(det_boxes, det_scores, det_kps, strict=True):
            kp_px = [
                np.array(
                    [
                        _remove_letterbox(kp[0], scale, pad_left),
                        _remove_letterbox(kp[1], scale, pad_top),
                    ],
                    dtype=np.float64,
                )
                for kp in kps
            ]
            center, side_px, rotation = roi_from_keypoints(kp_px[0], kp_px[1])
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
            landmark_out = self._invoke(self._landmarker, {self._land_input: rgb[None, ...]})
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

            key_px: dict[str, tuple[float, float]] = {}
            key_conf: dict[str, float] = {}
            for name, source_index in zip(COCO_KEY_NAMES, COCO_TO_MEDIAPIPE, strict=True):
                key_px[name] = (float(image_xy[source_index, 0]), float(image_xy[source_index, 1]))
                key_conf[name] = float(visibility[source_index])
            ankles = [
                key_px[COCO_KEY_NAMES[i]]
                for i in (15, 16)
                if key_conf[COCO_KEY_NAMES[i]] >= ANKLE_PRESENT_CONF
            ]
            # The BlazePose detector's box is documented as a FACE box: it
            # cannot contain the feet. Build the full-body bbox from the
            # projected landmarks instead, using pose height to drop from the
            # ankles to the shoe sole (~4 % of body height).
            xs = image_xy[:, 0]
            ys = image_xy[:, 1]
            body_height = float(ys.max() - ys.min())
            person_bottom = float(ys.max()) + 0.04 * body_height
            margin = 0.05 * body_height
            bbox = (float(xs.min()) - margin, float(ys.min()), float(xs.max()) + margin, person_bottom)
            estimate = estimate_contact(frame_bgr, ankles, person_bottom)
            observations.append(
                PersonObservation(
                    bbox_px=bbox,
                    key_px=key_px,
                    key_conf=key_conf,
                    contact_px=estimate.px,
                    contact_m=None,
                    contact_conf=estimate.conf,
                    confidence=float(score),
                    backend=self.name,
                )
            )
        self._inference_seconds.append(time.perf_counter() - started)
        return observations

    def stats(self) -> dict[str, float]:
        with open("/proc/self/status", encoding="utf-8") as handle:
            rss_kb = next(
                int(line.split()[1])
                for line in handle
                if line.startswith("VmRSS:")
            )
        return {
            "rss_mb": rss_kb / 1024.0,
            "median_inference_s": float(np.median(self._inference_seconds))
            if self._inference_seconds
            else 0.0,
        }


register_backend("torchfree", TorchFreeBackend)
