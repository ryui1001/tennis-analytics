"""Two-stage Ultralytics person detection + cropped pose estimation backend.

Person detection runs first at high resolution (``yolo11n.pt``, ``imgsz=1920``)
so far-side players are never dropped by pose-head interference. Each detected
person is then cropped and batched through ``yolo11n-pose.pt`` to extract
ankle keypoints; when ankles are unavailable, contact falls back to the bbox
bottom-center so the player detection is preserved.

Import this module explicitly (``--backend-module tennis_analytics.detect.yolo_pose``)
so callers that only do geometry or court calibration never pay torch's import cost.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from tennis_analytics.detect.base import (
    PersonObservation,
    bbox_bottom_center,
    register_backend,
)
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

ANKLE_INDICES = (15, 16)
# Re-encoded 30fps frames push true ankles below the old 0.3 gate (sample1
# t=151.0 label 3 fell to the bbox bottom). A 0.2-0.3 ankle still points at
# the sole; the bbox bottom is a worse guess, so accept them for contact.
ANKLE_PRESENT_CONF = 0.2
ANKLE_SOLE_OFFSET_RATIO = 0.06
BBOX_FALLBACK_CONTACT_CONF = 0.3
GPU_MEMORY_CAP_BYTES = 3 * 1024**3

_CROP_PAD_X = 0.20
_CROP_PAD_TOP = 0.10
_CROP_PAD_BOTTOM = 0.15


def _import_torch() -> Any:
    import torch

    return torch


def _ensure_cuda_cap() -> str:
    """Cap per-process CUDA memory at 3 GB and return ``'cuda'`` or ``'cpu'``."""
    torch = _import_torch()
    if not torch.cuda.is_available():
        return "cpu"
    total = torch.cuda.get_device_properties(0).total_memory
    fraction = min(1.0, GPU_MEMORY_CAP_BYTES / total)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    return "cuda"


def _load_models(
    det_weights: str, pose_weights: str, device: str
) -> tuple[Any, Any]:
    from ultralytics import YOLO

    det_model = YOLO(det_weights)
    pose_model = YOLO(pose_weights)
    if device == "cuda":
        torch = _import_torch()
        try:
            det_model.to("cuda")
            pose_model.to("cuda")
        except torch.cuda.OutOfMemoryError:
            det_model.to("cpu")
            pose_model.to("cpu")
    return det_model, pose_model


def _run_detection(
    det_model: Any, frame_bgr: np.ndarray, imgsz: int, conf: float
) -> list[dict[str, Any]]:
    """Run person-only detection (COCO class 0) and return raw bboxes + confs."""
    results = det_model.predict(
        frame_bgr, imgsz=imgsz, conf=conf, classes=[0], verbose=False
    )
    detections: list[dict[str, Any]] = []
    for result in results:
        boxes = result.boxes
        for idx in range(len(boxes)):
            x0, y0, x1, y1 = (float(v) for v in boxes.xyxy[idx][:4])
            detections.append(
                {"bbox": (x0, y0, x1, y1), "conf": float(boxes.conf[idx])}
            )
    return detections


def _run_crop_pose_batch(
    pose_model: Any, crops: Sequence[np.ndarray], imgsz: int
) -> list[np.ndarray | None]:
    """Run pose estimation on a batch of person crops, returning (17, 3) arrays."""
    if not crops:
        return []
    results = pose_model.predict(list(crops), imgsz=imgsz, conf=0.1, verbose=False)
    outputs: list[np.ndarray | None] = []
    for result in results:
        if result.keypoints is not None and len(result.keypoints.data) > 0:
            outputs.append(result.keypoints.data[0].cpu().numpy())
        else:
            outputs.append(None)
    return outputs


def _crop_box(
    bbox: tuple[float, float, float, float], frame_shape: tuple[int, ...]
) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    x0, y0, x1, y1 = bbox
    bw, bh = x1 - x0, y1 - y0
    cx0 = max(0, int(x0 - _CROP_PAD_X * bw))
    cy0 = max(0, int(y0 - _CROP_PAD_TOP * bh))
    cx1 = min(width, int(x1 + _CROP_PAD_X * bw))
    cy1 = min(height, int(y1 + _CROP_PAD_BOTTOM * bh))
    return cx0, cy0, max(cx0 + 1, cx1), max(cy0 + 1, cy1)


def _project_keypoints(
    kps: Any, *, cx0: int, cy0: int
) -> tuple[dict[str, tuple[float, float]], dict[str, float]]:
    """Map crop-frame keypoints to full-frame pixels (empty when no pose)."""
    key_px: dict[str, tuple[float, float]] = {}
    key_conf: dict[str, float] = {}
    if kps is not None:
        for key_idx, key_name in enumerate(COCO_KEY_NAMES):
            px, py, conf = (float(v) for v in kps[key_idx][:3])
            key_px[key_name] = (cx0 + px, cy0 + py)
            key_conf[key_name] = conf
    return key_px, key_conf


def _sole_contact(
    frame_bgr: np.ndarray,
    key_px: dict[str, tuple[float, float]],
    key_conf: dict[str, float],
    bbox: tuple[float, float, float, float],
) -> tuple[tuple[float, float], float]:
    """Ground contact from visible ankles, else the bbox bottom fallback."""
    x0, y0, x1, y1 = bbox
    ankles = [
        key_px[COCO_KEY_NAMES[i]]
        for i in ANKLE_INDICES
        if key_conf.get(COCO_KEY_NAMES[i], 0.0) >= ANKLE_PRESENT_CONF
    ]
    if ankles:
        mean_ankle_y = sum(py for _, py in ankles) / len(ankles)
        sole_y = min(y1, mean_ankle_y + ANKLE_SOLE_OFFSET_RATIO * (y1 - y0))
        est = estimate_contact(frame_bgr, ankles, sole_y)
        return est.px, est.conf
    return bbox_bottom_center(bbox), BBOX_FALLBACK_CONTACT_CONF


class YoloPoseBackend:
    """Two-stage YOLO person detector + cropped pose estimator."""

    name = "yolo_pose"

    def __init__(
        self,
        det_weights: str = "weights/yolo11s.pt",
        pose_weights: str = "weights/yolo11s-pose.pt",
        det_imgsz: int = 1920,
        pose_imgsz: int = 320,
        det_conf: float = 0.25,
    ) -> None:
        self._det_imgsz = det_imgsz
        self._pose_imgsz = pose_imgsz
        self._det_conf = det_conf
        self._device = _ensure_cuda_cap()
        self._det_model, self._pose_model = _load_models(
            det_weights, pose_weights, self._device
        )

    def detect(self, frame_bgr: np.ndarray) -> list[PersonObservation]:
        detections = _run_detection(
            self._det_model, frame_bgr, self._det_imgsz, self._det_conf
        )
        if not detections:
            return []

        crop_rects = [_crop_box(det["bbox"], frame_bgr.shape) for det in detections]
        crops = [frame_bgr[cy0:cy1, cx0:cx1] for cx0, cy0, cx1, cy1 in crop_rects]
        pose_rows = _run_crop_pose_batch(self._pose_model, crops, self._pose_imgsz)

        observations: list[PersonObservation] = []
        for det, (cx0, cy0, _, _), kps in zip(
            detections, crop_rects, pose_rows, strict=True
        ):
            key_px, key_conf = _project_keypoints(kps, cx0=cx0, cy0=cy0)
            contact_px, contact_conf = _sole_contact(frame_bgr, key_px, key_conf, det["bbox"])

            observations.append(
                PersonObservation(
                    bbox_px=det["bbox"],
                    key_px=key_px,
                    key_conf=key_conf,
                    contact_px=contact_px,
                    contact_m=None,
                    contact_conf=contact_conf,
                    confidence=float(det["conf"]),
                    backend=self.name,
                )
            )
        return observations

    def stats(self) -> dict[str, float]:
        try:
            torch = _import_torch()
            peak_mb = (
                torch.cuda.max_memory_allocated() / 1024**2
                if torch.cuda.is_available()
                else 0.0
            )
        except ImportError:
            peak_mb = 0.0
        return {"peak_gpu_mb": float(peak_mb)}


register_backend("yolo_pose", YoloPoseBackend)
