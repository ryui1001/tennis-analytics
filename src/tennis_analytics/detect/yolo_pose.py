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
from pathlib import Path
from typing import Any

import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.geometry import HALF_LENGTH_M, HALF_WIDTH_M
from tennis_analytics.court.project import to_court_meters
from tennis_analytics.detect.base import (
    PersonObservation,
    bbox_bottom_center,
    register_backend,
)
from tennis_analytics.pose.contact import estimate_contact
from tennis_analytics.pose.evaluate import COURT_MARGIN_X_M, COURT_MARGIN_Y_M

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
SOLE_EXTRAPOLATION_CONF = 0.22
"""Confidence for a ground contact fitted from upper-body joints.

When the bbox bottom is cut off by the frame edge the bottom centre is not a
sole, and no ankle is trusted; the visible knee/hip/shoulder joints still
say where the ground line is, but only as a low-confidence extrapolation.
"""

_FRAME_BOTTOM_SOLE_MARGIN_PX = 4.0
"""How close to the frame's bottom edge counts as the bbox being clipped."""

_JOINT_STAND_HEIGHT_M = {
    "left_shoulder": 1.42,
    "right_shoulder": 1.42,
    "left_hip": 0.93,
    "right_hip": 0.93,
    "left_knee": 0.50,
    "right_knee": 0.50,
}
"""Metres above the sole each joint sits at, for a standing adult."""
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


def _resolve_weights_path(weights: str) -> str:
    """A path Ultralytics can open, resolving repo-relative names robustly.

    Relative names are tried against the working directory first and then
    against the repository root, so a script launched from anywhere finds
    ``weights/yolo11s.pt``. An unknown name is returned unchanged so
    Ultralytics can still resolve its own model aliases (``yolo11n.pt``).
    """
    path = Path(weights).expanduser()
    if path.is_file():
        return str(path.resolve())
    candidate = Path(__file__).resolve().parents[3] / weights
    if candidate.is_file():
        return str(candidate)
    return weights


def _is_engine(weights: str) -> bool:
    """True for a TensorRT engine path, which already lives on the GPU."""
    return str(weights).lower().endswith(".engine")


def _load_models(
    det_weights: str, pose_weights: str, device: str
) -> tuple[Any, Any]:
    from ultralytics import YOLO

    det_model = YOLO(_resolve_weights_path(det_weights))
    pose_model = YOLO(_resolve_weights_path(pose_weights))
    if device == "cuda":
        torch = _import_torch()
        try:
            # An .engine is a compiled GPU artifact; .to() would raise.
            if not _is_engine(det_weights):
                det_model.to("cuda")
            if not _is_engine(pose_weights):
                pose_model.to("cuda")
        except torch.cuda.OutOfMemoryError:
            det_model.to("cpu")
            pose_model.to("cpu")
    return det_model, pose_model


def _aligned_imgsz(
    frame_shape: tuple[int, ...], target_long_side: int, stride: int = 32
) -> int:
    """The stride-aligned inference size for ``frame_shape`` near the target.

    Ultralytics resizes the long side to ``imgsz`` and rounds the short side
    up to a multiple of the network stride, so a fixed-shape TensorRT engine
    only sees the size it was built for when ``imgsz`` itself is a multiple
    of ``stride``. The result is the nearest such multiple to the target,
    never upscaling past the frame's own long side by more than rounding.
    """
    height, width = int(frame_shape[0]), int(frame_shape[1])
    long_side = max(height, width)
    if long_side <= 0:
        raise ValueError("frame shape must be positive")
    target = min(float(target_long_side), float(long_side))
    return int(max(stride, round(target / stride) * stride))


def _bbox_near_court(
    bbox: tuple[float, float, float, float], cal: Calibration, *, margin_m: float = 2.5
) -> bool:
    """True when any candidate point of ``bbox`` projects onto or beside the court.

    Spectators and officials sit far outside the court; running their crops
    through the pose model costs GPU time and buys nothing. Four points —
    bottom centre, a quarter up, and the two bottom corners — catch a bbox
    whose feet are in or beside the court even when the head leans out. A
    projection that breaks (horizon, non-finite) returns ``True``: keeping a
    pose stage on an uncertain bbox beats silently dropping a player.
    """
    x0, y0, x1, y1 = bbox
    bh = y1 - y0
    candidates = np.array(
        [
            [(x0 + x1) / 2.0, y1],
            [(x0 + x1) / 2.0, y1 - 0.25 * bh],
            [x0, y1],
            [x1, y1],
        ],
        dtype=float,
    )
    if not np.all(np.isfinite(candidates)):
        return True
    try:
        metres = np.asarray(to_court_meters(cal, candidates), dtype=float)
    except (ValueError, FloatingPointError):
        return True
    if metres.shape != (4, 2) or not np.all(np.isfinite(metres)):
        return True
    x_limit = HALF_WIDTH_M + COURT_MARGIN_X_M + margin_m
    y_limit = HALF_LENGTH_M + COURT_MARGIN_Y_M + margin_m
    return bool(
        np.any((np.abs(metres[:, 0]) <= x_limit) & (np.abs(metres[:, 1]) <= y_limit))
    )


def _bboxes_near_court_mask(
    bboxes: Sequence[tuple[float, float, float, float]],
    cal: Calibration,
    *,
    margin_x_m: float = 2.5,
    margin_y_m: float = 5.0,
) -> np.ndarray:
    """Vectorized near-court gate for every detection of one frame.

    The same four candidate points per bbox as :func:`_bbox_near_court`, all
    projected in a single call. A bbox whose projection is non-finite is
    kept; when the projector itself refuses (a point on the horizon), each
    bbox is asked alone so one bad point cannot silence the gate for the
    whole frame.
    """
    if len(bboxes) == 0:
        return np.zeros(0, dtype=bool)
    arr = np.asarray(bboxes, dtype=float).reshape(-1, 4)
    x0, y0, x1, y1 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    mid_x = (x0 + x1) / 2.0
    points = np.concatenate(
        [
            np.stack([mid_x, y1], axis=1),
            np.stack([mid_x, y1 - 0.25 * (y1 - y0)], axis=1),
            np.stack([x0, y1], axis=1),
            np.stack([x1, y1], axis=1),
        ],
        axis=0,
    )
    x_limit = HALF_WIDTH_M + COURT_MARGIN_X_M + margin_x_m
    y_limit = HALF_LENGTH_M + COURT_MARGIN_Y_M + margin_y_m
    try:
        metres = np.asarray(to_court_meters(cal, points), dtype=float)
    except (ValueError, FloatingPointError):
        return np.array(
            [_bbox_near_court(tuple(bbox), cal, margin_m=margin_x_m) for bbox in bboxes],
            dtype=bool,
        )
    # The points are stacked candidate-major (four groups of N), so undo that
    # layout before asking whether any candidate of a bbox lands near court.
    metres = metres.reshape(4, len(bboxes), 2).transpose(1, 0, 2)
    finite = np.all(np.isfinite(metres), axis=(1, 2))
    inside = (np.abs(metres[:, :, 0]) <= x_limit) & (np.abs(metres[:, :, 1]) <= y_limit)
    return np.any(inside, axis=1) | ~finite


def _extract_result_detections(result: Any) -> list[dict[str, Any]]:
    """Extract raw bbox + conf dicts from one Ultralytics detection result."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []
    xyxy = (
        boxes.xyxy.cpu().numpy()
        if hasattr(boxes.xyxy, "cpu")
        else np.asarray(boxes.xyxy)
    )
    confs = (
        boxes.conf.cpu().numpy()
        if hasattr(boxes.conf, "cpu")
        else np.asarray(boxes.conf)
    )
    return [
        {
            "bbox": (
                float(xyxy[idx, 0]),
                float(xyxy[idx, 1]),
                float(xyxy[idx, 2]),
                float(xyxy[idx, 3]),
            ),
            "conf": float(confs[idx]),
        }
        for idx in range(len(boxes))
    ]


def _run_detection(
    det_model: Any,
    frame_bgr: np.ndarray,
    imgsz: int,
    conf: float,
    half: bool | None = None,
) -> list[dict[str, Any]]:
    """Run person-only detection (COCO class 0) and return raw bboxes + confs."""
    extra: dict[str, Any] = {} if half is None else {"half": half}
    if det_model is not None:
        imgsz = _aligned_imgsz(frame_bgr.shape, imgsz)
    results = det_model.predict(
        frame_bgr, imgsz=imgsz, conf=conf, classes=[0], verbose=False, **extra
    )
    detections: list[dict[str, Any]] = []
    for result in results:
        detections.extend(_extract_result_detections(result))
    return detections


_DEFAULT_RUN_DETECTION = _run_detection


def _run_detection_batch(
    det_model: Any,
    frames_bgr: Sequence[np.ndarray],
    imgsz: int,
    conf: float,
    half: bool | None = None,
) -> list[list[dict[str, Any]]]:
    """Run person detection for every frame of a chunk, one result list each.

    When ``_run_detection`` is unpatched and a real ``det_model`` is present,
    the chunk runs in a single batched ``det_model.predict`` call (falling back
    to per-frame calls on OOM), at the imgsz aligned to the frames' shape so a
    fixed-shape TensorRT engine sees the size it was built for. When
    ``_run_detection`` is monkeypatched by a test, it delegates per frame
    through the seam.
    """
    if not frames_bgr:
        return []
    if _run_detection is _DEFAULT_RUN_DETECTION and det_model is not None:
        torch = _import_torch()
        extra: dict[str, Any] = {} if half is None else {"half": half}
        aligned = _aligned_imgsz(frames_bgr[0].shape, imgsz)
        try:
            results = det_model.predict(
                list(frames_bgr),
                imgsz=aligned,
                conf=conf,
                classes=[0],
                verbose=False,
                **extra,
            )
            return [_extract_result_detections(result) for result in results]
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    return [_run_detection(det_model, frame, imgsz, conf) for frame in frames_bgr]


def _run_crop_pose_batch(
    pose_model: Any,
    crops: Sequence[np.ndarray],
    imgsz: int,
    half: bool | None = None,
    max_batch: int = 64,
) -> list[np.ndarray | None]:
    """Run pose estimation on person crops, returning ``(17, 3)`` arrays.

    The crops run in chunks of ``max_batch``: a full frame of detections at
    once would spike GPU memory far past the per-process cap for no gain in
    throughput.
    """
    if not crops:
        return []
    extra: dict[str, Any] = {} if half is None else {"half": half}
    outputs: list[np.ndarray | None] = []
    for start in range(0, len(crops), max_batch):
        chunk = list(crops[start : start + max_batch])
        results = pose_model.predict(
            chunk, imgsz=imgsz, conf=0.1, verbose=False, **extra
        )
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


def _extrapolated_sole(
    key_px: dict[str, tuple[float, float]],
    key_conf: dict[str, float],
) -> tuple[float, float] | None:
    """Fit the ground line from visible knee/hip/shoulder joints, or refuse.

    Each joint sits at a known fraction of standing height, so two or more
    of them at different heights fix this person's pixels-per-metre and the
    ground line below them: ``y_j ≈ ground_y - scale * height_j``. The x
    follows the same least-squares body axis down to the ground. A fit that
    is not a standing person (wrong sign, absurd scale, ground above the
    lowest joint) is refused, never reported.
    """
    xs: list[float] = []
    ys: list[float] = []
    heights: list[float] = []
    for name, height_m in _JOINT_STAND_HEIGHT_M.items():
        if name in key_px and key_conf.get(name, 0.0) >= ANKLE_PRESENT_CONF:
            px, py = key_px[name]
            xs.append(px)
            ys.append(py)
            heights.append(height_m)
    if len(ys) < 2 or max(heights) - min(heights) < 0.3:
        return None
    y = np.asarray(ys)
    x = np.asarray(xs)
    h = np.asarray(heights)
    fit = np.linalg.lstsq(np.column_stack([-h, np.ones_like(h)]), y, rcond=None)[0]
    scale, ground_y = float(fit[0]), float(fit[1])
    if not 10.0 <= scale <= 5000.0 or ground_y < float(np.max(y)):
        return None
    axis = np.linalg.lstsq(np.column_stack([y, np.ones_like(y)]), x, rcond=None)[0]
    return float(axis[0] * ground_y + axis[1]), ground_y


def _sole_contact(
    frame_bgr: np.ndarray,
    key_px: dict[str, tuple[float, float]],
    key_conf: dict[str, float],
    bbox: tuple[float, float, float, float],
) -> tuple[tuple[float, float], float]:
    """Ground contact from visible ankles, else the bbox bottom fallback.

    One case beats the plain fallback: a bbox clipped by the frame's bottom
    edge has no trustworthy bottom, so the sole is extrapolated from the
    visible body joints instead - at a confidence that says so.
    """
    _, y0, _, y1 = bbox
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
    if y1 >= frame_bgr.shape[0] - _FRAME_BOTTOM_SOLE_MARGIN_PX:
        extrapolated = _extrapolated_sole(key_px, key_conf)
        if extrapolated is not None:
            return extrapolated, SOLE_EXTRAPOLATION_CONF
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
        half: bool | None = None,
    ) -> None:
        self._det_imgsz = det_imgsz
        self._pose_imgsz = pose_imgsz
        self._det_conf = det_conf
        # None keeps Ultralytics' own device-based choice; True/False forces it.
        self._half = half
        self._device = _ensure_cuda_cap()
        self._det_model, self._pose_model = _load_models(
            det_weights, pose_weights, self._device
        )

    def detect(self, frame_bgr: np.ndarray) -> list[PersonObservation]:
        extra: dict[str, Any] = {} if self._half is None else {"half": self._half}
        detections = _run_detection(
            self._det_model, frame_bgr, self._det_imgsz, self._det_conf, **extra
        )
        if not detections:
            return []

        crop_rects = [_crop_box(det["bbox"], frame_bgr.shape) for det in detections]
        crops = [frame_bgr[cy0:cy1, cx0:cx1] for cx0, cy0, cx1, cy1 in crop_rects]
        pose_rows = _run_crop_pose_batch(
            self._pose_model, crops, self._pose_imgsz, **extra
        )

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

    def detect_batch(
        self,
        frames_bgr: Sequence[np.ndarray],
        cals: Sequence[Calibration | None] | None = None,
        *,
        batch_size: int = 16,
    ) -> list[list[PersonObservation]]:
        """Detect and pose a run of frames, batching the crops across each chunk.

        One pose batch per chunk instead of one per frame, and a bbox whose
        calibration places it far outside the court skips the pose stage
        entirely, keeping only the bbox bottom-centre contact fallback. A
        frame with ``None`` calibration (or ``cals=None``) is not gated.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        extra: dict[str, Any] = {} if self._half is None else {"half": self._half}
        cal_list: list[Calibration | None] = (
            list(cals) if cals is not None else [None] * len(frames_bgr)
        )
        if len(cal_list) != len(frames_bgr):
            raise ValueError("cals must match frames_bgr in length")

        outputs: list[list[PersonObservation]] = []
        for start in range(0, len(frames_bgr), batch_size):
            chunk = list(frames_bgr[start : start + batch_size])
            chunk_cals = cal_list[start : start + batch_size]
            det_rows = _run_detection_batch(
                self._det_model, chunk, self._det_imgsz, self._det_conf, **extra
            )

            crops: list[np.ndarray] = []
            pending: list[tuple[int, int, int, int]] = []  # frame, det, cx0, cy0
            for fi, (frame, cal, detections) in enumerate(
                zip(chunk, chunk_cals, det_rows, strict=True)
            ):
                if cal is None:
                    near = np.ones(len(detections), dtype=bool)
                else:
                    near = _bboxes_near_court_mask(
                        [det["bbox"] for det in detections], cal
                    )
                for di, det in enumerate(detections):
                    if near[di]:
                        cx0, cy0, cx1, cy1 = _crop_box(det["bbox"], frame.shape)
                        crops.append(frame[cy0:cy1, cx0:cx1])
                        pending.append((fi, di, cx0, cy0))
            pose_rows = (
                _run_crop_pose_batch(
                    self._pose_model, crops, self._pose_imgsz, **extra
                )
                if crops
                else []
            )
            pose_results: dict[tuple[int, int], tuple[int, int, np.ndarray | None]] = {
                (fi, di): (cx0, cy0, kps)
                for (fi, di, cx0, cy0), kps in zip(pending, pose_rows, strict=True)
            }

            for fi, (frame, detections) in enumerate(zip(chunk, det_rows, strict=True)):
                observations: list[PersonObservation] = []
                for di, det in enumerate(detections):
                    result = pose_results.get((fi, di))
                    if result is not None:
                        cx0, cy0, kps = result
                        key_px, key_conf = _project_keypoints(kps, cx0=cx0, cy0=cy0)
                        contact_px, contact_conf = _sole_contact(
                            frame, key_px, key_conf, det["bbox"]
                        )
                    else:
                        key_px, key_conf = {}, {}
                        contact_px = bbox_bottom_center(det["bbox"])
                        contact_conf = BBOX_FALLBACK_CONTACT_CONF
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
                outputs.append(observations)
        return outputs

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
