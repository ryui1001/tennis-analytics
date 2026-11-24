"""Tests for the promoted two-stage YOLO person + pose backend (no real model weights)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.detect.base import available_backends, get_backend


def _blank_frame(height: int = 1080, width: int = 1920) -> np.ndarray:
    return np.full((height, width, 3), 200, dtype=np.uint8)


def _scale_calibration(m_per_px: float = 0.05) -> Calibration:
    """Court metre ``(x, y)`` -> pixel ``(960 + x/m, 540 + y/m)``, no distortion."""
    scale = 1.0 / m_per_px
    return Calibration(
        H=np.array([[scale, 0.0, 960.0], [0.0, scale, 540.0], [0.0, 0.0, 1.0]]),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1],
        k1=0.0,
        image_shape=(1080, 1920),
    )


def _horizon_calibration() -> Calibration:
    """A calibration whose image-to-court horizon sits inside the frame at v = 500."""
    inverse = np.array(
        [[0.01, 0.0, -0.3], [0.0, 0.01, -0.2], [0.0, 0.002, -1.0]], dtype=float
    )
    return Calibration(
        H=np.linalg.inv(inverse),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1],
        k1=0.0,
        image_shape=(1080, 1920),
    )


# Feet on the court near the image centre, and a stand-up spectator far right
# of the court (x_m 39.5..44.5 against a ~10 m limit): the two cases the
# near-court gate must tell apart.
_IN_COURT_BBOX = (940.0, 400.0, 980.0, 560.0)
_FAR_SPECTATOR_BBOX = (1750.0, 100.0, 1850.0, 300.0)


def test_importing_the_module_registers_the_backend_name() -> None:
    import tennis_analytics.detect.yolo_pose  # noqa: F401

    assert "yolo_pose" in available_backends()


def test_keypoints_map_to_coco_names_and_confidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tennis_analytics.detect.yolo_pose as yp

    monkeypatch.setattr(yp, "_ensure_cuda_cap", lambda: "cpu")
    monkeypatch.setattr(yp, "_load_models", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(
        yp,
        "_run_detection",
        lambda model, frame, imgsz, conf: [
            {"bbox": (100.0, 200.0, 180.0, 400.0), "conf": 0.91}
        ],
    )
    kps = np.zeros((17, 3), dtype=float)
    kps[0] = [40.0, 20.0, 0.95]   # nose (crop coords)
    kps[15] = [30.0, 175.0, 0.85]  # left_ankle
    kps[16] = [50.0, 177.0, 0.88]  # right_ankle
    monkeypatch.setattr(yp, "_run_crop_pose_batch", lambda model, crops, imgsz: [kps])

    backend = get_backend("yolo_pose")
    obs = backend.detect(_blank_frame())
    assert len(obs) == 1
    p = obs[0]
    assert p.backend == "yolo_pose"
    assert p.confidence == pytest.approx(0.91)
    assert p.key_conf["nose"] == pytest.approx(0.95)
    assert p.key_conf["left_ankle"] == pytest.approx(0.85)
    assert p.key_conf["right_ankle"] == pytest.approx(0.88)
    # Crop origin starts at x0 - 0.2*80 = 84, y0 - 0.1*200 = 180
    assert p.key_px["left_ankle"][0] == pytest.approx(84.0 + 30.0)
    assert p.key_px["left_ankle"][1] == pytest.approx(180.0 + 175.0)


def test_contact_uses_ankle_sole_offset_and_estimate_contact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tennis_analytics.detect.yolo_pose as yp

    monkeypatch.setattr(yp, "_ensure_cuda_cap", lambda: "cpu")
    monkeypatch.setattr(yp, "_load_models", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(
        yp,
        "_run_detection",
        lambda model, frame, imgsz, conf: [
            {"bbox": (100.0, 200.0, 180.0, 400.0), "conf": 0.9}
        ],
    )
    kps = np.zeros((17, 3), dtype=float)
    kps[15] = [30.0, 180.0, 0.9]
    kps[16] = [50.0, 180.0, 0.9]
    monkeypatch.setattr(yp, "_run_crop_pose_batch", lambda model, crops, imgsz: [kps])

    backend = yp.YoloPoseBackend()
    obs = backend.detect(_blank_frame())
    assert len(obs) == 1
    # Crop y0 = 180 -> ankle_y = 180 + 180 = 360; sole = 360 + 0.06 * 200 = 372
    assert obs[0].contact_px is not None
    assert obs[0].contact_px[1] == pytest.approx(360.0 + yp.ANKLE_SOLE_OFFSET_RATIO * 200.0)
    assert obs[0].contact_conf == pytest.approx(0.9)


def test_contact_falls_back_to_bbox_bottom_center_when_no_ankles_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tennis_analytics.detect.yolo_pose as yp

    monkeypatch.setattr(yp, "_ensure_cuda_cap", lambda: "cpu")
    monkeypatch.setattr(yp, "_load_models", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(
        yp,
        "_run_detection",
        lambda model, frame, imgsz, conf: [
            {"bbox": (100.0, 200.0, 180.0, 400.0), "conf": 0.85}
        ],
    )
    monkeypatch.setattr(yp, "_run_crop_pose_batch", lambda model, crops, imgsz: [None])

    backend = yp.YoloPoseBackend()
    obs = backend.detect(_blank_frame())
    assert len(obs) == 1
    # Person detection is preserved even when pose fails: falls back to bbox bottom center
    assert obs[0].contact_px == pytest.approx((140.0, 400.0))
    assert obs[0].contact_conf == pytest.approx(yp.BBOX_FALLBACK_CONTACT_CONF)


def test_pose_batch_defaults_to_imgsz_320(monkeypatch: pytest.MonkeyPatch) -> None:
    """30fps re-encodes lose ankle detail at 256; 320 must be the default.

    The one confirmed casualty was sample1 t=151.0 label 3: its detection
    dropped to the bbox-bottom fallback, costing both contact quality and
    the ankle-visibility criterion on the 30fps run.
    """
    import tennis_analytics.detect.yolo_pose as yp

    monkeypatch.setattr(yp, "_ensure_cuda_cap", lambda: "cpu")
    monkeypatch.setattr(yp, "_load_models", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(
        yp,
        "_run_detection",
        lambda model, frame, imgsz, conf: [
            {"bbox": (100.0, 200.0, 180.0, 400.0), "conf": 0.9}
        ],
    )
    kps = np.zeros((17, 3), dtype=float)
    kps[15] = [30.0, 180.0, 0.6]
    kps[16] = [50.0, 180.0, 0.6]
    seen_imgsz: list[int] = []
    monkeypatch.setattr(
        yp,
        "_run_crop_pose_batch",
        lambda model, crops, imgsz: (seen_imgsz.append(imgsz), [kps])[1],
    )

    backend = yp.YoloPoseBackend()
    backend.detect(_blank_frame())
    assert seen_imgsz == [320]


def test_ankle_present_conf_is_0_2() -> None:
    from tennis_analytics.detect.yolo_pose import ANKLE_PRESENT_CONF

    assert ANKLE_PRESENT_CONF == 0.2


def test_marginally_confident_ankle_still_avoids_the_bbox_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ankle at conf 0.25 was discarded at the old 0.3 gate; keep it.

    A weak ankle beats the bbox bottom: on the re-encoded 30fps frames the
    sole estimate from a 0.2-0.3 ankle is closer to the truth than guessing
    the bottom edge of the detection box.
    """
    import tennis_analytics.detect.yolo_pose as yp
    from tennis_analytics.pose.contact import ContactEstimate

    monkeypatch.setattr(yp, "_ensure_cuda_cap", lambda: "cpu")
    monkeypatch.setattr(yp, "_load_models", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(
        yp,
        "_run_detection",
        lambda model, frame, imgsz, conf: [
            {"bbox": (100.0, 200.0, 180.0, 400.0), "conf": 0.9}
        ],
    )
    kps = np.zeros((17, 3), dtype=float)
    kps[15] = [30.0, 180.0, 0.25]
    kps[16] = [50.0, 180.0, 0.18]  # below even the new gate: only one ankle counts
    monkeypatch.setattr(yp, "_run_crop_pose_batch", lambda model, crops, imgsz: [kps])
    monkeypatch.setattr(
        yp,
        "estimate_contact",
        lambda frame, ankles, sole_y: ContactEstimate((140.0, 391.0), 0.4, "lit"),
    )

    backend = yp.YoloPoseBackend()
    obs = backend.detect(_blank_frame())
    assert len(obs) == 1
    assert obs[0].contact_px == pytest.approx((140.0, 391.0))
    assert obs[0].contact_conf == pytest.approx(0.4)


def test_contact_is_none_when_estimate_contact_refuses_shadow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tennis_analytics.detect.yolo_pose as yp
    from tennis_analytics.pose.contact import ContactEstimate

    monkeypatch.setattr(yp, "_ensure_cuda_cap", lambda: "cpu")
    monkeypatch.setattr(yp, "_load_models", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(
        yp,
        "_run_detection",
        lambda model, frame, imgsz, conf: [
            {"bbox": (100.0, 200.0, 180.0, 400.0), "conf": 0.9}
        ],
    )
    kps = np.zeros((17, 3), dtype=float)
    kps[15] = [30.0, 180.0, 0.9]
    monkeypatch.setattr(yp, "_run_crop_pose_batch", lambda model, crops, imgsz: [kps])
    monkeypatch.setattr(
        yp,
        "estimate_contact",
        lambda frame, ankles, sole_y: ContactEstimate(None, 0.0, "in_shadow"),
    )

    backend = yp.YoloPoseBackend()
    obs = backend.detect(_blank_frame())
    assert len(obs) == 1
    assert obs[0].contact_px is None
    assert obs[0].contact_conf == 0.0


def test_gpu_memory_fraction_is_capped_before_inference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tennis_analytics.detect.yolo_pose as yp

    calls: list[tuple[float, int]] = []

    class FakeProps:
        total_memory = 12 * 1024**3

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def get_device_properties(idx: int) -> FakeProps:
            return FakeProps()

        @staticmethod
        def set_per_process_memory_fraction(frac: float, idx: int) -> None:
            calls.append((frac, idx))

        @staticmethod
        def max_memory_allocated() -> int:
            return 100 * 1024**2

    class FakeTorch:
        cuda = FakeCuda()

        class OutOfMemoryError(RuntimeError):
            pass

    monkeypatch.setattr(yp, "_import_torch", lambda: FakeTorch())
    monkeypatch.setattr(yp, "_load_models", lambda *args, **kwargs: (None, None))

    backend = yp.YoloPoseBackend()
    assert len(calls) == 1
    assert calls[0][0] == pytest.approx(yp.GPU_MEMORY_CAP_BYTES / (12 * 1024**3))
    assert calls[0][1] == 0
    assert backend.stats()["peak_gpu_mb"] == pytest.approx(100.0)


def test_bbox_near_court_accepts_court_bboxes_and_rejects_far_spectators() -> None:
    from tennis_analytics.detect.yolo_pose import _bbox_near_court

    cal = _scale_calibration()
    assert _bbox_near_court(_IN_COURT_BBOX, cal) is True
    assert _bbox_near_court(_FAR_SPECTATOR_BBOX, cal) is False


def test_bbox_near_court_falls_back_to_true_when_projection_breaks() -> None:
    """A bbox the calibration cannot project must keep its pose, not lose it."""
    from tennis_analytics.detect.yolo_pose import _bbox_near_court

    # Bottom edge exactly on the horizon (w = 0): the projection raises.
    assert _bbox_near_court((900.0, 350.0, 980.0, 500.0), _horizon_calibration()) is True
    # A bbox the caller cannot even hand to the projector.
    assert _bbox_near_court((900.0, float("nan"), 980.0, 650.0), _scale_calibration()) is True


def test_detect_batch_skips_pose_for_far_spectators(monkeypatch: pytest.MonkeyPatch) -> None:
    """Out-of-court spectators keep their detection but pay no pose inference."""
    import tennis_analytics.detect.yolo_pose as yp

    monkeypatch.setattr(yp, "_ensure_cuda_cap", lambda: "cpu")
    monkeypatch.setattr(yp, "_load_models", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(
        yp,
        "_run_detection",
        lambda model, frame, imgsz, conf: [
            {"bbox": _IN_COURT_BBOX, "conf": 0.9},
            {"bbox": _FAR_SPECTATOR_BBOX, "conf": 0.7},
        ],
    )
    kps = np.zeros((17, 3), dtype=float)
    kps[15] = [30.0, 150.0, 0.8]
    kps[16] = [50.0, 152.0, 0.8]
    crop_counts: list[int] = []

    def pose_batch(model, crops, imgsz):
        crop_counts.append(len(crops))
        return [kps for _ in crops]

    monkeypatch.setattr(yp, "_run_crop_pose_batch", pose_batch)

    backend = yp.YoloPoseBackend()
    frames = [_blank_frame(), _blank_frame()]
    rows = backend.detect_batch(frames, [_scale_calibration(), _scale_calibration()])

    assert len(rows) == 2
    assert crop_counts == [2], "one pose batch per chunk, only the in-court crops"
    for observations in rows:
        assert len(observations) == 2
        in_court, spectator = observations
        assert in_court.key_px, "the in-court bbox must still get pose keypoints"
        assert spectator.key_px == {}
        assert spectator.key_conf == {}
        assert spectator.contact_px == pytest.approx((1800.0, 300.0))
        assert spectator.contact_conf == pytest.approx(yp.BBOX_FALLBACK_CONTACT_CONF)
        assert spectator.confidence == pytest.approx(0.7)


def test_detect_batch_without_cals_runs_pose_on_every_bbox(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No calibration means no gate: every bbox keeps its pose stage."""
    import tennis_analytics.detect.yolo_pose as yp

    monkeypatch.setattr(yp, "_ensure_cuda_cap", lambda: "cpu")
    monkeypatch.setattr(yp, "_load_models", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(
        yp,
        "_run_detection",
        lambda model, frame, imgsz, conf: [
            {"bbox": _IN_COURT_BBOX, "conf": 0.9},
            {"bbox": _FAR_SPECTATOR_BBOX, "conf": 0.7},
        ],
    )
    kps = np.zeros((17, 3), dtype=float)
    crop_counts: list[int] = []

    def pose_batch(model, crops, imgsz):
        crop_counts.append(len(crops))
        return [kps for _ in crops]

    monkeypatch.setattr(yp, "_run_crop_pose_batch", pose_batch)

    backend = yp.YoloPoseBackend()
    rows = backend.detect_batch([_blank_frame(), _blank_frame()], batch_size=1)

    assert len(rows) == 2
    assert crop_counts == [2, 2], "batch_size=1 chunks per frame, both bboxes cropped"


def test_detect_batch_matches_per_frame_detect(monkeypatch: pytest.MonkeyPatch) -> None:
    """Batching must not change a single observation."""
    import tennis_analytics.detect.yolo_pose as yp

    monkeypatch.setattr(yp, "_ensure_cuda_cap", lambda: "cpu")
    monkeypatch.setattr(yp, "_load_models", lambda *args, **kwargs: (None, None))
    monkeypatch.setattr(
        yp,
        "_run_detection",
        lambda model, frame, imgsz, conf: [
            {"bbox": _IN_COURT_BBOX, "conf": 0.9},
            {"bbox": _FAR_SPECTATOR_BBOX, "conf": 0.7},
        ],
    )
    kps = np.zeros((17, 3), dtype=float)
    kps[15] = [30.0, 150.0, 0.8]
    kps[16] = [50.0, 152.0, 0.8]
    monkeypatch.setattr(
        yp, "_run_crop_pose_batch", lambda model, crops, imgsz: [kps for _ in crops]
    )

    backend = yp.YoloPoseBackend()
    frames = [_blank_frame(), _blank_frame()]

    batched = backend.detect_batch(frames)
    single = [backend.detect(frame) for frame in frames]

    assert batched == single


def test_aligned_imgsz_is_the_stride_multiple_nearest_the_target() -> None:
    """A fixed-shape TensorRT engine only accepts the size it was built for."""
    from tennis_analytics.detect.yolo_pose import _aligned_imgsz

    assert _aligned_imgsz((1080, 1920), 1920) == 1920
    assert _aligned_imgsz((2160, 3840), 1920) == 1920
    assert _aligned_imgsz((1080, 1920), 1900) == 1888
    assert _aligned_imgsz((1000, 1900), 1920) == 1888
    assert _aligned_imgsz((1080, 1920), 1920, stride=64) == 1920


def test_aligned_imgsz_never_upscales_past_the_frame() -> None:
    from tennis_analytics.detect.yolo_pose import _aligned_imgsz

    assert _aligned_imgsz((720, 1280), 1920) == 1280
    assert _aligned_imgsz((1920, 1080), 1920) == 1920  # portrait: long side wins


class _FakeResult:
    boxes = None
    keypoints = None


def test_real_detection_paths_align_imgsz(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the real-model path aligns; the patched test seam stays untouched."""
    import tennis_analytics.detect.yolo_pose as yp

    seen: list[int] = []

    class FakeDetModel:
        def predict(self, frames, **kwargs):
            seen.append(kwargs["imgsz"])
            return [_FakeResult() for _ in frames]

    rows = yp._run_detection_batch(FakeDetModel(), [_blank_frame()], 1920, 0.25)
    assert rows == [[]]
    assert seen == [1920]

    yp._run_detection_batch(FakeDetModel(), [_blank_frame(720, 1280)], 1920, 0.25)
    assert seen == [1920, 1280]

    yp._run_detection(FakeDetModel(), _blank_frame(2160, 3840), 1920, 0.25)
    assert seen == [1920, 1280, 1920]


def test_half_is_passed_to_the_models_only_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tennis_analytics.detect.yolo_pose as yp

    seen_kwargs: list[dict] = []

    class FakeBoxes:
        def __len__(self) -> int:
            return 1

        @property
        def xyxy(self):
            return np.array([[100.0, 200.0, 180.0, 400.0]])

        @property
        def conf(self):
            return np.array([0.9])

    class FakeResult:
        def __init__(self) -> None:
            self.boxes = FakeBoxes()
            self.keypoints = None

    class FakeModel:
        def predict(self, frames, **kwargs):
            seen_kwargs.append(kwargs)
            # detect() passes one ndarray, detect_batch() a list of them
            count = 1 if isinstance(frames, np.ndarray) else len(frames)
            return [FakeResult() for _ in range(count)]

    monkeypatch.setattr(yp, "_ensure_cuda_cap", lambda: "cpu")
    monkeypatch.setattr(
        yp, "_load_models", lambda *args, **kwargs: (FakeModel(), FakeModel())
    )

    backend = yp.YoloPoseBackend()
    backend.detect(_blank_frame())
    assert len(seen_kwargs) == 2  # detection + pose
    assert all("half" not in kwargs for kwargs in seen_kwargs)

    seen_kwargs.clear()
    backend = yp.YoloPoseBackend(half=True)
    backend.detect(_blank_frame())
    assert len(seen_kwargs) == 2
    assert all(kwargs.get("half") is True for kwargs in seen_kwargs)


def test_detect_batch_defaults_to_sixteen_frames() -> None:
    import inspect

    import tennis_analytics.detect.yolo_pose as yp

    default = inspect.signature(yp.YoloPoseBackend.detect_batch).parameters[
        "batch_size"
    ].default
    assert default == 16


def test_crop_pose_batch_chunks_at_max_batch() -> None:
    """150 crops must not become one 150-image GPU batch."""
    import tennis_analytics.detect.yolo_pose as yp

    sizes: list[int] = []

    class FakePoseModel:
        def predict(self, crops, **kwargs):
            sizes.append(len(crops))
            return [_FakeResult() for _ in crops]

    crops = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(150)]
    outputs = yp._run_crop_pose_batch(FakePoseModel(), crops, 320)

    assert sizes == [64, 64, 22]
    assert len(outputs) == 150


def test_bboxes_near_court_mask_matches_the_single_bbox_gate() -> None:
    from tennis_analytics.detect.yolo_pose import (
        _bbox_near_court,
        _bboxes_near_court_mask,
    )

    cal = _scale_calibration()
    bboxes = [_IN_COURT_BBOX, _FAR_SPECTATOR_BBOX, _IN_COURT_BBOX]

    mask = _bboxes_near_court_mask(bboxes, cal)

    assert mask.tolist() == [True, False, True]
    assert mask.tolist() == [
        _bbox_near_court(bbox, cal) for bbox in bboxes
    ]
    assert _bboxes_near_court_mask([], cal).tolist() == []


def test_bboxes_near_court_mask_keeps_bboxes_it_cannot_project() -> None:
    """One horizon point must not silence the gate for the whole frame."""
    from tennis_analytics.detect.yolo_pose import _bboxes_near_court_mask

    on_horizon = (900.0, 350.0, 980.0, 500.0)
    mask = _bboxes_near_court_mask([on_horizon, _IN_COURT_BBOX], _horizon_calibration())
    assert mask.tolist()[0] is True

    nan_bbox = (900.0, float("nan"), 980.0, 650.0)
    assert _bboxes_near_court_mask([nan_bbox], _scale_calibration()).tolist() == [True]


def test_resolve_weights_path_finds_repo_weights_and_passes_aliases_through() -> None:
    from pathlib import Path

    import tennis_analytics.detect.yolo_pose as yp

    repo_root = Path(yp.__file__).resolve().parents[3]
    assert yp._resolve_weights_path("weights/yolo11s.pt") == str(
        repo_root / "weights" / "yolo11s.pt"
    )
    assert yp._resolve_weights_path("yolo11n.pt") == "yolo11n.pt"
    absolute = str(repo_root / "weights" / "yolo11s.pt")
    assert yp._resolve_weights_path(absolute) == absolute


def test_load_models_skips_to_cuda_for_engine_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A TensorRT engine already lives on the GPU; .to('cuda') would raise."""
    import sys
    import types

    import tennis_analytics.detect.yolo_pose as yp

    moved: list[tuple[str, str]] = []

    class FakeModel:
        def __init__(self, weights: str) -> None:
            self.weights = weights

        def to(self, device: str) -> None:
            moved.append((self.weights, device))

    fake_ultralytics = types.ModuleType("ultralytics")
    fake_ultralytics.YOLO = FakeModel
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    yp._load_models("weights/yolo11s.engine", "weights/yolo11s-pose.pt", "cuda")

    assert len(moved) == 1
    assert moved[0][1] == "cuda"
    assert moved[0][0].endswith("yolo11s-pose.pt")


def test_sole_contact_extrapolates_from_joints_when_the_bbox_is_clipped() -> None:
    """Feet off-frame: the bbox bottom is not the sole, the joints say where it is.

    Knee at y=650 (0.50 m of standing height) and hip at y=450 (0.93 m) fix
    the person's scale at 200/0.43 px/m, so the ground line sits at
    650 + 0.50 * scale - below the frame edge, which is exactly the point.
    """
    from tennis_analytics.detect.yolo_pose import (
        SOLE_EXTRAPOLATION_CONF,
        _sole_contact,
    )

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bbox = (600.0, 400.0, 700.0, 719.0)
    key_px = {"left_knee": (640.0, 650.0), "left_hip": (650.0, 450.0)}
    key_conf = {"left_knee": 0.6, "left_hip": 0.6}

    (u, v), conf = _sole_contact(frame, key_px, key_conf, bbox)

    scale = 200.0 / 0.43
    assert conf == pytest.approx(SOLE_EXTRAPOLATION_CONF)
    assert v == pytest.approx(650.0 + 0.5 * scale, abs=1e-6)
    assert u == pytest.approx(640.0 - 0.05 * (v - 650.0), abs=1e-6)
    assert v > 719.0  # off-frame contact is reported, not clamped to the edge


def test_sole_extrapolation_confidence_is_0_22() -> None:
    from tennis_analytics.detect.yolo_pose import SOLE_EXTRAPOLATION_CONF

    assert SOLE_EXTRAPOLATION_CONF == 0.22


def test_clipped_bbox_without_two_trusted_joints_keeps_the_bbox_fallback() -> None:
    import tennis_analytics.detect.yolo_pose as yp

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bbox = (600.0, 400.0, 700.0, 719.0)
    key_px = {"left_knee": (640.0, 650.0), "left_hip": (650.0, 450.0)}
    key_conf = {"left_knee": 0.6, "left_hip": 0.1}  # hip below ANKLE_PRESENT_CONF

    (u, v), conf = yp._sole_contact(frame, key_px, key_conf, bbox)

    assert (u, v) == pytest.approx((650.0, 719.0))
    assert conf == pytest.approx(yp.BBOX_FALLBACK_CONTACT_CONF)


def test_unclipped_bbox_without_ankles_still_uses_the_bbox_bottom() -> None:
    """The bottom edge is trustworthy when the frame does not cut the person."""
    import tennis_analytics.detect.yolo_pose as yp

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    bbox = (600.0, 300.0, 700.0, 500.0)
    key_px = {"left_knee": (640.0, 460.0), "left_hip": (650.0, 350.0)}
    key_conf = {"left_knee": 0.6, "left_hip": 0.6}

    (u, v), conf = yp._sole_contact(frame, key_px, key_conf, bbox)

    assert (u, v) == pytest.approx((650.0, 500.0))
    assert conf == pytest.approx(yp.BBOX_FALLBACK_CONTACT_CONF)
