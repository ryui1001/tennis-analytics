"""Tests for the promoted two-stage YOLO person + pose backend (no real model weights)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tennis_analytics.detect.base import available_backends, get_backend


def _blank_frame(height: int = 1080, width: int = 1920) -> np.ndarray:
    return np.full((height, width, 3), 200, dtype=np.uint8)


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
