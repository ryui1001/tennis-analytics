"""Tests for the person-observation contract and the backend registry."""

import numpy as np
import pytest

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.detect import base
from tennis_analytics.detect.base import (
    ANKLE_KEYS,
    PersonObservation,
    bbox_bottom_center,
    get_backend,
    register_backend,
    with_court_position,
)


class _StubBackend:
    name = "stub"

    def detect(self, frame_bgr: np.ndarray) -> list[PersonObservation]:
        return []

    def stats(self) -> dict[str, float]:
        return {"peak_gpu_mb": 12.0}


def _observation(contact_px: tuple[float, float] | None) -> PersonObservation:
    return PersonObservation(
        bbox_px=(10.0, 20.0, 60.0, 170.0),
        key_px={"left_ankle": (30.0, 150.0)},
        key_conf={"left_ankle": 0.9},
        contact_px=contact_px,
        contact_m=None,
        contact_conf=0.8,
        confidence=0.7,
        backend="stub",
    )


def _cal() -> Calibration:
    return Calibration(
        H=np.array([[1640.0, 954.0, 19743.1], [0.0, 538.7, 13697.4], [0.0, 1.0, 20.695]]),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1],
        k1=0.0,
        image_shape=(1080, 1920),
    )


def test_registered_backend_is_returned_by_name() -> None:
    register_backend("stub-test", _StubBackend)
    backend = get_backend("stub-test")
    assert backend.name == "stub"
    assert backend.detect(np.zeros((4, 4, 3), np.uint8)) == []
    assert backend.stats() == {"peak_gpu_mb": 12.0}


def test_unknown_backend_lists_the_available_names() -> None:
    register_backend("listed-test", _StubBackend)
    with pytest.raises(KeyError) as error:
        get_backend("absent-test")
    assert "listed-test" in str(error.value)
    assert "absent-test" in str(error.value)


def test_ankle_keys_are_the_two_coco_ankles() -> None:
    assert ANKLE_KEYS == ("left_ankle", "right_ankle")


def test_with_court_position_fills_contact_m() -> None:
    moved = with_court_position(_observation((960.0, 540.0)), _cal())
    assert moved.contact_m is not None
    expected = np.linalg.inv(_cal().H) @ np.array([960.0, 540.0, 1.0])
    expected = expected[:2] / expected[2]
    assert np.allclose(moved.contact_m, expected, atol=1e-9)
    assert moved.contact_px == (960.0, 540.0)
    assert moved.confidence == 0.7


def test_with_court_position_keeps_none_contact() -> None:
    obs = _observation(None)
    assert with_court_position(obs, _cal()) is obs


def test_available_backends_is_a_tuple_of_names() -> None:
    register_backend("tuple-test", _StubBackend)
    names = base.available_backends()
    assert isinstance(names, tuple)
    assert "tuple-test" in names


def test_bbox_bottom_center() -> None:
    assert bbox_bottom_center((10.0, 20.0, 30.0, 40.0)) == (20.0, 40.0)
