"""Tests for anchor-based sub-pixel camera drift estimation.

Frames are synthetic: fixed-seed noise blurred just enough for the corner
detector and the Lucas-Kanade pyramid to have real structure to follow.
The truth matrices are hand-built similarities, so an estimate can only
pass by actually recovering the motion it was shown.
"""

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from tennis_analytics.video import drift
from tennis_analytics.video.drift import estimate_drift
from tennis_analytics.video.shots import Shot


def _noise(size: tuple[int, int], seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 256, size, dtype=np.uint8)
    return cv2.GaussianBlur(raw, (5, 5), 0)


def _similarity(angle_deg: float, scale: float, tx: float, ty: float) -> np.ndarray:
    a = math.radians(angle_deg)
    return np.array(
        [
            [scale * math.cos(a), -scale * math.sin(a), tx],
            [scale * math.sin(a), scale * math.cos(a), ty],
            [0.0, 0.0, 1.0],
        ]
    )


def _probe_points(width: int, height: int) -> np.ndarray:
    return np.array(
        [
            [0.0, 0.0],
            [width - 1.0, 0.0],
            [width - 1.0, height - 1.0],
            [0.0, height - 1.0],
            [(width - 1.0) / 2.0, (height - 1.0) / 2.0],
        ]
    )


def _max_map_error_px(estimate: np.ndarray, truth: np.ndarray, pts: np.ndarray) -> float:
    homogeneous = np.hstack([pts, np.ones((len(pts), 1))])
    diff = estimate @ homogeneous.T - truth @ homogeneous.T
    return float(np.max(np.linalg.norm(diff, axis=0)))


def test_estimate_drift_recovers_known_motion() -> None:
    anchor = _noise((480, 640))
    truth = _similarity(0.4, 1.0005, 12.5, -7.25)
    moved = cv2.warpAffine(anchor, truth[:2], (640, 480))

    estimate = estimate_drift(anchor, moved)

    assert estimate.shape == (3, 3)
    assert _max_map_error_px(estimate, truth, _probe_points(640, 480)) < 0.75


def test_estimate_drift_ignores_moving_players() -> None:
    anchor = _noise((480, 640))
    cv2.circle(anchor, (120, 120), 30, 255, -1)
    truth = _similarity(0.4, 1.0005, 12.5, -7.25)
    moved = cv2.warpAffine(anchor, truth[:2], (640, 480))
    cv2.circle(moved, (450, 320), 30, 255, -1)
    cv2.circle(moved, (250, 90), 30, 255, -1)

    estimate = estimate_drift(anchor, moved)

    assert _max_map_error_px(estimate, truth, _probe_points(640, 480)) < 0.75


def test_estimate_drift_scales_back_to_input_pixels() -> None:
    anchor = _noise((1200, 1600))
    truth = _similarity(0.0, 1.0, 12.0, 0.0)
    moved = cv2.warpAffine(anchor, truth[:2], (1600, 1200))

    estimate = estimate_drift(anchor, moved)

    assert _max_map_error_px(estimate, truth, _probe_points(1600, 1200)) < 1.0


def test_estimate_drift_rejects_featureless_frames() -> None:
    flat = np.full((480, 640), 120, np.uint8)

    with pytest.raises(ValueError):
        estimate_drift(flat, flat.copy())


def test_estimate_drift_rejects_motion_beyond_cap() -> None:
    anchor = _noise((480, 640))
    truth = _similarity(0.0, 1.0, 300.0, 0.0)
    moved = cv2.warpAffine(anchor, truth[:2], (640, 480))

    with pytest.raises(ValueError):
        estimate_drift(anchor, moved)


def test_estimate_drift_accepts_scaled_displacement_on_4k() -> None:
    # On 4K (2160x3840), a 90px displacement is ~2.3% of the frame width,
    # which exceeds the 1080p cap of 64px but is well within 4K static drift.
    anchor = _noise((2160, 3840))
    truth = _similarity(0.0, 1.0, 90.0, 0.0)
    moved = cv2.warpAffine(anchor, truth[:2], (3840, 2160))

    estimate = estimate_drift(anchor, moved)
    assert _max_map_error_px(estimate, truth, _probe_points(3840, 2160)) < 1.5



VIDEO = Path("/nonexistent/sample.mp4")
SHOT = Shot(start_s=0.0, end_s=2.0, duration_s=2.0, stability_score=1.0)


def _patch_track(
    monkeypatch: pytest.MonkeyPatch, shifts: list[float | None]
) -> dict[str, list[float]]:
    """Drive the decoding and estimation seams with an explicit shift series.

    The fake frames carry their grid index as brightness, exactly as the shot
    detector's fake does, and ``None`` makes the fake estimator raise - so
    each test drives one point of the track into each branch.
    """
    calls: dict[str, list[float]] = {"anchor_t": []}

    def fake_frame_at(path, t_s):
        calls["anchor_t"].append(t_s)
        return np.full((8, 8, 3), 99, np.uint8)

    def fake_window(path, *, start_s, stop_s, step_s):
        for k, shift in enumerate(shifts):
            yield k * step_s, np.full((8, 8, 3), k % 256, np.uint8)

    def fake_estimate(anchor_frame, frame):
        k = int(frame[0, 0, 0])
        shift = shifts[k]
        if shift is None:
            raise ValueError("not enough trackable features to estimate drift")
        return _similarity(0.0, 1.0, shift, 0.0)

    monkeypatch.setattr(drift, "frame_at", fake_frame_at)
    monkeypatch.setattr(drift, "iter_frames_window", fake_window)
    monkeypatch.setattr(drift, "estimate_drift", fake_estimate)
    return calls


def test_track_covers_grid_and_anchors_at_midpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch_track(monkeypatch, [0.0, 1.0, 90.0, None, 0.0])

    samples = drift.measure_drift_track(VIDEO, SHOT, step_s=0.5)

    assert [sample.t_s for sample in samples] == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0])
    assert all(isinstance(sample, drift.DriftSample) for sample in samples)
    assert calls["anchor_t"] == [1.0]


def test_track_marks_failures_as_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_track(monkeypatch, [0.0, 1.0, 90.0, None, 0.0])

    samples = drift.measure_drift_track(VIDEO, SHOT, step_s=0.5)

    failed = samples[3]
    assert failed.ok is False
    assert failed.matrix == pytest.approx(np.eye(3))


def test_track_flags_outlier_samples(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_track(monkeypatch, [0.0, 1.0, 90.0, None, 0.0])

    samples = drift.measure_drift_track(VIDEO, SHOT, step_s=0.5)

    assert [sample.ok for sample in samples] == [True, True, False, False, True]
    # A demoted sample is a failed point, and failed points carry identity:
    # the measured matrix stays out of the data contract.
    assert samples[2].matrix == pytest.approx(np.eye(3))


def test_explicit_anchor_time_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _patch_track(monkeypatch, [0.0, 1.0, 90.0, None, 0.0])

    drift.measure_drift_track(VIDEO, SHOT, anchor_t=0.5, step_s=0.5)

    assert calls["anchor_t"] == [0.5]


def test_measure_drift_track_prepares_the_anchor_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The anchor's corners are detected once per track, not once per frame.

    Real noise frames are used here (not the fake estimator) so the corner
    detector actually runs: re-detecting on the unchanging anchor for every
    grid frame is the cost this test pins down.
    """
    anchor = _noise((480, 640))
    grid_frames = [
        cv2.warpAffine(anchor, _similarity(0.0, 1.0, shift, 0.0)[:2], (640, 480))
        for shift in (0.0, 2.0, -1.0, 1.0)
    ]
    corner_calls: list[tuple[int, int]] = []
    real_goodFeaturesToTrack = cv2.goodFeaturesToTrack

    def counting_goodFeaturesToTrack(img: np.ndarray, **kwargs: object) -> object:
        corner_calls.append(img.shape[:2])
        return real_goodFeaturesToTrack(img, **kwargs)

    monkeypatch.setattr(drift.cv2, "goodFeaturesToTrack", counting_goodFeaturesToTrack)
    monkeypatch.setattr(drift, "frame_at", lambda path, t_s: anchor)
    monkeypatch.setattr(
        drift,
        "iter_frames_window",
        lambda path, *, start_s, stop_s, step_s: enumerate(grid_frames),
    )

    samples = drift.measure_drift_track(VIDEO, SHOT, step_s=0.5)

    assert len(samples) == len(grid_frames)
    assert [sample.ok for sample in samples] == [True] * len(grid_frames)
    assert len(corner_calls) == 1, (
        f"goodFeaturesToTrack ran {len(corner_calls)} times for one anchor"
    )


SHOT_DENSE = Shot(start_s=0.0, end_s=12.0, duration_s=12.0, stability_score=1.0)


def _patch_dense_track(
    monkeypatch: pytest.MonkeyPatch, shifts: list[float | None], *, fine_step: float
) -> tuple[list[int], list[tuple[float, float, float]]]:
    """A decode seam that honours the requested window, for coarse-pass tests.

    Frames are 1920 px wide so the coarse corner budget is the plain
    ``COARSE_MAX_CORNER_PX``, and each frame's brightness carries its
    *fine*-grid index (the coarse pass reads the same frames at a coarser
    step), which is the index ``shifts`` is written against.
    """
    estimated: list[int] = []
    windows: list[tuple[float, float, float]] = []

    def fake_window(path, *, start_s, stop_s, step_s):
        windows.append((start_s, stop_s, step_s))
        k_min = math.ceil((start_s - 1e-9) / step_s)
        k_max = math.floor((stop_s + 1e-9) / step_s)
        for k in range(k_min, k_max + 1):
            fine_k = round(k * step_s / fine_step)
            yield k * step_s, np.full((8, 1920, 3), fine_k % 256, np.uint8)

    def fake_estimate(anchor_frame, frame):
        k = int(frame[0, 0, 0])
        estimated.append(k)
        shift = shifts[k]
        if shift is None:
            raise ValueError("not enough trackable features to estimate drift")
        return _similarity(0.0, 1.0, shift, 0.0)

    monkeypatch.setattr(
        drift, "frame_at", lambda path, t_s: np.full((8, 1920, 3), 99, np.uint8)
    )
    monkeypatch.setattr(drift, "iter_frames_window", fake_window)
    monkeypatch.setattr(drift, "estimate_drift", fake_estimate)
    return estimated, windows


def test_dense_track_interpolates_still_intervals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """25 grid points on a still camera: only the ~3 s coarse points decode."""
    estimated, _ = _patch_dense_track(monkeypatch, [0.0] * 25, fine_step=0.5)

    samples = drift.measure_drift_track(VIDEO, SHOT_DENSE, step_s=0.5)

    assert [sample.t_s for sample in samples] == pytest.approx(
        [k * 0.5 for k in range(25)]
    )
    assert all(sample.ok for sample in samples)
    assert sorted(set(estimated)) == [0, 6, 12, 18, 24]
    for sample in samples:
        assert sample.matrix == pytest.approx(np.eye(3), abs=1e-9)


def test_dense_track_measures_every_point_when_coarse_samples_disagree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """1.2 px of drift per 3 s exceeds the 0.6 px corner budget: measure all."""
    estimated, _ = _patch_dense_track(monkeypatch, [0.2 * k for k in range(25)], fine_step=0.5)

    samples = drift.measure_drift_track(VIDEO, SHOT_DENSE, step_s=0.5)

    assert sorted(set(estimated)) == list(range(25))
    assert all(sample.ok for sample in samples)


def test_interpolated_matrices_lie_between_their_coarse_brackets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """0.4 px per 3 s is inside the budget, so the middle is the midpoint."""
    estimated, _ = _patch_dense_track(monkeypatch, [0.4 * (k // 6) for k in range(25)], fine_step=0.5)

    samples = drift.measure_drift_track(VIDEO, SHOT_DENSE, step_s=0.5)

    assert sorted(set(estimated)) == [0, 6, 12, 18, 24]
    expected = _similarity(0.0, 1.0, 0.2, 0.0)
    assert samples[3].matrix == pytest.approx(expected, abs=1e-9)


def test_dense_track_measures_only_the_intervals_that_need_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Still for 6 s then moving: interpolate the still, measure the motion."""
    shifts = [0.0] * 13 + [float(k - 12) for k in range(13, 25)]
    estimated, _ = _patch_dense_track(monkeypatch, shifts, fine_step=0.5)

    samples = drift.measure_drift_track(VIDEO, SHOT_DENSE, step_s=0.5)

    # Coarse points 0/6/12 all read 0.0 -> interiors 1-5 and 7-11 interpolate;
    # 12->18 and 18->24 disagree by 6 px -> every interior point is measured.
    assert sorted(set(estimated)) == [
        0, 6, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    ]
    assert all(sample.ok for sample in samples)


def test_failed_coarse_point_falls_back_to_fine_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refused coarse point makes both intervals around it untrusted."""
    shifts = [0.0] * 25
    shifts[12] = None
    estimated, _ = _patch_dense_track(monkeypatch, shifts, fine_step=0.5)

    samples = drift.measure_drift_track(VIDEO, SHOT_DENSE, step_s=0.5)

    assert sorted(set(estimated)) == [
        0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24,
    ]
    assert samples[12].ok is False
    assert samples[12].matrix == pytest.approx(np.eye(3))


def test_short_or_coarse_grid_tracks_are_measured_point_by_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The coarse pass needs > 20 points at a step under 1.5 s to be worth it."""
    estimated, _ = _patch_dense_track(monkeypatch, [0.0] * 13, fine_step=1.0)
    samples = drift.measure_drift_track(VIDEO, SHOT_DENSE, step_s=1.0)
    assert len(samples) == 13
    assert sorted(set(estimated)) == list(range(13))

    estimated, _ = _patch_dense_track(monkeypatch, [0.0] * 25, fine_step=1.5)
    shot_long = Shot(start_s=0.0, end_s=36.0, duration_s=36.0, stability_score=1.0)
    samples = drift.measure_drift_track(VIDEO, shot_long, step_s=1.5)
    assert len(samples) == 25
    assert sorted(set(estimated)) == list(range(25))
