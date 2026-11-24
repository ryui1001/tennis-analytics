"""Tests for the per-observation court-plane noise model.

The cache carries both the pixel contact and the court metres, so each shot
holds thousands of (pixel, metre) correspondences produced by its own
calibration. The model refits that mapping per shot (a plain DLT), takes
its 2x2 Jacobian at each observation, and turns a fixed pixel uncertainty
into a court covariance - clamped so a far corner can never claim 5 m of
certainty or a near player 1 mm of it.
"""

import numpy as np
import pytest

from tennis_analytics.track.noise_model import (
    MAX_OBS_SD_M,
    MIN_OBS_SD_M,
    OBS_PIXEL_SD_PX,
    estimate_observation_covariances,
)
from tennis_analytics.track.observation import AppearanceSample, TrackObservation


def _obs(
    t_s: float,
    det_index: int,
    shot_start_s: float,
    contact_px: tuple[float, float],
    contact_m: tuple[float, float],
) -> TrackObservation:
    return TrackObservation(
        t_s=t_s,
        det_index=det_index,
        shot_start_s=shot_start_s,
        contact_m=contact_m,
        confidence=0.9,
        contact_conf=0.9,
        appearance=AppearanceSample(None, None, None, None, None),
        bbox_px=(contact_px[0] - 20.0, contact_px[1] - 100.0, contact_px[0] + 20.0, contact_px[1]),
        contact_px=contact_px,
    )


def _pairs_from(
    H_px2m: np.ndarray, pixels: list[tuple[float, float]]
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """(pixel, metre) correspondences exactly under a known mapping."""
    pairs = []
    for u, v in pixels:
        w = H_px2m @ np.array([u, v, 1.0])
        pairs.append(((u, v), (float(w[0] / w[2]), float(w[1] / w[2]))))
    return pairs


def _observations(
    H_px2m: np.ndarray,
    pixels: list[tuple[float, float]],
    shot: float = 0.0,
    t0: float = 0.0,
):
    return [
        _obs(t0 + 0.5 * k, k, shot, px, m)
        for k, (px, m) in enumerate(_pairs_from(H_px2m, pixels))
    ]


def test_noise_constants_are_the_accepted_band() -> None:
    assert OBS_PIXEL_SD_PX == 2.0
    assert MIN_OBS_SD_M == 0.12
    assert MAX_OBS_SD_M == 1.40


def test_affine_scale_maps_pixel_noise_to_metre_variance() -> None:
    # 5 px per metre: 2 px of contact noise is 0.4 m, inside the clamp band.
    H = np.array([[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 1.0]])
    observations = _observations(
        H, [(100.0, 200.0), (300.0, 200.0), (500.0, 400.0), (700.0, 600.0), (200.0, 500.0)]
    )

    covs = estimate_observation_covariances(observations)

    assert len(covs) == 5
    cov = covs[(0.5, 1)]
    assert cov == pytest.approx((OBS_PIXEL_SD_PX * 0.2) ** 2 * np.eye(2), rel=1e-6)


def test_perspective_spreads_far_points_more_than_near_ones() -> None:
    # Metres per pixel grows toward the bottom row; the far extreme also
    # proves the upper clamp bites (2 px * 0.83 m/px would be sd 1.67 m).
    H = np.array([[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, -0.0004, 1.0]])
    observations = _observations(
        H,
        [
            (400.0, 100.0),
            (600.0, 100.0),
            (400.0, 300.0),
            (600.0, 500.0),
            (400.0, 1900.0),
            (600.0, 1900.0),
        ],
    )

    covs = estimate_observation_covariances(observations)

    near = covs[(0.0, 0)]
    far = covs[(2.5, 5)]
    assert np.trace(far) > np.trace(near)
    assert np.linalg.eigvalsh(far).max() == pytest.approx(MAX_OBS_SD_M**2, rel=1e-6)


def test_covariances_are_clamped_to_the_floor() -> None:
    # 20 px per metre: 2 px is 0.1 m, under the 0.12 m floor.
    H = np.array([[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 1.0]])
    observations = _observations(
        H, [(100.0, 200.0), (300.0, 200.0), (500.0, 400.0), (700.0, 600.0)]
    )

    covs = estimate_observation_covariances(observations)

    for cov in covs.values():
        assert np.linalg.eigvalsh(cov).min() >= MIN_OBS_SD_M**2 - 1e-12
    assert np.linalg.eigvalsh(covs[(0.0, 0)]).min() == pytest.approx(
        MIN_OBS_SD_M**2, rel=1e-6
    )


def test_shot_with_too_few_correspondences_gets_no_covariance() -> None:
    H = np.array([[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 1.0]])
    observations = _observations(H, [(100.0, 200.0), (300.0, 200.0), (500.0, 400.0)])

    assert estimate_observation_covariances(observations) == {}


def test_observations_without_pixels_are_skipped() -> None:
    """Hand-built rows carry no pixels: the tracker keeps its scalar default."""
    observation = TrackObservation(
        t_s=1.0,
        det_index=0,
        shot_start_s=0.0,
        contact_m=(1.0, 2.0),
        confidence=0.9,
        contact_conf=0.9,
        appearance=AppearanceSample(None, None, None, None, None),
    )

    assert estimate_observation_covariances([observation]) == {}


def test_each_shot_is_fitted_from_its_own_correspondences() -> None:
    near_H = np.array([[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 1.0]])
    far_H = np.array([[0.05, 0.0, 0.0], [0.0, 0.05, 0.0], [0.0, 0.0, 1.0]])
    pixels = [(100.0, 200.0), (300.0, 200.0), (500.0, 400.0), (700.0, 600.0)]
    observations = _observations(near_H, pixels, shot=0.0) + _observations(
        far_H, pixels, shot=100.0, t0=10.0
    )

    covs = estimate_observation_covariances(observations)

    near_cov = covs[(0.0, 0)]
    far_cov = covs[(10.0, 0)]
    assert np.trace(near_cov) > np.trace(far_cov)


def test_the_dlt_fit_asks_numpy_for_the_economy_svd(monkeypatch) -> None:
    """A real shot holds hundreds of thousands of pairs. The default
    ``full_matrices=True`` allocates a (2N)x(2N) U matrix - 1.3 TiB at the
    426k pairs of ``sample1-near-1080p30-full`` - so the fit must request
    the economy decomposition explicitly."""
    from tennis_analytics.track import noise_model

    calls: list[bool] = []
    real_svd = np.linalg.svd

    def spy_svd(a, full_matrices=True, compute_uv=True):
        calls.append(bool(full_matrices))
        return real_svd(a, full_matrices=full_matrices, compute_uv=compute_uv)

    monkeypatch.setattr(noise_model.np.linalg, "svd", spy_svd)
    H = np.array([[0.2, 0.0, 0.0], [0.0, 0.2, 0.0], [0.0, 0.0, 1.0]])
    observations = _observations(
        H, [(100.0, 200.0), (300.0, 200.0), (500.0, 400.0), (700.0, 600.0), (200.0, 500.0)]
    )

    covs = estimate_observation_covariances(observations)

    assert len(covs) == len(observations)
    assert calls, "the DLT fit no longer goes through svd"
    assert not any(calls), "svd must be called with full_matrices=False"
