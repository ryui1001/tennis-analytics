"""Per-observation court noise, read out of the cache's own geometry.

The observation cache carries both ``contact_px`` and ``x_m/y_m``, so every
shot holds thousands of pixel-to-metre correspondences produced by its own
calibration. Refitting that mapping per shot (a plain DLT) and taking its
2x2 Jacobian at an observation turns a fixed pixel uncertainty into a
court-plane covariance: near the camera a pixel is centimetres, deep at the
fence it is metres, and the Kalman should know the difference.

The eigenvalues are clamped to ``[MIN_OBS_SD_M, MAX_OBS_SD_M]`` per axis:
a far corner may not claim millimetre certainty, and no point may be called
more precise than the contact estimator itself. Shots too short to fit a
homography, or rows without pixels, simply get no entry - the caller keeps
its scalar default rather than a guessed one.
"""

import math
from collections.abc import Sequence

import numpy as np

from tennis_analytics.track.observation import TrackObservation

OBS_PIXEL_SD_PX = 2.0
"""Standard deviation of the ground-contact pixel itself (sole/ankle fit)."""

MIN_OBS_SD_M = 0.12
"""Court-plane sd floor: the contact estimator is never sharper than this."""

MAX_OBS_SD_M = 1.40
"""Court-plane sd ceiling: beyond this the metres are not worth fusing much."""

_MIN_DLT_PAIRS = 4
"""A homography has 8 degrees of freedom; 4 point pairs are the minimum."""


def estimate_observation_covariances(
    observations: Sequence[TrackObservation],
    *,
    pixel_sd_px: float = OBS_PIXEL_SD_PX,
) -> dict[tuple[float, int], np.ndarray]:
    """Fit each shot's pixel-to-metre mapping and return ``(t_s, det_index)``
    keyed 2x2 court covariances for the rows that have both pixel and metre
    contact. Everything else is absent, not approximated."""
    by_shot: dict[float, list[TrackObservation]] = {}
    for obs in observations:
        if obs.contact_px is None or obs.contact_m is None:
            continue
        by_shot.setdefault(obs.shot_start_s, []).append(obs)

    covariances: dict[tuple[float, int], np.ndarray] = {}
    for rows in by_shot.values():
        homography = _fit_pixel_to_metres(rows)
        if homography is None:
            continue
        for obs in rows:
            cov = _covariance_at(homography, obs.contact_px, pixel_sd_px)
            if cov is not None:
                covariances[(obs.t_s, obs.det_index)] = cov
    return covariances


def _fit_pixel_to_metres(rows: Sequence[TrackObservation]) -> np.ndarray | None:
    """DLT homography from the rows' own (pixel, metre) pairs, or None.

    The pairs come from one calibration, so the fit is near-exact; a shot
    whose points are degenerate (a rank-deficient design) is refused.
    """
    if len(rows) < _MIN_DLT_PAIRS:
        return None
    design = np.zeros((2 * len(rows), 9), dtype=np.float64)
    for index, obs in enumerate(rows):
        u, v = obs.contact_px
        x_m, y_m = obs.contact_m
        row_a = 2 * index
        design[row_a] = [u, v, 1.0, 0.0, 0.0, 0.0, -x_m * u, -x_m * v, -x_m]
        design[row_a + 1] = [0.0, 0.0, 0.0, u, v, 1.0, -y_m * u, -y_m * v, -y_m]
    try:
        # Economy SVD: a real shot holds hundreds of thousands of pairs, and
        # the default full_matrices=True would allocate a (2N)x(2N) U matrix.
        _, singular_values, vh = np.linalg.svd(design, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if singular_values[-2] <= 1e-10 * singular_values[0]:
        return None  # degenerate layout (collinear or coincident): no unique mapping
    homography = vh[-1].reshape(3, 3)
    if abs(homography[2, 2]) < 1e-12:
        return None
    return homography / homography[2, 2]


def _covariance_at(
    homography: np.ndarray, contact_px: tuple[float, float], pixel_sd_px: float
) -> np.ndarray | None:
    """Push the pixel uncertainty through the mapping's Jacobian, clamped."""
    u, v = contact_px
    w = float(homography[2, 0] * u + homography[2, 1] * v + homography[2, 2])
    if abs(w) < 1e-9:
        return None  # the point sits on the mapping's horizon: no trustworthy scale
    w2 = w * w
    jacobian = np.array(
        [
            [
                (homography[0, 0] * w - homography[0, 2] * homography[2, 0]) / w2,
                (homography[0, 1] * w - homography[0, 2] * homography[2, 1]) / w2,
            ],
            [
                (homography[1, 0] * w - homography[1, 2] * homography[2, 0]) / w2,
                (homography[1, 1] * w - homography[1, 2] * homography[2, 1]) / w2,
            ],
        ],
        dtype=np.float64,
    )
    covariance = (pixel_sd_px**2) * (jacobian @ jacobian.T)
    covariance = (covariance + covariance.T) / 2.0
    return _clamp_eigenvalues(covariance)


def _clamp_eigenvalues(covariance: np.ndarray) -> np.ndarray:
    """Rescale the symmetric 2x2 so each axis sd lies in the accepted band."""
    values, vectors = np.linalg.eigh(covariance)
    low = MIN_OBS_SD_M**2
    high = MAX_OBS_SD_M**2
    clamped = np.clip(values, low, high)
    if math.isclose(float(np.max(clamped)), float(np.min(clamped)), rel_tol=1e-12):
        return clamped[0] * np.eye(2, dtype=np.float64)
    result = vectors @ np.diag(clamped) @ vectors.T
    return (result + result.T) / 2.0
