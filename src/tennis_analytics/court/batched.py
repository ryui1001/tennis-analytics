"""Vectorized geometry kernels for scoring court homography candidates.

The scalar helpers in :mod:`solve` are the reference implementation. These
kernels perform the same arithmetic on batches of candidates so that the
per-candidate Python and small-array overhead disappears. Constants that only
depend on the court template are built once at import time.
"""

import numpy as np

from tennis_analytics.court.geometry import (
    COURT_CORNERS_M,
    MARKING_SAMPLES,
    MIN_SAMPLES_INSIDE,
    court_markings,
    sample_segment,
)
from tennis_analytics.court.homography import line_from_points

EVIDENCE_SAMPLES = MARKING_SAMPLES
MIN_INSIDE_SAMPLES = MIN_SAMPLES_INSIDE


def _samples_with_w(points: np.ndarray) -> np.ndarray:
    return np.column_stack([points, np.ones(len(points))])


MARKING_SAMPLES_H: np.ndarray = np.stack(
    [
        _samples_with_w(sample_segment(line.p0, line.p1, EVIDENCE_SAMPLES))
        for line in court_markings()
    ]
)
COURT_CORNERS_H: np.ndarray = _samples_with_w(COURT_CORNERS_M)
SEED_CONSTRAINT_Q: np.ndarray = np.stack(
    [
        np.array(
            [
                [a, 0.0, 0.0, b, 0.0, 0.0, c, 0.0, 0.0],
                [0.0, a, 0.0, 0.0, b, 0.0, 0.0, c, 0.0],
                [0.0, 0.0, a, 0.0, 0.0, b, 0.0, 0.0, c],
            ]
        )
        for a, b, c in (
            line_from_points(line.p0, line.p1) for line in court_markings()
        )
    ]
)


def _svd_batch(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    try:
        return np.linalg.svd(matrix, full_matrices=True)[1:]
    except np.linalg.LinAlgError:
        singular_values = np.zeros((len(matrix), min(matrix.shape[-2:])))
        vh = np.zeros((len(matrix), matrix.shape[-1], matrix.shape[-1]))
        for index, rows in enumerate(matrix):
            try:
                values, vectors = np.linalg.svd(rows, full_matrices=True)[1:]
                singular_values[index] = values
                vh[index] = vectors
            except np.linalg.LinAlgError:
                continue
        return singular_values, vh


def homographies_from_constraints(
    constraints: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve ``l' ~ inv(H).T @ l`` for every candidate in one batch.

    ``constraints`` has shape ``(N, 12, 9)``. The returned ``H`` has shape
    ``(N, 3, 3)`` and ``valid`` is false for candidates whose constraints do
    not determine a homography; the scalar solver raises there and the caller
    skips the candidate.
    """
    constraints = np.asarray(constraints, dtype=float)
    count = len(constraints)
    singular_values, vh = _svd_batch(constraints)
    valid = singular_values[:, -2] >= 1e-9
    M = vh[:, -1].reshape(count, 3, 3)
    try:
        H = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        H = np.zeros((count, 3, 3))
        for index in range(count):
            try:
                H[index] = np.linalg.inv(M[index])
            except np.linalg.LinAlgError:
                valid[index] = False
    valid &= np.all(np.isfinite(H), axis=(1, 2))
    # np.isclose(value, 0.0) uses atol=1e-8 here; rtol contributes nothing.
    valid &= np.abs(H[:, 2, 2]) > 1e-8
    normalised = np.divide(
        H,
        H[:, 2:3, 2:3],
        out=np.zeros_like(H),
        where=valid[:, None, None],
    )
    return normalised, valid


def project_samples(
    H_batch: np.ndarray, samples_h: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project ``(N, 3, 3)`` times ``(M, K, 3)`` into ``(N, M, K, 2)``.

    ``valid[n, m]`` is false when any sample of marking ``m`` under candidate
    ``n`` lands on the horizon, which makes the whole marking unusable.
    """
    H_batch = np.asarray(H_batch, dtype=float)
    samples_h = np.asarray(samples_h, dtype=float)
    mapped = np.einsum("nij,mkj->nmki", H_batch, samples_h, optimize=True)
    w = mapped[..., 2]
    horizon = np.isclose(w, 0.0)
    points = np.divide(
        mapped[..., :2],
        w[..., None],
        out=np.full(mapped[..., :2].shape, np.nan),
        where=~horizon[..., None],
    )
    return points, ~np.any(horizon, axis=-1)


def line_supports(
    H_batch: np.ndarray,
    samples_h: np.ndarray,
    distance: np.ndarray,
    tolerance_px: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the fraction of each marking's samples near a white pixel.

    Mirrors ``_line_evidence``: a marking needs at least 12 samples inside the
    image, uses the rounded sample position to read the distance map, and
    reports zero support when it cannot be measured.
    """
    points, horizon_ok = project_samples(H_batch, samples_h)
    height, width = distance.shape
    u = points[..., 0]
    v = points[..., 1]
    inside = (
        horizon_ok[..., None]
        & (u >= 1.0)
        & (u < width - 1.0)
        & (v >= 1.0)
        & (v < height - 1.0)
    )
    count = np.count_nonzero(inside, axis=-1)
    valid = horizon_ok & (count >= MIN_INSIDE_SAMPLES)

    with np.errstate(invalid="ignore"):
        columns = np.rint(u).astype(np.int64)
        rows = np.rint(v).astype(np.int64)
    flat = np.asarray(distance).reshape(-1)
    indices = np.clip(rows, 0, height - 1) * width + np.clip(columns, 0, width - 1)
    values = flat[indices]
    near = (values <= tolerance_px) & inside
    supports = np.divide(
        np.count_nonzero(near, axis=-1),
        count,
        out=np.zeros(count.shape, dtype=float),
        where=count > 0,
    )
    return np.where(valid, supports, 0.0), valid


def corners_in_valid_order(H_batch: np.ndarray) -> np.ndarray:
    """Vectorized equivalent of ``_corner_order_is_valid``."""
    corners, horizon_ok = project_samples(H_batch, COURT_CORNERS_H[:, None, :])
    corners = corners[:, :, 0, :]
    valid = horizon_ok.all(axis=1) & np.all(np.isfinite(corners), axis=(1, 2))
    near_left, near_right, far_right, far_left = (
        corners[:, 0],
        corners[:, 1],
        corners[:, 2],
        corners[:, 3],
    )
    valid &= (near_left[:, 1] + near_right[:, 1]) > (far_left[:, 1] + far_right[:, 1])
    valid &= (near_left[:, 0] + far_left[:, 0]) < (near_right[:, 0] + far_right[:, 0])
    area = np.zeros(len(corners))
    for index in range(4):
        following = (index + 1) % 4
        area += (
            corners[:, index, 0] * corners[:, following, 1]
            - corners[:, following, 0] * corners[:, index, 1]
        )
    return valid & (area < 0.0)


def plausible_courts(H_batch: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    """Vectorized equivalent of ``_is_plausible``.

    The constants are imported lazily because solve_candidates imports this
    module at load time, and the direct reference would make the pair cyclic.
    """
    from tennis_analytics.court.solve_candidates import (
        MIN_AREA_FRACTION,
        MIN_FAR_WIDTH_FRACTION,
        MIN_NEAR_TO_FAR_RATIO,
        MIN_NEAR_WIDTH_FRACTION,
    )

    corners, horizon_ok = project_samples(H_batch, COURT_CORNERS_H[:, None, :])
    corners = corners[:, :, 0, :]
    height, width = image_shape
    valid = horizon_ok.all(axis=1) & np.all(np.isfinite(corners), axis=(1, 2))
    limit = max(height, width)
    valid &= np.all(corners >= -0.5 * limit, axis=(1, 2))
    valid &= np.all(corners <= 1.5 * limit, axis=(1, 2))
    near_width = np.linalg.norm(corners[:, 1] - corners[:, 0], axis=1)
    far_width = np.linalg.norm(corners[:, 2] - corners[:, 3], axis=1)
    valid &= near_width >= MIN_NEAR_WIDTH_FRACTION * width
    valid &= far_width >= MIN_FAR_WIDTH_FRACTION * width
    valid &= near_width >= MIN_NEAR_TO_FAR_RATIO * far_width
    x = corners[:, :, 0]
    y = corners[:, :, 1]
    area = 0.5 * np.abs(
        np.sum(x * np.roll(y, -1, axis=1), axis=1)
        - np.sum(y * np.roll(x, -1, axis=1), axis=1)
    )
    return valid & (area >= MIN_AREA_FRACTION * width * height)
