"""Continuous per-frame rotation tracking and bidirectional smoothing (Task 5).

The bundle adjustment (``bundle.py``) fixes one physical rig per segment from
a handful of anchors. This module answers the question for *every* frame:
which way was the camera turned, at 30 fps, through pans, handheld shake and
short occlusions — without ever warping.

Two primitives do the work:

* :func:`_estimate_interframe_rotation` — optical-flow odometry. Sparse
  corners on a 480 px wide grey frame are tracked with ``calcOpticalFlowPyrLK``
  and matched as ray pairs normalised by the known intrinsics; because the
  rig's camera centre is fixed, a tripod's ray-to-ray map between two frames
  is exactly a rotation, so a RANSAC Wahba solve (3x3 SVD) returns the tiny
  inter-frame rotation in well under a millisecond. This keeps the next
  frame's predicted line positions inside a couple of pixels even during a
  fast pan, which is what stops the narrow corridor search from ever losing
  the line;
* :func:`track_segment_rotations` — a batched corridor pass (64 frames at a
  time, so images are released batch by batch) collapses every reading into a
  per-frame information matrix and gradient, and one block-tridiagonal
  (bandwidth ``2d``) Gauss-Newton solve through ``scipy.linalg.solveh_banded``
  ties the whole segment together at once: observation terms, an odometry
  transition prior and an angular-acceleration penalty. The same factorisation
  yields each frame's marginal covariance ``rot_cov`` for free.

The state labelling is what downstream stages read: ``POSE_LOCKED`` while the
corridors hold, ``POSE_COASTING`` through a support dip of at most two seconds
(the smoothed trajectory itself is output — never an identity or a
representative matrix), and ``POSE_ABSENT`` only after more than two seconds
below the absent support floor.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace

import cv2
import numpy as np
from scipy.linalg import solveh_banded

from tennis_analytics.court.geometry import court_markings_3d
from tennis_analytics.court.homography import distort_points, undistort_points
from tennis_analytics.court.ridge import BBOX_INFLATE_PX, measure_corridor_profiles
from tennis_analytics.court.rig import (
    MIN_CAMERA_DEPTH_M,
    POSE_ABSENT,
    POSE_COASTING,
    POSE_LOCKED,
    FrameCameraPose,
    SegmentRig,
    intrinsic_matrix,
    matrix_to_rodrigues,
    project_points_3d,
    rodrigues_to_matrix,
    rotvecs_to_matrices,
)

# Odometry: a 480 px wide grey frame is enough to pin a rotation, and 120
# corners keep the RANSAC loop in the sub-millisecond range.
ODOM_WIDTH_PX = 480
ODOM_MAX_CORNERS = 120
ODOM_QUALITY_LEVEL = 0.01
ODOM_MIN_DISTANCE_PX = 12
ODOM_WIN_SIZE_PX = 21
ODOM_RANSAC_ITERS = 24
ODOM_INLIER_ANGLE_RAD = 2e-3
ODOM_MIN_TRACKED = 8
ODOM_MIN_INLIERS = 4

# Tracker.
BATCH_FRAMES = 64
GN_ITERATIONS = 3
HUBER_F_SCALE = 1.5
# Process noise on the deviation from the odometry step, per sqrt(second).
# Tight enough that a handful of frames of corridor noise average away, loose
# enough that a real pan passes through when the odometry confirms it.
SIGMA_ODOM_RAD_SQRT_S = 0.003
# When the odometry has no confidence (blur, a blank frame) keep a weak
# continuity link instead of cutting the chain: the floor scales the prior.
ODOM_CONF_FLOOR = 0.05
# Process noise on angular acceleration, per second^1.5. Damps per-frame
# measurement noise while a steady pan's acceleration stays cheap.
SIGMA_ACCEL_RAD_SQRT_S3 = 0.02
# Weak pull of an unused zoom toward 1.0 so the 4-DoF block stays invertible.
ZOOM_RIDGE = 1e4
# Absolute central-difference steps for the per-frame corridor Jacobians.
FD_STEP_ROT_RAD = 1e-4
# Corridor samples per vectorised assembly pass: the working set scales with
# the sample count, not the frame count, so capping samples bounds the chunk
# at a few tens of MB whatever the corridor density — a 20-minute segment
# never stacks more than one chunk of temporaries at a time.
ASSEMBLE_CHUNK_SAMPLES = 49152
FD_STEP_LOG_ZOOM = 1e-4
# A Gauss-Newton step this long is a runaway, not a refinement.
MAX_STEP_RAD = 0.05
# Numerical floor added to every diagonal block.
DIAG_RIDGE = 1e-9

# State labelling thresholds from the plan.
LOCK_SUPPORT = 0.45
LOCK_MEDIAN_ERROR_PX = 6.0
ABSENT_SUPPORT = 0.25
ABSENT_MIN_S = 2.0
# A corridor reading only counts toward support when its matched-filter peak
# carries real ridge contrast: the weight is peak/40 grey levels, float noise
# on a flat corridor sits at ~1e-6 of that, a genuine (even blurred) line at
# 0.3 and up.
SUPPORT_MIN_WEIGHT = 0.1
# Reference frame width the corridor and lock thresholds are tuned on. A
# wider frame sees the same angle in proportionally more pixels, so both
# trackers scale their effective corridor and lock gate by width / 1920 —
# otherwise a 4K corridor is only half as wide in angle and a 7.9 px 4K
# reprojection fails a gate that 3.9 px would pass at 1080p.
SCALE_REF_WIDTH_PX = 1920.0
# Closed-loop streaming: a frame's own corridors nudge the running rotation
# when at least this fraction of the court reads back with ridge contrast.
CLOSED_LOOP_MIN_SUPPORT = 0.35
# Relative Levenberg damping on the closed-loop 3x3 solve.
CLOSED_LOOP_RIDGE = 1e-4
# Frames held before one corridor call: below the ridge sampler's torch floor
# the GPU path stays idle, and holding more would let the closed-loop
# prediction wander out of the corridor before the next nudge corrects it.
STREAM_BATCH_FRAMES = 16
# Seconds the corridor may stay lost before the tracker stops trusting its
# own odometry chain and asks the caller's relock_fn for a fresh pose.
RELOCK_AFTER_S = 0.5
# Minimum time between heavy relock_fn attempts while a gap stays dark so a
# multi-second cut never polls an initializer at frame rate.
RELOCK_COOLDOWN_S = 2.0
# A relock candidate is confirmed through a corridor this many times wider:
# a jump the odometry could not follow is by definition outside the window.
RELOCK_WINDOW_FACTOR = 4


def _resolution_scale(rig: SegmentRig) -> float:
    """Pixel-count factor of this rig's frame against the 1920 px reference."""
    return max(1.0, float(rig.image_shape[1]) / SCALE_REF_WIDTH_PX)


def _as_gray(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame)
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


# ---------------------------------------------------------------------------
# Inter-frame rotation odometry
# ---------------------------------------------------------------------------


def _downscale(gray: np.ndarray) -> tuple[np.ndarray, float]:
    height, width = gray.shape
    scale = ODOM_WIDTH_PX / float(width)
    small = cv2.resize(
        gray, (ODOM_WIDTH_PX, max(1, round(height * scale))), interpolation=cv2.INTER_AREA
    )
    return small, scale


def _ray_vectors(
    pixels_full_res: np.ndarray, rig: SegmentRig, pose: FrameCameraPose
) -> np.ndarray:
    """Unit camera rays for full-resolution pixels under the pose's intrinsics."""
    ideal = undistort_points(pixels_full_res, rig.k1, tuple(rig.image_shape))
    homogeneous = np.hstack([ideal, np.ones((len(ideal), 1))])
    rays = homogeneous @ np.linalg.inv(intrinsic_matrix(rig, pose)).T
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


def _kabsch_rotation(from_rays: np.ndarray, to_rays: np.ndarray) -> np.ndarray:
    """The rotation minimising ``sum ||to - R @ from||^2`` (Wahba, 3x3 SVD)."""
    M = to_rays.T @ from_rays
    left, _, right_t = np.linalg.svd(M)
    flip = np.diag([1.0, 1.0, math.copysign(1.0, float(np.linalg.det(left @ right_t)))])
    return left @ flip @ right_t


def _angular_errors(from_rays: np.ndarray, to_rays: np.ndarray, R: np.ndarray) -> np.ndarray:
    rotated = from_rays @ R.T
    cos = np.clip(np.einsum("ij,ij->i", to_rays, rotated), -1.0, 1.0)
    return np.arccos(cos)


def _estimate_interframe_rotation(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    rig: SegmentRig,
    prev_pose: FrameCameraPose,
    curr_pose: FrameCameraPose,
    *,
    exclude_mask: np.ndarray | None = None,
    max_corners: int = ODOM_MAX_CORNERS,
    ransac_iters: int = ODOM_RANSAC_ITERS,
    inlier_angle_rad: float = ODOM_INLIER_ANGLE_RAD,
) -> tuple[np.ndarray, float]:
    """Return ``(dR, confidence)`` mapping frame ``t-1`` camera rays to frame ``t``.

    With the rig's camera centre fixed, the ray a static scene point traces
    between two frames is exactly ``p_t = R_t R_{t-1}^T p_{t-1}``, so a Wahba
    solve on tracked ray pairs recovers the inter-frame rotation with no depth
    knowledge at all. ``confidence`` is the inlier fraction of the tracked
    pairs; a frame with no trackable structure returns the identity with zero
    confidence — an honest "I saw nothing to follow", never a guessed
    rotation.
    """
    prev = _as_gray(prev_gray)
    curr = _as_gray(curr_gray)
    small_prev, scale = _downscale(prev)
    small_curr, _ = _downscale(curr)

    mask: np.ndarray | None = None
    if exclude_mask is not None:
        mask_small, _ = _downscale(_as_gray(exclude_mask))
        mask = np.where(mask_small > 127, 0, 255).astype(np.uint8)

    corners = cv2.goodFeaturesToTrack(
        small_prev,
        maxCorners=int(max_corners),
        qualityLevel=ODOM_QUALITY_LEVEL,
        minDistance=ODOM_MIN_DISTANCE_PX,
        mask=mask,
    )
    if corners is None or len(corners) < ODOM_MIN_TRACKED:
        return np.eye(3), 0.0
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(
        small_prev, small_curr, corners, None, winSize=(ODOM_WIN_SIZE_PX, ODOM_WIN_SIZE_PX)
    )
    ok = status.ravel() == 1
    if int(ok.sum()) < ODOM_MIN_TRACKED:
        return np.eye(3), 0.0
    pixels_prev = corners[ok].reshape(-1, 2) / scale
    pixels_curr = tracked[ok].reshape(-1, 2) / scale
    rays_prev = _ray_vectors(pixels_prev, rig, prev_pose)
    rays_curr = _ray_vectors(pixels_curr, rig, curr_pose)

    rng = np.random.default_rng(0)
    best_inliers = np.zeros(len(rays_prev), dtype=bool)
    best_count = 0
    for _ in range(ransac_iters):
        i, j = rng.choice(len(rays_prev), size=2, replace=False)
        if abs(float(rays_prev[i] @ rays_prev[j])) > 0.999:
            continue  # a collinear pair cannot pin the third axis
        candidate = _kabsch_rotation(rays_prev[[i, j]], rays_curr[[i, j]])
        inliers = _angular_errors(rays_prev, rays_curr, candidate) < inlier_angle_rad
        count = int(inliers.sum())
        if count > best_count:
            best_count = count
            best_inliers = inliers
    if best_count < ODOM_MIN_INLIERS:
        return np.eye(3), 0.0

    dR = _kabsch_rotation(rays_prev[best_inliers], rays_curr[best_inliers])
    final = _angular_errors(rays_prev, rays_curr, dR) < inlier_angle_rad
    return dR, float(final.mean())


# ---------------------------------------------------------------------------
# Initial trajectory: bidirectional odometry integration between anchors
# ---------------------------------------------------------------------------


def _anchor_indices(times: Sequence[float], anchor_poses: Sequence[FrameCameraPose]) -> list[int]:
    """The frame index nearest each anchor's timestamp, ascending and unique."""
    indices = set()
    for pose in anchor_poses:
        offsets = [abs(t - float(pose.t_s)) for t in times]
        indices.add(int(np.argmin(offsets)))
    return sorted(indices)


def _initial_rotations(
    times: Sequence[float],
    odom_dR: Sequence[np.ndarray],
    anchor_poses: Sequence[FrameCameraPose],
    anchor_index: Sequence[int],
) -> np.ndarray:
    """Integrate the anchors through the odometry chain, forward and backward.

    ``chain[i]`` is the accumulated odometry from frame 0, so the rotation
    frame ``i`` inherits from an anchor ``k`` is ``chain[i] chain[k]^T R_k`` —
    one formula for both directions. Between two anchors the two candidate
    rotations are blended on ``SO(3)`` by their time weights, which keeps the
    initial trajectory drift-free in the middle of long segments.
    """
    chain = [np.eye(3)]
    for dR in odom_dR:
        chain.append(dR @ chain[-1])

    anchor_rot = {}
    for index in anchor_index:
        pose = min(anchor_poses, key=lambda p: abs(float(p.t_s) - times[index]))
        anchor_rot[index] = rodrigues_to_matrix(pose.rotvec_rad)

    rotations = np.empty((len(times), 3, 3))
    for i in range(len(times)):
        left = max((k for k in anchor_index if k <= i), default=anchor_index[0])
        right = min((k for k in anchor_index if k >= i), default=anchor_index[-1])
        left_R = chain[i] @ chain[left].T @ anchor_rot[left]
        if left == right:
            rotations[i] = left_R
            continue
        right_R = chain[i] @ chain[right].T @ anchor_rot[right]
        span = times[right] - times[left]
        weight = 0.5 if span <= 0.0 else (times[i] - times[left]) / span
        blend = matrix_to_rodrigues(right_R @ left_R.T)
        rotations[i] = rodrigues_to_matrix(weight * blend) @ left_R
    return rotations


# ---------------------------------------------------------------------------
# Corridor observations folded into per-frame information
# ---------------------------------------------------------------------------


def _measure_in_batches(
    grays: Sequence[np.ndarray],
    rig: SegmentRig,
    poses: Sequence[FrameCameraPose],
    batch_frames: int,
    half_window_px: int,
    samples_per_line: int,
) -> list:
    """Corridor measurements for the whole segment, batch by batch.

    Only the measurements survive a batch; the stacked images are released
    immediately, which is what keeps the tracker's memory flat no matter how
    long the segment is.
    """
    all_measurements = []
    offset = 0
    for start in range(0, len(grays), max(1, batch_frames)):
        stop = min(start + max(1, batch_frames), len(grays))
        batch = measure_corridor_profiles(
            np.stack(grays[start:stop]),
            rig,
            poses[start:stop],
            half_window_px=half_window_px,
            samples_per_line=samples_per_line,
        )
        for meas in batch:
            all_measurements.append(replace(meas, frame_index=meas.frame_index + offset))
        offset = stop
    return all_measurements


def _freeze_observations(
    measurements: Sequence, n_frames: int, n_markings: int, samples_per_line: int
) -> list[dict[str, np.ndarray]]:
    """One dict per frame: fixed line targets, normals and corridor weights.

    Like the bundle's ``freeze``, each reading becomes a held-still observed
    point ``u_k + delta s_k * n_k`` so the Gauss-Newton step sees a smooth
    objective instead of a corridor-search step function.
    """
    block = n_markings * samples_per_line
    slots = [0] * n_frames
    frames: list[dict[str, np.ndarray]] = [
        {
            "points": np.empty((block, 3)),
            "targets": np.empty((block, 2)),
            "normals": np.empty((block, 2)),
            "weights": np.zeros(block),
        }
        for _ in range(n_frames)
    ]
    for meas in measurements:
        entry = frames[meas.frame_index]
        start = slots[meas.frame_index]
        stop = start + samples_per_line
        delta = np.where(np.isfinite(meas.deltas_px), meas.deltas_px, 0.0)
        normals = np.nan_to_num(meas.normals)
        # A sample only feeds the residual when every value it carries is
        # finite: a behind-camera point or a degenerate (NaN) normal turns the
        # row into NaN, and 0.0 * NaN is NaN, so even a zero weight cannot
        # neutralise it downstream. Sanitise the arrays and force such samples
        # to zero weight so nothing poisons the block matrix.
        finite = (
            np.isfinite(meas.points_xyz_m).all(axis=1)
            & np.isfinite(meas.pixels_uv).all(axis=1)
            & np.isfinite(meas.normals).all(axis=1)
            & np.isfinite(meas.deltas_px)
        )
        entry["points"][start:stop] = np.nan_to_num(meas.points_xyz_m)
        entry["targets"][start:stop] = np.nan_to_num(
            meas.pixels_uv + delta[:, np.newaxis] * normals
        )
        entry["normals"][start:stop] = normals
        entry["weights"][start:stop] = np.where(finite, meas.weights, 0.0)
        slots[meas.frame_index] = stop
    return frames


def _frame_residual_jacobian(
    rig: SegmentRig,
    observation: dict[str, np.ndarray],
    theta: np.ndarray,
    t_s: float,
    segment_id: int,
    allow_zoom: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Normal-offset residuals (px) and their Jacobian on one frame's variables.

    The residual of one sample is its signed distance from the frozen observed
    point along the corridor normal; the Jacobian comes from central
    differences on the rotation (and zoom), a handful of tiny reprojections
    per frame.
    """
    d = 4 if allow_zoom else 3

    def raw_at(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pose = FrameCameraPose(
            t_s=t_s,
            segment_id=segment_id,
            rotvec_rad=tuple(float(value) for value in vec[:3]),
            log_zoom=float(vec[3]) if allow_zoom else 0.0,
        )
        pixels, _ = project_points_3d(observation["points"], rig, pose)
        # Let a behind-camera point's NaN flow into the residual instead of
        # snapping it to (0, 0): a fake pixel there reads as a huge jump and
        # corrupts the finite-difference Jacobian. The row is masked below.
        raw = np.einsum("ki,ki->k", pixels - observation["targets"], observation["normals"])
        return raw, np.isfinite(pixels).all(axis=1)

    raw, finite_pixels = raw_at(theta)
    jacobian = np.zeros((len(raw), d))
    for axis in range(d):
        step = FD_STEP_ROT_RAD if axis < 3 else FD_STEP_LOG_ZOOM
        plus = theta.copy()
        minus = theta.copy()
        plus[axis] += step
        minus[axis] -= step
        raw_plus, finite_plus = raw_at(plus)
        raw_minus, finite_minus = raw_at(minus)
        finite_pixels &= finite_plus & finite_minus
        jacobian[:, axis] = (raw_plus - raw_minus) / (2.0 * step)

    # A row only reaches the system when it carries weight and every reading it
    # depends on is finite; otherwise 0.0 * NaN would poison diag and grad.
    valid = (
        (observation["weights"] > 0.0)
        & finite_pixels
        & np.isfinite(raw)
        & np.isfinite(jacobian).all(axis=1)
    )
    raw = np.where(valid, raw, 0.0)
    jacobian = np.where(valid[:, np.newaxis], jacobian, 0.0)
    return raw, jacobian


# ---------------------------------------------------------------------------
# Block-pentadiagonal assembly, solve and marginal covariance
# ---------------------------------------------------------------------------


def _odometry_prediction(dR: np.ndarray, rotvec: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Rotvec of the pose the odometry step ``dR`` predicts from ``rotvec``.

    The odometry measures ``dR = R_t R_{t-1}^T`` in camera coordinates, so the
    prediction is the left composition ``dR @ R(rotvec)`` — the rotvec
    difference ``x[t] - x[t-1]`` is not the rotation error once the base tilt
    is large. Near ``||rotvec|| ~ pi`` the logarithm can land on the antipodal
    branch; the guard flips it back next to ``reference`` so the residual
    reads as the small correction it is instead of a ``2*pi`` jump.
    """
    pred = matrix_to_rodrigues(dR @ rodrigues_to_matrix(rotvec))
    if float(pred @ reference) < 0.0:
        norm = float(np.linalg.norm(pred))
        if norm > 0.0:
            pred = pred - (2.0 * math.pi) * pred / norm
    return pred


def _corridor_chunk(
    x_chunk: np.ndarray,
    obs_chunk: Sequence[dict[str, np.ndarray]],
    rig: SegmentRig,
    allow_zoom: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised corridor residuals and Jacobians for a run of frames.

    Every sample of the chunk is flattened into one array tagged with its
    frame, so the seven projections of the finite-difference Jacobian become
    seven big vector passes instead of ``7 x frames`` tiny ones. The
    arithmetic mirrors :func:`_frame_residual_jacobian` row for row — same
    behind-camera NaN, same finite-difference steps, same masking — so the
    banded system is unchanged. ``counts`` gives each frame's sample count.
    """
    d = 4 if allow_zoom else 3
    counts = np.array([len(obs["weights"]) for obs in obs_chunk])
    total = int(counts.sum())
    if total == 0:
        return counts, np.zeros(0), np.zeros((0, d)), np.zeros(0)
    points = np.concatenate([obs["points"] for obs in obs_chunk])
    targets = np.concatenate([obs["targets"] for obs in obs_chunk])
    normals = np.concatenate([obs["normals"] for obs in obs_chunk])
    weights = np.concatenate([obs["weights"] for obs in obs_chunk])
    frame_idx = np.repeat(np.arange(len(obs_chunk)), counts)

    rotvecs = np.ascontiguousarray(x_chunk[:, :3])
    zooms = x_chunk[:, 3].copy() if allow_zoom else np.zeros(len(x_chunk))
    camera = np.asarray(rig.camera_pos_m, dtype=float)
    height, width = rig.image_shape
    cx, cy = width / 2.0, height / 2.0

    def evaluate(rv: np.ndarray, zm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Normal offsets (px) of every sample and their finiteness."""
        R = rotvecs_to_matrices(rv)
        offset = points - camera
        camera_points = np.empty_like(offset)
        for i in range(3):
            camera_points[:, i] = (
                R[frame_idx, i, 0] * offset[:, 0]
                + R[frame_idx, i, 1] * offset[:, 1]
                + R[frame_idx, i, 2] * offset[:, 2]
            )
        depth = camera_points[:, 2]
        pixels = np.full((total, 2), np.nan)
        in_front = depth > MIN_CAMERA_DEPTH_M
        if in_front.any():
            focal = rig.base_focal_px * np.exp(zm[frame_idx[in_front]])
            ideal = np.empty((int(in_front.sum()), 2))
            ideal[:, 0] = focal * camera_points[in_front, 0] + cx * depth[in_front]
            ideal[:, 1] = focal * camera_points[in_front, 1] + cy * depth[in_front]
            ideal /= depth[in_front, np.newaxis]
            pixels[in_front] = distort_points(ideal, rig.k1, tuple(rig.image_shape))
        raw = np.einsum("ki,ki->k", pixels - targets, normals)
        return raw, np.isfinite(pixels).all(axis=1)

    raw, finite_pixels = evaluate(rotvecs, zooms)
    jacobian = np.zeros((total, d))
    for axis in range(d):
        step = FD_STEP_ROT_RAD if axis < 3 else FD_STEP_LOG_ZOOM
        if axis < 3:
            plus = rotvecs.copy()
            minus = rotvecs.copy()
            plus[:, axis] += step
            minus[:, axis] -= step
            raw_plus, finite_plus = evaluate(plus, zooms)
            raw_minus, finite_minus = evaluate(minus, zooms)
        else:
            raw_plus, finite_plus = evaluate(rotvecs, zooms + step)
            raw_minus, finite_minus = evaluate(rotvecs, zooms - step)
        finite_pixels &= finite_plus & finite_minus
        jacobian[:, axis] = (raw_plus - raw_minus) / (2.0 * step)

    valid = (
        (weights > 0.0)
        & finite_pixels
        & np.isfinite(raw)
        & np.isfinite(jacobian).all(axis=1)
    )
    raw = np.where(valid, raw, 0.0)
    jacobian = np.where(valid[:, np.newaxis], jacobian, 0.0)
    return counts, raw, jacobian, weights


def _assemble(
    x: np.ndarray,
    times: Sequence[float],
    observations: list[dict[str, np.ndarray]],
    rig: SegmentRig,
    odom_dR: Sequence[np.ndarray],
    odom_conf: Sequence[float],
    dt: float,
    *,
    allow_zoom: bool,
    sigma_odom: float,
    sigma_accel: float,
    huber_f_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Blocks of the Gauss-Newton system: ``diag``, ``off1``, ``off2``, ``grad``.

    ``off1[t]`` is the block coupling frames ``t`` and ``t+1``, ``off2[t]``
    the one spanning ``t`` to ``t+2`` — the odometry term reaches one frame,
    the angular-acceleration penalty two, so the whole segment solves in one
    banded pass (see :func:`_to_banded_upper` for the scalar bandwidth).
    """
    n = len(times)
    d = 4 if allow_zoom else 3
    eye3 = np.eye(3)
    diag = np.zeros((n, d, d))
    off1 = np.zeros((max(n - 1, 0), d, d))
    off2 = np.zeros((max(n - 2, 0), d, d))
    grad = np.zeros((n, d))

    t0 = 0
    while t0 < n:
        t1 = t0 + 1
        pending = len(observations[t0]["weights"])
        while t1 < n and pending + len(observations[t1]["weights"]) <= ASSEMBLE_CHUNK_SAMPLES:
            pending += len(observations[t1]["weights"])
            t1 += 1
        counts, raw, J, obs_weights = _corridor_chunk(
            x[t0:t1], observations[t0:t1], rig, allow_zoom
        )
        if len(raw):
            huber = np.minimum(1.0, huber_f_scale / np.maximum(np.abs(raw), 1e-9))
            w = obs_weights * huber
            frame_idx = np.repeat(np.arange(t1 - t0), counts)
            for i in range(d):
                grad[t0:t1, i] += np.bincount(
                    frame_idx, weights=w * raw * J[:, i], minlength=t1 - t0
                )
                for j in range(i, d):
                    block = np.bincount(
                        frame_idx, weights=J[:, i] * w * J[:, j], minlength=t1 - t0
                    )
                    diag[t0:t1, i, j] += block
                    if j != i:
                        diag[t0:t1, j, i] += block
        t0 = t1

    k_base = 1.0 / (sigma_odom**2 * dt)
    for t in range(1, n):
        k = max(odom_conf[t - 1], ODOM_CONF_FLOOR) * k_base
        dR = odom_dR[t - 1]
        prev = x[t - 1, :3]
        e = x[t, :3] - _odometry_prediction(dR, prev, x[t, :3])
        # The prediction moves against the previous frame's rotvec by the full
        # SO(3) derivative, not by -I; central differences keep this Jacobian
        # exact for the residual above, as for the corridor term.
        D = np.zeros((3, 3))
        for axis in range(3):
            plus = prev.copy()
            minus = prev.copy()
            plus[axis] += FD_STEP_ROT_RAD
            minus[axis] -= FD_STEP_ROT_RAD
            D[:, axis] = (
                _odometry_prediction(dR, plus, x[t, :3])
                - _odometry_prediction(dR, minus, x[t, :3])
            ) / (2.0 * FD_STEP_ROT_RAD)
        diag[t, :3, :3] += k * eye3
        diag[t - 1, :3, :3] += k * (D.T @ D)
        off1[t - 1, :3, :3] -= k * D.T
        grad[t, :3] += k * e
        grad[t - 1, :3] -= k * (D.T @ e)

    if n >= 3:
        k_accel = 1.0 / (sigma_accel**2 * dt**3)
        for t in range(1, n - 1):
            a = x[t + 1, :3] - 2.0 * x[t, :3] + x[t - 1, :3]
            diag[t + 1, :3, :3] += k_accel * eye3
            diag[t, :3, :3] += 4.0 * k_accel * eye3
            diag[t - 1, :3, :3] += k_accel * eye3
            off1[t, :3, :3] -= 2.0 * k_accel * eye3
            off1[t - 1, :3, :3] -= 2.0 * k_accel * eye3
            off2[t - 1, :3, :3] += k_accel * eye3
            grad[t + 1, :3] += k_accel * a
            grad[t, :3] -= 2.0 * k_accel * a
            grad[t - 1, :3] += k_accel * a

    if allow_zoom:
        diag[:, 3, 3] += ZOOM_RIDGE
        grad[:, 3] += ZOOM_RIDGE * x[:, 3]

    for t in range(n):
        diag[t] += DIAG_RIDGE * np.eye(d)
    return diag, off1, off2, grad


def _to_banded_upper(diag: np.ndarray, off1: np.ndarray, off2: np.ndarray, d: int) -> np.ndarray:
    """Pack the block matrix into ``solveh_banded``'s upper-diagonal layout.

    A block coupling frames ``t`` and ``t + o`` spans scalar superdiagonals
    ``o*d - (d-1) .. o*d + (d-1)``, so the whole matrix has scalar bandwidth
    ``3d - 1`` and each block lands on a slanted strip of the banded array:
    element ``(r, c)`` of block ``(t, t + o)`` sits at row ``3d - 1 - (o*d + c
    - r)`` of the column that holds global index ``(t + o) * d + c``.
    """
    n = len(diag)
    ldd = 3 * d - 1
    ab = np.zeros((ldd + 1, n * d))
    rr, cc = np.meshgrid(np.arange(d), np.arange(d), indexing="ij")
    upper = cc >= rr  # the lower half of a block is never stored
    diag_rows = (ldd + rr - cc)[upper]
    diag_cols = cc[upper]
    for t in range(n):
        ab[diag_rows, t * d + diag_cols] = diag[t][upper]
        if t + 1 < n:
            ab[2 * d - 1 + rr - cc, (t + 1) * d + cc] = off1[t]
        if t + 2 < n:
            ab[d - 1 + rr - cc, (t + 2) * d + cc] = off2[t]
    return ab


def _marginal_covariance(
    diag: np.ndarray, off1: np.ndarray, off2: np.ndarray, d: int
) -> np.ndarray:
    """Diagonal blocks of the inverse of a symmetric block-pentadiagonal matrix.

    A block Cholesky factor ``A = L L^T`` (block bandwidth 2) is built in a
    forward sweep, and each frame's marginal covariance is the diagonal block
    ``sum_k M[k,t]^T M[k,t]`` of ``M^T M`` with ``M = L^-1``. The columns of
    ``M`` are not banded, but they obey the forward substitution
    ``M[k,t] = -M[k,k] (L1[k] M[k-1,t] + L2[k] M[k-2,t])`` and decay
    geometrically — the corridor information dwarfs the transition priors —
    so each column is propagated downward until it is numerically gone. That
    is exact to machine precision here and stays linear in ``T`` for any real
    segment, with no dense inverse anywhere.
    """
    n = len(diag)
    eye = np.eye(d)
    Ld: list[np.ndarray | None] = [None] * n  # L[t, t]
    L1: list[np.ndarray | None] = [None] * n  # L[t, t-1]
    L2: list[np.ndarray | None] = [None] * n  # L[t, t-2]
    M0: list[np.ndarray | None] = [None] * n  # M[t, t] = Ld[t]^-1
    for t in range(n):
        # A[t, t-2] = L2[t] Ld[t-2]^T and
        # A[t, t-1] = L1[t] Ld[t-1]^T + L2[t] L1[t-1]^T, so the second
        # sub-diagonal block of L comes first.
        if t >= 2:
            L2[t] = np.linalg.solve(Ld[t - 2], off2[t - 2]).T
        if t >= 1:
            upper = off1[t - 1].T
            if t >= 2:
                upper = upper - L2[t] @ L1[t - 1].T
            L1[t] = np.linalg.solve(Ld[t - 1], upper.T).T
        block = diag[t].copy()
        if t >= 1:
            block -= L1[t] @ L1[t].T
        if t >= 2:
            block -= L2[t] @ L2[t].T
        Ld[t] = np.linalg.cholesky(block)
        M0[t] = np.linalg.solve(Ld[t], eye)

    cov = np.zeros((n, d, d))
    for t in range(n):
        prev = M0[t]  # M[t, t]
        prev2: np.ndarray | None = None
        cov[t] += prev.T @ prev
        scale = float(np.linalg.norm(prev))
        for k in range(t + 1, n):
            step = L1[k] @ prev
            if k - 2 >= t:
                step = step + L2[k] @ prev2
            current = -M0[k] @ step
            cov[t] += current.T @ current
            if float(np.linalg.norm(current)) < 1e-13 * scale:
                break
            prev2 = prev
            prev = current
    return cov


# ---------------------------------------------------------------------------
# Labelling
# ---------------------------------------------------------------------------


def _label_states(
    times: Sequence[float],
    supports: Sequence[float],
    median_errors: Sequence[float],
    *,
    lock_support: float,
    lock_median_error_px: float,
    absent_support: float,
    absent_min_s: float,
) -> list[str]:
    """``LOCKED`` / ``COASTING`` / ``ABSENT`` per frame.

    A frame locks when its corridors hold enough of the court and the median
    line offset stays small. A run of sub-floor support only becomes
    ``POSE_ABSENT`` once it spans more than ``absent_min_s``; every shorter
    dip coasts on the smoothed trajectory, which is exactly the "never jump"
    guarantee — the pose itself is the smoother's answer either way.
    """
    states = [
        POSE_LOCKED if s >= lock_support and e <= lock_median_error_px else POSE_COASTING
        for s, e in zip(supports, median_errors, strict=True)
    ]
    n = len(states)
    i = 0
    while i < n:
        if supports[i] < absent_support:
            j = i
            while j + 1 < n and supports[j + 1] < absent_support:
                j += 1
            if times[j] - times[i] >= absent_min_s:
                for k in range(i, j + 1):
                    states[k] = POSE_ABSENT
            i = j + 1
        else:
            i += 1
    return states


# ---------------------------------------------------------------------------
# The tracker
# ---------------------------------------------------------------------------


def track_segment_rotations(
    frames: Sequence[tuple[float, np.ndarray]],
    rig: SegmentRig,
    anchor_poses: Sequence[FrameCameraPose],
    *,
    allow_zoom: bool = False,
    batch_frames: int = BATCH_FRAMES,
    half_window_px: int = 16,
    samples_per_line: int = 24,
    gn_iterations: int = GN_ITERATIONS,
    sigma_odom_rad_sqrt_s: float = SIGMA_ODOM_RAD_SQRT_S,
    sigma_accel_rad_sqrt_s3: float = SIGMA_ACCEL_RAD_SQRT_S3,
    huber_f_scale: float = HUBER_F_SCALE,
    lock_support: float = LOCK_SUPPORT,
    lock_median_error_px: float = LOCK_MEDIAN_ERROR_PX,
    absent_support: float = ABSENT_SUPPORT,
    absent_min_s: float = ABSENT_MIN_S,
) -> list[FrameCameraPose]:
    """Track every frame's rotation through one segment and smooth it globally.

    ``frames`` are ``(t_s, gray or BGR)`` pairs in time order; ``rig`` is the
    segment's bundle-adjusted rig; ``anchor_poses`` are the refined anchor
    poses from :func:`tennis_analytics.court.bundle.refine_segment_rig`.

    The trajectory is built in the plan's four steps: anchors integrated
    bidirectionally through the odometry chain give the initial rotations;
    corridor profiles measured in ``batch_frames``-sized batches collapse to
    per-frame information matrices and gradients; 2-3 Gauss-Newton iterations
    solve the whole time-space system at once (observations + odometry
    transition + angular-acceleration penalty) as a banded problem, which is
    exact and stays in fractions of a second even for tens of thousands of
    frames; and each frame is finally labelled ``POSE_LOCKED`` /
    ``POSE_COASTING`` / ``POSE_ABSENT``. Every returned pose carries its
    marginal rotation covariance ``rot_cov`` read off the same factorisation.
    The corridor and the lock gate scale with the frame width against the
    1920 px reference, so a 4K segment gets the same angular corridor as a
    1080p one.

    A segment with no anchor pose cannot be tracked and raises — there is no
    honest rotation to start from.
    """
    if not frames:
        return []
    if not anchor_poses:
        raise ValueError("track_segment_rotations needs at least one anchor pose")
    # The corridor and the lock gate are tuned at 1920 px wide; on a wider
    # frame the same angle spans proportionally more pixels, so both scale
    # with the frame width.
    effective_half_window = max(2, round(half_window_px * _resolution_scale(rig)))
    effective_lock_median_error_px = lock_median_error_px * _resolution_scale(rig)
    times = [float(t) for t, _ in frames]
    grays = [_as_gray(frame) for _, frame in frames]
    n = len(frames)
    d = 4 if allow_zoom else 3
    if n > 1:
        dt = float(np.median(np.diff(times)))
        if dt <= 0.0:
            raise ValueError("frame times must increase")
    else:
        dt = 1.0

    # 1. Odometry between every adjacent pair, then the bidirectional
    #    integration of the anchors into an initial trajectory.
    zero_pose = FrameCameraPose(t_s=0.0, segment_id=rig.segment_id, rotvec_rad=(0.0, 0.0, 0.0))
    odom_dR: list[np.ndarray] = []
    odom_conf: list[float] = []
    for i in range(n - 1):
        dR, conf = _estimate_interframe_rotation(
            grays[i], grays[i + 1], rig, zero_pose, zero_pose
        )
        odom_dR.append(dR)
        odom_conf.append(conf)
    anchor_index = _anchor_indices(times, anchor_poses)
    rotations = _initial_rotations(times, odom_dR, anchor_poses, anchor_index)

    x = np.zeros((n, d))
    x[:, :3] = np.array([matrix_to_rodrigues(R) for R in rotations])

    # 2-3. Batched corridor measurement and the banded Gauss-Newton solve.
    n_markings = len(court_markings_3d(include_net=True))
    for _ in range(max(1, gn_iterations)):
        poses = [
            FrameCameraPose(
                t_s=times[t],
                segment_id=rig.segment_id,
                rotvec_rad=tuple(float(value) for value in x[t, :3]),
                log_zoom=float(x[t, 3]) if allow_zoom else 0.0,
            )
            for t in range(n)
        ]
        measurements = _measure_in_batches(
            grays, rig, poses, batch_frames, effective_half_window, samples_per_line
        )
        observations = _freeze_observations(measurements, n, n_markings, samples_per_line)
        diag, off1, off2, grad = _assemble(
            x,
            times,
            observations,
            rig,
            odom_dR,
            odom_conf,
            dt,
            allow_zoom=allow_zoom,
            sigma_odom=sigma_odom_rad_sqrt_s,
            sigma_accel=sigma_accel_rad_sqrt_s3,
            huber_f_scale=huber_f_scale,
        )
        delta = solveh_banded(_to_banded_upper(diag, off1, off2, d), -grad.reshape(-1)).reshape(n, d)
        np.clip(delta[:, :3], -MAX_STEP_RAD, MAX_STEP_RAD, out=delta[:, :3])
        x = x + delta

    # Final pass: re-measure the converged trajectory once more, then label.
    poses = [
        FrameCameraPose(
            t_s=times[t],
            segment_id=rig.segment_id,
            rotvec_rad=tuple(float(value) for value in x[t, :3]),
            log_zoom=float(x[t, 3]) if allow_zoom else 0.0,
        )
        for t in range(n)
    ]
    measurements = _measure_in_batches(
        grays, rig, poses, batch_frames, effective_half_window, samples_per_line
    )
    observations = _freeze_observations(measurements, n, n_markings, samples_per_line)
    supports, line_counts, median_errors, rms_errors = _quality_stats(
        measurements, n, n_markings
    )
    return _finalise(
        x,
        times,
        dt,
        rig,
        odom_dR,
        odom_conf,
        observations,
        supports,
        line_counts,
        median_errors,
        rms_errors,
        allow_zoom=allow_zoom,
        sigma_odom_rad_sqrt_s=sigma_odom_rad_sqrt_s,
        sigma_accel_rad_sqrt_s3=sigma_accel_rad_sqrt_s3,
        huber_f_scale=huber_f_scale,
        lock_support=lock_support,
        lock_median_error_px=effective_lock_median_error_px,
        absent_support=absent_support,
        absent_min_s=absent_min_s,
    )


def _quality_stats(
    measurements: Sequence, n_frames: int, n_markings: int
) -> tuple[list[float], list[int], list[float], list[float]]:
    """Per-frame support, inlier line count, and median / RMS corridor offsets."""
    supports = [0.0] * n_frames
    line_counts = [0] * n_frames
    offsets: list[list[float]] = [[] for _ in range(n_frames)]
    for meas in measurements:
        # A flat corridor still returns a finite delta from float noise in the
        # zero-sum matched filter, but at a peak weight of ~1e-6; only
        # readings with real ridge contrast may vouch for the pose.
        good = np.isfinite(meas.deltas_px) & (meas.weights >= SUPPORT_MIN_WEIGHT)
        supports[meas.frame_index] += float(good.sum()) / len(meas.deltas_px)
        if good.any():
            line_counts[meas.frame_index] += 1
            offsets[meas.frame_index].extend(np.abs(meas.deltas_px[good]).tolist())
    supports = [s / n_markings for s in supports]
    median_errors = [
        float(np.median(values)) if values else float("inf") for values in offsets
    ]
    rms_errors = [
        float(np.sqrt(np.mean(np.square(values)))) if values else 0.0 for values in offsets
    ]
    return supports, line_counts, median_errors, rms_errors


def _finalise(
    x: np.ndarray,
    times: Sequence[float],
    dt: float,
    rig: SegmentRig,
    odom_dR: Sequence[np.ndarray],
    odom_conf: Sequence[float],
    observations: Sequence[dict[str, np.ndarray]],
    supports: Sequence[float],
    line_counts: Sequence[int],
    median_errors: Sequence[float],
    rms_errors: Sequence[float],
    *,
    allow_zoom: bool,
    sigma_odom_rad_sqrt_s: float,
    sigma_accel_rad_sqrt_s3: float,
    huber_f_scale: float,
    lock_support: float,
    lock_median_error_px: float,
    absent_support: float,
    absent_min_s: float,
) -> list[FrameCameraPose]:
    """One last banded assembly of the converged state for covariance + labels."""
    n = len(times)
    d = 4 if allow_zoom else 3
    diag, off1, off2, _ = _assemble(
        x,
        times,
        observations,
        rig,
        odom_dR,
        odom_conf,
        dt,
        allow_zoom=allow_zoom,
        sigma_odom=sigma_odom_rad_sqrt_s,
        sigma_accel=sigma_accel_rad_sqrt_s3,
        huber_f_scale=huber_f_scale,
    )
    cov = _marginal_covariance(diag, off1, off2, d)
    states = _label_states(
        times,
        supports,
        median_errors,
        lock_support=lock_support,
        lock_median_error_px=lock_median_error_px,
        absent_support=absent_support,
        absent_min_s=absent_min_s,
    )
    return [
        FrameCameraPose(
            t_s=times[t],
            segment_id=rig.segment_id,
            rotvec_rad=tuple(float(value) for value in x[t, :3]),
            log_zoom=float(x[t, 3]) if allow_zoom else 0.0,
            state=states[t],
            support=supports[t],
            reproj_error_px=rms_errors[t],
            inlier_lines=line_counts[t],
            rot_cov=cov[t][:3, :3].copy(),
        )
        for t in range(n)
    ]


def _frame_support(measurements: Sequence, n_markings: int) -> float:
    """Corridor support of one frame, on the same scale as ``_quality_stats``."""
    total = 0.0
    for meas in measurements:
        good = np.isfinite(meas.deltas_px) & (meas.weights >= SUPPORT_MIN_WEIGHT)
        total += float(good.sum()) / len(meas.deltas_px)
    return total / max(n_markings, 1)


def _closed_loop_nudge(
    rig: SegmentRig,
    observation: dict[str, np.ndarray],
    R_curr: np.ndarray,
    t_s: float,
    huber_f_scale: float,
) -> np.ndarray:
    """One damped 3x3 Gauss-Newton step of the running rotation toward the
    frame's own frozen corridor targets.

    Odometry alone integrates open-loop and drifts; nudging ``R_curr`` every
    frame the corridors hold closes the loop, so the predicted line positions
    stay within a pixel or two of the white lines however long the segment
    is. A step of ``MAX_STEP_RAD`` or more is a runaway, not a refinement,
    and is skipped; the Levenberg term just keeps a thin-support solve sane.
    """
    theta = matrix_to_rodrigues(R_curr)
    raw, J = _frame_residual_jacobian(rig, observation, theta, t_s, rig.segment_id, False)
    w = observation["weights"] * np.minimum(
        1.0, huber_f_scale / np.maximum(np.abs(raw), 1e-9)
    )
    J3 = J[:, :3]
    A = J3.T @ (w[:, np.newaxis] * J3)
    A[np.diag_indices(3)] += CLOSED_LOOP_RIDGE * max(float(np.trace(A)) / 3.0, 1e-12)
    step = np.linalg.solve(A, -(J3.T @ (w * raw)))
    if float(np.linalg.norm(step)) >= MAX_STEP_RAD:
        return R_curr
    return rodrigues_to_matrix(theta + step)


def _odometry_exclude_mask(
    image_shape: tuple[int, int],
    bboxes: Sequence[tuple[float, float, float, float]],
) -> np.ndarray | None:
    """uint8 mask (255 = ignore) of the player boxes, for corner seeding.

    ``goodFeaturesToTrack`` refuses corners wherever its mask is zero, so the
    boxes — inflated by ``BBOX_INFLATE_PX`` exactly as the corridor inflates
    them — are painted 255 here and inverted by
    :func:`_estimate_interframe_rotation`. Without it a white kit is the
    strongest corner source in the frame and its motion, not the camera's,
    becomes the dominant RANSAC set.
    """
    if not bboxes:
        return None
    height, width = image_shape
    pad = math.ceil(BBOX_INFLATE_PX)
    mask = np.zeros((height, width), dtype=np.uint8)
    for u0, v0, u1, v1 in bboxes:
        r0 = max(0, int(v0) - pad)
        r1 = min(height, int(v1) + pad + 1)
        c0 = max(0, int(u0) - pad)
        c1 = min(width, int(u1) + pad + 1)
        if r1 > r0 and c1 > c0:
            mask[r0:r1, c0:c1] = 255
    return mask


def track_segment_rotations_streaming(
    frames: Iterable[tuple[float, np.ndarray, Sequence[tuple[float, float, float, float]]]],
    rig: SegmentRig,
    anchor_poses: Sequence[FrameCameraPose],
    *,
    allow_zoom: bool = False,
    half_window_px: int = 16,
    samples_per_line: int = 24,
    gn_iterations: int = GN_ITERATIONS,
    sigma_odom_rad_sqrt_s: float = SIGMA_ODOM_RAD_SQRT_S,
    sigma_accel_rad_sqrt_s3: float = SIGMA_ACCEL_RAD_SQRT_S3,
    huber_f_scale: float = HUBER_F_SCALE,
    lock_support: float = LOCK_SUPPORT,
    lock_median_error_px: float = LOCK_MEDIAN_ERROR_PX,
    absent_support: float = ABSENT_SUPPORT,
    absent_min_s: float = ABSENT_MIN_S,
    relock_fn: Callable[[float, np.ndarray], FrameCameraPose | None] | None = None,
) -> list[FrameCameraPose]:
    """Track one segment from a single streaming pass over its frames.

    ``frames`` yields ``(t_s, gray or BGR, exclude_bboxes)`` triples in time
    order and is consumed lazily: frames are measured in micro-batches of
    ``STREAM_BATCH_FRAMES`` and then dropped, so a long segment costs one
    decode and a flat amount of memory — the batch
    :func:`track_segment_rotations` keeps every grey frame to re-measure it
    under the Gauss-Newton iterations, which a live detection pass cannot
    afford. The micro-batch exists because the ridge sampler only reaches its
    torch path at ``TORCH_MIN_BATCH`` frames: measured one frame at a time,
    the accelerator would sit idle for the whole segment. ``exclude_bboxes``
    are the player boxes detected on that frame; they hide samples in the
    corridor and, seeded on the previous frame, blank the same inflated
    regions before odometry ever picks a corner — which is what stops a white
    kit or a shadow riding a line from posing as it.

    The corridor of each frame is measured against a closed-loop running
    rotation: the odometry chain propagates it from the latest anchor at or
    before that time, and the frame's own corridor residuals nudge it back
    onto the lines (one damped 3x3 Gauss-Newton step) whenever enough of the
    court reads back — so the prediction stays within a pixel or two of the
    white lines however long the segment is, where open-loop integration from
    anchors tens of seconds apart would drift out of the corridor. Every
    reading is frozen into a fixed observed point on the spot. If the
    corridor stays lost for ``RELOCK_AFTER_S`` — a cut or a whip-pan the
    odometry cannot follow — and ``relock_fn`` is supplied, the tracker asks
    it for a fresh pose at that time and confirms it by re-measuring the
    current frame through a ``RELOCK_WINDOW_FACTOR``-wide corridor before
    carrying on from there. Once the stream ends, the anchors are integrated
    through the full chain for the initial trajectory and the banded solve
    refines it against the frozen targets — the same block-tridiagonal system
    the batch tracker solves, only fed from the stream instead of a second
    look at the frames. As in the batch tracker, the corridor and the lock
    gate scale with the frame width against the 1920 px reference.

    A segment with no anchor pose cannot be tracked and raises; an empty
    stream returns an empty list.
    """
    if not anchor_poses:
        raise ValueError(
            "track_segment_rotations_streaming needs at least one anchor pose"
        )
    effective_half_window = max(2, round(half_window_px * _resolution_scale(rig)))
    effective_lock_median_error_px = lock_median_error_px * _resolution_scale(rig)
    n_markings = len(court_markings_3d(include_net=True))
    zero_pose = FrameCameraPose(t_s=0.0, segment_id=rig.segment_id, rotvec_rad=(0.0, 0.0, 0.0))
    anchor_times = [float(pose.t_s) for pose in anchor_poses]
    anchor_rots = [rodrigues_to_matrix(pose.rotvec_rad) for pose in anchor_poses]

    times: list[float] = []
    odom_dR: list[np.ndarray] = []
    odom_conf: list[float] = []
    measurements: list = []
    R_curr = anchor_rots[0].copy()
    anchor_seen = [False] * len(anchor_poses)
    lost_since: float | None = None
    last_relock_t: float | None = None
    previous_gray: np.ndarray | None = None
    previous_bboxes: Sequence[tuple[float, float, float, float]] = ()

    def _try_wide_nudge(
        t: float,
        gray: np.ndarray,
        bboxes: Sequence[tuple[float, float, float, float]],
        R_seed: np.ndarray,
        window_px: int,
    ) -> np.ndarray | None:
        pose = FrameCameraPose(
            t_s=t,
            segment_id=rig.segment_id,
            rotvec_rad=tuple(float(v) for v in matrix_to_rodrigues(R_seed)),
        )
        wide = measure_corridor_profiles(
            gray,
            rig,
            pose,
            exclude_bboxes_per_frame=[list(bboxes)],
            half_window_px=window_px,
            samples_per_line=samples_per_line,
        )
        if _frame_support(wide, n_markings) < CLOSED_LOOP_MIN_SUPPORT:
            return None
        obs = _freeze_observations(
            [replace(m, frame_index=0) for m in wide], 1, n_markings, samples_per_line
        )[0]
        return _closed_loop_nudge(rig, obs, R_seed, t, huber_f_scale)

    def flush(
        buffer: list[tuple[float, np.ndarray, list[tuple[float, float, float, float]]]],
    ) -> None:
        nonlocal R_curr, lost_since, last_relock_t, previous_gray, previous_bboxes
        if not buffer:
            return
        # Odometry first: corners are seeded on the previous frame, so the
        # exclusion mask is built from that frame's player boxes.
        dRs: list[np.ndarray | None] = []
        for _t, gray, bboxes in buffer:
            if previous_gray is None:
                dRs.append(None)
            else:
                dR, conf = _estimate_interframe_rotation(
                    previous_gray,
                    gray,
                    rig,
                    zero_pose,
                    zero_pose,
                    exclude_mask=_odometry_exclude_mask(rig.image_shape, previous_bboxes),
                )
                odom_dR.append(dR)
                odom_conf.append(conf)
                dRs.append(dR)
            previous_gray = gray
            previous_bboxes = bboxes

        # Predict through the chain, re-anchored at the first frame at or
        # after each anchor, and relocked once the corridor has been lost
        # too long: the candidate must read the lines through a wide
        # corridor before it is trusted to steer the next measurements.
        R_preds: list[np.ndarray] = []
        resets: list[np.ndarray | None] = []
        R_run = R_curr.copy()
        for i, (t, gray, bboxes) in enumerate(buffer):
            reset: np.ndarray | None = None
            k = 0
            for j, anchor_t in enumerate(anchor_times):
                if t + 1e-9 >= anchor_t:
                    k = j
            if not anchor_seen[k]:
                anchor_seen[k] = True
                reset = anchor_rots[k].copy()
            if reset is not None:
                R_run = reset
            elif dRs[i] is not None:
                R_run = dRs[i] @ R_run
            if (
                lost_since is not None
                and t - lost_since >= RELOCK_AFTER_S
                and (last_relock_t is None or t - last_relock_t >= RELOCK_COOLDOWN_S)
            ):
                last_relock_t = t
                recovered: np.ndarray | None = None
                if relock_fn is not None:
                    candidate = relock_fn(t, gray)
                    if candidate is not None:
                        recovered = _try_wide_nudge(
                            t,
                            gray,
                            bboxes,
                            rodrigues_to_matrix(candidate.rotvec_rad),
                            RELOCK_WINDOW_FACTOR * effective_half_window,
                        )
                if recovered is None:
                    recovered = _try_wide_nudge(
                        t, gray, bboxes, R_run, 2 * effective_half_window
                    )
                if recovered is not None:
                    reset = recovered
                    R_run = recovered
                    R_curr = recovered.copy()
                    lost_since = None
                    last_relock_t = None
            resets.append(reset)
            R_preds.append(R_run.copy())

        stacked = np.stack([gray for _, gray, _ in buffer])
        bboxes_per_frame = [b for _, _, b in buffer]

        def measure_at(rots: Sequence[np.ndarray]) -> list:
            return measure_corridor_profiles(
                stacked,
                rig,
                [
                    FrameCameraPose(
                        t_s=t,
                        segment_id=rig.segment_id,
                        rotvec_rad=tuple(float(v) for v in matrix_to_rodrigues(R)),
                    )
                    for (t, _, _), R in zip(buffer, rots, strict=True)
                ],
                exclude_bboxes_per_frame=bboxes_per_frame,
                half_window_px=effective_half_window,
                samples_per_line=samples_per_line,
            )

        def replay(batch_meas: list) -> list[np.ndarray]:
            """Chain through the batch and nudge every frame the corridor
            holds, so the next batch starts from a rotation the lines agree
            with; frames the corridor missed keep the chain but mark the loss."""
            nonlocal lost_since, last_relock_t
            per_frame: list[list] = [[] for _ in buffer]
            for meas in batch_meas:
                per_frame[meas.frame_index].append(meas)
            R_run = R_batch_start.copy()
            rots: list[np.ndarray] = []
            for i, (t, _gray, _bboxes) in enumerate(buffer):
                if resets[i] is not None:
                    R_run = resets[i].copy()
                elif dRs[i] is not None:
                    R_run = dRs[i] @ R_run
                frame_meas = per_frame[i]
                if _frame_support(frame_meas, n_markings) >= CLOSED_LOOP_MIN_SUPPORT:
                    observation = _freeze_observations(
                        [replace(meas, frame_index=0) for meas in frame_meas],
                        1,
                        n_markings,
                        samples_per_line,
                    )[0]
                    R_run = _closed_loop_nudge(rig, observation, R_run, t, huber_f_scale)
                    lost_since = None
                    last_relock_t = None
                elif lost_since is None:
                    lost_since = t
                rots.append(R_run.copy())
            return rots

        R_batch_start = R_curr.copy()
        batch = measure_at(R_preds)
        R_nudged = replay(batch)
        # A batch measured from a reset pose that was off — a coarse anchor,
        # a jump the odometry missed — has every corridor centred away from
        # its lines: the frozen targets stay right and the solve still lands,
        # but the offset would read as a bad fit at the lock gate, so one
        # re-measure against the corrected rotations closes the loop.
        if any(reset is not None for reset in resets):
            deltas = np.concatenate([meas.deltas_px for meas in batch])
            weights = np.concatenate([meas.weights for meas in batch])
            good = np.isfinite(deltas) & (weights >= SUPPORT_MIN_WEIGHT)
            worst = float(np.median(np.abs(deltas[good]))) if good.any() else math.inf
            if worst > effective_half_window / 2.0:
                batch = measure_at(R_nudged)
                R_nudged = replay(batch)
        R_curr = R_nudged[-1]
        per_frame = [[] for _ in buffer]
        for meas in batch:
            per_frame[meas.frame_index].append(meas)
        for i, (t, _gray, _bboxes) in enumerate(buffer):
            index = len(times)
            for meas in per_frame[i]:
                measurements.append(replace(meas, frame_index=index))
            times.append(t)

    buffer: list[tuple[float, np.ndarray, list[tuple[float, float, float, float]]]] = []
    for t, frame, exclude_bboxes in frames:
        buffer.append((float(t), _as_gray(frame), list(exclude_bboxes)))
        if len(buffer) >= STREAM_BATCH_FRAMES:
            flush(buffer)
            buffer.clear()
    flush(buffer)

    n = len(times)
    if n == 0:
        return []
    if n > 1:
        dt = float(np.median(np.diff(times)))
        if dt <= 0.0:
            raise ValueError("frame times must increase")
    else:
        dt = 1.0
    d = 4 if allow_zoom else 3

    anchor_index = _anchor_indices(times, anchor_poses)
    rotations = _initial_rotations(times, odom_dR, anchor_poses, anchor_index)
    x = np.zeros((n, d))
    x[:, :3] = np.array([matrix_to_rodrigues(R) for R in rotations])

    observations = _freeze_observations(measurements, n, n_markings, samples_per_line)
    for _ in range(max(1, gn_iterations)):
        diag, off1, off2, grad = _assemble(
            x,
            times,
            observations,
            rig,
            odom_dR,
            odom_conf,
            dt,
            allow_zoom=allow_zoom,
            sigma_odom=sigma_odom_rad_sqrt_s,
            sigma_accel=sigma_accel_rad_sqrt_s3,
            huber_f_scale=huber_f_scale,
        )
        delta = solveh_banded(_to_banded_upper(diag, off1, off2, d), -grad.reshape(-1)).reshape(
            n, d
        )
        np.clip(delta[:, :3], -MAX_STEP_RAD, MAX_STEP_RAD, out=delta[:, :3])
        x = x + delta

    supports, line_counts, median_errors, rms_errors = _quality_stats(
        measurements, n, n_markings
    )
    return _finalise(
        x,
        times,
        dt,
        rig,
        odom_dR,
        odom_conf,
        observations,
        supports,
        line_counts,
        median_errors,
        rms_errors,
        allow_zoom=allow_zoom,
        sigma_odom_rad_sqrt_s=sigma_odom_rad_sqrt_s,
        sigma_accel_rad_sqrt_s3=sigma_accel_rad_sqrt_s3,
        huber_f_scale=huber_f_scale,
        lock_support=lock_support,
        lock_median_error_px=effective_lock_median_error_px,
        absent_support=absent_support,
        absent_min_s=absent_min_s,
    )
