"""Tests for the continuous rotation tracker and bidirectional smoother (Task 5).

The two mandated scenarios from the plan:

* a tripod-fixed camera watching a white-noise video: the far baseline centre
  ``(0, +11.885, 0)`` back-projected through consecutive tracked poses must
  jitter by a median of less than 0.015 m — the smoother has to average the
  per-frame corridor noise away, not chase it;
* a sinusoidal pan with handheld shake and a 0.6 s full-frame blur occlusion:
  the track never breaks (``absent == 0``), never warps (no pose-to-pose jump,
  no collapse to a representative matrix), and the court corners stay inside
  a 2.0 px median error.

Plus the primitives the plan names: ``_estimate_interframe_rotation`` recovers
a known small pan from two frames and comes back honest (zero confidence) on
a frame with no structure, and the continuous labelling separates
``POSE_LOCKED`` / ``POSE_COASTING`` / ``POSE_ABSENT`` with a per-frame marginal
covariance on every pose.

Frames are rendered analytically from a known ``(rig, pose)`` like
``test_ridge.py`` and ``test_bundle.py`` do, so the true line centres are the
projected 3D markings themselves.
"""

import itertools
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from tennis_analytics.court.geometry import court_keypoints, court_markings_3d
from tennis_analytics.court.rig import (
    POSE_ABSENT,
    POSE_COASTING,
    POSE_LOCKED,
    FrameCameraPose,
    SegmentRig,
    pixel_to_plane_m,
    project_points_3d,
)
from tennis_analytics.court.trajectory import (
    track_segment_rotations,
    track_segment_rotations_streaming,
)

# ---------------------------------------------------------------------------
# synthetic scene (same analytic renderer as test_ridge / test_bundle)
# ---------------------------------------------------------------------------

SHAPE = (360, 640)
CAM_POS_M = (0.0, -22.0, 8.0)
TARGET_M = (0.0, -1.0, 0.0)
FOCAL_PX = 520.0
FPS = 25.0
FAR_BASELINE_M = (0.0, 11.885, 0.0)


def _look_at_rotvec(cam_pos_m, target_m):
    """Rodrigues vector of a world->camera rotation whose ``+z_c`` aims at the target."""
    cam = np.asarray(cam_pos_m, dtype=float)
    target = np.asarray(target_m, dtype=float)
    z_axis = target - cam
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.array([1.0, 0.0, 0.0])
    x_axis = x_axis - float(x_axis @ z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.vstack([x_axis, y_axis, z_axis])
    assert np.isclose(np.linalg.det(R), 1.0)
    return cv2.Rodrigues(R)[0].reshape(3)


def _rig() -> SegmentRig:
    return SegmentRig(
        segment_id=0,
        start_s=0.0,
        end_s=10.0,
        camera_pos_m=CAM_POS_M,
        base_focal_px=FOCAL_PX,
        k1=0.0,
        image_shape=SHAPE,
    )


def _pose(rotvec, t_s: float) -> FrameCameraPose:
    return FrameCameraPose(
        t_s=t_s, segment_id=0, rotvec_rad=tuple(float(v) for v in np.asarray(rotvec).ravel())
    )


def _panned(pose: FrameCameraPose, yaw_rad: float) -> FrameCameraPose:
    """The pose turned ``yaw_rad`` about the world vertical through the camera."""
    R = cv2.Rodrigues(np.array([0.0, 0.0, -yaw_rad]))[0]
    base = cv2.Rodrigues(np.asarray(pose.rotvec_rad, dtype=float))[0]
    return _pose(cv2.Rodrigues(base @ R)[0].reshape(3), t_s=pose.t_s)


def _shaken(pose: FrameCameraPose, delta_rad) -> FrameCameraPose:
    """The pose jittered by ``delta_rad`` in camera coordinates (handheld shake)."""
    jitter = cv2.Rodrigues(np.asarray(delta_rad, dtype=float))[0]
    base = cv2.Rodrigues(np.asarray(pose.rotvec_rad, dtype=float))[0]
    return _pose(cv2.Rodrigues(jitter @ base)[0].reshape(3), t_s=pose.t_s)


def _point_segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab)
    t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0) if denom > 0.0 else np.zeros(len(points))
    return np.linalg.norm(points - (a + t[:, np.newaxis] * ab), axis=1)


def _marking_width_px(rig, pose, marking) -> float:
    direction = np.asarray(marking.p1, dtype=float) - np.asarray(marking.p0, dtype=float)
    direction /= np.linalg.norm(direction)
    offset = (
        np.array([0.0, 0.0, 1.0])
        if marking.p0[2] > 0.0
        else np.array([-direction[1], direction[0], 0.0])
    )
    mid = (np.asarray(marking.p0, dtype=float) + np.asarray(marking.p1, dtype=float)) / 2.0
    plus, _ = project_points_3d(mid + 0.5 * marking.width_m * offset, rig, pose)
    minus, _ = project_points_3d(mid - 0.5 * marking.width_m * offset, rig, pose)
    return float(np.clip(np.linalg.norm(plus[0] - minus[0]), 1.2, 14.0))


def _render(rig, pose) -> np.ndarray:
    """Grey-green court with every marking drawn at its true subpixel place."""
    height, width = rig.image_shape
    grid_v, grid_u = np.mgrid[0:height, 0:width]
    pixels = np.column_stack([grid_u.ravel(), grid_v.ravel()]).astype(float)
    image = np.full(height * width, 120.0)
    for marking in court_markings_3d():
        ends, _ = project_points_3d(np.array([marking.p0, marking.p1]), rig, pose)
        if not np.isfinite(ends).all():
            continue
        line_width = _marking_width_px(rig, pose, marking)
        distance = _point_segment_distance(pixels, ends[0], ends[1])
        ramp = np.clip(line_width / 2.0 + 0.5 - distance, 0.0, 1.0)
        np.maximum(image, 120.0 + ramp * (235.0 - 120.0), out=image)
    return image.reshape(height, width).astype(np.uint8)


def _noisy(frame: np.ndarray, rng, sigma: float) -> np.ndarray:
    noise = rng.normal(0.0, sigma, frame.shape)
    return np.clip(frame.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def _corner_errors(pose_true: FrameCameraPose, pose_tracked: FrameCameraPose) -> np.ndarray:
    template = np.array([[kp.xy_m[0], kp.xy_m[1], 0.0] for kp in court_keypoints()])
    truth, _ = project_points_3d(template, _rig(), pose_true)
    tracked, _ = project_points_3d(template, _rig(), pose_tracked)
    return np.linalg.norm(truth - tracked, axis=1)


def _anchor_poses(true_poses, times):
    """The true poses at the requested anchor times, as bundle would hand them over."""
    return [true_poses[round(t * FPS)] for t in times]


# ---------------------------------------------------------------------------
# _estimate_interframe_rotation
# ---------------------------------------------------------------------------


def test_interframe_rotation_recovers_a_known_pan():
    from tennis_analytics.court import trajectory

    rig = _rig()
    pose_a = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    pose_b = _panned(pose_a, np.radians(0.3))
    frame_a = _render(rig, pose_a)
    frame_b = _render(rig, pose_b)

    dR, confidence = trajectory._estimate_interframe_rotation(frame_a, frame_b, rig, pose_a, pose_b)

    assert dR.shape == (3, 3)
    np.testing.assert_allclose(dR @ dR.T, np.eye(3), atol=1e-9)
    assert np.isclose(np.linalg.det(dR), 1.0)
    # The true inter-frame map is R_b R_a^T (camera coords of frame a -> frame b).
    R_a = cv2.Rodrigues(np.asarray(pose_a.rotvec_rad, dtype=float))[0]
    R_b = cv2.Rodrigues(np.asarray(pose_b.rotvec_rad, dtype=float))[0]
    true_dR = R_b @ R_a.T
    angle_err = float(np.linalg.norm(cv2.Rodrigues(dR @ true_dR.T)[0]))
    assert np.degrees(angle_err) < 0.05, f"pan recovered {np.degrees(angle_err):.4f} deg off"
    assert confidence > 0.5, f"inlier confidence {confidence:.2f}"


def test_interframe_rotation_on_a_blank_frame_is_honest():
    from tennis_analytics.court import trajectory

    rig = _rig()
    pose = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    blank = np.full(SHAPE, 120, dtype=np.uint8)

    dR, confidence = trajectory._estimate_interframe_rotation(blank, blank, rig, pose, pose)

    assert confidence == pytest.approx(0.0)
    np.testing.assert_allclose(dR, np.eye(3), atol=1e-12)


# ---------------------------------------------------------------------------
# mandated scenario 1: tripod + white noise, far baseline jitter < 0.015 m
# ---------------------------------------------------------------------------


def test_tripod_white_noise_far_baseline_jitter_below_15mm():
    """The mandated jitter case: median frame-to-frame back-projection shift."""
    rng = np.random.default_rng(5)
    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    clean = _render(rig, pose_true)

    n_frames = 50
    times = [i / FPS for i in range(n_frames)]
    frames = [(t, _noisy(clean, rng, 4.0)) for t in times]
    anchors = [_pose(pose_true.rotvec_rad, t_s=0.0), _pose(pose_true.rotvec_rad, t_s=times[-1])]

    poses = track_segment_rotations(frames, rig, anchors)

    assert len(poses) == n_frames
    # The pixel the far baseline centre really occupies (the scene is static).
    pixel, _ = project_points_3d(np.array([FAR_BASELINE_M]), rig, pose_true)
    ground = pixel_to_plane_m(pixel, rig, poses[0])
    assert np.isfinite(ground).all(), "far baseline pixel does not back-project"

    positions = np.array(
        [pixel_to_plane_m(pixel, rig, pose)[0, :2] for pose in poses]
    )
    assert np.isfinite(positions).all()
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    jitter = float(np.median(steps))
    assert jitter < 0.015, f"far baseline jitter median {jitter * 1000:.1f} mm"

    # A tripod on a static scene must stay locked the whole time.
    assert all(pose.state == POSE_LOCKED for pose in poses)


# ---------------------------------------------------------------------------
# mandated scenario 2: sinusoidal pan + shake + 0.6 s blur, no absent, no warp
# ---------------------------------------------------------------------------


def _pan_scene():
    """Sinusoidal yaw pan with handheld shake and a 0.6 s full-frame blur."""
    rng = np.random.default_rng(17)
    rig = _rig()
    base = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)

    n_frames = 150
    blur_start, blur_stop = 60, 75  # 0.6 s at 25 fps
    frames, true_poses = [], []
    for index in range(n_frames):
        t_s = index / FPS
        yaw = np.radians(6.0) * np.sin(2.0 * np.pi * t_s / 6.0)
        shake = np.radians(0.05) * rng.normal(0.0, 1.0, 3)
        pose = _shaken(_panned(base, yaw), shake)
        pose = _pose(pose.rotvec_rad, t_s=t_s)
        frame = _render(rig, pose)
        if blur_start <= index < blur_stop:
            frame = cv2.GaussianBlur(frame, (0, 0), 14.0)
        frames.append((t_s, frame))
        true_poses.append(pose)
    return rig, frames, true_poses


def _rotation_step_deg(first: FrameCameraPose, second: FrameCameraPose) -> float:
    R1 = cv2.Rodrigues(np.asarray(first.rotvec_rad, dtype=float))[0]
    R2 = cv2.Rodrigues(np.asarray(second.rotvec_rad, dtype=float))[0]
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(R2 @ R1.T)[0])))


def test_pan_shake_and_blur_never_breaks_or_warps_the_track():
    """The mandated pan/shake/blur case: absent == 0, warp jumps == 0, corners < 2 px."""
    rig, frames, true_poses = _pan_scene()
    anchors = _anchor_poses(true_poses, [0.0, 1.2, 2.4, 3.6, 4.8, 5.6])

    poses = track_segment_rotations(frames, rig, anchors)

    assert len(poses) == len(frames)
    assert [pose.t_s for pose in poses] == pytest.approx([t for t, _ in frames])

    # Never absent: a 0.6 s blur is a coast, not a loss of the court.
    absent = sum(1 for pose in poses if pose.state == POSE_ABSENT)
    assert absent == 0, f"{absent} frames labelled absent"

    # Never warps: no pose-to-pose jump beyond the physical pan+shake rate,
    # and no collapse onto a representative (identity) matrix.
    for first, second in itertools.pairwise(poses):
        step = _rotation_step_deg(first, second)
        assert step < 0.6, f"warp jump of {step:.2f} deg at t={second.t_s:.2f}"
    for pose in poses:
        assert np.linalg.norm(pose.rotvec_rad) > 1e-3, "pose collapsed to identity"

    # Corner accuracy: median over frames of the mean corner error < 2.0 px.
    medians = []
    for pose, pose_true in zip(poses, true_poses):
        errors = _corner_errors(pose_true, pose)
        assert np.isfinite(errors).all()
        medians.append(float(errors.mean()))
    corner_median = float(np.median(medians))
    assert corner_median < 2.0, f"corner median error {corner_median:.2f} px"

    # The blur window coasts (or stays locked on residual contrast) but the
    # clean majority of frames are locked.
    locked = sum(1 for pose in poses if pose.state == POSE_LOCKED)
    assert locked > 0.8 * len(poses), f"only {locked}/{len(poses)} frames locked"


# ---------------------------------------------------------------------------
# labelling and covariance
# ---------------------------------------------------------------------------


def test_labels_separate_locked_coasting_and_absent():
    """A 0.5 s flicker coasts; a 3 s court loss is absent; the rest locks."""
    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    clean = _render(rig, pose_true)
    blank = np.full(SHAPE, 120, dtype=np.uint8)

    n_frames = 250
    flicker = (50, 63)  # 0.5 s
    gone = (120, 197)  # 3.1 s
    frames = []
    for index in range(n_frames):
        t_s = index / FPS
        frame = blank if flicker[0] <= index < flicker[1] or gone[0] <= index < gone[1] else clean
        frames.append((t_s, frame))
    anchors = [_pose(pose_true.rotvec_rad, t_s=0.0), _pose(pose_true.rotvec_rad, t_s=(n_frames - 1) / FPS)]

    poses = track_segment_rotations(frames, rig, anchors)

    states = [pose.state for pose in poses]
    # Court frames lock.
    for index in list(range(20, 45)) + list(range(80, 105)):
        assert states[index] == POSE_LOCKED, f"frame {index}: {states[index]}"
    # The short flicker coasts — it must never be called absent.
    assert all(states[i] == POSE_COASTING for i in range(*flicker)), states[flicker[0] : flicker[1]]
    # The long absence is absent in its interior.
    assert all(states[i] == POSE_ABSENT for i in range(gone[0] + 10, gone[1] - 10))
    # And the camera never jumps to a representative matrix while coasting:
    # the tripod held still, so every pose stays near the true one.
    for pose in poses:
        step = _rotation_step_deg(pose_true, pose)
        assert step < 1.0, f"pose at t={pose.t_s:.2f} drifted {step:.2f} deg"


def test_every_pose_carries_a_marginal_covariance():
    """rot_cov is a symmetric PSD (3, 3) and grows where support drops."""
    rig, frames, true_poses = _pan_scene()
    anchors = _anchor_poses(true_poses, [0.0, 2.4, 5.6])

    poses = track_segment_rotations(frames, rig, anchors)

    locked_traces, coasting_traces = [], []
    for pose in poses:
        cov = pose.rot_cov
        assert cov is not None, f"no rot_cov at t={pose.t_s:.2f}"
        assert cov.shape == (3, 3)
        np.testing.assert_allclose(cov, cov.T, atol=1e-12)
        assert np.linalg.eigvalsh(cov).min() > -1e-12
        trace = float(np.trace(cov))
        assert 0.0 < trace < 1e-2
        if pose.state == POSE_LOCKED:
            locked_traces.append(trace)
        elif pose.state == POSE_COASTING:
            coasting_traces.append(trace)
    assert locked_traces, "no locked frames to compare covariance against"
    if coasting_traces:
        assert np.median(coasting_traces) > np.median(locked_traces), (
            "coasting covariance must exceed locked covariance"
        )


# ---------------------------------------------------------------------------
# one-pass streaming variant (S1 v2, Task 7)
# ---------------------------------------------------------------------------


def test_streaming_matches_the_batch_tracker():
    """The stream sees the same frames, so it must answer the same poses."""
    rng = np.random.default_rng(5)
    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    clean = _render(rig, pose_true)
    n_frames = 50
    times = [i / FPS for i in range(n_frames)]
    frames = [_noisy(clean, rng, 4.0) for _ in times]
    anchors = [_pose(pose_true.rotvec_rad, t_s=0.0), _pose(pose_true.rotvec_rad, t_s=times[-1])]

    batch = track_segment_rotations(list(zip(times, frames, strict=True)), rig, anchors)
    streamed = track_segment_rotations_streaming(
        ((t, frame, []) for t, frame in zip(times, frames, strict=True)), rig, anchors
    )

    assert len(streamed) == len(batch)
    assert [pose.t_s for pose in streamed] == pytest.approx(times)
    for streamed_pose, batch_pose in zip(streamed, batch, strict=True):
        assert _rotation_step_deg(streamed_pose, batch_pose) < 0.05
    assert all(pose.state == POSE_LOCKED for pose in streamed)
    assert all(pose.rot_cov is not None for pose in streamed)


def test_streaming_exclude_bboxes_hides_a_player_from_the_corridors():
    """A white player blob riding a line must not move the pose once excluded."""
    rng = np.random.default_rng(11)
    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    clean = _render(rig, pose_true)

    # A bright band straddling the far baseline, wide enough and close enough
    # to the line that its edge out-shines the real ridge for the corridor
    # searching there.
    pixel, _ = project_points_3d(np.array([FAR_BASELINE_M]), rig, pose_true)
    u, v = round(float(pixel[0][0])), round(float(pixel[0][1]))
    blob = np.zeros(SHAPE, dtype=bool)
    blob[v - 10 : v + 18, u - 60 : u + 61] = True

    n_frames = 50
    times = [i / FPS for i in range(n_frames)]
    blobbed = [_noisy(np.where(blob, 250, clean), rng, 4.0) for _ in times]
    anchors = [_pose(pose_true.rotvec_rad, t_s=0.0), _pose(pose_true.rotvec_rad, t_s=times[-1])]
    bbox = (float(u - 60), float(v - 10), float(u + 60), float(v + 17))

    def median_corner_error(poses) -> float:
        return float(np.median([_corner_errors(pose_true, pose).mean() for pose in poses]))

    excluded = track_segment_rotations_streaming(
        ((t, frame, [bbox]) for t, frame in zip(times, blobbed, strict=True)), rig, anchors
    )
    unexcluded = track_segment_rotations_streaming(
        ((t, frame, []) for t, frame in zip(times, blobbed, strict=True)), rig, anchors
    )

    error_excluded = median_corner_error(excluded)
    error_unexcluded = median_corner_error(unexcluded)
    assert error_excluded < 1.0, f"excluded blob still moved the pose {error_excluded:.2f} px"
    assert error_excluded * 3.0 < error_unexcluded, (
        f"exclusion did not help: {error_excluded:.2f} vs {error_unexcluded:.2f} px"
    )


# ---------------------------------------------------------------------------
# 4K resolution scaling and closed-loop streaming (sample2-wide-2160p60)
# ---------------------------------------------------------------------------

SHAPE_4K = (2160, 3840)
FOCAL_4K = FOCAL_PX * (SHAPE_4K[1] / 640.0)  # same FOV as the 640 px rig, 6x scale


def _rig_4k() -> SegmentRig:
    return SegmentRig(
        segment_id=0,
        start_s=0.0,
        end_s=10.0,
        camera_pos_m=CAM_POS_M,
        base_focal_px=FOCAL_4K,
        k1=0.0,
        image_shape=SHAPE_4K,
    )


def test_4k_streaming_recovers_a_wide_anchor_offset():
    """On a 3840 px wide frame the 16 px corridor is only +-8 px in 1080p
    angle: a lone anchor 24 px (4K) off centre in pitch falls out of it, the
    one-shot corridor readings freeze wrong targets and the segment coasts.
    Scaling the corridor by ``max(1.0, width / 1920)`` = 2.0 catches the
    lines, and the closed-loop nudge pulls the running rotation onto them
    from the very next frame."""
    rng = np.random.default_rng(23)
    rig = _rig_4k()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    clean = _render(rig, pose_true)

    anchor = _shaken(pose_true, [24.0 / FOCAL_4K, 0.0, 0.0])
    n_frames = 8
    times = [i / FPS for i in range(n_frames)]
    frames = [_noisy(clean, rng, 4.0) for _ in times]
    anchors = [_pose(anchor.rotvec_rad, t_s=0.0)]

    streamed = track_segment_rotations_streaming(
        ((t, frame, []) for t, frame in zip(times, frames, strict=True)), rig, anchors
    )

    # The first frame is still measured against the bad anchor and may coast;
    # every frame after the nudge must lock.
    locked = sum(1 for pose in streamed if pose.state == POSE_LOCKED)
    assert locked > 0.8 * len(streamed), f"only {locked}/{len(streamed)} frames locked"
    medians = [float(_corner_errors(pose_true, pose).mean()) for pose in streamed]
    corner_median = float(np.median(medians))
    assert corner_median < 0.5, f"corner median error {corner_median:.2f} px"


def test_4k_lock_gate_scales_with_resolution():
    """A bundle rig whose focal is 2 % off leaves a ~7.4 px median corridor
    offset on 4K frames — 3.7 px in 1080p angle, well inside the 6 px lock
    gate there — yet the unscaled 6 px gate calls every frame coasting. The
    gate must scale with the frame width so both trackers still lock."""
    rng = np.random.default_rng(23)
    rig = _rig_4k()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    clean = _render(rig, pose_true)
    rig_mis = SegmentRig(
        segment_id=0,
        start_s=0.0,
        end_s=10.0,
        camera_pos_m=CAM_POS_M,
        base_focal_px=FOCAL_4K * 1.02,
        k1=0.0,
        image_shape=SHAPE_4K,
    )

    n_frames = 6
    times = [i / FPS for i in range(n_frames)]
    frames = [(t, _noisy(clean, rng, 4.0)) for t in times]
    anchors = [_pose(pose_true.rotvec_rad, t_s=0.0), _pose(pose_true.rotvec_rad, t_s=times[-1])]

    batch = track_segment_rotations(frames, rig_mis, anchors)
    streamed = track_segment_rotations_streaming(
        ((t, frame, []) for t, frame in zip(times, [f for _, f in frames], strict=True)),
        rig_mis,
        anchors,
    )

    for name, poses in [("batch", batch), ("streaming", streamed)]:
        locked = sum(1 for pose in poses if pose.state == POSE_LOCKED)
        assert locked == n_frames, f"{name}: only {locked}/{n_frames} frames locked at 4K"
    medians = [float(_corner_errors(pose_true, pose).mean()) for pose in batch + streamed]
    corner_median = float(np.median(medians))
    assert corner_median < 2.0, f"corner median error {corner_median:.2f} px"


def test_effective_corridor_window_scales_with_frame_width(monkeypatch):
    """Both trackers must hand ``half_window_px * max(1.0, width / 1920)``
    to the corridor: 32 px on a 3840 px wide frame, 16 px on 640 px."""
    from tennis_analytics.court import trajectory

    seen: list[int] = []
    real_measure = trajectory.measure_corridor_profiles

    def spy(gray_frames, rig, poses, **kwargs):
        seen.append(int(kwargs["half_window_px"]))
        return real_measure(gray_frames, rig, poses, **kwargs)

    monkeypatch.setattr(trajectory, "measure_corridor_profiles", spy)

    pose = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    anchors = [_pose(pose.rotvec_rad, t_s=0.0)]
    times = [0.0, 1 / FPS]

    big_frame = np.zeros(SHAPE_4K, dtype=np.uint8)
    trajectory.track_segment_rotations([(t, big_frame) for t in times], _rig_4k(), anchors)
    trajectory.track_segment_rotations_streaming(
        ((t, big_frame, []) for t in times), _rig_4k(), anchors
    )
    assert set(seen) == {32}, f"4K corridor windows: {sorted(set(seen))}"

    seen.clear()
    small_frame = np.zeros(SHAPE, dtype=np.uint8)
    trajectory.track_segment_rotations([(t, small_frame) for t in times], _rig(), anchors)
    trajectory.track_segment_rotations_streaming(
        ((t, small_frame, []) for t in times), _rig(), anchors
    )
    assert set(seen) == {16}, f"640 px corridor windows: {sorted(set(seen))}"


def test_streaming_closed_loop_survives_odometry_drift(monkeypatch):
    """Open-loop odometry from a lone anchor drifts out of the corridor on a
    long segment. A 0.015 deg/frame pitch bias puts the chain ~4.5 deg
    (~41 px) off by frame 300 and past the +-16 px corridor around frame
    118; the per-frame closed-loop nudge must keep the predicted pose on the
    lines so every frame still locks."""
    from tennis_analytics.court import trajectory

    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    clean = _render(rig, pose_true)

    n_frames = 300
    times = [i / FPS for i in range(n_frames)]
    rng = np.random.default_rng(31)
    frames = [_noisy(clean, rng, 4.0) for _ in times]
    anchors = [_pose(pose_true.rotvec_rad, t_s=0.0)]

    bias = cv2.Rodrigues(np.array([np.radians(0.015), 0.0, 0.0]))[0]
    real_estimate = trajectory._estimate_interframe_rotation

    def biased_estimate(prev_gray, curr_gray, rig_, prev_pose, curr_pose, **kwargs):
        dR, conf = real_estimate(prev_gray, curr_gray, rig_, prev_pose, curr_pose, **kwargs)
        return bias @ dR, conf

    monkeypatch.setattr(trajectory, "_estimate_interframe_rotation", biased_estimate)

    streamed = track_segment_rotations_streaming(
        ((t, frame, []) for t, frame in zip(times, frames, strict=True)), rig, anchors
    )

    locked = sum(1 for pose in streamed if pose.state == POSE_LOCKED)
    assert locked > 0.9 * len(streamed), f"only {locked}/{len(streamed)} frames locked"
    medians = [float(_corner_errors(pose_true, pose).mean()) for pose in streamed]
    corner_median = float(np.median(medians))
    assert corner_median < 2.0, f"corner median error {corner_median:.2f} px"


def test_streaming_masks_a_zero_weight_nan_measurement_instead_of_crashing(monkeypatch):
    """An ultra-low angle sends a marking sample behind the pinhole: its
    projection is NaN, its tangent (hence normal) is NaN and the corridor
    gives it zero weight. ``_freeze_observations`` used to copy that NaN normal
    straight through, so the residual came back NaN and ``0.0 * NaN`` poisoned
    the block matrix — ``solveh_banded`` then died with "array must not contain
    infs or NaNs" at the very end of the segment. A zero-weight sample with a
    NaN normal / behind-camera point must be masked out, and the stream must
    still return finite poses."""
    from tennis_analytics.court.ridge import CorridorMeasurement

    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    clean = _render(rig, pose_true)

    # A point behind the pinhole: project_points_3d has no pixel for it, and
    # _marking_geometry turns its degenerate tangent into a NaN normal.
    behind = np.array([0.0, -64.0, 24.0])
    assert not np.isfinite(project_points_3d(behind, rig, pose_true)[0]).all()

    n_frames = 8
    times = [i / FPS for i in range(n_frames)]
    frames = [clean for _ in times]
    anchors = [
        _pose(pose_true.rotvec_rad, t_s=0.0),
        _pose(pose_true.rotvec_rad, t_s=times[-1]),
    ]

    from tennis_analytics.court import trajectory

    real_measure = trajectory.measure_corridor_profiles

    def measure_with_a_nan_line(gray_frames, rig_, poses, **kwargs):
        batch = real_measure(gray_frames, rig_, poses, **kwargs)
        k = int(kwargs["samples_per_line"])
        pose_list = list(poses) if isinstance(poses, (list, tuple)) else [poses]
        n_markings = len(batch) // len(pose_list)
        out: list[CorridorMeasurement] = []
        for i, pose in enumerate(pose_list):
            nan_meas = CorridorMeasurement(
                frame_index=i,
                t_s=float(pose.t_s),
                line_name="behind_camera",
                points_xyz_m=np.tile(behind, (k, 1)),
                pixels_uv=np.full((k, 2), np.nan),
                normals=np.full((k, 2), np.nan),
                widths_px=np.full(k, 2.0),
                deltas_px=np.full(k, np.nan),
                snr=np.zeros(k),
                weights=np.zeros(k),
                support=0.0,
            )
            # Keep two real readings per frame so the solve stays well posed,
            # and drop the rest to hold support under the closed-loop
            # threshold: the banded solve, not the per-frame nudge, is what
            # crashes on the poisoned row.
            block = batch[i * n_markings : (i + 1) * n_markings]
            out.extend(block[:2])
            out.append(nan_meas)
        return out

    monkeypatch.setattr(trajectory, "measure_corridor_profiles", measure_with_a_nan_line)

    poses = track_segment_rotations_streaming(
        ((t, frame, []) for t, frame in zip(times, frames, strict=True)), rig, anchors
    )

    assert len(poses) == n_frames
    for pose in poses:
        assert np.isfinite(pose.rotvec_rad).all(), f"NaN rotvec at t={pose.t_s:.2f}"
        assert np.isfinite(pose.log_zoom), f"NaN zoom at t={pose.t_s:.2f}"
        assert pose.rot_cov is not None and np.isfinite(pose.rot_cov).all(), (
            f"NaN rot_cov at t={pose.t_s:.2f}"
        )


# ---------------------------------------------------------------------------
# _closed_loop_nudge: the Gauss-Newton step lives in rotvec space
# ---------------------------------------------------------------------------


def _frozen_corridor_observation(rig, pose_true) -> dict[str, np.ndarray]:
    """One frame's frozen corridor targets, as ``_freeze_observations`` would
    hand them to the nudge: marking sample points, their pixels at
    ``pose_true`` and the image-plane normals."""
    points, targets, normals = [], [], []
    for marking in court_markings_3d():
        p0 = np.asarray(marking.p0, dtype=float)
        p1 = np.asarray(marking.p1, dtype=float)
        ends, _ = project_points_3d(np.array([p0, p1]), rig, pose_true)
        if not np.isfinite(ends).all():
            continue
        direction = ends[1] - ends[0]
        length = float(np.linalg.norm(direction))
        if length < 1.0:
            continue
        normal = np.array([-direction[1], direction[0]]) / length
        for s in np.linspace(0.1, 0.9, 6):
            pixel, _ = project_points_3d(p0 + s * (p1 - p0), rig, pose_true)
            if not np.isfinite(pixel[0]).all():
                continue
            u, v = float(pixel[0][0]), float(pixel[0][1])
            if not (0.0 <= u < rig.image_shape[1] and 0.0 <= v < rig.image_shape[0]):
                continue
            points.append(p0 + s * (p1 - p0))
            targets.append([u, v])
            normals.append(normal)
    return {
        "points": np.array(points),
        "targets": np.array(targets),
        "normals": np.array(normals),
        "weights": np.ones(len(points)),
    }


def test_closed_loop_nudge_reduces_residual_at_real_camera_rotvec_norm():
    """A fence camera looking down at the court sits at ||theta|| ~ 1.9 rad,
    so the nudge's Gauss-Newton step must be added to the Rodrigues vector —
    the same ``x = x + delta`` the banded solve applies — not left-multiplied
    as ``rodrigues_to_matrix(step) @ R_curr``. At that norm the left twist
    rotates a yaw/roll correction about twenty degrees away from the step
    direction, so the residual barely drops (and can grow) instead of being
    driven to zero in one step."""
    from tennis_analytics.court import trajectory
    from tennis_analytics.court.rig import matrix_to_rodrigues, rodrigues_to_matrix

    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    assert np.linalg.norm(pose_true.rotvec_rad) > 1.8, "test camera must sit at a real rotvec norm"
    observation = _frozen_corridor_observation(rig, pose_true)
    assert len(observation["points"]) > 30, "corridor observation too thin to constrain the pose"
    R_true = rodrigues_to_matrix(pose_true.rotvec_rad)

    def rms_residual(R: np.ndarray) -> float:
        raw, _ = trajectory._frame_residual_jacobian(
            rig, observation, matrix_to_rodrigues(R), 0.0, rig.segment_id, False
        )
        return float(np.sqrt(np.mean(raw**2)))

    for name, drift in [
        ("pitch", [0.008, 0.0, 0.0]),
        ("roll", [0.0, 0.008, 0.0]),
        ("yaw", [0.0, 0.0, 0.008]),
    ]:
        R_curr = rodrigues_to_matrix(drift) @ R_true
        before = rms_residual(R_curr)
        assert before > 0.5, f"{name}: the drift did not move the lines ({before:.2f} px)"

        R_nudged = trajectory._closed_loop_nudge(
            rig, observation, R_curr, 0.0, trajectory.HUBER_F_SCALE
        )
        after = rms_residual(R_nudged)
        assert after < 0.1 * before, (
            f"{name}: nudge left residual {before:.2f} -> {after:.2f} px at "
            f"||theta||={float(np.linalg.norm(matrix_to_rodrigues(R_curr))):.2f} rad"
        )


# ---------------------------------------------------------------------------
# SO(3) odometry residual in the banded assembly
# ---------------------------------------------------------------------------


def _yaw_sweep_setup(n: int = 12):
    """A fence camera panning at constant world yaw, with exact odometry.

    The base pose looks down at the court from behind the baseline, so every
    frame sits at ``||rotvec|| ~ 1.9 rad``; a world-vertical yaw then makes
    the camera-frame odometry step ``dR = R_t R_{t-1}^T`` point nowhere near
    the rotvec difference ``x[t] - x[t-1]``. The odometry prior must still
    find the true trajectory stress-free.
    """
    from tennis_analytics.court.rig import matrix_to_rodrigues, rodrigues_to_matrix

    rig = _rig()
    base = _look_at_rotvec(CAM_POS_M, TARGET_M)
    assert np.linalg.norm(base) > 1.8, "test camera must sit at a real rotvec norm"
    R_base = rodrigues_to_matrix(base)
    yaw_step = 0.02
    R_true = [rodrigues_to_matrix([0.0, 0.0, -yaw_step * t]) @ R_base for t in range(n)]
    x_true = np.zeros((n, 3))
    for t, R in enumerate(R_true):
        x_true[t] = matrix_to_rodrigues(R)
    odom_dR = [R_true[t + 1] @ R_true[t].T for t in range(n - 1)]
    odom_conf = [1.0] * (n - 1)
    return rig, x_true, odom_dR, odom_conf


def _empty_observations(n: int) -> list[dict[str, np.ndarray]]:
    return [
        {
            "points": np.zeros((0, 3)),
            "targets": np.zeros((0, 2)),
            "normals": np.zeros((0, 2)),
            "weights": np.zeros(0),
        }
        for _ in range(n)
    ]


def test_odometry_residual_is_stress_free_on_the_true_so3_trajectory() -> None:
    """Exact odometry of a tilted panning camera leaves the gradient at zero.

    The old residual ``x[t] - x[t-1] - rotvec(dR)`` is not the rotation error
    once the base tilt is large: even with perfect odometry it leaves a
    systematic off-axis pull of milliradians, which the strong prior weight
    then bakes into the trajectory. The SO(3) residual
    ``x[t] - log(dR @ R(x[t-1]))`` vanishes identically on the truth.
    """
    from tennis_analytics.court import trajectory

    rig, x_true, odom_dR, odom_conf = _yaw_sweep_setup()
    n = len(x_true)
    dt = 1.0 / FPS
    diag, _off1, _off2, grad = trajectory._assemble(
        x_true,
        [t * dt for t in range(n)],
        _empty_observations(n),
        rig,
        odom_dR,
        odom_conf,
        dt,
        allow_zoom=False,
        sigma_odom=0.02,
        sigma_accel=1e12,
        huber_f_scale=trajectory.HUBER_F_SCALE,
    )
    assert np.max(np.abs(grad[:, :3])) < 1e-8, (
        f"exact odometry still pulls with {float(np.max(np.abs(grad[:, :3]))):.2e} rad"
    )
    # The prior must still be present, not silently dropped.
    assert np.max(diag[:, :3, :3]) > 1.0


def test_odometry_jacobian_matches_the_finite_difference_gradient() -> None:
    """The assembled gradient is the true derivative of the odometry energy.

    Near ``||rotvec|| ~ 2 rad`` the prediction ``log(dR @ R(x))`` moves
    against the previous frame's vector by a full ``3 x 3`` matrix, not by
    ``-I``; a Jacobian that ignores this points the Gauss-Newton step off the
    energy gradient and the solve drifts under the strong prior.
    """
    from tennis_analytics.court import trajectory
    from tennis_analytics.court.rig import matrix_to_rodrigues, rodrigues_to_matrix

    rig, x_true, odom_dR, odom_conf = _yaw_sweep_setup()
    n = len(x_true)
    dt = 1.0 / FPS
    sigma_odom = 0.02
    k_base = 1.0 / (sigma_odom**2 * dt)

    def energy(x: np.ndarray) -> float:
        total = 0.0
        for t in range(1, n):
            k = odom_conf[t - 1] * k_base
            pred = matrix_to_rodrigues(odom_dR[t - 1] @ rodrigues_to_matrix(x[t - 1, :3]))
            e = x[t, :3] - pred
            total += 0.5 * k * float(e @ e)
        return total

    rng = np.random.default_rng(11)
    x_pert = x_true + rng.normal(0.0, 0.01, size=(n, 3))

    _, _, _, grad = trajectory._assemble(
        x_pert,
        [t * dt for t in range(n)],
        _empty_observations(n),
        rig,
        odom_dR,
        odom_conf,
        dt,
        allow_zoom=False,
        sigma_odom=sigma_odom,
        sigma_accel=1e12,
        huber_f_scale=trajectory.HUBER_F_SCALE,
    )
    assert np.max(np.abs(grad)) > 1.0, "the perturbation must leave a real gradient"

    step = 1e-5
    worst = 0.0
    for t in range(n):
        for axis in range(3):
            plus = x_pert.copy()
            minus = x_pert.copy()
            plus[t, axis] += step
            minus[t, axis] -= step
            fd = (energy(plus) - energy(minus)) / (2.0 * step)
            worst = max(worst, abs(grad[t, axis] - fd) / max(1.0, abs(fd)))
    assert worst < 1e-5, f"analytic gradient deviates from FD by {worst:.2e}"


# ---------------------------------------------------------------------------
# Vectorised assembly: equivalence with the scalar reference and RAM bound
# ---------------------------------------------------------------------------


def _reference_assemble(x, times, observations, rig, odom_dR, odom_conf, dt, **kwargs):
    """The banded assembly built straight from the scalar frame residual.

    This is deliberately the slow, obvious construction: corridor rows come
    from :func:`_frame_residual_jacobian` one frame at a time, the odometry
    and acceleration blocks are written out in full. The vectorised
    ``_assemble`` must reproduce it entry for entry.
    """
    from tennis_analytics.court import trajectory

    allow_zoom = kwargs["allow_zoom"]
    huber_f_scale = kwargs["huber_f_scale"]
    n = len(times)
    d = 4 if allow_zoom else 3
    eye3 = np.eye(3)
    diag = np.zeros((n, d, d))
    off1 = np.zeros((max(n - 1, 0), d, d))
    off2 = np.zeros((max(n - 2, 0), d, d))
    grad = np.zeros((n, d))
    for t in range(n):
        raw, J = trajectory._frame_residual_jacobian(
            rig, observations[t], x[t], times[t], rig.segment_id, allow_zoom
        )
        valid = np.isfinite(raw) & np.isfinite(J).all(axis=1)
        if not valid.all():
            raw = np.where(valid, raw, 0.0)
            J = np.where(valid[:, np.newaxis], J, 0.0)
        huber = np.minimum(1.0, huber_f_scale / np.maximum(np.abs(raw), 1e-9))
        w = observations[t]["weights"] * huber
        diag[t] += J.T @ (w[:, np.newaxis] * J)
        grad[t] += J.T @ (w * raw)
    k_base = 1.0 / (kwargs["sigma_odom"] ** 2 * dt)
    for t in range(1, n):
        k = max(odom_conf[t - 1], trajectory.ODOM_CONF_FLOOR) * k_base
        prev = x[t - 1, :3]
        e = x[t, :3] - trajectory._odometry_prediction(odom_dR[t - 1], prev, x[t, :3])
        D = np.zeros((3, 3))
        for axis in range(3):
            plus = prev.copy()
            minus = prev.copy()
            plus[axis] += trajectory.FD_STEP_ROT_RAD
            minus[axis] -= trajectory.FD_STEP_ROT_RAD
            D[:, axis] = (
                trajectory._odometry_prediction(odom_dR[t - 1], plus, x[t, :3])
                - trajectory._odometry_prediction(odom_dR[t - 1], minus, x[t, :3])
            ) / (2.0 * trajectory.FD_STEP_ROT_RAD)
        diag[t, :3, :3] += k * eye3
        diag[t - 1, :3, :3] += k * (D.T @ D)
        off1[t - 1, :3, :3] -= k * D.T
        grad[t, :3] += k * e
        grad[t - 1, :3] -= k * (D.T @ e)
    if n >= 3:
        k_accel = 1.0 / (kwargs["sigma_accel"] ** 2 * dt**3)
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
        diag[:, 3, 3] += trajectory.ZOOM_RIDGE
        grad[:, 3] += trajectory.ZOOM_RIDGE * x[:, 3]
    for t in range(n):
        diag[t] += trajectory.DIAG_RIDGE * np.eye(d)
    return diag, off1, off2, grad


def _mixed_observations(rig, n: int) -> tuple[list[dict[str, np.ndarray]], np.ndarray]:
    """Per-frame corridor sets with empty, behind-camera and zero-weight rows.

    The vectorised assembly must mask exactly the rows the scalar path masks:
    a point behind the pinhole (NaN pixel), a zero-weight sample and whole
    frames without samples all appear here.
    """
    rng = np.random.default_rng(5)
    base = _look_at_rotvec(CAM_POS_M, TARGET_M)
    observations = []
    x = np.zeros((n, 4))
    for t in range(n):
        pose = _panned(_pose(base, t_s=t / FPS), 0.004 * t)
        x[t, :3] = np.asarray(pose.rotvec_rad) + rng.normal(0.0, 0.002, size=3)
        x[t, 3] = 0.001 * t
        observation = _frozen_corridor_observation(rig, pose)
        count = len(observation["points"])
        keep = max(0, count - t % 7)  # vary the sample count per frame
        for key in ("points", "targets", "normals", "weights"):
            observation[key] = observation[key][:keep]
        if t % 5 == 0:  # a point behind the pinhole
            observation["points"] = np.vstack([observation["points"], [[0.0, -60.0, 0.0]]])
            observation["targets"] = np.vstack([observation["targets"], [100.0, 100.0]])
            observation["normals"] = np.vstack([observation["normals"], [1.0, 0.0]])
            observation["weights"] = np.append(observation["weights"], 1.0)
        if t % 3 == 0 and len(observation["weights"]) > 2:
            observation["weights"][1] = 0.0  # a sample the tracker discarded
        if t % 11 == 0:  # a frame the corridor never reached
            for key in ("points", "targets", "normals", "weights"):
                observation[key] = np.empty_like(observation[key])
        observations.append(observation)
    return observations, x


def test_vectorised_assemble_matches_the_scalar_reference() -> None:
    """Chunked vectorisation must not move a single entry of the system.

    The two paths sum in different orders, so the bound is relative; a wrong
    mask, a mislabelled finite-difference axis or a lost huber weight shows
    up as an O(1) deviation, orders of magnitude above this.
    """
    from tennis_analytics.court import trajectory

    rig = _rig()
    n = 40
    observations, x = _mixed_observations(rig, n)
    times = [t / FPS for t in range(n)]
    rng = np.random.default_rng(9)
    odom_dR = [cv2.Rodrigues(rng.normal(0.0, 0.004, size=3))[0] for _ in range(n - 1)]
    odom_conf = [0.0 if t % 7 == 0 else 0.5 + 0.5 * (t % 3) / 2.0 for t in range(n - 1)]
    kwargs = {
        "allow_zoom": True,
        "sigma_odom": 0.02,
        "sigma_accel": 0.05,
        "huber_f_scale": trajectory.HUBER_F_SCALE,
    }
    got = trajectory._assemble(x, times, observations, odom_dR=odom_dR, odom_conf=odom_conf, dt=1.0 / FPS, rig=rig, **kwargs)
    want = _reference_assemble(x, times, observations, rig, odom_dR, odom_conf, 1.0 / FPS, **kwargs)
    for name, a, b in zip(("diag", "off1", "off2", "grad"), got, want, strict=True):
        scale = max(float(np.max(np.abs(b))), 1.0)
        delta = float(np.max(np.abs(a - b)))
        assert delta <= 1e-10 * scale, f"{name}: max deviation {delta:.3e} vs scale {scale:.3e}"


def test_assemble_peak_ram_stays_under_30_mb() -> None:
    """A 3000-frame assembly must never hold more than 30 MB over baseline.

    Vectorising the corridor over every frame at once would materialise
    hundreds of thousands of per-sample rotation matrices; the chunked loop
    keeps the working set to one chunk, which is what lets a 20-minute
    segment solve inside a laptop. The peak is sampled from ``/proc`` inside
    the child, not ``ru_maxrss``: Linux keeps a forked child's inherited
    peak across ``execve``, so the parent's history would poison the number.
    """
    script = r"""
import gc
import os
import threading
import time

import numpy as np

from tennis_analytics.court import trajectory
from tennis_analytics.court.rig import SegmentRig

rig = SegmentRig(
    segment_id=0,
    start_s=0.0,
    end_s=120.0,
    camera_pos_m=(0.0, -22.0, 8.0),
    base_focal_px=520.0,
    k1=-0.05,
    image_shape=(360, 640),
)
n, m = 3000, 150
rng = np.random.default_rng(3)
x = rng.normal(0.0, 0.005, size=(n, 4))
x[:, :3] += [0.1, 1.9, 0.05]
observations = [
    {
        "points": rng.uniform([-5.0, -12.0, 0.0], [5.0, 12.0, 0.01], size=(m, 3)),
        "targets": rng.normal(0.0, 1.0, size=(m, 2)),
        "normals": rng.normal(size=(m, 2)),
        "weights": np.ones(m),
    }
    for _ in range(n)
]
odom_dR = [np.eye(3) for _ in range(n - 1)]
odom_conf = [0.9] * (n - 1)


def rss_bytes() -> int:
    with open(f"/proc/{os.getpid()}/statm") as fh:
        return int(fh.read().split()[1]) * 4096


stop = threading.Event()
samples = []


def poll() -> None:
    while not stop.is_set():
        samples.append(rss_bytes())
        time.sleep(0.005)


gc.collect()
before = rss_bytes()
watcher = threading.Thread(target=poll, daemon=True)
watcher.start()
trajectory._assemble(
    x,
    [t / 25.0 for t in range(n)],
    observations,
    rig,
    odom_dR,
    odom_conf,
    1.0 / 25.0,
    allow_zoom=True,
    sigma_odom=0.02,
    sigma_accel=0.05,
    huber_f_scale=trajectory.HUBER_F_SCALE,
)
stop.set()
watcher.join()
print(int(max(max(samples), rss_bytes()) - before))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=600,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"},
        check=True,
    )
    peak_bytes = int(result.stdout.strip())
    assert peak_bytes < 30e6, f"assembly peaked {peak_bytes / 1e6:.1f} MB over baseline"


# ---------------------------------------------------------------------------
# Streaming odometry exclusion, micro-batching and relock
# ---------------------------------------------------------------------------


def test_streaming_odometry_excludes_player_boxes(monkeypatch):
    """The player boxes must reach the odometry, not just the corridors.

    A white kit is the strongest corner source in a soft-tennis frame; if
    ``goodFeaturesToTrack`` is allowed to seed corners on it, the tracked
    player motion — not the camera pan — becomes the dominant RANSAC set and
    the whole segment rides on the wrong rotation. The streaming tracker has
    the boxes on hand, so it must hand the estimator a mask that blanks them
    (inflated by ``BBOX_INFLATE_PX``) before corners are ever picked.
    """
    from tennis_analytics.court import trajectory
    from tennis_analytics.court.ridge import BBOX_INFLATE_PX

    seen: list[np.ndarray | None] = []
    real_estimate = trajectory._estimate_interframe_rotation

    def spy(prev_gray, curr_gray, rig_, prev_pose, curr_pose, **kwargs):
        seen.append(kwargs.get("exclude_mask"))
        return real_estimate(prev_gray, curr_gray, rig_, prev_pose, curr_pose, **kwargs)

    monkeypatch.setattr(trajectory, "_estimate_interframe_rotation", spy)

    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    clean = _render(rig, pose_true)
    times = [i / FPS for i in range(10)]
    frames = [_noisy(clean, np.random.default_rng(3), 4.0) for _ in times]
    anchors = [_pose(pose_true.rotvec_rad, t_s=0.0)]
    bbox = (100.0, 80.0, 200.0, 160.0)

    track_segment_rotations_streaming(
        ((t, frame, [bbox]) for t, frame in zip(times, frames, strict=True)), rig, anchors
    )

    assert len(seen) == len(times) - 1
    for mask in seen:
        assert mask is not None, "streaming odometry ran without an exclusion mask"
        assert mask.shape == SHAPE and mask.dtype == np.uint8
        assert mask[120, 150] == 255, "the box interior is not excluded"
        assert mask[
            int(80 - BBOX_INFLATE_PX - 1), 150
        ] == 0, "the mask is inflated far beyond BBOX_INFLATE_PX"
        assert mask[10, 10] == 0, "the mask excludes the whole frame"


def test_interframe_rotation_exclude_mask_ignores_a_moving_player():
    """A textured kit running across the frame must not bias the odometry.

    The mask is the only defence the Wahba solve has: a noise-textured kit
    out-shines every court line as a corner source, and its 30 px jump dwarfs
    the 0.3 deg pan. With the kit's previous-frame footprint masked out, the
    estimator must recover the pan as cleanly as on the unspoiled pair.
    """
    from tennis_analytics.court import trajectory

    rig = _rig()
    pose_a = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    pose_b = _panned(pose_a, np.radians(0.3))
    frame_a = _render(rig, pose_a)
    frame_b = _render(rig, pose_b)

    rng = np.random.default_rng(7)
    kit = rng.integers(0, 256, size=(150, 250), dtype=np.uint8)
    kit_a = frame_a.copy()
    kit_b = frame_b.copy()
    kit_a[80:230, 150:400] = kit
    kit_b[80:230, 180:430] = kit

    mask = np.zeros(SHAPE, dtype=np.uint8)
    mask[80 - 4 : 230 + 5, 150 - 4 : 400 + 5] = 255

    R_a = cv2.Rodrigues(np.asarray(pose_a.rotvec_rad, dtype=float))[0]
    R_b = cv2.Rodrigues(np.asarray(pose_b.rotvec_rad, dtype=float))[0]
    true_dR = R_b @ R_a.T

    def angle_err(dR: np.ndarray) -> float:
        return float(np.degrees(np.linalg.norm(cv2.Rodrigues(dR @ true_dR.T)[0])))

    clean, _ = trajectory._estimate_interframe_rotation(frame_a, frame_b, rig, pose_a, pose_b)
    blind, _ = trajectory._estimate_interframe_rotation(kit_a, kit_b, rig, pose_a, pose_b)
    masked, conf = trajectory._estimate_interframe_rotation(
        kit_a, kit_b, rig, pose_a, pose_b, exclude_mask=mask
    )
    assert angle_err(clean) < 0.05, "the clean pair stopped recovering the pan"
    assert angle_err(blind) > 0.2, "the running kit did not bias the unmasked odometry"
    assert angle_err(masked) < 0.05, f"masked odometry {angle_err(masked):.3f} deg off"
    assert conf > 0.5, f"masked confidence {conf:.2f}"


def test_streaming_measures_corridors_in_micro_batches(monkeypatch):
    """One frame at a time never reaches the torch corridor path.

    ``measure_corridor_profiles`` only switches to the GPU batch sampler at
    ``TORCH_MIN_BATCH`` frames, so a stream that measures every frame on its
    own leaves the accelerator idle for the whole segment. The tracker must
    buffer a short micro-batch — small enough that the closed-loop prediction
    still holds inside the corridor across it — and measure it in one call.
    """
    from tennis_analytics.court import trajectory

    seen: list[int] = []
    real_measure = trajectory.measure_corridor_profiles

    def spy(gray_frames, rig, poses, **kwargs):
        frames = np.asarray(gray_frames)
        seen.append(1 if frames.ndim == 2 else int(frames.shape[0]))
        return real_measure(gray_frames, rig, poses, **kwargs)

    monkeypatch.setattr(trajectory, "measure_corridor_profiles", spy)

    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    clean = _render(rig, pose_true)
    rng = np.random.default_rng(17)
    n_frames = 50
    times = [i / FPS for i in range(n_frames)]
    frames = [_noisy(clean, rng, 4.0) for _ in times]
    anchors = [_pose(pose_true.rotvec_rad, t_s=0.0), _pose(pose_true.rotvec_rad, t_s=times[-1])]

    streamed = track_segment_rotations_streaming(
        ((t, frame, []) for t, frame in zip(times, frames, strict=True)), rig, anchors
    )

    assert sum(seen) == n_frames, f"corridor calls cover {sum(seen)} of {n_frames} frames"
    assert max(seen) == trajectory.STREAM_BATCH_FRAMES
    assert all(b >= 8 for b in seen[:-1]), f"trailing micro-batches below torch floor: {seen}"
    assert all(pose.state == POSE_LOCKED for pose in streamed)


def test_streaming_relocks_after_a_sudden_camera_jump():
    """A mid-segment cutaway the odometry cannot follow must not coast forever.

    The stream cuts to a blank replay card for half a second and returns 5 deg
    off: the odometry across the gap is blind, and the running rotation never
    finds the lines again. Once the corridor has been lost for
    ``RELOCK_AFTER_S``, the tracker must ask the supplied ``relock_fn`` for a
    fresh pose, re-measure the current frame through a wide corridor to
    confirm it, and carry on locked from there.
    """
    rig = _rig()
    pose_a = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    pose_b = _panned(pose_a, np.radians(5.0))
    frame_a = _render(rig, pose_a)
    frame_b = _render(rig, pose_b)

    n_frames = 100
    cut, back = 50, 64
    times = [i / FPS for i in range(n_frames)]
    rng = np.random.default_rng(19)
    frames = [_noisy(frame_a, rng, 4.0) for _ in range(cut)]
    blank = np.full(SHAPE, 90, dtype=np.uint8)
    frames += [blank.copy() for _ in range(back - cut)]
    frames += [_noisy(frame_b, rng, 4.0) for _ in range(n_frames - back)]
    anchors = [_pose(pose_a.rotvec_rad, t_s=0.0)]

    calls: list[float] = []

    def relock_fn(t, gray):
        calls.append(float(t))
        return _pose(pose_b.rotvec_rad, t_s=float(t))

    streamed = track_segment_rotations_streaming(
        ((t, frame, []) for t, frame in zip(times, frames, strict=True)),
        rig,
        anchors,
        relock_fn=relock_fn,
    )

    assert calls, "relock_fn was never consulted after the corridor was lost"
    after = [pose for pose in streamed if pose.t_s >= back / FPS + 0.5]
    locked = sum(1 for pose in after if pose.state == POSE_LOCKED)
    assert locked > 0.9 * len(after), f"only {locked}/{len(after)} locked after the jump"
    medians = [float(_corner_errors(pose_b, pose).mean()) for pose in after]
    corner_median = float(np.median(medians))
    assert corner_median < 2.0, f"corner median after relock {corner_median:.2f} px"


def test_streaming_relock_throttles_when_court_stays_absent():
    """Heavy initializers cannot run at 15-30 Hz through an absent gap.

    Once ``relock_fn`` declines (or finds nothing useful), the tracker must wait
    at least ``RELOCK_COOLDOWN_S`` before polling it again instead of hammering
    it on every frame of a long cut.
    """
    rig = _rig()
    pose_a = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    frame_a = _render(rig, pose_a)
    blank = np.full(SHAPE, 90, dtype=np.uint8)

    n_frames = 140  # 5.6 s at 25 fps
    cut = 10
    times = [i / FPS for i in range(n_frames)]
    frames = [frame_a for _ in range(cut)] + [blank for _ in range(n_frames - cut)]
    anchors = [_pose(pose_a.rotvec_rad, t_s=0.0)]

    calls: list[float] = []

    def relock_fn(t, _gray):
        calls.append(float(t))

    track_segment_rotations_streaming(
        ((t, frame, []) for t, frame in zip(times, frames, strict=True)),
        rig,
        anchors,
        relock_fn=relock_fn,
    )

    assert 1 <= len(calls) <= 4, f"relock_fn hammered {len(calls)} times during 5.2s absent"


def test_streaming_wide_corridor_recovers_moderate_pan_without_relock_fn():
    """A sudden ~3 deg whip-pan pushes the court just past the narrow 16 px
    corridor yet still sits inside ``RELOCK_WINDOW_FACTOR * half_window``;
    wide-corridor nudge on the running pose recovers without ``relock_fn``."""
    rig = _rig()
    pose_a = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M), t_s=0.0)
    pose_b = _panned(pose_a, np.radians(2.8))
    frame_a = _render(rig, pose_a)
    frame_b = _render(rig, pose_b)

    n_frames = 90
    cut, back = 25, 39
    times = [i / FPS for i in range(n_frames)]
    rng = np.random.default_rng(23)
    frames = [_noisy(frame_a, rng, 3.0) for _ in range(cut)]
    frames += [np.full(SHAPE, 90, dtype=np.uint8) for _ in range(back - cut)]
    frames += [_noisy(frame_b, rng, 3.0) for _ in range(n_frames - back)]
    anchors = [_pose(pose_a.rotvec_rad, t_s=0.0)]

    streamed = track_segment_rotations_streaming(
        ((t, frame, []) for t, frame in zip(times, frames, strict=True)),
        rig,
        anchors,
    )

    after = [pose for pose in streamed if pose.t_s >= back / FPS + 1.0]
    locked = sum(1 for pose in after if pose.state == POSE_LOCKED)
    assert locked > 0.9 * len(after), f"only {locked}/{len(after)} recovered via wide corridor"
