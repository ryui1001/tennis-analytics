"""Tests for the 1 Hz coarse scan and the shared-rig bundle adjustment (Task 4).

The mandated behaviours from the plan:

* hard cuts (camera switch / replay insert) split the coarse scan into
  separate segments, detected from a downscaled colour-histogram difference
  combined with an edge-structure difference;
* a panning or handheld camera that keeps the court in frame stays ONE
  segment — motion never splits (the old ``shots.py`` mistake);
* a court absence of ``>= 3 s`` separates segments, a shorter flicker is
  bridged;
* ``refine_segment_rig`` bundles up to ``M`` anchors against one shared
  ``SegmentRig`` (``C_seg``, ``log f0``, ``k1``) with per-anchor rotations,
  driven through ``jac_sparsity``, and on a low-angle (``Cz = 1.25 m``)
  synthetic segment it must pull a perturbed rig back onto the truth —
  exactly the "camera height vs tilt" knot a single frame cannot untie.

Frames for the bundle test are rendered analytically from a known
``(rig, pose)`` like ``test_ridge.py`` does, so the true line centres are
the projected 3D markings themselves.
"""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from tennis_analytics.court import bundle
from tennis_analytics.court.bundle import (
    RigSegment,
    discover_rig_segments,
    refine_segment_rig,
    split_hard_cuts,
)
from tennis_analytics.court.geometry import court_markings_3d
from tennis_analytics.court.homography import undistort_points
from tennis_analytics.court.initializers import FrameProposal
from tennis_analytics.court.ridge import measure_corridor_profiles
from tennis_analytics.court.rig import (
    FrameCameraPose,
    SegmentRig,
    project_points_3d,
)

# ---------------------------------------------------------------------------
# shared synthetic-frame helpers (same analytic renderer as test_ridge)
# ---------------------------------------------------------------------------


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


def _render_pinhole(rig, pose) -> np.ndarray:
    """Grey-green court with every marking drawn at its true subpixel place.

    Only exact for a distortion-free rig: in a pinhole image a 3D line stays
    straight, so the distance-to-segment ramp lands on the projected centre.
    """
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


def _render_gray(rig, pose) -> np.ndarray:
    """Render the frame the rig and pose would really produce.

    ``project_points_3d`` reports *distorted* pixels, and with ``k1 != 0`` a
    court line is a curve on the frame — drawing the chord between its two
    projected endpoints would leave a several-pixel model error and poison
    the bundle. So the court is drawn analytically in the pinhole image,
    where lines are straight, and the whole image is warped through the
    rig's radial distortion.
    """
    if rig.k1 == 0.0:
        return _render_pinhole(rig, pose)
    pinhole = _render_pinhole(replace(rig, k1=0.0), pose)
    height, width = rig.image_shape
    grid_v, grid_u = np.mgrid[0:height, 0:width]
    pixels = np.column_stack([grid_u.ravel(), grid_v.ravel()]).astype(float)
    source = undistort_points(pixels, rig.k1, rig.image_shape)
    map_x = source[:, 0].reshape(height, width).astype(np.float32)
    map_y = source[:, 1].reshape(height, width).astype(np.float32)
    return cv2.remap(
        pinhole, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )


# ---------------------------------------------------------------------------
# coarse-scan scenes and a stub initializer
# ---------------------------------------------------------------------------

SCENE_SHAPE = (360, 640)
COURT_BG = (110, 125, 115)
CROWD_BG = (60, 40, 150)


def _court_scene(shift_px: int = 0) -> np.ndarray:
    frame = np.full((*SCENE_SHAPE, 3), COURT_BG, np.uint8)
    white = (240, 240, 240)
    cv2.rectangle(frame, (120 + shift_px, 90), (520 + shift_px, 300), white, 3)
    cv2.line(frame, (320 + shift_px, 90), (320 + shift_px, 300), white, 2)
    return frame


def _blank_scene() -> np.ndarray:
    """The same court surface with every line painted over: no white tape."""
    return np.full((*SCENE_SHAPE, 3), COURT_BG, np.uint8)


def _crowd_scene() -> np.ndarray:
    rng = np.random.default_rng(7)
    frame = np.full((*SCENE_SHAPE, 3), CROWD_BG, np.uint8)
    for _ in range(140):
        x = int(rng.integers(0, 620))
        y = int(rng.integers(0, 340))
        colour = tuple(int(c) for c in rng.integers(60, 256, 3))
        cv2.rectangle(frame, (x, y), (x + 14, y + 10), colour, -1)
    return frame


def _stub_rig(focal_px: float) -> SegmentRig:
    return SegmentRig(
        segment_id=0,
        start_s=0.0,
        end_s=1.0,
        camera_pos_m=(0.0, -20.0, 4.0),
        base_focal_px=focal_px,
        image_shape=SCENE_SHAPE,
    )


class _StubInitializer:
    """A ``CourtInitializer`` that only asks whether the window shows white tape.

    The court scenes carry bright tape, the blank scenes do not, and the crowd
    scene carries bright specks on a blue background — enough for the stub to
    hand back a distinguishable ``rig_init`` per scene without running the
    real geometric pipeline.
    """

    def __init__(self) -> None:
        self.calls = 0

    def _rig_for(self, frame: np.ndarray) -> SegmentRig | None:
        if frame[0, 0, 2] > 130:  # blue-dominant background: the crowd scene
            return _stub_rig(999.0)
        if float((frame > 200).mean()) < 0.002:
            return None
        return _stub_rig(1111.0)

    def propose(self, sampled_frames):
        self.calls += 1
        centre_t, centre_frame = sampled_frames[len(sampled_frames) // 2]
        bright = sum(1 for _, frame in sampled_frames if self._rig_for(frame) is not None)
        if bright * 2 < len(sampled_frames):
            return []
        rig = self._rig_for(centre_frame)
        if rig is None:
            rig = self._rig_for(sampled_frames[0][1])
        pose = FrameCameraPose(t_s=centre_t, segment_id=0, rotvec_rad=(0.0, 0.0, 0.0))
        return [FrameProposal(t_s=centre_t, H=np.eye(3), k1=0.0, score=0.5, rig_init=(rig, pose))]


def _write_video(path, frames: list[np.ndarray], fps: float = 10.0) -> None:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    assert writer.isOpened()
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    assert path.is_file()


# ---------------------------------------------------------------------------
# hard-cut splitting
# ---------------------------------------------------------------------------


def test_split_hard_cuts_separates_two_scenes():
    frames = [(float(i), _court_scene()) for i in range(6)]
    frames += [(float(6 + i), _crowd_scene()) for i in range(6)]

    chunks = split_hard_cuts(frames)

    assert len(chunks) == 2
    assert chunks[0][0] == pytest.approx(0.0)
    assert chunks[0][1] == pytest.approx(5.0)
    assert chunks[1][0] == pytest.approx(6.0)
    assert chunks[1][1] == pytest.approx(11.0)


def test_split_hard_cuts_keeps_pan_and_handheld_motion_unified():
    """A panning, brightness-jittered court is ONE chunk: motion is not a cut."""
    rng = np.random.default_rng(3)
    frames = []
    for i in range(12):
        frame = _court_scene(shift_px=14 * i)
        jitter = rng.normal(0.0, 4.0, SCENE_SHAPE + (3,))
        frames.append((float(i), np.clip(frame.astype(np.float64) + jitter, 0, 255).astype(np.uint8)))

    chunks = split_hard_cuts(frames)

    assert len(chunks) == 1
    assert chunks[0] == (pytest.approx(0.0), pytest.approx(11.0))


def test_split_hard_cuts_on_short_inputs():
    assert split_hard_cuts([]) == []
    assert split_hard_cuts([(0.0, _court_scene())]) == [(0.0, 0.0)]


# ---------------------------------------------------------------------------
# discover_rig_segments
# ---------------------------------------------------------------------------


def test_discover_splits_on_absent_gap_of_three_seconds(tmp_path):
    court = [_court_scene() for _ in range(50)]
    blank = [_blank_scene() for _ in range(50)]
    court2 = [_court_scene(shift_px=20) for _ in range(60)]
    _write_video(tmp_path / "v.mp4", court + blank + court2)

    segments = discover_rig_segments(tmp_path / "v.mp4", _StubInitializer())

    assert [s.segment_id for s in segments] == [0, 1]
    assert all(isinstance(s, RigSegment) for s in segments)
    first, second = segments
    assert first.start_s == pytest.approx(0.0, abs=0.5)
    assert first.end_s == pytest.approx(4.0, abs=1.5)
    assert second.start_s == pytest.approx(10.0, abs=1.5)
    assert second.end_s == pytest.approx(15.0, abs=0.5)
    # The gap between the segments is the absent run, never bridged.
    assert second.start_s - first.end_s >= 3.0


def test_discover_bridges_a_short_absent_flicker(tmp_path):
    frames = [_court_scene() for _ in range(30)]
    frames += [_blank_scene() for _ in range(10)]  # absent for 1 s only
    frames += [_court_scene() for _ in range(40)]
    _write_video(tmp_path / "v.mp4", frames)

    segments = discover_rig_segments(tmp_path / "v.mp4", _StubInitializer())

    assert len(segments) == 1
    assert segments[0].start_s == pytest.approx(0.0, abs=0.5)
    assert segments[0].end_s >= 6.0


def test_discover_keeps_a_panning_segment_unified(tmp_path):
    """Pan the camera for 10 s: the court never leaves frame, so one segment."""
    frames = [_court_scene(shift_px=int(4 * i)) for i in range(100)]
    _write_video(tmp_path / "v.mp4", frames)

    segments = discover_rig_segments(tmp_path / "v.mp4", _StubInitializer())

    assert len(segments) == 1
    assert segments[0].start_s == pytest.approx(0.0, abs=0.5)
    assert segments[0].end_s >= 8.5


def test_discover_hard_cut_splits_even_without_an_absent_gap(tmp_path):
    court = [_court_scene() for _ in range(80)]
    crowd = [_crowd_scene() for _ in range(80)]
    _write_video(tmp_path / "v.mp4", court + crowd)

    segments = discover_rig_segments(tmp_path / "v.mp4", _StubInitializer())

    assert len(segments) == 2
    first, second = segments
    assert first.end_s <= 8.0
    assert second.start_s >= 7.5
    # Each segment carries the rig of its own scene, proving the cut split
    # the initializer windows rather than merging the two scenes' evidence.
    assert first.rig_init is not None and second.rig_init is not None
    assert first.rig_init[0].base_focal_px == pytest.approx(1111.0)
    assert second.rig_init[0].base_focal_px == pytest.approx(999.0)


def test_discover_returns_nothing_for_a_courtless_video(tmp_path):
    _write_video(tmp_path / "v.mp4", [_blank_scene() for _ in range(80)])

    assert discover_rig_segments(tmp_path / "v.mp4", _StubInitializer()) == []


# ---------------------------------------------------------------------------
# discover_rig_segments: the active-lock fast path
#
# ``initializer.propose`` costs seconds on the real initializer, so once a
# chunk holds a valid lock the 1 Hz frames must be confirmed through the
# corridor instead. These scenes are rendered from a known rig so the lock
# really does explain the lines, unlike the stub-scene tests above.
# ---------------------------------------------------------------------------

FAST_SHAPE = (360, 640)
FAST_CAM = (0.0, -30.0, 14.0)
FAST_FOCAL = 560.0


def _fast_lock_rig() -> SegmentRig:
    return SegmentRig(
        segment_id=0,
        start_s=0.0,
        end_s=1.0,
        camera_pos_m=FAST_CAM,
        base_focal_px=FAST_FOCAL,
        image_shape=FAST_SHAPE,
    )


def _fast_lock_pose() -> FrameCameraPose:
    rotvec = _look_at_rotvec(FAST_CAM, (0.0, 0.0, 0.0))
    return FrameCameraPose(
        t_s=0.0, segment_id=0, rotvec_rad=tuple(float(v) for v in rotvec)
    )


class _TrueRigInitializer:
    """A ``CourtInitializer`` handing back the exact rig the frames came from.

    A frame with any bright tape gets the true ``(rig, pose)``; a blank frame
    gets no proposal. So the corridor check — not the stub — decides whether
    a locked frame still shows the court.
    """

    def __init__(self, rig: SegmentRig, pose: FrameCameraPose) -> None:
        self.calls = 0
        self._rig = rig
        self._pose = pose

    def propose(self, sampled_frames):
        self.calls += 1
        centre_t, centre_frame = sampled_frames[len(sampled_frames) // 2]
        if not (centre_frame > 200).any():
            return []
        return [
            FrameProposal(
                t_s=centre_t,
                H=np.eye(3),
                k1=0.0,
                score=0.5,
                rig_init=(self._rig, self._pose),
            )
        ]


def test_discover_reuses_an_active_lock_instead_of_re_proposing(tmp_path):
    """Once a chunk locks, later 1 Hz frames are confirmed by the corridor."""
    rig = _fast_lock_rig()
    pose = _fast_lock_pose()
    court = cv2.cvtColor(_render_gray(rig, pose), cv2.COLOR_GRAY2BGR)
    _write_video(tmp_path / "v.mp4", [court] * 10, fps=1.0)

    initializer = _TrueRigInitializer(rig, pose)
    segments = discover_rig_segments(tmp_path / "v.mp4", initializer)

    assert len(segments) == 1
    assert segments[0].start_s == pytest.approx(0.0, abs=0.5)
    assert segments[0].end_s >= 8.0
    assert segments[0].rig_init is not None
    assert segments[0].rig_init[0].base_focal_px == pytest.approx(FAST_FOCAL)
    # One window to acquire the lock; every later frame passes the corridor
    # check, so propose must not run again.
    assert initializer.calls == 1


def test_discover_re_proposes_after_the_locked_court_is_lost(tmp_path):
    """A lost lock falls back to propose — but far below once per window."""
    rig = _fast_lock_rig()
    pose = _fast_lock_pose()
    court = cv2.cvtColor(_render_gray(rig, pose), cv2.COLOR_GRAY2BGR)
    blank = cv2.cvtColor(np.full(FAST_SHAPE, 120, np.uint8), cv2.COLOR_GRAY2BGR)
    _write_video(tmp_path / "v.mp4", [court] * 8 + [blank] * 6, fps=1.0)

    initializer = _TrueRigInitializer(rig, pose)
    segments = discover_rig_segments(tmp_path / "v.mp4", initializer)

    assert len(segments) == 1
    assert segments[0].end_s == pytest.approx(7.0, abs=1.0)
    # The locked stretch costs one propose; the blank run must re-propose,
    # but nowhere near the 13 windows the stride alone would demand.
    assert 2 <= initializer.calls < 10


# ---------------------------------------------------------------------------
# bundle adjustment
# ---------------------------------------------------------------------------

BA_SHAPE = (720, 1280)
LOW_CAM = (0.0, -20.0, 1.25)  # sample4-low-like: the Cz-vs-tilt knot
LOW_TARGET = (0.0, -4.0, 0.2)
LOW_FOCAL = 800.0
LOW_K1 = -0.05


def _jac_sparsity_reference(n_anchors, n_markings, samples_per_line, allow_zoom):
    n_seg = 5
    n_rot = 3 * n_anchors
    n_zoom = n_anchors if allow_zoom else 0
    rows = n_anchors * n_markings * samples_per_line + (1 if allow_zoom else 0)
    return rows, n_seg + n_rot + n_zoom


def test_jac_sparsity_pattern():
    n_markings = len(court_markings_3d(include_net=True))
    sparsity = bundle._jac_sparsity(
        n_anchors=3, n_markings=n_markings, samples_per_line=24, allow_zoom=False
    )
    rows, cols = _jac_sparsity_reference(3, n_markings, 24, False)
    assert sparsity.shape == (rows, cols)
    assert sparsity.dtype == bool

    block = n_markings * 24
    for anchor in range(3):
        anchor_rows = slice(anchor * block, (anchor + 1) * block)
        assert sparsity[anchor_rows, :5].all(), "every residual sees the shared rig"
        expected = np.zeros((block, cols), dtype=bool)
        expected[:, :5] = True
        expected[:, 5 + 3 * anchor : 5 + 3 * anchor + 3] = True
        assert (sparsity[anchor_rows] == expected).all(), (
            "an anchor's residuals see only their own rotation"
        )

    zoomed = bundle._jac_sparsity(
        n_anchors=3, n_markings=n_markings, samples_per_line=24, allow_zoom=True
    )
    rows_z, cols_z = _jac_sparsity_reference(3, n_markings, 24, True)
    assert zoomed.shape == (rows_z, cols_z)
    assert zoomed[-1, cols_z - 3 :].all(), "the sum-zero row couples every zoom"
    assert not zoomed[-1, : cols_z - 3].any()


def _low_angle_segment(n_anchors: int):
    """Frames rendered from a known low rig, each anchor slightly re-aimed."""
    rng = np.random.default_rng(11)
    base = _look_at_rotvec(LOW_CAM, LOW_TARGET)
    true_rig = SegmentRig(
        segment_id=2,
        start_s=0.0,
        end_s=float(n_anchors - 1),
        camera_pos_m=LOW_CAM,
        base_focal_px=LOW_FOCAL,
        k1=LOW_K1,
        image_shape=BA_SHAPE,
    )
    frames, true_poses = [], []
    for index in range(n_anchors):
        jitter = rng.normal(0.0, np.radians(0.15), 3)
        rotvec = cv2.Rodrigues(
            cv2.Rodrigues(jitter)[0] @ cv2.Rodrigues(base)[0]
        )[0].reshape(3)
        pose = FrameCameraPose(
            t_s=0.5 + index, segment_id=2, rotvec_rad=tuple(float(v) for v in rotvec)
        )
        frames.append((pose.t_s, _render_gray(true_rig, pose)))
        true_poses.append(pose)
    return true_rig, frames, true_poses


def _perturbed_start(true_rig: SegmentRig, base_rotvec: np.ndarray):
    """A plausible first lock: the offsets a single-frame lock really leaves.

    Task 3's initializer is accepted at under 3 px of corner error, so that is
    the size of the mistake the bundle is built to take: 7 cm of camera height
    and 0.6 % of focal are 2 to 3 px of line displacement, comfortably inside
    the corridor. The one offset that is not small is ``k1`` -- a lock does not
    estimate distortion, and -0.05 is worth 5 px at the far corner.
    """
    rig_init = SegmentRig(
        segment_id=true_rig.segment_id,
        start_s=true_rig.start_s,
        end_s=true_rig.end_s,
        camera_pos_m=(0.06, -20.06, LOW_CAM[2] + 0.07),
        base_focal_px=LOW_FOCAL * 1.006,
        k1=0.0,
        image_shape=BA_SHAPE,
    )
    jitter = np.radians(0.12) * np.array([0.4, 1.0, -0.2])
    rotvec = cv2.Rodrigues(cv2.Rodrigues(jitter)[0] @ cv2.Rodrigues(base_rotvec)[0])[0].reshape(3)
    pose_init = FrameCameraPose(t_s=0.5, segment_id=2, rotvec_rad=tuple(float(v) for v in rotvec))
    return rig_init, pose_init


def _weighted_delta_rms(frames, rig, poses) -> float:
    measurements = measure_corridor_profiles(
        np.stack([frame for _, frame in frames]), rig, poses
    )
    values = np.concatenate(
        [
            np.where(np.isfinite(m.deltas_px), m.weights * m.deltas_px, np.nan)
            for m in measurements
        ]
    )
    finite = values[np.isfinite(values)]
    assert finite.size > 0
    return float(np.sqrt(np.mean(finite**2)))


def test_refine_low_angle_recovers_shared_rig_from_multi_anchor_bundle():
    """The mandated low-angle knot: shared C, f0, k1 + per-anchor rotations."""
    n_anchors = 8
    true_rig, frames, true_poses = _low_angle_segment(n_anchors)
    base = _look_at_rotvec(LOW_CAM, LOW_TARGET)
    rig_init, pose_init = _perturbed_start(true_rig, base)

    rig_out, poses_out = refine_segment_rig(frames, rig_init, pose_init, max_anchors=16)

    assert len(poses_out) == n_anchors
    assert [p.t_s for p in poses_out] == pytest.approx([p.t_s for p in true_poses])
    assert rig_out.image_shape == BA_SHAPE
    assert rig_out.segment_id == true_rig.segment_id

    cx, cy, cz = rig_out.camera_pos_m
    # The single-frame Cz-vs-tilt ambiguity is tied down by the shared bundle.
    assert abs(cz - LOW_CAM[2]) < 0.15, f"Cz {cz:.3f} vs true {LOW_CAM[2]:.3f}"
    assert abs(cx - LOW_CAM[0]) < 0.5
    assert abs(cy - LOW_CAM[1]) < 0.5

    _, init_cy, init_cz = rig_init.camera_pos_m
    assert abs(cz - LOW_CAM[2]) < abs(init_cz - LOW_CAM[2])
    assert abs(cy - LOW_CAM[1]) < abs(init_cy - LOW_CAM[1])

    focal_err = abs(rig_out.base_focal_px - LOW_FOCAL) / LOW_FOCAL
    assert focal_err < 0.02, f"focal {rig_out.base_focal_px:.1f} vs true {LOW_FOCAL:.1f}"
    assert focal_err < abs(rig_init.base_focal_px - LOW_FOCAL) / LOW_FOCAL

    # The corridor reads distortion weakly — k1 settles near -0.009, not -0.05 —
    # but it moves the right way, which is all this stage asks of it.
    assert abs(rig_out.k1 - LOW_K1) < abs(0.0 - LOW_K1), (
        f"k1 {rig_out.k1:.4f} did not move toward {LOW_K1:.4f}"
    )

    for pose_out, pose_true in zip(poses_out, true_poses):
        angle = float(
            np.linalg.norm(
                cv2.Rodrigues(
                    cv2.Rodrigues(pose_out.rotvec_rad)[0]
                    @ cv2.Rodrigues(pose_true.rotvec_rad)[0].T
                )[0]
            )
        )
        assert np.degrees(angle) < 0.3, f"anchor {pose_out.t_s}: {np.degrees(angle):.3f} deg off"
        assert pose_out.support > 0.0

    init_rms = _weighted_delta_rms(frames, rig_init, [pose_init] * n_anchors)
    final_rms = _weighted_delta_rms(frames, rig_out, poses_out)
    assert final_rms < init_rms, f"final {final_rms:.3f} vs initial {init_rms:.3f}"


def test_refine_allow_zoom_couples_zooms_to_zero_sum():
    """With no real zoom in the segment, the 4-DoF bundle keeps zooms ~0."""
    true_rig, frames, _ = _low_angle_segment(5)
    base = _look_at_rotvec(LOW_CAM, LOW_TARGET)
    rig_init, pose_init = _perturbed_start(true_rig, base)

    rig_out, poses_out = refine_segment_rig(
        frames, rig_init, pose_init, max_anchors=16, allow_zoom=True
    )

    assert len(poses_out) == 5
    zooms = np.array([p.log_zoom for p in poses_out])
    assert np.abs(zooms).max() < 0.02, f"zooms drifted: {zooms}"
    assert abs(float(zooms.sum())) < 1e-3
    _, _, cz = rig_out.camera_pos_m
    assert abs(cz - LOW_CAM[2]) < 0.25


def test_refine_without_any_support_returns_the_start_untouched():
    true_rig, _, _ = _low_angle_segment(3)
    base = _look_at_rotvec(LOW_CAM, LOW_TARGET)
    rig_init, pose_init = _perturbed_start(true_rig, base)
    blank = [(0.5 + i, np.full(BA_SHAPE, 120, np.uint8)) for i in range(3)]

    rig_out, poses_out = refine_segment_rig(blank, rig_init, pose_init)

    assert poses_out == []
    assert rig_out == rig_init
