"""Tests for the pluggable first-lock court initializers (S1 v2, Task 3).

The mandated scenarios from the plan are covered here:

* a synthetic frame with two extra sidelines of a neighbouring court drawn
  beside the main one, a frame seen from a camera turned ~18 deg off the
  court axis, and an ultra-low ``Cz = 1.25 m`` frame (``sample4-low``-like,
  with the net's white tape in view): ``GeometricCourtInitializerV2`` must
  lock the initial 3D rig on all three with a corner error below 3.0 px;
* a negative frame holding nothing but the horizontal stripes of bleacher
  rows must yield zero proposals — the physical decomposition gate and the
  corridor support leave no candidate standing;
* a synthetic frame painted with only the four outer lines must still be
  solved through the fallback candidate path (``fit_court`` alone rejects
  such a frame because its interior-line evidence gate has nothing to
  confirm).

Frames are rendered analytically from a known ``(rig, pose)`` exactly like
``test_ridge.py`` does, so the ground-truth corner pixels are the projected
court corners themselves.
"""

import itertools

import cv2
import numpy as np
import pytest

from tennis_analytics.court import initializers
from tennis_analytics.court.calibration import court_coverage
from tennis_analytics.court.geometry import (
    COURT_CORNERS_M,
    HALF_LENGTH_M,
    court_keypoints_3d,
    court_markings_3d,
)
from tennis_analytics.court.homography import court_to_image
from tennis_analytics.court.initializers import (
    YOLO_GROUND_POINTS,
    YOLO_KEYPOINT_NAMES,
    CourtInitializer,
    FrameProposal,
    GeometricCourtInitializerV2,
    YoloKeypointCourtInitializer,
    build_initializer,
)
from tennis_analytics.court.lines import InfiniteLine
from tennis_analytics.court.rig import (
    FrameCameraPose,
    SegmentRig,
    pose_to_ground_homography,
    project_points_3d,
)

IMAGE_SHAPE = (720, 1280)


def _look_at_rotvec(cam_pos_m, target_m):
    """Rodrigues vector of a world->camera rotation whose ``+z_c`` aims at the target.

    ``cv2.Rodrigues`` is used on purpose: the fixtures must not be built with
    the conversions the modules under test provide.
    """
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


def _rig(camera_pos_m, focal_px: float) -> SegmentRig:
    return SegmentRig(
        segment_id=1,
        start_s=0.0,
        end_s=8.0,
        camera_pos_m=tuple(float(v) for v in camera_pos_m),
        base_focal_px=focal_px,
        k1=0.0,
        image_shape=IMAGE_SHAPE,
    )


def _pose(rotvec, t_s: float = 0.0) -> FrameCameraPose:
    return FrameCameraPose(t_s=t_s, segment_id=1, rotvec_rad=tuple(float(v) for v in rotvec))


# The three mandated viewpoints.
STRAIGHT_CAM = ((0.0, -24.0, 6.0), (0.0, 1.0, 0.0), 1000.0)
OBLIQUE_CAM = ((7.0, -22.5, 5.5), (0.0, -1.0, 0.0), 1000.0)  # ~18 deg yaw off the axis
LOW_CAM = ((0.0, -20.0, 1.25), (0.0, -4.0, 0.2), 800.0)  # sample4-low-like
# The real sample4 geometry scaled to the test frame: 1.6 m high, 20.4 m
# behind the near baseline, far edge a quarter of the near edge's width. The
# sidelines run so flat across the frame that no vanishing-family split ever
# pairs them.
LOW_SHALLOW_CAM = ((0.0, -20.4, 1.6), (0.0, -6.0, 0.0), 889.0)


def _setup(view):
    camera, target, focal = view
    rig = _rig(camera, focal)
    pose = _pose(_look_at_rotvec(camera, target))
    return rig, pose


def _point_segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab)
    t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0) if denom > 0.0 else np.zeros(len(points))
    return np.linalg.norm(points - (a + t[:, np.newaxis] * ab), axis=1)


def _apparent_width_px(rig, pose, p0: np.ndarray, p1: np.ndarray, width_m: float) -> float:
    direction = p1 - p0
    direction = direction / np.linalg.norm(direction)
    if p0[2] > 0.0:
        across = np.array([0.0, 0.0, 1.0])
    else:
        across = np.array([-direction[1], direction[0], 0.0])
    mid = (p0 + p1) / 2.0
    plus, _ = project_points_3d(mid + 0.5 * width_m * across, rig, pose)
    minus, _ = project_points_3d(mid - 0.5 * width_m * across, rig, pose)
    return float(np.clip(np.linalg.norm(plus[0] - minus[0]), 1.2, 14.0))


def _render_frame(rig, pose, *, names=None, extras=()) -> np.ndarray:
    """BGR grey-green court with the named markings drawn at their true place.

    ``names=None`` draws every marking; ``extras`` adds further 3D segments
    (the neighbouring court's sidelines) as plain 5 cm white lines.
    """
    height, width = IMAGE_SHAPE
    grid_v, grid_u = np.mgrid[0:height, 0:width]
    pixels = np.column_stack([grid_u.ravel(), grid_v.ravel()]).astype(float)
    image = np.full(height * width, 120.0)
    segments = []
    for marking in court_markings_3d():
        if names is not None and marking.name not in names:
            continue
        segments.append(
            (np.asarray(marking.p0, float), np.asarray(marking.p1, float), marking.width_m)
        )
    for p0, p1 in extras:
        segments.append((np.asarray(p0, float), np.asarray(p1, float), 0.05))
    for p0, p1, width_m in segments:
        ends, _ = project_points_3d(np.array([p0, p1]), rig, pose)
        if not np.isfinite(ends).all():
            continue
        line_width = _apparent_width_px(rig, pose, p0, p1, width_m)
        distance = _point_segment_distance(pixels, ends[0], ends[1])
        ramp = np.clip(line_width / 2.0 + 0.5 - distance, 0.0, 1.0)
        np.maximum(image, 120.0 + ramp * (235.0 - 120.0), out=image)
    gray = image.reshape(height, width).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _corner_error_px(proposal: FrameProposal, rig_true, pose_true) -> float:
    """Max distance between true and proposed projections of the four corners."""
    corners = np.array([[x, y, 0.0] for x, y in COURT_CORNERS_M])
    truth, _ = project_points_3d(corners, rig_true, pose_true)
    assert proposal.rig_init is not None
    rig2, pose2 = proposal.rig_init
    got, _ = project_points_3d(corners, rig2, pose2)
    assert np.isfinite(got).all()
    return float(np.max(np.linalg.norm(got - truth, axis=1)))


def _best_proposal(frame: np.ndarray, t_s: float = 0.0) -> FrameProposal:
    initializer = GeometricCourtInitializerV2()
    proposals = initializer.propose([(t_s, frame)])
    assert proposals, "the initializer found no proposal for a full synthetic court"
    assert all(isinstance(p, FrameProposal) for p in proposals)
    scores = [p.score for p in proposals]
    assert scores == sorted(scores, reverse=True), "proposals must come back best first"
    return proposals[0]


# ---------------------------------------------------------------------------
# common data structures
# ---------------------------------------------------------------------------


def test_frame_proposal_carries_homography_score_and_optional_rig() -> None:
    proposal = FrameProposal(t_s=1.5, H=np.eye(3), k1=-0.05, score=0.75)
    assert proposal.t_s == 1.5
    assert proposal.k1 == -0.05
    assert proposal.score == 0.75
    assert proposal.rig_init is None
    assert isinstance(CourtInitializer, type)


def test_geometric_initializer_satisfies_the_protocol() -> None:
    assert isinstance(GeometricCourtInitializerV2(), CourtInitializer)
    assert isinstance(YoloKeypointCourtInitializer(), CourtInitializer)


# ---------------------------------------------------------------------------
# Step A: motion-compensated median
# ---------------------------------------------------------------------------


def test_build_clean_court_image_passes_a_single_frame_through() -> None:
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    frame[100:110, 40:200] = 230
    clean = initializers._build_clean_court_image([frame])
    assert clean.shape == frame.shape
    assert np.array_equal(clean, frame)


def test_build_clean_court_image_removes_moving_players() -> None:
    """Three frames with a white blob at different places: the median erases it."""
    rig, pose = _setup(STRAIGHT_CAM)
    base = _render_frame(rig, pose)
    blobs = [(60, 600), (1050, 620), (40, 40)]
    frames = []
    for index, (u0, v0) in enumerate(blobs):
        frame = base.copy()
        cv2.rectangle(frame, (u0, v0), (u0 + 90, v0 + 90), (245, 245, 245), -1)
        frames.append(frame)

    clean = initializers._build_clean_court_image(frames)

    assert clean.shape == base.shape
    for u0, v0 in blobs:
        interior = (slice(v0 + 15, v0 + 75), slice(u0 + 15, u0 + 75))
        assert np.max(np.abs(clean[interior].astype(int) - base[interior].astype(int))) <= 8, (
            f"blob at {(u0, v0)} survived the median"
        )
    # The court itself must still be there: the near baseline keeps white pixels.
    assert clean[580:596, 400:900].max() >= 200


def test_build_clean_court_image_drops_misaligned_warps(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wrong affine must not bury the court lines under the median.

    On ``sample2-wide-2160p60`` ORB matched the terrace rows instead of the
    court and returned a slightly rotated affine for four of seven frames.
    The per-pixel median then wiped the left doubles sideline out of the
    clean image, so the true court never entered the candidate pool. A
    warped frame that no longer carries the centre frame's ridge pixels is
    therefore dropped before the median.
    """
    rig, pose = _setup(STRAIGHT_CAM)
    base = _render_frame(rig, pose)
    frames = []
    for index in range(5):
        frame = base.copy()
        u0 = 60 + 200 * index
        cv2.rectangle(frame, (u0, 600), (u0 + 90, 690), (10, 10, 10), -1)
        frames.append(frame)

    # Every non-centre frame is "aligned" 14 px off in v: the horizontal
    # lines land on dark court in four of the five frames.
    shifted = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 14.0]])
    monkeypatch.setattr(initializers, "_alignment_affine", lambda a, b: shifted)

    clean = initializers._build_clean_court_image(frames)

    assert clean[580:596, 400:900].max() >= 200, (
        "misaligned warps erased the near baseline"
    )


def test_build_clean_court_image_keeps_aligned_warps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verification must not throw away frames that really do line up."""
    rig, pose = _setup(STRAIGHT_CAM)
    base = _render_frame(rig, pose)
    blobs = [(60, 600), (1050, 620), (40, 40)]
    frames = []
    for u0, v0 in blobs:
        frame = base.copy()
        cv2.rectangle(frame, (u0, v0), (u0 + 90, v0 + 90), (245, 245, 245), -1)
        frames.append(frame)

    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    monkeypatch.setattr(initializers, "_alignment_affine", lambda a, b: identity)

    clean = initializers._build_clean_court_image(frames)

    for u0, v0 in blobs:
        interior = (slice(v0 + 15, v0 + 75), slice(u0 + 15, u0 + 75))
        assert np.max(np.abs(clean[interior].astype(int) - base[interior].astype(int))) <= 8, (
            f"aligned warp was dropped and its blob at {(u0, v0)} survived the median"
        )


# ---------------------------------------------------------------------------
# mandated lock cases
# ---------------------------------------------------------------------------


def test_locks_main_court_when_a_neighbouring_court_shares_the_frame() -> None:
    """The mandated adjacent-court case: two extra sidelines must not fool it."""
    rig, pose = _setup(STRAIGHT_CAM)
    extras = [
        ((7.5, -HALF_LENGTH_M, 0.0), (7.5, HALF_LENGTH_M, 0.0)),
        ((9.5, -HALF_LENGTH_M, 0.0), (9.5, HALF_LENGTH_M, 0.0)),
    ]
    frame = _render_frame(rig, pose, extras=extras)

    proposal = _best_proposal(frame)

    error = _corner_error_px(proposal, rig, pose)
    assert error < 3.0, f"corner error {error:.2f} px with neighbouring sidelines"


def test_locks_court_from_an_oblique_camera_turned_18_degrees() -> None:
    """The mandated oblique case: ~18 deg yaw off the court axis."""
    rig, pose = _setup(OBLIQUE_CAM)
    yaw_deg = abs(np.degrees(np.arctan2(7.0, 21.5)))
    assert 17.0 <= yaw_deg <= 19.0

    frame = _render_frame(rig, pose)
    proposal = _best_proposal(frame)

    error = _corner_error_px(proposal, rig, pose)
    assert error < 3.0, f"corner error {error:.2f} px at {yaw_deg:.1f} deg yaw"


def test_locks_low_angle_court_with_the_net_band() -> None:
    """The mandated ``sample4-low`` case: Cz = 1.25 m with the net tape in view."""
    rig, pose = _setup(LOW_CAM)
    assert rig.camera_pos_m[2] == pytest.approx(1.25)

    frame = _render_frame(rig, pose)
    proposal = _best_proposal(frame)

    error = _corner_error_px(proposal, rig, pose)
    assert error < 3.0, f"corner error {error:.2f} px at Cz = 1.25 m"


def test_locks_court_with_only_the_four_outer_lines() -> None:
    """The mandated fallback case: a bare outer rectangle must still be solved."""
    rig, pose = _setup(STRAIGHT_CAM)
    names = {"baseline_near", "baseline_far", "sideline_left", "sideline_right"}
    frame = _render_frame(rig, pose, names=names)

    proposal = _best_proposal(frame)

    error = _corner_error_px(proposal, rig, pose)
    assert error < 3.0, f"corner error {error:.2f} px with only four lines"


def test_locks_low_camera_whose_sidelines_run_shallow() -> None:
    """The real sample4 geometry: the sideline pair joins no vanishing family.

    At 1.6 m the sidelines cross the frame almost flat, so the family splits
    never offer the two sidelines together and the combinatorics cannot build
    the court. Only the outer-rectangle reading of the four boundary lines
    can, and the mirrored reading of that rectangle must not win.
    """
    rig, pose = _setup(LOW_SHALLOW_CAM)
    frame = _render_frame(rig, pose)

    proposal = _best_proposal(frame)

    error = _corner_error_px(proposal, rig, pose)
    assert error < 3.0, f"corner error {error:.2f} px on the shallow-sideline low frame"


def test_line_agreement_rewards_the_true_court_over_a_foreign_reading() -> None:
    """Heavy-line agreement separates a real lock from a ridge-hopping pose."""
    rig, pose = _setup(STRAIGHT_CAM)
    frame = _render_frame(rig, pose)
    gray = initializers._to_gray(frame)
    _, pool = initializers._candidate_homographies(frame, gray)
    assert pool, "the ridge pool must carry the rendered court's lines"

    own = initializers._line_agreement(rig, pose, pool, gray.shape)
    foreign_rig, foreign_pose = _setup(LOW_CAM)
    foreign = initializers._line_agreement(foreign_rig, foreign_pose, pool, gray.shape)

    assert own > 0.8, f"the true court only agreed with {own:.2f} of its heavy lines"
    assert foreign < 0.5, f"a foreign camera pose still agreed with {foreign:.2f}"


def test_locks_from_several_frames_with_players_walking_the_court() -> None:
    """The clean-image median feeds the pipeline: moving blobs must not stop it."""
    rig, pose = _setup(LOW_CAM)
    base = _render_frame(rig, pose)
    frames = []
    for index, (u0, v0) in enumerate([(300, 300), (600, 330), (900, 280)]):
        frame = base.copy()
        cv2.rectangle(frame, (u0, v0), (u0 + 70, v0 + 110), (245, 245, 245), -1)
        frames.append((float(index), frame))

    initializer = GeometricCourtInitializerV2()
    proposals = initializer.propose(frames)

    assert proposals, "moving players erased the court lock"
    error = _corner_error_px(proposals[0], rig, pose)
    assert error < 3.0, f"corner error {error:.2f} px with moving blobs"


def test_proposal_rig_init_agrees_with_its_homography() -> None:
    """The decomposed rig must reproduce the proposal's own ground homography."""
    rig, pose = _setup(STRAIGHT_CAM)
    frame = _render_frame(rig, pose)
    proposal = _best_proposal(frame)

    rig2, pose2 = proposal.rig_init
    H_rig = pose_to_ground_homography(rig2, pose2)
    corners = COURT_CORNERS_M
    via_proposal = court_to_image(proposal.H, corners, k1=proposal.k1, image_shape=IMAGE_SHAPE)
    via_rig = court_to_image(H_rig, corners, k1=rig2.k1, image_shape=IMAGE_SHAPE)
    assert np.max(np.linalg.norm(via_proposal - via_rig, axis=1)) < 1.0


# ---------------------------------------------------------------------------
# mandated negative case
# ---------------------------------------------------------------------------


def _bleachers_frame() -> np.ndarray:
    """Nothing but bright horizontal stripes: the rows of an empty terrace."""
    height, width = IMAGE_SHAPE
    frame = np.full((height, width, 3), (70, 70, 70), dtype=np.uint8)
    for row in range(14):
        v = 60 + row * 28
        cv2.rectangle(frame, (0, v), (width - 1, v + 2), (230, 230, 230), -1)
    return frame


def test_stripped_bleachers_yield_no_proposals() -> None:
    """The mandated negative: horizontal stripes alone must produce zero hits."""
    frame = _bleachers_frame()
    initializer = GeometricCourtInitializerV2()

    proposals = initializer.propose([(0.0, frame)])

    assert proposals == []


def test_blank_frame_yields_no_proposals() -> None:
    frame = np.full((IMAGE_SHAPE[0], IMAGE_SHAPE[1], 3), 100, dtype=np.uint8)
    assert GeometricCourtInitializerV2().propose([(0.0, frame)]) == []


# ---------------------------------------------------------------------------
# far-background phantom rejection (sample4-low)
# ---------------------------------------------------------------------------


def _draw_phantom_court(frame: np.ndarray, rig, pose, names=None) -> None:
    """Paint a second, distant court's markings into ``frame`` from its rig."""
    H = pose_to_ground_homography(rig, pose)
    for marking in court_markings_3d():
        if names is not None and marking.name not in names:
            continue
        pts = np.linspace(marking.p0, marking.p1, 40)[:, :2]
        img = court_to_image(H, pts, image_shape=IMAGE_SHAPE)
        if not np.isfinite(img).all():
            continue
        img = np.round(img).astype(np.int32)
        for a, b in itertools.pairwise(img):
            cv2.line(frame, tuple(a), tuple(b), (235, 235, 235), 2)


def test_tiny_far_background_phantom_is_rejected() -> None:
    """A miniature court in the far background must never become a proposal.

    On ``sample4-low`` the candidate pool carried phantom readings whose
    projected court covered only 0.002..0.019 of the frame: a distant
    practice court over the back fence feeds the same line combinatorics
    as the main one, and its crisp lines keep the corridor score high. A
    court that small is scenery, so the candidate gate must drop it, while
    the real low-angle court (cov ~0.09 on the shallow fixture) passes.
    """
    rig, pose = _setup(LOW_SHALLOW_CAM)
    frame = _render_frame(rig, pose)
    phantom_rig = _rig((0.0, -50.0, 2.2), 889.0)
    phantom_pose = _pose(_look_at_rotvec((0.0, -50.0, 2.2), (0.0, 0.0, -1.5)))
    _draw_phantom_court(frame, phantom_rig, phantom_pose)

    proposals = GeometricCourtInitializerV2().propose([(0.0, frame)])

    assert proposals, "the real low-angle court must still be offered"
    coverages = [court_coverage(p.H, IMAGE_SHAPE) for p in proposals]
    assert min(coverages) >= 0.05, (
        f"a reading whose court covers only {min(coverages):.3f} of the "
        "frame is background scenery, not a lockable court"
    )
    error = _corner_error_px(proposals[0], rig, pose)
    assert error < 3.0, f"corner error {error:.2f} px with a phantom in the background"


def test_wall_phantom_crammed_above_mid_frame_is_rejected() -> None:
    """A court-shaped reading on the building wall must never be a proposal.

    On ``sample4-low-1080p60`` the white concrete roof and wall behind the
    court fed the line combinatorics a phantom whose four projected corners
    were all crammed above mid-frame (mean corner v / height = 0.32), and it
    polluted the segment lock. Every real court — sample1 0.67, sample2 0.60,
    sample3 0.59, sample4 0.57 — keeps its corner mean between 0.42 and 0.85,
    so a reading that high in the frame is scenery, not a court. The fixture
    paints the outer quartet of a distant telephoto court (corner mean at
    v = 0.27 of the frame) on the white wall band above the real low-angle
    court: the phantom must not reach the proposal list, and the real court
    must still lock.
    """
    rig, pose = _setup(LOW_SHALLOW_CAM)
    frame = _render_frame(rig, pose)
    frame[0:280, :] = (150, 150, 150)  # the white concrete wall band
    phantom_rig = _rig((0.0, -45.0, 2.0), 4000.0)
    phantom_pose = _pose(_look_at_rotvec((0.0, -45.0, 2.0), (0.0, 0.0, -2.0)))
    boundary = {"baseline_near", "baseline_far", "sideline_left", "sideline_right"}
    _draw_phantom_court(frame, phantom_rig, phantom_pose, names=boundary)

    proposals = GeometricCourtInitializerV2().propose([(0.0, frame)])

    assert proposals, "the real low-angle court must still be offered"
    for proposal in proposals:
        pts = court_to_image(proposal.H, COURT_CORNERS_M, image_shape=IMAGE_SHAPE)
        mean_v = float(np.mean(pts[:, 1])) / IMAGE_SHAPE[0]
        assert 0.40 <= mean_v <= 0.88, (
            f"a reading whose corners average v={mean_v:.2f} of the frame is "
            "the wall behind the court, not a lockable court"
        )
    error = _corner_error_px(proposals[0], rig, pose)
    assert error < 3.0, f"corner error {error:.2f} px with a wall phantom in view"


def test_noisy_low_score_proposals_never_reach_the_tracker() -> None:
    """A reading that scores below 0.25 is noise, and noise must not lock.

    On ``sample4-low`` @6..12s a ground-edge sliver with a total score of
    0.16 became the segment lock: it found *some* white near enough of the
    markings to pass the binary corridor acceptance, but the reading as a
    whole was far too weak to trust. The clean synthetic frame below carries
    a junk candidate of its own — 365 px off every corner, and its corners
    sit well inside the vertical band, so the band gate alone cannot drop
    it. ``propose`` must filter the tail by score.
    """
    rig, pose = _setup(STRAIGHT_CAM)
    frame = _render_frame(rig, pose)

    proposals = GeometricCourtInitializerV2().propose([(0.0, frame)])

    assert proposals, "the real court must still be offered"
    weak = [round(p.score, 3) for p in proposals if p.score < 0.25]
    assert not weak, f"propose returned readings scoring {weak}: below 0.25 is noise"


# ---------------------------------------------------------------------------
# YOLO plugin and factory
# ---------------------------------------------------------------------------


def test_yolo_initializer_without_weights_proposes_nothing(tmp_path) -> None:
    initializer = YoloKeypointCourtInitializer(weights_path=tmp_path / "missing.pt")
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    assert initializer.propose([(0.0, frame)]) == []


def test_yolo_ground_points_exclude_elevated_net_corners() -> None:
    """``cv2.findHomography`` may only see the 14 ground intersections.

    The two net top corners stand ``NET_HEIGHT_M`` above the court plane, and
    a single elevated correspondence warps the whole ground homography — so
    the plugin's keypoint table must be exactly ``court_keypoints_3d``
    without the net, and every ground coordinate it hands the RANSAC must sit
    at ``z = 0``.
    """
    ground = court_keypoints_3d(include_net=False)
    assert len(ground) == 14
    assert YOLO_KEYPOINT_NAMES == tuple(k.name for k in ground)
    assert "net_top_left" not in YOLO_KEYPOINT_NAMES
    assert "net_top_right" not in YOLO_KEYPOINT_NAMES
    assert set(YOLO_GROUND_POINTS) == set(YOLO_KEYPOINT_NAMES)
    for keypoint in ground:
        assert keypoint.xyz_m[2] == pytest.approx(0.0)
        assert YOLO_GROUND_POINTS[keypoint.name] == pytest.approx(keypoint.xyz_m[:2])


def test_build_initializer_geometric_returns_the_v2_initializer() -> None:
    assert isinstance(build_initializer("geometric"), GeometricCourtInitializerV2)


def test_build_initializer_yolo_without_weights_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        build_initializer("yolo", weights_path=tmp_path / "missing.pt")


def test_build_initializer_auto_without_weights_falls_back_to_geometric(tmp_path) -> None:
    initializer = build_initializer("auto", weights_path=tmp_path / "missing.pt")
    assert isinstance(initializer, GeometricCourtInitializerV2)


def test_build_initializer_rejects_an_unknown_mode() -> None:
    with pytest.raises(ValueError):
        build_initializer("crystal-ball")


# ---------------------------------------------------------------------------
# regressions for the three real-video first-lock bugs (2026-11-25)
# ---------------------------------------------------------------------------


def test_ridge_mask_gets_the_colour_clean_image(monkeypatch) -> None:
    """A gray->BGR round trip neutralises the chroma gate of the ridge mask.

    ``_candidate_homographies`` must hand the clean *colour* image to
    ``white_ridge_mask``: after a gray round trip every pixel reads as
    neutral, so saturated banners and coloured surfaces pass as white
    lines and the line pool drowns in background edges.
    """
    rig, pose = _setup(STRAIGHT_CAM)
    gray = initializers._to_gray(_render_frame(rig, pose))
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    frame[:, :, 1] = np.clip(frame[:, :, 1].astype(int) + 30, 0, 255).astype(np.uint8)

    real = initializers.white_ridge_mask
    seen: list[np.ndarray] = []

    def spy(image):
        seen.append(np.asarray(image))
        return real(image)

    monkeypatch.setattr(initializers, "white_ridge_mask", spy)
    GeometricCourtInitializerV2().propose([(0.0, frame)])
    assert seen, "the initializer must build a ridge mask"
    lab = cv2.cvtColor(seen[0], cv2.COLOR_BGR2LAB)
    assert np.abs(lab[:, :, 1:3].astype(int) - 128).max() > 10, (
        "the mask must see the colour image, not a gray round trip"
    )


def test_line_pool_keeps_the_default_clustering_tolerance(monkeypatch) -> None:
    """A 12 deg angle tolerance merges the two sidelines into one cluster.

    The pool the solver sees must come from the validated default
    tolerances; widening them was what collapsed the line families on
    real frames.
    """
    rig, pose = _setup(STRAIGHT_CAM)
    frame = _render_frame(rig, pose)

    real = initializers.cluster_collinear
    seen: list[dict] = []

    def spy(segments, **kwargs):
        seen.append(kwargs)
        return real(segments, **kwargs)

    monkeypatch.setattr(initializers, "cluster_collinear", spy)
    assert GeometricCourtInitializerV2().propose([(0.0, frame)])
    assert seen, "the initializer must cluster segments into lines"
    for kwargs in seen:
        assert kwargs.get("angle_tol_deg", 3.0) <= 5.0


def _tinted_court_with_banner(rig, pose) -> np.ndarray:
    """A chroma-blue court surface with white tape and a bright banner band.

    The banner sits outside the court and its two long edges are the
    strongest ridges in the frame - the spectator-terrace situation that
    drowns the ridge-only line pool on real videos.
    """
    height, width = IMAGE_SHAPE
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (50, 70, 55)  # dark surround, low chroma
    corners, _ = project_points_3d(
        np.array([[x, y, 0.0] for x, y in COURT_CORNERS_M]), rig, pose
    )
    cv2.fillPoly(frame, [corners.astype(np.int32)], (170, 110, 50))  # blue court
    lines = _render_frame(rig, pose)
    tape = lines[:, :, 0] > 150
    frame[tape] = (235, 235, 235)
    frame[40:70, :] = (230, 230, 225)  # banner band across the top
    return frame


def test_colour_restricted_pool_enters_the_fit_court_ensemble(monkeypatch) -> None:
    """The accepted ``court_line_mask`` joins the fit_court ensemble.

    On real frames the ridge pool's heaviest lines are terrace rows and
    banner edges, and ``fit_court`` over that pool reads a phantom court.
    ``court_line_mask`` keeps only lines inside the largest bright region;
    its pool must reach ``fit_court`` as a second input while the ridge
    path stays the chroma-independent guarantee.
    """
    rig, pose = _setup(STRAIGHT_CAM)
    frame = _tinted_court_with_banner(rig, pose)

    mask_calls: list[np.ndarray] = []
    real_clm = initializers.court_line_mask

    def clm_spy(image, **kwargs):
        out = real_clm(image, **kwargs)
        mask_calls.append(out)
        return out

    fit_pools: list[int] = []
    real_fit = initializers.fit_court

    def fit_spy(lines, mask, **kwargs):
        fit_pools.append(len(lines))
        return real_fit(lines, mask, **kwargs)

    monkeypatch.setattr(initializers, "court_line_mask", clm_spy)
    monkeypatch.setattr(initializers, "fit_court", fit_spy)

    proposal = _best_proposal(frame)
    assert mask_calls, "the colour-restricted mask must be built"
    assert mask_calls[0].any(), "a chromatic court surface must seed a region"
    assert len(fit_pools) >= 2, "fit_court must see the ridge pool and the colour pool"
    assert _corner_error_px(proposal, rig, pose) < 3.0


def test_corridor_score_rewards_tight_fit_over_sloppy_shifted_phantom() -> None:
    """Binary corridor support must not be the whole score.

    On ``sample2-wide-2160p60`` a telephoto phantom (f=10849, corner error
    225 px) outscored the true court (f=7258.6, corner error 5.8 px)
    because every one of its markings still found white inside the
    ``+-8 px`` scoring corridor: support alone says "there is a line near
    the prediction", never "the line is *on* the prediction". A phantom
    shifted ~5 px sideways keeps nearly the same binary support as the
    true court while sitting 3-5 px off every vertical line, so only the
    subpixel tightness of the fit can separate them — and separate them
    by a wide margin, not by the whisker of support the two readings
    still differ by.
    """
    rig, pose = _setup(STRAIGHT_CAM)
    frame = _render_frame(rig, pose)
    gray = initializers._to_gray(frame)
    phantom_rig = _rig((0.12, -24.0, 6.0), 1000.0)  # ~5 px sideways: same ridges, wrong place

    true_score = initializers._corridor_score(gray, rig, pose)
    phantom_score = initializers._corridor_score(gray, phantom_rig, pose)
    assert true_score is not None and phantom_score is not None, (
        "both readings keep their binary acceptance"
    )

    def mean_support(candidate_rig) -> float:
        profiles = initializers.measure_corridor_profiles(
            gray, candidate_rig, pose, half_window_px=initializers.SCORE_HALF_WINDOW_PX
        )
        return float(np.mean([p.support for p in profiles]))

    assert mean_support(phantom_rig) >= 0.95 * mean_support(rig), (
        "the phantom must keep binary support similar to the true court's, "
        "or the test proves nothing about tightness"
    )

    assert true_score > phantom_score, "the true court must outscore the sloppy phantom"
    assert true_score >= 2.0 * phantom_score, (
        f"a fit sitting 3-5 px off half its lines scored {phantom_score:.3f} "
        f"against the tight court's {true_score:.3f}: tightness must dominate "
        "the residual binary-support difference, not trail it"
    )


def test_locks_court_when_a_handheld_pan_blurs_the_median() -> None:
    """A panning sequence whose median is blurred must still lock the court.

    On ``sample2-wide-2160p60`` @6..12s the handheld pan smears the motion-
    compensated median over six seconds: the ridge mask loses the court
    lines, ``fit_court`` on the median misses the true court, and a
    telephoto phantom (f=10850, Cy=-52 m) wins. The raw centre frame is
    sharp and ``fit_court`` on it finds the exact court (f=7266.4,
    C=(0.82, -38.0, 9.78)), so the initializer must offer the centre
    frame's ``fit_court`` candidates and score them against the centre
    frame's own sharp grayscale, not the median-blurred one.

    The fixture emulates the pan over a textured terrace: the side frames
    carry a blurred court shifted off the background the aligner locks on,
    so the median loses every court line while the centre frame stays
    sharp.
    """
    rig, pose = _setup(STRAIGHT_CAM)
    court = _render_frame(rig, pose)
    rng = np.random.default_rng(11)
    bg = np.full(IMAGE_SHAPE + (3,), 60, dtype=np.uint8)
    for _ in range(900):
        u0 = int(rng.integers(0, IMAGE_SHAPE[1] - 40))
        v0 = int(rng.integers(0, IMAGE_SHAPE[0] - 40))
        val = int(rng.integers(180, 250))
        cv2.rectangle(
            bg, (u0, v0), (u0 + int(rng.integers(8, 36)), v0 + int(rng.integers(8, 36))),
            (val, val, val), -1,
        )

    def composite(court_layer: np.ndarray, bg_shift, court_shift) -> np.ndarray:
        height, width = IMAGE_SHAPE
        bg_w = cv2.warpAffine(
            bg, np.float32([[1.0, 0.0, bg_shift[0]], [0.0, 1.0, bg_shift[1]]]), (width, height)
        )
        ct_w = cv2.warpAffine(
            court_layer,
            np.float32([[1.0, 0.0, court_shift[0]], [0.0, 1.0, court_shift[1]]]),
            (width, height),
        )
        tape = ct_w[:, :, 0] > 140
        out = bg_w.copy()
        out[tape] = ct_w[tape]
        return out

    pans = [(-6.0, -48.0), (-3.0, -20.0), (0.0, 0.0), (4.0, 26.0), (8.0, 52.0)]
    jitters = [(-25.0, -30.0), (-10.0, -12.0), (0.0, 0.0), (14.0, 18.0), (30.0, 26.0)]
    blurred = cv2.GaussianBlur(court, (0, 0), 3.0)
    frames: list[tuple[float, np.ndarray]] = []
    for index, ((px, py), (jx, jy)) in enumerate(zip(pans, jitters)):
        if index == 2:
            frames.append((float(index), composite(court, (0.0, 0.0), (0.0, 0.0))))
        else:
            frames.append((float(index), composite(blurred, (px, py), (px + jx, py + jy))))

    proposals = GeometricCourtInitializerV2().propose(frames)

    assert proposals, "a median that lost the court erased the lock entirely"
    error = _corner_error_px(proposals[0], rig, pose)
    assert error < 3.0, (
        f"corner error {error:.2f} px: the blurred median's reading won even "
        "though the sharp centre frame holds the exact court"
    )


def test_horizontal_family_without_cross_ratio_falls_back_to_pairs() -> None:
    """Four horizontals that match no ratio still offer heaviest-line pairs.

    A worn court shows the two baselines but neither service line, so the
    four-line cross-ratio test has nothing to match. The two heaviest
    lines are then the best guess at an outer pair, and every theoretical
    pairing is offered for the corridor score to arbitrate.
    """
    lines = [
        InfiniteLine(normal=np.array([0.0, 1.0]), offset=-v, weight=w)
        for v, w in [(100.0, 400.0), (200.0, 300.0), (300.0, 200.0), (400.0, 100.0)]
    ]
    assignments = initializers._assign_horizontals(lines, 1280, 720)
    assert assignments, "a thin family must still offer pair assignments"
    for pair_lines, ys in assignments:
        assert len(pair_lines) == 2
        assert ys[0] > ys[1], "v grows down, so Y must come back descending"
    heaviest = {100.0, 200.0}
    got = {abs(-line.offset) for pair_lines, _ in assignments for line in pair_lines}
    assert heaviest <= got
