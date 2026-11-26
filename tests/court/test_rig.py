"""Tests for the 3D court geometry and the physical camera rig (S1 v2, Task 1).

The coordinate conventions under test are fixed by Section 0.4 of the S1 rig
redesign plan: the world frame is right-handed with the origin at the ground
under the net centre, ``+X`` across the court, ``+Y`` from the near baseline
towards the far one and ``+Z`` up; the camera frame is the OpenCV pinhole
frame (``+x_c`` right, ``+y_c`` down, ``+z_c`` along the optical axis) with
``P_c = R @ (P_w - C)``.
"""

import math

import cv2
import numpy as np
import pytest

from tennis_analytics.court.geometry import (
    COURT_LINE_WIDTH_M,
    HALF_WIDTH_M,
    NET_HEIGHT_M,
    NET_TAPE_WIDTH_M,
    CourtKeypoint3D,
    CourtLine3D,
    court_keypoints,
    court_keypoints_3d,
    court_markings,
    court_markings_3d,
    sample_segment_3d,
)
from tennis_analytics.court.homography import court_to_image
from tennis_analytics.court.project import estimate_stature_3d_m
from tennis_analytics.court.rig import (
    POSE_ABSENT,
    POSE_COASTING,
    POSE_LOCKED,
    FrameCameraPose,
    SegmentRig,
    decompose_homography_to_rig,
    focal_at,
    ground_point_covariance,
    intrinsic_matrix,
    matrix_to_rodrigues,
    pixel_to_plane_m,
    pose_to_calibration,
    pose_to_ground_homography,
    project_points_3d,
    rodrigues_to_matrix,
    rotvecs_to_matrices,
)

IMAGE_SHAPE = (1080, 1920)
# The plan's reference camera: behind the near baseline, 4 m up, looking down
# at the origin. Every sign convention below is checked against it.
CAM_POS_M = (0.0, -18.0, 4.0)


def _look_at_rotvec(cam_pos_m: tuple[float, float, float], target_m=(0.0, 0.0, 0.0)):
    """Rodrigues vector of a world->camera rotation whose ``+z_c`` axis aims at the target.

    ``cv2.Rodrigues`` is used on purpose: the rig's own conversions are under
    test here, so the fixture must not be built with them.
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


def _rig(k1: float = -0.1, base_focal_px: float = 1600.0) -> SegmentRig:
    return SegmentRig(
        segment_id=3,
        start_s=0.0,
        end_s=12.0,
        camera_pos_m=CAM_POS_M,
        base_focal_px=base_focal_px,
        k1=k1,
        image_shape=IMAGE_SHAPE,
    )


def _pose(rotvec=None, **overrides) -> FrameCameraPose:
    fields = {
        "t_s": 1.5,
        "segment_id": 3,
        "rotvec_rad": tuple(_look_at_rotvec(CAM_POS_M) if rotvec is None else rotvec),
    }
    fields.update(overrides)
    return FrameCameraPose(**fields)


# --------------------------------------------------------------------------- #
# geometry.py: 3D court definitions
# --------------------------------------------------------------------------- #


def test_soft_tennis_constants_match_the_rulebook() -> None:
    assert NET_HEIGHT_M == 1.07
    assert COURT_LINE_WIDTH_M == 0.05
    assert NET_TAPE_WIDTH_M == 0.07


def test_court_markings_3d_lifts_the_nine_painted_lines_onto_the_ground() -> None:
    flat = court_markings_3d(include_net=False)
    assert len(flat) == 9
    assert all(isinstance(line, CourtLine3D) for line in flat)
    assert [line.name for line in flat] == [line.name for line in court_markings()]
    for line3d, line2d in zip(flat, court_markings()):
        assert np.allclose(line3d.p0, (line2d.p0[0], line2d.p0[1], 0.0))
        assert np.allclose(line3d.p1, (line2d.p1[0], line2d.p1[1], 0.0))
        assert line3d.width_m == COURT_LINE_WIDTH_M


def test_court_markings_3d_adds_the_net_tape_one_metre_seven_above_the_ground() -> None:
    lines = court_markings_3d()
    assert len(lines) == 10
    net = lines[-1]
    assert net.name == "net_top"
    assert np.allclose(net.p0, (-HALF_WIDTH_M, 0.0, NET_HEIGHT_M))
    assert np.allclose(net.p1, (HALF_WIDTH_M, 0.0, NET_HEIGHT_M))
    assert net.width_m == NET_TAPE_WIDTH_M


def test_court_keypoints_3d_adds_the_two_net_top_corners() -> None:
    without_net = court_keypoints_3d(include_net=False)
    with_net = court_keypoints_3d()
    assert len(without_net) == 14
    assert len(with_net) == 16
    assert all(isinstance(kp, CourtKeypoint3D) for kp in with_net)
    for kp3d, kp2d in zip(without_net, court_keypoints()):
        assert kp3d.name == kp2d.name
        assert np.allclose(kp3d.xyz_m, (kp2d.xy_m[0], kp2d.xy_m[1], 0.0))
    by_name = {kp.name: kp.xyz_m for kp in with_net}
    assert np.allclose(by_name["net_top_left"], (-HALF_WIDTH_M, 0.0, NET_HEIGHT_M))
    assert np.allclose(by_name["net_top_right"], (HALF_WIDTH_M, 0.0, NET_HEIGHT_M))


def test_sample_segment_3d_includes_both_endpoints() -> None:
    pts = sample_segment_3d((0.0, 0.0, 1.0), (3.0, 4.0, 5.0), 5)
    assert pts.shape == (5, 3)
    assert np.allclose(pts[0], (0.0, 0.0, 1.0))
    assert np.allclose(pts[-1], (3.0, 4.0, 5.0))
    assert np.allclose(pts[1], (0.75, 1.0, 2.0))
    with pytest.raises(ValueError):
        sample_segment_3d((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 1)


# --------------------------------------------------------------------------- #
# rig.py: rotations, intrinsics, projection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "rotvec",
    [
        (0.0, 0.0, 0.0),
        (0.3, -0.2, 0.1),
        (-1.2, 0.7, 2.0),
        (0.0, 0.0, -2.5),
    ],
)
def test_rodrigues_to_matrix_matches_opencv(rotvec) -> None:
    expected = cv2.Rodrigues(np.asarray(rotvec, dtype=float))[0]
    assert np.allclose(rodrigues_to_matrix(rotvec), expected, atol=1e-12)


def test_matrix_to_rodrigues_round_trips_back_to_the_matrix() -> None:
    rng = np.random.default_rng(20261125)
    for _ in range(8):
        R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        R = R if np.linalg.det(R) > 0 else -R
        assert np.allclose(rodrigues_to_matrix(matrix_to_rodrigues(R)), R, atol=1e-9)


def test_rodrigues_matrices_are_right_handed() -> None:
    R = rodrigues_to_matrix(_look_at_rotvec(CAM_POS_M))
    assert np.isclose(np.linalg.det(R), 1.0)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)


def test_focal_at_scales_the_base_focal_by_the_zoom() -> None:
    rig = _rig(base_focal_px=1600.0)
    assert focal_at(rig, _pose(log_zoom=0.0)) == pytest.approx(1600.0)
    assert focal_at(rig, _pose(log_zoom=0.2)) == pytest.approx(1600.0 * np.exp(0.2))
    assert focal_at(rig, _pose(log_zoom=-0.1)) == pytest.approx(1600.0 * np.exp(-0.1))


def test_intrinsic_matrix_puts_the_principal_point_at_the_image_centre() -> None:
    rig = _rig(base_focal_px=1750.0)
    pose = _pose(log_zoom=0.05)
    K = intrinsic_matrix(rig, pose)
    assert K.shape == (3, 3)
    f = 1750.0 * np.exp(0.05)
    assert np.allclose(K, [[f, 0.0, 960.0], [0.0, f, 540.0], [0.0, 0.0, 1.0]])


def test_pose_to_ground_homography_is_normalised_and_agrees_with_the_3d_projection() -> None:
    rig = _rig(k1=0.0)
    pose = _pose()
    H = pose_to_ground_homography(rig, pose)
    assert H.shape == (3, 3)
    assert np.isclose(H[2, 2], 1.0)
    pts_m = np.array([[x, y, 0.0] for x, y in [(0.0, 0.0), (5.0, 10.0), (-5.4, -11.0)]])
    pixels, _ = project_points_3d(pts_m, rig, pose)
    via_homography = court_to_image(H, pts_m[:, :2])
    assert np.allclose(pixels, via_homography, atol=1e-9)


def test_sign_reference_case_camera_behind_the_baseline() -> None:
    """The plan's Section 0.4 sign check for ``C = (0, -18, 4)`` looking at the origin.

    A sign error in either axis convention shows up here: the origin must sit
    in front of the camera, the far baseline must land *above* the near one in
    the image, and the net top must land above the net's ground line.
    """
    rig = _rig(k1=0.0)
    pose = _pose()
    R = rodrigues_to_matrix(pose.rotvec_rad)
    assert np.isclose(np.linalg.det(R), 1.0)

    _, origin_depth = project_points_3d(np.array([[0.0, 0.0, 0.0]]), rig, pose)
    assert origin_depth[0] > 18.0

    uv_near, _ = project_points_3d(np.array([[0.0, -11.885, 0.0]]), rig, pose)
    uv_far, _ = project_points_3d(np.array([[0.0, 11.885, 0.0]]), rig, pose)
    assert uv_far[0, 1] < uv_near[0, 1]

    uv_net_ground, _ = project_points_3d(np.array([[0.0, 0.0, 0.0]]), rig, pose)
    uv_net_top, _ = project_points_3d(np.array([[0.0, 0.0, NET_HEIGHT_M]]), rig, pose)
    assert uv_net_top[0, 1] < uv_net_ground[0, 1]


def test_project_points_3d_marks_points_behind_the_camera_as_nan() -> None:
    rig = _rig(k1=0.0)
    pose = _pose()
    pts = np.array([[0.0, 0.0, 0.0], [0.0, -30.0, 0.0]])
    pixels, depths = project_points_3d(pts, rig, pose)
    assert np.isfinite(pixels[0]).all()
    assert depths[0] > 0.2
    assert np.isnan(pixels[1]).all()
    assert depths[1] < 0.0


def test_project_points_3d_matches_court_to_image_on_the_ground_plane() -> None:
    """The shared distortion model must agree with ``homography.court_to_image``.

    ``H`` maps court metres to *ideal* pixels and ``k1`` carries them onto the
    real image; projecting the same ground points through the full 3D rig has
    to reproduce that to the last decimal, or the corridor measurements and the
    legacy calibration path would disagree by a visible fraction of a pixel.
    """
    rig = _rig(k1=-0.12)
    pose = _pose()
    H = pose_to_ground_homography(rig, pose)
    xs = np.linspace(-HALF_WIDTH_M, HALF_WIDTH_M, 7)
    ys = np.linspace(-11.885, 11.885, 9)
    grid = np.array([[x, y, 0.0] for x in xs for y in ys])
    pixels, depths = project_points_3d(grid, rig, pose)
    assert np.all(depths > 0.2)
    via_homography = court_to_image(H, grid[:, :2], k1=rig.k1, image_shape=rig.image_shape)
    assert np.max(np.abs(pixels - via_homography)) <= 1e-6


def test_pixel_to_plane_m_inverts_the_projection_on_the_ground() -> None:
    rig = _rig(k1=-0.1)
    pose = _pose()
    pts_m = np.array([[x, y, 0.0] for x, y in [(0.0, 0.0), (4.0, 8.0), (-5.0, -10.0)]])
    pixels, _ = project_points_3d(pts_m, rig, pose)
    back = pixel_to_plane_m(pixels, rig, pose)
    assert back.shape == (3, 3)
    assert np.allclose(back, pts_m, atol=1e-6)


def test_pixel_to_plane_m_meets_a_raised_plane() -> None:
    rig = _rig(k1=-0.1)
    pose = _pose()
    pts_m = np.array([[0.0, 0.0, NET_HEIGHT_M], [3.0, 2.0, NET_HEIGHT_M]])
    pixels, _ = project_points_3d(pts_m, rig, pose)
    back = pixel_to_plane_m(pixels, rig, pose, z_plane_m=NET_HEIGHT_M)
    assert np.allclose(back, pts_m, atol=1e-6)


def test_pixel_to_plane_m_returns_nan_for_rays_that_never_meet_the_ground() -> None:
    rig = _rig(k1=0.0)
    pose = _pose()
    sky = np.array([[960.0, 5.0], [100.0, 10.0]])
    ground = pixel_to_plane_m(sky, rig, pose)
    assert ground.shape == (2, 3)
    assert np.isnan(ground).all()


# --------------------------------------------------------------------------- #
# rig.py: homography -> rig decomposition
# --------------------------------------------------------------------------- #


def test_decompose_homography_to_rig_recovers_the_synthetic_rig() -> None:
    rig = _rig(k1=-0.08, base_focal_px=1750.0)
    pose = _pose(_look_at_rotvec(CAM_POS_M, (0.0, -2.0, 0.6)))
    H = pose_to_ground_homography(rig, pose)

    recovered = decompose_homography_to_rig(H, IMAGE_SHAPE, k1=rig.k1, segment_id=7, t_s=3.5)

    assert recovered is not None
    rig2, pose2 = recovered
    assert rig2.segment_id == 7
    assert pose2.segment_id == 7
    assert pose2.t_s == pytest.approx(3.5)
    assert rig2.k1 == pytest.approx(rig.k1)
    assert tuple(rig2.image_shape) == IMAGE_SHAPE
    assert np.allclose(rig2.camera_pos_m, rig.camera_pos_m, atol=0.05)
    assert abs(rig2.base_focal_px - rig.base_focal_px) < 0.01 * rig.base_focal_px
    R1 = rodrigues_to_matrix(pose.rotvec_rad)
    R2 = rodrigues_to_matrix(pose2.rotvec_rad)
    angle_deg = np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1.0) / 2.0, -1.0, 1.0)))
    assert angle_deg < 0.2


def test_decompose_homography_to_rig_rejects_a_camera_below_the_physical_floor() -> None:
    """A 30 cm-high camera is not a tripod, and the gate must say so with ``None``."""
    rig = SegmentRig(
        segment_id=1,
        start_s=0.0,
        end_s=4.0,
        camera_pos_m=(0.0, -18.0, 0.3),
        base_focal_px=1600.0,
        k1=0.0,
        image_shape=IMAGE_SHAPE,
    )
    pose = _pose(segment_id=1)
    H = pose_to_ground_homography(rig, pose)
    assert decompose_homography_to_rig(H, IMAGE_SHAPE, k1=0.0) is None


def test_decompose_homography_to_rig_rejects_an_upside_down_court() -> None:
    """A camera whose ``+y_c`` points at the sky is not a setup a person made.

    sample1-near-1080p60 once locked onto the court read upside down
    (``R[1, 2] = +0.9877``): image ``+y_c`` (down) aimed straight up, and the
    near and far baselines were swapped. A tripod or handheld camera stands
    upright, so image down must point down in world ``Z`` (``R[1, 2] < 0``) and
    a homography only an inverted camera explains must answer ``None``.
    """
    rig = SegmentRig(
        segment_id=2,
        start_s=0.0,
        end_s=4.0,
        camera_pos_m=(0.0, 18.0, 4.0),
        base_focal_px=1600.0,
        k1=0.0,
        image_shape=IMAGE_SHAPE,
    )
    pose = _pose(_look_at_rotvec((0.0, 18.0, 4.0)), segment_id=2)
    R = rodrigues_to_matrix(pose.rotvec_rad)
    assert R[1, 2] > 0.0  # the fixture itself: +y_c points up, court inverted
    H = pose_to_ground_homography(rig, pose)

    assert decompose_homography_to_rig(H, IMAGE_SHAPE, k1=0.0) is None


# --------------------------------------------------------------------------- #
# rig.py: legacy Calibration bridge and covariance
# --------------------------------------------------------------------------- #


def test_pose_to_calibration_reports_a_high_confidence_calibration() -> None:
    from tennis_analytics.court.calibration import CONFIDENCE_HIGH

    rig = _rig(k1=-0.1)
    pose = _pose(support=0.93, reproj_error_px=2.5, inlier_lines=8)
    cal = pose_to_calibration(rig, pose, source_frames=[11, 12])

    assert cal.confidence == CONFIDENCE_HIGH
    assert np.allclose(cal.H, pose_to_ground_homography(rig, pose))
    assert cal.k1 == pytest.approx(rig.k1)
    assert tuple(cal.image_shape) == IMAGE_SHAPE
    assert cal.source_frames == [11, 12]
    assert cal.support == pytest.approx(0.93)
    assert cal.reproj_error_px == pytest.approx(2.5)
    assert cal.inlier_lines == 8
    assert cal.court_coverage > 0.0
    assert len(cal.keypoints) == 14
    assert {kp.status for kp in cal.keypoints} <= {"visible", "out_of_frame"}
    assert any(kp.status == "visible" for kp in cal.keypoints)


def test_pose_to_calibration_turns_an_absent_pose_into_a_failed_identity() -> None:
    from tennis_analytics.court.calibration import CONFIDENCE_FAILED

    rig = _rig()
    pose = _pose(state=POSE_ABSENT)
    cal = pose_to_calibration(rig, pose)

    assert cal.confidence == CONFIDENCE_FAILED
    assert np.array_equal(cal.H, np.eye(3))
    assert cal.support == 0.0
    assert cal.inlier_lines == 0
    assert cal.keypoints == ()
    assert cal.source_frames == []


def test_ground_point_covariance_matches_a_monte_carlo_of_pixel_noise() -> None:
    rig = _rig(k1=-0.1)
    pose = _pose()
    uv0, _ = project_points_3d(np.array([[0.0, -6.0, 0.0]]), rig, pose)
    pixel_std = (1.5, 1.0)

    cov = ground_point_covariance((uv0[0, 0], uv0[0, 1]), pixel_std, rig, pose)

    assert cov.shape == (2, 2)
    assert np.allclose(cov, cov.T)
    assert np.all(np.isfinite(cov))

    rng = np.random.default_rng(4242)
    samples = np.column_stack(
        [
            rng.normal(uv0[0, 0], pixel_std[0], 20000),
            rng.normal(uv0[0, 1], pixel_std[1], 20000),
        ]
    )
    plane = pixel_to_plane_m(samples, rig, pose)
    assert np.all(np.isfinite(plane))
    empirical_std = np.sqrt(np.diag(np.cov(plane[:, :2].T)))
    assert np.allclose(np.sqrt(np.diag(cov)), empirical_std, rtol=0.1)


def test_ground_point_covariance_grows_with_rotation_uncertainty() -> None:
    rig = _rig(k1=-0.1)
    pose = _pose()
    uv0, _ = project_points_3d(np.array([[0.0, -6.0, 0.0]]), rig, pose)

    without_rotation = ground_point_covariance((uv0[0, 0], uv0[0, 1]), (0.0, 0.0), rig, pose)
    assert np.allclose(without_rotation, 0.0)

    noisy = _pose(rot_cov=np.eye(3) * 0.01**2)
    with_rotation = ground_point_covariance((uv0[0, 0], uv0[0, 1]), (0.0, 0.0), rig, noisy)
    assert np.all(np.isfinite(with_rotation))
    assert np.trace(with_rotation) > 0.0
    assert np.allclose(with_rotation, with_rotation.T)

    both = ground_point_covariance((uv0[0, 0], uv0[0, 1]), (1.0, 1.0), rig, noisy)
    assert np.trace(both) > np.trace(with_rotation)


# --------------------------------------------------------------------------- #
# project.py: 3D stature
# --------------------------------------------------------------------------- #


def test_estimate_stature_3d_m_recovers_a_synthetic_height() -> None:
    rig = _rig(k1=-0.1)
    pose = _pose()
    foot = (1.8, -7.4)
    for height_m in (1.45, 1.75, 2.05):
        top_uv, _ = project_points_3d(np.array([[foot[0], foot[1], height_m]]), rig, pose)
        assert np.isfinite(top_uv[0]).all()
        estimate = estimate_stature_3d_m(foot, (top_uv[0, 0], top_uv[0, 1]), rig, pose)
        assert estimate == pytest.approx(height_m, abs=1e-6)


def test_estimate_stature_3d_m_returns_none_outside_the_human_range() -> None:
    rig = _rig(k1=-0.1)
    pose = _pose()
    foot = (1.8, -7.4)
    for height_m in (0.9, 2.6):
        top_uv, _ = project_points_3d(np.array([[foot[0], foot[1], height_m]]), rig, pose)
        assert estimate_stature_3d_m(foot, (top_uv[0, 0], top_uv[0, 1]), rig, pose) is None

    foot_uv, _ = project_points_3d(np.array([[foot[0], foot[1], 0.0]]), rig, pose)
    below_the_feet = (foot_uv[0, 0], foot_uv[0, 1] + 50.0)
    assert estimate_stature_3d_m(foot, below_the_feet, rig, pose) is None


def test_frame_pose_defaults_to_a_locked_full_support_pose() -> None:
    assert len({POSE_LOCKED, POSE_COASTING, POSE_ABSENT}) == 3
    pose = _pose()
    assert pose.state == POSE_LOCKED
    assert pose.log_zoom == 0.0
    assert pose.support == 1.0
    assert pose.inlier_lines == 9
    assert pose.rot_cov is None


def test_rotvecs_to_matrices_matches_the_scalar_conversion() -> None:
    """The batched Rodrigues conversion is bit-close to ``rodrigues_to_matrix``.

    Assembly vectorises the corridor residual over thousands of frames, so a
    systematic difference from the scalar path would bias every Jacobian built
    from it. The set covers the cases the tracker actually feeds: zero motion,
    ordinary pan/tilt, sub-milliradian drift and rotations near pi.
    """
    rng = np.random.default_rng(20261127)
    rotvecs = [np.zeros(3)]
    rotvecs.extend(rng.normal(0.0, 0.3, size=(64, 3)))
    rotvecs.extend(rng.normal(0.0, 1e-9, size=(8, 3)))
    for angle in (math.pi - 1e-4, math.pi - 1e-7, -(math.pi - 1e-5)):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        rotvecs.append(axis * angle)
    stack = np.asarray(rotvecs, dtype=float)

    batched = rotvecs_to_matrices(stack)
    assert batched.shape == (len(stack), 3, 3)
    for i, rotvec in enumerate(stack):
        expected = rodrigues_to_matrix(rotvec)
        assert np.max(np.abs(batched[i] - expected)) < 1e-12, f"row {i} norm {np.linalg.norm(rotvec)}"


def test_rotvecs_to_matrices_stays_orthonormal_through_the_small_angle_branch() -> None:
    """Near-zero vectors take the Taylor branch and still give valid rotations."""
    rng = np.random.default_rng(7)
    stack = rng.normal(0.0, 1e-9, size=(32, 3))
    batched = rotvecs_to_matrices(stack)
    identity = np.eye(3)
    for i, rotvec in enumerate(stack):
        expected = rodrigues_to_matrix(rotvec)
        assert np.max(np.abs(batched[i] - expected)) < 1e-12
        assert np.max(np.abs(batched[i].T @ batched[i] - identity)) < 1e-12
        assert np.isfinite(batched[i]).all()
