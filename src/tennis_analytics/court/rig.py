"""The 3D physical camera rig a segment shares, and the per-frame pose on it.

:mod:`tennis_analytics.court.calibration` stores one homography per shot and
lets the whole image transform drift between fits. A tripod does not work that
way: the camera *stands* somewhere and only turns. This module keeps the two
parts apart, exactly as a real rig has them:

* :class:`SegmentRig` — the segment-invariant physics: where the camera is
  mounted, how long its lens is, how badly the lens bows the image;
* :class:`FrameCameraPose` — what moves frame to frame: a 3-DoF rotation, and
  optionally a zoom.

Everything downstream projects through these two objects, so the distortion
here is the *same* function :mod:`tennis_analytics.court.homography` uses. A
ground point projected through the rig and one projected through the
homography the rig implies must land on the same pixel to well under a
thousandth of a pixel, or the corridor measurements and the legacy calibration
path would disagree by a visible shift.

Coordinate conventions (Section 0.4 of the S1 rig redesign plan):

* World: right-handed, metres. Origin at the ground under the net centre,
  ``+X`` across the court, ``+Y`` from the near baseline through the net to the
  far one, ``+Z`` up. The soft tennis net tape is a uniform ``NET_HEIGHT_M``
  above the ground across the whole width.
* Camera: the OpenCV pinhole frame, ``+x_c`` right, ``+y_c`` down, ``+z_c``
  along the optical axis. A world point ``P_w`` maps to ``P_c = R @ (P_w - C)``
  with ``det(R) == +1``; only points with ``z_c > 0`` are visible.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.optimize import least_squares

from tennis_analytics.court.calibration import (
    CONFIDENCE_FAILED,
    CONFIDENCE_HIGH,
    Calibration,
    court_coverage,
)
from tennis_analytics.court.geometry import court_keypoints
from tennis_analytics.court.homography import court_to_image, distort_points, undistort_points
from tennis_analytics.court.solve import Keypoint

POSE_LOCKED = "locked"
POSE_COASTING = "coasting"
POSE_ABSENT = "absent"

# A point this far behind the pinhole cannot be projected: the perspective
# divide flips it to the far side of the image and every measurement taken
# there is meaningless.
MIN_CAMERA_DEPTH_M = 1e-3
# A world ray this close to horizontal (or pointing up) never meets the ground
# in front of the camera, so the pixel it came from has no ground answer.
HORIZON_RAY_TOL = -1e-5
# Physical bounds for a camera a human could have set up: a tripod between
# 70 cm and 28 m up, standing between 4 m and 70 m (in plan) from the net.
MIN_CAMERA_HEIGHT_M = 0.7
MAX_CAMERA_HEIGHT_M = 28.0
MIN_CAMERA_PLAN_DISTANCE_M = 4.0
MAX_CAMERA_PLAN_DISTANCE_M = 70.0
# An upright camera - tripod or handheld - has image +y_c (down) pointing down
# in world Z, i.e. R[1, 2] < 0. A decomposition answering R[1, 2] >= this bound
# is an upside-down court: +y_c at the sky and the near and far baselines
# swapped, the phantom sample1-near-1080p60 locked onto at R[1, 2] = +0.9877.
UPRIGHT_R_YZ_MAX = -0.1
# Focal lengths to try when a bare homography has to be split back into a rig,
# as fractions of the frame width: a 0.48W lens is wider than any real court
# lens, 3.2W longer than a handheld operator holds.
FOCAL_SCAN_FRACTIONS = (0.48, 3.2)
FOCAL_SCAN_STEPS = 48
# Central-difference steps for the covariance Jacobians: wide enough that the
# distortion iteration resolves them, narrow enough to be locally linear.
PIXEL_STEP_PX = 0.5
ROT_STEP_RAD = 1e-4


@dataclass(frozen=True)
class SegmentRig:
    """Segment-invariant physical camera setup (fixed tripod / standing spot)."""

    segment_id: int
    start_s: float
    end_s: float
    camera_pos_m: tuple[float, float, float]  # (Cx, Cy, Cz) in world metres
    base_focal_px: float
    k1: float = 0.0
    image_shape: tuple[int, int] = (1080, 1920)  # (height, width)


@dataclass(frozen=True, eq=False)
class FrameCameraPose:
    """Time-varying camera orientation (3-DoF rotation + optional 1-DoF zoom).

    ``eq=False`` for the same reason :class:`Calibration` uses it: ``rot_cov``
    is an array, and the generated comparison would raise on it rather than
    answer a question anyone wanted asked.
    """

    t_s: float
    segment_id: int
    rotvec_rad: tuple[float, float, float]  # Rodrigues vector in so(3)
    log_zoom: float = 0.0  # f_t = base_focal_px * exp(log_zoom)
    state: str = POSE_LOCKED
    support: float = 1.0
    reproj_error_px: float = 0.0
    inlier_lines: int = 9
    rot_cov: np.ndarray | None = None  # optional (3, 3) covariance on rotvec


def rodrigues_to_matrix(rotvec: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return the ``3 x 3`` rotation matrix of a Rodrigues vector."""
    return cv2.Rodrigues(np.asarray(rotvec, dtype=float).reshape(3))[0]


def matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """Return the Rodrigues vector of a rotation matrix."""
    return cv2.Rodrigues(np.asarray(R, dtype=float).reshape(3, 3))[0].reshape(3)


def rotvecs_to_matrices(rotvecs: np.ndarray) -> np.ndarray:
    """Return the ``(n, 3, 3)`` rotation matrices of ``(n, 3)`` Rodrigues vectors.

    Vectorised twin of :func:`rodrigues_to_matrix` for the assembly loop,
    which converts thousands of per-frame vectors in one pass. Vectors
    shorter than ``1e-6`` take the Taylor branch of the two ``sin``/``cos``
    coefficients so a near-zero angle is never divided into them.
    """
    rotvecs = np.asarray(rotvecs, dtype=float)
    if rotvecs.ndim != 2 or rotvecs.shape[1] != 3:
        raise ValueError("rotvecs must have shape (n, 3)")
    theta = np.linalg.norm(rotvecs, axis=1)
    skew = np.zeros((len(rotvecs), 3, 3))
    skew[:, 0, 1] = -rotvecs[:, 2]
    skew[:, 0, 2] = rotvecs[:, 1]
    skew[:, 1, 0] = rotvecs[:, 2]
    skew[:, 1, 2] = -rotvecs[:, 0]
    skew[:, 2, 0] = -rotvecs[:, 1]
    skew[:, 2, 1] = rotvecs[:, 0]
    small = theta < 1e-6
    safe = np.where(small, 1.0, theta)
    a = np.where(small, 1.0 - theta**2 / 6.0, np.sin(safe) / safe)
    b = np.where(small, 0.5 - theta**2 / 24.0, (1.0 - np.cos(safe)) / safe**2)
    return np.eye(3) + a[:, None, None] * skew + b[:, None, None] * (skew @ skew)


def focal_at(rig: SegmentRig, pose: FrameCameraPose) -> float:
    """Return the focal length in pixels the pose's zoom leaves on the lens."""
    return float(rig.base_focal_px * math.exp(pose.log_zoom))


def intrinsic_matrix(rig: SegmentRig, pose: FrameCameraPose) -> np.ndarray:
    """Return the frame's ``3 x 3`` camera matrix ``K_t``.

    The principal point sits at the image centre; the zoom only changes the
    focal length, because a lens that zooms does not move inside the body.
    """
    height, width = rig.image_shape
    focal = focal_at(rig, pose)
    return np.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=float,
    )


def pose_to_ground_homography(rig: SegmentRig, pose: FrameCameraPose) -> np.ndarray:
    """Return ``H_t = K_t [r1 r2 | -R_t C]`` mapping court metres to ideal pixels.

    The third column of ``[R | -RC]`` never enters: the ground plane is ``z = 0``,
    so a ground point needs only the first two columns of the rotation. The
    result is normalised through ``H[2, 2]`` to match the convention the rest of
    the package uses, and left alone when that entry is (near) zero, which is
    the horizon itself.
    """
    R = rodrigues_to_matrix(pose.rotvec_rad)
    camera = np.asarray(rig.camera_pos_m, dtype=float)
    columns = np.column_stack([R[:, 0], R[:, 1], -R @ camera])
    H = intrinsic_matrix(rig, pose) @ columns
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def project_points_3d(
    points_xyz: np.ndarray, rig: SegmentRig, pose: FrameCameraPose
) -> tuple[np.ndarray, np.ndarray]:
    """Project world points to image pixels and return them with their ``z_c``.

    ``points_xyz`` is ``(N, 3)`` (a single ``(3,)`` point is accepted). The
    pixels are ``(N, 2)`` *distorted* positions, i.e. where the point really
    lands on the frame, and the depths are the signed camera-frame ``z_c`` of
    every point, including the ones behind the camera. A point behind the
    pinhole has no projection, so its pixel is ``NaN``.
    """
    points = np.asarray(points_xyz, dtype=float)
    if points.ndim == 1:
        points = points.reshape(1, 3)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (n, 3)")
    R = rodrigues_to_matrix(pose.rotvec_rad)
    camera = np.asarray(rig.camera_pos_m, dtype=float)
    camera_points = (points - camera) @ R.T
    depth = camera_points[:, 2]
    pixels = np.full((len(points), 2), np.nan)
    in_front = depth > MIN_CAMERA_DEPTH_M
    if not in_front.any():
        return pixels, depth
    ideal = (camera_points[in_front] @ intrinsic_matrix(rig, pose).T)[:, :2]
    pixels[in_front] = ideal / depth[in_front, np.newaxis]
    pixels[in_front] = distort_points(pixels[in_front], rig.k1, tuple(rig.image_shape))
    return pixels, depth


def pixel_to_plane_m(
    uv_px: np.ndarray,
    rig: SegmentRig,
    pose: FrameCameraPose,
    *,
    z_plane_m: float = 0.0,
) -> np.ndarray:
    """Back-project pixels onto a horizontal plane, in world metres.

    The undistorted pixel defines the world ray ``R^T K^-1 u``, and the ray is
    walked to ``Z = z_plane_m``. Pixels above the horizon define rays that
    never meet the plane in front of the camera, and come back ``NaN``.
    """
    pixels = np.asarray(uv_px, dtype=float)
    if pixels.ndim == 1:
        pixels = pixels.reshape(1, 2)
    if pixels.ndim != 2 or pixels.shape[1] != 2:
        raise ValueError("pixels must have shape (n, 2)")
    ideal = undistort_points(pixels, rig.k1, tuple(rig.image_shape))
    homogeneous = np.hstack([ideal, np.ones((len(ideal), 1))])
    rays = (homogeneous @ np.linalg.inv(intrinsic_matrix(rig, pose)).T) @ rodrigues_to_matrix(
        pose.rotvec_rad
    )
    camera = np.asarray(rig.camera_pos_m, dtype=float)
    vertical = rays[:, 2]
    plane = np.full((len(pixels), 3), np.nan)
    meets = vertical < HORIZON_RAY_TOL
    if meets.any():
        steps = (z_plane_m - camera[2]) / vertical[meets]
        plane[meets] = camera + steps[:, np.newaxis] * rays[meets]
    return plane


def _camera_from_scaled_columns(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Split ``K^-1 H`` into ``(R, C, cost)``, the closer to zero the better.

    A true rig makes the first two columns orthogonal and equally long, so the
    two departures added together score how well a candidate focal length could
    be a camera at all. ``C`` is recovered from the third column, which holds
    ``-lambda R C``.
    """
    m1, m2, m3 = M[:, 0], M[:, 1], M[:, 2]
    norm1, norm2 = float(np.linalg.norm(m1)), float(np.linalg.norm(m2))
    if norm1 <= 0.0 or norm2 <= 0.0:
        return None
    lam = (norm1 + norm2) / 2.0
    r1, r2 = m1 / lam, m2 / lam
    r3 = np.cross(r1, r2)
    norm3 = float(np.linalg.norm(r3))
    if norm3 <= 1e-12:
        return None
    approximate = np.column_stack([r1, r2, r3 / norm3])
    left, _, right_t = np.linalg.svd(approximate)
    flip = np.diag([1.0, 1.0, math.copysign(1.0, float(np.linalg.det(left @ right_t)))])
    R = left @ flip @ right_t
    camera = -R.T @ m3 / lam
    cost = abs(norm1 / norm2 - 1.0) + abs(float(m1 @ m2)) / (norm1 * norm2)
    return R, camera, cost


def _physically_plausible(camera_pos_m: np.ndarray) -> bool:
    """Whether a camera could have been set up there by a person."""
    cx, cy, cz = (float(value) for value in camera_pos_m)
    if not MIN_CAMERA_HEIGHT_M <= cz <= MAX_CAMERA_HEIGHT_M:
        return False
    return MIN_CAMERA_PLAN_DISTANCE_M <= math.hypot(cx, cy) <= MAX_CAMERA_PLAN_DISTANCE_M


def decompose_homography_to_rig(
    H: np.ndarray,
    image_shape: tuple[int, int],
    *,
    k1: float = 0.0,
    segment_id: int = 0,
    t_s: float = 0.0,
) -> tuple[SegmentRig, FrameCameraPose] | None:
    """Split a ground homography back into a physical rig and one pose.

    A homography alone does not say how far the camera stands or how long the
    lens is: the same image can be a small lens far away or a big one close.
    The scan walks candidate focal lengths and keeps the one whose ``K^-1 H``
    comes closest to a rotation, then polishes focal, camera position and
    rotation against the court's own corners and intersections.

    ``None`` means the answer is not a camera a person could have placed -
    underground, a hundred metres off court, or upside down with ``+y_c`` at
    the sky - which is exactly how a phantom "court" painted on a banner or a
    terrace row announces itself.
    """
    H = np.asarray(H, dtype=float)
    if H.shape != (3, 3):
        raise ValueError("homography must be 3x3")
    height, width = image_shape
    principal = np.array([width / 2.0, height / 2.0])

    best: tuple[float, float, np.ndarray, np.ndarray] | None = None
    for focal in np.geomspace(FOCAL_SCAN_FRACTIONS[0] * width, FOCAL_SCAN_FRACTIONS[1] * width,
                              FOCAL_SCAN_STEPS):
        inverse = np.array(
            [
                [1.0 / focal, 0.0, -principal[0] / focal],
                [0.0, 1.0 / focal, -principal[1] / focal],
                [0.0, 0.0, 1.0],
            ]
        )
        M = inverse @ H
        # The third column is the origin's ray: the camera must look at the
        # court, not away from it, so the sign is chosen to put the origin in
        # front of the pinhole.
        if M[2, 2] < 0.0:
            M = -M
        solved = _camera_from_scaled_columns(M)
        if solved is None:
            continue
        R, camera, cost = solved
        if R[1, 2] >= UPRIGHT_R_YZ_MAX:
            continue  # upside-down camera: +y_c points at the sky, not a rig
        if best is None or cost < best[0]:
            best = (cost, float(focal), R, camera)

    if best is None or not _physically_plausible(best[3]):
        return None

    template = np.array([[kp.xy_m[0], kp.xy_m[1], 0.0] for kp in court_keypoints()])
    observed = court_to_image(H, template[:, :2], k1=k1, image_shape=tuple(image_shape))
    usable = np.isfinite(observed).all(axis=1)
    template, observed = template[usable], observed[usable]
    if len(template) < 4:
        return None

    def residuals(theta: np.ndarray) -> np.ndarray:
        focal, cx, cy, cz, rx, ry, rz = (float(value) for value in theta)
        trial_rig = SegmentRig(
            segment_id=segment_id,
            start_s=0.0,
            end_s=0.0,
            camera_pos_m=(cx, cy, cz),
            base_focal_px=focal,
            k1=k1,
            image_shape=tuple(image_shape),
        )
        trial_pose = FrameCameraPose(t_s=t_s, segment_id=segment_id, rotvec_rad=(rx, ry, rz))
        pixels, _ = project_points_3d(template, trial_rig, trial_pose)
        error = pixels - observed
        return np.where(np.isfinite(error), error, 1e3).ravel()

    start = np.array([best[1], *best[3], *matrix_to_rodrigues(best[2])])
    lower = np.array(
        [
            FOCAL_SCAN_FRACTIONS[0] * width,
            -200.0,
            -200.0,
            MIN_CAMERA_HEIGHT_M,
            -math.pi,
            -math.pi,
            -math.pi,
        ]
    )
    upper = np.array(
        [
            FOCAL_SCAN_FRACTIONS[1] * width,
            200.0,
            200.0,
            MAX_CAMERA_HEIGHT_M,
            math.pi,
            math.pi,
            math.pi,
        ]
    )
    polished = least_squares(
        residuals,
        np.clip(start, lower, upper),
        bounds=(lower, upper),
        x_scale=np.array([100.0, 5.0, 5.0, 5.0, 0.05, 0.05, 0.05]),
        max_nfev=10,
    )
    focal, cx, cy, cz, rx, ry, rz = (float(value) for value in polished.x)
    camera = np.array([cx, cy, cz])
    if not _physically_plausible(camera):
        return None
    if rodrigues_to_matrix((rx, ry, rz))[1, 2] >= UPRIGHT_R_YZ_MAX:
        return None  # the polish slid back into the upside-down reading

    rig = SegmentRig(
        segment_id=segment_id,
        start_s=0.0,
        end_s=0.0,
        camera_pos_m=(cx, cy, cz),
        base_focal_px=focal,
        k1=k1,
        image_shape=tuple(image_shape),
    )
    pose = FrameCameraPose(t_s=t_s, segment_id=segment_id, rotvec_rad=(rx, ry, rz))
    return rig, pose


def _project_keypoints(
    H: np.ndarray, k1: float, image_shape: tuple[int, int]
) -> tuple[Keypoint, ...]:
    """Project the 14 court intersections, labelling the ones off frame.

    There is no image to look at here, so an intersection that lands inside the
    frame is called ``visible``: the rig says where it is, not whether a player
    happens to be standing on it.
    """
    height, width = image_shape
    keypoints: list[Keypoint] = []
    for template in court_keypoints():
        court_xy_m = (float(template.xy_m[0]), float(template.xy_m[1]))
        try:
            u, v = court_to_image(
                H, np.array([court_xy_m], dtype=float), k1=k1, image_shape=image_shape
            )[0]
        except ValueError:
            u = v = float("nan")
        if not np.isfinite([u, v]).all() or not (0.0 <= u < width) or not (0.0 <= v < height):
            status = "out_of_frame"
        else:
            status = "visible"
        keypoints.append(Keypoint(template.name, court_xy_m, (float(u), float(v)), status))
    return tuple(keypoints)


def pose_to_calibration(
    rig: SegmentRig,
    pose: FrameCameraPose,
    *,
    source_frames: list[int] | None = None,
) -> Calibration:
    """Express a rig and pose as the ``Calibration`` the existing stages read.

    A pose the tracker has given up on (``POSE_ABSENT``) becomes the same
    failed identity every other failure path returns, so a caller that only
    understands ``Calibration`` cannot mistake "the camera was looking at the
    crowd" for a court it can measure.
    """
    frames = [int(frame) for frame in source_frames] if source_frames is not None else []
    image_shape = tuple(rig.image_shape)
    if pose.state == POSE_ABSENT:
        return Calibration(
            H=np.eye(3),
            reproj_error_px=0.0,
            inlier_lines=0,
            support=0.0,
            court_coverage=0.0,
            confidence=CONFIDENCE_FAILED,
            source_frames=frames,
            k1=float(rig.k1),
            image_shape=image_shape,
            keypoints=(),
        )
    H = pose_to_ground_homography(rig, pose)
    return Calibration(
        H=H,
        reproj_error_px=float(pose.reproj_error_px),
        inlier_lines=int(pose.inlier_lines),
        support=float(pose.support),
        court_coverage=court_coverage(H, image_shape, k1=float(rig.k1)),
        confidence=CONFIDENCE_HIGH,
        source_frames=frames,
        k1=float(rig.k1),
        image_shape=image_shape,
        keypoints=_project_keypoints(H, float(rig.k1), image_shape),
    )


def _ground_xy(uv_px: np.ndarray, rig: SegmentRig, pose: FrameCameraPose) -> np.ndarray:
    return pixel_to_plane_m(uv_px, rig, pose)[0, :2]


def ground_point_covariance(
    uv_px: tuple[float, float],
    pixel_std_uv: tuple[float, float],
    rig: SegmentRig,
    pose: FrameCameraPose,
) -> np.ndarray:
    """Return the ``2 x 2`` covariance of the ground point a pixel stands for.

    Two things make that point uncertain: the pixel itself, and the rotation
    the tracker is not sure about. Each contributes through its own Jacobian,
    measured by central differences, and the two add. ``pixel_std_uv`` of zero
    leaves only the rotation term, and a pose without ``rot_cov`` only the
    pixel one; a pixel above the horizon has no ground point and returns
    ``NaN``.
    """
    pixel = np.asarray(uv_px, dtype=float).reshape(2)
    sigma = np.asarray(pixel_std_uv, dtype=float).reshape(2)

    jacobian_uv = np.zeros((2, 2))
    for axis in range(2):
        step = np.zeros(2)
        step[axis] = PIXEL_STEP_PX
        jacobian_uv[:, axis] = (
            _ground_xy(pixel + step, rig, pose) - _ground_xy(pixel - step, rig, pose)
        ) / (2.0 * PIXEL_STEP_PX)

    rotvec = np.asarray(pose.rotvec_rad, dtype=float).reshape(3)
    jacobian_rot = np.zeros((2, 3))
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = ROT_STEP_RAD
        plus = _ground_xy(pixel, rig, replace(pose, rotvec_rad=tuple(rotvec + step)))
        minus = _ground_xy(pixel, rig, replace(pose, rotvec_rad=tuple(rotvec - step)))
        jacobian_rot[:, axis] = (plus - minus) / (2.0 * ROT_STEP_RAD)

    rot_cov = (
        np.zeros((3, 3))
        if pose.rot_cov is None
        else np.asarray(pose.rot_cov, dtype=float).reshape(3, 3)
    )
    covariance = (
        jacobian_uv @ np.diag(sigma**2) @ jacobian_uv.T
        + jacobian_rot @ rot_cov @ jacobian_rot.T
    )
    return (covariance + covariance.T) / 2.0
