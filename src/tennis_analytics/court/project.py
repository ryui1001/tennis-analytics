"""The one funnel between image pixels and court metres, distortion included.

Every conversion must carry the calibration's ``k1`` and ``image_shape``: the
bare :mod:`tennis_analytics.court.homography` functions convert as if nothing
was distorted when those are missing, so calling them from outside this
module (or the ``court`` package that fits them) is how silent pixel-to-metre
bugs are born.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.homography import court_to_image, image_to_court, undistort_points
from tennis_analytics.court.rig import (
    MIN_CAMERA_DEPTH_M,
    FrameCameraPose,
    SegmentRig,
    intrinsic_matrix,
    rodrigues_to_matrix,
)

# The height range a standing adult player can have: outside it the head pixel
# does not belong to an upright person at that foot, and the answer is no estimate.
STATURE_MIN_M = 1.20
STATURE_MAX_M = 2.15


def to_court_meters(cal: Calibration, pts_px: np.ndarray) -> np.ndarray:
    """Convert image pixels to court metres through ``(H, k1, image_shape)``."""
    return _convert(pts_px, lambda pts: image_to_court(
        cal.H, pts, k1=cal.k1, image_shape=tuple(cal.image_shape)
    ))


def to_image_pixels(
    cal: Calibration,
    pts_m: np.ndarray,
    *,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Convert court metres to image pixels through ``(H, k1)``.

    ``image_shape`` only overrides the distortion centre when drawing onto a
    frame whose size differs from the calibrated one.
    """
    shape = tuple(image_shape) if image_shape is not None else tuple(cal.image_shape)
    return _convert(pts_m, lambda pts: court_to_image(
        cal.H, pts, k1=cal.k1, image_shape=shape
    ))


def _convert(points: np.ndarray, forward: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    single = pts.ndim == 1
    if single:
        pts = pts.reshape(1, 2)
    result = forward(pts)
    return result[0] if single else result


def estimate_stature_3d_m(
    foot_xy_m: tuple[float, float],
    top_uv_px: tuple[float, float],
    rig: SegmentRig,
    pose: FrameCameraPose,
) -> float | None:
    """Return the standing height in metres that puts a head at ``top_uv_px``.

    Perspective is the whole reason this needs the rig: the same head pixel
    means a child over the near baseline and an adult over the far one. Given
    the foot on the ground, the body is the vertical line through it, and the
    height is read off in closed form. Writing the head as ``P(h) = foot + h
    e_z``, its camera coordinates are ``a + h b`` with ``a = R (foot - C)`` and
    ``b = R e_z``, so ``v(h) = cy + fy (a_y + h b_y) / (a_z + h b_z)`` is a
    ratio of two linear functions of ``h`` and inverts in one step.

    ``None`` means the head pixel cannot be an upright person at that foot:
    the foot is behind the camera, the pixel is not finite, or the height it
    implies falls outside :data:`STATURE_MIN_M`..:data:`STATURE_MAX_M`.
    """
    top = np.asarray(top_uv_px, dtype=float).reshape(2)
    if not np.isfinite(top).all():
        return None
    ideal = undistort_points(top.reshape(1, 2), rig.k1, tuple(rig.image_shape))[0]

    R = rodrigues_to_matrix(pose.rotvec_rad)
    camera = np.asarray(rig.camera_pos_m, dtype=float)
    foot = np.array([float(foot_xy_m[0]), float(foot_xy_m[1]), 0.0])
    foot_in_camera = R @ (foot - camera)
    if foot_in_camera[2] <= MIN_CAMERA_DEPTH_M:
        return None

    K = intrinsic_matrix(rig, pose)
    focal_y, centre_y = float(K[1, 1]), float(K[1, 2])
    up_in_camera = R[:, 2]
    delta_v = float(ideal[1]) - centre_y
    denominator = delta_v * up_in_camera[2] - focal_y * up_in_camera[1]
    if abs(denominator) < 1e-12:
        return None
    height = (focal_y * foot_in_camera[1] - delta_v * foot_in_camera[2]) / denominator
    if not np.isfinite(height) or not STATURE_MIN_M <= height <= STATURE_MAX_M:
        return None
    return float(height)
