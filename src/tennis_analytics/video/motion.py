"""Lightweight global motion estimation between two video frames.

Frames are downscaled to ``TARGET_HEIGHT`` and tracked with corner
detection plus Lucas-Kanade optical flow, then a robust partial-affine
fit yields translation and scale in a few milliseconds per pair.
"""

import math

import cv2
import numpy as np

TARGET_HEIGHT = 360
MAX_CORNERS = 400
QUALITY_LEVEL = 0.01
MIN_DISTANCE = 15
MIN_TRACKS = 8
RANSAC_THRESHOLD_PX = 2.0
SCALE_WEIGHT = 100.0


def to_working_gray(frame: np.ndarray, label: str, target_height: int) -> tuple[np.ndarray, float]:
    """Convert a BGR or grayscale frame to grayscale downscaled to ``target_height``.

    Returns the working image and the downscale factor (target height /
    source height); factors below one are left unscaled. Shared with
    :mod:`tennis_analytics.video.drift`, which works at its own height.
    """
    if frame.ndim == 2:
        gray = frame
    elif frame.ndim == 3 and frame.shape[2] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"{label} must be a grayscale or 3-channel BGR array")
    if frame.dtype != np.uint8:
        raise ValueError(f"{label} must be uint8")
    factor = target_height / frame.shape[0] if frame.shape[0] > target_height else 1.0
    if factor != 1.0:
        width = max(1, round(frame.shape[1] * factor))
        gray = cv2.resize(gray, (width, target_height), interpolation=cv2.INTER_AREA)
    return gray, factor


def estimate_motion(prev_frame: np.ndarray, curr_frame: np.ndarray) -> tuple[float, float, float]:
    """Estimate global camera motion between two frames.

    Returns ``(dx, dy, ds)``: the displacement of the image centre in
    input-frame pixels and the relative scale change (factor minus one).

    Raises ``ValueError`` when the frames are unusable or carry too few
    trackable features for a trustworthy estimate. It never guesses.
    """
    if prev_frame.shape != curr_frame.shape:
        raise ValueError("frames must have the same shape")
    prev, factor = to_working_gray(prev_frame, "prev_frame", TARGET_HEIGHT)
    curr, _ = to_working_gray(curr_frame, "curr_frame", TARGET_HEIGHT)

    corners = cv2.goodFeaturesToTrack(
        prev, maxCorners=MAX_CORNERS, qualityLevel=QUALITY_LEVEL, minDistance=MIN_DISTANCE
    )
    if corners is None or len(corners) < MIN_TRACKS:
        raise ValueError("not enough trackable features to estimate motion")

    nxt, status, _ = cv2.calcOpticalFlowPyrLK(prev, curr, corners, None)
    keep = status.reshape(-1) == 1
    prev_pts, curr_pts = corners[keep], nxt[keep]
    if len(prev_pts) < MIN_TRACKS:
        raise ValueError("not enough tracked points to estimate motion")

    matrix, inliers = cv2.estimateAffinePartial2D(
        prev_pts, curr_pts, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_THRESHOLD_PX
    )
    if matrix is None or inliers is None or int(inliers.sum()) < MIN_TRACKS:
        raise ValueError("global affine fit did not converge")

    scale = math.hypot(float(matrix[0, 0]), float(matrix[1, 0]))
    height, width = prev.shape
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    dx = float(matrix[0, 0] * cx + matrix[0, 1] * cy + matrix[0, 2]) - cx
    dy = float(matrix[1, 0] * cx + matrix[1, 1] * cy + matrix[1, 2]) - cy
    return (dx / factor, dy / factor, scale - 1.0)


def motion_magnitude(dx: float, dy: float, ds: float, *, scale_weight: float = SCALE_WEIGHT) -> float:
    """Combine translation and scale change into one non-negative score.

    The scale change is expressed in pixel-equivalents by ``scale_weight``
    so a static-shot threshold can treat translation and zoom together.
    """
    return math.hypot(dx, dy, ds * scale_weight)
