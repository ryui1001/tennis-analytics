"""Sub-pixel camera drift between a static shot's anchor frame and any frame.

Unlike :mod:`tennis_analytics.video.motion`, which scores adjacent samples for
shot detection, every estimate here is measured against the *anchor* so
per-pair errors cannot accumulate. Frames are downscaled to
``DRIFT_TARGET_HEIGHT`` (twice the shot detector's working height, because a
1 px acceptance threshold on 4K leaves little room for 6x downscaling),
tracked with corners plus Lucas-Kanade flow, and fitted robustly as a
partial affine: within a static shot the camera translates, rotates a
fraction of a degree and zooms imperceptibly, and a full homography would
just chase noise. Moving players are outliers the RANSAC fit rejects.
"""

import math

import cv2
import numpy as np

DRIFT_TARGET_HEIGHT = 720
MAX_CORNERS = 400
MIN_TRACKS = 12
MIN_INLIER_RATIO = 0.25
RANSAC_THRESHOLD_PX = 1.5
MAX_CENTER_DISPLACEMENT_PX = 64.0
MAX_ROTATION_DEG = 2.0


def _to_working_gray(frame: np.ndarray, label: str) -> tuple[np.ndarray, float]:
    """Convert a BGR or grayscale frame to grayscale downscaled to the target.

    Returns the working image and the downscale factor (target height /
    source height); factors below one are left unscaled.
    """
    if frame.ndim == 2:
        gray = frame
    elif frame.ndim == 3 and frame.shape[2] == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError(f"{label} must be a grayscale or 3-channel BGR array")
    if frame.dtype != np.uint8:
        raise ValueError(f"{label} must be uint8")
    factor = DRIFT_TARGET_HEIGHT / frame.shape[0] if frame.shape[0] > DRIFT_TARGET_HEIGHT else 1.0
    if factor != 1.0:
        width = max(1, round(frame.shape[1] * factor))
        gray = cv2.resize(gray, (width, DRIFT_TARGET_HEIGHT), interpolation=cv2.INTER_AREA)
    return gray, factor


def estimate_drift(anchor_frame: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """Estimate the camera motion from ``anchor_frame`` to ``frame``.

    Returns the 3x3 partial affine that maps a point of the anchor image
    onto the same scene point of ``frame``, in *input-frame* pixels.

    Raises ``ValueError`` when the frames are unusable, carry too few
    trackable or inlier points, disagree beyond ``MIN_INLIER_RATIO``, move
    the image centre further than ``MAX_CENTER_DISPLACEMENT_PX`` (inside a
    static shot such a jump is a mis-tracking, not the camera), or rotate
    more than ``MAX_ROTATION_DEG``. It never guesses.
    """
    if anchor_frame.shape != frame.shape:
        raise ValueError("frames must have the same shape")
    anchor, factor = _to_working_gray(anchor_frame, "anchor_frame")
    current, _ = _to_working_gray(frame, "frame")

    corners = cv2.goodFeaturesToTrack(
        anchor, maxCorners=MAX_CORNERS, qualityLevel=0.01, minDistance=15
    )
    if corners is None or len(corners) < MIN_TRACKS:
        raise ValueError("not enough trackable features to estimate drift")

    nxt, status, _ = cv2.calcOpticalFlowPyrLK(
        anchor, current, corners, None, winSize=(21, 21), maxLevel=3
    )
    keep = status.reshape(-1) == 1
    prev_pts, curr_pts = corners[keep], nxt[keep]
    if len(prev_pts) < MIN_TRACKS:
        raise ValueError("not enough tracked points to estimate drift")

    matrix, inliers = cv2.estimateAffinePartial2D(
        prev_pts, curr_pts, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_THRESHOLD_PX
    )
    if matrix is None or inliers is None or int(inliers.sum()) < MIN_TRACKS:
        raise ValueError("global affine fit did not converge")
    if int(inliers.sum()) / len(prev_pts) < MIN_INLIER_RATIO:
        raise ValueError("too few tracks agree with the global fit")

    matrix = np.vstack([matrix, [0.0, 0.0, 1.0]])
    # Undo the working-scale similarity about the origin: with
    # S = diag(factor, factor, 1), an input-pixel map is S^-1 @ M @ S.
    if factor != 1.0:
        scale_to_input = np.array([[1.0 / factor, 0.0, 0.0], [0.0, 1.0 / factor, 0.0], [0.0, 0.0, 1.0]])
        scale_to_working = np.array([[factor, 0.0, 0.0], [0.0, factor, 0.0], [0.0, 0.0, 1.0]])
        matrix = scale_to_input @ matrix @ scale_to_working

    height, width = anchor_frame.shape[:2]
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    dx = float(matrix[0, 0] * cx + matrix[0, 1] * cy + matrix[0, 2]) - cx
    dy = float(matrix[1, 0] * cx + matrix[1, 1] * cy + matrix[1, 2]) - cy
    if math.hypot(dx, dy) > MAX_CENTER_DISPLACEMENT_PX:
        raise ValueError("estimated drift exceeds the trustable displacement")
    if abs(math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0])))) > MAX_ROTATION_DEG:
        raise ValueError("estimated drift rotation exceeds the trustable range")
    return matrix.astype(float)
