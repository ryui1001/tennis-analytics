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

``measure_drift_track`` walks a whole static shot on a time grid, one
estimate per grid point against the shared anchor, and marks points it
cannot trust as failed instead of guessing them.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.io.video import frame_at, iter_frames_window
from tennis_analytics.video.shots import Shot

DRIFT_TARGET_HEIGHT = 720
MAX_CORNERS = 400
MIN_TRACKS = 12
MIN_INLIER_RATIO = 0.25
RANSAC_THRESHOLD_PX = 1.5
MAX_CENTER_DISPLACEMENT_PX = 64.0
MAX_ROTATION_DEG = 2.0
OUTLIER_TOLERANCE_PX = 16.0
"""How far one grid point's displacement may sit from its neighbours' median.

Within a calm shot a gimbal flex moves slowly, so a single grid point that
disagrees with both sides by more than this is a mis-tracking, not motion.
"""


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


@dataclass(frozen=True, eq=False)
class DriftSample:
    """One grid point of a static shot's drift track.

    ``matrix`` maps the anchor frame's pixels onto the grid frame's pixels,
    in input-frame pixels. ``ok`` is False when the point could not be
    trusted - the estimator refused it, or it disagreed with its neighbours -
    and such a point carries the identity matrix. It is never interpolated
    into its neighbours here; consumers decide what a gap means.
    """

    t_s: float
    matrix: np.ndarray
    ok: bool


def _center_displacement(matrix: np.ndarray, frame_shape: tuple[int, ...]) -> float:
    """Distance the frame centre travels under ``matrix`` (input pixels)."""
    height, width = frame_shape[:2]
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    dx = float(matrix[0, 0]) * cx + float(matrix[0, 1]) * cy + float(matrix[0, 2]) - cx
    dy = float(matrix[1, 0]) * cx + float(matrix[1, 1]) * cy + float(matrix[1, 2]) - cy
    return math.hypot(dx, dy)


def measure_drift_track(
    video_path: Path,
    shot: Shot,
    *,
    anchor_t: float | None = None,
    step_s: float = 0.3,
) -> list[DriftSample]:
    """Estimate the camera drift of every grid timestamp of a static shot.

    Frames are decoded sequentially across ``[shot.start_s, shot.end_s]``
    every ``step_s`` seconds and compared against one anchor frame - the
    shot's middle by default, because the pooled calibration fits that
    interval symmetrically and anchoring at the middle halves the largest
    displacement any single estimate must cover.

    A point the estimator refuses becomes ``ok=False`` with an identity
    matrix, and so does one whose centre displacement sits more than
    ``OUTLIER_TOLERANCE_PX`` from the median of its ``ok`` neighbours
    (itself included, indices +/- 1; a one-point window compares nothing).
    Refused estimates are never replaced by guesses.
    """
    if step_s <= 0.0:
        raise ValueError("step_s must be positive")
    if shot.end_s <= shot.start_s:
        return []

    anchor_time = (shot.start_s + shot.end_s) / 2.0 if anchor_t is None else anchor_t
    anchor_frame = frame_at(Path(video_path), float(anchor_time))

    samples: list[DriftSample] = []
    displacements: list[float | None] = []
    for timestamp, frame in iter_frames_window(
        Path(video_path), start_s=shot.start_s, stop_s=shot.end_s, step_s=step_s
    ):
        try:
            matrix = estimate_drift(anchor_frame, frame)
        except ValueError:
            samples.append(DriftSample(t_s=timestamp, matrix=np.eye(3), ok=False))
            displacements.append(None)
        else:
            samples.append(DriftSample(t_s=timestamp, matrix=matrix, ok=True))
            displacements.append(_center_displacement(matrix, frame.shape))

    trusted_flags: list[bool] = []
    for index, (sample, value) in enumerate(zip(samples, displacements, strict=True)):
        if not sample.ok or value is None:
            trusted_flags.append(False)
            continue
        median = _neighbour_median(displacements, index)
        trusted_flags.append(median is None or abs(value - median) <= OUTLIER_TOLERANCE_PX)
    return [
        sample if (not sample.ok or trusted) else DriftSample(sample.t_s, sample.matrix, False)
        for sample, trusted in zip(samples, trusted_flags, strict=True)
    ]


def _neighbour_median(displacements: list[float | None], index: int) -> float | None:
    """Median centre displacement of the ``ok`` samples within +/-1 index.

    ``None`` when fewer than two samples (self included) carry a value, so
    an isolated point is never judged against nobody.
    """
    window = [
        value
        for value in displacements[max(0, index - 1) : index + 2]
        if value is not None
    ]
    if len(window) < 2:
        return None
    return float(np.median(window))
