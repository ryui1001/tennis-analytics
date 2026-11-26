"""Deprecated by tennis_analytics.court.trajectory (S1 v2).

The 4-DoF partial-affine drift could not follow perspective change and snapped
back at ``ok=False`` boundaries; the per-frame rotation track replaces it.
This module is kept only so the existing tests guard the old behaviour.

Sub-pixel camera drift between a static shot's anchor frame and any frame.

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

import itertools
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.io.video import frame_at, iter_frames_window
from tennis_analytics.video.motion import to_working_gray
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

COARSE_STRIDE_S = 3.0
"""Grid spacing of the coarse pre-pass that decides where interpolation is safe."""

COARSE_MIN_POINTS = 20
"""Tracks with no more grid points than this are measured one by one: the
coarse pass adds seeks without saving a meaningful number of decodes."""

COARSE_MAX_CORNER_PX = 0.6
"""At 1920 px width, the largest corner disagreement two trusted coarse
samples may have for the interval between them to be interpolated instead of
decoded. Scaled linearly with frame width."""



def _prepare_anchor(anchor_frame: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Downscale the anchor and detect its corners once for a whole track.

    Returns ``(anchor_gray, factor, corners)`` for
    :func:`_estimate_drift_from_prepared`. Raises ``ValueError`` when the
    frame is unusable or carries too few trackable features.
    """
    anchor, factor = to_working_gray(anchor_frame, "anchor_frame", DRIFT_TARGET_HEIGHT)
    corners = cv2.goodFeaturesToTrack(
        anchor, maxCorners=MAX_CORNERS, qualityLevel=0.01, minDistance=15
    )
    if corners is None or len(corners) < MIN_TRACKS:
        raise ValueError("not enough trackable features to estimate drift")
    return anchor, factor, corners


def _estimate_drift_from_prepared(
    anchor_gray: np.ndarray,
    factor: float,
    corners: np.ndarray,
    anchor_shape: tuple[int, ...],
    frame: np.ndarray,
) -> np.ndarray:
    """Estimate the motion from a prepared anchor onto ``frame``.

    Same contract as :func:`estimate_drift`; only the anchor-side resize
    and corner detection are already done. ``anchor_shape`` is the input
    anchor frame's shape, needed to judge displacement in input pixels.
    """
    if frame.shape != anchor_shape:
        raise ValueError("frames must have the same shape")
    current, _ = to_working_gray(frame, "frame", DRIFT_TARGET_HEIGHT)

    nxt, status, _ = cv2.calcOpticalFlowPyrLK(
        anchor_gray, current, corners, None, winSize=(21, 21), maxLevel=3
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

    max_disp = max(MAX_CENTER_DISPLACEMENT_PX, 0.06 * anchor_shape[1])
    if _center_displacement(matrix, anchor_shape) > max_disp:
        raise ValueError("estimated drift exceeds the trustable displacement")
    if abs(math.degrees(math.atan2(float(matrix[1, 0]), float(matrix[0, 0])))) > MAX_ROTATION_DEG:
        raise ValueError("estimated drift rotation exceeds the trustable range")
    return matrix.astype(float)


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
    anchor_gray, factor, corners = _prepare_anchor(anchor_frame)
    return _estimate_drift_from_prepared(
        anchor_gray, factor, corners, anchor_frame.shape, frame
    )


_DEFAULT_ESTIMATE_DRIFT = estimate_drift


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

    On a dense grid (more than ``COARSE_MIN_POINTS`` points at a step under
    1.5 s) the track first runs a coarse pass every ``COARSE_STRIDE_S``:
    where two trusted coarse samples agree at every frame corner to within
    ``COARSE_MAX_CORNER_PX`` (scaled by width), the camera held still across
    the interval and its intermediate matrices are interpolated without
    decoding; anywhere they disagree, every fine grid point of that interval
    is measured as before.
    """
    if step_s <= 0.0:
        raise ValueError("step_s must be positive")
    if shot.end_s <= shot.start_s:
        return []

    anchor_time = (shot.start_s + shot.end_s) / 2.0 if anchor_t is None else anchor_t
    anchor_frame = frame_at(Path(video_path), float(anchor_time))
    use_custom_estimator = estimate_drift is not _DEFAULT_ESTIMATE_DRIFT
    # The anchor never changes across the track, so its resize and corner
    # detection run once here instead of once per grid frame. An anchor the
    # estimator refuses makes every grid point a failed sample, exactly as
    # the per-frame refusal did before.
    prepared: tuple[np.ndarray, float, np.ndarray] | None = None
    if not use_custom_estimator:
        try:
            prepared = _prepare_anchor(anchor_frame)
        except ValueError:
            prepared = None

    def estimate_one(frame: np.ndarray) -> np.ndarray:
        if use_custom_estimator:
            return estimate_drift(anchor_frame, frame)
        if prepared is None:
            raise ValueError("anchor frame carries no trackable features")
        anchor_gray, factor, corners = prepared
        return _estimate_drift_from_prepared(
            anchor_gray, factor, corners, anchor_frame.shape, frame
        )

    k_min = math.ceil((shot.start_s - 1e-9) / step_s)
    k_max = math.floor((shot.end_s + 1e-9) / step_s)
    grid_count = k_max - k_min + 1
    coarse_stride = max(1, round(COARSE_STRIDE_S / step_s))
    use_coarse = (
        grid_count > COARSE_MIN_POINTS
        and step_s < 1.5
        and coarse_stride < grid_count
    )

    measured: dict[int, tuple[float, np.ndarray, float]] = {}
    failed: set[int] = set()

    def record(k: int, timestamp: float, frame: np.ndarray) -> None:
        try:
            matrix = estimate_one(frame)
        except ValueError:
            failed.add(k)
        else:
            measured[k] = (timestamp, matrix, _center_displacement(matrix, frame.shape))

    def measure_fine_run(first_k: int, last_k: int) -> None:
        for timestamp, frame in iter_frames_window(
            Path(video_path),
            start_s=first_k * step_s,
            stop_s=last_k * step_s,
            step_s=step_s,
        ):
            record(round(timestamp / step_s), timestamp, frame)

    if not use_coarse:
        # The sequential pass, exactly as it always ran: every yielded frame
        # is measured and keeps its own timestamp.
        samples: list[DriftSample] = []
        displacements: list[float | None] = []
        for timestamp, frame in iter_frames_window(
            Path(video_path), start_s=shot.start_s, stop_s=shot.end_s, step_s=step_s
        ):
            try:
                matrix = estimate_one(frame)
            except ValueError:
                samples.append(DriftSample(t_s=timestamp, matrix=np.eye(3), ok=False))
                displacements.append(None)
            else:
                samples.append(DriftSample(t_s=timestamp, matrix=matrix, ok=True))
                displacements.append(_center_displacement(matrix, frame.shape))
    else:
        coarse_step = coarse_stride * step_s
        coarse_seen: list[int] = []
        for timestamp, frame in iter_frames_window(
            Path(video_path), start_s=shot.start_s, stop_s=shot.end_s, step_s=coarse_step
        ):
            k = round(timestamp / step_s)
            record(k, timestamp, frame)
            coarse_seen.append(k)
        corner_budget = COARSE_MAX_CORNER_PX * anchor_frame.shape[1] / 1920.0
        pending: list[int] = []
        if coarse_seen:
            pending.extend(range(k_min, coarse_seen[0]))
            for a, b in itertools.pairwise(coarse_seen):
                entry_a = measured.get(a)
                entry_b = measured.get(b)
                if (
                    entry_a is not None
                    and entry_b is not None
                    and _corner_displacement(entry_a[1], entry_b[1], anchor_frame.shape)
                    <= corner_budget
                ):
                    for k in range(a + 1, b):
                        weight = (k - a) / (b - a)
                        matrix = (1.0 - weight) * entry_a[1] + weight * entry_b[1]
                        measured[k] = (
                            k * step_s,
                            matrix,
                            _center_displacement(matrix, anchor_frame.shape),
                        )
                else:
                    pending.extend(range(a + 1, b))
            pending.extend(range(coarse_seen[-1] + 1, k_max + 1))
        else:
            pending.extend(range(k_min, k_max + 1))
        for first_k, last_k in _runs(sorted(set(pending))):
            measure_fine_run(first_k, last_k)

        samples = []
        displacements = []
        for k in range(k_min, k_max + 1):
            entry = measured.get(k)
            if entry is not None:
                timestamp, matrix, displacement = entry
                samples.append(DriftSample(t_s=timestamp, matrix=matrix, ok=True))
                displacements.append(displacement)
            elif k in failed:
                samples.append(DriftSample(t_s=k * step_s, matrix=np.eye(3), ok=False))
                displacements.append(None)
            # else: the decode never reached this point (the video ended) -
            # the track stops where the frames do, as the sequential pass did.

    outlier_tol = max(OUTLIER_TOLERANCE_PX, 0.015 * anchor_frame.shape[1])
    trusted_flags = _mark_outliers(samples, displacements, tolerance_px=outlier_tol)
    return [
        sample if (not sample.ok or trusted) else DriftSample(sample.t_s, np.eye(3), False)
        for sample, trusted in zip(samples, trusted_flags, strict=True)
    ]


def _corner_displacement(
    matrix_a: np.ndarray, matrix_b: np.ndarray, frame_shape: tuple[int, ...]
) -> float:
    """The largest distance any frame corner travels from A's map onto B's."""
    height, width = frame_shape[:2]
    corners = np.array(
        [[0.0, 0.0], [width - 1.0, 0.0], [0.0, height - 1.0], [width - 1.0, height - 1.0]]
    )
    mapped_a = corners @ matrix_a[:2, :2].T + matrix_a[:2, 2]
    mapped_b = corners @ matrix_b[:2, :2].T + matrix_b[:2, 2]
    return float(np.max(np.linalg.norm(mapped_a - mapped_b, axis=1)))


def _runs(indices: list[int]) -> list[tuple[int, int]]:
    """Group sorted indices into contiguous ``(first, last)`` runs."""
    runs: list[list[int]] = []
    for index in indices:
        if runs and index == runs[-1][1] + 1:
            runs[-1][1] = index
        else:
            runs.append([index, index])
    return [(first, last) for first, last in runs]


def _mark_outliers(
    samples: list[DriftSample],
    displacements: list[float | None],
    *,
    tolerance_px: float = OUTLIER_TOLERANCE_PX,
) -> list[bool]:
    """Flag each sample as trusted or a mis-tracking against its neighbours."""
    trusted_flags: list[bool] = []
    for index, (sample, value) in enumerate(zip(samples, displacements, strict=True)):
        if not sample.ok or value is None:
            trusted_flags.append(False)
            continue
        median = _neighbour_median(displacements, index)
        trusted_flags.append(median is None or abs(value - median) <= tolerance_px)
    return trusted_flags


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
