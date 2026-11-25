"""1 Hz coarse scan, segment discovery and the shared-rig bundle adjustment
(S1 v2, Task 4).

A segment is one camera setup held for a while: the tripod stands still, the
operator only turns the head. Finding segments means answering two questions
over a whole video at 1 Hz, and answering them from the right evidence:

* **hard cuts** (a camera switch, a replay insert) split the video. They are
  read from a downscaled colour-histogram difference *combined* with an
  edge-structure difference — a cut changes both what colours are on frame and
  where the structure sits;
* **camera motion is not a cut**. A pan or a handheld shake keeps the same
  colours and nearly the same structure, so the court stays one continuous
  segment exactly as it should (the old ``shots.py`` split on motion and lost
  the far half of every panned rally);
* a **court absence** of ``max_absent_gap_s`` or more separates segments; a
  shorter flicker — a player walking in front, a momentary blur — is bridged.

The scan decodes the video once, sequentially, through
:func:`iter_frames_window`: each 1 Hz frame feeds the cut signature and the
chunk's initializer window at the same time. Once a chunk holds a valid lock
— a ``(rig, pose)`` from ``initializer.propose`` — later frames are confirmed
through :func:`measure_corridor_profiles` in milliseconds instead of paying
for another propose; only a failed check (court lost or panned far away) or a
chunk without a lock runs the initializer again. No random seeking.

Once a segment is known, :func:`refine_segment_rig` ties up to ``M`` anchor
frames to *one* physical rig: the shared variables are the camera position
``C_seg``, the base log-focal ``log f0`` and the distortion ``k1``; each anchor
keeps only its own rotation (and, with ``allow_zoom``, its own zoom under a
sum-zero regulariser). The residuals are the 1D corridor sub-pixel offsets of
all ten markings in all anchor frames, and the Jacobian's block structure is
handed to ``least_squares`` as ``jac_sparsity`` so the solve stays in the
hundreds of milliseconds. Because every anchor votes on the same ``C_seg``,
the low-angle "camera height vs tilt" knot — hopeless on one frame — comes
out tight.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from tennis_analytics.court.geometry import court_markings_3d
from tennis_analytics.court.initializers import CourtInitializer
from tennis_analytics.court.ridge import measure_corridor_profiles
from tennis_analytics.court.rig import (
    FOCAL_SCAN_FRACTIONS,
    MAX_CAMERA_HEIGHT_M,
    MIN_CAMERA_HEIGHT_M,
    FrameCameraPose,
    SegmentRig,
    project_points_3d,
)
from tennis_analytics.io.video import iter_frames_window, probe

# Coarse-scan grid and segment assembly.
COARSE_STEP_S = 1.0
MAX_ABSENT_GAP_S = 3.0
WINDOW_SAMPLES = 3
STRIDE_SAMPLES = 1

# Hard-cut gate: the colour histogram must disagree *and* the edge structure
# must move. Either alone fires on pans, flashes and players.
CUT_HIST_CORREL_MAX = 0.5
CUT_EDGE_DIFF_MIN = 0.5
SIGNATURE_WIDTH_PX = 160
HIST_BINS = (8, 8)

# Active-lock fast path. Confirming one frame against the chunk's current
# (rig, pose) through the corridor costs milliseconds, so a locked chunk
# re-runs the seconds-costing initializer only when that check fails.
LOCK_CHECK_HALF_WINDOW_PX = 24
LOCK_CHECK_MIN_MEAN_SUPPORT = 0.40

# Bundle adjustment.
MAX_ANCHORS = 16
BA_ITERATIONS = 2
HUBER_F_SCALE = 1.5
MIN_ANCHOR_SUPPORT = 0.05
# The per-anchor zooms are only defined up to their mean, which belongs to the
# shared focal, so sum log z_m = 0 is a gauge, not a soft preference: it has to
# be stiff enough that the data cannot pull it. At 30 the sum settled at 2.5e-3;
# at 1000 it lands near 1e-5 without moving any other variable.
ZOOM_SUM_WEIGHT = 1000.0
MAX_NFEV = 200
# Every round after the first narrows the corridor by this divisor, so a sample
# cannot answer for a neighbouring line a few pixels away once the rig is close.
FINE_WINDOW_DIVISOR = 3
FINE_WINDOW_MIN_PX = 4
# Absolute finite-difference steps, one per variable kind. The corridor
# sampler works in float32, so scipy's default ~1e-8 steps leave every
# sampled profile bit-identical and the Jacobian comes back exactly zero;
# these move a predicted line by ~0.1 px, far above that floor yet small
# against the curvature.
FD_STEP_M = 2e-3
FD_STEP_LOG_FOCAL = 1e-4
FD_STEP_K1 = 2e-3
FD_STEP_ROT_RAD = 1e-4
# Variable scales: metres, log-pixels, distortion units, radians.
X_SCALE_SEG = (5.0, 5.0, 5.0, 0.05, 0.02)
X_SCALE_ROT = 0.02
X_SCALE_ZOOM = 0.01
K1_BOUND = 0.5
LOG_ZOOM_BOUND = 0.5
# A sparse Jacobian forces scipy's trust region onto the iterative `lsmr`
# solver, and its default 1e-8 tolerances stop long before the shallow focal
# and distortion directions: the strong position columns get a step, those two
# never move at all. Tightening the inner solve recovers them in a handful of
# iterations.
LSMR_ATOL = 1e-12
LSMR_BTOL = 1e-12
LSMR_MAXITER = 2000


@dataclass(frozen=True)
class RigSegment:
    """One continuous court-visible stretch of video and its rig starting point."""

    segment_id: int
    start_s: float
    end_s: float
    score: float
    rig_init: tuple[SegmentRig, FrameCameraPose] | None


# ---------------------------------------------------------------------------
# Hard-cut detection
# ---------------------------------------------------------------------------


def _to_gray(frame: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame)
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def _signature(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(colour histogram, edge map) of a frame, both downscaled and normalised."""
    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    height, width = frame.shape[:2]
    small_w = SIGNATURE_WIDTH_PX
    small_h = max(1, round(height * small_w / width))
    small = cv2.resize(frame, (small_w, small_h), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(HIST_BINS), [0, 180, 0, 256]).ravel()
    hist /= float(hist.sum()) + 1e-9

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 140).astype(np.float64).ravel() / 255.0
    return hist, edges


def _cut_between(
    first: tuple[np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray],
    *,
    hist_corr_max: float,
    edge_diff_min: float,
) -> bool:
    hist_corr = float(cv2.compareHist(first[0], second[0], cv2.HISTCMP_CORREL))
    if hist_corr >= hist_corr_max:
        return False  # same palette: a pan, a shake, a player — not a cut
    a, b = first[1], second[1]
    norms = float(np.linalg.norm(a)) * float(np.linalg.norm(b))
    edge_corr = float(a @ b) / norms if norms > 0.0 else 0.0
    return 1.0 - edge_corr > edge_diff_min


def _chunks_from_signatures(
    times: Sequence[float],
    signatures: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    hist_corr_max: float = CUT_HIST_CORREL_MAX,
    edge_diff_min: float = CUT_EDGE_DIFF_MIN,
) -> list[tuple[float, float]]:
    """Contiguous cut-free runs as inclusive ``(start_s, end_s)`` sample ranges."""
    if not times:
        return []
    chunks: list[tuple[float, float]] = []
    start = 0
    for index in range(1, len(times)):
        if _cut_between(
            signatures[index - 1],
            signatures[index],
            hist_corr_max=hist_corr_max,
            edge_diff_min=edge_diff_min,
        ):
            chunks.append((float(times[start]), float(times[index - 1])))
            start = index
    chunks.append((float(times[start]), float(times[-1])))
    return chunks


def split_hard_cuts(
    sampled_frames: Sequence[tuple[float, np.ndarray]],
    *,
    hist_corr_max: float = CUT_HIST_CORREL_MAX,
    edge_diff_min: float = CUT_EDGE_DIFF_MIN,
) -> list[tuple[float, float]]:
    """Split sampled frames into cut-free chunks by their time ranges.

    A chunk boundary fires only when the colour histogram correlation drops
    below ``hist_corr_max`` *and* the Canny edge structure moves by more than
    ``edge_diff_min``. A panning or handheld camera keeps both, so its court
    stays one chunk; a camera switch or replay insert changes both at once.
    """
    if not sampled_frames:
        return []
    times = [float(t) for t, _ in sampled_frames]
    signatures = [_signature(frame) for _, frame in sampled_frames]
    return _chunks_from_signatures(
        times, signatures, hist_corr_max=hist_corr_max, edge_diff_min=edge_diff_min
    )


# ---------------------------------------------------------------------------
# Segment discovery
# ---------------------------------------------------------------------------


def _segments_from_visibility(
    visible: dict[float, tuple[float, tuple[SegmentRig, FrameCameraPose]]],
    *,
    first_id: int,
    max_absent_gap_s: float,
) -> list[RigSegment]:
    """Group court-visible sample times into segments, bridging short gaps."""
    if not visible:
        return []
    times = sorted(visible)
    segments: list[RigSegment] = []

    def close(run: list[float]) -> None:
        best_t = max(run, key=lambda t: visible[t][0])
        score, rig_init = visible[best_t]
        segments.append(
            RigSegment(
                segment_id=first_id + len(segments),
                start_s=run[0],
                end_s=run[-1],
                score=float(score),
                rig_init=rig_init,
            )
        )

    run = [times[0]]
    for t in times[1:]:
        if t - run[-1] >= max_absent_gap_s:
            close(run)
            run = []
        run.append(t)
    close(run)
    return segments


def _record_window(
    initializer: CourtInitializer,
    window: Sequence[tuple[float, np.ndarray]],
    visible: dict[float, tuple[float, tuple[SegmentRig, FrameCameraPose]]],
) -> tuple[float, tuple[SegmentRig, FrameCameraPose]] | None:
    """Let one sliding window vote for the frames it shows a court on.

    A window that yields proposals credits every frame in it; a frame already
    claimed keeps whichever proposal scored higher. The credited proposal is
    returned as ``(score, rig_init)`` so the caller can hold it as the
    chunk's active lock; ``None`` when the window proposed nothing.
    """
    if not window:
        return None
    proposals = initializer.propose(list(window))
    if not proposals:
        return None
    best = max(proposals, key=lambda p: p.score)
    if best.rig_init is None:
        return None
    for t, _ in window:
        previous = visible.get(t)
        if previous is None or best.score > previous[0]:
            visible[t] = (float(best.score), best.rig_init)
    return float(best.score), best.rig_init


def _corridor_lock_holds(
    frame: np.ndarray,
    rig_init: tuple[SegmentRig, FrameCameraPose],
) -> bool:
    """True when the locked rig still explains where the lines are.

    A wide corridor tolerates a small tripod drift or a slow pan; a frame
    whose mean corridor support falls under ``LOCK_CHECK_MIN_MEAN_SUPPORT``
    has either lost the court or moved too far for the lock to still be
    trusted, and the chunk has to ask the initializer again.
    """
    rig, pose = rig_init
    measurements = measure_corridor_profiles(
        _to_gray(frame), rig, pose, half_window_px=LOCK_CHECK_HALF_WINDOW_PX
    )
    if not measurements:
        return False
    mean_support = float(np.mean([meas.support for meas in measurements]))
    return mean_support >= LOCK_CHECK_MIN_MEAN_SUPPORT


def discover_rig_segments(
    video: Path,
    initializer: CourtInitializer,
    *,
    coarse_step_s: float = COARSE_STEP_S,
    max_absent_gap_s: float = MAX_ABSENT_GAP_S,
    window_samples: int = WINDOW_SAMPLES,
    stride_samples: int = STRIDE_SAMPLES,
    hist_corr_max: float = CUT_HIST_CORREL_MAX,
    edge_diff_min: float = CUT_EDGE_DIFF_MIN,
) -> list[RigSegment]:
    """Scan a video at 1 Hz and return its court-visible rig segments.

    The video is decoded once, sequentially. Each sampled frame updates the
    cut signature — a cut closes the current chunk — and joins the chunk's
    sliding window of ``window_samples`` frames, advanced ``stride_samples``
    frames at a time; a window that yields proposals marks its whole span
    court-visible. Once a window hands back a valid ``(rig, pose)``, that
    becomes the chunk's active lock: every later frame is confirmed through
    :func:`measure_corridor_profiles` instead of ``initializer.propose``,
    and only a frame the corridor can no longer explain (court lost or
    panned far away) sends the window back to the initializer. Visible spans
    separated by ``max_absent_gap_s`` or more become separate segments,
    shorter gaps are bridged. Camera motion never splits a segment — only
    cuts and court absence do.
    """
    info = probe(video)
    segments: list[RigSegment] = []
    visible: dict[float, tuple[float, tuple[SegmentRig, FrameCameraPose]]] = {}
    window: deque[tuple[float, np.ndarray]] = deque()
    lock: tuple[float, tuple[SegmentRig, FrameCameraPose]] | None = None
    previous_signature: tuple[np.ndarray, np.ndarray] | None = None

    def close_chunk() -> None:
        nonlocal visible, lock
        _record_window(initializer, window, visible)
        segments.extend(
            _segments_from_visibility(
                visible, first_id=len(segments), max_absent_gap_s=max_absent_gap_s
            )
        )
        visible = {}
        window.clear()
        lock = None

    for t, frame in iter_frames_window(
        video, start_s=0.0, stop_s=info.duration_s, step_s=coarse_step_s
    ):
        signature = _signature(frame)
        if previous_signature is not None and _cut_between(
            previous_signature,
            signature,
            hist_corr_max=hist_corr_max,
            edge_diff_min=edge_diff_min,
        ):
            close_chunk()
        previous_signature = signature

        if lock is not None and _corridor_lock_holds(frame, lock[1]):
            previous = visible.get(float(t))
            if previous is None or lock[0] > previous[0]:
                visible[float(t)] = (lock[0], lock[1])
            window.clear()
            continue

        window.append((float(t), frame))
        if len(window) >= window_samples:
            credited = _record_window(initializer, window, visible)
            if credited is not None:
                lock = credited
            for _ in range(stride_samples):
                if window:
                    window.popleft()
    close_chunk()
    return segments


# ---------------------------------------------------------------------------
# Shared-rig bundle adjustment
# ---------------------------------------------------------------------------


def _jac_sparsity(
    n_anchors: int,
    n_markings: int,
    samples_per_line: int,
    allow_zoom: bool,
) -> np.ndarray:
    """Block sparsity of the bundle Jacobian.

    Row order is frame-major over the corridor measurements (anchor, marking,
    sample), so an anchor's ``n_markings * samples_per_line`` rows depend on
    the five shared rig columns and that anchor's own rotation (and zoom)
    columns — and on nobody else's. The optional last row is the sum-zero
    zoom regulariser, which couples only the zoom columns.
    """
    n_seg = 5
    n_rot = 3 * n_anchors
    n_zoom = n_anchors if allow_zoom else 0
    block = n_markings * samples_per_line
    rows = n_anchors * block + (1 if allow_zoom else 0)
    cols = n_seg + n_rot + n_zoom
    sparsity = np.zeros((rows, cols), dtype=bool)
    for anchor in range(n_anchors):
        anchor_rows = slice(anchor * block, (anchor + 1) * block)
        sparsity[anchor_rows, :n_seg] = True
        sparsity[anchor_rows, n_seg + 3 * anchor : n_seg + 3 * anchor + 3] = True
        if allow_zoom:
            sparsity[anchor_rows, n_seg + n_rot + anchor] = True
    if allow_zoom:
        sparsity[-1, n_seg + n_rot :] = True
    return sparsity


def _per_frame_support(
    measurements: Sequence, n_frames: int, n_markings: int
) -> list[float]:
    """Mean corridor support per frame from frame-major measurements."""
    totals = [0.0] * n_frames
    for meas in measurements:
        totals[meas.frame_index] += meas.support
    return [total / max(1, n_markings) for total in totals]


def _select_anchors(
    times: Sequence[float],
    supports: Sequence[float],
    max_anchors: int,
    min_anchor_support: float,
) -> list[int]:
    """Best-support frames, greedily spread over the segment's time span."""
    if max_anchors < 1:
        raise ValueError("max_anchors must be at least 1")
    order = sorted(range(len(times)), key=lambda i: -supports[i])
    span = float(times[-1]) - float(times[0]) if len(times) > 1 else 0.0
    spacing = 0.5 * span / max(max_anchors, 1)
    chosen: list[int] = []
    for index in order:
        if len(chosen) >= max_anchors or supports[index] < min_anchor_support:
            break
        if all(abs(times[index] - times[other]) > spacing for other in chosen):
            chosen.append(index)
    chosen.sort(key=lambda i: times[i])
    return chosen


def refine_segment_rig(
    frames: Sequence[tuple[float, np.ndarray]],
    rig_init: SegmentRig,
    pose_init: FrameCameraPose,
    *,
    max_anchors: int = MAX_ANCHORS,
    allow_zoom: bool = False,
    half_window_px: int = 16,
    samples_per_line: int = 24,
    ba_iterations: int = BA_ITERATIONS,
    min_anchor_support: float = MIN_ANCHOR_SUPPORT,
) -> tuple[SegmentRig, list[FrameCameraPose]]:
    """Bundle-adjust one shared rig against a segment's best anchor frames.

    ``frames`` are ``(t_s, gray or BGR)`` pairs from one segment; ``rig_init``
    and ``pose_init`` come from the segment's first-lock proposal. Up to
    ``max_anchors`` frames with the highest corridor support, spread over the
    time span, become anchors. The shared variables are ``(Cx, Cy, Cz,
    log f0, k1)``; every anchor adds its rotation vector and, when
    ``allow_zoom``, a log zoom tied to a zero sum. Each round measures the
    corridors once, folds every usable reading into a fixed observed point
    ``u_k + delta s_k * n_k``, and minimises its weighted normal offset from
    the projected marking — Huber (``f_scale=1.5``), with the Jacobian's block
    sparsity handed to ``least_squares`` so the finite differences stay
    cheap. Later rounds re-measure through a narrower corridor, which drops
    the samples that had been answering for a neighbouring line.

    Returns the refined rig and one refined pose per anchor (time-ordered),
    each carrying its final support and weighted corridor RMS. A segment whose
    frames no corridor supports comes back as ``(rig_init, [])`` — an honest
    "nothing to tie down", never a guess.
    """
    if not frames:
        return rig_init, []
    times = [float(t) for t, _ in frames]
    grays = [_to_gray(frame) for _, frame in frames]
    n_markings = len(court_markings_3d(include_net=True))

    init_poses = [replace(pose_init, t_s=t) for t in times]
    init_measurements = measure_corridor_profiles(
        np.stack(grays),
        rig_init,
        init_poses,
        half_window_px=half_window_px,
        samples_per_line=samples_per_line,
    )
    supports = _per_frame_support(init_measurements, len(frames), n_markings)
    anchors = _select_anchors(times, supports, max_anchors, min_anchor_support)
    if not anchors:
        return rig_init, []

    anchor_times = [times[i] for i in anchors]
    anchor_stack = np.stack([grays[i] for i in anchors])
    n_anchors = len(anchors)
    n_seg = 5
    rot_cols = 3 * n_anchors
    zoom_cols = n_anchors if allow_zoom else 0

    def unpack(theta: np.ndarray) -> tuple[SegmentRig, list[FrameCameraPose]]:
        cx, cy, cz, log_focal, k1 = (float(value) for value in theta[:n_seg])
        rig = replace(
            rig_init,
            camera_pos_m=(cx, cy, cz),
            base_focal_px=math.exp(log_focal),
            k1=k1,
        )
        poses: list[FrameCameraPose] = []
        for index, t_s in enumerate(anchor_times):
            rotvec = theta[n_seg + 3 * index : n_seg + 3 * index + 3]
            log_zoom = (
                float(theta[n_seg + rot_cols + index]) if allow_zoom else 0.0
            )
            poses.append(
                FrameCameraPose(
                    t_s=t_s,
                    segment_id=rig_init.segment_id,
                    rotvec_rad=tuple(float(value) for value in rotvec),
                    log_zoom=log_zoom,
                )
            )
        return rig, poses

    def freeze(
        measurements: Sequence,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Turn one corridor pass into fixed 2D line targets, anchor by anchor.

        Each usable sample's reading is folded into a single observed point
        ``u_k + delta s_k * n_k`` — where the line really is on the frame —
        and then held still while the solver moves the rig. Re-searching the
        corridor inside the solver instead would make the objective a step
        function: a half-pixel move can hand a sample to a neighbouring line,
        and the trust region then collapses without ever finding a descent
        direction. Unusable samples keep their row (so the Jacobian's block
        structure never changes) with zero weight.
        """
        block = n_markings * samples_per_line
        points = [np.empty((block, 3)) for _ in range(n_anchors)]
        targets = [np.empty((block, 2)) for _ in range(n_anchors)]
        normals = [np.empty((block, 2)) for _ in range(n_anchors)]
        weights = [np.zeros(block) for _ in range(n_anchors)]
        slots = [0] * n_anchors
        for meas in measurements:
            # The pass is frame-major, so a frame's markings arrive in order.
            start = slots[meas.frame_index]
            slots[meas.frame_index] += samples_per_line
            usable = np.isfinite(meas.deltas_px)
            delta = np.where(usable, meas.deltas_px, 0.0)
            stop = start + samples_per_line
            points[meas.frame_index][start:stop] = meas.points_xyz_m
            targets[meas.frame_index][start:stop] = np.nan_to_num(
                meas.pixels_uv + delta[:, np.newaxis] * meas.normals
            )
            normals[meas.frame_index][start:stop] = meas.normals
            weights[meas.frame_index][start:stop] = np.where(usable, meas.weights, 0.0)
        return points, targets, normals, weights

    def residuals(
        theta: np.ndarray,
        observations: tuple[list[np.ndarray], ...],
    ) -> np.ndarray:
        points, targets, normals, weights = observations
        rig, poses = unpack(theta)
        rows = []
        for pose, point, target, normal, weight in zip(
            poses, points, targets, normals, weights, strict=True
        ):
            pixels, _ = project_points_3d(point, rig, pose)
            rows.append(
                weight * np.sum((np.nan_to_num(pixels) - target) * normal, axis=1)
            )
        flat = np.concatenate(rows)
        if allow_zoom:
            zoom_sum = float(np.sum(theta[n_seg + rot_cols :]))
            flat = np.concatenate([flat, [ZOOM_SUM_WEIGHT * zoom_sum]])
        return flat

    width = rig_init.image_shape[1]
    lower = np.array(
        [
            -200.0,
            -200.0,
            MIN_CAMERA_HEIGHT_M,
            math.log(FOCAL_SCAN_FRACTIONS[0] * width),
            -K1_BOUND,
            *([-math.pi] * rot_cols),
            *([-LOG_ZOOM_BOUND] * zoom_cols),
        ]
    )
    upper = np.array(
        [
            200.0,
            200.0,
            MAX_CAMERA_HEIGHT_M,
            math.log(FOCAL_SCAN_FRACTIONS[1] * width),
            K1_BOUND,
            *([math.pi] * rot_cols),
            *([LOG_ZOOM_BOUND] * zoom_cols),
        ]
    )
    x_scale = np.array(
        [*X_SCALE_SEG, *([X_SCALE_ROT] * rot_cols), *([X_SCALE_ZOOM] * zoom_cols)]
    )
    x0 = np.array(
        [
            *rig_init.camera_pos_m,
            math.log(rig_init.base_focal_px),
            rig_init.k1,
            *[value for _ in range(n_anchors) for value in pose_init.rotvec_rad],
            *([0.0] * zoom_cols),
        ]
    )

    theta = np.clip(x0, lower, upper)
    fd_step = np.array(
        [
            FD_STEP_M,
            FD_STEP_M,
            FD_STEP_M,
            FD_STEP_LOG_FOCAL,
            FD_STEP_K1,
            *([FD_STEP_ROT_RAD] * rot_cols),
            *([FD_STEP_ROT_RAD] * zoom_cols),
        ]
    )
    sparsity = _jac_sparsity(n_anchors, n_markings, samples_per_line, allow_zoom)
    window = half_window_px
    for round_index in range(max(1, ba_iterations)):
        if round_index:
            # Coarse to fine: once the model sits within a pixel or two, a
            # narrower corridor can no longer lock onto a neighbouring line,
            # which is where the wide round's worst outliers come from. Each
            # round re-reads the corridors from the current model, so a sample
            # that answered for the wrong line last round gets a fresh, correct
            # reading now -- the schedule has to keep tightening for that.
            window = max(FINE_WINDOW_MIN_PX, window // FINE_WINDOW_DIVISOR)
        # scipy scales every finite difference by |x|, so a variable parked at
        # exactly zero -- k1 from a distortion-free start, a fresh zoom --
        # would get a zero step and a dead Jacobian column.
        theta = np.clip(np.where(np.abs(theta) < fd_step, fd_step, theta), lower, upper)
        rig_ref, poses_ref = unpack(theta)
        reference = measure_corridor_profiles(
            anchor_stack,
            rig_ref,
            poses_ref,
            half_window_px=window,
            samples_per_line=samples_per_line,
        )
        observations = freeze(reference)
        result = least_squares(
            lambda theta, fixed=observations: residuals(theta, fixed),
            theta,
            bounds=(lower, upper),
            x_scale=x_scale,
            jac_sparsity=sparsity,
            diff_step=fd_step / np.abs(theta),
            tr_options={"atol": LSMR_ATOL, "btol": LSMR_BTOL, "maxiter": LSMR_MAXITER},
            loss="huber",
            f_scale=HUBER_F_SCALE,
            max_nfev=MAX_NFEV,
        )
        theta = result.x

    rig_out, poses_out = unpack(theta)
    final_measurements = measure_corridor_profiles(
        anchor_stack,
        rig_out,
        poses_out,
        half_window_px=window,
        samples_per_line=samples_per_line,
    )
    block = n_markings * samples_per_line
    refined: list[FrameCameraPose] = []
    for index, pose in enumerate(poses_out):
        rows = np.concatenate(
            [
                np.where(
                    np.isfinite(meas.deltas_px), meas.weights * meas.deltas_px, np.nan
                )
                for meas in final_measurements[index * n_markings : (index + 1) * n_markings]
            ]
        )
        assert rows.size == block
        finite = rows[np.isfinite(rows)]
        rms = float(np.sqrt(np.mean(finite**2))) if finite.size else 0.0
        support = float(
            np.mean([meas.support for meas in final_measurements[index * n_markings : (index + 1) * n_markings]])
        )
        refined.append(replace(pose, support=support, reproj_error_px=rms))
    return rig_out, refined
