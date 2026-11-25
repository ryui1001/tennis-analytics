"""Chroma-independent white-line ridge extraction and perspective-consistent
1D corridor measurement (S1 v2, Task 2).

``lines.court_line_mask`` recognises the court as its single strongest
chromatic region, so a sand-clay surface, a backlight that washes the white
out, or a net band that splits the court in two (``sample4-low``) takes the
far baseline's lines down with it. This module replaces that colour gate with
two chroma-independent primitives:

* :func:`white_ridge_mask` — a symmetric positive-contrast ridge response at
  three line-width scales. A pixel responds only when it is brighter than
  both of its vertical neighbours or both of its horizontal ones, so a wide
  flat white area (sky, a banner) or a one-sided step edge scores zero, and
  only thin white tape flanked by darker background — a painted line or the
  net's top tape — stands out;
* :func:`measure_corridor_profiles` — for every projected 3D marking, sample
  the brightness profile along the image-space normal at each predicted
  sample point, match-filter it against the predicted apparent line width,
  and report the sub-pixel offset between the line the frame shows and the
  line the rig predicts.

Corridor sampling runs through ``torch.nn.functional.grid_sample`` when the
batch is large enough to pay for the GPU round trip and CUDA is available,
and through ``cv2.remap`` otherwise; both paths must agree to float32 noise,
because the bundle adjustment and the tracker feed identical measurements
through whichever one the machine offers.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from tennis_analytics.court.geometry import court_markings_3d, sample_segment_3d
from tennis_analytics.court.rig import FrameCameraPose, SegmentRig, project_points_3d

# Ridge half-offsets in pixels, scaled to the frame width against a 1920px
# reference: 2 px catches the hairline far lines, 8 px the near ones.
RIDGE_TAUS_PX = (2, 4, 8)
RIDGE_MIN_RESPONSE = 14.0
RIDGE_CHROMA_MAX = 26.0
RIDGE_MIN_LIGHTNESS = 95.0

# Apparent line widths the corridor filter accepts, in pixels: below 1.2 a
# line is a single noisy pixel, above 14 the corridor could not hold it.
MIN_APPARENT_WIDTH_PX = 1.2
MAX_APPARENT_WIDTH_PX = 14.0
# A player bbox keeps its corridor away from this much margin, in pixels.
BBOX_INFLATE_PX = 4.0
# Below this batch size the GPU round trip costs more than it saves.
TORCH_MIN_BATCH = 8
# Frames per grid_sample call: a 2160p frame is ~18 MB in float32 and the
# grid and output scale with it, so the whole batch must never sit on the GPU
# at once — one chunk at a time keeps VRAM flat however long the segment is.
TORCH_CHUNK_FRAMES = 16
# Peak match-filter response, in grey levels, that earns full weight.
PEAK_FULL_TRUST_GREY_LEVELS = 40.0
# Half-length of the 3D probe that turns a marking into image tangents.
TANGENT_PROBE_M = 0.05


def white_ridge_mask(frame_bgr: np.ndarray) -> np.ndarray:
    """Return a 0/255 ``uint8`` mask of thin white tape in a BGR frame.

    The response at scale ``tau`` is

    ``max(min(L(v,u) - L(v-tau,u), L(v,u) - L(v+tau,u)),
          min(L(v,u) - L(v,u-tau), L(v,u) - L(v,u+tau)))``

    and the mask keeps pixels where the maximum over the scales clears
    ``RIDGE_MIN_RESPONSE``. Taking the ``min`` of the two sides is what makes
    this chroma-independent *and* blob-proof: a wide white area is as bright
    as its own centre, so its response is zero, and only a line flanked by
    darker background on both sides survives. No court-colour region is
    consulted, which is the whole point — the shaded half of a court and the
    lit one answer equally.
    """
    frame = np.asarray(frame_bgr)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a BGR image")
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    lightness = lab[:, :, 0]
    chroma = np.hypot(lab[:, :, 1] - 128.0, lab[:, :, 2] - 128.0)

    height, width = lightness.shape
    scale = max(1.0, width / 1920.0)
    response = np.zeros(lightness.shape, dtype=np.float32)
    for tau_px in RIDGE_TAUS_PX:
        tau = max(1, round(tau_px * scale))
        if 2 * tau >= min(height, width):
            continue
        padded = np.pad(lightness, tau, mode="edge")
        centre = padded[tau:-tau, tau:-tau]
        vertical = np.minimum(
            centre - padded[: -2 * tau, tau:-tau],
            centre - padded[2 * tau :, tau:-tau],
        )
        horizontal = np.minimum(
            centre - padded[tau:-tau, : -2 * tau],
            centre - padded[tau:-tau, 2 * tau :],
        )
        np.maximum(response, np.maximum(vertical, horizontal), out=response)

    keep = (
        (response >= RIDGE_MIN_RESPONSE)
        & (chroma <= RIDGE_CHROMA_MAX)
        & (lightness >= RIDGE_MIN_LIGHTNESS)
    )
    return np.where(keep, 255, 0).astype(np.uint8)


@dataclass(frozen=True, eq=False)
class CorridorMeasurement:
    """One marking's worth of corridor readings for one frame.

    ``deltas_px`` is the sub-pixel displacement ``delta s_k`` along ``normals``
    from the predicted line centre to the line the frame actually shows; it is
    ``NaN`` for a sample that could not be measured. ``weights`` is the trust
    in each reading (zero exactly where the sample is invalid), and ``support``
    is the fraction of the marking's samples that produced a reading.
    """

    frame_index: int
    t_s: float
    line_name: str
    points_xyz_m: np.ndarray  # (K, 3) sample points on the marking
    pixels_uv: np.ndarray  # (K, 2) predicted centres u_k
    normals: np.ndarray  # (K, 2) unit image-space normals n_k
    widths_px: np.ndarray  # (K,) predicted apparent widths, clamped
    deltas_px: np.ndarray  # (K,) sub-pixel residuals, NaN when unusable
    snr: np.ndarray  # (K,) peak response over the corridor's noise floor
    weights: np.ndarray  # (K,) confidence >= 0, zero for unusable samples
    support: float  # valid samples / total samples


def _marking_geometry(
    rig: SegmentRig, pose: FrameCameraPose, marking, samples: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(points, pixels, normals, widths)`` for one projected marking.

    The tangent comes from probing the marking ``±TANGENT_PROBE_M`` along its
    3D direction; the width from probing ``±width_m/2`` across it — along the
    ground-plane normal for a painted line, along ``Z`` for the net tape,
    which stands vertically above the ground.
    """
    points = sample_segment_3d(marking.p0, marking.p1, samples)
    direction = np.asarray(marking.p1, dtype=float) - np.asarray(marking.p0, dtype=float)
    direction = direction / np.linalg.norm(direction)
    if marking.p0[2] > 0.0:
        across = np.array([0.0, 0.0, 1.0])
    else:
        across = np.array([-direction[1], direction[0], 0.0])

    pixels, _ = project_points_3d(points, rig, pose)
    plus, _ = project_points_3d(points + TANGENT_PROBE_M * direction, rig, pose)
    minus, _ = project_points_3d(points - TANGENT_PROBE_M * direction, rig, pose)
    tangent = plus - minus
    norm = np.linalg.norm(tangent, axis=1)
    tangent = np.divide(
        tangent,
        norm[:, np.newaxis],
        out=np.full_like(tangent, np.nan),
        where=norm[:, np.newaxis] > 0.0,
    )
    normals = np.column_stack([-tangent[:, 1], tangent[:, 0]])

    wide, _ = project_points_3d(points + 0.5 * marking.width_m * across, rig, pose)
    narrow, _ = project_points_3d(points - 0.5 * marking.width_m * across, rig, pose)
    widths = np.clip(
        np.linalg.norm(wide - narrow, axis=1), MIN_APPARENT_WIDTH_PX, MAX_APPARENT_WIDTH_PX
    )
    return points, pixels, normals, widths


def _usable_samples(
    pixels: np.ndarray,
    normals: np.ndarray,
    widths: np.ndarray,
    shape: tuple[int, int],
    half_window: int,
    bboxes: Sequence[tuple[float, float, float, float]],
) -> np.ndarray:
    """Samples whose whole corridor lies on frame and outside every player bbox."""
    height, width = shape
    keep = (
        np.isfinite(pixels).all(axis=1)
        & np.isfinite(normals).all(axis=1)
        & np.isfinite(widths)
        & (pixels[:, 0] >= half_window)
        & (pixels[:, 0] <= width - 1 - half_window)
        & (pixels[:, 1] >= half_window)
        & (pixels[:, 1] <= height - 1 - half_window)
    )
    for u0, v0, u1, v1 in bboxes:
        inside = (
            (pixels[:, 0] >= u0 - BBOX_INFLATE_PX)
            & (pixels[:, 0] <= u1 + BBOX_INFLATE_PX)
            & (pixels[:, 1] >= v0 - BBOX_INFLATE_PX)
            & (pixels[:, 1] <= v1 + BBOX_INFLATE_PX)
        )
        keep &= ~inside
    return keep


def _corridor_coordinates(
    pixels: np.ndarray, normals: np.ndarray, half_window: int
) -> np.ndarray:
    """Return ``(K, 2R+1, 2)`` points at 1.0 px steps along each normal."""
    steps = np.arange(-half_window, half_window + 1, dtype=float)
    return pixels[:, np.newaxis, :] + steps[np.newaxis, :, np.newaxis] * normals[:, np.newaxis, :]


def _torch_cuda_available() -> bool:
    """Whether torch is importable *and* a CUDA device answers."""
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _resolve_backend(batch: int) -> str:
    """Pick the profile sampler: grid_sample only for big batches on CUDA."""
    if batch >= TORCH_MIN_BATCH and _torch_cuda_available():
        return "torch"
    return "cv2"


def _sample_profiles_cv2(frame: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Bilinear corridor sampling for one frame with ``cv2.remap``."""
    source = np.ascontiguousarray(frame, dtype=np.float32)
    map_x = np.ascontiguousarray(coords[..., 0], dtype=np.float32)
    map_y = np.ascontiguousarray(coords[..., 1], dtype=np.float32)
    return cv2.remap(
        source, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).astype(np.float64)


def _sample_profiles_torch(frames: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Bilinear corridor sampling for a batch with ``grid_sample``, chunk-wise.

    Only ``TORCH_CHUNK_FRAMES`` frames and their grid occupy the GPU at any
    moment; each chunk's profiles come back to CPU before the next one goes
    up, and the chunks are concatenated there, so VRAM stays flat no matter
    how large the batch is.
    """
    import torch

    _, height, width = frames.shape
    chunks: list[np.ndarray] = []
    for start in range(0, frames.shape[0], TORCH_CHUNK_FRAMES):
        part = frames[start : start + TORCH_CHUNK_FRAMES]
        part_coords = coords[start : start + TORCH_CHUNK_FRAMES]
        source = torch.from_numpy(np.ascontiguousarray(part, dtype=np.float32))[:, None]
        grid = np.empty(part_coords.shape, dtype=np.float32)
        grid[..., 0] = (part_coords[..., 0] + 0.5) * (2.0 / width) - 1.0
        grid[..., 1] = (part_coords[..., 1] + 0.5) * (2.0 / height) - 1.0
        grid_tensor = torch.from_numpy(np.ascontiguousarray(grid))
        if torch.cuda.is_available():
            source = source.cuda()
            grid_tensor = grid_tensor.cuda()
        sampled = torch.nn.functional.grid_sample(
            source, grid_tensor, mode="bilinear", padding_mode="border", align_corners=False
        )
        chunks.append(sampled[:, 0].double().cpu().numpy())
    return np.concatenate(chunks)


def _matched_filter(
    profiles: np.ndarray, widths: np.ndarray, half_window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Slide the box-difference filter over each corridor profile.

    The kernel is the mean of a central window of width ``w`` minus the mean
    of the two flanking windows of the same width (each flank contributing
    half), discretised onto the 1 px corridor grid; the discretisation is
    mirror-symmetric, so a symmetric line peaks exactly at its centre. The
    grid is padded with its own edge values, never zeros, so a shift that
    runs off the corridor reads the border intensity instead of inventing a
    dark flank. Returns the responses and, per sample, whether all three
    windows had room on the grid.
    """
    steps = np.arange(-half_window, half_window + 1, dtype=float)
    centre = np.abs(steps) <= 0.5 * widths[:, np.newaxis]
    left = (steps >= -1.5 * widths[:, np.newaxis]) & (steps < -0.5 * widths[:, np.newaxis])
    right = (steps > 0.5 * widths[:, np.newaxis]) & (steps <= 1.5 * widths[:, np.newaxis])
    centre_count = np.maximum(centre.sum(axis=1), 1)
    left_count = np.maximum(left.sum(axis=1), 1)
    right_count = np.maximum(right.sum(axis=1), 1)
    kernel = (
        centre / centre_count[:, np.newaxis]
        - left / (2.0 * left_count[:, np.newaxis])
        - right / (2.0 * right_count[:, np.newaxis])
    )
    usable = (centre.sum(axis=1) > 0) & (left.sum(axis=1) > 0) & (right.sum(axis=1) > 0)

    padded = np.pad(profiles, ((0, 0), (half_window, half_window)), mode="edge")
    responses = np.zeros(profiles.shape, dtype=np.float64)
    for offset in range(2 * half_window + 1):
        responses += kernel[:, offset, np.newaxis] * padded[:, offset : offset + profiles.shape[1]]
    return responses, usable


def _subpixel_peaks(
    responses: np.ndarray, usable: np.ndarray, half_window: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(deltas, snr, weights)`` from each corridor's response curve.

    The peak index gives the integer offset; a parabola through the peak and
    its two neighbours refines it, and the result is clamped to
    ``[-R+1, R-1]`` so a reading can never claim a corridor edge it cannot
    resolve. A peak pinned to the corridor border is not a measurement and
    comes back ``NaN`` with zero weight.
    """
    count, length = responses.shape
    best = np.argmax(responses, axis=1)
    interior = usable & (best > 0) & (best < length - 1)

    deltas = np.full(count, np.nan)
    rows = np.flatnonzero(interior)
    if rows.size:
        peak_index = best[rows]
        left = responses[rows, peak_index - 1]
        mid = responses[rows, peak_index]
        right = responses[rows, peak_index + 1]
        denominator = left - 2.0 * mid + right
        refine = np.zeros(rows.size)
        np.divide(0.5 * (left - right), denominator, out=refine, where=denominator < 0.0)
        np.clip(refine, -1.0, 1.0, out=refine)
        deltas[rows] = np.clip(
            (peak_index - half_window) + refine, -(half_window - 1), half_window - 1
        )

    peaks = responses[np.arange(count), best]
    median = np.median(responses, axis=1, keepdims=True)
    noise = 1.4826 * np.median(np.abs(responses - median), axis=1) + 1e-6
    snr = peaks / noise
    weights = np.where(
        interior, np.clip(peaks / PEAK_FULL_TRUST_GREY_LEVELS, 0.0, 1.0), 0.0
    )
    return deltas, snr, weights


def measure_corridor_profiles(
    gray_frames: np.ndarray,
    rigs: SegmentRig | Sequence[SegmentRig],
    poses: FrameCameraPose | Sequence[FrameCameraPose],
    *,
    exclude_bboxes_per_frame: Sequence[Sequence[tuple[float, float, float, float]]]
    | None = None,
    half_window_px: int = 16,
    samples_per_line: int = 24,
) -> list[CorridorMeasurement]:
    """Measure every marking's normal-offset residual in one or many frames.

    ``gray_frames`` is a single ``(H, W)`` frame or a ``(B, H, W)`` batch;
    ``rigs`` and ``poses`` are one per frame (or one shared instance). For
    each of the ten 3D markings (nine ground lines plus the net tape) the
    function projects ``samples_per_line`` points, walks a ``2R+1`` point
    brightness profile along the image normal at each of them, and match-
    filters it against the predicted apparent width, so a reading says how
    far, and in which direction along the normal, the real line sits from the
    prediction — to well under a tenth of a pixel on clean synthetic lines.

    ``exclude_bboxes_per_frame`` is one list of ``(u0, v0, u1, v1)`` player
    boxes per frame; a sample whose predicted centre falls inside a box
    (inflated by ``BBOX_INFLATE_PX``) is dropped, which is what stops a
    player's white kit or shadow from posing as a line. The result is one
    :class:`CorridorMeasurement` per frame and marking, frame-major.
    """
    frames = np.asarray(gray_frames)
    if frames.ndim == 2:
        frames = frames[np.newaxis]
    elif frames.ndim != 3:
        raise ValueError("gray_frames must have shape (h, w) or (b, h, w)")
    batch, height, width = frames.shape
    if half_window_px < 2:
        raise ValueError("half_window_px must be at least 2")
    if samples_per_line < 2:
        raise ValueError("samples_per_line must be at least 2")

    rig_list = [rigs] if isinstance(rigs, SegmentRig) else list(rigs)
    pose_list = [poses] if isinstance(poses, FrameCameraPose) else list(poses)
    if len(rig_list) == 1 and batch > 1:
        rig_list = rig_list * batch
    if len(pose_list) == 1 and batch > 1:
        pose_list = pose_list * batch
    if len(rig_list) != batch or len(pose_list) != batch:
        raise ValueError("rigs and poses must provide one entry per frame")
    for rig in rig_list:
        if tuple(rig.image_shape) != (height, width):
            raise ValueError("every rig's image_shape must match the frames")
    if exclude_bboxes_per_frame is None:
        bboxes: list[list[tuple[float, float, float, float]]] = [[] for _ in range(batch)]
    else:
        bboxes = [list(entry) for entry in exclude_bboxes_per_frame]
        if len(bboxes) != batch:
            raise ValueError("exclude_bboxes_per_frame must provide one list per frame")

    markings = court_markings_3d(include_net=True)
    geometry = [
        [_marking_geometry(rig, pose, marking, samples_per_line) for marking in markings]
        for rig, pose in zip(rig_list, pose_list)
    ]
    coords = np.stack(
        [
            np.concatenate(
                [_corridor_coordinates(g[1], g[2], half_window_px) for g in frame_geometry],
                axis=0,
            )
            for frame_geometry in geometry
        ]
    )
    # Unmeasurable samples carry NaN coordinates; they are masked out later,
    # but the samplers must not see NaN itself.
    coords = np.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)

    if _resolve_backend(batch) == "torch":
        profiles = _sample_profiles_torch(frames, coords)
    else:
        profiles = np.stack(
            [_sample_profiles_cv2(frames[index], coords[index]) for index in range(batch)]
        )

    measurements: list[CorridorMeasurement] = []
    for index, pose in enumerate(pose_list):
        for marking_index, marking in enumerate(markings):
            points, pixels, normals, widths = geometry[index][marking_index]
            keep = _usable_samples(
                pixels, normals, widths, (height, width), half_window_px, bboxes[index]
            )
            start = marking_index * samples_per_line
            corridor = profiles[index, start : start + samples_per_line]
            responses, filter_ok = _matched_filter(corridor, widths, half_window_px)
            deltas, snr, weights = _subpixel_peaks(responses, keep & filter_ok, half_window_px)
            measurements.append(
                CorridorMeasurement(
                    frame_index=index,
                    t_s=float(pose.t_s),
                    line_name=marking.name,
                    points_xyz_m=points,
                    pixels_uv=pixels,
                    normals=normals,
                    widths_px=widths,
                    deltas_px=deltas,
                    snr=snr,
                    weights=weights,
                    support=float(np.count_nonzero(np.isfinite(deltas))) / samples_per_line,
                )
            )
    return measurements
