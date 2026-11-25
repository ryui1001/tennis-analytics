"""Pluggable first-lock court initializers (S1 v2, Task 3).

The initializer answers one question for a sampled window of frames: "where is
the court, and what 3D rig explains it?" It returns ranked ``FrameProposal``
entries; the tracker owns everything after the lock.

``GeometricCourtInitializerV2`` runs the three-step pipeline of the S1 v2
design:

* Step A: a motion-compensated median over up to seven frames erases players
  and subtitles before anything is measured (``_build_clean_court_image``).
* Step B: the chroma-independent white ridge mask feeds segment detection and
  collinear clustering. The vertical family (sidelines and service lines) is
  matched to the theoretical cross-ratios of ``X = [-5.485, -4.115, 0, 4.115,
  5.485]`` so a neighbouring court sharing the frame cannot steal the main
  court, and the horizontal family to ``Y = [-11.885, -6.4, 6.4, 11.885]``.
  Every consistent (verticals, horizontals) tuple yields a corner-homography
  candidate; ``fit_court`` results are merged in as the fallback path, which
  is what saves a frame that shows nothing but the four outer lines.
* Step C: ``decompose_homography_to_rig`` throws out phantom courts (camera
  under the floor, impossible tilt), and the survivors are ranked by the
  subpixel corridor support of the nine ground markings plus the net tape.

``YoloKeypointCourtInitializer`` is the optional plugin: it loads the court
pose model only when the weights exist and frees the GPU when it is done.
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import cv2
import numpy as np

from .geometry import (
    COURT_CORNERS_M,
    court_keypoints_3d,
)
from .homography import court_to_image
from .lines import (
    InfiniteLine,
    cluster_collinear,
    detect_segments,
    line_intersection,
)
from .ridge import measure_corridor_profiles, white_ridge_mask
from .rig import (
    FrameCameraPose,
    SegmentRig,
    decompose_homography_to_rig,
)
from .solve import fit_court

# Cross-ratio tolerances for the line-family assignments.
CR_TOLERANCE = 0.06
CR_TRIPLE_TOLERANCE = 0.08

# Step C acceptance: a candidate needs enough mean corridor support, and
# enough individually strong lines, to become a proposal. The scoring corridor
# is deliberately tighter than the tracker's: a wrong line assignment still
# finds white inside a wide window, but not inside a narrow one.
MIN_MEAN_SUPPORT = 0.35
MIN_STRONG_LINES = 4
STRONG_SUPPORT = 0.9
SCORE_HALF_WINDOW_PX = 8

# Theoretical line coordinates of the main court.
X_LINE_SETS = (-5.485, -4.115, 0.0, 4.115, 5.485)
Y_LINE_SET = (-11.885, -6.40, 6.40, 11.885)

# Representative assignments used when a family is too small for cross-ratio
# matching. The horizontal pairs follow the design note: the two baselines, or
# one baseline with the opposite service line.
VERTICAL_PAIRS = (
    (-5.485, 5.485),
    (-4.115, 4.115),
    (-5.485, -4.115),
    (4.115, 5.485),
    (-5.485, 0.0),
    (0.0, 5.485),
)
VERTICAL_TRIPLES = (
    (-5.485, 0.0, 5.485),
    (-5.485, -4.115, 5.485),
    (-5.485, 4.115, 5.485),
    (-4.115, 0.0, 4.115),
)
HORIZONTAL_PAIRS = (
    (-11.885, 11.885),
    (-6.40, 11.885),
    (-11.885, 6.40),
)

CLEAN_IMAGE_WIDTH = 640
CLEAN_MAX_FRAMES = 7


@dataclass(frozen=True)
class FrameProposal:
    """One ranked hypothesis of "this is the court" for a sampled frame."""

    t_s: float
    H: np.ndarray
    k1: float
    score: float
    rig_init: tuple[SegmentRig, FrameCameraPose] | None = None


@runtime_checkable
class CourtInitializer(Protocol):
    """The only contract the tracker needs from a first-lock backend."""

    def propose(self, sampled_frames: Sequence[tuple[float, np.ndarray]]) -> list[FrameProposal]:
        ...


# ---------------------------------------------------------------------------
# Step A: motion-compensated median
# ---------------------------------------------------------------------------


def _to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame


def _affine_to_full_res(M_small: np.ndarray, scale: float) -> np.ndarray:
    """Re-express a small-image affine map in full-resolution coordinates."""
    M = np.vstack([np.asarray(M_small, dtype=float), [0.0, 0.0, 1.0]])
    S = np.diag([scale, scale, 1.0])
    S_inv = np.diag([1.0 / scale, 1.0 / scale, 1.0])
    return (S_inv @ M @ S)[:2]


def _alignment_affine(gray_small_a: np.ndarray, gray_small_b: np.ndarray) -> np.ndarray | None:
    """Affine map taking frame ``a`` onto frame ``b``, or None if unalignable."""
    orb = cv2.ORB_create(nfeatures=500)
    kp_a, des_a = orb.detectAndCompute(gray_small_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_small_b, None)
    if des_a is None or des_b is None or len(kp_a) < 10 or len(kp_b) < 10:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    try:
        raw = matcher.knnMatch(des_a, des_b, k=2)
    except cv2.error:
        return None
    good = [m for m, n in raw if m.distance < 0.75 * n.distance]
    if len(good) < 10:
        return None
    pts_a = np.float32([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_b = np.float32([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    M, inliers = cv2.estimateAffinePartial2D(
        pts_a, pts_b, method=cv2.RANSAC, ransacReprojThreshold=3.0
    )
    if M is None or int(np.count_nonzero(inliers)) < 10:
        return None
    return M


def _build_clean_court_image(frames: list[np.ndarray]) -> np.ndarray:
    """Median of motion-aligned frames; unalignable (cut) frames are dropped."""
    if not frames:
        raise ValueError("at least one frame is required")
    if len(frames) == 1:
        return frames[0]

    height, width = frames[0].shape[:2]
    scale = CLEAN_IMAGE_WIDTH / width
    small_size = (CLEAN_IMAGE_WIDTH, max(1, round(height * scale)))
    grays_small = [
        cv2.resize(_to_gray(f), small_size, interpolation=cv2.INTER_AREA) for f in frames
    ]
    centre = len(frames) // 2

    warped = [frames[centre]]
    for index, frame in enumerate(frames):
        if index == centre:
            continue
        M_small = _alignment_affine(grays_small[index], grays_small[centre])
        if M_small is None:
            continue  # a shot cut: this frame shows a different scene
        M_full = _affine_to_full_res(M_small, scale)
        warped.append(cv2.warpAffine(frame, M_full, (width, height)))

    stack = np.stack(warped).astype(np.float32)
    return np.median(stack, axis=0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Step B: line families, cross-ratio assignment, candidate homographies
# ---------------------------------------------------------------------------


def _cross_ratio(a: float, b: float, c: float, d: float) -> float | None:
    denom = (c - b) * (d - a)
    if abs(denom) < 1e-9:
        return None
    return ((c - a) * (d - b)) / denom


def _u_at(line: InfiniteLine, v: float) -> float | None:
    if abs(line.normal[0]) < 1e-9:
        return None
    return -(line.normal[1] * v + line.offset) / line.normal[0]


def _v_at(line: InfiniteLine, u: float) -> float | None:
    if abs(line.normal[1]) < 1e-9:
        return None
    return -(line.normal[0] * u + line.offset) / line.normal[1]


def _sorted_combos(n: int, k: int) -> list[tuple[int, ...]]:
    if n <= 6:
        return list(itertools.combinations(range(n), k))
    return [tuple(range(i, i + k)) for i in range(n - k + 1)]


def _assign_verticals(v_lines: list, width: int, height: int) -> list[tuple[list, tuple]]:
    """Match detected vertical lines to theoretical X values. Returns (lines, Xs)."""
    v_row = height / 2.0
    measured = [(u, line) for line in v_lines if (u := _u_at(line, v_row)) is not None]
    measured.sort(key=lambda item: item[0])
    if len(measured) < 2:
        return []
    us = [m[0] for m in measured]
    lines = [m[1] for m in measured]
    assignments: list[tuple[list, tuple]] = []

    if len(measured) >= 4:
        quads = [q for q in itertools.combinations(X_LINE_SETS, 4)]
        for combo in _sorted_combos(len(measured), 4):
            cr = _cross_ratio(*(us[i] for i in combo))
            if cr is None:
                continue
            for quad in quads:
                theory = _cross_ratio(*quad)
                if theory is not None and abs(cr - theory) <= CR_TOLERANCE:
                    assignments.append(([lines[i] for i in combo], quad))
                    break
    elif len(measured) == 3:
        for triple in VERTICAL_TRIPLES:
            theory = (triple[2] - triple[0]) / (triple[2] - triple[1])
            observed = (us[2] - us[0]) / (us[2] - us[1])
            if abs(observed - theory) <= CR_TRIPLE_TOLERANCE:
                assignments.append((list(lines), triple))
    else:
        for pair in VERTICAL_PAIRS:
            assignments.append((list(lines), pair))
    return assignments


def _assign_horizontals(h_lines: list, width: int, height: int) -> list[tuple[list, tuple]]:
    """Match detected horizontal lines to theoretical Y values. Returns (lines, Ys).

    ``v`` grows downwards while ``Y`` grows towards the far baseline, so the
    ascending ``v`` order maps onto the descending ``Y`` order.
    """
    u_col = width / 2.0
    measured = [(v, line) for line in h_lines if (v := _v_at(line, u_col)) is not None]
    measured.sort(key=lambda item: item[0])
    if len(measured) < 2:
        return []
    vs = [m[0] for m in measured]
    lines = [m[1] for m in measured]
    assignments: list[tuple[list, tuple]] = []

    if len(measured) >= 4:
        theory = _cross_ratio(*Y_LINE_SET)
        for combo in _sorted_combos(len(measured), 4):
            cr = _cross_ratio(*(vs[i] for i in combo))
            if cr is not None and theory is not None and abs(cr - theory) <= CR_TOLERANCE:
                ys = tuple(sorted(Y_LINE_SET, reverse=True))
                assignments.append(([lines[i] for i in combo], ys))
    elif len(measured) == 3:
        for triple in itertools.combinations(sorted(Y_LINE_SET, reverse=True), 3):
            theory = (triple[2] - triple[0]) / (triple[2] - triple[1])
            observed = (vs[2] - vs[0]) / (vs[2] - vs[1])
            if abs(observed - theory) <= CR_TRIPLE_TOLERANCE:
                assignments.append((list(lines), triple))
    else:
        for pair in HORIZONTAL_PAIRS:
            assignments.append((list(lines), tuple(sorted(pair, reverse=True))))
    return assignments


def _homography_from_corners(
    v_lines: list, Xs: tuple, h_lines: list, Ys: tuple
) -> np.ndarray | None:
    pts_img, pts_ground = [], []
    for line_v, x in zip(v_lines, Xs):
        for line_h, y in zip(h_lines, Ys):
            p = line_intersection(line_v, line_h)
            if p is None or not np.isfinite(p).all():
                continue
            pts_img.append(p)
            pts_ground.append([x, y])
    if len(pts_img) < 4:
        return None
    H, mask = cv2.findHomography(
        np.float32(pts_ground), np.float32(pts_img), cv2.RANSAC, 3.0
    )
    if H is None or mask is None or int(mask.sum()) < 4:
        return None
    if abs(H[2, 2]) < 1e-12:
        return None
    return H / H[2, 2]


def _point_line_distance(line: InfiniteLine, point: np.ndarray) -> float:
    return abs(float(line.normal @ point) + line.offset)


def _vanishing_point(
    lines: list, max_extent: float, *, tol_px: float = 8.0
) -> tuple[int, np.ndarray] | None:
    """Best finite intersection shared by as many lines as possible."""
    best: tuple[int, np.ndarray] | None = None
    for i, j in itertools.combinations(range(len(lines)), 2):
        p = line_intersection(lines[i], lines[j])
        if p is None or not np.isfinite(p).all():
            continue
        if max(abs(p[0]), abs(p[1])) > 8.0 * max_extent:
            continue  # effectively parallel: no usable vanishing point
        count = sum(1 for line in lines if _point_line_distance(line, p) <= tol_px)
        if best is None or count > best[0]:
            best = (count, p)
    return best


def _family_splits(
    lines: list, max_extent: float, *, tol_px: float = 8.0, max_splits: int = 6
) -> list[tuple[list, list]]:
    """Group lines into the court's two vanishing families, all plausible ways.

    The families are defined by their shared vanishing point, not by image
    angle: an ultra-low camera sees the sidelines almost flat across the
    frame, and any absolute angle threshold would hand them to the baseline
    family. A court corner is also a "vanishing point" for exactly two lines,
    so several splits are returned and the corridor score picks the reading
    of the frame that holds up. A family whose lines are parallel (a camera
    square to the court) has no finite vanishing point, so the leftovers of
    the first family are taken whole when the second point cannot be found.
    """
    candidates_vp: list[tuple[int, np.ndarray]] = []
    for i, j in itertools.combinations(range(len(lines)), 2):
        p = line_intersection(lines[i], lines[j])
        if p is None or not np.isfinite(p).all():
            continue
        if max(abs(p[0]), abs(p[1])) > 8.0 * max_extent:
            continue  # effectively parallel: no usable vanishing point
        count = sum(1 for line in lines if _point_line_distance(line, p) <= tol_px)
        if count >= 2:
            candidates_vp.append((count, p))
    candidates_vp.sort(key=lambda item: -item[0])

    splits: list[tuple[list, list]] = []
    seen: set[tuple[frozenset, frozenset]] = set()
    for _, point in candidates_vp:
        if len(splits) >= max_splits:
            break
        family_a = [line for line in lines if _point_line_distance(line, point) <= tol_px]
        rest = [line for line in lines if _point_line_distance(line, point) > tol_px]
        if len(family_a) < 2 or len(rest) < 2:
            continue
        vp2 = _vanishing_point(rest, max_extent, tol_px=tol_px)
        if (
            vp2 is not None
            and vp2[0] >= 2
            and np.linalg.norm(vp2[1] - point) > 50.0
        ):
            family_b = [line for line in rest if _point_line_distance(line, vp2[1]) <= tol_px]
        else:
            family_b = rest
        if len(family_b) < 2:
            continue
        key = (
            frozenset(id(line) for line in family_a),
            frozenset(id(line) for line in family_b),
        )
        if key in seen:
            continue
        seen.add(key)
        splits.append((family_a, family_b))
    return splits


def _candidate_homographies(gray: np.ndarray) -> list[np.ndarray]:
    """All plausible ground->image homographies from the line evidence alone."""
    height, width = gray.shape
    mask = white_ridge_mask(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    segments = detect_segments(mask)
    if len(segments) < 4:
        return []

    lines = cluster_collinear(segments, angle_tol_deg=12.0, offset_tol_px=6.0)
    if lines:
        heaviest = max(line.weight for line in lines)
        lines = [line for line in lines if line.weight >= max(100.0, 0.12 * heaviest)]
    if len(lines) < 4:
        return []

    splits = _family_splits(lines, float(max(width, height)))
    if not splits:
        return []

    corners = np.array(COURT_CORNERS_M, dtype=float)
    candidates: list[tuple[np.ndarray, float]] = []

    def add(H: np.ndarray | None, prior_bonus: float) -> None:
        if H is None or len(candidates) >= 40:
            return
        projected = court_to_image(H, corners, image_shape=gray.shape)
        if not np.isfinite(projected).all():
            return
        for H2, _ in candidates:
            other = court_to_image(H2, corners, image_shape=gray.shape)
            if np.max(np.linalg.norm(other - projected, axis=1)) < 2.0:
                return
        candidates.append((H, prior_bonus))

    # Either family may be the X-lines; the corridor score decides which
    # reading of the frame is the real court. A bare rectangle is projectively
    # ambiguous - every pair assignment explains it equally well - so the
    # reading that places the detected lines on the court's outer boundary
    # (the design's first-listed representative pairs) gets a small prior.
    for family_a, family_b in splits:
        for fam_x, fam_y in ((family_a, family_b), (family_b, family_a)):
            for (vsel, Xs), (hsel, Ys) in itertools.product(
                _assign_verticals(fam_x, width, height),
                _assign_horizontals(fam_y, width, height),
            ):
                bonus = 0.1 if _is_outer_boundary(Xs, Ys) else 0.0
                add(_homography_from_corners(vsel, Xs, hsel, Ys), bonus)

    # Fallback path: the legacy solver's own candidate, which is what carries
    # a frame whose only evidence is the four outer lines.
    fit = fit_court(lines, mask)
    if fit is not None:
        H = np.asarray(fit.H, dtype=float)
        if abs(H[2, 2]) > 1e-12:
            add(H / H[2, 2], 0.0)
    return candidates


def _is_outer_boundary(Xs: tuple, Ys: tuple) -> bool:
    """True when the assignment puts detected lines on the court's boundary."""
    return {-5.485, 5.485} <= set(Xs) and {-11.885, 11.885} <= set(Ys)


# ---------------------------------------------------------------------------
# Step C: physical gate and corridor scoring
# ---------------------------------------------------------------------------


def _corridor_score(gray: np.ndarray, rig: SegmentRig, pose: FrameCameraPose) -> float | None:
    """Mean corridor support over the ten markings, or None if rejected.

    ``support`` is the fraction of a marking's samples whose corridor found a
    white ridge near the prediction, so a candidate only scores well when the
    court it claims really is painted where it says.
    """
    profiles = measure_corridor_profiles(
        gray, rig, pose, half_window_px=SCORE_HALF_WINDOW_PX
    )
    supports = [p.support for p in profiles]
    strong = sum(1 for s in supports if s >= STRONG_SUPPORT)
    mean_support = float(np.mean(supports)) if supports else 0.0
    if strong < MIN_STRONG_LINES or mean_support < MIN_MEAN_SUPPORT:
        return None
    return mean_support


class GeometricCourtInitializerV2:
    """Chroma-independent geometric first lock (the S1 v2 pipeline)."""

    def propose(self, sampled_frames: Sequence[tuple[float, np.ndarray]]) -> list[FrameProposal]:
        if not sampled_frames:
            return []
        times = [t for t, _ in sampled_frames]
        frames = [f for _, f in sampled_frames]
        if len(frames) > CLEAN_MAX_FRAMES:
            picks = np.linspace(0, len(frames) - 1, CLEAN_MAX_FRAMES).round().astype(int)
            frames = [frames[i] for i in picks]
            times = [times[i] for i in picks]
        centre_time = times[len(times) // 2]

        clean = _build_clean_court_image(frames)
        gray = _to_gray(clean)

        proposals: list[FrameProposal] = []
        for H, prior_bonus in _candidate_homographies(gray):
            decomposed = decompose_homography_to_rig(H, gray.shape)
            if decomposed is None:
                continue  # phantom court: under the floor or an impossible tilt
            rig, pose = decomposed
            score = _corridor_score(gray, rig, pose)
            if score is None:
                continue
            proposals.append(
                FrameProposal(
                    t_s=centre_time,
                    H=H,
                    k1=0.0,
                    score=score + prior_bonus,
                    rig_init=(rig, pose),
                )
            )
        proposals.sort(key=lambda p: p.score, reverse=True)
        return proposals


# ---------------------------------------------------------------------------
# YOLO plugin
# ---------------------------------------------------------------------------

YOLO_KEYPOINT_NAMES = tuple(k.name for k in court_keypoints_3d())
YOLO_GROUND_POINTS = {k.name: (k.xyz_m[0], k.xyz_m[1]) for k in court_keypoints_3d()}


class YoloKeypointCourtInitializer:
    """Optional first lock from the court pose model; no-op without weights."""

    def __init__(
        self,
        weights_path: Path = Path("weights/yolo11n-court-pose.pt"),
        imgsz: tuple[int, int] = (384, 640),
    ) -> None:
        self.weights_path = Path(weights_path)
        self.imgsz = tuple(imgsz)

    def available(self) -> bool:
        """True when either the training weights or an exported engine exists."""
        return self.weights_path.exists() or self.weights_path.with_suffix(".engine").exists()

    def propose(self, sampled_frames: Sequence[tuple[float, np.ndarray]]) -> list[FrameProposal]:
        if not self.available() or not sampled_frames:
            return []
        model_path = self.weights_path
        engine = self.weights_path.with_suffix(".engine")
        if engine.exists():
            model_path = engine
        model = None
        try:
            from ultralytics import YOLO

            model = YOLO(str(model_path))
            return self._propose_with_model(model, sampled_frames)
        finally:
            del model
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass

    def _propose_with_model(
        self, model, sampled_frames: Sequence[tuple[float, np.ndarray]]
    ) -> list[FrameProposal]:
        proposals: list[FrameProposal] = []
        for t_s, frame in sampled_frames:
            result = model.predict(frame, imgsz=self.imgsz, verbose=False)[0]
            if result.keypoints is None or len(result.keypoints.xy) == 0:
                continue
            pixels = np.asarray(result.keypoints.xy[0], dtype=float)
            confidences = np.asarray(result.keypoints.conf[0], dtype=float)
            pts_img, pts_ground = [], []
            for index, name in enumerate(YOLO_KEYPOINT_NAMES):
                if index >= len(pixels) or confidences[index] < 0.35:
                    continue
                pts_img.append(pixels[index])
                pts_ground.append(YOLO_GROUND_POINTS[name])
            if len(pts_img) < 6:
                continue
            H, mask = cv2.findHomography(
                np.float32(pts_ground), np.float32(pts_img), cv2.RANSAC, 3.0
            )
            if H is None or mask is None or int(mask.sum()) < 6 or abs(H[2, 2]) < 1e-12:
                continue
            H = H / H[2, 2]
            gray = _to_gray(frame)
            decomposed = decompose_homography_to_rig(H, gray.shape)
            if decomposed is None:
                continue
            rig, pose = decomposed
            score = _corridor_score(gray, rig, pose)
            if score is None:
                continue
            proposals.append(
                FrameProposal(t_s=t_s, H=H, k1=0.0, score=score, rig_init=(rig, pose))
            )
        proposals.sort(key=lambda p: p.score, reverse=True)
        return proposals


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


class _HybridCourtInitializer:
    """Runs both backends and lets the corridor score decide."""

    def __init__(self, geometric: CourtInitializer, yolo: CourtInitializer) -> None:
        self.geometric = geometric
        self.yolo = yolo

    def propose(self, sampled_frames: Sequence[tuple[float, np.ndarray]]) -> list[FrameProposal]:
        merged = [*self.geometric.propose(sampled_frames), *self.yolo.propose(sampled_frames)]
        merged.sort(key=lambda p: p.score, reverse=True)
        return merged


def build_initializer(
    mode: str = "auto", weights_path: Path | None = None
) -> CourtInitializer:
    """Create the first-lock backend: ``geometric``, ``yolo`` or ``auto``."""
    if mode == "geometric":
        return GeometricCourtInitializerV2()
    if mode == "yolo":
        path = Path(weights_path) if weights_path else Path("weights/yolo11n-court-pose.pt")
        initializer = YoloKeypointCourtInitializer(weights_path=path)
        if not initializer.available():
            raise FileNotFoundError(f"no court pose weights at {path}")
        return initializer
    if mode == "auto":
        path = Path(weights_path) if weights_path else Path("weights/yolo11n-court-pose.pt")
        yolo = YoloKeypointCourtInitializer(weights_path=path)
        if yolo.available():
            return _HybridCourtInitializer(GeometricCourtInitializerV2(), yolo)
        return GeometricCourtInitializerV2()
    raise ValueError(f"unknown initializer mode: {mode!r}")
