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
  is what saves a frame that shows nothing but the four outer lines. Because
  a handheld pan blurs the median until its own ``fit_court`` loses the
  court, the raw centre frame's ``fit_court`` results (both mask paths) join
  the pool as well, and every candidate is scored against both grayscales —
  the player-free median and the sharp centre frame — keeping its best
  reading.
* Step C: ``decompose_homography_to_rig`` throws out phantom courts (camera
  under the floor, impossible tilt) while the candidates are still being
  collected, so the cap counts only physically placeable courts, and the
  survivors are ranked by the subpixel corridor tightness of the nine ground
  markings plus the net tape: support says a line was found near the
  prediction, the tightness says it was found *on* it.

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

from .calibration import court_coverage
from .geometry import (
    COURT_CORNERS_M,
    court_keypoints_3d,
    court_markings_3d,
)
from .homography import court_to_image
from .lines import (
    InfiniteLine,
    cluster_collinear,
    court_line_mask,
    detect_segments,
    line_intersection,
)
from .ridge import measure_corridor_profiles, white_ridge_mask
from .rig import (
    FrameCameraPose,
    SegmentRig,
    decompose_homography_to_rig,
    pose_to_ground_homography,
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

# Subpixel tightness. Binary support only says "white near the prediction",
# which a sloppy telephoto phantom keeps promising while sitting several
# pixels off every marking: on sample2-wide-2160p60 a phantom with a 225 px
# corner error outscored the true court on support and heavy-line agreement
# alone. The tightness terms measure how far the found ridges actually sit
# from the prediction, normalised to the 1920px reference the ridge scales
# use so one tolerance holds from 720p to 2160p.
TIGHT_LINE_PX = 1.5  # per-marking median |delta| that still counts as an inlier
TIGHT_REPROJ_PX = 2.0  # RMS |delta| at which the sharpness factor halves
TIGHT_INLIER_WEIGHT = 0.5  # share of the score carried by the inlier-line count

# Proposal floor: a reading whose total score lands below this is noise and
# must never lock a segment. On sample4-low @6..12s a ground-edge sliver
# scored 0.16 - the binary corridor acceptance lets a weak reading through,
# but the tightness and agreement terms expose how little of the frame it
# really explains.
MIN_PROPOSAL_SCORE = 0.25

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

# Step A warp verification: a frame whose affine was estimated from crowd
# texture can still slide the court lines by pixels. Such a frame must not
# enter the median, or the lines it moved get averaged away.
MIN_WARP_RIDGE_KEEP = 0.7
WARP_RIDGE_TOLERANCE_PX = 4

# Step B line pool: every line long enough to be a marking, heaviest first.
# The vanishing-point and cross-ratio combinatorics are quadratic in the line
# count and only need the heaviest lines; fit_court caps its own families and
# wants the whole pool, because on a real frame the court's own lines are not
# the strongest edges - banners and terrace rows are.
MAX_CANDIDATE_LINES = 24
MAX_FIT_LINES = 256
MIN_LINE_WEIGHT_PX = 100.0
MAX_CANDIDATE_HOMOGRAPHIES = 40

# Candidate collection gate: a projected court smaller than this share of the
# frame is far-background scenery, never the court to lock. On sample4-low the
# phantom readings sat at cov=0.002..0.019 - miniature courts over the back
# fence that feed the same combinatorics as the main one - while even the
# shallowest real low-angle camera keeps its court above 0.09.
MIN_COURT_COVERAGE = 0.05

# Vertical-placement gate: a court whose projected corners all crowd into the
# top of the frame is the white building behind it, not the court. On
# sample4-low the roof/wall phantom averaged v=0.32 of the frame and a
# ground-edge sliver 0.90, while every real court (sample1 0.67, sample2
# 0.60, sample3 0.59, sample4 0.57) keeps its corner mean inside [0.42, 0.85].
COURT_MEAN_V_MIN = 0.40
COURT_MEAN_V_MAX = 0.88

# Outer-rectangle path: how many plausible rectangles reach the gate, and the
# heaviest-line share a "converging" far edge may keep.
MAX_OUTER_RECTANGLES = 16
RECT_MIN_CONVERGENCE = 0.15
RECT_MAX_CONVERGENCE = 0.95

# Heavy-line agreement: how much of the final score comes from the projected
# markings landing on the pool's heaviest detected lines.
AGREEMENT_WEIGHT = 0.4
AGREEMENT_DIST_PX = 2.0
AGREEMENT_MIN_FRACTION = 0.5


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


def _to_bgr(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)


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
    """Median of motion-aligned frames; misaligned or cut frames are dropped.

    ORB alignment can lock onto crowd or terrace texture and return an
    affine that looks converged but slides the court lines by several
    pixels. Averaging those frames into the median erases the very lines
    the initializer needs, so each warped frame must still reproduce the
    centre frame's white ridge before it joins the stack.
    """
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

    centre_ridge = white_ridge_mask(_to_bgr(frames[centre]))
    ridge_total = int(np.count_nonzero(centre_ridge))
    tolerance_kernel = np.ones(
        (2 * WARP_RIDGE_TOLERANCE_PX + 1, 2 * WARP_RIDGE_TOLERANCE_PX + 1), np.uint8
    )

    warped = [frames[centre]]
    for index, frame in enumerate(frames):
        if index == centre:
            continue
        M_small = _alignment_affine(grays_small[index], grays_small[centre])
        if M_small is None:
            continue  # a shot cut: this frame shows a different scene
        M_full = _affine_to_full_res(M_small, scale)
        warped_frame = cv2.warpAffine(frame, M_full, (width, height))
        if ridge_total > 0:
            warped_ridge = cv2.dilate(white_ridge_mask(_to_bgr(warped_frame)), tolerance_kernel)
            keep = float(np.count_nonzero(centre_ridge & warped_ridge)) / ridge_total
            if keep < MIN_WARP_RIDGE_KEEP:
                continue  # the affine moved the lines: the median must not see it
        warped.append(warped_frame)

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


def _heaviest_pairs(lines: list, theory_pairs: tuple[tuple[float, float], ...]) -> list[tuple[list, tuple]]:
    """Pair assignments for a family cross-ratio matching could not explain.

    A worn or low-contrast court often shows only two lines of a family - the
    baselines without the service lines, say - so the four-line cross-ratio
    test has nothing to match. The two heaviest lines are then the best guess
    at the outer pair; every theoretical pairing is offered and the corridor
    score rejects the readings it cannot hold.
    """
    order = sorted(range(len(lines)), key=lambda i: -lines[i].weight)[:4]
    return [
        ([lines[i], lines[j]], pair)
        for i, j in itertools.combinations(sorted(order), 2)
        for pair in theory_pairs
    ]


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
    if not assignments:
        assignments.extend(_heaviest_pairs(lines, VERTICAL_PAIRS))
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
    if not assignments:
        assignments.extend(
            (pair_lines, tuple(sorted(ys, reverse=True)))
            for pair_lines, ys in _heaviest_pairs(lines, HORIZONTAL_PAIRS)
        )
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
        # A real frame's baselines are nearly parallel in the image, so they
        # join no vanishing family; a terrace row can still seed a usable vp2
        # and leave them out. Offer the whole remainder as the second family
        # too, and let the corridor score reject the readings it cannot hold.
        second_families = [family_b] if family_b is rest else [family_b, rest]
        for family_b in second_families:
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


def _outer_rectangles(
    lines: list[InfiniteLine], width: int, height: int
) -> list[tuple[InfiniteLine, InfiniteLine, InfiniteLine, InfiniteLine]]:
    """Plausible outer rectangles (two baselines and two sidelines) by weight.

    A low camera sees the sidelines as shallow diagonals that join no
    vanishing family with enough support to reach the split list, even when
    the two baselines and two sidelines are the clearest evidence in the
    frame. Every convex, converging rectangle built from the heaviest
    near-horizontal pair and any heavy second pair is offered here; the
    physical gate and the corridor score arbitrate the readings.
    """
    if not lines:
        return []
    # The far baseline of a low camera is short and light - the net tape and
    # the terrace rows outrank it - so the horizontal pick reaches deeper
    # than the four heaviest, while the converging pick stays capped to keep
    # the combinatorics cheap.
    horizontal = [line for line in lines if abs(line.normal[1]) >= 0.9][:8]
    heavy = [line for line in lines if line.weight >= 0.1 * lines[0].weight][:16]
    margin = 200.0
    scored: list[tuple[float, tuple]] = []
    for h_far, h_near in itertools.permutations(horizontal, 2):
        for v_left, v_right in itertools.combinations(heavy, 2):
            pts = []
            for line_h in (h_far, h_near):
                for line_v in (v_left, v_right):
                    p = line_intersection(line_v, line_h)
                    if p is None or not (
                        -margin <= p[0] <= width + margin and -margin <= p[1] <= height + margin
                    ):
                        pts = None
                        break
                    pts.append(p)
                if pts is None:
                    break
            if pts is None:
                continue
            far_len = float(np.linalg.norm(pts[1] - pts[0]))
            near_len = float(np.linalg.norm(pts[3] - pts[2]))
            if far_len < 20.0 or near_len < 20.0:
                continue
            ratio = far_len / near_len
            if not RECT_MIN_CONVERGENCE <= ratio <= RECT_MAX_CONVERGENCE:
                continue
            signs = set()
            ring = (0, 1, 3, 2)  # pts are far-left, far-right, near-left, near-right
            for i in range(4):
                a, b, c = pts[ring[i - 1]], pts[ring[i]], pts[ring[(i + 1) % 4]]
                cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
                if cross == 0.0:
                    signs = set()
                    break
                signs.add(cross > 0.0)
            if len(signs) != 1:
                continue
            # The converging pair must be the sidelines: the baselines are
            # parallel in the world, so their vanishing point sits at (or
            # far beyond) the horizon, while the sidelines' lies within a
            # few frames of the court. Without this the same four lines
            # also read as a court rotated ninety degrees.
            vp_v = line_intersection(v_left, v_right)
            if vp_v is None:
                continue
            vp_h = line_intersection(h_far, h_near)
            centre = np.mean(pts, axis=0)
            if vp_h is not None and float(np.linalg.norm(vp_v - centre)) >= float(
                np.linalg.norm(vp_h - centre)
            ):
                continue
            scored.append(
                (h_far.weight + h_near.weight + v_left.weight + v_right.weight,
                 (v_left, v_right, h_far, h_near))
            )
    scored.sort(key=lambda item: -item[0])
    seen: set = set()
    quads: list[tuple] = []
    for _, quad in scored:
        key = tuple(sorted(id(line) for line in quad))
        if key in seen:
            continue
        seen.add(key)
        quads.append(quad)
        if len(quads) >= MAX_OUTER_RECTANGLES:
            break
    return quads


def _candidate_homographies(
    clean_bgr: np.ndarray, gray: np.ndarray
) -> tuple[list[tuple[np.ndarray, float, SegmentRig, FrameCameraPose]], list[InfiniteLine]]:
    """Physically placeable ground->image homographies from the line evidence.

    Returns the candidates and the ridge line pool they were built from, so
    the caller can score heavy-line agreement against the same evidence.

    The mask is built from the clean *colour* frame: a gray->BGR round trip
    zeroes the a and b channels, so the chroma gate sees every pixel as
    neutral and coloured banners and court surfaces pass as "white" lines.

    The physical gate and the vertical-placement band run inside ``add``
    before the cap is counted, so a phantom court can never fill a slot that
    a real one needed, and the ``fit_court`` fallback is added first: it is
    the only path that explains a bare outer rectangle, and the combinatorics
    must not starve it.
    """
    mask = white_ridge_mask(clean_bgr)
    segments = detect_segments(mask)

    # Default clustering tolerances: a 12 deg angle tolerance merges distinct
    # lines into one, and a 12%-of-heaviest weight floor drops the short
    # far-baseline and service lines that the cross-ratio matching needs.
    # Keep every line long enough to be a marking, heaviest first; sub-100px
    # clusters are edge noise (the two flanking ridges of a thick near line)
    # that breaks the ratios.
    lines = cluster_collinear(segments)
    lines.sort(key=lambda line: line.weight, reverse=True)
    lines = [line for line in lines if line.weight >= MIN_LINE_WEIGHT_PX]

    # Ensemble input: the accepted S1 court_line_mask. On the clean median
    # image its largest-bright-region gate drops the terrace rows, banners
    # and roof edges that own the top of the ridge pool, and fit_court then
    # reaches the far lines it could not otherwise see. The ridge path stays
    # the chroma-independent guarantee; the colour prior enters only through
    # this one ensemble member, and the physical gate and the corridor score
    # arbitrate its candidate like every other.
    colour_mask = court_line_mask(clean_bgr)
    colour_lines = cluster_collinear(detect_segments(colour_mask))
    colour_lines.sort(key=lambda line: line.weight, reverse=True)
    colour_lines = [line for line in colour_lines if line.weight >= MIN_LINE_WEIGHT_PX]

    if len(lines) < 4 and len(colour_lines) < 4:
        return [], []

    height, width = gray.shape
    splits = _family_splits(lines[:MAX_CANDIDATE_LINES], float(max(width, height)))

    corners = np.array(COURT_CORNERS_M, dtype=float)
    candidates: list[tuple[np.ndarray, float, SegmentRig, FrameCameraPose]] = []

    def add(H: np.ndarray | None, prior_bonus: float) -> None:
        if H is None or len(candidates) >= MAX_CANDIDATE_HOMOGRAPHIES:
            return
        try:
            projected = court_to_image(H, corners, image_shape=gray.shape)
        except ValueError:
            # A corner maps to the horizon: an unprojectable reading, the
            # same rejection the isfinite guard below makes.
            return
        if not np.isfinite(projected).all():
            return
        if court_coverage(H, gray.shape) < MIN_COURT_COVERAGE:
            # A court covering a sliver of the frame is a distant miniature
            # in the background; drop it before it takes a candidate slot.
            return
        mean_v = float(np.mean(projected[:, 1])) / gray.shape[0]
        if not COURT_MEAN_V_MIN <= mean_v <= COURT_MEAN_V_MAX:
            # Corners crammed into the top (or bottom) of the frame: the
            # white wall behind the court, not the court itself.
            return
        for index, (H2, bonus2, rig2, pose2) in enumerate(candidates):
            other = court_to_image(H2, corners, image_shape=gray.shape)
            if np.max(np.linalg.norm(other - projected, axis=1)) < 2.0:
                # Same reading reached by two paths: keep the stronger prior,
                # so a bare-rectangle duplicate cannot strand the bonus the
                # vanishing-family assignment earned for it.
                if prior_bonus > bonus2:
                    candidates[index] = (H2, prior_bonus, rig2, pose2)
                return
        decomposed = decompose_homography_to_rig(H, gray.shape)
        if decomposed is None:
            return  # phantom court: under the floor or an impossible tilt
        rig, pose = decomposed
        candidates.append((H, prior_bonus, rig, pose))

    # Fallback path first: the legacy solver's own candidates, which are what
    # carry a frame whose only evidence is the four outer lines. Adding them
    # after the combinatorics let the cap starve them on real frames. They see
    # the whole pool, not just the combinatorics' heaviest lines.
    for pool, pool_mask in ((lines, mask), (colour_lines, colour_mask)):
        if len(pool) < 4:
            continue
        fit = fit_court(pool[:MAX_FIT_LINES], pool_mask)
        if fit is not None:
            H = np.asarray(fit.H, dtype=float)
            if abs(H[2, 2]) > 1e-12:
                add(H / H[2, 2], 0.0)

    # Outer-rectangle path next: the four heaviest boundary lines read as a
    # court even when the vanishing-family splits never pair the shallow
    # sidelines of a low camera with the baselines. The rectangle alone is
    # projectively ambiguous - the mirrored camera behind the far baseline
    # explains it just as well - so the reading follows perspective: of the
    # two boundary horizontals the longer run is the edge nearer the camera,
    # and that one is the near baseline. No prior bonus: a rectangle built
    # from detected lines carries a little sideline angle error, and the
    # corridor score must be free to prefer the tighter fit_court reading of
    # the same four lines.
    for v_left, v_right, h_far, h_near in _outer_rectangles(lines, width, height):
        for Xs in ((-5.485, 5.485), (5.485, -5.485)):
            add(_homography_from_corners([v_left, v_right], Xs, [h_far, h_near],
                                         (11.885, -11.885)), 0.0)

    # Either family may be the X-lines; the corridor score and the heavy-line
    # agreement decide which reading of the frame is the real court. No prior
    # bonus: an assignment that places detected lines on the outer boundary
    # still carries the angle error of those lines, and the bonus only ever
    # promoted a near-duplicate of the tighter fit_court reading.
    for family_a, family_b in splits:
        for fam_x, fam_y in ((family_a, family_b), (family_b, family_a)):
            for (vsel, Xs), (hsel, Ys) in itertools.product(
                _assign_verticals(fam_x, width, height),
                _assign_horizontals(fam_y, width, height),
            ):
                add(_homography_from_corners(vsel, Xs, hsel, Ys), 0.0)

    return candidates, lines


def _fit_court_candidates(
    image_bgr: np.ndarray, image_shape: tuple[int, int]
) -> tuple[list[tuple[np.ndarray, float, SegmentRig, FrameCameraPose]], list[InfiniteLine]]:
    """``fit_court``'s own candidates from one image, through both mask paths.

    The clean median erases players, but a handheld pan leaves it *blurred*:
    the ridge response dies with the smeared line edges, and ``fit_court``
    on the median misses the true court entirely — on sample2-wide-2160p60
    @6..12s the six-second median traded the real court for a f=10850,
    Cy=-52 m telephoto phantom. The raw centre frame is sharp and its
    ``fit_court`` finds the exact court, so its fits join the candidate pool
    and the corridor score on that same sharp frame decides.

    Returns the physically placeable candidates and the ridge line pool, so
    the caller can score heavy-line agreement against the same evidence.
    """
    mask = white_ridge_mask(image_bgr)
    colour_mask = court_line_mask(image_bgr)
    candidates: list[tuple[np.ndarray, float, SegmentRig, FrameCameraPose]] = []
    ridge_pool: list[InfiniteLine] = []
    for index, pool_mask in enumerate((mask, colour_mask)):
        lines = cluster_collinear(detect_segments(pool_mask))
        lines.sort(key=lambda line: line.weight, reverse=True)
        lines = [line for line in lines if line.weight >= MIN_LINE_WEIGHT_PX]
        if index == 0:
            ridge_pool = lines
        if len(lines) < 4:
            continue
        fit = fit_court(lines[:MAX_FIT_LINES], pool_mask)
        if fit is None:
            continue
        H = np.asarray(fit.H, dtype=float)
        if abs(H[2, 2]) <= 1e-12:
            continue
        H = H / H[2, 2]
        decomposed = decompose_homography_to_rig(H, image_shape)
        if decomposed is None:
            continue  # phantom court: under the floor or an impossible tilt
        candidates.append((H, 0.0, decomposed[0], decomposed[1]))
    return candidates, ridge_pool


# ---------------------------------------------------------------------------
# Step C: physical gate and corridor scoring
# ---------------------------------------------------------------------------


def _line_agreement(
    rig: SegmentRig, pose: FrameCameraPose, lines: list[InfiniteLine], image_shape
) -> float:
    """Share of the pool's heaviest weight that the projected markings land on.

    Corridor support alone cannot tell a real court from a phantom whose
    projected lines happen to cross background ridges: both find white. A
    real court's markings coincide with the frame's heaviest detected lines
    - the baselines and sidelines are the longest continuous white runs a
    fixed camera sees - while a phantom lands on terrace rows and shadow
    edges that are individually light. The score is the weight of the pool
    lines some marking coincides with (within a couple of pixels over half
    its samples), normalised by the four heaviest lines in the pool, so a
    candidate that explains the boundary quartet approaches 1.0 and a
    ridge-hopping phantom stays near zero.
    """
    if not lines:
        return 0.0
    H = pose_to_ground_homography(rig, pose)
    H = H / H[2, 2]
    matched: set[int] = set()
    for marking in court_markings_3d(include_net=True):
        pts = np.linspace(marking.p0, marking.p1, 25)[:, :2]
        img = court_to_image(H, pts, image_shape=image_shape)
        for index, line in enumerate(lines):
            distance = np.abs(line.normal @ img.T + line.offset)
            if float((distance < AGREEMENT_DIST_PX).mean()) >= AGREEMENT_MIN_FRACTION:
                matched.add(index)
    reference = sum(line.weight for line in lines[:4])
    total = sum(lines[index].weight for index in matched)
    return min(1.0, total / reference) if reference > 0.0 else 0.0


def _corridor_score(gray: np.ndarray, rig: SegmentRig, pose: FrameCameraPose) -> float | None:
    """Corridor support and subpixel tightness over the ten markings, or None.

    ``support`` is the fraction of a marking's samples whose corridor found a
    white ridge near the prediction, so a candidate only scores well when the
    court it claims really is painted where it says. Support alone cannot
    separate the true court from a sloppy phantom whose corridors land a few
    pixels off every marking, so the score weights the fit's subpixel
    tightness on top of it: the RMS normal offset of the found ridges
    (``sharpness``, normalised to the 1920px reference) and the share of the
    ten markings measured within ``TIGHT_LINE_PX`` of the prediction.
    """
    profiles = measure_corridor_profiles(
        gray, rig, pose, half_window_px=SCORE_HALF_WINDOW_PX
    )
    supports = [p.support for p in profiles]
    strong = sum(1 for s in supports if s >= STRONG_SUPPORT)
    mean_support = float(np.mean(supports)) if supports else 0.0
    if strong < MIN_STRONG_LINES or mean_support < MIN_MEAN_SUPPORT:
        return None
    scale = max(1.0, gray.shape[1] / 1920.0)
    per_line = [p.deltas_px[np.isfinite(p.deltas_px)] for p in profiles]
    measured = [d for d in per_line if d.size]
    # The acceptance gate above guarantees at least one valid sample, but a
    # degenerate profile list must not raise either.
    valid = np.concatenate(measured) if measured else np.array([np.inf])
    reproj = float(np.sqrt(np.mean(valid**2))) / scale
    inlier_lines = sum(
        1 for d in per_line if d.size and float(np.median(np.abs(d))) <= TIGHT_LINE_PX * scale
    )
    inlier_frac = inlier_lines / len(profiles) if profiles else 0.0
    sharpness = TIGHT_REPROJ_PX / (TIGHT_REPROJ_PX + reproj)
    return mean_support * (TIGHT_INLIER_WEIGHT + (1.0 - TIGHT_INLIER_WEIGHT) * inlier_frac) * sharpness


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
        # The ridge mask needs the colour channels; a gray->BGR round trip
        # would neutralise every pixel and defeat its chroma gate.
        clean_bgr = clean if clean.ndim == 3 else cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR)

        middle = frames[len(frames) // 2]
        middle_gray = _to_gray(middle)
        middle_bgr = middle if middle.ndim == 3 else cv2.cvtColor(middle, cv2.COLOR_GRAY2BGR)

        proposals: list[FrameProposal] = []
        candidates, pool = _candidate_homographies(clean_bgr, gray)

        # A handheld pan blurs the median until its own fit_court loses the
        # court; the raw centre frame still holds it sharp. Its fits join the
        # pool (deduplicated against the median's readings at the same 2 px
        # corner distance the combinatorics use), and every candidate is then
        # scored against both grayscales — the median's, which is player-
        # free, and the centre frame's, whose sharp lines make the subpixel
        # tightness and the heavy-line agreement mean what they say. The
        # candidate keeps its best reading of the two.
        scoring: list[tuple[np.ndarray, list[InfiniteLine]]] = [(gray, pool)]
        if middle is not clean:
            middle_candidates, middle_pool = _fit_court_candidates(middle_bgr, gray.shape)
            corners = np.array(COURT_CORNERS_M, dtype=float)
            for entry in middle_candidates:
                projected = court_to_image(entry[0], corners, image_shape=gray.shape)
                if not np.isfinite(projected).all():
                    continue
                mean_v = float(np.mean(projected[:, 1])) / gray.shape[0]
                if not COURT_MEAN_V_MIN <= mean_v <= COURT_MEAN_V_MAX:
                    continue  # the same vertical-placement gate as ``add``
                if any(
                    np.max(
                        np.linalg.norm(
                            court_to_image(other[0], corners, image_shape=gray.shape)
                            - projected,
                            axis=1,
                        )
                    )
                    < 2.0
                    for other in candidates
                ):
                    continue
                candidates.append(entry)
            scoring.append((middle_gray, middle_pool))

        for H, prior_bonus, rig, pose in candidates:
            best: float | None = None
            for score_gray, score_pool in scoring:
                score = _corridor_score(score_gray, rig, pose)
                if score is None:
                    continue
                agreement = _line_agreement(rig, pose, score_pool, score_gray.shape)
                total = score + prior_bonus + AGREEMENT_WEIGHT * agreement
                if best is None or total > best:
                    best = total
            if best is None or best < MIN_PROPOSAL_SCORE:
                continue  # too weak an explanation of the frame to lock on
            proposals.append(
                FrameProposal(
                    t_s=centre_time,
                    H=H,
                    k1=0.0,
                    score=best,
                    rig_init=(rig, pose),
                )
            )
        proposals.sort(key=lambda p: p.score, reverse=True)
        return proposals


# ---------------------------------------------------------------------------
# YOLO plugin
# ---------------------------------------------------------------------------

# Only the 14 ground intersections may enter ``cv2.findHomography``: the two
# net top corners stand at ``NET_HEIGHT_M`` above the court plane, and one
# elevated correspondence is enough to warp the whole ground homography.
YOLO_KEYPOINT_NAMES = tuple(k.name for k in court_keypoints_3d(include_net=False))
YOLO_GROUND_POINTS = {
    k.name: (k.xyz_m[0], k.xyz_m[1]) for k in court_keypoints_3d(include_net=False)
}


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
