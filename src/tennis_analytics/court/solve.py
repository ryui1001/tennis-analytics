"""Solve and refine the court homography from detected lines.

The camera this stage targets stands behind a baseline. Seen from there, the
two side lines of the court are *not* parallel in the image: they converge
towards a vanishing point and can differ in image angle by tens of degrees.
Sorting detected lines into two families of parallel directions therefore
fails on exactly the footage this code has to handle.

What holds instead is a weaker, reliable structure:

* the lines across the court (baselines, service lines, the net) are close to
  horizontal in the image;
* the lines along the court (side lines) are not, and the outermost two of
  them on either side of the near baseline are the doubles side lines.

A fit is seeded from a pair of horizontal lines and a pair of slanted ones.
The two horizontals seen in the image cannot be trusted to be the near
baseline and the near service line - a service line may be hidden, and the
net's white band looks like any other cross line - so every pair is tried
against several template assignments. Each candidate is then *checked*
against all nine painted markings, not only the four lines it was built
from: a homography that lands four lines on white pixels but puts the
singles lines or the far markings in the wrong place is rejected, and a
court that matches three or four horizontal markings always outscores a
shortened one. The winning fit is refined against every marking it can
associate with - outer lines, singles lines and the centre service line
together - jointly with one radial distortion coefficient ``k1``, and
the 14 court intersections are projected and labelled visible, occluded or
out of frame.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from tennis_analytics.court import batched
from tennis_analytics.court.geometry import (
    COURT_CORNERS_M,
    MARKING_SAMPLES,
    MIN_SAMPLES_INSIDE,
    SERVICE_LINE_Y_M,
    CourtLine,
    court_keypoints,
    court_markings,
    sample_segment,
)
from tennis_analytics.court.homography import (
    court_to_image,
    quadrilateral_homography,
)
from tennis_analytics.court.lines import InfiniteLine, line_angle_from_horizontal
from tennis_analytics.court.solve_candidates import (
    EVIDENCE_NAMES,
    MAX_CANDIDATE_LINES_PER_FAMILY,
    SUPPORTED_LINE_SUPPORT,
    _build_candidates,
    _candidate_constraints,
    _is_plausible,
    _select_best_candidate,
    homography_from_line_pairs,  # noqa: F401  re-export: solve is the solver's public face
)
from tennis_analytics.court.solve_measure import (
    _distance_map,
    _line_distance,
    _visible_samples,
)

HORIZONTAL_TOL_DEG = 8.0
SUPPORT_TOLERANCE_PX = 6.0
ASSOCIATION_TOLERANCE_PX = 15.0
EVIDENCE_SAMPLES = MARKING_SAMPLES
REFINE_SAMPLES = 40

# Lines trusted enough to be part of the final least-squares fit. They are the
# full painted width of the court, so each one fixes either the width or the
# length, and none of them can be confused with a shorter interior marking.
STRONG_LINE_NAMES = (
    "baseline_near",
    "baseline_far",
    "service_near",
    "service_far",
    "sideline_left",
    "sideline_right",
)
# Strong lines plus the singles lines and the centre service line: the
# markings an association pass may match. centre_service is short and interior,
# but it is the only marking inside the court, and a court whose template
# carries no central cross is paint the court does not own - so it moves the
# fit as well as checking it.
FIT_LINE_NAMES = STRONG_LINE_NAMES + ("singles_left", "singles_right", "centre_service")
# The lines the refinement fits against: the strong consensus set plus the
# centre service line, the one marking inside the court. Every line takes
# part at a fixed per-line sample count, so the 12.8 m centre line counts as
# much as a 23.77 m sideline - its residuals are normalized by line length
# and never drowned out by the long lines.
REFINE_LINE_NAMES = STRONG_LINE_NAMES + ("centre_service",)
KEYPOINT_PROBE_RADIUS_PX = 6.0
# Refining nine parameters (eight corners plus k1) against four lines can fit
# noise, so the distortion takes part only with five or more associated lines,
# stays inside a wide but sane range, and must reduce the cost by 5%.
MIN_LINES_FOR_K1 = 5
K1_BOUND = 0.25
MIN_K1_MAGNITUDE = 1e-3
K1_COST_MARGIN = 0.95
# The distortion is a shallow direction of the fit cost, so optimising it
# freely lets corners slide along their own white lines into a distant basin.
# The mask stage therefore probes k1 on a grid, fitting only the well-posed
# eight corners at each probe (warm-started from the previous one), and
# polishes jointly only around the winner.
K1_GRID = (0.0, -0.05, 0.05, -0.10, 0.10, -0.15, 0.15, -0.20, 0.20, -0.25, 0.25)
# In the mask fit a sample this far (pixels, 1080p scale) from any white stops
# pulling: the cropped, occluded or absent part of a line must not drag the
# court toward unrelated paint.
MASK_FIT_CAP_PX = 12.0
# When the mask stage hands the corners to the optimiser it keeps them this
# close (pixels, 1080p scale) to the line-based solution: enough to move a
# corner onto its painted position against a slightly biased detected line,
# too tight to let an off-frame corner slide away along lines it cannot see.
MASK_CORNER_TRUST_PX = 8.0

# The two service-T junctions: where the centre line meets the service
# lines. They are the endpoints of the centre marking and the deepest
# interior points the template holds out against the paint.
_SERVICE_T_JUNCTIONS = np.array(
    [[0.0, -SERVICE_LINE_Y_M], [0.0, SERVICE_LINE_Y_M]],
    dtype=float,
)


@dataclass(frozen=True)
class Keypoint:
    """One court intersection projected into the image, with its visibility."""

    name: str
    court_xy_m: tuple[float, float]
    image_xy_px: tuple[float, float]
    status: str  # "visible" | "occluded" | "out_of_frame"


@dataclass(frozen=True, eq=False)
class FitResult:
    """A fitted court homography and the evidence behind it.

    ``support`` is the fraction of samples on the held-out markings that land
    within a few pixels of a white line. ``reproj_error_px`` is the median
    distance of those samples to the nearest white pixel. ``inlier_lines`` is
    how many of the nine markings the fit puts on white pixels. ``H`` maps
    court metres to ideal (undistorted) pixels; ``k1`` is the radial
    distortion that carries them onto the real image.
    """

    H: np.ndarray
    reproj_error_px: float
    inlier_lines: int
    support: float
    k1: float = 0.0
    keypoints: tuple[Keypoint, ...] = ()


def _markings_by_name() -> dict[str, CourtLine]:
    return {line.name: line for line in court_markings()}





def _line_evidence(
    H: np.ndarray,
    line: CourtLine,
    distance: np.ndarray,
    tolerance_px: float,
    *,
    k1: float = 0.0,
) -> tuple[float, float, int] | None:
    """Return ``(fraction near a white pixel, median distance, samples)``."""
    height, width = distance.shape
    points = _visible_samples(H, line, EVIDENCE_SAMPLES, k1=k1, image_shape=(height, width))
    if points is None:
        return None
    inside = (
        (points[:, 0] >= 1)
        & (points[:, 0] < width - 1)
        & (points[:, 1] >= 1)
        & (points[:, 1] < height - 1)
    )
    if int(inside.sum()) < MIN_SAMPLES_INSIDE:
        return None
    kept = points[inside]
    values = distance[np.round(kept[:, 1]).astype(int), np.round(kept[:, 0]).astype(int)]
    return float(np.mean(values <= tolerance_px)), float(np.median(values)), int(values.size)












def _associate(
    H: np.ndarray,
    lines: Sequence[InfiniteLine],
    assoc_tol_px: float,
) -> list[tuple[CourtLine, InfiniteLine]]:
    """Match every fittable marking to the closest observed line, one observed line each."""
    candidates: list[tuple[float, str, int]] = []
    markings = _markings_by_name()
    for name in FIT_LINE_NAMES:
        marking = markings[name]
        for index, observed in enumerate(lines):
            distance = _line_distance(H, marking, observed)
            if distance is not None and distance < assoc_tol_px:
                candidates.append((distance, name, index))
    candidates.sort()
    pairings: list[tuple[CourtLine, InfiniteLine]] = []
    used_names: set[str] = set()
    used_lines: set[int] = set()
    for _, name, index in candidates:
        if name in used_names or index in used_lines:
            continue
        used_names.add(name)
        used_lines.add(index)
        pairings.append((markings[name], lines[index]))
    return pairings


def _residuals(
    H: np.ndarray,
    pairs: Sequence[tuple[CourtLine, InfiniteLine]],
    n_samples: int,
    *,
    k1: float = 0.0,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    values = []
    n_points = n_samples + 1
    for court_line, observed in pairs:
        try:
            points = court_to_image(
                H, sample_segment(court_line.p0, court_line.p1, n_points), k1=k1, image_shape=image_shape
            )
        except ValueError:
            return np.full(len(pairs) * n_points, 1e4)
        coefficients = np.array([observed.normal[0], observed.normal[1], observed.offset])
        values.append(points @ coefficients[:2] + coefficients[2])
    return np.concatenate(values)


def _distance_residuals(
    values: np.ndarray,
    pairs: Sequence[tuple[CourtLine, InfiniteLine]],
    distance: np.ndarray,
    n_samples: int,
) -> np.ndarray:
    """Distance-map residuals of every associated line under ``[corners_8, k1]``.

    A projected sample contributes its distance to the nearest white pixel, so
    unlike the line residuals this stage sees the actual painted pixels: where
    a homography leaves the court a few pixels off, and where a wide lens
    bends a line away from the white it should sit on. The distance is capped
    and off-frame samples contribute nothing: a part of a line that is
    cropped, occluded or simply was never drawn must not drag the court
    toward unrelated white paint, and the cost must not depend on how far off
    frame a candidate court sits. Sliding a line off its own white to launder
    the cost is not a shortcut either: every pixel of the way there the line
    stops sitting on white, and the residuals say so.
    """
    corners = np.asarray(values[:8], dtype=float).reshape(4, 2)
    k1 = float(values[8])
    H = quadrilateral_homography(COURT_CORNERS_M, corners)
    height, width = distance.shape
    cap = MASK_FIT_CAP_PX * max(1.0, width / 1920.0)
    n_points = n_samples + 1
    junction_count = 2 if any(line.name == "centre_service" for line, _ in pairs) else 0
    residuals = []
    for court_line, _ in pairs:
        points = _visible_samples(H, court_line, n_points, k1=k1, image_shape=(height, width))
        if points is None:
            return np.full(n_points * len(pairs) + junction_count, cap)
        inside = (
            np.all(np.isfinite(points), axis=1)
            & (points[:, 0] >= 0.0)
            & (points[:, 0] < width)
            & (points[:, 1] >= 0.0)
            & (points[:, 1] < height)
        )
        values_on_line = np.zeros(n_points)
        if inside.any():
            kept = points[inside]
            u = np.clip(np.round(kept[:, 0]), 0, width - 1).astype(int)
            v = np.clip(np.round(kept[:, 1]), 0, height - 1).astype(int)
            values_on_line[inside] = np.minimum(distance[v, u], cap)
        residuals.append(values_on_line)
    if junction_count:
        # The service-T junctions get their own distance residuals on top of
        # the centre line's samples: the deep central band of the grid is
        # exactly where a fit built on the outer lines drifts, and these two
        # points hold it against the paint even if one end of the centre
        # line is occluded.
        try:
            junction_points = court_to_image(H, _SERVICE_T_JUNCTIONS, k1=k1, image_shape=(height, width))
        except ValueError:
            junction_points = np.full((2, 2), np.nan)
        on_paint = np.full(junction_count, cap)
        for index, (u, v) in enumerate(junction_points):
            if np.isfinite(u) and 0.0 <= u < width and 0.0 <= v < height:
                sample = distance[np.round(v).astype(int), np.round(u).astype(int)]
                on_paint[index] = min(float(sample), cap)
        residuals.append(on_paint)
    return np.concatenate(residuals)


def _refit_line(observed: InfiniteLine, white: np.ndarray) -> InfiniteLine:
    """Re-estimate a detected line from the white pixels that lie along it.

    A Hough segment's line comes from two integer endpoints, so its angle
    carries a quantisation error that grows with the distance from the
    segment - a few pixels by the time a near sideline is extrapolated to its
    off-frame corner, which is exactly where the corner fit reads it. The
    painted band itself is the honest measurement: take the white pixels near
    the detected line and fit the centre of their cloud through total least
    squares. Junction blobs where other markings cross are dropped by a
    tighter second pass around the first fit.
    """
    d0 = np.abs(white @ observed.normal + observed.offset)
    corridor = white[d0 <= 4.0]
    if len(corridor) < 64:
        return observed

    def fit(points: np.ndarray) -> tuple[np.ndarray, float]:
        centred = points - points.mean(axis=0)
        _, _, vh = np.linalg.svd(centred, full_matrices=False)
        normal = vh[1]
        if normal @ observed.normal < 0.0:
            normal = -normal
        return normal, -float(normal @ points.mean(axis=0))

    normal, offset = fit(corridor)
    keep = np.abs(corridor @ normal + offset) <= 2.5
    if keep.sum() >= 64:
        normal, offset = fit(corridor[keep])
    return InfiniteLine(normal, offset, observed.weight)


def _refine(
    H: np.ndarray,
    pairs: Sequence[tuple[CourtLine, InfiniteLine]],
    distance: np.ndarray,
    n_samples: int,
) -> tuple[np.ndarray, float]:
    """Refine the eight corners, then jointly with the distortion ``k1``.

    The lines in ``REFINE_LINE_NAMES`` - the strong set plus the centre
    service line - take part, each contributing a fixed number of samples
    whatever its painted length, so the centre line's pull is normalized
    against the sidelines rather than drowned out by them. Each detected
    line is first re-estimated from the white pixels along it (see
    ``_refit_line``), because the corner fit sits exactly on the line it is
    given and inherits every degree of its error. After that every line
    counts once rather than in proportion to its length - one angle and one
    offset error, correlated along the whole line - and the residuals are
    sampled finely enough to pin both down. The loss is robust because a
    strong line can still be matched to the wrong marking: on the tournament
    footage the net's white band sits about 15 pixels from the far baseline,
    and a single such mistake must not pull a fitted court over.

    First the corners move against the associated lines with ``k1 = 0.0``. With
    five or more strong lines a second pass optimises the nine parameters
    together behind the cost gate, and a final mask stage has the last word:
    it probes ``k1`` on a grid - the distortion is a shallow direction of the
    cost, so the probe reads the painted pixels at fixed corners rather than
    chasing a gradient - and then polishes the corners once against the
    distance map, inside a tight trust region around the line-based solution.
    A non-zero ``k1`` - from either pass - survives only when it reduces the
    cost by 5% over the honest ``k1 = 0.0`` fit, so against a truly
    distortion-free image the extra freedom fits noise nowhere.
    """
    strong = [(line, observed) for line, observed in pairs if line.name in REFINE_LINE_NAMES]
    if len(strong) < 4:
        return H, 0.0
    white = np.argwhere(distance == 0)[:, ::-1].astype(float)
    strong = [(line, _refit_line(observed, white)) for line, observed in strong]

    # Corner coordinates stay within five frame lengths of the origin: beyond
    # that a "court" is meaningless anyway, and the distortion solver starts
    # to overflow on such absurd pixel distances.
    corner_bound = 5.0 * max(distance.shape)
    corner_and_k1_bounds = (
        [-corner_bound] * 8 + [-K1_BOUND],
        [corner_bound] * 8 + [K1_BOUND],
    )

    def corner_residuals(corners: np.ndarray) -> np.ndarray:
        candidate = quadrilateral_homography(COURT_CORNERS_M, np.asarray(corners, dtype=float).reshape(4, 2))
        return _residuals(candidate, strong, n_samples, image_shape=distance.shape)

    corner_fit = least_squares(
        corner_residuals,
        court_to_image(H, COURT_CORNERS_M).ravel(),
        method="trf",
        loss="soft_l1",
        f_scale=2.0,
        x_scale="jac",
        xtol=1e-12,
        ftol=1e-12,
    )
    corners, k1 = corner_fit.x, 0.0
    if len(strong) >= MIN_LINES_FOR_K1:
        # A free joint optimisation of corners and k1 can slide corners along
        # their own white lines into a distant basin, so this pass is kept -
        # as everywhere - behind the cost gate, and the trustworthy k1 search
        # below is the grid probe, not this fit.

        def joint_residuals(values: np.ndarray) -> np.ndarray:
            candidate = quadrilateral_homography(COURT_CORNERS_M, np.asarray(values[:8], dtype=float).reshape(4, 2))
            return _residuals(
                candidate, strong, n_samples, k1=float(values[8]), image_shape=distance.shape
            )

        joint_fit = least_squares(
            joint_residuals,
            np.concatenate([corner_fit.x, [0.0]]),
            method="trf",
            loss="soft_l1",
            f_scale=2.0,
            bounds=corner_and_k1_bounds,
            x_scale="jac",
            xtol=1e-12,
            ftol=1e-12,
        )
        if abs(joint_fit.x[8]) >= MIN_K1_MAGNITUDE and joint_fit.cost < K1_COST_MARGIN * corner_fit.cost:
            corners, k1 = joint_fit.x[:8], float(joint_fit.x[8])

        # The mask stage. Detected lines carry an angle and offset error that
        # is invisible to a pure line fit - the true court often fits a
        # detected line's pixels better than any line exactly through the
        # corner - so the final word is the painted pixels themselves through
        # the distance map. First k1 is probed on a grid with the corners
        # fixed at the line-based solution (a free corner sitting off frame
        # is invisible to the mask as well, and would slide along its own
        # lines); then the corners make one polish against the mask at the
        # selected k1, inside a tight local trust region.
        def mask_mean(k1_value: float, start: np.ndarray) -> float:
            residuals = _distance_residuals(np.concatenate([start, [k1_value]]), pairs, distance, n_samples)
            return float(np.mean(np.abs(residuals)))

        probe_costs = {probe: mask_mean(probe, corners) for probe in K1_GRID}
        best_probe = min(probe_costs, key=probe_costs.get)
        selected = 0.0
        if (
            abs(best_probe) >= MIN_K1_MAGNITUDE
            and probe_costs[best_probe] < K1_COST_MARGIN * probe_costs[0.0]
        ):
            selected = best_probe

        trust = MASK_CORNER_TRUST_PX * max(1.0, distance.shape[1] / 1920.0)
        polish = least_squares(
            lambda c: _distance_residuals(np.concatenate([c, [selected]]), pairs, distance, n_samples),
            corners,
            method="trf",
            loss="soft_l1",
            f_scale=2.0,
            bounds=(corners - trust, corners + trust),
            x_scale="jac",
            diff_step=1.0,  # residuals are pixel-quantised: a 1e-8 step sees no change
            xtol=1e-9,
            ftol=1e-9,
            max_nfev=200,
        )
        if float(np.mean(np.abs(polish.fun))) < mask_mean(0.0, corners):
            corners, k1 = np.asarray(polish.x, dtype=float), selected
        refined = quadrilateral_homography(COURT_CORNERS_M, corners.reshape(4, 2))
        if _is_plausible(refined, distance.shape):
            return refined, k1
    return quadrilateral_homography(COURT_CORNERS_M, np.asarray(corners, dtype=float).reshape(4, 2)), k1


def extract_keypoints(H: np.ndarray, mask: np.ndarray, *, k1: float = 0.0) -> tuple[Keypoint, ...]:
    """Project the 14 court intersections through ``(H, k1)`` and label each one.

    ``out_of_frame`` means the intersection lands outside the image, ``occluded``
    that it lands inside but no white line pixel is within the probe radius -
    the signature of a player or a shadow covering the line - and ``visible``
    that a painted line really passes under it.
    """
    height, width = mask.shape[:2]
    scale = max(1.0, width / 1920.0)
    radius = max(1, round(KEYPOINT_PROBE_RADIUS_PX * scale))
    keypoints: list[Keypoint] = []
    for template in court_keypoints():
        court_xy_m = (float(template.xy_m[0]), float(template.xy_m[1]))
        try:
            point = court_to_image(
                H, np.array([court_xy_m], dtype=float), k1=k1, image_shape=(height, width)
            )
        except ValueError:
            point = np.array([[np.nan, np.nan]])
        u, v = float(point[0, 0]), float(point[0, 1])
        if not np.isfinite(point[0]).all() or not (0.0 <= u < width) or not (0.0 <= v < height):
            status = "out_of_frame"
        elif _probe_has_white(mask, u, v, radius):
            status = "visible"
        else:
            status = "occluded"
        keypoints.append(Keypoint(template.name, court_xy_m, (u, v), status))
    return tuple(keypoints)


def _probe_has_white(mask: np.ndarray, u: float, v: float, radius: int) -> bool:
    """Return whether any white pixel lies within ``radius`` of ``(u, v)``."""
    height, width = mask.shape[:2]
    u0 = max(0, int(np.floor(u)) - radius)
    u1 = min(width, int(np.ceil(u)) + radius + 1)
    v0 = max(0, int(np.floor(v)) - radius)
    v1 = min(height, int(np.ceil(v)) + radius + 1)
    window = mask[v0:v1, u0:u1]
    ys, xs = np.mgrid[v0:v1, u0:u1]
    within = (xs - u) ** 2 + (ys - v) ** 2 <= float(radius * radius)
    return bool(np.any((window > 0) & within))


def _summarise(
    H: np.ndarray,
    distance: np.ndarray,
    tolerance_px: float,
    *,
    inlier_floor: int = 0,
    k1: float = 0.0,
    keypoints: tuple[Keypoint, ...] = (),
) -> FitResult:
    """Measure the finished fit: held-out support, per-marking inliers, keypoints."""
    fractions = []
    distances = []
    inlier_lines = 0
    for marking in court_markings():
        evidence = _line_evidence(H, marking, distance, tolerance_px, k1=k1)
        if evidence is None:
            continue
        if evidence[0] >= SUPPORTED_LINE_SUPPORT:
            inlier_lines += 1
        if marking.name in EVIDENCE_NAMES:
            fractions.append(evidence[0])
            distances.append(evidence[1])
    support = float(np.mean(fractions)) if fractions else 0.0
    reproj = float(np.median(distances)) if distances else float("inf")
    return FitResult(H, reproj, max(inlier_lines, inlier_floor), support, k1=k1, keypoints=keypoints)











def fit_court(
    lines: Sequence[InfiniteLine],
    mask: np.ndarray,
    *,
    n_samples: int = REFINE_SAMPLES,
    tolerance_px: float = SUPPORT_TOLERANCE_PX,
) -> FitResult | None:
    """Fit the court template to detected lines, or return ``None``.

    ``None`` means the lines do not locate a court that the image can confirm:
    too few lines, every candidate assignment degenerate, or no candidate puts
    the held-out markings on white pixels.

    Pixel tolerances scale with the frame width against a 1920px reference, so
    the same thresholds mean the same thing at 1080p and at 4K.
    """
    if not lines or mask is None or not np.any(mask):
        return None

    scale = max(1.0, mask.shape[1] / 1920.0)
    tol_px = tolerance_px * scale
    assoc_tol_px = ASSOCIATION_TOLERANCE_PX * scale

    horizontal = [line for line in lines if line_angle_from_horizontal(line) <= HORIZONTAL_TOL_DEG]
    slanted = [line for line in lines if line_angle_from_horizontal(line) > HORIZONTAL_TOL_DEG]
    if len(horizontal) < 2 or len(slanted) < 2:
        return None
    horizontal = sorted(horizontal, key=lambda line: line.weight, reverse=True)[:MAX_CANDIDATE_LINES_PER_FAMILY]
    slanted = sorted(slanted, key=lambda line: line.weight, reverse=True)[:MAX_CANDIDATE_LINES_PER_FAMILY]

    distance = _distance_map(mask)
    template = court_markings()
    marking_index = {line.name: index for index, line in enumerate(template)}
    descriptors, name_indices, coefficients = _build_candidates(
        horizontal, slanted, marking_index
    )
    if not len(descriptors):
        return None

    H_batch, valid = batched.homographies_from_constraints(
        _candidate_constraints(name_indices, coefficients)
    )
    valid &= batched.corners_in_valid_order(H_batch)
    valid &= batched.plausible_courts(H_batch, mask.shape)
    best_index, supported_horizontals = _select_best_candidate(
        H_batch, valid, distance, tol_px, marking_index
    )
    if best_index is None:
        return None

    H = H_batch[best_index]
    near_i, upper_i, left_i, right_i = descriptors[best_index]
    seed = [
        (template[name_indices[best_index, 0]], horizontal[near_i]),
        (template[name_indices[best_index, 1]], horizontal[upper_i]),
        (template[name_indices[best_index, 2]], slanted[left_i]),
        (template[name_indices[best_index, 3]], slanted[right_i]),
    ]
    associated = _associate(H, lines, assoc_tol_px)
    strong = [pair for pair in associated if pair[0].name in STRONG_LINE_NAMES]
    k1 = 0.0
    if len(strong) > len(seed):
        H, k1 = _refine(H, associated, distance, n_samples)
    # The inlier floor is the fit's consensus set, RANSAC-style: the seed
    # lines are detected white that the homography explains by construction,
    # so they count even where segment sampling underreports them; a
    # refinement may only raise the floor to the full associated set.
    inlier_floor = max(len(seed), supported_horizontals)
    if len(strong) > len(seed):
        inlier_floor = max(inlier_floor, len(associated))
    keypoints = extract_keypoints(H, mask, k1=k1)
    return _summarise(H, distance, tol_px, inlier_floor=inlier_floor, k1=k1, keypoints=keypoints)
