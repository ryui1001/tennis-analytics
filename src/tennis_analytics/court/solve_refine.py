"""Marking association and refinement behind the solver's public face.

The candidate stage hands over one seeded homography; this module matches
every fittable marking to the detected line it belongs to, re-estimates
those lines from the painted pixels, and refines the eight court corners -
first alone, then jointly with one radial distortion coefficient, and
finally against the white-pixel distance map. It imports the scalar
measuring parts from :mod:`solve_measure` and shares the plausibility
check with :mod:`solve_candidates`, but never imports ``solve`` itself, so
``fit_court`` can drive it without a cycle.
"""

from collections.abc import Sequence

import numpy as np
from scipy.optimize import OptimizeResult, least_squares

from tennis_analytics.court.geometry import (
    COURT_CORNERS_M,
    SERVICE_LINE_Y_M,
    CourtLine,
    court_markings,
    sample_segment,
)
from tennis_analytics.court.homography import court_to_image, quadrilateral_homography
from tennis_analytics.court.lines import InfiniteLine
from tennis_analytics.court.solve_candidates import _is_plausible
from tennis_analytics.court.solve_measure import _line_distance, _visible_samples

SUPPORT_TOLERANCE_PX = 6.0
ASSOCIATION_TOLERANCE_PX = 15.0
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


def _markings_by_name() -> dict[str, CourtLine]:
    return {line.name: line for line in court_markings()}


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


def _homography_from_fit_values(values: np.ndarray) -> np.ndarray:
    """Rebuild ``H`` from an optimisation vector ``[corners_8, k1]``."""
    corners = np.asarray(values[:8], dtype=float).reshape(4, 2)
    return quadrilateral_homography(COURT_CORNERS_M, corners)


def _marking_distance_residuals(
    H: np.ndarray,
    k1: float,
    lines: Sequence[CourtLine],
    distance: np.ndarray,
    n_points: int,
    cap: float,
) -> list[np.ndarray] | None:
    """Per-marking capped distances to white, or ``None`` at the horizon.

    Only the projected marking matters here: the residual is the painted
    pixel's distance, so no detected line is needed to ask it. ``None`` means
    one marking projected through the horizon and the whole batch of
    residuals is meaningless; the caller substitutes a fixed cost.
    """
    height, width = distance.shape
    residuals: list[np.ndarray] = []
    for court_line in lines:
        points = _visible_samples(H, court_line, n_points, k1=k1, image_shape=(height, width))
        if points is None:
            return None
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
    return residuals


def _service_t_distance_residuals(
    H: np.ndarray, k1: float, distance: np.ndarray, cap: float
) -> np.ndarray:
    """Distance residuals of the two service-T junctions against the paint.

    The deep central band of the grid is exactly where a fit built on the
    outer lines drifts, and these two points hold it against the paint even
    if one end of the centre line is occluded.
    """
    height, width = distance.shape
    try:
        junction_points = court_to_image(H, _SERVICE_T_JUNCTIONS, k1=k1, image_shape=(height, width))
    except ValueError:
        junction_points = np.full((2, 2), np.nan)
    on_paint = np.full(2, cap)
    for index, (u, v) in enumerate(junction_points):
        if np.isfinite(u) and 0.0 <= u < width and 0.0 <= v < height:
            # A junction within 0.5 px of the border passes the guard but
            # rounds onto it: clamp the rounded index back inside the map.
            ui = min(int(np.round(u)), width - 1)
            vi = min(int(np.round(v)), height - 1)
            on_paint[index] = min(float(distance[vi, ui]), cap)
    return on_paint


def _mask_stage_lines(pairs: Sequence[tuple[CourtLine, InfiniteLine]]) -> list[CourtLine]:
    """The markings the mask stage fits against.

    The associated markings, plus the centre service line whether or not a
    detected line was associated with it. The centre line spans only the
    service band, which is shorter than the segment floor the detector uses
    (6% of the frame width), so on a camera behind the baseline it is never
    associated and used to drop out of the fit entirely: the tournament
    footage then sat 3.1 px off its own centre line while every outer marking
    landed within a pixel, and the refinement was blind to it. Adding the two
    service-T junctions instead does not help - both sit on service lines the
    outer evidence already fits, so their distance to white stays near zero
    however the centre line is angled about them. Only the centre marking's
    own samples turn that angular error into a residual, and the cap keeps
    the pull bounded where the paint is occluded or absent.
    """
    lines = [court_line for court_line, _ in pairs]
    if not any(line.name == "centre_service" for line in lines):
        centre = next(line for line in court_markings() if line.name == "centre_service")
        lines.append(centre)
    return lines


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
    H = _homography_from_fit_values(values)
    k1 = float(values[8])
    width = distance.shape[1]
    cap = MASK_FIT_CAP_PX * max(1.0, width / 1920.0)
    n_points = n_samples + 1
    lines = _mask_stage_lines(pairs)
    residuals = _marking_distance_residuals(H, k1, lines, distance, n_points, cap)
    if residuals is None:
        return np.full(n_points * len(lines) + 2, cap)
    residuals.append(_service_t_distance_residuals(H, k1, distance, cap))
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


def _refit_associated_lines(
    pairs: Sequence[tuple[CourtLine, InfiniteLine]], distance: np.ndarray
) -> list[tuple[CourtLine, InfiniteLine]] | None:
    """Stage 1: keep the refinement lines and re-estimate each from its paint."""
    strong = [(line, observed) for line, observed in pairs if line.name in REFINE_LINE_NAMES]
    if len(strong) < 4:
        return None
    white = np.argwhere(distance == 0)[:, ::-1].astype(float)
    return [(line, _refit_line(observed, white)) for line, observed in strong]


def _fit_corners_to_lines(
    H: np.ndarray,
    strong: Sequence[tuple[CourtLine, InfiniteLine]],
    distance: np.ndarray,
    n_samples: int,
) -> OptimizeResult:
    """Stage 2: move the corners against the associated lines with ``k1 = 0.0``."""

    def corner_residuals(corners: np.ndarray) -> np.ndarray:
        candidate = quadrilateral_homography(COURT_CORNERS_M, np.asarray(corners, dtype=float).reshape(4, 2))
        return _residuals(candidate, strong, n_samples, image_shape=distance.shape)

    return least_squares(
        corner_residuals,
        court_to_image(H, COURT_CORNERS_M).ravel(),
        method="trf",
        loss="soft_l1",
        f_scale=2.0,
        x_scale="jac",
        xtol=1e-12,
        ftol=1e-12,
    )


def _fit_corners_with_distortion(
    corner_fit: OptimizeResult,
    strong: Sequence[tuple[CourtLine, InfiniteLine]],
    distance: np.ndarray,
    n_samples: int,
) -> tuple[np.ndarray, float]:
    """Stage 3: optimise corners and ``k1`` together, behind the cost gate.

    A free joint optimisation of corners and k1 can slide corners along
    their own white lines into a distant basin, so this pass is kept -
    as everywhere - behind the cost gate, and the trustworthy k1 search
    below is the grid probe, not this fit.
    """
    # Corner coordinates stay within five frame lengths of the origin: beyond
    # that a "court" is meaningless anyway, and the distortion solver starts
    # to overflow on such absurd pixel distances.
    corner_bound = 5.0 * max(distance.shape)
    corner_and_k1_bounds = (
        [-corner_bound] * 8 + [-K1_BOUND],
        [corner_bound] * 8 + [K1_BOUND],
    )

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
        return joint_fit.x[:8], float(joint_fit.x[8])
    return corner_fit.x, 0.0


def _polish_corners_on_mask(
    corners: np.ndarray,
    k1: float,
    pairs: Sequence[tuple[CourtLine, InfiniteLine]],
    distance: np.ndarray,
    n_samples: int,
) -> tuple[np.ndarray, float]:
    """Stage 4: let the painted pixels have the last word through the distance map.

    Detected lines carry an angle and offset error that is invisible to a
    pure line fit - the true court often fits a detected line's pixels better
    than any line exactly through the corner - so the final word is the
    painted pixels themselves through the distance map. First k1 is probed on
    a grid with the corners fixed at the line-based solution (a free corner
    sitting off frame is invisible to the mask as well, and would slide along
    its own lines); then the corners make one polish against the mask at the
    selected k1, inside a tight local trust region.
    """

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
        return np.asarray(polish.x, dtype=float), selected
    return corners, k1


def _plausible_refinement(
    corners: np.ndarray, k1: float, distance: np.ndarray
) -> tuple[np.ndarray, float] | None:
    """Stage 5: accept the polished corners only while the court stays plausible."""
    refined = quadrilateral_homography(
        COURT_CORNERS_M, np.asarray(corners, dtype=float).reshape(4, 2)
    )
    if _is_plausible(refined, distance.shape):
        return refined, k1
    return None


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
    strong = _refit_associated_lines(pairs, distance)
    if strong is None:
        return H, 0.0

    corner_fit = _fit_corners_to_lines(H, strong, distance, n_samples)
    corners, k1 = corner_fit.x, 0.0
    if len(strong) >= MIN_LINES_FOR_K1:
        corners, k1 = _fit_corners_with_distortion(corner_fit, strong, distance, n_samples)
        corners, k1 = _polish_corners_on_mask(corners, k1, pairs, distance, n_samples)
        polished = _plausible_refinement(corners, k1, distance)
        if polished is not None:
            return polished
    return quadrilateral_homography(COURT_CORNERS_M, np.asarray(corners, dtype=float).reshape(4, 2)), k1
