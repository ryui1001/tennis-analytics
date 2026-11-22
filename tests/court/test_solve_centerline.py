"""Centre service line as a real constraint, and the false-court gate.

Two failure modes of the old solver are pinned down here.

A1 - false court accepted: a painted rectangle the court template can map
onto (outer fence rails and an interior stroke) passed the interior evidence
gate through its singles-line evidence even though no centre service line
existed anywhere near the projected centre. Candidate scoring must demand
positive centre_service support so a court with no central cross cannot win.

A2/A5 - deep-centre drift: with no marking inside the court constraining the
fit, the far central band sat about 8 pixels off its paint. ``centre_service``
takes part in the association and the refinement, and its painted pixels -
the two service-T junctions included - pull the deep central band back.
"""

import cv2
import numpy as np
from test_solve import _lines_from, _normalise, _render_mask, sample_camera_H

from tennis_analytics.court.geometry import (
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    SERVICE_LINE_Y_M,
    court_markings,
)
from tennis_analytics.court.homography import (
    court_to_image,
    line_from_points,
    quadrilateral_homography,
)
from tennis_analytics.court.lines import InfiniteLine, cluster_collinear, detect_segments
from tennis_analytics.court.solve import (
    ASSOCIATION_TOLERANCE_PX,
    FIT_LINE_NAMES,
    REFINE_SAMPLES,
    SUPPORT_TOLERANCE_PX,
    fit_court,
)
from tennis_analytics.court.solve_candidates import _select_best_candidate
from tennis_analytics.court.solve_measure import _distance_map
from tennis_analytics.court.solve_refine import _associate, _refine

IMAGE_SHAPE = (1080, 1920)
CORNERS_M = np.array(
    [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ]
)
# A painted rectangle: the outer rails and one interior stroke the template
# can map onto, but no service lines and no centre line - the central cross
# that makes a court a court is absent (the A1 false court).
FENCE_MARKING_NAMES = ("service_near", "service_far", "centre_service")


def _fence_paint_mask(H: np.ndarray) -> np.ndarray:
    markings = tuple(line for line in court_markings() if line.name not in FENCE_MARKING_NAMES)
    return _render_mask(H, markings=markings)


def _marking_index() -> dict[str, int]:
    return {line.name: index for index, line in enumerate(court_markings())}


def test_fit_line_names_include_the_centre_service_line() -> None:
    """The centre line must be associable, or the refinement never sees it."""
    assert "centre_service" in FIT_LINE_NAMES


def test_associate_pairs_the_centre_service_line() -> None:
    H = sample_camera_H()
    mask = _render_mask(H)
    # The rendered centre line spans only the service band - about 90 px at
    # this camera - so it needs a shorter detection floor than the full
    # court lines use elsewhere.
    lines = cluster_collinear(
        detect_segments(mask, min_length_px=60), angle_tol_deg=3.0, offset_tol_px=10.0
    )
    pairs = _associate(H, lines, ASSOCIATION_TOLERANCE_PX)
    assert "centre_service" in {line.name for line, _ in pairs}


def test_candidate_gate_rejects_a_court_without_centre_service_support() -> None:
    """A candidate with no centre line under its template cannot be selected.

    The fence paint maps the template plausibly and its interior stroke
    feeds the old singles-line evidence, so the old gate let this candidate
    through. Requiring positive centre_service support stops it; the same
    call against a fully painted court must still select the candidate.
    """
    H = sample_camera_H()
    H_batch = np.stack([H])
    valid = np.ones(1, dtype=bool)
    best, _ = _select_best_candidate(
        H_batch, valid, _distance_map(_fence_paint_mask(H)), SUPPORT_TOLERANCE_PX, _marking_index()
    )
    assert best is None

    best_painted, _ = _select_best_candidate(
        H_batch, valid, _distance_map(_render_mask(H)), SUPPORT_TOLERANCE_PX, _marking_index()
    )
    assert best_painted == 0


def test_fit_rejects_an_outer_fence_false_court_without_a_centre_line() -> None:
    """A1 end to end: fence rails and one stroke are not a court.

    Every line the old solver needed for a full-length candidate is painted,
    and the old interior gate passed on the singles evidence alone, so a
    court with no central cross anywhere in the image was reported as a
    success. The solver must return ``None`` instead.
    """
    H = sample_camera_H()
    mask = _fence_paint_mask(H)
    assert fit_court(_lines_from(mask), mask) is None


def test_gate_still_accepts_a_real_court_with_a_centre_line() -> None:
    """The gate must cost a genuinely painted court nothing."""
    H = sample_camera_H()
    mask = _render_mask(H)
    result = fit_court(_lines_from(mask), mask)
    assert result is not None
    assert result.support > 0.6


def test_refine_pulls_the_deep_centre_back_onto_its_paint() -> None:
    """Painted centre evidence, junctions included, corrects a deep drift.

    The far quarter of the court carries paint the old solver trusted: the
    far markings all sit 6 px to the right of where the template should
    put them, the deep-central slop of A2/A5. The centre line is painted
    honestly but observed tilted 3 px at its far end, so only its paint -
    and the two service-T junctions at its ends - can anchor the deep
    central band. The refinement must land both junctions on the paint,
    not on the tilted observation.
    """
    H = sample_camera_H()
    shift = np.array([6.0, 0.0])
    mask = np.zeros(IMAGE_SHAPE, np.uint8)

    def paint(points_m, offset: np.ndarray | None = None) -> None:
        shift_px = np.zeros(2) if offset is None else offset
        ends = court_to_image(H, np.asarray(points_m, dtype=float)) + shift_px
        cv2.line(mask, tuple(np.round(ends[0]).astype(int)), tuple(np.round(ends[1]).astype(int)), 255, 3)

    markings = {line.name: line for line in court_markings()}
    for name in ("baseline_near", "service_near", "singles_left", "singles_right", "centre_service"):
        paint([markings[name].p0, markings[name].p1])
    for name in ("baseline_far", "service_far", "sideline_left", "sideline_right"):
        paint([markings[name].p0, markings[name].p1], shift)
    distance = _distance_map(mask)

    biased = court_to_image(H, CORNERS_M)
    biased[2] += shift
    biased[3] += shift
    H_seed = quadrilateral_homography(CORNERS_M, biased)

    lines = []
    for marking in court_markings():
        if marking.name in ("singles_left", "singles_right"):
            continue  # the far blur leaves these undetected
        if marking.name == "centre_service":
            ends = court_to_image(H, np.array([marking.p0, marking.p1], dtype=float))
            ends[1] += np.array([3.0, 0.0])  # observed tilt off the painted band
        else:
            ends = court_to_image(H_seed, np.array([marking.p0, marking.p1], dtype=float))
        normal, offset = _normalise(line_from_points(ends[0], ends[1]))
        lines.append(InfiniteLine(normal, offset))

    pairs = _associate(H_seed, lines, ASSOCIATION_TOLERANCE_PX)
    H_refined, _ = _refine(H_seed, pairs, distance, REFINE_SAMPLES)

    centre_px = court_to_image(H, np.array([[0.0, -SERVICE_LINE_Y_M], [0.0, SERVICE_LINE_Y_M]]))
    normal, offset = _normalise(line_from_points(centre_px[0], centre_px[1]))
    refined = court_to_image(H_refined, np.array([[0.0, -SERVICE_LINE_Y_M], [0.0, SERVICE_LINE_Y_M]]))
    drift = np.abs(refined @ normal + offset)
    assert drift[0] <= 3.0, f"near service-T sits {drift[0]:.1f} px off its paint"
    assert drift[1] <= 3.0, f"far service-T sits {drift[1]:.1f} px off its paint"
