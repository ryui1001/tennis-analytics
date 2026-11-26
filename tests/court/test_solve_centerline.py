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
from tennis_analytics.court.solve_refine import _associate, _distance_residuals, _refine

# ``calibration._fit_mask`` floors segment length at 6% of the frame width,
# which is 115.2 px on a 1920px frame - longer than the centre service line
# ever spans from a camera behind the baseline, so no detected line can be
# associated with it in production.
PRODUCTION_MIN_SEGMENT_PX = 115.2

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


def test_mask_stage_pulls_the_centre_marking_even_without_association() -> None:
    """The centre line's own paint must reach the fit even with no detected
    line associated with it.

    The real footage sits 3.1 px off its own centre line while every outer
    marking lands within a pixel, and the refinement never noticed: without
    an association the centre line took no part at all, and the two
    service-T junctions on their own cannot see it - both junctions sit on
    well-fitted service lines, so their distance to white stays ~0 however
    the centre line is angled about them. The centre marking's own samples
    are what turn an angular error into a residual.
    """
    H = sample_camera_H()
    mask = _render_mask(H)
    distance = _distance_map(mask)
    lines = cluster_collinear(
        detect_segments(mask, min_length_px=PRODUCTION_MIN_SEGMENT_PX),
        angle_tol_deg=3.0,
        offset_tol_px=10.0,
    )
    pairs = _associate(H, lines, ASSOCIATION_TOLERANCE_PX)
    assert "centre_service" not in {line.name for line, _ in pairs}  # 実写と同じ前提

    residuals = _distance_residuals(
        np.concatenate([court_to_image(H, CORNERS_M).ravel(), [0.0]]),
        pairs,
        distance,
        REFINE_SAMPLES,
    )
    rows_per_line = REFINE_SAMPLES + 1
    assert residuals.size == rows_per_line * (len(pairs) + 1) + 2


def _centre_residual(H: np.ndarray, mask: np.ndarray) -> float:
    """Median distance from the projected centre marking to a white pixel."""
    from tennis_analytics.court.evaluation import per_marking_median_distance_px

    cal = _as_calibration(H)
    return per_marking_median_distance_px(cal, mask)["centre_service"]


def _as_calibration(H: np.ndarray):
    from tennis_analytics.court.calibration import Calibration

    return Calibration(
        H=H,
        reproj_error_px=0.0,
        inlier_lines=0,
        support=0.0,
        court_coverage=0.0,
        confidence="high",
        source_frames=[],
        image_shape=(IMAGE_SHAPE[0], IMAGE_SHAPE[1]),
    )


def test_fit_puts_the_centre_line_on_its_paint_at_the_production_hough_floor() -> None:
    """Biased outer paint must not carry the court off a honestly painted centre.

    The far markings are drawn 4 px to the right, which is the outer evidence
    a real frame can produce through a slightly biased detected line, while
    the centre line stays where the paint really is. The production segment
    floor keeps the centre line out of the detected lines, so this is the
    tournament geometry: without the centre marking's own residuals the fit
    follows the outer lines and sits 3 px off the centre's paint - the same
    figure the re-encoded 30fps window measured (3.10 px).
    """
    H = sample_camera_H()
    shift = np.array([4.0, 0.0])
    mask = np.zeros(IMAGE_SHAPE, np.uint8)
    shifted_names = ("baseline_far", "service_far", "sideline_left", "sideline_right")
    for marking in court_markings():
        ends = court_to_image(H, np.array([marking.p0, marking.p1], dtype=float))
        if marking.name in shifted_names:
            ends = ends + shift
        cv2.line(mask, tuple(np.round(ends[0]).astype(int)), tuple(np.round(ends[1]).astype(int)), 255, 3)

    lines = cluster_collinear(
        detect_segments(mask, min_length_px=PRODUCTION_MIN_SEGMENT_PX),
        angle_tol_deg=3.0,
        offset_tol_px=10.0,
    )
    result = fit_court(lines, mask)
    assert result is not None
    assert _centre_residual(result.H, mask) <= 1.0


def test_the_always_on_centre_residuals_stay_capped_at_four_k() -> None:
    """The added pull is capped by the same width-scaled distance as every other."""
    from tennis_analytics.court.solve_refine import MASK_FIT_CAP_PX

    H = np.diag([2.0, 2.0, 1.0]) @ sample_camera_H()  # 同じコートを 4K のピクセルへ
    distance = np.full((2 * IMAGE_SHAPE[0], 2 * IMAGE_SHAPE[1]), 999.0, dtype=np.float32)
    residuals = _distance_residuals(
        np.concatenate([court_to_image(H, CORNERS_M).ravel(), [0.0]]), [], distance, REFINE_SAMPLES
    )
    rows_per_line = REFINE_SAMPLES + 1
    cap_at_4k = MASK_FIT_CAP_PX * 2.0
    assert residuals.size == rows_per_line + 2  # 常時参加のセンター 1 本 ＋ T 字路 2 点
    assert np.all(residuals == cap_at_4k)  # 遠い白なしでも 12 px（1080p 基準）以上の引き込みはない


def test_service_t_residuals_clamp_a_junction_that_rounds_off_the_right_edge() -> None:
    """A junction at u = width - 0.4 passes the ``u < width`` guard but rounds
    to index ``width``: the optimiser's fractional corner steps put a junction
    half a pixel from the border on real frames (sample4-low crashed here)."""
    from tennis_analytics.court.solve_refine import _service_t_distance_residuals

    height, width = IMAGE_SHAPE
    distance = np.full((height, width), 3.0, dtype=np.float32)
    junctions = np.array([[0.0, -SERVICE_LINE_Y_M], [0.0, SERVICE_LINE_Y_M]])
    projected = court_to_image(sample_camera_H(), junctions, image_shape=(height, width))
    shift = np.eye(3)
    shift[0, 2] = (width - 0.4) - projected[0, 0]
    residuals = _service_t_distance_residuals(shift @ sample_camera_H(), 0.0, distance, 12.0)
    assert residuals.shape == (2,)
    assert np.isfinite(residuals).all()
    assert np.all(residuals <= 12.0)
