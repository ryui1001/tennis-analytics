import cv2
import numpy as np
import pytest

from tennis_analytics.court.geometry import (
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    CourtLine,
    court_keypoints,
    court_markings,
    sample_segment,
)
from tennis_analytics.court.homography import (
    court_to_image,
    line_from_points,
    quadrilateral_homography,
)
from tennis_analytics.court.lines import (
    InfiniteLine,
    cluster_collinear,
    detect_segments,
)
from tennis_analytics.court.solve import (
    Keypoint,
    extract_keypoints,
    fit_court,
    homography_from_line_pairs,
)

IMAGE_SHAPE = (1080, 1920)
CORNERS_M = np.array(
    [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ]
)


def sample_camera_H() -> np.ndarray:
    """A camera standing close behind the near baseline, about 6 m up.

    It reproduces the geometry of the tournament footage: the near baseline
    spans the frame, the far end is compressed to a few hundred pixels, and
    the two side lines differ in image angle by roughly 40 degrees. A camera
    far away, where both side lines look parallel, would not exercise the
    case this solver exists for.
    """
    return np.array(
        [
            [1640.0, 954.0, 19743.1],
            [0.0, 538.7, 13697.4],
            [0.0, 1.0, 20.695],
        ]
    )


def _normalise(coeffs: np.ndarray) -> tuple[np.ndarray, float]:
    coeffs = np.asarray(coeffs, dtype=float)
    norm = np.linalg.norm(coeffs[:2])
    return coeffs[:2] / norm, float(coeffs[2] / norm)


def _render_mask(
    H: np.ndarray,
    *,
    markings: tuple[CourtLine, ...] | None = None,
    extra: tuple[tuple[tuple[float, float], tuple[float, float]], ...] = (),
    thickness: int = 3,
) -> np.ndarray:
    """Draw court markings through ``H`` as a white-on-black mask."""
    mask = np.zeros(IMAGE_SHAPE, np.uint8)
    lines = markings if markings is not None else court_markings()
    for line in lines:
        ends = court_to_image(H, np.array([line.p0, line.p1], dtype=float))
        if not np.all(np.isfinite(ends)):
            continue
        if np.any(np.abs(ends) > 1e5):
            continue
        cv2.line(mask, tuple(np.round(ends[0]).astype(int)), tuple(np.round(ends[1]).astype(int)), 255, thickness)
    for p0, p1 in extra:
        ends = court_to_image(H, np.array([p0, p1], dtype=float))
        cv2.line(mask, tuple(np.round(ends[0]).astype(int)), tuple(np.round(ends[1]).astype(int)), 255, thickness + 3)
    return mask


def _lines_from(mask: np.ndarray) -> list[InfiniteLine]:
    return cluster_collinear(detect_segments(mask, min_length_px=120), angle_tol_deg=3.0, offset_tol_px=10.0)


def _render_distorted_mask(H: np.ndarray, *, k1: float, samples: int = 40) -> np.ndarray:
    """Draw every marking as a polyline through ``(H, k1)``, so straight lines bow."""
    mask = np.zeros(IMAGE_SHAPE, np.uint8)
    for line in court_markings():
        points = court_to_image(H, sample_segment(line.p0, line.p1, samples), k1=k1, image_shape=IMAGE_SHAPE)
        if not np.all(np.isfinite(points)):
            continue
        if np.any(np.abs(points) > 1e5):
            continue
        points = np.round(points).astype(np.int32)
        cv2.polylines(mask, [points.reshape(-1, 1, 2)], False, 255, 3)
    return mask


def _corner_error(result_H: np.ndarray, true_H: np.ndarray) -> np.ndarray:
    """Per-corner pixel error between a fitted court and the true one."""
    got = court_to_image(result_H, CORNERS_M)
    want = court_to_image(true_H, CORNERS_M)
    return np.linalg.norm(got - want, axis=1)


# A pinhole camera behind the near baseline, used to place lines that are not
# on the ground plane (the net strap hangs above it) where a real lens would
# put them.
_CAMERA_BACK_M = 18.5
_CAMERA_HEIGHT_M = 6.0
_CAMERA_TILT_RAD = np.radians(25.0)
_CAMERA_F_PX = 1500.0
_CAMERA_C_PX = (960.0, 540.0)


def _pinhole_project(points_xyz_m: np.ndarray) -> np.ndarray:
    """Project world points ``(x, y, z)`` in metres to image pixels."""
    x = points_xyz_m[:, 0]
    y = points_xyz_m[:, 1]
    z = points_xyz_m[:, 2]
    dy = y + _CAMERA_BACK_M
    dz = z - _CAMERA_HEIGHT_M
    depth = dy * np.cos(_CAMERA_TILT_RAD) - dz * np.sin(_CAMERA_TILT_RAD)
    down = -dy * np.sin(_CAMERA_TILT_RAD) - dz * np.cos(_CAMERA_TILT_RAD)
    u = _CAMERA_F_PX * x / depth + _CAMERA_C_PX[0]
    v = _CAMERA_F_PX * down / depth + _CAMERA_C_PX[1]
    return np.stack([u, v], axis=1)


def _template_pairs(H: np.ndarray):
    pairs = []
    for court_line in court_markings()[:4]:
        ends = court_to_image(H, np.array([court_line.p0, court_line.p1], dtype=float))
        pairs.append((court_line, InfiniteLine(*_normalise(line_from_points(ends[0], ends[1])))))
    return pairs


def test_recovers_known_homography_from_four_lines() -> None:
    H = sample_camera_H()
    estimated = homography_from_line_pairs(_template_pairs(H))
    assert np.allclose(estimated / estimated[2, 2], H / H[2, 2], atol=1e-6)


def test_rejects_fewer_than_four_pairs() -> None:
    with pytest.raises(ValueError):
        homography_from_line_pairs(_template_pairs(sample_camera_H())[:3])


def test_fit_recovers_the_court_from_rendered_markings() -> None:
    H = sample_camera_H()
    mask = _render_mask(H)
    result = fit_court(_lines_from(mask), mask)
    assert result is not None
    error = _corner_error(result.H, H)
    assert float(np.median(error)) < 3.0
    # The worst corner stays inside one line width as drawn here: the far end of
    # the court is compressed to a few hundred pixels, so a fit that only honours
    # the near half of the court drifts past this.
    assert float(np.max(error)) < 4.0
    assert result.support > 0.6
    assert result.inlier_lines >= 4


def test_fit_is_not_confused_by_the_net_line() -> None:
    H = sample_camera_H()
    # The net runs across the court at world y = 0, between the service line and
    # the far baseline. It is a white horizontal line that is not a marking.
    mask = _render_mask(H, extra=(((-6.4, 0.0), (6.4, 0.0)),))
    result = fit_court(_lines_from(mask), mask)
    assert result is not None
    error = _corner_error(result.H, H)
    assert float(np.median(error)) < 4.0
    assert float(np.max(error)) < 8.0


def test_fit_recovers_full_court_when_near_service_line_is_missing_but_far_lines_exist() -> None:
    """Without a fixed near-service-line pairing, the far baseline wins the search.

    The old solver always paired the lowest horizontal with ``service_near``, so a
    strong net band and no near service line forced a shortened court that landed
    the far baseline on the net or the far service line. With multiple horizontal
    assignments tried, the candidate that places all four horizontal markings on
    white pixels must win, and all four corners must stay inside 5 px.
    """
    H = sample_camera_H()
    markings = tuple(line for line in court_markings() if line.name != "service_near")
    # A thick white band across the court at the net, y = 0 m, longer than any
    # court line and sitting between where service_near was and the far baseline.
    mask = _render_mask(H, markings=markings, extra=(((-6.4, 0.0), (6.4, 0.0)),))
    result = fit_court(_lines_from(mask), mask)
    assert result is not None
    error = _corner_error(result.H, H)
    assert float(np.max(error)) < 5.0


def test_fit_ignores_a_stadium_fence_and_a_raised_net_strap() -> None:
    """Fence paint and the elevated net band must not shorten or shift the court.

    On the tournament footage the net's white strap hangs 1.07 m above the
    ground, so in a 4K frame it sits about 110 px higher than the ground line
    under it, and the stadium fence adds a bright horizontal far above the far
    baseline. The penalty that scored strong horizontals punished the true
    court - neither line is a ground marking it can explain - and rewarded
    candidates that ran their template through the fence instead.
    """
    corners_px = _pinhole_project(np.column_stack([CORNERS_M, np.zeros(len(CORNERS_M))]))
    H = quadrilateral_homography(CORNERS_M, corners_px)
    mask = _render_mask(H)
    # The net's white band: past both doubles sidelines on the court centre
    # line, hanging 1.07 m above the ground plane.
    strap = _pinhole_project(np.array([[-6.4, 0.0, 1.07], [6.4, 0.0, 1.07]]))
    cv2.line(mask, tuple(np.round(strap[0]).astype(int)), tuple(np.round(strap[1]).astype(int)), 255, 8)
    # A bright fence edge a few metres behind the far baseline, long enough to
    # be one of the heaviest horizontals detected, well above it in the image.
    fence = _pinhole_project(np.array([[-25.0, 18.0, 0.0], [25.0, 18.0, 0.0]]))
    cv2.line(mask, tuple(np.round(fence[0]).astype(int)), tuple(np.round(fence[1]).astype(int)), 255, 5)

    result = fit_court(_lines_from(mask), mask)
    assert result is not None
    error = _corner_error(result.H, H)
    assert float(np.median(error)) < 5.0
    assert float(np.max(error)) < 10.0


def test_extract_keypoints_classifies_visible_occluded_and_out_of_frame() -> None:
    """Every one of the 14 intersections is reported with a truthful status."""
    H = sample_camera_H()
    mask = _render_mask(H)
    # A player standing on the near T erases the white under centre_near.
    pt = np.round(court_to_image(H, np.array([[0.0, -6.40]]))[0]).astype(int)
    cv2.circle(mask, (int(pt[0]), int(pt[1])), 15, 0, -1)

    keypoints = extract_keypoints(H, mask)
    assert len(keypoints) == 14
    assert all(isinstance(kp, Keypoint) for kp in keypoints)
    assert {kp.name for kp in keypoints} == {ckp.name for ckp in court_keypoints()}

    by_name = {kp.name: kp for kp in keypoints}
    assert by_name["centre_near"].status == "occluded"
    assert by_name["service_near_left"].status == "visible"
    # sample_camera_H crops both near corners outside the frame edges.
    assert by_name["baseline_near_left"].status == "out_of_frame"
    assert by_name["baseline_near_left"].image_xy_px[0] < 0.0
    assert by_name["baseline_near_right"].status == "out_of_frame"
    for kp in keypoints:
        assert np.all(np.isfinite(np.asarray(kp.image_xy_px, dtype=float)))
    assert by_name["centre_near"].court_xy_m == pytest.approx((0.0, -6.40))


def test_fit_recovers_radial_distortion_k1() -> None:
    """Barrel-distorted render lines up: corners projected with the result match truth.

    A wide lens bends the near part of the court outward by up to 20 px. The
    fit must come back with an (H, k1) pair that reproduces the distorted
    corner positions to within 6 px, whether it attributes the bend to the
    homography, to ``k1``, or to a share of both.
    """
    H = sample_camera_H()
    mask = _render_distorted_mask(H, k1=-0.06)
    result = fit_court(_lines_from(mask), mask)
    assert result is not None
    assert abs(result.k1) <= 0.25
    got = court_to_image(result.H, CORNERS_M, k1=result.k1, image_shape=IMAGE_SHAPE)
    want = court_to_image(H, CORNERS_M, k1=-0.06, image_shape=IMAGE_SHAPE)
    assert float(np.max(np.linalg.norm(got - want, axis=1))) < 6.0


def test_fit_returns_none_with_only_one_horizontal_line() -> None:
    mask = np.zeros((200, 400), np.uint8)
    cv2.line(mask, (10, 150), (390, 150), 255, 3)
    cv2.line(mask, (100, 20), (40, 190), 255, 3)
    cv2.line(mask, (300, 20), (360, 190), 255, 3)
    lines = _lines_from(mask)
    assert fit_court(lines, mask) is None


def test_fit_returns_none_when_the_court_collapses_to_a_sliver() -> None:
    mask = np.zeros((400, 400), np.uint8)
    cv2.line(mask, (10, 300), (390, 300), 255, 3)
    cv2.line(mask, (10, 296), (390, 296), 255, 3)
    cv2.line(mask, (30, 40), (28, 300), 255, 3)
    cv2.line(mask, (32, 40), (30, 300), 255, 3)
    lines = _lines_from(mask)
    assert fit_court(lines, mask) is None


def test_fit_rejects_a_court_that_is_upside_down() -> None:
    """A frame in which the court narrows downwards is not a court we can label.

    Only a camera behind a baseline is in scope, and from there the near end of
    the court is always both lower in the image and wider. Rendering the court
    through a vertically mirrored camera gives the opposite, and fitting it
    would report a court upside down rather than report failure.
    """
    mirror = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, float(IMAGE_SHAPE[0] - 1)], [0.0, 0.0, 1.0]])
    mask = _render_mask(mirror @ sample_camera_H())
    assert fit_court(_lines_from(mask), mask) is None


def test_fit_returns_none_without_lines_or_mask_content() -> None:
    assert fit_court([], np.zeros((100, 100), np.uint8)) is None


def test_sample_segment_matches_the_marking_extent() -> None:
    line = court_markings()[0]
    pts = sample_segment(line.p0, line.p1, 21)
    assert np.allclose(pts[0], line.p0)
    assert np.allclose(pts[-1], line.p1)
