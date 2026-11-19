import cv2
import numpy as np
import pytest

from tennis_analytics.court.geometry import (
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    CourtLine,
    court_markings,
    sample_segment,
)
from tennis_analytics.court.homography import court_to_image, line_from_points
from tennis_analytics.court.lines import (
    InfiniteLine,
    cluster_collinear,
    detect_segments,
)
from tennis_analytics.court.solve import fit_court, homography_from_line_pairs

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


def _corner_error(result_H: np.ndarray, true_H: np.ndarray) -> np.ndarray:
    """Per-corner pixel error between a fitted court and the true one."""
    got = court_to_image(result_H, CORNERS_M)
    want = court_to_image(true_H, CORNERS_M)
    return np.linalg.norm(got - want, axis=1)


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
