import numpy as np
import pytest

from tennis_analytics.court.geometry import court_template
from tennis_analytics.court.homography import court_to_image, line_from_points
from tennis_analytics.court.lines import InfiniteLine
from tennis_analytics.court.solve import fit_court, homography_from_line_pairs


def synthetic_H() -> np.ndarray:
    # 16 画素/メートル。カメラは手前ベースラインの後方にあり、手前が画面下で
    # 大きく、奥が画面上で小さく写る。
    return np.array([[16.0, 2.0, 320.0], [1.0, -12.0, 230.0], [0.004, 0.005, 1.0]])


def _normalise(coeffs: np.ndarray) -> tuple[np.ndarray, float]:
    coeffs = np.asarray(coeffs, dtype=float)
    norm = np.linalg.norm(coeffs[:2])
    return coeffs[:2] / norm, float(coeffs[2] / norm)


def _template_pairs(H: np.ndarray):
    pairs = []
    for court_line in court_template():
        p0 = np.array(court_line.p0)
        p1 = np.array(court_line.p1)
        image_p0 = court_to_image(H, p0[None])[0]
        image_p1 = court_to_image(H, p1[None])[0]
        pairs.append((court_line, InfiniteLine(*_normalise(line_from_points(image_p0, image_p1)))))
    return pairs


def _project_template_to_lines(H: np.ndarray) -> list[InfiniteLine]:
    return [detected for _, detected in _template_pairs(H)]


def test_recovers_known_homography_from_four_lines() -> None:
    H = synthetic_H()
    estimated = homography_from_line_pairs(_template_pairs(H))
    assert np.allclose(estimated / estimated[2, 2], H / H[2, 2], atol=1e-6)


def test_rejects_fewer_than_four_pairs() -> None:
    with pytest.raises(ValueError):
        homography_from_line_pairs(_template_pairs(synthetic_H())[:3])


def test_fit_returns_none_with_only_one_line_per_direction() -> None:
    lines = [
        InfiniteLine(np.array([0.0, 1.0]), -100.0),
        InfiniteLine(np.array([1.0, 0.0]), -200.0),
    ]
    assert fit_court(lines) is None


def test_fit_recovers_projected_template() -> None:
    H = synthetic_H()
    result = fit_court(_project_template_to_lines(H))
    assert result is not None
    assert result.reproj_error_px < 1.0
    pts = np.array([[0.0, 0.0], [5.0, 10.0]])
    expected = court_to_image(H, pts)
    assert np.allclose(court_to_image(result.H, pts), expected, atol=1.5)


def test_fit_is_independent_of_line_order() -> None:
    H = synthetic_H()
    lines = _project_template_to_lines(H)
    result = fit_court(list(reversed(lines)))
    assert result is not None
    pts = np.array([[0.0, 0.0], [-5.0, -10.0]])
    assert np.allclose(court_to_image(result.H, pts), court_to_image(H, pts), atol=1.5)
