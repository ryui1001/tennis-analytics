import numpy as np
import pytest

from tennis_analytics.court.geometry import court_template
from tennis_analytics.court.homography import court_to_image, line_from_points
from tennis_analytics.court.lines import InfiniteLine
from tennis_analytics.court.solve import homography_from_line_pairs


def synthetic_H() -> np.ndarray:
    # 画素/メートルが 15〜20 程度で、コートが 480x640 の画面に収まる透視変換。
    return np.array([[18.0, 2.0, 320.0], [1.0, 15.0, 240.0], [0.004, 0.006, 1.0]])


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


def test_recovers_known_homography_from_four_lines() -> None:
    H = synthetic_H()
    estimated = homography_from_line_pairs(_template_pairs(H))
    assert np.allclose(estimated / estimated[2, 2], H / H[2, 2], atol=1e-6)


def test_rejects_fewer_than_four_pairs() -> None:
    with pytest.raises(ValueError):
        homography_from_line_pairs(_template_pairs(synthetic_H())[:3])
