"""Parity tests for the vectorized court geometry kernels."""

import numpy as np
import pytest

from tennis_analytics.court import batched
from tennis_analytics.court.geometry import court_markings
from tennis_analytics.court.homography import court_to_image, line_from_points
from tennis_analytics.court.lines import InfiniteLine
from tennis_analytics.court.solve import (
    EVIDENCE_SAMPLES,
    _line_evidence,
    homography_from_line_pairs,
)
from tennis_analytics.court.solve_candidates import _corner_order_is_valid, _is_plausible

IMAGE_SHAPE = (2160, 3840)


def _sample_H() -> np.ndarray:
    """A camera behind the near baseline, close to the tournament footage."""
    return np.array(
        [
            [1640.0, 954.0, 19743.1],
            [0.0, 538.7, 13697.4],
            [0.0, 1.0, 20.695],
        ]
    )


def _normalise(coeffs: np.ndarray) -> tuple[np.ndarray, float]:
    norm = np.linalg.norm(coeffs[:2])
    return coeffs[:2] / norm, float(coeffs[2] / norm)


def _constraints_and_pairs(H: np.ndarray) -> tuple[np.ndarray, list]:
    constraints = []
    pairs = []
    for index, court_line in enumerate(court_markings()[:4]):
        ends = court_to_image(H, np.array([court_line.p0, court_line.p1], dtype=float))
        normal, offset = _normalise(line_from_points(ends[0], ends[1]))
        pairs.append((court_line, InfiniteLine(normal, offset)))
        q0, q1, q2 = batched.SEED_CONSTRAINT_Q[index]
        l0, l1, l2 = normal[0], normal[1], offset
        constraints.append(l1 * q2 - l2 * q1)
        constraints.append(l2 * q0 - l0 * q2)
        constraints.append(l0 * q1 - l1 * q0)
    return np.vstack(constraints), pairs


def _perturbed_Hs() -> list[np.ndarray]:
    rng = np.random.default_rng(7)
    base = _sample_H()
    result = []
    for _ in range(8):
        H = base.copy()
        H[:2] *= rng.normal(1.0, 0.02, size=(2, 3))
        result.append(H / H[2, 2])
    return result


def test_seed_constraint_rows_match_line_equations() -> None:
    for index, court_line in enumerate(court_markings()):
        a, b, c = line_from_points(court_line.p0, court_line.p1)
        expected = np.array(
            [
                [a, 0.0, 0.0, b, 0.0, 0.0, c, 0.0, 0.0],
                [0.0, a, 0.0, 0.0, b, 0.0, 0.0, c, 0.0],
                [0.0, 0.0, a, 0.0, 0.0, b, 0.0, 0.0, c],
            ]
        )
        assert np.allclose(batched.SEED_CONSTRAINT_Q[index], expected, atol=1e-12)


def test_batched_homographies_match_scalar_solve() -> None:
    constraints = np.stack([_constraints_and_pairs(H)[0] for H in _perturbed_Hs()])
    H_batch, valid = batched.homographies_from_constraints(constraints)
    assert valid.all()
    for index, H in enumerate(_perturbed_Hs()):
        expected = homography_from_line_pairs(_constraints_and_pairs(H)[1])
        assert np.allclose(H_batch[index], expected, atol=1e-6, rtol=1e-9)


def test_batched_homographies_reject_degenerate_constraints() -> None:
    constraints = np.stack([_constraints_and_pairs(H)[0] for H in _perturbed_Hs()[:2]])
    constraints[1] = 0.0
    _, valid = batched.homographies_from_constraints(constraints)
    assert valid[0]
    assert not valid[1]


def test_projected_samples_match_court_to_image() -> None:
    Hs = np.stack(_perturbed_Hs())
    points, valid = batched.project_samples(Hs, batched.MARKING_SAMPLES_H)
    assert valid.shape == (len(Hs), 9)
    assert valid.all()
    for index, H in enumerate(_perturbed_Hs()):
        for marking, line in enumerate(court_markings()):
            expected = court_to_image(H, batched.MARKING_SAMPLES_H[marking, :, :2])
            assert np.allclose(points[index, marking], expected, atol=1e-6, rtol=1e-9)


def test_projected_samples_mark_horizon_points_invalid() -> None:
    H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    samples = np.array([[[0.0, 0.0, 1.0], [1.0, 0.0, 1.0]]])
    _, valid = batched.project_samples(H[None, ...], samples)
    assert not valid[0].any()


def test_line_supports_match_scalar_evidence() -> None:
    rng = np.random.default_rng(11)
    height, width = IMAGE_SHAPE
    distance = rng.integers(0, 40, size=(height, width), dtype=np.int16).astype(np.float32)
    Hs = np.stack(_perturbed_Hs())
    tolerance = 6.0 * width / 1920.0
    supports, valid = batched.line_supports(Hs, batched.MARKING_SAMPLES_H, distance, tolerance)
    for index, H in enumerate(_perturbed_Hs()):
        for marking_index, marking in enumerate(court_markings()):
            evidence = _line_evidence(H, marking, distance, tolerance)
            if evidence is None:
                assert not valid[index, marking_index]
                assert supports[index, marking_index] == 0.0
            else:
                assert valid[index, marking_index]
                assert supports[index, marking_index] == pytest.approx(evidence[0], abs=1e-9)


def test_corner_and_plausibility_filters_match_scalar_checks() -> None:
    Hs = np.stack(_perturbed_Hs())
    orders = batched.corners_in_valid_order(Hs)
    plausible = batched.plausible_courts(Hs, IMAGE_SHAPE)
    for index, H in enumerate(_perturbed_Hs()):
        assert orders[index] == _corner_order_is_valid(H)
        assert plausible[index] == _is_plausible(H, IMAGE_SHAPE)


def test_plausibility_matches_scalar_check_at_1080p() -> None:
    H = _sample_H()
    shape = (1080, 1920)
    assert batched.plausible_courts(H[None, ...], shape)[0] == _is_plausible(H, shape)


def test_sample_count_matches_scalar_evidence_sampling() -> None:
    assert batched.MARKING_SAMPLES_H.shape == (9, EVIDENCE_SAMPLES, 3)
