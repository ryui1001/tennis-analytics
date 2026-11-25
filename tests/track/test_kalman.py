"""Tests for the court-plane constant-velocity Kalman filter.

The filter is the only place S3 carries motion: association and the slot
state machine read its predictions, never raw observation history. The
contracts pinned here are the ones downstream tasks rely on:

* positive ``dt_s`` advances position along velocity, negative ``dt_s``
  rewinds the same mechanism (the backward scan before the anchor);
* process noise is built from ``abs(dt_s)`` so the covariance never runs
  backwards, while the mean does;
* ``update`` consumes the observation, shrinks the covariance and reports
  the innovation distance so callers can reject a match after the fact;
* the covariance stays symmetric and positive semidefinite through every
  arithmetic step, because the Mahalanobis gate takes its square root.
"""

import itertools
import math

import numpy as np
import pytest

from tennis_analytics.track.kalman import (
    DEFAULT_OBS_NOISE_SD_M,
    DEFAULT_PROCESS_NOISE_SD_M,
    KalmanState,
    init_kalman,
    mahalanobis_distance,
    predict,
    rts_smooth_states,
    update,
)


def _moving_state(x: float = 1.0, y: float = 2.0, vx: float = 3.0, vy: float = -1.5) -> KalmanState:
    """A state with explicit non-zero velocity and a sane diagonal covariance."""
    return KalmanState(
        mean=np.array([x, y, vx, vy], dtype=np.float64),
        covariance=np.diag([0.25, 0.25, 1.0, 1.0]).astype(np.float64),
    )


def test_init_kalman_starts_at_the_observed_spot_at_rest() -> None:
    state = init_kalman(1.5, -8.2)

    np.testing.assert_allclose(state.mean, [1.5, -8.2, 0.0, 0.0])
    np.testing.assert_allclose(state.covariance, np.diag([0.05, 0.05, 4.0, 4.0]))
    assert state.mean.dtype == np.float64
    assert state.covariance.shape == (4, 4)


def test_init_kalman_honours_the_variance_arguments() -> None:
    state = init_kalman(0.0, 0.0, pos_var=1.0, vel_var=9.0)

    np.testing.assert_allclose(state.covariance, np.diag([1.0, 1.0, 9.0, 9.0]))


def test_defaults_match_the_agreed_provisional_values() -> None:
    assert DEFAULT_PROCESS_NOISE_SD_M == pytest.approx(0.5)
    assert DEFAULT_OBS_NOISE_SD_M == pytest.approx(0.25)


def test_predict_moves_position_by_velocity_times_dt() -> None:
    moved = predict(_moving_state(), 0.5)

    np.testing.assert_allclose(moved.mean[:2], [1.0 + 3.0 * 0.5, 2.0 - 1.5 * 0.5], atol=1e-12)
    np.testing.assert_allclose(moved.mean[2:], [3.0, -1.5], atol=1e-12)


def test_predict_grows_the_covariance_monotonically_with_dt() -> None:
    state = _moving_state()
    covariances = [predict(state, dt).covariance[:2, :2] for dt in (0.5, 1.0, 2.0)]

    for earlier, later in itertools.pairwise(covariances):
        assert np.all(np.diag(later) > np.diag(earlier))


def test_negative_dt_runs_the_same_mechanism_backwards() -> None:
    state = _moving_state()

    rewound = predict(predict(state, 0.8), -0.8)
    np.testing.assert_allclose(rewound.mean, state.mean, atol=1e-9)

    # A single negative step walks position against the velocity vector.
    back = predict(state, -0.5)
    np.testing.assert_allclose(back.mean[:2], [1.0 - 3.0 * 0.5, 2.0 + 1.5 * 0.5], atol=1e-12)

    # Only the mean rewinds: process noise never subtracts uncertainty.
    assert np.all(np.diag(back.covariance) >= np.diag(state.covariance) - 1e-12)


def test_mahalanobis_is_zero_at_the_predicted_position() -> None:
    state = _moving_state()
    x_m, y_m = state.mean[0], state.mean[1]

    assert mahalanobis_distance(state, x_m, y_m) == pytest.approx(0.0, abs=1e-12)


def test_mahalanobis_grows_with_the_innovation() -> None:
    state = _moving_state()

    near = mahalanobis_distance(state, state.mean[0] + 1.0, state.mean[1])
    far = mahalanobis_distance(state, state.mean[0] + 3.0, state.mean[1])
    assert 0.0 < near < far


def test_mahalanobis_scales_by_state_covariance_and_observation_noise() -> None:
    tight = _moving_state()
    loose = KalmanState(
        mean=tight.mean.copy(),
        covariance=np.diag([4.0, 4.0, 1.0, 1.0]).astype(np.float64),
    )
    offset = 1.0

    # More positional uncertainty makes the same offset more plausible.
    assert mahalanobis_distance(loose, offset, 0.0) < mahalanobis_distance(tight, offset, 0.0)
    # So does noisier measurement.
    assert mahalanobis_distance(tight, offset, 0.0, obs_noise_sd=1.0) < mahalanobis_distance(
        tight, offset, 0.0
    )


def test_update_pulls_state_towards_the_observation_and_cuts_covariance() -> None:
    state = _moving_state()
    updated, innovation = update(state, 6.0, -1.0)

    old_dist = np.linalg.norm(state.mean[:2] - [6.0, -1.0])
    new_dist = np.linalg.norm(updated.mean[:2] - [6.0, -1.0])
    assert new_dist < old_dist
    assert np.all(np.diag(updated.covariance[:2, :2]) < np.diag(state.covariance[:2, :2]))
    assert np.trace(updated.covariance) < np.trace(state.covariance)
    assert innovation > 0.0


def test_update_reports_the_innovation_distance_of_the_input_state() -> None:
    state = _moving_state()

    _, innovation = update(state, 4.0, 0.5)
    expected = mahalanobis_distance(state, 4.0, 0.5)
    assert innovation == pytest.approx(expected)


def test_repeated_updates_at_the_same_place_converge_to_it() -> None:
    state = _moving_state()

    # A consistently trustworthy observation (small obs_noise_sd) must pull
    # the position onto itself within ten updates.
    for _ in range(10):
        state, _ = update(state, 5.0, -4.0, obs_noise_sd=0.05)
    assert np.linalg.norm(state.mean[:2] - [5.0, -4.0]) < 0.05


def test_covariance_stays_symmetric_and_positive_semidefinite() -> None:
    state = init_kalman(0.0, 0.0)

    for dt in (0.5, -0.8, 3.0, -3.0, 0.0):
        state = predict(state, dt, process_noise_sd=2.0)
        state, _ = update(state, float(dt), -float(dt), obs_noise_sd=0.1)
        assert np.allclose(state.covariance, state.covariance.T, atol=1e-12)
        assert np.linalg.eigvalsh(state.covariance).min() > -1e-12


# --------------------------------------------------------------------------
# per-observation covariance and the RTS smoother
# --------------------------------------------------------------------------


def test_mahalanobis_uses_the_given_observation_covariance() -> None:
    state = init_kalman(0.0, 0.0)  # position variance 0.05 per axis

    d = mahalanobis_distance(state, 1.0, 0.0, obs_cov=4.0 * np.eye(2))

    # S = P + R = diag(4.05, 4.05); residual (1, 0)
    assert d == pytest.approx(1.0 / math.sqrt(4.05))


def test_update_with_a_tiny_covariance_snaps_onto_the_observation() -> None:
    state = init_kalman(0.0, 0.0, pos_var=1.0, vel_var=1.0)

    updated, _ = update(state, 3.0, 2.0, obs_cov=1e-8 * np.eye(2))

    assert updated.mean[0] == pytest.approx(3.0, abs=1e-3)
    assert updated.mean[1] == pytest.approx(2.0, abs=1e-3)


def test_update_with_a_huge_covariance_barely_moves() -> None:
    state = init_kalman(0.0, 0.0, pos_var=1.0, vel_var=1.0)

    updated, _ = update(state, 3.0, 2.0, obs_cov=1e8 * np.eye(2))

    assert updated.mean[0] == pytest.approx(0.0, abs=1e-2)
    assert updated.mean[1] == pytest.approx(0.0, abs=1e-2)


def test_obs_cov_equal_to_the_scalar_sd_reproduces_the_scalar_update() -> None:
    state = _moving_state()
    sd = 0.4

    scalar, scalar_distance = update(state, 4.0, 0.5, obs_noise_sd=sd)
    matrix, matrix_distance = update(state, 4.0, 0.5, obs_cov=(sd * sd) * np.eye(2))

    assert scalar.mean == pytest.approx(matrix.mean)
    assert scalar.covariance == pytest.approx(matrix.covariance)
    assert scalar_distance == pytest.approx(matrix_distance)


def test_rts_smooth_states_refines_a_noisy_straight_line() -> None:
    """The smoother sees the future the causal filter could not."""
    rng = np.random.default_rng(11)
    dt = 0.0625
    count = 80
    truth = np.array([[0.5 * k * dt, -3.0] for k in range(count)])

    filtered: list[KalmanState] = []
    state = init_kalman(
        truth[0, 0] + rng.normal(0.0, 0.3), truth[0, 1] + rng.normal(0.0, 0.3)
    )
    filtered.append(state)
    for k in range(1, count):
        state = predict(state, dt)
        meas = truth[k] + rng.normal(0.0, 0.3, 2)
        state, _ = update(state, float(meas[0]), float(meas[1]), obs_noise_sd=0.3)
        filtered.append(state)

    smoothed = rts_smooth_states(filtered, [dt] * (count - 1))

    def mean_error(states: list[KalmanState]) -> float:
        positions = np.array([s.mean[:2] for s in states])
        return float(np.mean(np.linalg.norm(positions[10:-10] - truth[10:-10], axis=1)))

    assert mean_error(smoothed) < mean_error(filtered)


def test_rts_smooth_states_degenerate_inputs() -> None:
    assert rts_smooth_states([], []) == []

    single = init_kalman(1.0, 2.0)
    (only,) = rts_smooth_states([single], [])
    assert only.mean == pytest.approx(single.mean)

    with pytest.raises(ValueError):
        rts_smooth_states([single, single], [0.5, 0.5])


def test_rts_smooth_states_keeps_the_last_state_and_stays_symmetric() -> None:
    state = init_kalman(0.0, 0.0)
    stepped = predict(state, 1.0)
    stepped, _ = update(stepped, 0.4, -0.2, obs_noise_sd=0.2)

    smoothed = rts_smooth_states([state, stepped], [1.0])

    assert smoothed[1].mean == pytest.approx(stepped.mean)
    assert np.allclose(smoothed[0].covariance, smoothed[0].covariance.T, atol=1e-12)
    assert np.linalg.eigvalsh(smoothed[0].covariance).min() > -1e-12


def test_rts_gain_carries_the_transition_transpose() -> None:
    """The RTS gain is ``P_f F^T P_p^-1``, not ``P_f P_p^-1``.

    Without ``F^T`` the velocity columns of the covariance leak into the
    position correction un-sheared, and the error compounds over a run.
    A hand-computed two-state reference pins the exact matrix.
    """
    filtered0 = init_kalman(0.0, 0.0, pos_var=1.0, vel_var=2.0)
    dt = 0.5
    predicted1 = predict(filtered0, dt)
    filtered1, _ = update(predicted1, 0.6, -0.4, obs_noise_sd=0.3)

    smoothed = rts_smooth_states([filtered0, filtered1], [dt])

    transition = np.eye(4)
    transition[0, 2] = dt
    transition[1, 3] = dt
    gain = filtered0.covariance @ transition.T @ np.linalg.inv(predicted1.covariance)
    expected_mean = filtered0.mean + gain @ (filtered1.mean - predicted1.mean)

    assert smoothed[1].mean == pytest.approx(filtered1.mean)
    assert smoothed[0].mean == pytest.approx(expected_mean, abs=1e-9)


def test_rts_stays_bounded_over_a_long_tracked_run() -> None:
    """400 meshes of one player: the smoothed path never leaves the court."""
    rng = np.random.default_rng(3)
    dt = 1.0 / 15.0
    count = 400
    truth = np.array([[4.0 * k * dt, -6.0 + 2.0 * np.sin(0.05 * k)] for k in range(count)])

    filtered: list[KalmanState] = []
    state = init_kalman(float(truth[0, 0]), float(truth[0, 1]))
    filtered.append(state)
    for k in range(1, count):
        state = predict(state, dt)
        meas = truth[k] + rng.normal(0.0, 0.25, 2)
        state, _ = update(state, float(meas[0]), float(meas[1]))
        filtered.append(state)

    smoothed = rts_smooth_states(filtered, [dt] * (count - 1))

    positions = np.array([s.mean[:2] for s in smoothed])
    errors = np.linalg.norm(positions - truth, axis=1)
    assert float(errors.max()) < 20.0
