"""Court-plane constant-velocity Kalman filter in seconds and metres.

The state is ``(x, y, vx, vy)`` on the calibrated court plane, so a step
of ``dt_s`` seconds is a plain shear: position advances along velocity and
nothing else moves. Because the transition matrix ``F(dt)`` is invertible
with ``F(dt)^-1 == F(-dt)``, the *same* ``predict`` rewinds the mean for
the backward scan that wires observations before the anchor — while the
process noise is built from ``abs(dt_s)``, so uncertainty only ever grows.

Design references: ``docs/designs/s3-tracking-design.md`` §5.3 (motion
model) and §9 (provisional noise defaults). The noise scalars are
provisional values; moving them requires a note in the acceptance record.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

#: Acceleration process-noise standard deviation [m/s^2] (§9 provisional).
DEFAULT_PROCESS_NOISE_SD_M = 0.5
#: Ground-contact observation-noise standard deviation [m] (§9 provisional).
DEFAULT_OBS_NOISE_SD_M = 0.25


@dataclass(frozen=True)
class KalmanState:
    """Gaussian belief over the court-plane constant-velocity state.

    ``mean`` is ``(x_m, y_m, vx_m_s, vy_m_s)`` and ``covariance`` the 4x4
    float64 covariance of the same layout. The object is never mutated in
    place: every function returns a new state.
    """

    mean: np.ndarray
    covariance: np.ndarray


def init_kalman(
    x_m: float,
    y_m: float,
    *,
    pos_var: float = 0.05,
    vel_var: float = 4.0,
) -> KalmanState:
    """Start at ``(x_m, y_m)`` at rest, with independent axis variances."""
    mean = np.array([x_m, y_m, 0.0, 0.0], dtype=np.float64)
    covariance = np.diag([pos_var, pos_var, vel_var, vel_var]).astype(np.float64)
    return KalmanState(mean=mean, covariance=covariance)


def _transition(dt_s: float) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float64)
    matrix[0, 2] = dt_s
    matrix[1, 3] = dt_s
    return matrix


def _process_noise(dt_s: float, process_noise_sd: float) -> np.ndarray:
    """Discrete white-noise-acceleration Q per axis from ``abs(dt_s)``."""
    tau = abs(dt_s)
    if tau == 0.0:
        return np.zeros((4, 4), dtype=np.float64)
    q_scalar = process_noise_sd**2
    per_axis = q_scalar * np.array(
        [[tau**3 / 3.0, tau**2 / 2.0], [tau**2 / 2.0, tau]], dtype=np.float64
    )
    matrix = np.zeros((4, 4), dtype=np.float64)
    for pos_i, vel_i in ((0, 2), (1, 3)):
        matrix[np.ix_([pos_i, vel_i], [pos_i, vel_i])] = per_axis
    return matrix


def predict(
    state: KalmanState,
    dt_s: float,
    *,
    process_noise_sd: float = DEFAULT_PROCESS_NOISE_SD_M,
) -> KalmanState:
    """Propagate ``state`` by ``dt_s`` seconds.

    Negative ``dt_s`` is accepted and rewinds the mean along the velocity
    (the reverse scan before the anchor); the process noise always uses
    ``abs(dt_s)`` so the covariance never shrinks for lack of data.
    """
    transition = _transition(dt_s)
    mean = transition @ state.mean
    covariance = (
        transition @ state.covariance @ transition.T
        + _process_noise(dt_s, process_noise_sd)
    )
    covariance = (covariance + covariance.T) / 2.0
    return KalmanState(mean=mean, covariance=covariance)


def _innovation(
    state: KalmanState,
    meas_x_m: float,
    meas_y_m: float,
    obs_noise_sd: float,
    obs_cov: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(nu, S, R)``: innovation, its covariance, and the noise used.

    ``obs_cov`` (a 2x2 court covariance from the noise model) overrides the
    scalar ``obs_noise_sd`` when given; the scalar path stays the default so
    every existing caller keeps its exact behaviour.
    """
    residual = np.array([meas_x_m, meas_y_m], dtype=np.float64) - state.mean[:2]
    if obs_cov is None:
        noise = (obs_noise_sd**2) * np.eye(2, dtype=np.float64)
    else:
        noise = np.asarray(obs_cov, dtype=np.float64)
    innovation_cov = state.covariance[:2, :2] + noise
    return residual, innovation_cov, noise


def mahalanobis_distance(
    state: KalmanState,
    meas_x_m: float,
    meas_y_m: float,
    *,
    obs_noise_sd: float = DEFAULT_OBS_NOISE_SD_M,
    obs_cov: np.ndarray | None = None,
) -> float:
    """Normalised distance from ``state``'s predicted position to the
    observation, in units of the innovation covariance (predicted
    position covariance plus measurement noise)."""
    residual, innovation_cov, _noise = _innovation(
        state, meas_x_m, meas_y_m, obs_noise_sd, obs_cov
    )
    squared = residual @ np.linalg.solve(innovation_cov, residual)
    return float(np.sqrt(max(squared, 0.0)))


def update(
    state: KalmanState,
    meas_x_m: float,
    meas_y_m: float,
    *,
    obs_noise_sd: float = DEFAULT_OBS_NOISE_SD_M,
    obs_cov: np.ndarray | None = None,
) -> tuple[KalmanState, float]:
    """Fuse one court-plane observation, returning the new state and the
    Mahalanobis innovation distance measured *before* the update (so a
    caller can reject a suspect match with the value it arrived with).

    The Joseph-form covariance update keeps the result symmetric and
    positive semidefinite even under floating-point round-off; the noise
    term is ``K R K^T`` with ``R`` the scalar or matrix observation noise.
    """
    residual, innovation_cov, noise_matrix = _innovation(
        state, meas_x_m, meas_y_m, obs_noise_sd, obs_cov
    )
    # K = P H^T S^-1 with H selecting the position block.
    gain = state.covariance[:4, :2] @ np.linalg.inv(innovation_cov)
    mean = state.mean + gain @ residual

    identity = np.eye(4, dtype=np.float64)
    residual_gain = identity - gain @ np.hstack(
        (np.eye(2, dtype=np.float64), np.zeros((2, 2), dtype=np.float64))
    )
    noise = gain @ noise_matrix @ gain.T
    covariance = residual_gain @ state.covariance @ residual_gain.T + noise
    covariance = (covariance + covariance.T) / 2.0

    squared = residual @ np.linalg.solve(innovation_cov, residual)
    innovation_distance = float(np.sqrt(max(squared, 0.0)))
    return KalmanState(mean=mean, covariance=covariance), innovation_distance


def rts_smooth_states(
    filtered: Sequence[KalmanState],
    dt_s: Sequence[float],
    *,
    process_noise_sd: float = DEFAULT_PROCESS_NOISE_SD_M,
) -> list[KalmanState]:
    """Rauch-Tung-Striebel backward pass over one slot's filtered sequence.

    ``filtered[i]`` is the state after fusing mesh ``i`` and ``dt_s[i]`` the
    step from mesh ``i`` to mesh ``i+1`` (so ``len(dt_s) == len(filtered) -
    1``). The prediction that led into each filtered state is rebuilt with
    :func:`predict` - the same transition the filter ran - and every state
    but the last is then refined with the information the causal filter had
    not seen yet. The last state is returned unchanged; the result is a new
    list, the input is never mutated.
    """
    if len(dt_s) != max(len(filtered) - 1, 0):
        raise ValueError(
            f"expected {max(len(filtered) - 1, 0)} steps for {len(filtered)} states, got {len(dt_s)}"
        )
    if not filtered:
        return []
    smoothed = list(filtered)
    for index in range(len(filtered) - 2, -1, -1):
        transition = _transition(dt_s[index])
        predicted = predict(filtered[index], dt_s[index], process_noise_sd=process_noise_sd)
        # C = P_f F^T P_p^-1: how much of the smoothed future belongs here.
        gain = filtered[index].covariance @ transition.T @ np.linalg.inv(predicted.covariance)
        mean = filtered[index].mean + gain @ (smoothed[index + 1].mean - predicted.mean)
        covariance = (
            filtered[index].covariance
            + gain @ (smoothed[index + 1].covariance - predicted.covariance) @ gain.T
        )
        covariance = (covariance + covariance.T) / 2.0
        smoothed[index] = KalmanState(mean=mean, covariance=covariance)
    return smoothed
