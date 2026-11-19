"""Homography application and line transfer between court metres and pixels."""

import math

import numpy as np


def _check_points(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    return pts


def _apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = _check_points(pts)
    homogeneous = np.hstack([pts, np.ones((len(pts), 1))])
    mapped = homogeneous @ np.asarray(H, dtype=float).T
    if np.any(np.isclose(mapped[:, 2], 0.0)):
        raise ValueError("point maps to the horizon (w = 0)")
    return mapped[:, :2] / mapped[:, 2:3]


def _distortion_centre(image_shape: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Principal point ``(W / 2, H / 2)`` and focal scale ``max(W, H)``."""
    h, w = image_shape
    return np.array([w / 2.0, h / 2.0]), float(max(w, h))


def undistort_points(
    pts_px: np.ndarray, k1: float, image_shape: tuple[int, int]
) -> np.ndarray:
    """Remove first-order radial distortion from pixel coordinates.

    For ``k1 < 0`` the model maps radii past ``r_fold = sqrt(-1/(3 k1))``
    back through the principal point, and ``distort_points`` cannot invert
    the result. Observed offsets are therefore saturated at the fold so the
    output stays on the same side as the input and remains invertible.
    """
    pts_px = _check_points(pts_px)
    centre, f = _distortion_centre(image_shape)
    d = pts_px - centre
    raw_r = np.hypot(d[:, 0], d[:, 1])
    r = np.clip(raw_r / f, 0.0, 8.0)
    if k1 < 0.0:
        np.clip(r, 0.0, math.sqrt(-1.0 / (3.0 * k1)), out=r)
    radius = r * (1.0 + k1 * r * r) * f
    unit = np.divide(d, raw_r[:, np.newaxis], out=np.zeros_like(d), where=raw_r[:, np.newaxis] > 0.0)
    return centre + unit * radius[:, np.newaxis]


def distort_points(
    pts_undist_px: np.ndarray, k1: float, image_shape: tuple[int, int]
) -> np.ndarray:
    """Apply first-order radial distortion to undistorted pixel coordinates.

    Inverts ``d_d (1 + k1 |d_d|^2 / f^2) = d_u`` with damped Newton steps,
    because the distorted radius appears on both sides of the equation.

    Offsets are clamped to eight focal scales: least-squares trial steps can
    land astronomically far off-frame and squaring such an offset overflows
    float64, while no in-frame point comes anywhere near the clamp. For
    ``k1 < 0`` the map folds at ``r_fold = sqrt(-1/(3 k1))``; offsets beyond
    the fold's image saturate to the fold radius instead of iterating
    through the flip, so every output is finite and invertible.
    """
    pts_undist_px = _check_points(pts_undist_px)
    if k1 == 0.0:
        return pts_undist_px.copy()
    centre, f = _distortion_centre(image_shape)
    limit = 8.0 * f
    d_u = np.clip(pts_undist_px - centre, -limit, limit)
    if k1 < 0.0:
        r_fold = math.sqrt(-1.0 / (3.0 * k1))
        cap = min(r_fold, 8.0) * f
    else:
        r_fold = 0.0
        cap = limit
    d_d = d_u.copy()
    for _ in range(8):
        np.clip(d_d, -cap, cap, out=d_d)
        r2 = (d_d[:, 0] ** 2 + d_d[:, 1] ** 2) / f**2
        scale = 1.0 + k1 * r2
        derivative = 1.0 + 3.0 * k1 * r2
        d_d = d_d - (d_d * scale[:, np.newaxis] - d_u) / np.maximum(derivative, 0.2)[
            :, np.newaxis
        ]
    np.clip(d_d, -cap, cap, out=d_d)
    if k1 < 0.0:
        s = np.hypot(d_u[:, 0], d_u[:, 1]) / f
        s_fold = r_fold * (1.0 + k1 * r_fold * r_fold)
        beyond = s >= s_fold
        if beyond.any():
            raw = s[beyond] * f
            unit = d_u[beyond] / raw[:, np.newaxis]
            d_d[beyond] = unit * (r_fold * f)
    return centre + d_d


def court_to_image(
    H: np.ndarray,
    pts_m: np.ndarray,
    *,
    k1: float = 0.0,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Map court-plane points in metres to image pixels.

    When ``k1`` and ``image_shape`` are given, radial distortion is applied
    after the planar mapping.
    """
    pts_px = _apply_homography(H, pts_m)
    if k1 != 0.0 and image_shape is not None:
        pts_px = distort_points(pts_px, k1, image_shape)
    return pts_px


def image_to_court(
    H: np.ndarray,
    pts_px: np.ndarray,
    *,
    k1: float = 0.0,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Map image pixels to court-plane points in metres.

    When ``k1`` and ``image_shape`` are given, radial distortion is removed
    before the planar mapping.
    """
    if k1 != 0.0 and image_shape is not None:
        pts_px = undistort_points(pts_px, k1, image_shape)
    return _apply_homography(np.linalg.inv(np.asarray(H, dtype=float)), pts_px)


def quadrilateral_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return the homography mapping four ``src`` points onto four ``dst`` points.

    Same four-point solve as ``cv2.getPerspectiveTransform``, but in float64.
    A least-squares refinement of the corners moves them by around 1e-4 pixels,
    and a float32 mapping rounds those steps away, which stops the optimiser
    from making any progress.
    """
    src = np.asarray(src, dtype=float).reshape(4, 2)
    dst = np.asarray(dst, dtype=float).reshape(4, 2)
    rows: list[list[float]] = []
    values: list[float] = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y])
        values.append(u)
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y])
        values.append(v)
    solution, *_ = np.linalg.lstsq(np.asarray(rows), np.asarray(values), rcond=None)
    return np.append(solution, 1.0).reshape(3, 3)


def _normalise_line(line: np.ndarray) -> np.ndarray:
    line = np.asarray(line, dtype=float)
    norm = np.hypot(line[0], line[1])
    if np.isclose(norm, 0.0):
        raise ValueError("line has no direction")
    line = line / norm
    first_nonzero = np.flatnonzero(np.abs(line[:2]) > 1e-12)[0]
    if line[first_nonzero] < 0:
        line = -line
    return line


def line_from_points(p0, p1) -> np.ndarray:
    """Return homogeneous line coefficients ``(a, b, c)`` with a unit normal."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    line = np.cross([p0[0], p0[1], 1.0], [p1[0], p1[1], 1.0])
    return _normalise_line(line)


def transfer_line(H: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Map a court-plane line to the image: ``l' ~ inv(H).T @ l``."""
    mapped = np.linalg.inv(np.asarray(H, dtype=float)).T @ np.asarray(line, dtype=float)
    return _normalise_line(mapped)


def point_line_distance(pts: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Signed-free perpendicular distance from points to a unit-normal line."""
    pts = np.asarray(pts, dtype=float)
    line = np.asarray(line, dtype=float)
    return np.abs(pts @ line[:2] + line[2])
