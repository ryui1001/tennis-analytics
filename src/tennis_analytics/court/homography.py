"""Homography application and line transfer between court metres and pixels."""

import numpy as np


def _apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    homogeneous = np.hstack([pts, np.ones((len(pts), 1))])
    mapped = homogeneous @ np.asarray(H, dtype=float).T
    if np.any(np.isclose(mapped[:, 2], 0.0)):
        raise ValueError("point maps to the horizon (w = 0)")
    return mapped[:, :2] / mapped[:, 2:3]


def court_to_image(H: np.ndarray, pts_m: np.ndarray) -> np.ndarray:
    """Map court-plane points in metres to image pixels."""
    return _apply_homography(H, pts_m)


def image_to_court(H: np.ndarray, pts_px: np.ndarray) -> np.ndarray:
    """Map image pixels to court-plane points in metres."""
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
