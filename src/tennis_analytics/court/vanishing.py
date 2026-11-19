"""Direction families and vanishing points of detected court lines."""

import numpy as np

from tennis_analytics.court.lines import InfiniteLine


def _angle_between(a: np.ndarray, b: np.ndarray) -> float:
    cosine = abs(float(np.dot(a, b)))
    return float(np.degrees(np.arccos(np.clip(cosine, 0.0, 1.0))))


def split_directions(
    lines: list[InfiniteLine],
    *,
    angle_tol_deg: float = 10.0,
) -> tuple[list[InfiniteLine], list[InfiniteLine]]:
    """Partition lines into two families of parallel directions.

    Directions are compared modulo 180 degrees, so a normal and its negation
    belong to the same family. Families beyond the two largest are folded into
    the nearer one so no detected line is silently dropped.
    """
    families: list[list[InfiniteLine]] = []
    for line in lines:
        for family in families:
            if _angle_between(line.normal, family[0].normal) <= angle_tol_deg:
                family.append(line)
                break
        else:
            families.append([line])
    families.sort(key=len, reverse=True)
    if not families:
        return [], []
    if len(families) == 1:
        return families[0], []
    first, second = families[0], families[1]
    for extra in families[2:]:
        for line in extra:
            nearest = min((first, second), key=lambda f: _angle_between(line.normal, f[0].normal))
            nearest.append(line)
    return first, second


def vanishing_point(lines: list[InfiniteLine]) -> np.ndarray:
    """Return the homogeneous point closest to every line.

    The point is normalised so that ``vp[2] == 1`` when it is finite, and to
    unit length when it lies at infinity.
    """
    if len(lines) < 2:
        raise ValueError("at least two lines are needed")
    constraints = np.array([[line.normal[0], line.normal[1], line.offset] for line in lines])
    _, _, vh = np.linalg.svd(constraints)
    point = vh[-1]
    point = point / np.linalg.norm(point)
    if abs(point[2]) > 1e-9:
        point = point / point[2]
    elif point[0] < 0 or (np.isclose(point[0], 0.0) and point[1] < 0):
        point = -point
    return point


def line_intersection(a: InfiniteLine, b: InfiniteLine) -> np.ndarray | None:
    """Return the finite intersection of two lines, or ``None`` if parallel."""
    line_a = np.array([a.normal[0], a.normal[1], a.offset])
    line_b = np.array([b.normal[0], b.normal[1], b.offset])
    point = np.cross(line_a, line_b)
    if abs(point[2]) <= 1e-9 * np.linalg.norm(point):
        return None
    return point[:2] / point[2]
