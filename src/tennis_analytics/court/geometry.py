"""Court template geometry in metres.

The origin is the centre of the net. ``x`` runs across the width, ``y`` along
the length, and the ground plane is ``z = 0``.
"""

from dataclasses import dataclass

import numpy as np

COURT_LENGTH_M = 23.77
COURT_WIDTH_M = 10.97
HALF_LENGTH_M = COURT_LENGTH_M / 2
HALF_WIDTH_M = COURT_WIDTH_M / 2


@dataclass(frozen=True)
class CourtLine:
    """A straight court marking, given by its two endpoints in metres."""

    name: str
    p0: tuple[float, float]
    p1: tuple[float, float]


def court_template() -> tuple[CourtLine, ...]:
    """Return the four outer lines that fix the court homography."""
    return (
        CourtLine("baseline_near", (-HALF_WIDTH_M, -HALF_LENGTH_M), (HALF_WIDTH_M, -HALF_LENGTH_M)),
        CourtLine("baseline_far", (-HALF_WIDTH_M, HALF_LENGTH_M), (HALF_WIDTH_M, HALF_LENGTH_M)),
        CourtLine("sideline_left", (-HALF_WIDTH_M, -HALF_LENGTH_M), (-HALF_WIDTH_M, HALF_LENGTH_M)),
        CourtLine("sideline_right", (HALF_WIDTH_M, -HALF_LENGTH_M), (HALF_WIDTH_M, HALF_LENGTH_M)),
    )


def sample_segment(p0, p1, n: int) -> np.ndarray:
    """Return ``n`` points evenly spaced from ``p0`` to ``p1``, endpoints included."""
    if n < 2:
        raise ValueError("n must be at least 2")
    start = np.asarray(p0, dtype=float)
    end = np.asarray(p1, dtype=float)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return start + t * (end - start)
