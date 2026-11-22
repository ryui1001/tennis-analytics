"""Court template geometry in metres.

The origin is the centre of the net. ``x`` runs across the width, ``y`` along
the length, and the ground plane is ``z = 0``.
"""

from dataclasses import dataclass

import numpy as np

COURT_LENGTH_M = 23.77
COURT_WIDTH_M = 10.97
SINGLES_WIDTH_M = 8.23
SERVICE_LINE_FROM_NET_M = 6.40
HALF_LENGTH_M = COURT_LENGTH_M / 2
HALF_WIDTH_M = COURT_WIDTH_M / 2
HALF_SINGLES_WIDTH_M = SINGLES_WIDTH_M / 2
# y is measured from the net, and the rulebook places the service line 6.40 m
# from the net (the service centre line spans the two service lines and is
# 12.80 m long). 11.885 - 6.40 = 5.485 m is the baseline-to-service-line
# distance; an earlier revision of this constant mistook it for the y value.
SERVICE_LINE_Y_M = SERVICE_LINE_FROM_NET_M

# The four court corners as one shared, read-only template, ordered near-left,
# near-right, far-right, far-left. Solvers, evaluators and drawing code index
# this order directly, so it must not change.
COURT_CORNERS_M: np.ndarray = np.array(
    [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ],
    dtype=float,
)

# Sample counts shared by every marking-measuring path (solve, batched and
# evaluation), so evidence is always gathered and gated under one rule:
# ``MARKING_SAMPLES`` probes per marking, and a reading needs at least
# ``MIN_SAMPLES_INSIDE`` probes kept by the frame to count at all.
MARKING_SAMPLES = 40
MIN_SAMPLES_INSIDE = 12


@dataclass(frozen=True)
class CourtLine:
    """A straight court marking, given by its two endpoints in metres."""

    name: str
    p0: tuple[float, float]
    p1: tuple[float, float]


@dataclass(frozen=True)
class CourtKeypoint:
    """A named intersection of court lines, given in metres."""

    name: str
    xy_m: tuple[float, float]


def court_template() -> tuple[CourtLine, ...]:
    """Return the four outer lines that fix the court homography."""
    return (
        CourtLine("baseline_near", (-HALF_WIDTH_M, -HALF_LENGTH_M), (HALF_WIDTH_M, -HALF_LENGTH_M)),
        CourtLine("baseline_far", (-HALF_WIDTH_M, HALF_LENGTH_M), (HALF_WIDTH_M, HALF_LENGTH_M)),
        CourtLine("sideline_left", (-HALF_WIDTH_M, -HALF_LENGTH_M), (-HALF_WIDTH_M, HALF_LENGTH_M)),
        CourtLine("sideline_right", (HALF_WIDTH_M, -HALF_LENGTH_M), (HALF_WIDTH_M, HALF_LENGTH_M)),
    )


def court_markings() -> tuple[CourtLine, ...]:
    """Return every painted line of the doubles court.

    The first four entries are the outer rectangle, the lines that fix the
    homography. The rest are interior markings used to check a fitted
    homography against evidence it was not computed from.
    """
    return (
        CourtLine("baseline_near", (-HALF_WIDTH_M, -HALF_LENGTH_M), (HALF_WIDTH_M, -HALF_LENGTH_M)),
        CourtLine("baseline_far", (-HALF_WIDTH_M, HALF_LENGTH_M), (HALF_WIDTH_M, HALF_LENGTH_M)),
        CourtLine("sideline_left", (-HALF_WIDTH_M, -HALF_LENGTH_M), (-HALF_WIDTH_M, HALF_LENGTH_M)),
        CourtLine("sideline_right", (HALF_WIDTH_M, -HALF_LENGTH_M), (HALF_WIDTH_M, HALF_LENGTH_M)),
        CourtLine(
            "service_near",
            (-HALF_SINGLES_WIDTH_M, -SERVICE_LINE_Y_M),
            (HALF_SINGLES_WIDTH_M, -SERVICE_LINE_Y_M),
        ),
        CourtLine(
            "service_far",
            (-HALF_SINGLES_WIDTH_M, SERVICE_LINE_Y_M),
            (HALF_SINGLES_WIDTH_M, SERVICE_LINE_Y_M),
        ),
        CourtLine("singles_left", (-HALF_SINGLES_WIDTH_M, -HALF_LENGTH_M), (-HALF_SINGLES_WIDTH_M, HALF_LENGTH_M)),
        CourtLine("singles_right", (HALF_SINGLES_WIDTH_M, -HALF_LENGTH_M), (HALF_SINGLES_WIDTH_M, HALF_LENGTH_M)),
        CourtLine("centre_service", (0.0, -SERVICE_LINE_Y_M), (0.0, SERVICE_LINE_Y_M)),
    )


def court_keypoints() -> tuple[CourtKeypoint, ...]:
    """Return the 14 intersections of the doubles court, in spec order.

    The order is fixed by Section 1 of the S1 court calibration design and is
    relied upon by downstream template matching and keypoint export.
    """
    return (
        CourtKeypoint("baseline_far_left", (-HALF_WIDTH_M, HALF_LENGTH_M)),
        CourtKeypoint("baseline_far_right", (HALF_WIDTH_M, HALF_LENGTH_M)),
        CourtKeypoint("baseline_near_left", (-HALF_WIDTH_M, -HALF_LENGTH_M)),
        CourtKeypoint("baseline_near_right", (HALF_WIDTH_M, -HALF_LENGTH_M)),
        CourtKeypoint("singles_left_far", (-HALF_SINGLES_WIDTH_M, HALF_LENGTH_M)),
        CourtKeypoint("singles_left_near", (-HALF_SINGLES_WIDTH_M, -HALF_LENGTH_M)),
        CourtKeypoint("singles_right_far", (HALF_SINGLES_WIDTH_M, HALF_LENGTH_M)),
        CourtKeypoint("singles_right_near", (HALF_SINGLES_WIDTH_M, -HALF_LENGTH_M)),
        CourtKeypoint("service_far_left", (-HALF_SINGLES_WIDTH_M, SERVICE_LINE_Y_M)),
        CourtKeypoint("service_far_right", (HALF_SINGLES_WIDTH_M, SERVICE_LINE_Y_M)),
        CourtKeypoint("service_near_left", (-HALF_SINGLES_WIDTH_M, -SERVICE_LINE_Y_M)),
        CourtKeypoint("service_near_right", (HALF_SINGLES_WIDTH_M, -SERVICE_LINE_Y_M)),
        CourtKeypoint("centre_far", (0.0, SERVICE_LINE_Y_M)),
        CourtKeypoint("centre_near", (0.0, -SERVICE_LINE_Y_M)),
    )


def sample_segment(p0: tuple[float, float], p1: tuple[float, float], n: int) -> np.ndarray:
    """Return ``n`` points evenly spaced from ``p0`` to ``p1``, endpoints included."""
    if n < 2:
        raise ValueError("n must be at least 2")
    start = np.asarray(p0, dtype=float)
    end = np.asarray(p1, dtype=float)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return start + t * (end - start)
