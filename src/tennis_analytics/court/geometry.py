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

# Soft tennis keeps one uniform net height across the whole width: the white
# tape runs post to post at 1.07 m, with none of the hard-court sag to 0.914 m
# at the centre. The two widths are the painted line and the tape's apparent
# thickness, which the corridor measurements use as their expected line width.
NET_HEIGHT_M = 1.07
COURT_LINE_WIDTH_M = 0.05
NET_TAPE_WIDTH_M = 0.07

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


@dataclass(frozen=True)
class CourtLine3D:
    """A straight court marking in three dimensions, given by its two endpoints.

    Painted lines lie on the ground (``z = 0``); the net tape is the one marking
    that stands above it. ``width_m`` is the marking's real width, which a
    projection turns into the expected apparent line width in pixels.
    """

    name: str
    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    width_m: float = COURT_LINE_WIDTH_M


@dataclass(frozen=True)
class CourtKeypoint3D:
    """A named court intersection in three dimensions."""

    name: str
    xyz_m: tuple[float, float, float]


def court_markings_3d(*, include_net: bool = True) -> tuple[CourtLine3D, ...]:
    """Return every painted line at ``z = 0``, and the net tape on top.

    The nine ground lines are the ones :func:`court_markings` returns, lifted
    into three dimensions so a 3D camera rig can project them; the tenth is the
    net's white band, which a low camera sees splitting the court in two.
    """
    lines = tuple(
        CourtLine3D(line.name, (line.p0[0], line.p0[1], 0.0), (line.p1[0], line.p1[1], 0.0))
        for line in court_markings()
    )
    if not include_net:
        return lines
    return lines + (
        CourtLine3D(
            "net_top",
            (-HALF_WIDTH_M, 0.0, NET_HEIGHT_M),
            (HALF_WIDTH_M, 0.0, NET_HEIGHT_M),
            width_m=NET_TAPE_WIDTH_M,
        ),
    )


def court_keypoints_3d(*, include_net: bool = True) -> tuple[CourtKeypoint3D, ...]:
    """Return the 14 ground intersections, plus the two net top corners.

    The first 14 follow :func:`court_keypoints` in the same fixed order, so
    code that indexes the 2D list keeps working on the 3D one.
    """
    points = tuple(
        CourtKeypoint3D(keypoint.name, (keypoint.xy_m[0], keypoint.xy_m[1], 0.0))
        for keypoint in court_keypoints()
    )
    if not include_net:
        return points
    return points + (
        CourtKeypoint3D("net_top_left", (-HALF_WIDTH_M, 0.0, NET_HEIGHT_M)),
        CourtKeypoint3D("net_top_right", (HALF_WIDTH_M, 0.0, NET_HEIGHT_M)),
    )


def sample_segment_3d(
    p0: tuple[float, float, float], p1: tuple[float, float, float], n: int
) -> np.ndarray:
    """Return ``n`` points evenly spaced from ``p0`` to ``p1``, endpoints included."""
    if n < 2:
        raise ValueError("n must be at least 2")
    start = np.asarray(p0, dtype=float)
    end = np.asarray(p1, dtype=float)
    t = np.linspace(0.0, 1.0, n)[:, None]
    return start + t * (end - start)
