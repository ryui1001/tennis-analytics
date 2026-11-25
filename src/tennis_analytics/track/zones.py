"""The continuation zone: the court zone widened by a gate, for deep slots.

Normal tracking reads boxes from the frozen S2 court gate
(:func:`tennis_analytics.pose.evaluate.within_court_zone`). A ``live`` slot
whose Kalman prediction has walked deep toward the fence, though, loses its
observations the moment the player chases a ball past that edge - so the
tracker may match such a slot from this wider ring instead. The ring is the
court zone plus ``CONTINUATION_GATE_M`` on every side; its extents are
probed from the shared gate itself, so the frozen margins live in exactly
one place and this module never restates them.
"""

from collections.abc import Callable

from tennis_analytics.pose.evaluate import within_court_zone

CONTINUATION_GATE_M = 4.5
"""How far beyond the court zone a deep slot may still be matched."""


def _court_zone_half_extent(probe: Callable[[float], bool], high: float = 60.0) -> float:
    """Bisect the largest ``v`` in [0, high] the court gate accepts."""
    lo = 0.0
    if not probe(lo):  # degenerate gate: nothing is inside, so nothing widens
        return 0.0
    if probe(high):
        return high
    while high - lo > 1e-9:
        mid = (lo + high) / 2.0
        if probe(mid):
            lo = mid
        else:
            high = mid
    return lo


_COURT_HALF_X_M = _court_zone_half_extent(lambda v: within_court_zone((v, 0.0)))
_COURT_HALF_Y_M = _court_zone_half_extent(lambda v: within_court_zone((0.0, v)))


def within_continuation_zone(
    point_m: tuple[float, float], *, gate_m: float = CONTINUATION_GATE_M
) -> bool:
    """Is ``point_m`` inside the court zone widened by ``gate_m`` on each side?

    Every court-zone point is inside by construction; the ring beyond it is
    what a deep live slot may reach for.
    """
    x_m, y_m = point_m
    return (
        abs(x_m) <= _COURT_HALF_X_M + gate_m and abs(y_m) <= _COURT_HALF_Y_M + gate_m
    )
