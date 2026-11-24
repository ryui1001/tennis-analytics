"""Drop detections that hold one spot outside the lines for tens of seconds.

Crowd, umpires and ball kids sit just outside the court lines but inside the
S2 court-zone margin, so the frozen zone gate keeps them and they pollute
the anchor search and reacquisition with boxes no player owns. A real
player lingers too, but not for ten seconds without moving: the filter
therefore judges only observations outside the lines (the court interior
belongs to the players, always) and only when the whole observation set is
long enough to tell stillness from a short clip.

Clustering is greedy on a running centroid: an observation joins the nearest
cluster whose centroid is within ``STATIONARY_RADIUS_M``. A walking person
drags the centroid along, so the final tightness re-check against that
centroid rejects them; a seated spectator never leaves it.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

from tennis_analytics.court.geometry import HALF_LENGTH_M, HALF_WIDTH_M
from tennis_analytics.track.observation import TrackObservation

STATIONARY_MIN_SPAN_S = 10.0
"""Shorter observation sets (and shorter holds) pass through: not enough time
to tell a standing player from a seated spectator."""

STATIONARY_RADIUS_M = 0.75
"""How tight a cluster must hold around its centroid to count as still."""

STATIONARY_MIN_SAMPLES = 10
"""Fewer detections at one spot is flicker, not evidence of a non-player."""


@dataclass
class _Cluster:
    cx: float
    cy: float
    count: int
    t_min: float
    t_max: float
    members: list[int] = field(default_factory=list)

    def add(self, x_m: float, y_m: float, t_s: float, index: int) -> None:
        self.cx = (self.cx * self.count + x_m) / (self.count + 1)
        self.cy = (self.cy * self.count + y_m) / (self.count + 1)
        self.count += 1
        self.t_min = min(self.t_min, t_s)
        self.t_max = max(self.t_max, t_s)
        self.members.append(index)


def filter_stationary_non_players(
    observations: Sequence[TrackObservation],
) -> tuple[list[TrackObservation], int]:
    """Split into ``(kept list, dropped count)``.

    Observations without metres pass through untouched - they are reported,
    never placed, by the rest of the pipeline anyway. The kept list keeps
    the input's order.
    """
    if not observations:
        return [], 0
    times = [obs.t_s for obs in observations]
    if max(times) - min(times) < STATIONARY_MIN_SPAN_S:
        return list(observations), 0

    clusters: list[_Cluster] = []
    for index, obs in sorted(
        enumerate(observations), key=lambda pair: (pair[1].t_s, pair[1].det_index)
    ):
        if obs.contact_m is None:
            continue
        x_m, y_m = obs.contact_m
        if abs(x_m) <= HALF_WIDTH_M and abs(y_m) <= HALF_LENGTH_M:
            continue  # inside the lines: players own the court, never judged
        best: _Cluster | None = None
        best_d = STATIONARY_RADIUS_M
        for cluster in clusters:
            d = math.hypot(x_m - cluster.cx, y_m - cluster.cy)
            if d <= best_d:
                best, best_d = cluster, d
        if best is None:
            clusters.append(_Cluster(x_m, y_m, 1, obs.t_s, obs.t_s, [index]))
        else:
            best.add(x_m, y_m, obs.t_s, index)

    dropped: set[int] = set()
    for cluster in clusters:
        if cluster.count < STATIONARY_MIN_SAMPLES:
            continue
        if cluster.t_max - cluster.t_min < STATIONARY_MIN_SPAN_S:
            continue
        if _holds_tight(cluster, observations):
            dropped.update(cluster.members)
    kept = [obs for index, obs in enumerate(observations) if index not in dropped]
    return kept, len(dropped)


def _holds_tight(cluster: _Cluster, observations: Sequence[TrackObservation]) -> bool:
    """Every member within the radius of the *final* centroid (no slow drift)."""
    for index in cluster.members:
        point = observations[index].contact_m
        if point is None:
            continue
        if math.hypot(point[0] - cluster.cx, point[1] - cluster.cy) > STATIONARY_RADIUS_M:
            return False
    return True
