"""The contract every person-detection backend speaks, and the registry.

A backend turns one frame into :class:`PersonObservation` records: a bbox,
pose keypoints with confidences, an estimated ground-contact pixel and — once
a court calibration is known — its metre position. Backends register under a
name so the acceptance CLI can compare several without importing them all.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.project import to_court_meters

ANKLE_KEYS = ("left_ankle", "right_ankle")
"""The two COCO keypoint names the ankle-visibility criterion looks at."""


@dataclass(frozen=True)
class PersonObservation:
    """Everything one detection says about one person in one frame."""

    bbox_px: tuple[float, float, float, float]
    key_px: dict[str, tuple[float, float]]
    key_conf: dict[str, float]
    contact_px: tuple[float, float] | None
    contact_m: tuple[float, float] | None
    contact_conf: float
    confidence: float
    backend: str


class PersonBackend(Protocol):
    """A detection strategy: name, per-frame ``detect``, and self-reporting.

    ``stats`` reports process facts (peak GPU MB, device, median latency)
    for ``metrics.json``; a backend with nothing to report returns ``{}``.
    """

    name: str

    def detect(self, frame_bgr: np.ndarray) -> list[PersonObservation]: ...

    def stats(self) -> dict[str, float]: ...


_BACKENDS: dict[str, Callable[[], PersonBackend]] = {}


def register_backend(name: str, factory: Callable[[], PersonBackend]) -> None:
    """Register ``factory`` under ``name``; re-registering replaces it."""
    _BACKENDS[name] = factory


def bbox_bottom_center(bbox_px: tuple[float, float, float, float]) -> tuple[float, float]:
    """Return ``((x0 + x1) / 2, y1)``: the middle of a bbox's bottom edge.

    One shared rule for the "no usable ankle keypoints" fallback: every
    consumer of the fallback foot point must agree with the scorer's.
    """
    x0, _, x1, y1 = bbox_px
    return (x0 + x1) / 2.0, y1


def available_backends() -> tuple[str, ...]:
    """Return every registered backend name, sorted."""
    return tuple(sorted(_BACKENDS))


def get_backend(name: str) -> PersonBackend:
    """Build and return the backend registered under ``name``."""
    if name not in _BACKENDS:
        raise KeyError(
            f"no backend {name!r} registered; available: {', '.join(available_backends()) or '(none)'}"
        )
    return _BACKENDS[name]()


def with_court_position(obs: PersonObservation, cal: Calibration) -> PersonObservation:
    """Return ``obs`` with ``contact_m`` filled from the calibration.

    An observation without a contact pixel is already honest about not
    knowing where the feet touch: it is returned unchanged, so nobody later
    mistakes a guess for a measurement.
    """
    if obs.contact_px is None:
        return obs
    metres = to_court_meters(cal, np.asarray(obs.contact_px, dtype=float))
    return replace(obs, contact_m=(float(metres[0]), float(metres[1])))
