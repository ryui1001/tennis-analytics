"""Where a shoe actually touches the ground, and when to refuse to say.

A pose model's ankle sits tens of centimetres above the surface, so the
contact point is estimated by dropping vertically to the bottom of the
person's bbox. The real enemy is the cast shadow: a dark strip running away
from the feet along the ground would drag that drop into the shadow. A
candidate is therefore refused when it sits in a patch clearly darker than
the court around it, and that patch is a long, body-connected strip — the
shape of a cast shadow, not of a shoe.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

MIN_CONTACT_CONF = 0.3
"""Callers treat contact below this confidence as unusable."""

SHADOW_DARKNESS_RATIO = 0.6
"""A candidate patch this much darker than the court is shadow evidence."""

_COMPONENT_DARK_RATIO = 0.7
"""Fraction of court brightness below which a pixel joins the dark component."""

_MIN_COMPONENT_ASPECT = 3.0
"""A cast shadow strip is at least this much taller than it is wide."""

_PATCH_HALF = 2
_BODY_EDGE_MARGIN_PX = 10.0


@dataclass(frozen=True)
class ContactEstimate:
    """The contact pixel, how much to trust it, and why when it is refused."""

    px: tuple[float, float] | None
    conf: float
    reason: str


def estimate_contact(
    image_bgr: np.ndarray,
    ankles_px: Sequence[tuple[float, float]],
    person_bottom_px: float,
) -> ContactEstimate:
    """Drop from the ankles to ``person_bottom_px`` and refuse shadow landings.

    ``reason`` is ``"ok"``, ``"no_feet_visible"``, ``"in_shadow"`` or
    ``"off_frame"``. A refusal returns ``px=None, conf=0.0``: no number is
    better than a wrong one.
    """
    if not ankles_px:
        return ContactEstimate(None, 0.0, "no_feet_visible")
    u = sum(float(x) for x, _ in ankles_px) / len(ankles_px)
    height, width = image_bgr.shape[:2]
    if u < 0.0 or u >= width or person_bottom_px >= height or person_bottom_px < 0.0:
        return ContactEstimate(None, 0.0, "off_frame")
    grey = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if _in_cast_shadow(grey, u, float(person_bottom_px)):
        return ContactEstimate(None, 0.0, "in_shadow")
    conf = 0.9 if len(ankles_px) >= 2 else 0.6
    return ContactEstimate((u, float(person_bottom_px)), conf, "ok")


def _in_cast_shadow(grey: np.ndarray, u: float, bottom: float) -> bool:
    u_int = round(u)
    v_int = round(bottom)
    patch = grey[max(v_int - _PATCH_HALF, 0):v_int + _PATCH_HALF + 1,
                 max(u_int - _PATCH_HALF, 0):u_int + _PATCH_HALF + 1]
    if patch.size == 0:
        return False
    court = _court_brightness(grey, u_int, v_int)
    if court <= 0.0:
        return False
    if float(np.median(patch)) / court >= SHADOW_DARKNESS_RATIO:
        return False
    return _strip_touching_body(grey, u_int, v_int, court, bottom)


def _court_brightness(grey: np.ndarray, u: int, v: int) -> float:
    height, width = grey.shape
    boxes = [
        grey[max(v - 60, 0):max(v - 30, 1), max(u - 20, 0):min(u + 20, width)],
        grey[max(v + 30, 0):min(v + 60, height), max(u - 20, 0):min(u + 20, width)],
        grey[max(v - 10, 0):min(v + 10, height), max(u - 100, 0):max(u - 60, 1)],
        grey[max(v - 10, 0):min(v + 10, height), min(u + 60, width - 1):min(u + 100, width)],
    ]
    samples = [float(np.median(box)) for box in boxes if box.size > 0]
    if not samples:
        return 0.0
    return float(np.median(samples))


def _strip_touching_body(
    grey: np.ndarray, u: int, v: int, court: float, bottom: float
) -> bool:
    height, width = grey.shape
    region = grey[
        max(int(bottom) - int(_BODY_EDGE_MARGIN_PX), 0):height,
        max(u - 120, 0):min(u + 120, width),
    ]
    mask = (region < _COMPONENT_DARK_RATIO * court).astype(np.uint8)
    if mask[int(bottom) - max(int(bottom) - int(_BODY_EDGE_MARGIN_PX), 0),
            u - max(u - 120, 0)] == 0:
        return False
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n_labels <= 1:
        return False
    label = labels[
        int(bottom) - max(int(bottom) - int(_BODY_EDGE_MARGIN_PX), 0),
        u - max(u - 120, 0),
    ]
    _, _, w, h, _ = stats[label]
    if w <= 0 or h / w < _MIN_COMPONENT_ASPECT:
        return False
    top_y = max(int(bottom) - int(_BODY_EDGE_MARGIN_PX), 0) + int(stats[label][1])
    return top_y <= bottom + _BODY_EDGE_MARGIN_PX
