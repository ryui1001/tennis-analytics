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
_BODY_HORIZON_HALF_PX = 120
"""Half-width of the vertical strip searched for a body-connected dark component."""

_COURT_RING_NEAR_PX = 30
_COURT_RING_FAR_PX = 60
_COURT_BAND_HALF_PX = 10
_COURT_COLUMN_HALF_PX = 20
_COURT_SIDE_NEAR_PX = 60
_COURT_SIDE_FAR_PX = 100
"""Distances of the court sample rings around a candidate: two along the
vertical (above/below), two along the horizontal (left/right)."""

_CONTACT_CONF_TWO_ANKLES = 0.9
_CONTACT_CONF_ONE_ANKLE = 0.6
"""Both ankles visible and agreeing is stronger evidence than a single one."""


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
    conf = _CONTACT_CONF_TWO_ANKLES if len(ankles_px) >= 2 else _CONTACT_CONF_ONE_ANKLE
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
    n, f = _COURT_RING_NEAR_PX, _COURT_RING_FAR_PX
    col = _COURT_COLUMN_HALF_PX
    side, sn, sf = _COURT_BAND_HALF_PX, _COURT_SIDE_NEAR_PX, _COURT_SIDE_FAR_PX
    boxes = [
        grey[max(v - f, 0):max(v - n, 1), max(u - col, 0):min(u + col, width)],
        grey[max(v + n, 0):min(v + f, height), max(u - col, 0):min(u + col, width)],
        grey[max(v - side, 0):min(v + side, height), max(u - sf, 0):max(u - sn, 1)],
        grey[max(v - side, 0):min(v + side, height), min(u + sn, width - 1):min(u + sf, width)],
    ]
    samples = [float(np.median(box)) for box in boxes if box.size > 0]
    if not samples:
        return 0.0
    return float(np.median(samples))


def _strip_touching_body(
    grey: np.ndarray, u: int, v: int, court: float, bottom: float
) -> bool:
    height, width = grey.shape
    region_top = max(int(bottom) - int(_BODY_EDGE_MARGIN_PX), 0)
    column_left = max(u - _BODY_HORIZON_HALF_PX, 0)
    row_in_region = int(bottom) - region_top
    column_in_region = u - column_left
    region = grey[
        region_top:height,
        column_left:min(u + _BODY_HORIZON_HALF_PX, width),
    ]
    mask = (region < _COMPONENT_DARK_RATIO * court).astype(np.uint8)
    if mask[row_in_region, column_in_region] == 0:
        return False
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n_labels <= 1:
        return False
    label = labels[row_in_region, column_in_region]
    _, _, w, h, _ = stats[label]
    if w <= 0 or h / w < _MIN_COMPONENT_ASPECT:
        return False
    top_y = region_top + int(stats[label][1])
    return top_y <= bottom + _BODY_EDGE_MARGIN_PX
