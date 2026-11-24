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
    if _in_cast_shadow(image_bgr, u, float(person_bottom_px)):
        return ContactEstimate(None, 0.0, "in_shadow")
    conf = _CONTACT_CONF_TWO_ANKLES if len(ankles_px) >= 2 else _CONTACT_CONF_ONE_ANKLE
    return ContactEstimate((u, float(person_bottom_px)), conf, "ok")


def _in_cast_shadow(image_bgr: np.ndarray, u: float, bottom: float) -> bool:
    # Only the pixels this decision can read are converted: the court-ring
    # ROI first, and the body strip below the feet only once the patch
    # actually looks darker than the court. Grayscale conversion is
    # per-pixel, so converting a slice equals slicing the full conversion.
    height, width = image_bgr.shape[:2]
    u_int = round(u)
    v_int = round(bottom)
    roi_top = max(0, v_int - _COURT_RING_FAR_PX)
    roi_left = max(0, u_int - _COURT_SIDE_FAR_PX)
    grey = cv2.cvtColor(
        image_bgr[
            roi_top:min(height, v_int + _COURT_RING_FAR_PX + 1),
            roi_left:min(width, u_int + _COURT_SIDE_FAR_PX + 1),
        ],
        cv2.COLOR_BGR2GRAY,
    )
    lu = u_int - roi_left
    lv = v_int - roi_top
    patch = grey[max(lv - _PATCH_HALF, 0):lv + _PATCH_HALF + 1,
                 max(lu - _PATCH_HALF, 0):lu + _PATCH_HALF + 1]
    if patch.size == 0:
        return False
    court = _court_brightness(grey, lu, lv)
    if court <= 0.0:
        return False
    if float(np.median(patch)) / court >= SHADOW_DARKNESS_RATIO:
        return False
    region_top = max(int(bottom) - int(_BODY_EDGE_MARGIN_PX), 0)
    column_left = max(u_int - _BODY_HORIZON_HALF_PX, 0)
    strip = cv2.cvtColor(
        image_bgr[region_top:height, column_left:min(u_int + _BODY_HORIZON_HALF_PX, width)],
        cv2.COLOR_BGR2GRAY,
    )
    return _strip_touching_body(strip, u_int, bottom, court, region_top, column_left)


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
    strip: np.ndarray,
    u: int,
    bottom: float,
    court: float,
    region_top: int,
    column_left: int,
) -> bool:
    row_in_region = int(bottom) - region_top
    column_in_region = u - column_left
    # A bright candidate pixel can never join the dark component, so refuse
    # it before paying for the mask and the connected-component labelling.
    if strip[row_in_region, column_in_region] >= _COMPONENT_DARK_RATIO * court:
        return False
    mask = (strip < _COMPONENT_DARK_RATIO * court).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n_labels <= 1:
        return False
    label = labels[row_in_region, column_in_region]
    _, _, w, h, _ = stats[label]
    if w <= 0 or h / w < _MIN_COMPONENT_ASPECT:
        return False
    top_y = region_top + int(stats[label][1])
    return top_y <= bottom + _BODY_EDGE_MARGIN_PX
