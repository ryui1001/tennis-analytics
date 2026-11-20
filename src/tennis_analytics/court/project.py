"""The one funnel between image pixels and court metres, distortion included.

Every conversion must carry the calibration's ``k1`` and ``image_shape``: the
bare :mod:`tennis_analytics.court.homography` functions convert as if nothing
was distorted when those are missing, so calling them from outside this
module (or the ``court`` package that fits them) is how silent pixel-to-metre
bugs are born.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.homography import court_to_image, image_to_court


def to_court_meters(cal: Calibration, pts_px: np.ndarray) -> np.ndarray:
    """Convert image pixels to court metres through ``(H, k1, image_shape)``."""
    return _convert(pts_px, lambda pts: image_to_court(
        cal.H, pts, k1=cal.k1, image_shape=tuple(cal.image_shape)
    ))


def to_image_pixels(
    cal: Calibration,
    pts_m: np.ndarray,
    *,
    image_shape: tuple[int, int] | None = None,
) -> np.ndarray:
    """Convert court metres to image pixels through ``(H, k1)``.

    ``image_shape`` only overrides the distortion centre when drawing onto a
    frame whose size differs from the calibrated one.
    """
    shape = tuple(image_shape) if image_shape is not None else tuple(cal.image_shape)
    return _convert(pts_m, lambda pts: court_to_image(
        cal.H, pts, k1=cal.k1, image_shape=shape
    ))


def _convert(points: np.ndarray, forward: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    single = pts.ndim == 1
    if single:
        pts = pts.reshape(1, 2)
    result = forward(pts)
    return result[0] if single else result
