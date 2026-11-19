"""White line detection: mask, segments and collinear clustering."""

import cv2
import numpy as np


def white_line_mask(
    frame: np.ndarray,
    *,
    lightness_min: int = 180,
    chroma_max: float = 40.0,
) -> np.ndarray:
    """Return a 0/255 mask of bright, unsaturated pixels."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0].astype(np.float32)
    a = lab[:, :, 1].astype(np.float32) - 128.0
    b = lab[:, :, 2].astype(np.float32) - 128.0
    chroma = np.hypot(a, b)
    keep = (lightness >= lightness_min) & (chroma <= chroma_max)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    mask[keep] = 255
    return mask
