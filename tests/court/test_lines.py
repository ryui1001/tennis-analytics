import cv2
import numpy as np

from tennis_analytics.court.lines import white_line_mask


def test_white_line_is_kept_and_background_is_dropped() -> None:
    frame = np.full((200, 200, 3), (60, 120, 60), np.uint8)
    cv2.line(frame, (10, 100), (190, 100), (255, 255, 255), 3)
    mask = white_line_mask(frame)
    assert mask[100, 100] == 255
    assert mask[10, 10] == 0


def test_empty_scene_returns_empty_mask() -> None:
    frame = np.full((50, 50, 3), (60, 120, 60), np.uint8)
    assert int(white_line_mask(frame).sum()) == 0


def test_mask_is_single_channel_uint8() -> None:
    frame = np.full((20, 30, 3), (60, 120, 60), np.uint8)
    mask = white_line_mask(frame)
    assert mask.shape == (20, 30)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 255}
