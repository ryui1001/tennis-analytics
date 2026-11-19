import json
from pathlib import Path

import pytest

from tennis_analytics.court.annotation import (
    CornerAnnotation,
    load_annotation,
    parse_corners,
    save_annotation,
)

VALID = [[10.0, 10.0], [110.0, 10.0], [110.0, 60.0], [10.0, 60.0]]


def test_annotation_rejects_wrong_corner_order(tmp_path: Path) -> None:
    ann = CornerAnnotation("x.mp4", 0, 0.0, [[0, 0], [10, 10], [10, 0], [0, 10]])
    with pytest.raises(ValueError):
        save_annotation(ann, tmp_path / "ann.json")


def test_annotation_round_trip(tmp_path: Path) -> None:
    ann = CornerAnnotation("x.mp4", 7, 1.25, VALID)
    path = tmp_path / "ann.json"
    save_annotation(ann, path)
    assert load_annotation(path) == ann


def test_load_rejects_wrong_corner_order(tmp_path: Path) -> None:
    path = tmp_path / "ann.json"
    path.write_text(
        json.dumps(
            {
                "video": "x.mp4",
                "frame_index": 0,
                "frame_time_s": 0.0,
                "corners_px": [[0, 0], [10, 0], [0, 10], [10, 10]],
            }
        )
    )
    with pytest.raises(ValueError):
        load_annotation(path)


def test_parse_corners_accepts_a_semicolon_list() -> None:
    assert parse_corners("10,10;110,10;110,60;10,60") == VALID


def test_parse_corners_rejects_the_wrong_count() -> None:
    with pytest.raises(ValueError):
        parse_corners("10,10;110,10;110,60")


def test_parse_corners_rejects_a_wrong_corner_order() -> None:
    with pytest.raises(ValueError):
        parse_corners("0,0;10,10;10,0;0,10")
