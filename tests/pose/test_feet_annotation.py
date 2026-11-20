"""Tests for the foot-contact ground-truth reader and writer."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from tennis_analytics.pose.feet_annotation import (
    MIN_FOOT_SEPARATION_PX,
    AnnotatedPlayer,
    FeetAnnotation,
    contact_from_feet,
    load_feet_annotation,
    save_feet_annotation,
)

IMAGE_SHAPE = (1080, 1920)


def _player(
    label: str,
    *feet: tuple[float, float],
    fully_in_frame: bool = True,
) -> AnnotatedPlayer:
    return AnnotatedPlayer(
        label=label,
        feet_px=feet,
        contact_px=contact_from_feet(feet),
        fully_in_frame=fully_in_frame,
        both_feet_visible=len(feet) == 2,
    )


def _annotation(*players: AnnotatedPlayer) -> FeetAnnotation:
    return FeetAnnotation(
        video="clip-60p.mp4",
        frame_time_s=10.0,
        frame_index=600,
        image_shape=IMAGE_SHAPE,
        shot_start_s=5.0,
        shot_end_s=20.0,
        players=players
        or (
            _player("1", (400.0, 700.0), (414.0, 704.0)),
            _player("2", (900.0, 650.0), (918.0, 656.0)),
        ),
    )


def test_round_trip_keeps_players_and_contact(tmp_path: Path) -> None:
    ann = _annotation()
    path = tmp_path / "clip-60p_t10.0.json"
    save_feet_annotation(ann, path)
    assert load_feet_annotation(path) == ann


def test_contact_from_feet_is_the_midpoint_of_two_clicks() -> None:
    assert contact_from_feet([(10.0, 20.0), (12.0, 24.0)]) == (11.0, 22.0)


def test_one_visible_foot_is_kept_as_is() -> None:
    assert contact_from_feet([(10.0, 20.0)]) == (10.0, 20.0)


def test_single_player_file_is_rejected(tmp_path: Path) -> None:
    ann = _annotation(_player("1", (400.0, 700.0), (414.0, 704.0)))
    with pytest.raises(ValueError, match="player"):
        save_feet_annotation(ann, tmp_path / "one.json")


def test_duplicate_labels_are_rejected(tmp_path: Path) -> None:
    ann = _annotation(
        _player("1", (400.0, 700.0), (414.0, 704.0)),
        _player("1", (900.0, 650.0), (918.0, 656.0)),
    )
    with pytest.raises(ValueError, match="label"):
        save_feet_annotation(ann, tmp_path / "dup.json")


def test_coordinate_outside_the_image_is_rejected(tmp_path: Path) -> None:
    ann = _annotation(
        _player("1", (1919.0, 700.0), (1930.0, 704.0)),
        _player("2", (900.0, 650.0), (918.0, 656.0)),
    )
    with pytest.raises(ValueError, match="image"):
        save_feet_annotation(ann, tmp_path / "outside.json")


def test_time_outside_the_shot_window_is_rejected(tmp_path: Path) -> None:
    ann = FeetAnnotation(
        video="clip-60p.mp4",
        frame_time_s=30.0,
        frame_index=1800,
        image_shape=IMAGE_SHAPE,
        shot_start_s=5.0,
        shot_end_s=20.0,
        players=(
            _player("1", (400.0, 700.0), (414.0, 704.0)),
            _player("2", (900.0, 650.0), (918.0, 656.0)),
        ),
    )
    with pytest.raises(ValueError, match="shot"):
        save_feet_annotation(ann, tmp_path / "late.json")


def test_two_feet_closer_than_8_px_in_one_player_are_rejected(tmp_path: Path) -> None:
    close = (400.0, 700.0), (400.0, 700.0 + MIN_FOOT_SEPARATION_PX / 2.0)
    ann = _annotation(
        _player("1", *close),
        _player("2", (900.0, 650.0), (918.0, 656.0)),
    )
    with pytest.raises(ValueError, match="foot"):
        save_feet_annotation(ann, tmp_path / "close.json")


def test_two_players_whose_feet_are_3_px_apart_are_accepted(tmp_path: Path) -> None:
    ann = _annotation(
        _player("1", (400.0, 700.0), (420.0, 700.0)),
        _player("2", (409.0, 703.0), (429.0, 703.0)),
    )
    path = tmp_path / "overlap.json"
    save_feet_annotation(ann, path)
    assert load_feet_annotation(path) == ann


def test_preview_marks_every_contact_point(tmp_path: Path) -> None:
    ann = _annotation()
    preview = np.full((IMAGE_SHAPE[0], IMAGE_SHAPE[1], 3), 90, dtype=np.uint8)
    untouched = preview.copy()
    preview_path = tmp_path / "preview.png"
    save_feet_annotation(
        ann, tmp_path / "ann.json", preview=preview, preview_path=preview_path
    )
    assert preview_path.is_file()
    written = cv2.imread(str(preview_path))
    assert written.shape == preview.shape
    for player in ann.players:
        u, v = (round(x) for x in player.contact_px)
        assert not np.array_equal(written[v, u], untouched[v, u])


def test_loading_a_file_with_a_missing_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    ann = _annotation()
    save_feet_annotation(ann, path)
    data = json.loads(path.read_text())
    del data["players"][0]["fully_in_frame"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="fully_in_frame"):
        load_feet_annotation(path)
