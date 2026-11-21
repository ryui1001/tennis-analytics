"""Tests for turning GUI clicks into a validated feet annotation."""

from pathlib import Path

import pytest

from tennis_analytics.pose.feet_annotation import load_feet_annotation, save_feet_annotation
from tennis_analytics.pose.picking import (
    PlayerPick,
    annotation_path,
    build_annotation,
    parse_times,
    preview_path,
)

VIDEO = "sample2-wide-2160p60.mp4"


def _picks() -> tuple[PlayerPick, ...]:
    return (
        PlayerPick(((100.0, 200.0), (120.0, 210.0))),
        PlayerPick(((300.0, 400.0), (320.0, 410.0))),
        PlayerPick(((500.0, 600.0), (520.0, 610.0))),
        PlayerPick(((700.0, 800.0), (720.0, 810.0))),
    )


def test_annotation_filename_matches_the_existing_cli() -> None:
    path = annotation_path(VIDEO, 80.0, Path("datasets/annotations/feet"))
    assert path == Path("datasets/annotations/feet/sample2-wide-2160p60_t80.0.json")


def test_preview_filename_uses_the_same_stem_and_time() -> None:
    path = preview_path(VIDEO, 80.0, Path("results/s2/feet_preview"))
    assert path == Path("results/s2/feet_preview/sample2-wide-2160p60_t80.0.png")


def test_parse_times_accepts_comma_separated_seconds() -> None:
    assert parse_times("80,81.5, 396") == (80.0, 81.5, 396.0)


def test_parse_times_rejects_empty_and_negative_values() -> None:
    with pytest.raises(ValueError):
        parse_times("")
    with pytest.raises(ValueError):
        parse_times("80,-1")


def test_build_annotation_uses_sole_midpoints_and_player_labels() -> None:
    ann = build_annotation(
        VIDEO,
        80.0,
        60.008,
        (2160, 3840),
        72.5,
        91.0,
        _picks(),
    )
    assert ann.video == VIDEO
    assert ann.frame_index == round(80.0 * 60.008)
    assert ann.image_shape == (2160, 3840)
    assert (ann.shot_start_s, ann.shot_end_s) == (72.5, 91.0)
    assert [player.label for player in ann.players] == ["1", "2", "3", "4"]
    assert [player.contact_px for player in ann.players] == [
        (110.0, 205.0),
        (310.0, 405.0),
        (510.0, 605.0),
        (710.0, 805.0),
    ]
    assert all(player.fully_in_frame for player in ann.players)
    assert all(player.both_feet_visible for player in ann.players)


def test_build_annotation_marks_one_foot_and_off_screen_players() -> None:
    ann = build_annotation(
        VIDEO,
        80.0,
        60.0,
        (2160, 3840),
        72.5,
        91.0,
        (
            _picks()[0],
            PlayerPick(((310.0, 405.0),), one_foot=True),
            _picks()[2],
            # Off-screen players still carry one human-clicked approximate
            # point: the JSON schema requires 1-2 points, and the evaluator
            # excludes them from every rate via fully_in_frame=False.
            PlayerPick(((1900.0, 2100.0),), out_of_frame=True),
        ),
    )
    second, fourth = ann.players[1], ann.players[3]
    assert second.feet_px == ((310.0, 405.0),)
    assert second.both_feet_visible is False
    assert second.fully_in_frame is True
    assert second.note == "one_foot"
    assert fourth.feet_px == ((1900.0, 2100.0),)
    assert fourth.fully_in_frame is False
    assert fourth.note == "out_of_frame"


def test_built_annotation_round_trips_through_the_existing_writer(tmp_path: Path) -> None:
    ann = build_annotation(VIDEO, 80.0, 60.0, (2160, 3840), 72.5, 91.0, _picks())
    path = tmp_path / "feet.json"
    save_feet_annotation(ann, path)
    assert load_feet_annotation(path) == ann


def test_build_annotation_records_which_foot_was_skipped() -> None:
    ann = build_annotation(
        VIDEO,
        80.0,
        60.0,
        (2160, 3840),
        72.5,
        91.0,
        (
            _picks()[0],
            PlayerPick(((310.0, 405.0),), one_foot=True, skipped_foot="left"),
            PlayerPick(((510.0, 605.0),), one_foot=True, skipped_foot="right"),
            _picks()[3],
        ),
    )
    assert ann.players[1].both_feet_visible is False
    assert ann.players[1].note == "one_foot:left_skipped"
    assert ann.players[2].both_feet_visible is False
    assert ann.players[2].note == "one_foot:right_skipped"
