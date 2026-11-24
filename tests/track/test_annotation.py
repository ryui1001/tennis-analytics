"""Tests for the track ground-truth reader and writer.

The file holds three kinds of human judgement (design §7.1): the four-player
contact samples, the intervals where one player's contact was hidden, and the
suspected ID-switch marks. Validation runs on both save and load, so the
assertions below are checked through ``save_track_annotation`` and, for the
broken-file cases, through ``load_track_annotation``.
"""

import json
from pathlib import Path

import pytest

from tennis_analytics.track.annotation import (
    OCCLUSION_KINDS,
    PLAYERS_PER_SAMPLE,
    OcclusionMark,
    SwitchMark,
    TrackAnnotation,
    TrackSample,
    TrackSamplePlayer,
    load_track_annotation,
    save_track_annotation,
)

IMAGE_SHAPE = (1080, 1920)


def _player(
    label: str,
    team: str = "A",
    contact: tuple[float, float] | None = (400.0, 700.0),
) -> TrackSamplePlayer:
    return TrackSamplePlayer(
        label=label, team=team, contact_px=contact, visible=contact is not None
    )


def _four(*labels: str) -> tuple[TrackSamplePlayer, ...]:
    teams = {"1": "A", "2": "A", "3": "B", "4": "B"}
    return tuple(_player(label, teams.get(label, "A")) for label in labels)


def _sample(
    t_s: float = 152.0, players: tuple[TrackSamplePlayer, ...] | None = None
) -> TrackSample:
    """The default sample: player 4 is hidden, so it carries no contact."""
    if players is None:
        players = (*_four("1", "2", "3"), _player("4", "B", None))
    return TrackSample(t_s=t_s, players=players)


def _annotation(
    *samples: TrackSample,
    occlusions: tuple[OcclusionMark, ...] | None = None,
    switch_events: tuple[SwitchMark, ...] | None = None,
) -> TrackAnnotation:
    return TrackAnnotation(
        video="sample1-near-1080p60.mp4",
        image_shape=IMAGE_SHAPE,
        note="label 1〜4 はアンカーフレームで人が手前→奥の順に確定し、動画全体で動かさない",
        samples=samples or (_sample(),),
        occlusions=(
            occlusions
            if occlusions is not None
            else (
                OcclusionMark(
                    start_s=121.3, end_s=122.6, player_label="2", kind="player_overlap"
                ),
            )
        ),
        switch_events=(
            switch_events
            if switch_events is not None
            else (SwitchMark(t_s=640.5, labels=("1", "2"), evidence="オーバーレイ目視"),)
        ),
    )


def test_round_trip_keeps_samples_occlusions_and_switches(tmp_path: Path) -> None:
    ann = _annotation(_sample(152.0), _sample(167.0))
    path = tmp_path / "sample1-near-1080p60.json"
    save_track_annotation(ann, path)
    loaded = load_track_annotation(path)
    assert loaded == ann
    assert loaded.samples[1].t_s == 167.0
    assert loaded.occlusions[0].player_label == "2"
    assert loaded.occlusions[0].kind == "player_overlap"
    assert loaded.switch_events[0].labels == ("1", "2")
    assert loaded.switch_events[0].evidence == "オーバーレイ目視"
    assert loaded.image_shape == IMAGE_SHAPE
    assert loaded.note == ann.note


def test_a_marks_only_file_without_samples_round_trips(tmp_path: Path) -> None:
    ann = TrackAnnotation(
        video="sample2-wide-2160p60.mp4",
        image_shape=(2160, 3840),
        note="",
        samples=(),
        occlusions=(
            OcclusionMark(start_s=1.0, end_s=2.0, player_label="3", kind="foreground", note="正審"),
        ),
        switch_events=(),
    )
    path = tmp_path / "marks.json"
    save_track_annotation(ann, path)
    assert load_track_annotation(path) == ann


def test_json_keys_follow_the_design(tmp_path: Path) -> None:
    path = tmp_path / "ann.json"
    save_track_annotation(_annotation(), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert set(data) >= {"video", "image_shape", "note", "samples", "occlusions", "switch_events"}
    sample = data["samples"][0]
    assert set(sample) == {"t", "players"}
    assert set(sample["players"][0]) == {"label", "team", "contact_px", "visible"}
    assert sample["players"][3]["contact_px"] is None
    assert set(data["occlusions"][0]) == {"start_t", "end_t", "player_label", "kind", "note"}
    assert set(data["switch_events"][0]) == {"t", "labels", "evidence"}


def test_three_players_in_one_sample_are_rejected(tmp_path: Path) -> None:
    ann = _annotation(_sample(152.0, _four("1", "2", "3")))
    with pytest.raises(ValueError, match="player"):
        save_track_annotation(ann, tmp_path / "three.json")


def test_five_players_in_one_sample_are_rejected(tmp_path: Path) -> None:
    ann = _annotation(_sample(152.0, _four("1", "2", "3", "4", "5")))
    with pytest.raises(ValueError, match=f"{PLAYERS_PER_SAMPLE} players"):
        save_track_annotation(ann, tmp_path / "five.json")


def test_duplicate_labels_are_rejected(tmp_path: Path) -> None:
    ann = _annotation(_sample(152.0, _four("1", "1", "2", "3")))
    with pytest.raises(ValueError, match="label"):
        save_track_annotation(ann, tmp_path / "dup.json")


def test_an_empty_label_is_rejected(tmp_path: Path) -> None:
    players = (*_four("1", "2", "3"), TrackSamplePlayer(" ", "B", (300.0, 300.0), True))
    ann = _annotation(_sample(152.0, players))
    with pytest.raises(ValueError, match="label"):
        save_track_annotation(ann, tmp_path / "blank.json")


def test_samples_must_agree_on_the_label_set(tmp_path: Path) -> None:
    ann = _annotation(_sample(152.0), _sample(167.0, _four("1", "2", "3", "9")))
    with pytest.raises(ValueError, match="label"):
        save_track_annotation(ann, tmp_path / "shift.json")


def test_unknown_team_is_rejected(tmp_path: Path) -> None:
    players = (
        TrackSamplePlayer("1", "C", (400.0, 700.0), True),
        *_four("2", "3", "4"),
    )
    ann = _annotation(_sample(152.0, players))
    with pytest.raises(ValueError, match="team"):
        save_track_annotation(ann, tmp_path / "team.json")


def test_contact_outside_the_image_is_rejected(tmp_path: Path) -> None:
    players = (
        TrackSamplePlayer("1", "A", (1920.0, 700.0), True),
        *_four("2", "3", "4"),
    )
    ann = _annotation(_sample(152.0, players))
    with pytest.raises(ValueError, match="image"):
        save_track_annotation(ann, tmp_path / "outside.json")


def test_a_contact_on_the_last_pixel_is_kept(tmp_path: Path) -> None:
    players = (
        TrackSamplePlayer("1", "A", (1919.9, 1079.9), True),
        *_four("2", "3", "4"),
    )
    path = tmp_path / "edge.json"
    save_track_annotation(_annotation(_sample(152.0, players)), path)
    assert load_track_annotation(path).samples[0].players[0].contact_px == (1919.9, 1079.9)


def test_visible_player_without_a_contact_is_rejected(tmp_path: Path) -> None:
    players = (TrackSamplePlayer("1", "A", None, True), *_four("2", "3", "4"))
    ann = _annotation(_sample(152.0, players))
    with pytest.raises(ValueError, match="visible"):
        save_track_annotation(ann, tmp_path / "nocontact.json")


def test_invisible_player_needs_no_contact(tmp_path: Path) -> None:
    hidden = _sample(152.0, (*_four("1", "2", "3"), _player("4", "B", None)))
    path = tmp_path / "hidden.json"
    save_track_annotation(_annotation(hidden), path)
    assert load_track_annotation(path).samples[0].players[3] == _player("4", "B", None)

    clicked = TrackSamplePlayer("4", "B", (10.0, 10.0), False)
    clicked_sample = _sample(152.0, (*_four("1", "2", "3"), clicked))
    with pytest.raises(ValueError, match="visible"):
        save_track_annotation(_annotation(clicked_sample), tmp_path / "clicked.json")


def test_backwards_occlusion_interval_is_rejected(tmp_path: Path) -> None:
    ann = _annotation(
        occlusions=(
            OcclusionMark(start_s=122.6, end_s=121.3, player_label="2", kind="player_overlap"),
        )
    )
    with pytest.raises(ValueError, match="start_t"):
        save_track_annotation(ann, tmp_path / "back.json")


def test_equal_occlusion_endpoints_are_rejected(tmp_path: Path) -> None:
    ann = _annotation(
        occlusions=(OcclusionMark(start_s=122.0, end_s=122.0, player_label="2", kind="foreground"),)
    )
    with pytest.raises(ValueError, match="start_t"):
        save_track_annotation(ann, tmp_path / "flat.json")


def test_unknown_kind_is_rejected(tmp_path: Path) -> None:
    ann = _annotation(
        occlusions=(OcclusionMark(start_s=1.0, end_s=2.0, player_label="2", kind="overlap"),)
    )
    with pytest.raises(ValueError, match="kind"):
        save_track_annotation(ann, tmp_path / "kind.json")
    assert "overlap" not in OCCLUSION_KINDS


def test_occlusion_for_a_label_no_sample_carries_is_rejected(tmp_path: Path) -> None:
    ann = _annotation(
        occlusions=(OcclusionMark(start_s=1.0, end_s=2.0, player_label="7", kind="foreground"),)
    )
    with pytest.raises(ValueError, match="label"):
        save_track_annotation(ann, tmp_path / "stray.json")


def test_duplicate_sample_times_are_rejected(tmp_path: Path) -> None:
    ann = _annotation(_sample(152.0), _sample(152.0))
    with pytest.raises(ValueError, match="increasing"):
        save_track_annotation(ann, tmp_path / "twice.json")


def test_unsorted_sample_times_are_rejected(tmp_path: Path) -> None:
    ann = _annotation(_sample(167.0), _sample(152.0))
    with pytest.raises(ValueError, match="increasing"):
        save_track_annotation(ann, tmp_path / "unsorted.json")


def test_switch_mark_without_labels_is_rejected(tmp_path: Path) -> None:
    ann = _annotation(switch_events=(SwitchMark(t_s=640.5, labels=(), evidence="見切り"),))
    with pytest.raises(ValueError, match="label"):
        save_track_annotation(ann, tmp_path / "noswitch.json")


def test_switch_mark_labels_must_be_unique_and_known(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="label"):
        save_track_annotation(
            _annotation(switch_events=(SwitchMark(t_s=640.5, labels=("1", "1")),)),
            tmp_path / "same.json",
        )
    with pytest.raises(ValueError, match="label"):
        save_track_annotation(
            _annotation(switch_events=(SwitchMark(t_s=640.5, labels=("1", "8")),)),
            tmp_path / "stray_switch.json",
        )


def test_negative_times_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="negative"):
        save_track_annotation(_annotation(_sample(-1.0)), tmp_path / "negative.json")
    with pytest.raises(ValueError, match="negative"):
        save_track_annotation(
            _annotation(
                occlusions=(
                    OcclusionMark(start_s=-2.0, end_s=2.0, player_label="2", kind="foreground"),
                )
            ),
            tmp_path / "negative_occlusion.json",
        )


def test_loading_a_file_with_a_missing_key_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    save_track_annotation(_annotation(), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    del data["samples"][0]["players"][0]["visible"]
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="visible"):
        load_track_annotation(path)


def test_loading_a_file_with_a_wrong_type_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "wrong.json"
    save_track_annotation(_annotation(), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["samples"][0]["players"][0]["contact_px"] = "1856,716"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="contact_px"):
        load_track_annotation(path)


def test_loading_a_file_that_is_not_json_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "not-json.json"
    path.write_text("video: sample1-near-1080p60.mp4\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_track_annotation(path)
