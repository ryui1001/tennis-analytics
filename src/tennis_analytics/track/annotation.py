"""Track ground truth written by the human labeler: samples, occlusions, switches.

One JSON file per video (design §7.1) holds three kinds of human judgement:

* ``samples`` — the shoe-sole contact point of all four players at a handful of
  instants, which is the independent answer the acceptance evaluation measures
  against;
* ``occlusions`` — the intervals where one player's contact point was hidden by
  another person or by something in the foreground;
* ``switch_events`` — the moments the human suspects the tracker swapped two
  IDs, used only to cross-check the automatic count (reading model output back
  into ground truth would be circular).

Player identity is fixed by the ``label`` fields: labels 1..4 are chosen once
in the anchor frame and never move, so every sample, occlusion and switch mark
must speak about the same four labels. Validation runs on both save and load,
so a broken file never reaches the acceptance evaluation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: A doubles match has exactly these four people on the court.
PLAYERS_PER_SAMPLE = 4

#: The only team labels the ground truth may carry.
TEAMS = ("A", "B")

#: The two occlusion kinds (design §7.1): hidden by another player, or by a
#: foreground object (net band, umpire, camera operator, scoreboard overlay).
OCCLUSION_KINDS = ("player_overlap", "foreground")


class AnnotationFileError(ValueError):
    """The ground-truth file cannot be trusted, so it is not read or written.

    A subclass of :class:`ValueError` (as in ``track/observation.py``) so a
    caller can catch it as one thing while every broken value still fails as
    an invalid value, never as a silent default.
    """


@dataclass(frozen=True)
class TrackSamplePlayer:
    """One player's clicked contact point at one sampled instant.

    ``contact_px`` is ``None`` exactly when the player is not visible: a hidden
    player is recorded as ``visible=False`` with no click, never as a guess.
    """

    label: str
    team: str
    contact_px: tuple[float, float] | None
    visible: bool


@dataclass(frozen=True)
class TrackSample:
    """The four players as seen by the human at ``t_s``."""

    t_s: float
    players: tuple[TrackSamplePlayer, ...]


@dataclass(frozen=True)
class OcclusionMark:
    """One interval where ``player_label``'s contact point was unseeable."""

    start_s: float
    end_s: float
    player_label: str
    kind: str
    note: str = ""


@dataclass(frozen=True)
class SwitchMark:
    """One suspected ID swap the human saw in an overlay playback."""

    t_s: float
    labels: tuple[str, ...]
    evidence: str = ""


@dataclass(frozen=True)
class TrackAnnotation:
    """All ground truth for one video.

    ``image_shape`` is the format's one addition to design §7.1 (following the
    feet ground truth precedent): it is what makes "this click is outside the
    image" checkable without opening the video.
    """

    video: str
    image_shape: tuple[int, int]
    note: str
    samples: tuple[TrackSample, ...]
    occlusions: tuple[OcclusionMark, ...]
    switch_events: tuple[SwitchMark, ...]


def save_track_annotation(ann: TrackAnnotation, path: Path) -> None:
    """Write the ground-truth JSON, refusing to write anything unreadable."""
    _validate(ann)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_to_json(ann), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_track_annotation(path: Path) -> TrackAnnotation:
    """Read one ground-truth file through the same validation as the writer."""
    ann = _from_json(json.loads(path.read_text(encoding="utf-8")))
    _validate(ann)
    return ann


def _validate(ann: TrackAnnotation) -> None:
    height, width = _validate_header(ann)
    labels = _validate_samples(ann, height=height, width=width)
    _validate_occlusions(ann, labels)
    _validate_switch_events(ann, labels)


def _validate_header(ann: TrackAnnotation) -> tuple[int, int]:
    if not ann.video.strip():
        raise AnnotationFileError("the annotation needs the video file name it belongs to")
    shape = tuple(ann.image_shape)
    if len(shape) != 2:
        raise AnnotationFileError(f"image_shape must be [height, width], got {list(shape)}")
    height, width = int(shape[0]), int(shape[1])
    if height <= 0 or width <= 0:
        raise AnnotationFileError(f"image_shape must be positive, got {list(shape)}")
    return height, width


def _validate_samples(ann: TrackAnnotation, *, height: int, width: int) -> tuple[str, ...]:
    """Return the video's fixed label set (``()`` when no sample exists yet)."""
    expected: tuple[str, ...] = ()
    previous_t: float | None = None
    for sample in ann.samples:
        if sample.t_s < 0.0:
            raise AnnotationFileError(f"a sample time must not be negative, got {sample.t_s}")
        if previous_t is not None and not sample.t_s > previous_t:
            raise AnnotationFileError(
                f"sample times must be strictly increasing, got {sample.t_s} "
                f"after {previous_t}"
            )
        previous_t = sample.t_s
        expected = _validate_sample(sample, expected, height=height, width=width)
    return expected


def _validate_sample(
    sample: TrackSample,
    expected_labels: tuple[str, ...],
    *,
    height: int,
    width: int,
) -> tuple[str, ...]:
    if len(sample.players) != PLAYERS_PER_SAMPLE:
        raise AnnotationFileError(
            f"the sample at {sample.t_s} s needs {PLAYERS_PER_SAMPLE} players, "
            f"got {len(sample.players)}"
        )
    labels = tuple(player.label for player in sample.players)
    if any(not label.strip() for label in labels):
        raise AnnotationFileError(
            f"the sample at {sample.t_s} s needs a non-empty label for every player"
        )
    if len(set(labels)) != len(labels):
        raise AnnotationFileError(
            f"the sample at {sample.t_s} s has duplicate labels {list(labels)}"
        )
    if expected_labels and set(labels) != set(expected_labels):
        raise AnnotationFileError(
            f"the sample at {sample.t_s} s names {sorted(labels)} but this video's players "
            f"are {sorted(expected_labels)}: labels are fixed in the anchor frame"
        )
    for player in sample.players:
        _validate_player(player, t_s=sample.t_s, height=height, width=width)
    return labels


def _validate_player(player: TrackSamplePlayer, *, t_s: float, height: int, width: int) -> None:
    if player.team not in TEAMS:
        raise AnnotationFileError(
            f"player {player.label!r} at {t_s} s has team {player.team!r}; "
            f"expected one of {list(TEAMS)}"
        )
    if not player.visible:
        if player.contact_px is not None:
            raise AnnotationFileError(
                f"player {player.label!r} at {t_s} s is not visible, so it needs no "
                "contact_px click — record it as visible: true only when the sole is seen"
            )
        return
    if player.contact_px is None:
        raise AnnotationFileError(
            f"player {player.label!r} at {t_s} s is visible but has no contact_px; "
            "a hidden player is recorded as visible: false"
        )
    u, v = float(player.contact_px[0]), float(player.contact_px[1])
    if not 0.0 <= u < width or not 0.0 <= v < height:
        raise AnnotationFileError(
            f"player {player.label!r} at {t_s} s has a contact at ({u}, {v}) outside the "
            f"{width}x{height} image"
        )


def _validate_occlusions(ann: TrackAnnotation, labels: tuple[str, ...]) -> None:
    for mark in ann.occlusions:
        _validate_known_label(mark.player_label, labels, what="occlusion")
        if mark.start_s < 0.0 or mark.end_s < 0.0:
            raise AnnotationFileError(
                f"the occlusion for player {mark.player_label!r} must not use negative "
                f"times, got [{mark.start_s}, {mark.end_s}]"
            )
        if not mark.start_s < mark.end_s:
            raise AnnotationFileError(
                f"the occlusion for player {mark.player_label!r} runs backwards: "
                f"start_t {mark.start_s} is not before end_t {mark.end_s}"
            )
        if mark.kind not in OCCLUSION_KINDS:
            raise AnnotationFileError(
                f"the occlusion for player {mark.player_label!r} has kind {mark.kind!r}; "
                f"expected one of {list(OCCLUSION_KINDS)}"
            )


def _validate_switch_events(ann: TrackAnnotation, labels: tuple[str, ...]) -> None:
    for mark in ann.switch_events:
        if not mark.labels:
            raise AnnotationFileError("a switch mark needs the labels that are suspected to swap")
        if len(set(mark.labels)) != len(mark.labels):
            raise AnnotationFileError(
                f"the switch mark at {mark.t_s} s lists a label twice: {list(mark.labels)}"
            )
        if mark.t_s < 0.0:
            raise AnnotationFileError(f"a switch time must not be negative, got {mark.t_s}")
        for label in mark.labels:
            _validate_known_label(label, labels, what="switch mark")


def _validate_known_label(label: str, labels: tuple[str, ...], *, what: str) -> None:
    if not label.strip():
        raise AnnotationFileError(f"the {what} needs the player label it is about")
    if labels and label not in labels:
        raise AnnotationFileError(
            f"the {what} names player {label!r}, which no sample carries "
            f"(this video's labels are {sorted(labels)})"
        )


def _to_json(ann: TrackAnnotation) -> dict[str, Any]:
    return {
        "video": ann.video,
        "image_shape": [int(ann.image_shape[0]), int(ann.image_shape[1])],
        "note": ann.note,
        "samples": [
            {
                "t": sample.t_s,
                "players": [
                    {
                        "label": player.label,
                        "team": player.team,
                        "contact_px": (
                            None
                            if player.contact_px is None
                            else [float(player.contact_px[0]), float(player.contact_px[1])]
                        ),
                        "visible": player.visible,
                    }
                    for player in sample.players
                ],
            }
            for sample in ann.samples
        ],
        "occlusions": [
            {
                "start_t": mark.start_s,
                "end_t": mark.end_s,
                "player_label": mark.player_label,
                "kind": mark.kind,
                "note": mark.note,
            }
            for mark in ann.occlusions
        ],
        "switch_events": [
            {"t": mark.t_s, "labels": list(mark.labels), "evidence": mark.evidence}
            for mark in ann.switch_events
        ],
    }


def _from_json(data: dict[str, Any]) -> TrackAnnotation:
    shape = _require(data, "image_shape")
    if not isinstance(shape, list) or len(shape) != 2:
        raise AnnotationFileError(f"image_shape must be [height, width], got {shape!r}")
    return TrackAnnotation(
        video=str(_require(data, "video")),
        image_shape=(_whole(shape[0], "image_shape height"), _whole(shape[1], "image_shape width")),
        note=str(data.get("note", "")),
        samples=tuple(
            _sample_from_json(sample, index)
            for index, sample in enumerate(_require(data, "samples"))
        ),
        occlusions=tuple(
            _occlusion_from_json(mark, index)
            for index, mark in enumerate(_require(data, "occlusions"))
        ),
        switch_events=tuple(
            _switch_from_json(mark, index)
            for index, mark in enumerate(_require(data, "switch_events"))
        ),
    )


def _sample_from_json(sample: dict[str, Any], index: int) -> TrackSample:
    players = _require(sample, "players")
    if not isinstance(players, list):
        raise AnnotationFileError(f"sample {index}: players must be a list, got {players!r}")
    return TrackSample(
        t_s=_number(_require(sample, "t"), f"sample {index}: t"),
        players=tuple(
            _player_from_json(player, index, position)
            for position, player in enumerate(players)
        ),
    )


def _player_from_json(
    player: dict[str, Any], sample_index: int, position: int
) -> TrackSamplePlayer:
    where = f"sample {sample_index} player {position}"
    contact = _require(player, "contact_px")
    if contact is None:
        contact_px = None
    elif isinstance(contact, list) and len(contact) == 2:
        contact_px = (
            _number(contact[0], f"{where}: contact_px u"),
            _number(contact[1], f"{where}: contact_px v"),
        )
    else:
        raise AnnotationFileError(f"{where}: contact_px must be [u, v] or null, got {contact!r}")
    return TrackSamplePlayer(
        label=str(_require(player, "label")),
        team=str(_require(player, "team")),
        contact_px=contact_px,
        visible=_bool(_require(player, "visible"), f"{where}: visible"),
    )


def _occlusion_from_json(mark: dict[str, Any], index: int) -> OcclusionMark:
    return OcclusionMark(
        start_s=_number(_require(mark, "start_t"), f"occlusion {index}: start_t"),
        end_s=_number(_require(mark, "end_t"), f"occlusion {index}: end_t"),
        player_label=str(_require(mark, "player_label")),
        kind=str(_require(mark, "kind")),
        note=str(mark.get("note", "")),
    )


def _switch_from_json(mark: dict[str, Any], index: int) -> SwitchMark:
    labels = _require(mark, "labels")
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise AnnotationFileError(
            f"switch mark {index}: labels must be a list of strings, got {labels!r}"
        )
    return SwitchMark(
        t_s=_number(_require(mark, "t"), f"switch mark {index}: t"),
        labels=tuple(labels),
        evidence=str(mark.get("evidence", "")),
    )


def _require(mapping: dict[str, Any], key: str) -> Any:
    if not isinstance(mapping, dict) or key not in mapping:
        raise AnnotationFileError(f"missing key {key!r} in the annotation file")
    return mapping[key]


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AnnotationFileError(f"{name} must be a number, got {value!r}")
    return float(value)


def _whole(value: object, name: str) -> int:
    number = _number(value, name)
    if int(number) != number:
        raise AnnotationFileError(f"{name} must be a whole number of pixels, got {value!r}")
    return int(number)


def _bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be true or false, got {value!r}")
    return value
