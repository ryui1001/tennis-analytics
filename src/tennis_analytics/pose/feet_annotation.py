"""Foot-contact ground truth written by the human labeler.

One JSON file per annotated frame holds the clicked shoe-sole points and the
derived contact midpoint. Validation runs on both save and load, so a broken
file never reaches the acceptance evaluation.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MIN_PLAYERS = 2
MAX_PLAYERS = 5
MIN_FOOT_SEPARATION_PX = 8.0

# contact_px must equal the midpoint of feet_px within this many pixels.
_CONTACT_TOLERANCE_PX = 1e-6


def contact_from_feet(feet_px: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Return the midpoint of the clicked sole points (the single foot itself)."""
    if not feet_px:
        raise ValueError("a player needs at least one visible foot")
    mean_u = sum(float(u) for u, _ in feet_px) / len(feet_px)
    mean_v = sum(float(v) for _, v in feet_px) / len(feet_px)
    return (mean_u, mean_v)


@dataclass(frozen=True)
class AnnotatedPlayer:
    label: str
    feet_px: tuple[tuple[float, float], ...]
    contact_px: tuple[float, float]
    fully_in_frame: bool
    both_feet_visible: bool
    note: str = ""


@dataclass(frozen=True)
class FeetAnnotation:
    video: str
    frame_time_s: float
    frame_index: int
    image_shape: tuple[int, int]
    shot_start_s: float
    shot_end_s: float
    players: tuple[AnnotatedPlayer, ...]


def save_feet_annotation(
    ann: FeetAnnotation,
    path: Path,
    *,
    preview: np.ndarray | None = None,
    preview_path: Path | None = None,
) -> None:
    """Write the annotation JSON, and optionally a preview PNG with the marks."""
    _validate(ann)
    if (preview is None) != (preview_path is None):
        raise ValueError("preview and preview_path must be given together")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_to_json(ann), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if preview is not None and preview_path is not None:
        _write_preview(preview, ann, preview_path)


def load_feet_annotation(path: Path) -> FeetAnnotation:
    """Read one annotation file through the same validation as the writer."""
    ann = _from_json(json.loads(path.read_text(encoding="utf-8")))
    _validate(ann)
    return ann


def _validate(ann: FeetAnnotation) -> None:
    _validate_players(ann)
    height, width = _validate_frame_header(ann)
    _validate_shot_window(ann)
    for player in ann.players:
        _validate_player(player, height=height, width=width)


def _validate_players(ann: FeetAnnotation) -> None:
    if not MIN_PLAYERS <= len(ann.players) <= MAX_PLAYERS:
        raise ValueError(
            f"a feet annotation needs {MIN_PLAYERS} to {MAX_PLAYERS} players, "
            f"got {len(ann.players)}"
        )
    labels = [player.label for player in ann.players]
    if any(label == "" for label in labels):
        raise ValueError("every player needs a non-empty label")
    if len(set(labels)) != len(labels):
        raise ValueError(f"player labels must be unique, got {labels}")


def _validate_frame_header(ann: FeetAnnotation) -> tuple[int, int]:
    shape = ann.image_shape
    height, width = int(shape[0]), int(shape[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"image_shape must be positive, got {tuple(shape)}")
    if ann.frame_index < 0:
        raise ValueError(f"frame_index must not be negative, got {ann.frame_index}")
    return height, width


def _validate_shot_window(ann: FeetAnnotation) -> None:
    if not ann.shot_start_s <= ann.frame_time_s <= ann.shot_end_s:
        raise ValueError(
            f"frame_time_s {ann.frame_time_s} is outside the shot window "
            f"[{ann.shot_start_s}, {ann.shot_end_s}]"
        )


def _validate_player(player: AnnotatedPlayer, *, height: int, width: int) -> None:
    if not 1 <= len(player.feet_px) <= 2:
        raise ValueError(
            f"player {player.label!r} needs one or two feet_px points, "
            f"got {len(player.feet_px)}"
        )
    if player.both_feet_visible != (len(player.feet_px) == 2):
        raise ValueError(
            f"player {player.label!r}: both_feet_visible disagrees with feet_px"
        )
    for u, v in player.feet_px:
        if not 0.0 <= float(u) < width or not 0.0 <= float(v) < height:
            raise ValueError(
                f"player {player.label!r} has a foot at ({u}, {v}) outside "
                f"the {width}x{height} image"
            )
    if len(player.feet_px) == 2:
        (u0, v0), (u1, v1) = player.feet_px
        gap = math.dist((u0, v0), (u1, v1))
        if gap < MIN_FOOT_SEPARATION_PX:
            raise ValueError(
                f"player {player.label!r}: the two feet are {gap:.1f} px apart; "
                f"below {MIN_FOOT_SEPARATION_PX} px a single foot must be clicked "
                "after the human confirms the pair is one contact"
            )
    expected = contact_from_feet(player.feet_px)
    got = player.contact_px
    if math.dist(expected, (float(got[0]), float(got[1]))) > _CONTACT_TOLERANCE_PX:
        raise ValueError(
            f"player {player.label!r}: contact_px {tuple(got)} is not the midpoint "
            f"{expected} of feet_px"
        )


def _to_json(ann: FeetAnnotation) -> dict:
    return {
        "video": ann.video,
        "frame_time_s": ann.frame_time_s,
        "frame_index": ann.frame_index,
        "shot": {"start_s": ann.shot_start_s, "end_s": ann.shot_end_s},
        "image_shape": [ann.image_shape[0], ann.image_shape[1]],
        "players": [
            {
                "label": player.label,
                "feet_px": [[float(u), float(v)] for u, v in player.feet_px],
                "contact_px": [float(player.contact_px[0]), float(player.contact_px[1])],
                "fully_in_frame": player.fully_in_frame,
                "both_feet_visible": player.both_feet_visible,
                "note": player.note,
            }
            for player in ann.players
        ],
    }


def _from_json(data: dict) -> FeetAnnotation:
    shot = _require(data, "shot")
    players = [
        _player_from_json(player, index) for index, player in enumerate(_require(data, "players"))
    ]
    shape = _require(data, "image_shape")
    if not isinstance(shape, list) or len(shape) != 2:
        raise ValueError(f"image_shape must be [height, width], got {shape!r}")
    return FeetAnnotation(
        video=str(_require(data, "video")),
        frame_time_s=_number(_require(data, "frame_time_s"), "frame_time_s"),
        frame_index=_require(data, "frame_index"),
        image_shape=(int(shape[0]), int(shape[1])),
        shot_start_s=_number(_require(shot, "start_s"), "shot.start_s"),
        shot_end_s=_number(_require(shot, "end_s"), "shot.end_s"),
        players=tuple(players),
    )


def _player_from_json(player: dict, index: int) -> AnnotatedPlayer:
    feet = [
        (_number(point[0], "feet_px x"), _number(point[1], "feet_px y"))
        for point in _require(player, "feet_px")
    ]
    contact = _require(player, "contact_px")
    if not isinstance(contact, list) or len(contact) != 2:
        raise ValueError(f"player {index}: contact_px must be [u, v], got {contact!r}")
    return AnnotatedPlayer(
        label=str(_require(player, "label")),
        feet_px=tuple(feet),
        contact_px=(_number(contact[0], "contact_px u"), _number(contact[1], "contact_px v")),
        fully_in_frame=_bool(_require(player, "fully_in_frame"), "fully_in_frame"),
        both_feet_visible=_bool(_require(player, "both_feet_visible"), "both_feet_visible"),
        note=str(player.get("note", "")),
    )


def _require(mapping: dict, key: str):
    if not isinstance(mapping, dict) or key not in mapping:
        raise ValueError(f"missing key {key!r} in the annotation file")
    return mapping[key]


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    return float(value)


def _bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be true or false, got {value!r}")
    return value


def _write_preview(preview: np.ndarray, ann: FeetAnnotation, preview_path: Path) -> None:
    marked = preview.copy()
    for player in ann.players:
        u, v = (round(x) for x in player.contact_px)
        radius = 12
        cv2.line(marked, (u - radius, v), (u + radius, v), (255, 0, 255), 2)
        cv2.line(marked, (u, v - radius), (u, v + radius), (255, 0, 255), 2)
        cv2.putText(
            marked,
            player.label,
            (u + radius, max(0, v - radius)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 0, 255),
            2,
            cv2.LINE_AA,
        )
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(preview_path), marked):
        raise ValueError(f"could not write the preview PNG to {preview_path}")
