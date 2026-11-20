"""Turn GUI shoe-sole clicks into the shared feet-annotation data contract.

The GUI only owns the cv2 window and the click sequence; every value written
to disk comes from the same dataclasses and validator used by the manual
``--points`` CLI, so the two entry points cannot drift apart.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tennis_analytics.pose.feet_annotation import (
    AnnotatedPlayer,
    FeetAnnotation,
    contact_from_feet,
)


@dataclass(frozen=True)
class PlayerPick:
    """One player's clicked soles plus the two human-set exception flags."""

    feet: tuple[tuple[float, float], ...]
    one_foot: bool = False
    out_of_frame: bool = False


def annotation_path(video: str, t_s: float, out_dir: Path) -> Path:
    """Return the agreed ``<stem>_t<seconds>.json`` path under ``out_dir``."""
    return Path(out_dir) / f"{Path(video).stem}_t{t_s:.1f}.json"


def preview_path(video: str, t_s: float, preview_dir: Path) -> Path:
    """Return the preview PNG path that pairs with :func:`annotation_path`."""
    return Path(preview_dir) / f"{Path(video).stem}_t{t_s:.1f}.png"


def parse_times(text: str) -> tuple[float, ...]:
    """Parse a comma-separated list of non-negative frame times in seconds."""
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        raise ValueError("at least one frame time is required")
    values: list[float] = []
    for part in parts:
        try:
            value = float(part)
        except ValueError as error:
            raise ValueError(f"frame time {part!r} is not a number") from error
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"frame time must be finite and non-negative, got {part!r}")
        values.append(value)
    return tuple(values)


def build_annotation(
    video: str,
    t_s: float,
    fps: float,
    image_shape: tuple[int, int],
    shot_start_s: float,
    shot_end_s: float,
    picks: Sequence[PlayerPick],
) -> FeetAnnotation:
    """Build the annotation without inventing or changing any clicked value."""
    players = []
    for index, pick in enumerate(picks, start=1):
        note = "out_of_frame" if pick.out_of_frame else ("one_foot" if pick.one_foot else "")
        players.append(
            AnnotatedPlayer(
                label=str(index),
                feet_px=pick.feet,
                contact_px=contact_from_feet(pick.feet),
                fully_in_frame=not pick.out_of_frame,
                both_feet_visible=len(pick.feet) == 2,
                note=note,
            )
        )
    return FeetAnnotation(
        video=Path(video).name,
        frame_time_s=t_s,
        frame_index=round(t_s * fps),
        image_shape=image_shape,
        shot_start_s=shot_start_s,
        shot_end_s=shot_end_s,
        players=tuple(players),
    )
