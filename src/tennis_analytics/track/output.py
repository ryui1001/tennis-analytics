"""Write the ``players.csv`` contract and the ``track_quality.json`` sidecar.

``players.csv`` holds exactly the seven contract columns
(``t,player_id,team,x_m,y_m,confidence,track_state``) — everything the
contract cannot carry goes to the sidecar instead of a new column (design
§5.8). Honesty rules from the design land here:

* a ``lost`` row keeps ``player_id`` and ``team`` but leaves both coordinate
  cells **empty** — we never write plausible coordinates for someone who
  vanished seconds ago, and its confidence is 0.0 because a lost track makes
  no claim to a position;
* a ``predicted`` row keeps its Kalman position and a confidence the tracker
  has already decayed below the tracked level;
* the sidecar is ``json.dump`` with ``ensure_ascii=False`` and ``indent=2``
  so S7's rule checks and post-acceptance investigations can read the
  intervals, relations and confidences by eye.
"""

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Default output timeline: the §8 confirmed 30 fps-equivalent second grid.
DEFAULT_OUTPUT_STEP_S = 1.0 / 30.0

#: The ``players.csv`` contract header, exactly seven columns.
PLAYERS_CSV_HEADER = "t,player_id,team,x_m,y_m,confidence,track_state"


@dataclass(frozen=True)
class TrackRow:
    """One player's row on the output grid; ``lost`` carries no coordinates."""

    t: float
    player_id: int
    team: str
    x_m: float | None
    y_m: float | None
    confidence: float
    track_state: str


@dataclass(frozen=True)
class TrackingResult:
    """The finished tracks and the quality sidecar content."""

    rows: tuple[TrackRow, ...]
    quality: dict[str, Any]


def write_tracking_results(
    result: TrackingResult,
    out_csv: Path,
    quality_json: Path | None = None,
) -> None:
    """Write ``players.csv`` and, if asked, ``track_quality.json``.

    Parent directories are created so a CLI can hand this the final run path.
    Coordinates are formatted to millimetres; a ``None`` coordinate (a
    ``lost`` row) is written as the empty cell the contract expects.
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(PLAYERS_CSV_HEADER.split(","))
        for row in result.rows:
            writer.writerow(_row_fields(row))
    if quality_json is not None:
        quality_json.parent.mkdir(parents=True, exist_ok=True)
        with quality_json.open("w", encoding="utf-8") as handle:
            json.dump(result.quality, handle, ensure_ascii=False, indent=2)
            handle.write("\n")


def _row_fields(row: TrackRow) -> list[str]:
    return [
        f"{row.t:.4f}",
        str(row.player_id),
        row.team,
        "" if row.x_m is None else f"{row.x_m:.3f}",
        "" if row.y_m is None else f"{row.y_m:.3f}",
        f"{row.confidence:.3f}",
        row.track_state,
    ]
