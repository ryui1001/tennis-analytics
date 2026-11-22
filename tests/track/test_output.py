"""Tests for the ``players.csv`` / ``track_quality.json`` writer ``track/output.py``.

The CSV is the seven-column ``players.csv`` contract and nothing else
(``t,player_id,team,x_m,y_m,confidence,track_state``). A ``lost`` row keeps
``player_id`` and ``team`` filled but leaves both coordinate cells empty:
coordinates are not guessed for someone who vanished seconds ago (design
§5.8). Everything the contract cannot carry goes to the ``track_quality.json``
sidecar, which must survive a JSON round trip unchanged.
"""

import json
from pathlib import Path

import pytest

from tennis_analytics.track.output import (
    DEFAULT_OUTPUT_STEP_S,
    TrackingResult,
    TrackRow,
    write_tracking_results,
)

HEADER = "t,player_id,team,x_m,y_m,confidence,track_state"


def _rows() -> tuple[TrackRow, ...]:
    return (
        TrackRow(
            t=1.0,
            player_id=1,
            team="A",
            x_m=-2.5,
            y_m=-4.0,
            confidence=0.81,
            track_state="tracked",
        ),
        TrackRow(
            t=1.0,
            player_id=2,
            team="A",
            x_m=1.25,
            y_m=-5.0,
            confidence=0.4,
            track_state="predicted",
        ),
        TrackRow(
            t=1.0,
            player_id=3,
            team="B",
            x_m=None,
            y_m=None,
            confidence=0.0,
            track_state="lost",
        ),
    )


def test_default_output_step_is_the_thirty_fps_second_grid() -> None:
    assert DEFAULT_OUTPUT_STEP_S == pytest.approx(1.0 / 30.0)


def test_players_csv_has_the_seven_column_contract(tmp_path: Path) -> None:
    out_csv = tmp_path / "players.csv"

    write_tracking_results(TrackingResult(rows=_rows(), quality={}), out_csv)

    lines = out_csv.read_text(encoding="utf-8").splitlines()
    assert lines[0] == HEADER
    assert len(lines) == 4
    for line in lines[1:]:
        assert len(line.split(",")) == 7
    first = lines[1].split(",")
    assert float(first[0]) == pytest.approx(1.0)
    assert first[1] == "1"
    assert first[2] == "A"
    assert float(first[3]) == pytest.approx(-2.5, abs=1e-3)
    assert float(first[4]) == pytest.approx(-4.0, abs=1e-3)
    assert float(first[5]) == pytest.approx(0.81, abs=1e-3)
    assert first[6] == "tracked"
    predicted = lines[2].split(",")
    assert predicted[6] == "predicted"
    assert predicted[3] != "" and predicted[4] != ""


def test_lost_rows_leave_both_coordinates_empty(tmp_path: Path) -> None:
    out_csv = tmp_path / "deep" / "players.csv"

    write_tracking_results(TrackingResult(rows=_rows(), quality={}), out_csv)

    line = out_csv.read_text(encoding="utf-8").splitlines()[3]
    fields = line.split(",")
    # player_id and team stay filled — a lost row says who is missing, not
    # that nobody was there.
    assert fields[1] == "3"
    assert fields[2] == "B"
    assert fields[3] == ""
    assert fields[4] == ""
    assert fields[6] == "lost"


def test_track_quality_round_trips_as_json(tmp_path: Path) -> None:
    quality = {
        "anchor": {"start_t": 2.0, "end_t": 3.2, "team_color_match": True},
        "team": {"confidence": "high", "margin": 0.42},
        "ambiguous_intervals": [
            {"player_ids": [1, 2], "start_t": 5.0, "end_t": 6.5, "min_confidence": 0.4}
        ],
        "lost_intervals": [],
        "reacquisitions": [{"player_id": 3, "t_s": 8.2, "ambiguous": False}],
        "switch_events": [],
        "zone_report": {"out_of_zone": 3, "unassigned_in_zone": 16},
        "no_contact_count": 1,
        "note": "お揃いユニフォームのあいまい区間",
    }
    out_csv = tmp_path / "players.csv"
    quality_json = tmp_path / "track_quality.json"

    write_tracking_results(TrackingResult(rows=_rows(), quality=quality), out_csv, quality_json)

    written = quality_json.read_text(encoding="utf-8")
    assert "お揃いユニフォーム" in written  # ensure_ascii=False: readable, not \uXXXX
    assert json.loads(written) == quality


def test_quality_file_is_optional(tmp_path: Path) -> None:
    out_csv = tmp_path / "players.csv"

    write_tracking_results(TrackingResult(rows=_rows(), quality={}), out_csv)

    assert out_csv.exists()
    assert not (tmp_path / "track_quality.json").exists()
