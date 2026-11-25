"""Tests for the S3 observation-cache loader and court-zone filter.

The cache written by ``scripts/export_observations.py`` is the tracker's only
door into a match, so reading it is deliberately literal: a row without
ground contact survives with empty metres (never a guessed position), a
broken row fails with the line number that points at it, and the court-zone
gate is the very function ``pose.evaluate`` scores with — the margin
constants live in exactly one place.
"""

import ast
from pathlib import Path

import pytest

from tennis_analytics.pose import evaluate as pose_evaluate
from tennis_analytics.track import observation as track_observation
from tennis_analytics.track.observation import (
    AppearanceSample,
    ObservationFileError,
    TrackObservation,
    filter_court_zone,
    load_observations,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACK_PACKAGE = REPO_ROOT / "src" / "tennis_analytics" / "track"

HEADER = (
    "t,det_index,shot,x0,y0,x1,y1,contact_u,contact_v,x_m,y_m,confidence,contact_conf,"
    "height_m,width_m,shirt_h,shirt_s,shirt_v,short_h,short_s,short_v,shoe_h,shoe_s,shoe_v"
)
_COLUMN_INDEX = {name: i for i, name in enumerate(HEADER.split(","))}


def _row(**overrides: str) -> str:
    """One complete 24-column cache row; overrides address the header names."""
    fields = [
        "1.000", "0", "0.000", "80.0", "240.0", "120.0", "440.0",
        "100.0", "440.0", "1.500", "-8.200", "0.900", "0.700",
        "1.680", "0.450",
        "10.0", "120.0", "200.0",
        "220.0", "150.0", "60.0",
        "30.0", "40.0", "250.0",
    ]
    for name, value in overrides.items():
        fields[_COLUMN_INDEX[name]] = value
    return ",".join(fields)


def _write_cache(tmp_path: Path, rows: list[str], header: str = HEADER) -> Path:
    path = tmp_path / "observations.csv"
    path.write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")
    return path


def _obs(contact_m: tuple[float, float] | None, det_index: int = 0) -> TrackObservation:
    """A track observation carrying only what the zone filter reads."""
    return TrackObservation(
        t_s=float(det_index),
        det_index=det_index,
        shot_start_s=0.0,
        contact_m=contact_m,
        confidence=0.9,
        contact_conf=0.8,
        appearance=AppearanceSample(None, None, None, None, None),
    )


def test_round_trip_loads_all_columns(tmp_path: Path) -> None:
    path = _write_cache(tmp_path, [_row()])

    observations = load_observations(path)

    assert len(observations) == 1
    obs = observations[0]
    assert obs.t_s == 1.0
    assert obs.det_index == 0
    assert obs.shot_start_s == 0.0
    assert obs.contact_m == (1.5, -8.2)
    assert obs.confidence == 0.9
    assert obs.contact_conf == 0.7
    assert obs.appearance == AppearanceSample(
        height_m=1.68,
        width_m=0.45,
        shirt_hsv=(10.0, 120.0, 200.0),
        short_hsv=(220.0, 150.0, 60.0),
        shoe_hsv=(30.0, 40.0, 250.0),
    )


def test_rows_are_returned_sorted_by_time(tmp_path: Path) -> None:
    path = _write_cache(tmp_path, [_row(t="3.000", det_index="1"), _row(t="1.000")])

    observations = load_observations(path)

    assert [obs.t_s for obs in observations] == [1.0, 3.0]


def test_empty_contact_row_is_kept_with_none_not_dropped(tmp_path: Path) -> None:
    empty_contact = _row(contact_u="", contact_v="", x_m="", y_m="", contact_conf="0.000")
    path = _write_cache(tmp_path, [_row(det_index="0"), empty_contact])

    observations = load_observations(path)

    assert len(observations) == 2  # the row stays in the read; it is cached evidence
    kept = observations[1]
    assert kept.contact_m is None  # "not measured", never a guessed position
    assert kept.contact_conf == 0.0
    assert kept.appearance.height_m == 1.68  # the rest of the row is still read


def test_malformed_csv_raises_value_error_with_line_number(tmp_path: Path) -> None:
    too_few_columns = ",".join(_row().split(",")[:20])
    path = _write_cache(tmp_path, [_row(), _row(det_index="1"), too_few_columns])
    with pytest.raises(ValueError, match="row 4") as error:  # the header is line 1
        load_observations(path)
    assert isinstance(error.value, ObservationFileError)
    assert error.value.row == 4

    bad_number = _row(t="abc")
    path = _write_cache(tmp_path, [_row(), bad_number])
    with pytest.raises(ValueError, match="row 3"):
        load_observations(path)


def test_header_mismatch_is_rejected(tmp_path: Path) -> None:
    path = _write_cache(tmp_path, [_row()], header="t,det_index,shot,x0,y0")
    with pytest.raises(ValueError, match="header"):
        load_observations(path)

    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        load_observations(empty)


def test_empty_appearance_cells_become_none(tmp_path: Path) -> None:
    row = _row(height_m="", width_m="", shirt_h="", shirt_s="", shirt_v="")
    path = _write_cache(tmp_path, [row])

    observations = load_observations(path)

    appearance = observations[0].appearance
    assert appearance.height_m is None
    assert appearance.width_m is None
    assert appearance.shirt_hsv is None
    assert appearance.short_hsv == (220.0, 150.0, 60.0)
    assert appearance.shoe_hsv == (30.0, 40.0, 250.0)


def test_filter_court_zone_drops_observations_outside_the_margins() -> None:
    y_edge = pose_evaluate.HALF_LENGTH_M + pose_evaluate.COURT_MARGIN_Y_M  # +5.5 m
    x_edge = pose_evaluate.HALF_WIDTH_M + pose_evaluate.COURT_MARGIN_X_M  # +2 m
    inside = [
        _obs((0.0, 0.0), 0),
        _obs((0.0, y_edge), 1),  # the boundary itself is inside
        _obs((-x_edge, 0.0), 2),
    ]
    outside = [
        _obs((0.0, y_edge + 0.1), 3),  # past the baseline margin
        _obs((0.0, -(y_edge + 0.1)), 4),
        _obs((x_edge + 0.1, 0.0), 5),  # past the sideline margin
        _obs(None, 6),  # no metres to zone-check: out, never guessed in
    ]

    kept, dropped = filter_court_zone([*inside, *outside])

    assert [obs.det_index for obs in kept] == [0, 1, 2]
    assert dropped == 4


def test_court_zone_filter_reuses_evaluate_without_copying_constants() -> None:
    assert track_observation.within_court_zone is pose_evaluate.within_court_zone

    for source in sorted(TRACK_PACKAGE.glob("*.py")):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        offenders = [
            node.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id.startswith("COURT_MARGIN")
        ] + [
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
            if alias.name.startswith("COURT_MARGIN")
        ]
        assert not offenders, f"{source} redefines or re-imports the margin constants"


def test_bbox_and_contact_pixels_are_loaded(tmp_path: Path) -> None:
    path = _write_cache(tmp_path, [_row()])

    obs = load_observations(path)[0]

    assert obs.bbox_px == (80.0, 240.0, 120.0, 440.0)
    assert obs.contact_px == (100.0, 440.0)


def test_empty_contact_pixels_load_as_none(tmp_path: Path) -> None:
    row = _row(contact_u="", contact_v="", x_m="", y_m="", contact_conf="0.000")
    path = _write_cache(tmp_path, [row])

    obs = load_observations(path)[0]

    assert obs.bbox_px == (80.0, 240.0, 120.0, 440.0)
    assert obs.contact_px is None


def test_track_observation_pixel_fields_default_to_none() -> None:
    obs = TrackObservation(
        t_s=1.0,
        det_index=0,
        shot_start_s=0.0,
        contact_m=None,
        confidence=0.9,
        contact_conf=0.0,
        appearance=AppearanceSample(None, None, None, None, None),
    )

    assert obs.bbox_px is None
    assert obs.contact_px is None
