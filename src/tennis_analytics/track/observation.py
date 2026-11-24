"""Load and validate the observation cache written by ``export_observations``.

The tracker never opens a video, so this cache is its only door into a
match. Reading is deliberately literal:

* every row becomes a :class:`TrackObservation`, including rows whose
  ground contact (``contact_u/v`` and ``x_m/y_m``) is empty — those keep
  ``contact_m = None`` so "not measured" stays visible instead of silently
  becoming a guessed position;
* a row that cannot be trusted (wrong column count, non-numeric or
  non-finite cell, half-filled HSV band, header mismatch) fails with an
  :class:`ObservationFileError` naming the line, and is never skipped over;
* the court-zone gate is :func:`tennis_analytics.pose.evaluate.within_court_zone`
  imported as-is: the margin constants live in exactly one place, and
  ``tests/track/test_observation.py`` fails if this package touches them.
"""

import csv
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tennis_analytics.pose.evaluate import within_court_zone

CSV_COLUMNS: tuple[str, ...] = (
    "t",
    "det_index",
    "shot",
    "x0",
    "y0",
    "x1",
    "y1",
    "contact_u",
    "contact_v",
    "x_m",
    "y_m",
    "confidence",
    "contact_conf",
    "height_m",
    "width_m",
    "shirt_h",
    "shirt_s",
    "shirt_v",
    "short_h",
    "short_s",
    "short_v",
    "shoe_h",
    "shoe_s",
    "shoe_v",
)

_COLUMN = {name: index for index, name in enumerate(CSV_COLUMNS)}


@dataclass(frozen=True)
class AppearanceSample:
    """Court-projected physique and the three HSV band medians; empty cell → None."""

    height_m: float | None
    width_m: float | None
    shirt_hsv: tuple[float, float, float] | None
    short_hsv: tuple[float, float, float] | None
    shoe_hsv: tuple[float, float, float] | None


@dataclass(frozen=True)
class TrackObservation:
    """One cached detection: when, where in court metres (or not measured), how sure.

    ``bbox_px`` and ``contact_px`` carry the image-space evidence behind the
    metres; they default to ``None`` so hand-built observations (tests, other
    producers) stay valid, and an empty pixel contact cell loads as ``None``.
    """

    t_s: float
    det_index: int
    shot_start_s: float
    contact_m: tuple[float, float] | None
    confidence: float
    contact_conf: float
    appearance: AppearanceSample
    bbox_px: tuple[float, float, float, float] | None = None
    contact_px: tuple[float, float] | None = None


class ObservationFileError(ValueError):
    """A cache the tracker must not half-read; carries the 1-based line ``row``."""

    def __init__(self, row: int | None, reason: str) -> None:
        self.row = row
        self.reason = reason
        prefix = f"row {row}: " if row is not None else ""
        super().__init__(f"{prefix}{reason}")


def load_observations(path: Path) -> list[TrackObservation]:
    """Read every cache row, sorted by ``(t_s, det_index)``.

    Rows without ground contact are kept (their ``contact_m`` is ``None``) —
    the cache is evidence and the zone filter is what drops them later.
    """
    observations: list[TrackObservation] = []
    header_seen = False
    with path.open(newline="", encoding="utf-8") as handle:
        for line_no, values in enumerate(csv.reader(handle), start=1):
            if line_no == 1:
                header_seen = values == list(CSV_COLUMNS)
                if not header_seen:
                    raise ObservationFileError(1, f"expected header {','.join(CSV_COLUMNS)}, "
                                                  f"got {','.join(values)}")
                continue
            if not values:  # a blank line carries nothing
                continue
            observations.append(_row_to_observation(values, line_no))
    if not header_seen:
        raise ObservationFileError(None, "the cache file is empty: no header to validate")
    observations.sort(key=lambda obs: (obs.t_s, obs.det_index))
    return observations


def filter_court_zone(
    observations: Sequence[TrackObservation],
) -> tuple[list[TrackObservation], int]:
    """Split by the shared S2 court gate: ``(inside list, outside count)``.

    An observation without metres can never pass the gate — it is counted
    outside and reported, never placed by guesswork.
    """
    inside: list[TrackObservation] = []
    outside_count = 0
    for obs in observations:
        if obs.contact_m is not None and within_court_zone(obs.contact_m):
            inside.append(obs)
        else:
            outside_count += 1
    return inside, outside_count


def _number(row: Sequence[str], line_no: int, column: str) -> float:
    text = row[_COLUMN[column]]
    if text == "":
        raise ObservationFileError(line_no, f"{column} must not be empty")
    return _parsed(text, column, line_no)


def _optional_number(row: Sequence[str], line_no: int, column: str) -> float | None:
    text = row[_COLUMN[column]]
    return None if text == "" else _parsed(text, column, line_no)


def _parsed(text: str, column: str, line_no: int) -> float:
    try:
        value = float(text)
    except ValueError as error:
        raise ObservationFileError(line_no, f"{column} is not a number: {text!r}") from error
    if not math.isfinite(value):
        raise ObservationFileError(line_no, f"{column} is not finite: {text!r}")
    return value


def _band(row: Sequence[str], line_no: int, first_column: str) -> tuple[float, float, float] | None:
    base = _COLUMN[first_column]
    columns = CSV_COLUMNS[base : base + 3]
    texts = row[base : base + 3]
    if all(text == "" for text in texts):
        return None
    if any(text == "" for text in texts):
        raise ObservationFileError(
            line_no, f"the {first_column[:-2]} hsv band must be all set or all empty, got {texts}"
        )
    return tuple(_parsed(text, column, line_no) for text, column in zip(texts, columns, strict=True))


def _row_to_observation(row: Sequence[str], line_no: int) -> TrackObservation:
    if len(row) != len(CSV_COLUMNS):
        raise ObservationFileError(line_no, f"expected {len(CSV_COLUMNS)} columns, got {len(row)}")
    det_text = row[_COLUMN["det_index"]]
    try:
        det_index = int(det_text)
    except ValueError as error:
        raise ObservationFileError(line_no, f"det_index is not an integer: {det_text!r}") from error
    # The pixel columns are evidence now, but a garbage cell in one still
    # means the cache is corrupt: every number is parsed even where it is
    # only kept for the debug overlay.
    contact_u = _optional_number(row, line_no, "contact_u")
    contact_v = _optional_number(row, line_no, "contact_v")
    if (contact_u is None) != (contact_v is None):
        raise ObservationFileError(line_no, "contact_u and contact_v must be both empty or both set")
    x_m = _optional_number(row, line_no, "x_m")
    y_m = _optional_number(row, line_no, "y_m")
    if (x_m is None) != (y_m is None):
        raise ObservationFileError(line_no, "x_m and y_m must be both empty or both set")
    return TrackObservation(
        t_s=_number(row, line_no, "t"),
        det_index=det_index,
        shot_start_s=_number(row, line_no, "shot"),
        contact_m=None if x_m is None else (x_m, y_m),
        confidence=_number(row, line_no, "confidence"),
        contact_conf=_number(row, line_no, "contact_conf"),
        appearance=AppearanceSample(
            height_m=_optional_number(row, line_no, "height_m"),
            width_m=_optional_number(row, line_no, "width_m"),
            shirt_hsv=_band(row, line_no, "shirt_h"),
            short_hsv=_band(row, line_no, "short_h"),
            shoe_hsv=_band(row, line_no, "shoe_h"),
        ),
        bbox_px=(
            _number(row, line_no, "x0"),
            _number(row, line_no, "y0"),
            _number(row, line_no, "x1"),
            _number(row, line_no, "y1"),
        ),
        contact_px=None if contact_u is None else (contact_u, contact_v),
    )
