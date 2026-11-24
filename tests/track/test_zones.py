"""Tests for the continuation zone that keeps deep off-court slots measurable.

The court-zone gate (``pose.evaluate.within_court_zone``) is where normal
tracking lives; the continuation zone is the wider ring the tracker may read
a ``live`` slot's boxes from once its prediction has walked deep toward the
fence. Like every track module this one must not touch the frozen
``COURT_MARGIN`` constants.
"""

import ast
from pathlib import Path

from tennis_analytics.court.geometry import HALF_LENGTH_M, HALF_WIDTH_M
from tennis_analytics.track.zones import within_continuation_zone

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACK_PACKAGE = REPO_ROOT / "src" / "tennis_analytics" / "track"


def test_court_positions_are_inside_the_continuation_zone() -> None:
    assert within_continuation_zone((0.0, 0.0)) is True
    assert within_continuation_zone((HALF_WIDTH_M, HALF_LENGTH_M)) is True


def test_far_behind_the_fence_is_outside() -> None:
    assert within_continuation_zone((0.0, HALF_LENGTH_M + 20.0)) is False
    assert within_continuation_zone((HALF_WIDTH_M + 20.0, 0.0)) is False


def test_zone_contains_the_deep_slot_thresholds() -> None:
    # The tracker calls a slot deep at |y| >= 14.5 or |x| >= 4.8; a deep
    # slot's own boxes must still lie inside the zone it is matched from.
    assert within_continuation_zone((0.0, 14.5)) is True
    assert within_continuation_zone((4.8, 0.0)) is True
    assert within_continuation_zone((7.0, 17.0)) is True


def test_zones_module_does_not_touch_the_court_margin_constants() -> None:
    tree = ast.parse((TRACK_PACKAGE / "zones.py").read_text(encoding="utf-8"))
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
    assert not offenders
