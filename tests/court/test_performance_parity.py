"""Regression tests for the batched court-candidate search."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_solve import _lines_from, _render_distorted_mask, _render_mask, sample_camera_H

from tennis_analytics.court import solve
from tennis_analytics.court.geometry import court_markings
from tennis_analytics.court.solve import fit_court

_GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "performance_golden.json").read_text())


def _scenarios() -> dict[str, tuple]:
    H = sample_camera_H()
    normal = _render_mask(H)
    net = _render_mask(H, extra=(((-6.4, 0.0), (6.4, 0.0)),))
    markings = tuple(line for line in court_markings() if line.name != "service_near")
    missing = _render_mask(H, markings=markings, extra=(((-6.4, 0.0), (6.4, 0.0)),))
    distorted = _render_distorted_mask(H, k1=-0.1)
    return {
        "normal": (_lines_from(normal), normal),
        "net": (_lines_from(net), net),
        "missing_service": (_lines_from(missing), missing),
        "distorted": (_lines_from(distorted), distorted),
    }


@pytest.mark.parametrize("name", ["normal", "net", "missing_service", "distorted"])
def test_fit_matches_pre_optimisation_golden_values(name: str) -> None:
    lines, mask = _scenarios()[name]
    result = fit_court(lines, mask)
    expected = _GOLDEN[name]
    assert result is not None, f"{name}: expected a fitted court"
    assert np.allclose(result.H, expected["H"], atol=1e-6, rtol=1e-9)
    assert result.support == pytest.approx(expected["support"], abs=1e-9)
    assert result.inlier_lines == expected["inlier_lines"]
    assert result.k1 == pytest.approx(expected["k1"], abs=1e-9)
    assert tuple(k.name for k in result.keypoints) == tuple(k["name"] for k in expected["keypoints"])
    assert [k.status for k in result.keypoints] == [k["status"] for k in expected["keypoints"]]
    assert np.allclose(
        [k.image_xy_px for k in result.keypoints],
        [k["xy"] for k in expected["keypoints"]],
        atol=1e-6,
    )


def test_candidate_scoring_does_not_call_scalar_evidence_per_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines, mask = _scenarios()["normal"]
    calls = 0
    original = solve._line_evidence

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(solve, "_line_evidence", counting)
    fit_court(lines, mask)
    # Nine calls remain for the final summary of the single winning fit. The
    # thousands of per-candidate measurements must happen in vectorized code.
    assert calls <= 20
    # The summary path must actually run: a zero here means fit_court stopped
    # consulting solve._line_evidence at all, which is the contract breaking
    # silently, not a faster solver.
    assert calls >= 1
