"""End-to-end tests for the S3 tracking CLI ``scripts/track_players.py``.

The CLI eats the observation cache and writes ``players.csv`` plus
``track_quality.json`` — and nothing else: there is no ``--video`` argument
at all, because the tracker is video-free by design (§1.1) and a video path
must have no door in. Runs go through ``subprocess`` with a synthetic
``observations.csv`` (the same 24-column cache Task 2's exporter writes).
"""

import ast
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "track_players.py"

OBSERVATIONS_HEADER = (
    "t,det_index,shot,x0,y0,x1,y1,contact_u,contact_v,x_m,y_m,confidence,contact_conf,"
    "height_m,width_m,shirt_h,shirt_s,shirt_v,short_h,short_s,short_v,shoe_h,shoe_s,shoe_v"
)
PLAYERS_HEADER = "t,player_id,team,x_m,y_m,confidence,track_state"

MESH_S = 0.0625
# Near pair (red) and far pair (blue): a stable two-versus-two from t = 0.
_PLAYERS = [(-2.0, -4.0, "0"), (1.5, -5.5, "0"), (-1.0, 3.0, "120"), (2.0, 6.0, "120")]


def _write_observations(path: Path, *, seconds: float = 6.0, players: int = 4) -> None:
    meshes = round(seconds / MESH_S) + 1
    rows = [OBSERVATIONS_HEADER.split(",")]
    for mesh in range(meshes):
        t_s = mesh * MESH_S
        for det_index, (x_m, y_m, shirt_h) in enumerate(_PLAYERS[:players]):
            rows.append(
                [
                    f"{t_s:.4f}",
                    str(det_index),
                    "0.000",
                    "0.0",
                    "0.0",
                    "1.0",
                    "2.0",
                    "",
                    "",
                    f"{x_m:.3f}",
                    f"{y_m:.3f}",
                    "0.900",
                    "0.900",
                    "1.700",
                    "0.450",
                    shirt_h,
                    "200.0",
                    "200.0",
                    "0.0",
                    "0.0",
                    "40.0",
                    "10.0",
                    "120.0",
                    "90.0",
                ]
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle, lineterminator="\n").writerows(rows)


def _run(observations: Path, *extra: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    argv = [sys.executable, str(SCRIPT), "--observations", str(observations), *extra]
    return subprocess.run(argv, check=False, capture_output=True, text=True, env=env)


def _read_players(path: Path) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    columns = lines[0].split(",")
    return [dict(zip(columns, line.split(","), strict=True)) for line in lines[1:]]


def test_script_writes_players_and_quality(tmp_path: Path) -> None:
    observations = tmp_path / "clip" / "observations.csv"
    _write_observations(observations)
    out_csv = tmp_path / "final" / "players.csv"
    out_quality = tmp_path / "final" / "track_quality.json"

    proc = _run(observations, "--out-csv", str(out_csv), "--out-quality", str(out_quality))

    assert proc.returncode == 0, proc.stderr
    rows = _read_players(out_csv)
    assert rows, "players.csv has no rows"
    assert {row["player_id"] for row in rows} == {"1", "2", "3", "4"}
    assert {row["team"] for row in rows} == {"A", "B"}
    assert all(row["track_state"] == "tracked" for row in rows)
    assert all(row["x_m"] != "" and row["y_m"] != "" for row in rows)
    # A 1/30 s grid across 6 s of video: 181 times x four players.
    assert len(rows) == 4 * 181

    quality = json.loads(out_quality.read_text(encoding="utf-8"))
    assert {
        "anchor",
        "team",
        "ambiguous_intervals",
        "lost_intervals",
        "reacquisitions",
        "switch_events",
        "zone_report",
        "no_contact_count",
    } <= set(quality)
    assert quality["anchor"]["start_t"] == 0.0


def test_csv_header_matches_the_contract(tmp_path: Path) -> None:
    observations = tmp_path / "observations.csv"
    _write_observations(observations)
    out_csv = tmp_path / "players.csv"

    proc = _run(observations, "--out-csv", str(out_csv))

    assert proc.returncode == 0, proc.stderr
    assert out_csv.read_text(encoding="utf-8").splitlines()[0] == PLAYERS_HEADER


def test_anchor_missing_exits_nonzero_with_the_reason(tmp_path: Path) -> None:
    observations = tmp_path / "observations.csv"
    _write_observations(observations, players=3)  # the four never line up

    proc = _run(
        observations,
        "--out-csv",
        str(tmp_path / "players.csv"),
        "--out-quality",
        str(tmp_path / "track_quality.json"),
    )

    assert proc.returncode != 0
    assert "window" in (proc.stdout + proc.stderr).lower()
    assert not (tmp_path / "players.csv").exists()


def test_cli_has_no_video_path_at_all(tmp_path: Path) -> None:
    """The tracking core eats the cache only: no video argument, no video code."""
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        check=False,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert proc.returncode == 0, proc.stderr
    help_text = proc.stdout
    for option in ("--observations", "--out-csv", "--out-quality"):
        assert option in help_text
    assert "--video" not in help_text

    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"), filename=str(SCRIPT))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        for name in names:
            assert not name.startswith("cv2")
            assert not name.startswith("tennis_analytics.io.video")
            assert not name.startswith("tennis_analytics.court.calibration")
            assert "video.shots" not in name
    assert "VideoCapture" not in SCRIPT.read_text(encoding="utf-8")
