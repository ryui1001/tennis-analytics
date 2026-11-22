#!/usr/bin/env python3
"""Track the four players through an observation cache: players.csv + quality.

The tracker itself never opens a video (design §1.1), and neither does this
CLI: its only input is ``observations.csv`` as written by
``export_observations.py``. Rows the court gate or the consensus anchor
cannot trust are reported by the tracker's own failures — a video whose four
players never line up exits non-zero with the anchor's reason instead of
initialising on a guess.

Default output is ``results/s3/final/<video stem>/`` (the stem of the cache's
directory, matching the exporter's layout): ``players.csv`` — the seven
contract columns, ``lost`` rows with empty coordinates — and the
``track_quality.json`` sidecar (anchor, team judgement, ambiguous / lost /
reacquisition / end-switch intervals).
"""

import argparse
from pathlib import Path

from tennis_analytics.track.observation import ObservationFileError, load_observations
from tennis_analytics.track.output import (
    DEFAULT_OUTPUT_STEP_S,
    TrackingResult,
    write_tracking_results,
)
from tennis_analytics.track.tracker import AnchorNotFound, run_tracking

DEFAULT_OUT_DIR = Path("results/s3/final")


def _video_stem(observations: Path) -> str:
    """The exporter writes ``<out>/<video stem>/observations.csv``; read it back."""
    if observations.name == "observations.csv":
        return observations.parent.name
    return observations.stem


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", required=True, type=Path, help="observations.csv")
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help=f"players.csv path (default: {DEFAULT_OUT_DIR}/<video stem>/players.csv)",
    )
    parser.add_argument(
        "--out-quality",
        type=Path,
        default=None,
        help="track_quality.json path (default: alongside --out-csv)",
    )
    parser.add_argument(
        "--output-step-s",
        type=float,
        default=DEFAULT_OUTPUT_STEP_S,
        help=f"seconds between output rows (default: {DEFAULT_OUTPUT_STEP_S:.6f}, 30 fps grid)",
    )
    args = parser.parse_args(argv)

    if args.output_step_s <= 0.0:
        raise SystemExit("--output-step-s must be positive")

    base = DEFAULT_OUT_DIR / _video_stem(args.observations)
    out_csv = args.out_csv if args.out_csv is not None else base / "players.csv"
    out_quality = (
        args.out_quality if args.out_quality is not None else base / "track_quality.json"
    )

    try:
        observations = load_observations(args.observations)
    except (ObservationFileError, OSError) as error:
        raise SystemExit(f"cannot read observations: {error}") from error
    try:
        result: TrackingResult = run_tracking(observations, output_step_s=args.output_step_s)
    except AnchorNotFound as error:
        raise SystemExit(str(error)) from error

    write_tracking_results(result, out_csv, out_quality)
    states = {row.track_state for row in result.rows}
    print(
        f"{_video_stem(args.observations)}: {len(result.rows)} rows "
        f"({result.rows[0].t:.3f}..{result.rows[-1].t:.3f}s, "
        f"step {args.output_step_s:.4f}s, states {sorted(states)}) "
        f"-> {out_csv} + {out_quality}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
