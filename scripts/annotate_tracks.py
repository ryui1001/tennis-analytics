#!/usr/bin/env python3
"""Append one track ground-truth sample or mark to a video's annotation file.

One file per video (``<out>/<video stem>.json``) grows one run at a time: the
script reads what is already there, adds this run's sample and marks, and
writes the whole file back through ``save_track_annotation``, so a rejected
run leaves the previous file untouched. Player teams are given once
(``--teams``) and inherited from the file afterwards — labels are fixed in the
anchor frame, so a team that contradicts the file is refused instead of
silently rewritten.

A sample time outside a high-confidence static shot only warns: the acceptance
evaluation keeps those out of the measured region, and dropping them here would
lose the human's work for a choice the evaluation can make itself.
"""

import argparse
import re
import sys
from pathlib import Path

from tennis_analytics.io.video import probe
from tennis_analytics.pose.shot_calibration import calibration_for_time
from tennis_analytics.track.annotation import (
    AnnotationFileError,
    OcclusionMark,
    SwitchMark,
    TrackAnnotation,
    TrackSample,
    TrackSamplePlayer,
    load_track_annotation,
    save_track_annotation,
)

DEFAULT_OUT_DIR = Path("datasets/annotations/tracks")
DEFAULT_CACHE_DIR = Path("results/s2/shot_calibration")

#: Players are split by "|"; ";" is accepted so a hand-typed string survives.
_POINT_SPLIT = re.compile(r"[|;]")


def _seconds(text: str, source: str) -> float:
    try:
        return float(text)
    except ValueError:
        raise SystemExit(f"{source!r} needs a time in seconds, got {text!r}") from None


def _parse_teams(text: str) -> dict[str, str]:
    teams: dict[str, str] = {}
    for item in text.split(","):
        if not item.strip():
            continue
        label, separator, team = item.partition("=")
        if not separator or not label.strip() or not team.strip():
            raise SystemExit(f'--teams entry {item!r} must be written as label=TEAM, e.g. "1=A"')
        teams[label.strip()] = team.strip().upper()
    if not teams:
        raise SystemExit('--teams needs pairs, e.g. --teams "1=A,2=A,3=B,4=B"')
    return teams


def _parse_points(text: str) -> dict[str, tuple[float, float] | None]:
    """``1:1856.4,716.2|2:|...`` — one entry per player, empty after ``:`` = hidden."""
    points: dict[str, tuple[float, float] | None] = {}
    for item in _POINT_SPLIT.split(text):
        if not item.strip():
            continue
        label, separator, coordinate = item.partition(":")
        if not separator or not label.strip():
            raise SystemExit(
                f'--points entry {item!r} must be written as label:x,y, or "label:" for a '
                "player whose contact point is not visible"
            )
        label = label.strip()
        coordinate = coordinate.strip()
        if not coordinate:
            points[label] = None
            continue
        x_text, comma, y_text = coordinate.partition(",")
        if not comma:
            raise SystemExit(f"--points entry {item!r} needs x,y after the colon")
        try:
            points[label] = (float(x_text), float(y_text))
        except ValueError:
            raise SystemExit(f"--points entry {item!r} is not a pair of numbers") from None
    if not points:
        raise SystemExit('--points needs one entry per player, e.g. "1:x,y|2:x,y|3:|4:x,y"')
    return points


def _parse_occlusion(text: str) -> OcclusionMark:
    parts = [part.strip() for part in text.split(",", 4)]
    if len(parts) not in (4, 5):
        raise SystemExit(f'--add-occlusion {text!r} must be "start,end,label,kind[,note]"')
    return OcclusionMark(
        start_s=_seconds(parts[0], text),
        end_s=_seconds(parts[1], text),
        player_label=parts[2],
        kind=parts[3],
        note=parts[4] if len(parts) == 5 else "",
    )


def _parse_switch(text: str) -> SwitchMark:
    parts = text.split(";", 2)
    if len(parts) < 2:
        raise SystemExit(f'--add-switch {text!r} must be "t;label,label;evidence"')
    labels = tuple(part.strip() for part in parts[1].split(",") if part.strip())
    if not labels:
        raise SystemExit(f"--add-switch {text!r} needs the labels that look swapped")
    return SwitchMark(
        t_s=_seconds(parts[0], text),
        labels=labels,
        evidence=parts[2].strip() if len(parts) > 2 else "",
    )


def _load_existing(path: Path, video: Path, image_shape: tuple[int, int]) -> TrackAnnotation:
    """Read the file to grow, or start an empty one for this video."""
    empty = TrackAnnotation(
        video=video.name,
        image_shape=image_shape,
        note="",
        samples=(),
        occlusions=(),
        switch_events=(),
    )
    if not path.is_file():
        return empty
    try:
        ann = load_track_annotation(path)
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot read the existing annotation {path}: {error}") from error
    if ann.video != video.name:
        raise SystemExit(
            f"{path} holds the ground truth of {ann.video}, not {video.name}: "
            "give the video the file belongs to"
        )
    if tuple(ann.image_shape) != image_shape:
        raise SystemExit(
            f"{path} was written for a {ann.image_shape[1]}x{ann.image_shape[0]} frame, "
            f"but {video.name} is {image_shape[1]}x{image_shape[0]}: the clicks of the two "
            "sizes cannot share one file"
        )
    return ann


def _teams_in_file(ann: TrackAnnotation) -> dict[str, str]:
    """The label → team mapping the file already commits to (first mention wins)."""
    teams: dict[str, str] = {}
    for sample in ann.samples:
        for player in sample.players:
            teams.setdefault(player.label, player.team)
    return teams


def _resolve_teams(
    ann: TrackAnnotation, text: str, *, adding_sample: bool
) -> dict[str, str]:
    teams = _parse_teams(text) if text else {}
    existing = _teams_in_file(ann)
    contradicted = {
        label: f"{existing[label]} -> {team}"
        for label, team in teams.items()
        if label in existing and existing[label] != team
    }
    if contradicted:
        raise SystemExit(
            "--teams contradicts the file, where "
            + ", ".join(f"{label} is {claim}" for label, claim in sorted(contradicted.items()))
            + ": labels are fixed in the anchor frame, so fix the samples instead"
        )
    for label, team in existing.items():
        teams.setdefault(label, team)
    if adding_sample and not teams:
        raise SystemExit(
            '--teams is required for the first sample, e.g. --teams "1=A,2=A,3=B,4=B"; '
            "after that it is inherited from the file"
        )
    return teams


def _build_sample(
    t_s: float, points_text: str, teams: dict[str, str]
) -> TrackSample:
    points = _parse_points(points_text)
    unknown = sorted(label for label in points if label not in teams)
    if unknown:
        raise SystemExit(
            "--teams has no team for label "
            + ", ".join(unknown)
            + " (add it to --teams, or use a label the file already knows)"
        )
    return TrackSample(
        t_s=t_s,
        players=tuple(
            TrackSamplePlayer(
                label=label,
                team=teams[label],
                contact_px=contact,
                visible=contact is not None,
            )
            for label, contact in points.items()
        ),
    )


def _warn_if_unmeasurable(video: Path, t_s: float, cache_dir: Path) -> None:
    """A sample the evaluation cannot convert to metres warns instead of failing."""
    calibration = calibration_for_time(video, t_s, cache_dir=cache_dir, use_drift=False)
    if calibration is None:
        print(
            f"warning: t={t_s:.1f} s lies in no static shot of {video.name}, so the "
            "acceptance evaluation will skip this sample",
            file=sys.stderr,
        )
    elif calibration.confidence != "high":
        print(
            f"warning: the shot containing t={t_s:.1f} s is calibrated with confidence "
            f"{calibration.confidence!r}, so the acceptance evaluation will skip this "
            "sample unless the shot is recalibrated",
            file=sys.stderr,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path, help="video the ground truth is for")
    parser.add_argument("--time", type=float, default=None, help="sample time in seconds")
    parser.add_argument(
        "--points",
        default="",
        help='four contact points: "1:x,y|2:x,y|3:|4:x,y" ("|"-split, empty after ":" = hidden)',
    )
    parser.add_argument(
        "--teams",
        default="",
        help='"1=A,2=A,3=B,4=B" (required for the first sample, inherited afterwards)',
    )
    parser.add_argument(
        "--add-occlusion",
        action="append",
        default=[],
        metavar="SPEC",
        help='"start,end,label,kind[,note]" (repeatable)',
    )
    parser.add_argument(
        "--add-switch",
        action="append",
        default=[],
        metavar="SPEC",
        help='"t;1,2;目視根拠メモ" (repeatable)',
    )
    parser.add_argument("--note", default="", help="free-text note kept with the file")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"directory holding one JSON per video (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=f"shot scan and calibration cache to check (default: {DEFAULT_CACHE_DIR})",
    )
    args = parser.parse_args(argv)

    if args.points and args.time is None:
        parser.error("--points needs --time")
    if args.time is not None and args.time < 0.0:
        parser.error("--time must not be negative")
    if not args.points and not args.add_occlusion and not args.add_switch:
        parser.error("nothing to add: pass --points and/or --add-occlusion / --add-switch")

    video = args.video
    try:
        info = probe(video)
    except (FileNotFoundError, ValueError):
        raise SystemExit(f"cannot open video: {video}") from None
    image_shape = (info.height, info.width)

    path = args.out / f"{video.stem}.json"
    ann = _load_existing(path, video, image_shape)

    teams = _resolve_teams(ann, args.teams, adding_sample=bool(args.points))
    new_sample = None
    if args.points:
        t_s = float(args.time)  # guaranteed by the --points needs --time check above
        new_sample = _build_sample(t_s, args.points, teams)
        _warn_if_unmeasurable(video, t_s, args.cache_dir)

    samples = [
        sample
        for sample in ann.samples
        if new_sample is None or sample.t_s != new_sample.t_s
    ]
    replaced = new_sample is not None and len(samples) != len(ann.samples)
    if new_sample is not None:
        samples.append(new_sample)
    samples.sort(key=lambda sample: sample.t_s)

    occlusions = list(ann.occlusions)
    for mark in (_parse_occlusion(text) for text in args.add_occlusion):
        if mark not in occlusions:
            occlusions.append(mark)
    occlusions.sort(key=lambda mark: (mark.start_s, mark.end_s, mark.player_label))

    switch_events = list(ann.switch_events)
    for mark in (_parse_switch(text) for text in args.add_switch):
        if mark not in switch_events:
            switch_events.append(mark)
    switch_events.sort(key=lambda mark: (mark.t_s, mark.labels))

    merged = TrackAnnotation(
        video=video.name,
        image_shape=image_shape,
        note=args.note or ann.note,
        samples=tuple(samples),
        occlusions=tuple(occlusions),
        switch_events=tuple(switch_events),
    )
    try:
        save_track_annotation(merged, path)
    except AnnotationFileError as error:
        raise SystemExit(f"refused: {error}") from error

    if replaced:
        print(f"replaced the sample at t={new_sample.t_s:.1f} s")
    print(
        f"{video.name}: {len(samples)} samples, {len(occlusions)} occlusions, "
        f"{len(switch_events)} switch events -> {path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
