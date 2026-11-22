#!/usr/bin/env python3
"""Render the S0-S2 showcase: court, players, keypoints, ground truth.

For every hand-annotated frame of one video this takes the drift-corrected
calibration (``calibration_at`` — the most accurate projection the pipeline
currently offers), runs the registered person backend, and writes one
evidence PNG per frame: a translucent filled court with colour-coded
markings, each player's bbox with its COCO skeleton, the estimated contact
point in court metres, and the human ground truth with the per-player metre
error. It is a show-and-verify view, not a measurement tool: all numbers
come from the same code paths the acceptance CLI scores.
"""

import argparse
import importlib
import sys
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.court.geometry import (
    HALF_LENGTH_M,
    HALF_WIDTH_M,
    court_markings,
    court_template,
    sample_segment,
)
from tennis_analytics.court.project import to_image_pixels
from tennis_analytics.detect.base import PersonObservation, get_backend, with_court_position
from tennis_analytics.io.video import frame_at
from tennis_analytics.pose.evaluate import match_frames
from tennis_analytics.pose.feet_annotation import FeetAnnotation, load_feet_annotation
from tennis_analytics.pose.shot_calibration import calibration_at

_COURT_CORNERS_M = np.array(
    [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ],
    dtype=float,
)
_OUTER_NAMES = frozenset(line.name for line in court_template())
_MARKING_COLOURS = {
    "service_near": (255, 220, 0),
    "service_far": (255, 220, 0),
    "singles_left": (0, 215, 255),
    "singles_right": (0, 215, 255),
    "centre_service": (255, 255, 255),
}
_COLOUR_OUTER = (0, 0, 255)
_COLOUR_FILL = (90, 170, 60)
_COLOUR_GT = (255, 0, 255)
_COLOUR_CONTACT = (0, 255, 255)
_COLOUR_TEXT = (255, 255, 255)
_PLAYER_COLOURS = [
    (80, 220, 255),
    (255, 160, 80),
    (80, 255, 120),
    (230, 80, 230),
    (60, 220, 250),
    (250, 220, 90),
]
_KEYPOINT_CONF_MIN = 0.3
_SAMPLES_PER_MARKING = 25
_COCO_SKELETON = (
    ("nose", "left_eye"),
    ("left_eye", "left_ear"),
    ("nose", "right_eye"),
    ("right_eye", "right_ear"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
)


def _text(
    img: np.ndarray, label: str, org: tuple[int, int], scale: float, colour: tuple[int, int, int]
) -> None:
    """Draw readable text on arbitrary footage: black outline, then colour."""
    cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, label, org, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2, cv2.LINE_AA)


def _draw_filled_court(canvas: np.ndarray, cal: Calibration, scale: float) -> None:
    image_shape = (int(canvas.shape[0]), int(canvas.shape[1]))
    corners = to_image_pixels(cal, _COURT_CORNERS_M, image_shape=image_shape)
    if np.isfinite(corners).all():
        layer = canvas.copy()
        polygon = np.round(corners).astype(np.int32)
        cv2.fillPoly(layer, [polygon], _COLOUR_FILL)
        cv2.addWeighted(layer, 0.18, canvas, 0.82, 0.0, canvas)

    for line in court_markings():
        points = to_image_pixels(
            cal, sample_segment(line.p0, line.p1, _SAMPLES_PER_MARKING), image_shape=image_shape
        )
        if not np.isfinite(points).all():
            continue
        if line.name in _OUTER_NAMES:
            colour, thickness = _COLOUR_OUTER, round(4 * scale)
        else:
            colour = _MARKING_COLOURS.get(line.name, (200, 200, 200))
            thickness = round(2.5 * scale)
        cv2.polylines(canvas, [np.round(points).astype(np.int32)], False, colour, thickness, cv2.LINE_AA)


def _is_player(obs: PersonObservation, margin_x_m: float, margin_y_m: float) -> bool:
    """The player test: a contact point projected inside court + margins.

    Spectators, referees and ball kids are detections too, but the showcase
    exists to show *player* extraction, so only contacts inside the judging
    zone get full treatment; the rest stay visible as faint boxes for
    honesty. The court is long (24.1 x 13.31 m) and play runs past the
    baselines deeper than past the sidelines, so the end margin is allowed
    to differ from the side one (this tool's default: +2 m sides, +4 m
    ends; the acceptance criterion in ``pose/evaluate`` stays a uniform 2 m
    until the human partner approves a change).
    """
    if obs.contact_m is None:
        return False
    x, y = obs.contact_m
    return abs(x) <= HALF_WIDTH_M + margin_x_m and abs(y) <= HALF_LENGTH_M + margin_y_m


def _draw_person(
    canvas: np.ndarray,
    obs: PersonObservation,
    colour: tuple[int, int, int],
    scale: float,
) -> None:
    x0, y0, x1, y1 = (round(float(v)) for v in obs.bbox_px)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), colour, max(1, round(1.0 * scale)), cv2.LINE_AA)

    for key_a, key_b in _COCO_SKELETON:
        if (
            key_a in obs.key_px
            and key_b in obs.key_px
            and obs.key_conf.get(key_a, 0.0) >= _KEYPOINT_CONF_MIN
            and obs.key_conf.get(key_b, 0.0) >= _KEYPOINT_CONF_MIN
        ):
            pa = (round(obs.key_px[key_a][0]), round(obs.key_px[key_a][1]))
            pb = (round(obs.key_px[key_b][0]), round(obs.key_px[key_b][1]))
            cv2.line(canvas, pa, pb, colour, max(1, round(1.0 * scale)), cv2.LINE_AA)

    for name, (u, v) in obs.key_px.items():
        if obs.key_conf.get(name, 0.0) < _KEYPOINT_CONF_MIN:
            continue
        cv2.circle(canvas, (round(float(u)), round(float(v))), max(2, round(2.0 * scale)), colour, -1)

    if obs.contact_px is not None:
        u, v = (round(float(c)) for c in obs.contact_px)
        size = round(10 * scale)
        cv2.drawMarker(canvas, (u, v), _COLOUR_CONTACT, cv2.MARKER_CROSS, 2 * size, max(1, round(1.0 * scale)))
        if obs.contact_m is not None:
            _text(
                canvas,
                f"({obs.contact_m[0]:.1f}, {obs.contact_m[1]:.1f}) m",
                (x0, min(canvas.shape[0] - 6, y1 + round(20 * scale))),
                0.9 * scale,
                _COLOUR_CONTACT,
            )


def _draw_ground_truth(
    canvas: np.ndarray,
    ann: FeetAnnotation,
    measurements_by_label: dict[str, object],
    scale: float,
) -> None:
    for player in ann.players:
        u, v = (round(float(c)) for c in player.contact_px)
        size = round(11 * scale)
        cv2.drawMarker(canvas, (u, v), _COLOUR_GT, cv2.MARKER_TILTED_CROSS, 2 * size, max(2, round(2 * scale)))
        measurement = measurements_by_label.get(player.label)
        detected = getattr(measurement, "detected", False)
        error_m = getattr(measurement, "error_m", None)
        suffix = "" if getattr(measurement, "in_denominator", True) else " (o)"
        if detected and error_m is not None:
            note = f"{player.label}: {error_m:.2f} m{suffix}"
        elif detected:
            note = f"{player.label}: det{suffix}"
        else:
            note = f"{player.label}: MISS{suffix}"
        _text(canvas, note, (u + size, v - size), 1.0 * scale, _COLOUR_GT)


def render_frame(
    frame: np.ndarray,
    cal: Calibration,
    observations: list[PersonObservation],
    ann: FeetAnnotation | None,
    measurements_by_label: dict[str, object],
    backend_name: str,
    *,
    video_name: str,
    t_s: float,
    margin_x_m: float,
    margin_y_m: float,
) -> np.ndarray:
    """Compose one showcase image (court + people + ground truth + header).

    ``ann`` is ``None`` for un-annotated ``--times`` frames: no ground-truth
    layer, and the legend says so instead of promising marks that are absent.
    """
    canvas = frame.copy()
    scale = max(1.0, canvas.shape[1] / 1600.0)
    _draw_filled_court(canvas, cal, scale)
    players = [obs for obs in observations if _is_player(obs, margin_x_m, margin_y_m)]
    others = [obs for obs in observations if not _is_player(obs, margin_x_m, margin_y_m)]
    for obs in others:
        x0, y0, x1, y1 = (round(float(v)) for v in obs.bbox_px)
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (150, 150, 150), 1, cv2.LINE_AA)
    for index, obs in enumerate(players):
        _draw_person(canvas, obs, _PLAYER_COLOURS[index % len(_PLAYER_COLOURS)], scale)
    if ann is not None:
        _draw_ground_truth(canvas, ann, measurements_by_label, scale)
    _text(canvas, f"{video_name}  t={t_s:.1f} s", (14, round(46 * scale)), 1.1 * scale, _COLOUR_TEXT)
    _text(
        canvas,
        f"players {len(players)} (of {len(observations)} detections)"
        f"  |  cal {cal.confidence}  support {cal.support:.2f}  reproj {cal.reproj_error_px:.1f} px"
        f"  |  {backend_name}  |  drift-corrected calibration_at",
        (14, round(86 * scale)),
        0.95 * scale,
        _COLOUR_TEXT,
    )
    legend = (
        f"court fill+lines: calibration  |  colour box & skeleton: player"
        f" (court +{margin_x_m:g} m sides / +{margin_y_m:g} m ends)"
        "  |  grey box: other detection"
    )
    if ann is not None:
        legend += "  |  magenta x: human GT, (o)=outside scoring margin"
    else:
        legend += "  |  un-annotated frame (no GT)"
    _text(canvas, legend, (14, round(122 * scale)), 0.85 * scale, _COLOUR_TEXT)
    return canvas


def run(args: argparse.Namespace) -> int:
    if args.backend_module:
        importlib.import_module(args.backend_module)
    try:
        backend = get_backend(args.backend)
    except KeyError as error:
        raise SystemExit(str(error)) from error

    video = args.video
    if args.times:
        stamps = [float(part) for part in args.times.split(",") if part.strip()]
        jobs: list[tuple[float, FeetAnnotation | None]] = [(t_s, None) for t_s in stamps]
    else:
        annotations = [
            load_feet_annotation(path)
            for path in sorted(args.annotations.glob("*.json"))
            if load_feet_annotation(path).video == video.name
        ]
        if not annotations:
            raise SystemExit(f"no annotations under {args.annotations} belong to {video.name}")
        jobs = [(ann.frame_time_s, ann) for ann in sorted(annotations, key=lambda a: a.frame_time_s)]

    args.out.mkdir(parents=True, exist_ok=True)
    rendered = 0
    for t_s, ann in jobs:
        cal = calibration_at(video, t_s, cache_dir=args.cache_dir)
        if cal is None:
            print(f"t={t_s:8.1f}  skip: no static shot contains it")
            continue
        if cal.confidence != "high":
            print(f"t={t_s:8.1f}  skip: calibration confidence={cal.confidence}")
            continue
        frame = frame_at(video, t_s)
        observations = [with_court_position(obs, cal) for obs in backend.detect(frame)]
        by_label: dict[str, object] = {}
        errors: list[float] = []
        if ann is not None:
            report = match_frames([ann], {t_s: observations}, {t_s: cal}, run="showcase")[0]
            by_label = {player.label: player for player in report.players}
            errors = [p.error_m for p in report.players if p.error_m is not None]
        canvas = render_frame(
            frame,
            cal,
            observations,
            ann,
            by_label,
            backend.name,
            video_name=video.name,
            t_s=t_s,
            margin_x_m=args.margin_x_m,
            margin_y_m=args.margin_y_m,
        )
        path = args.out / f"{video.stem}_t{t_s:.1f}.png"
        cv2.imwrite(str(path), canvas)
        median = float(np.median(errors)) if errors else float("nan")
        print(
            f"t={t_s:8.1f}  players={sum(1 for o in observations if _is_player(o, args.margin_x_m, args.margin_y_m))}"
            f"/{len(observations)}  scored={len(errors)}"
            f"  median err={median:.3f} m  -> {path.name}"
        )
        rendered += 1

    print(f"rendered {rendered} frames to {args.out}")
    return 0 if rendered else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=Path("datasets/annotations/feet"))
    parser.add_argument("--backend", required=True, help="registered backend name")
    parser.add_argument(
        "--backend-module", default="", help="module to import for its register_backend side effect"
    )
    parser.add_argument("--out", type=Path, default=Path("results/s2/showcase"))
    parser.add_argument("--cache-dir", type=Path, default=Path("results/s2/shot_calibration"))
    parser.add_argument(
        "--times",
        default="",
        help="comma-separated seconds to render instead of the annotated frames (no GT layer)",
    )
    parser.add_argument(
        "--margin-x-m",
        type=float,
        default=2.0,
        help="side (width-direction) margin beyond the court for the player zone (default 2 m)",
    )
    parser.add_argument(
        "--margin-y-m",
        type=float,
        default=4.0,
        help="end (length-direction) margin beyond the court for the player zone (default 4 m)",
    )
    args = parser.parse_args()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
