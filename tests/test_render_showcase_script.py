"""End-to-end tests for the showcase renderer CLI with a stub backend.

The showcase is human-facing evidence (court fill + markings, bboxes, COCO
keypoints, ground truth), so the tests pin what makes it trustworthy: one PNG
per annotated frame at the frame's true size, a per-frame report line, and a
refusal (non-zero exit, no half-empty directory) when nothing rendered.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from fixtures.synthetic_video import write_static_video

from tennis_analytics.court.calibration import Calibration, save_calibration
from tennis_analytics.pose.feet_annotation import (
    AnnotatedPlayer,
    FeetAnnotation,
    contact_from_feet,
    save_feet_annotation,
)
from tennis_analytics.pose.shot_calibration import shot_at

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "render_showcase.py"
STUB_MODULE = "fixtures.s2_stub_backend"
FPS = 60.0
FRAMES = 480  # 8 s at 60 fps
TIMES = [2.5, 3.5, 4.5]


def _cal(scale: float = 100.0) -> Calibration:
    # court metre (x, y) -> pixel (scale*x, scale*y), no distortion
    return Calibration(
        H=np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]]),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1],
        k1=0.0,
        image_shape=(480, 640),
    )


def _prepare(tmp_path: Path, *, cal: Calibration | None = None) -> tuple[Path, Path, Path]:
    """A static video, its high-confidence shot calibration, 3 annotations."""
    video = tmp_path / "clip-60p.mp4"
    write_static_video(video, fps=FPS, frames=FRAMES)
    cache = tmp_path / "cache"
    cache.mkdir()
    shot = shot_at(video, TIMES[0])
    assert shot is not None
    save_calibration(
        cal or _cal(),
        cache / f"{video.stem}_shot_{shot.start_s:.1f}_{shot.end_s:.1f}.json",
        video=video.name,
    )
    annotations = tmp_path / "annotations"
    for t_s in TIMES:
        feet = ((100.0, 100.0),)
        player1 = AnnotatedPlayer(
            label="1",
            feet_px=feet,
            contact_px=contact_from_feet(feet),
            fully_in_frame=True,
            both_feet_visible=False,
        )
        feet2 = ((200.0, 200.0),)
        player2 = AnnotatedPlayer(
            label="2",
            feet_px=feet2,
            contact_px=contact_from_feet(feet2),
            fully_in_frame=True,
            both_feet_visible=False,
        )
        save_feet_annotation(
            FeetAnnotation(
                video=video.name,
                frame_time_s=t_s,
                frame_index=round(t_s * FPS),
                image_shape=(480, 640),
                shot_start_s=shot.start_s,
                shot_end_s=shot.end_s,
                players=(player1, player2),
            ),
            annotations / f"{video.stem}_t{t_s:.1f}.json",
        )
    return video, annotations, cache


def _run(
    video: Path,
    annotations: Path,
    out: Path,
    cache: Path,
    times: str = "",
    plan: list | None = None,
    extra: list[str] | None = None,
) -> subprocess.CompletedProcess:
    if plan is None:
        plan = [
            [
                {"bbox": [90.0, -10.0, 110.0, 110.0], "contact": [100.0, 100.0]},
                {"bbox": [190.0, 90.0, 210.0, 210.0], "contact": [200.0, 200.0]},
            ]
            for _ in TIMES
        ]
    env = {
        **os.environ,
        "S2_STUB_PLAN": json.dumps(plan),
        "PYTHONPATH": str(REPO_ROOT / "tests"),
    }
    argv = [
        sys.executable,
        str(SCRIPT),
        "--video",
        str(video),
        "--annotations",
        str(annotations),
        "--backend",
        "stub",
        "--backend-module",
        STUB_MODULE,
        "--out",
        str(out),
        "--cache-dir",
        str(cache),
    ]
    if times:
        argv += ["--times", times]
    if extra:
        argv += extra
    return subprocess.run(argv, check=False, capture_output=True, text=True, env=env, timeout=300)


def test_renders_one_true_size_png_per_annotation(tmp_path: Path) -> None:
    video, annotations, cache = _prepare(tmp_path)
    out = tmp_path / "showcase"

    proc = _run(video, annotations, out, cache)

    assert "Traceback" not in proc.stderr, proc.stderr
    assert proc.returncode == 0, proc.stdout + proc.stderr
    names = sorted(p.name for p in out.glob("*.png"))
    assert names == ["clip-60p_t2.5.png", "clip-60p_t3.5.png", "clip-60p_t4.5.png"]
    for path in out.glob("*.png"):
        decoded = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None, path
        assert decoded.shape == (480, 640, 3)
    assert "rendered 3 frame" in proc.stdout


def test_times_mode_renders_without_annotations(tmp_path: Path) -> None:
    """`--times` draws un-annotated frames: no ground-truth layer is required."""
    video, _annotations, cache = _prepare(tmp_path)
    out = tmp_path / "unannotated"

    proc = _run(video, tmp_path / "no-annotations-here", out, cache, times="1.5,2.5")

    assert "Traceback" not in proc.stderr, proc.stderr
    assert proc.returncode == 0, proc.stdout + proc.stderr
    names = sorted(p.name for p in out.glob("*.png"))
    assert names == ["clip-60p_t1.5.png", "clip-60p_t2.5.png"]
    assert "rendered 2 frame" in proc.stdout


def test_margin_options_move_the_player_judgement(tmp_path: Path) -> None:
    """The judging zone is anisotropic: the court is long, ends get more room.

    A contact projecting to court (2.0, 15.0) m sits outside court + 2 m in
    the end direction but inside the default + 4 m, so the default run must
    draw its yellow contact cross while ``--margin-y-m 2.0`` must not.
    """
    video, _annotations, cache = _prepare(tmp_path, cal=_cal(scale=30.0))
    plan = [[{"bbox": [50.0, 340.0, 70.0, 460.0], "contact": [60.0, 450.0]}]]

    wide = tmp_path / "wide"
    proc = _run(video, tmp_path / "none", wide, cache, times="2.5", plan=plan)
    assert "Traceback" not in proc.stderr, proc.stderr
    assert proc.returncode == 0, proc.stdout + proc.stderr

    tight = tmp_path / "tight"
    proc = _run(
        video,
        tmp_path / "none",
        tight,
        cache,
        times="2.5",
        plan=plan,
        extra=["--margin-x-m", "2.0", "--margin-y-m", "2.0"],
    )
    assert "Traceback" not in proc.stderr, proc.stderr
    assert proc.returncode == 0, proc.stdout + proc.stderr

    def contact_pixel(out: Path) -> tuple[int, int, int]:
        path = out / "clip-60p_t2.5.png"
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img is not None, path
        return (int(img[450, 60][0]), int(img[450, 60][1]), int(img[450, 60][2]))

    assert contact_pixel(wide) == (0, 255, 255)  # player: the contact cross is drawn
    assert contact_pixel(tight) != (0, 255, 255)  # outside: grey box, no cross


def test_default_end_margin_reaches_five_metres(tmp_path: Path) -> None:
    """The acceptance rule moved to +5 m ends (2026-11-22); the showcase follows.

    (2.0, 16.28) m sits outside the older +4 m boundary (15.885) but inside
    the +5 m one (16.885), so the default must draw its contact cross while
    ``--margin-y-m 4.0`` must not.
    """
    video, _annotations, cache = _prepare(tmp_path, cal=_cal(scale=25.0))
    plan = [[{"bbox": [40.0, 280.0, 60.0, 420.0], "contact": [50.0, 407.0]}]]

    default = tmp_path / "default"
    proc = _run(video, tmp_path / "none", default, cache, times="2.5", plan=plan)
    assert "Traceback" not in proc.stderr, proc.stderr
    assert proc.returncode == 0, proc.stdout + proc.stderr

    four = tmp_path / "four"
    proc = _run(
        video,
        tmp_path / "none",
        four,
        cache,
        times="2.5",
        plan=plan,
        extra=["--margin-y-m", "4.0"],
    )
    assert "Traceback" not in proc.stderr, proc.stderr
    assert proc.returncode == 0, proc.stdout + proc.stderr

    def contact_pixel(out: Path) -> tuple[int, int, int]:
        path = out / "clip-60p_t2.5.png"
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert img is not None, path
        return (int(img[407, 50][0]), int(img[407, 50][1]), int(img[407, 50][2]))

    assert contact_pixel(default) == (0, 255, 255)
    assert contact_pixel(four) != (0, 255, 255)
