"""End-to-end tests for the foot-annotation writer script."""

import subprocess
import sys
from pathlib import Path

from fixtures.synthetic_video import write_static_video

from tennis_analytics.pose.feet_annotation import load_feet_annotation

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "annotate_feet.py"
FPS = 60.0
FRAMES = 480


def _run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], check=False, capture_output=True, text=True
    )


def test_script_writes_annotation_and_preview(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    write_static_video(video, fps=FPS, frames=FRAMES)
    proc = _run(
        "--video",
        str(video),
        "--time",
        "2.5",
        "--points",
        "100,100;110,104|200,120;212,124",
        "--out",
        str(tmp_path / "ann"),
        "--preview",
        str(tmp_path / "prev.png"),
        "--cache-dir",
        str(tmp_path / "cache"),
    )
    assert proc.returncode == 0, proc.stderr
    ann = load_feet_annotation(tmp_path / "ann" / "clip_t2.5.json")
    assert ann.video == "clip.mp4"
    assert ann.frame_time_s == 2.5
    assert ann.frame_index == 150
    assert ann.image_shape == (480, 640)
    assert ann.shot_start_s <= 2.5 <= ann.shot_end_s
    assert [player.contact_px for player in ann.players] == [(105.0, 102.0), (206.0, 122.0)]
    assert all(player.fully_in_frame for player in ann.players)
    assert all(player.both_feet_visible for player in ann.players)
    assert (tmp_path / "prev.png").is_file()


def test_script_refuses_a_time_outside_a_static_shot(tmp_path: Path) -> None:
    video = tmp_path / "moving.mp4"
    write_static_video(video, fps=FPS, frames=FRAMES, marker_speed_px=40.0)
    proc = _run(
        "--video",
        str(video),
        "--time",
        "1.0",
        "--points",
        "100,100;110,104|200,120;212,124",
        "--out",
        str(tmp_path / "ann"),
        "--preview",
        str(tmp_path / "prev.png"),
        "--cache-dir",
        str(tmp_path / "cache"),
    )
    assert proc.returncode != 0
    assert "shot" in proc.stdout + proc.stderr
    ann_dir = tmp_path / "ann"
    assert not ann_dir.is_dir() or not list(ann_dir.glob("*.json"))


def test_script_marks_out_of_frame_and_one_foot_labels(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    write_static_video(video, fps=FPS, frames=FRAMES)
    proc = _run(
        "--video",
        str(video),
        "--time",
        "2.5",
        "--points",
        "100,100;110,104|200,120|300,200;312,204|420,200;432,204",
        "--out-of-frame",
        "4",
        "--one-foot",
        "2",
        "--out",
        str(tmp_path / "ann"),
        "--preview",
        str(tmp_path / "prev.png"),
        "--cache-dir",
        str(tmp_path / "cache"),
    )
    assert proc.returncode == 0, proc.stderr
    ann = load_feet_annotation(tmp_path / "ann" / "clip_t2.5.json")
    assert len(ann.players) == 4
    assert ann.players[3].label == "4" and not ann.players[3].fully_in_frame
    assert ann.players[1].label == "2" and not ann.players[1].both_feet_visible
    assert len(ann.players[1].feet_px) == 1
    assert ann.players[0].fully_in_frame and ann.players[0].both_feet_visible


def test_write_frame_flag_only_exports_the_png(tmp_path: Path) -> None:
    video = tmp_path / "clip.mp4"
    write_static_video(video, fps=FPS, frames=FRAMES)
    proc = _run(
        "--video",
        str(video),
        "--time",
        "2.5",
        "--write-frame",
        "--frame-dir",
        str(tmp_path / "frames"),
        "--cache-dir",
        str(tmp_path / "cache"),
    )
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "frames" / "clip_t2.5.png").is_file()
    assert "(480, 640, 3)" in proc.stdout
    assert not (tmp_path / "ann").exists()
