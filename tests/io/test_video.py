import cv2
import numpy as np
import pytest

from tennis_analytics.io.video import export_frames, frame_at, iter_frames, probe


def _make_video(path, frames: int = 30, fps: float = 10.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((48, 64, 3), (index * 8) % 256, np.uint8))
    writer.release()


def test_probe_reads_fps_and_length(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    info = probe(path)
    assert abs(info.fps - 10.0) < 0.5
    assert info.frame_count == 30
    assert abs(info.duration_s - 3.0) < 0.2
    assert (info.width, info.height) == (64, 48)


def test_probe_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        probe(tmp_path / "absent.mp4")


def test_frame_at_seeks_by_seconds(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    frame = frame_at(path, 2.0)
    assert abs(float(frame.mean()) - float((20 * 8) % 256)) < 12


def test_frame_at_outside_the_video_raises(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    with pytest.raises(ValueError):
        frame_at(path, 5.0)


def test_iter_frames_uses_timestamps(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    timestamps = [t for t, _ in iter_frames(path, step_s=1.0)]
    assert timestamps == [0.0, 1.0, 2.0]


def test_export_frames_writes_pngs_and_manifest(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    out = tmp_path / "frames"
    entries = export_frames(path, out, step_s=1.0, max_frames=2)
    assert len(entries) == 2
    assert (out / "frame_000000.png").is_file()
    assert (out / "frame_000001.png").is_file()
    assert (out / "frames.json").is_file()
    assert entries[1]["t"] == 1.0
