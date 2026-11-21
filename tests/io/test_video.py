import cv2
import numpy as np
import pytest

from tennis_analytics.io.video import (
    export_frames,
    frame_at,
    iter_frames,
    iter_frames_window,
    probe,
)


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


def test_iter_frames_window_yields_grid_times(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    samples = [t for t, _ in iter_frames_window(path, start_s=1.0, stop_s=1.75, step_s=0.5)]
    assert samples == [1.0, 1.5]


def test_iter_frames_window_picks_first_frame_at_or_after_target(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    # Grid 1.25 s picks frame 13 (frame time 1.3 s); mp4v decodes flat-gray
    # frames off by ~2.7 while neighbouring frames differ by ~8.
    samples = list(iter_frames_window(path, start_s=1.25, stop_s=1.25, step_s=0.25))
    assert [t for t, _ in samples] == [1.25]
    assert abs(float(samples[0][1].mean()) - float((13 * 8) % 256)) < 5.0


def test_iter_frames_window_stops_when_frames_run_out(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    samples = [t for t, _ in iter_frames_window(path, start_s=2.5, stop_s=10.0, step_s=0.5)]
    assert samples == [2.5]  # the clip ends at 3.0 s (last index 29)


def test_iter_frames_window_rejects_bad_window(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    with pytest.raises(ValueError):
        list(iter_frames_window(path, start_s=-0.5, stop_s=1.0, step_s=0.5))
    with pytest.raises(ValueError):
        list(iter_frames_window(path, start_s=2.0, stop_s=1.0, step_s=0.5))


def test_iter_frames_window_shares_a_frame_between_close_targets(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    samples = list(iter_frames_window(path, start_s=0.0, stop_s=0.1, step_s=0.05))
    assert [t for t, _ in samples] == [0.0, 0.05, 0.1]
    means = [float(frame.mean()) for _, frame in samples]
    assert means[1] == pytest.approx(means[2], abs=1e-9)
    assert means == sorted(means)
    # Encoded frame values pin the selected indices to [0, 1, 1].
    assert means == pytest.approx([0.0, 8.0, 8.0], abs=5.0)
