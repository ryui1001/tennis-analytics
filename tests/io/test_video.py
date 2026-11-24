import cv2
import numpy as np
import pytest

from tennis_analytics.io import video as video_module
from tennis_analytics.io.video import (
    export_frames,
    frame_at,
    iter_frames,
    iter_frames_filtered,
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


class _RecordingCapture:
    """Delegates to a real capture while counting retrieve/grab and msec seeks."""

    def __init__(self, capture) -> None:
        self._capture = capture
        self.retrieve_calls = 0
        self.grab_calls = 0
        self.seek_msec: list[float] = []

    def grab(self):
        self.grab_calls += 1
        return self._capture.grab()

    def retrieve(self):
        self.retrieve_calls += 1
        return self._capture.retrieve()

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_MSEC:
            self.seek_msec.append(float(value))
        return self._capture.set(prop, value)

    def __getattr__(self, name):
        return getattr(self._capture, name)


@pytest.fixture
def recording_opens(monkeypatch):
    """Wrap every ``_open`` in the module under test and hand back the wrappers."""
    real_open = video_module._open
    made: list[_RecordingCapture] = []

    def spy_open(path):
        wrapper = _RecordingCapture(real_open(path))
        made.append(wrapper)
        return wrapper

    monkeypatch.setattr(video_module, "_open", spy_open)
    return made


def test_iter_frames_filtered_yields_none_for_unkept_targets(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    samples = list(
        iter_frames_filtered(
            path,
            start_s=0.0,
            stop_s=2.5,
            step_s=0.5,
            keep_time=lambda t: 1.0 <= t < 2.0,
        )
    )
    assert [t for t, _ in samples] == [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
    by_time = dict(samples)
    assert by_time[0.0] is None
    assert by_time[0.5] is None
    assert by_time[2.0] is None
    assert by_time[2.5] is None
    for kept in (1.0, 1.5):
        assert by_time[kept] is not None
        want = float(frame_at(path, kept).mean())
        assert abs(float(by_time[kept].mean()) - want) < 5.0


def test_iter_frames_filtered_never_retrieves_unkept_targets(
    tmp_path, recording_opens
) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    samples = list(
        iter_frames_filtered(
            path,
            start_s=0.0,
            stop_s=2.5,
            step_s=0.5,
            keep_time=lambda t: 1.0 <= t < 2.0,
        )
    )
    assert sum(1 for _, frame in samples if frame is not None) == 2
    capture = recording_opens[-1]  # [0] is probe()'s capture
    assert capture.retrieve_calls <= 2


def test_iter_frames_filtered_seeks_over_long_gaps(tmp_path, recording_opens) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path, frames=100, fps=10.0)  # 10 s
    samples = list(
        iter_frames_filtered(
            path,
            start_s=0.0,
            stop_s=7.0,
            step_s=0.5,
            keep_time=lambda t: t >= 6.0,
            seek_gap_s=5.0,
        )
    )
    assert [t for t, _ in samples] == [round(0.5 * k, 2) for k in range(15)]
    assert all(frame is None for t, frame in samples if t < 6.0)
    assert all(frame is not None for t, frame in samples if t >= 6.0)
    capture = recording_opens[-1]
    assert any(value >= 5900.0 for value in capture.seek_msec)
    # without the seek every skipped frame would be grabbed: 60+ calls
    assert capture.grab_calls < 20


def test_iter_frames_filtered_matches_the_window_when_everything_is_kept(
    tmp_path,
) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    window = list(iter_frames_window(path, start_s=1.0, stop_s=2.0, step_s=0.5))
    filtered = list(
        iter_frames_filtered(
            path, start_s=1.0, stop_s=2.0, step_s=0.5, keep_time=lambda t: True
        )
    )
    assert [t for t, _ in filtered] == [t for t, _ in window]
    for (_, want), (_, got) in zip(window, filtered, strict=True):
        assert got is not None
        assert abs(float(got.mean()) - float(want.mean())) < 5.0


def test_iter_frames_filtered_rejects_bad_window(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    with pytest.raises(ValueError):
        list(iter_frames_filtered(
            path, start_s=-0.5, stop_s=1.0, step_s=0.5, keep_time=lambda t: True
        ))
    with pytest.raises(ValueError):
        list(iter_frames_filtered(
            path, start_s=2.0, stop_s=1.0, step_s=0.5, keep_time=lambda t: True
        ))
    with pytest.raises(ValueError):
        list(iter_frames_filtered(
            path, start_s=0.0, stop_s=1.0, step_s=0.0, keep_time=lambda t: True
        ))


def test_kept_segments_groups_contiguous_grid_runs() -> None:
    segments = video_module._kept_segments(
        0, 9, 1.0, lambda t: 2.0 <= t <= 3.0 or t >= 8.0
    )
    assert segments == [(2, 3), (8, 9)]
    assert video_module._kept_segments(0, 4, 1.0, lambda t: False) == []


def test_map_decoded_to_grid_serves_first_frame_at_or_after_target() -> None:
    decoded = [(0.0, "a"), (0.1, "b"), (0.2, "c")]
    pairs = list(
        video_module._map_decoded_to_grid(decoded, [0.0, 0.15, 0.2, 0.25])
    )
    assert pairs == [(0.0, "a"), (0.15, "c"), (0.2, "c")]


def test_iter_frames_nvdec_segments_falls_back_without_ffmpeg(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    monkeypatch.setattr(video_module.shutil, "which", lambda name: None)
    keep = lambda t: 1.0 <= t < 2.0
    nvdec = list(
        video_module.iter_frames_nvdec_segments(
            path, start_s=0.0, stop_s=2.5, step_s=0.5, keep_time=keep
        )
    )
    filtered = list(
        iter_frames_filtered(
            path, start_s=0.0, stop_s=2.5, step_s=0.5, keep_time=keep
        )
    )
    assert [t for t, _ in nvdec] == [t for t, _ in filtered]
    assert [frame is None for _, frame in nvdec] == [
        frame is None for _, frame in filtered
    ]


def test_iter_frames_nvdec_segments_falls_back_when_the_decode_fails(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    monkeypatch.setattr(video_module, "_nvdec_available", lambda: True)

    def broken(*args, **kwargs):
        raise OSError("ffmpeg died")

    monkeypatch.setattr(video_module, "_decode_segment_nvdec", broken)
    keep = lambda t: 1.0 <= t < 2.0
    nvdec = list(
        video_module.iter_frames_nvdec_segments(
            path, start_s=0.0, stop_s=2.5, step_s=0.5, keep_time=keep
        )
    )
    filtered = list(
        iter_frames_filtered(
            path, start_s=0.0, stop_s=2.5, step_s=0.5, keep_time=keep
        )
    )
    assert [t for t, _ in nvdec] == [t for t, _ in filtered]
    assert [frame is None for _, frame in nvdec] == [
        frame is None for _, frame in filtered
    ]
    assert all(frame is not None for t, frame in nvdec if 1.0 <= t < 2.0)


def test_iter_frames_nvdec_segments_rejects_bad_window(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    with pytest.raises(ValueError):
        list(video_module.iter_frames_nvdec_segments(
            path, start_s=-0.5, stop_s=1.0, step_s=0.5, keep_time=lambda t: True
        ))
