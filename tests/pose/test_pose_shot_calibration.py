"""Tests binding a frame time to its static shot and that shot's calibration."""

from pathlib import Path

import numpy as np
import pytest
from fixtures.synthetic_video import write_static_video

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.pose import shot_calibration
from tennis_analytics.pose.shot_calibration import cached_shot_calibration, shot_at
from tennis_analytics.video.shots import Shot

FPS = 60.0
FRAMES = 480  # 8 s at 60 fps: longer than the 5 s minimum shot duration


@pytest.fixture
def static_video(tmp_path: Path) -> Path:
    video = tmp_path / "clip.mp4"
    write_static_video(video, fps=FPS, frames=FRAMES)
    return video


def test_shot_at_returns_the_containing_static_shot(static_video: Path) -> None:
    shot = shot_at(static_video, 2.5)
    assert shot is not None
    assert shot.start_s <= 2.5 <= shot.end_s


def test_shot_at_returns_none_outside_any_shot(
    static_video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_detect(video_path: Path, *, sample_interval_s: float) -> list[Shot]:
        return [Shot(start_s=2.0, end_s=4.0, duration_s=2.0, stability_score=1.0)]

    monkeypatch.setattr(shot_calibration, "detect_static_shots", fake_detect)
    assert shot_at(static_video, 10.0) is None


def test_shot_at_reuses_the_cached_shot_list(
    static_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "cache"
    assert shot_at(static_video, 2.5, cache_dir=cache) is not None
    cached_files = list(cache.glob(f"{static_video.stem}_shots*.json"))
    assert len(cached_files) == 1

    def boom(video_path: Path, *, sample_interval_s: float) -> list[Shot]:
        raise AssertionError("the shot scan ran again despite the cache")

    monkeypatch.setattr(shot_calibration, "detect_static_shots", boom)
    assert shot_at(static_video, 3.5, cache_dir=cache) is not None


def test_cached_shot_calibration_writes_then_reuses_the_file(
    static_video: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = Calibration(
        H=np.eye(3),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.99,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1, 2],
    )
    calls: list[Shot] = []

    def fake_calibrate(video_path: Path, shot: Shot, *, num_samples: int = 10) -> Calibration:
        calls.append(shot)
        return fake

    monkeypatch.setattr(shot_calibration, "calibrate_shot", fake_calibrate)
    cache = tmp_path / "cache"
    shot = Shot(start_s=1.0, end_s=5.0, duration_s=4.0, stability_score=0.9)

    first = cached_shot_calibration(static_video, shot, cache)
    assert first == fake
    assert (cache / f"{static_video.stem}_shot_1.0_5.0.json").is_file()

    second = cached_shot_calibration(static_video, shot, cache)
    assert calls == [shot]
    assert second == fake
