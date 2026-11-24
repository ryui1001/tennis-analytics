"""Tests binding a frame time to its static shot and that shot's calibration."""

import json
from pathlib import Path

import numpy as np
import pytest
from fixtures.synthetic_video import write_static_video

from tennis_analytics.court.calibration import (
    Calibration,
    load_calibration,
    save_calibration,
)
from tennis_analytics.court.solve import Keypoint
from tennis_analytics.pose import shot_calibration
from tennis_analytics.pose.shot_calibration import cached_shot_calibration, shot_at
from tennis_analytics.video.drift import DriftSample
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
    def fake_detect(
        video_path: Path, *, sample_interval_s: float, max_shots: int, min_duration_s: float
    ) -> list[Shot]:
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

    def boom(video_path: Path, *, sample_interval_s: float, max_shots: int, min_duration_s: float) -> list[Shot]:
        raise AssertionError("the shot scan ran again despite the cache")

    monkeypatch.setattr(shot_calibration, "detect_static_shots", boom)
    assert shot_at(static_video, 3.5, cache_dir=cache) is not None


def test_scan_shots_asks_for_the_rally_friendly_parameters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A multi-shot rally video needs every rally, not the fifteen longest.

    ``sample2`` holds more than fifteen static intervals and some run under
    the five-second default, so the scan seam must be driven with the wider
    cap and the shorter minimum the calibration caches are built for.
    """
    captured: dict[str, float | int] = {}

    def fake_detect(video_path: Path, **kwargs: float) -> list[Shot]:
        captured.update(kwargs)
        return []

    monkeypatch.setattr(shot_calibration, "detect_static_shots", fake_detect)

    shots = shot_calibration.scan_shots(tmp_path / "clip.mp4", 0.5, None)

    assert shots == []
    assert captured == {"sample_interval_s": 0.5, "max_shots": 30, "min_duration_s": 4.0}


def test_shot_calibration_path_mirrors_the_drift_path(tmp_path: Path) -> None:
    """The calibration file sits beside its drift track, sharing the shot stem."""
    video = tmp_path / "sample.mp4"
    cache = tmp_path / "cache"
    shot = Shot(start_s=12.5, end_s=20.0, duration_s=7.5, stability_score=0.9)

    cal_path = shot_calibration.shot_calibration_path(video, shot, cache)
    drift_path = shot_calibration.shot_drift_path(video, shot, cache)

    assert cal_path == cache / "sample_shot_12.5_20.0.json"
    assert drift_path == cache / "sample_shot_12.5_20.0_drift.json"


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


def _translate(tx: float, ty: float) -> np.ndarray:
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])


def _fixture_calibration() -> Calibration:
    keypoints = (
        Keypoint("near_left", (-5.0, -11.0), (50.0, 80.0), "visible"),
        Keypoint("far_right", (5.0, 11.0), (900.0, 300.0), "out_of_frame"),
    )
    return Calibration(
        H=np.array([[2.0, 0.1, 50.0], [0.0, 1.5, 80.0], [0.0, 0.001, 1.0]]),
        reproj_error_px=1.0,
        inlier_lines=9,
        support=0.98,
        court_coverage=0.6,
        confidence="high",
        source_frames=[10],
        k1=-0.02,
        image_shape=(2160, 3840),
        keypoints=keypoints,
    )


def test_drift_at_interpolates_between_samples() -> None:
    samples = [
        DriftSample(t_s=0.0, matrix=np.eye(3), ok=True),
        DriftSample(t_s=1.0, matrix=_translate(10.0, 0.0), ok=True),
    ]

    mid = shot_calibration.drift_at(samples, 0.5)
    on_grid = shot_calibration.drift_at(samples, 1.0)

    assert mid is not None
    assert mid[0, 2] == pytest.approx(5.0)
    assert on_grid is not None
    assert on_grid[0, 2] == pytest.approx(10.0)


def test_drift_at_returns_none_outside_and_across_gaps() -> None:
    samples = [
        DriftSample(t_s=0.0, matrix=np.eye(3), ok=True),
        DriftSample(t_s=1.0, matrix=_translate(10.0, 0.0), ok=True),
    ]
    gapped = [
        DriftSample(t_s=0.0, matrix=np.eye(3), ok=True),
        DriftSample(t_s=2.5, matrix=_translate(10.0, 0.0), ok=True),
    ]
    with_failure_between = [
        DriftSample(t_s=0.0, matrix=np.eye(3), ok=True),
        DriftSample(t_s=0.5, matrix=np.eye(3), ok=False),
        DriftSample(t_s=1.0, matrix=_translate(10.0, 0.0), ok=True),
    ]

    assert shot_calibration.drift_at(samples, -0.1) is None
    assert shot_calibration.drift_at(samples, 1.1) is None
    assert shot_calibration.drift_at(gapped, 1.25) is None
    interpolated = shot_calibration.drift_at(with_failure_between, 0.5)
    assert interpolated is not None
    assert interpolated[0, 2] == pytest.approx(5.0)


def test_corrected_calibration_composes_and_preserves_evidence() -> None:
    cal = _fixture_calibration()
    samples = [
        DriftSample(t_s=0.0, matrix=np.eye(3), ok=True),
        DriftSample(t_s=1.0, matrix=_translate(10.0, -3.0), ok=True),
    ]

    corrected = shot_calibration.corrected_calibration(cal, samples, 0.5)

    expected_d = _translate(5.0, -1.5)
    assert corrected.H == pytest.approx(expected_d @ cal.H)
    assert corrected.keypoints[0].image_xy_px == pytest.approx((55.0, 78.5))
    assert corrected.keypoints[1].image_xy_px == pytest.approx((905.0, 298.5))
    assert corrected.keypoints[0].court_xy_m == (-5.0, -11.0)
    assert corrected.keypoints[0].status == "visible"
    assert corrected.confidence == "high"
    assert corrected.support == 0.98
    assert corrected.reproj_error_px == 1.0
    assert corrected.k1 == -0.02
    assert corrected.image_shape == (2160, 3840)
    # The caller's calibration is never mutated.
    assert cal.keypoints[0].image_xy_px == (50.0, 80.0)
    assert cal.H[0, 2] == 50.0


def test_corrected_calibration_without_samples_keeps_the_shot_matrix() -> None:
    cal = _fixture_calibration()

    corrected = shot_calibration.corrected_calibration(cal, [], 0.5)

    assert corrected.H == pytest.approx(cal.H)


def _seed_shot_cache(cache: Path, video: Path) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    shots = [{"start_s": 1.0, "end_s": 3.0, "duration_s": 2.0, "stability_score": 0.9}]
    (cache / f"{video.stem}_shots_step0.5.json").write_text(json.dumps(shots), encoding="utf-8")
    save_calibration(
        _fixture_calibration(), cache / f"{video.stem}_shot_1.0_3.0.json", video=video.name
    )


def _fake_track(samples: list[DriftSample]) -> tuple[list[Shot], ...]:
    """Counting fake measure seam; the returned list records the shots measured."""
    calls: list[Shot] = []

    def fake(video: Path, shot: Shot, *, anchor_t: float | None = None, step_s: float = 0.3):
        calls.append(shot)
        return samples

    return calls, fake


def test_cached_shot_drift_writes_once_and_replays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "sample.mp4"
    cache = tmp_path / "cache"
    _seed_shot_cache(cache, video)
    track = [
        DriftSample(t_s=1.0, matrix=np.eye(3), ok=True),
        DriftSample(t_s=3.0, matrix=_translate(10.0, -3.0), ok=True),
    ]
    calls, fake = _fake_track(track)
    monkeypatch.setattr(shot_calibration, "measure_drift_track", fake)
    shot = Shot(start_s=1.0, end_s=3.0, duration_s=2.0, stability_score=0.9)

    first = shot_calibration.cached_shot_drift(video, shot, cache)
    path = cache / f"{video.stem}_shot_1.0_3.0_drift.json"
    assert calls == [shot]
    assert [s.t_s for s in first] == pytest.approx([1.0, 3.0])
    assert path.is_file()

    second = shot_calibration.cached_shot_drift(video, shot, cache)
    assert calls == [shot]
    assert [s.t_s for s in second] == pytest.approx([1.0, 3.0])
    assert [s.ok for s in second] == [True, True]
    assert second[1].matrix == pytest.approx(_translate(10.0, -3.0))


def test_drift_track_json_roundtrip(tmp_path: Path) -> None:
    samples = [
        DriftSample(t_s=0.0, matrix=np.eye(3), ok=True),
        DriftSample(t_s=0.5, matrix=np.eye(3), ok=False),
        DriftSample(t_s=1.0, matrix=_translate(4.0, -2.0), ok=True),
    ]
    path = tmp_path / "track.json"

    shot_calibration.save_drift_track(
        samples, path, video="sample.mp4", anchor_t=0.5, step_s=0.3
    )
    loaded = shot_calibration.load_drift_track(path)

    assert [s.t_s for s in loaded] == pytest.approx([0.0, 0.5, 1.0])
    assert [s.ok for s in loaded] == [True, False, True]
    assert loaded[1].matrix == pytest.approx(np.eye(3))
    assert loaded[2].matrix == pytest.approx(_translate(4.0, -2.0))


def test_calibration_at_returns_corrected_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "sample.mp4"
    cache = tmp_path / "cache"
    _seed_shot_cache(cache, video)
    track = [
        DriftSample(t_s=1.0, matrix=np.eye(3), ok=True),
        DriftSample(t_s=3.0, matrix=_translate(10.0, -3.0), ok=True),
    ]
    shot_calibration.save_drift_track(
        track, cache / f"{video.stem}_shot_1.0_3.0_drift.json", video="sample.mp4",
        anchor_t=2.0, step_s=0.3,
    )

    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("drift was measured despite the cache")

    monkeypatch.setattr(shot_calibration, "measure_drift_track", boom)

    corrected = shot_calibration.calibration_at(video, 2.0, cache_dir=cache)

    assert corrected is not None
    raw = load_calibration(cache / f"{video.stem}_shot_1.0_3.0.json")
    assert corrected.H == pytest.approx(_translate(5.0, -1.5) @ raw.H)
    assert corrected.confidence == "high"


def test_calibration_at_is_identity_when_nothing_is_trusted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "sample.mp4"
    cache = tmp_path / "cache"
    _seed_shot_cache(cache, video)
    track = [
        DriftSample(t_s=1.0, matrix=np.eye(3), ok=False),
        DriftSample(t_s=3.0, matrix=np.eye(3), ok=False),
    ]
    shot_calibration.save_drift_track(
        track, cache / f"{video.stem}_shot_1.0_3.0_drift.json", video="sample.mp4",
        anchor_t=2.0, step_s=0.3,
    )

    corrected = shot_calibration.calibration_at(video, 2.0, cache_dir=cache)

    raw = load_calibration(cache / f"{video.stem}_shot_1.0_3.0.json")
    assert corrected is not None
    assert corrected.H == pytest.approx(raw.H)
    assert corrected.confidence == "high"


def test_calibration_at_returns_none_outside_shots(tmp_path: Path) -> None:
    video = tmp_path / "sample.mp4"
    cache = tmp_path / "cache"
    _seed_shot_cache(cache, video)

    assert shot_calibration.calibration_at(video, 10.0, cache_dir=cache) is None


def _patch_probe(
    monkeypatch: pytest.MonkeyPatch, worst: dict[int, float]
) -> None:
    """Fake decoding and line measurement so probe frames carry known errors.

    The fake frame carries its timestamp as brightness and the mask keeps
    that tag, so the fake line measurement can return a per-probe distance
    without a real video.
    """

    def fake_frame_at(path: Path, t_s: float) -> np.ndarray:
        return np.full((8, 8, 3), round(t_s * 10), np.uint8)

    def fake_mask(frame: np.ndarray) -> np.ndarray:
        return np.broadcast_to(frame[:, :, 0], (8, 8)).copy()

    def fake_distances(cal: Calibration, mask: np.ndarray) -> dict[str, float]:
        key = int(mask[0, 0]) // 10
        if key not in worst:
            return {}
        return {"sideline_left": worst[key], "baseline_far": 1.0}

    monkeypatch.setattr(shot_calibration, "frame_at", fake_frame_at)
    monkeypatch.setattr(shot_calibration, "court_line_mask", fake_mask)
    monkeypatch.setattr(shot_calibration, "per_marking_median_distance_px", fake_distances)


def test_pick_drift_anchor_chooses_the_best_matching_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shot = Shot(start_s=0.0, end_s=7.0, duration_s=7.0, stability_score=1.0)
    worst = {0: 9.0, 1: 7.0, 2: 2.0, 3: 5.0, 4: 8.0, 5: 6.0, 6: 4.0, 7: 3.0}
    _patch_probe(monkeypatch, worst)

    picked = shot_calibration.pick_drift_anchor(
        tmp_path / "sample.mp4", shot, _fixture_calibration(), probes=8
    )

    # Probes stay a tenth of the duration inside both ends: 0.7 ... 6.3,
    # so the worst-table minimum (key 2) is reached at t = 2.3.
    assert picked == pytest.approx(2.3, abs=1e-6)


def test_pick_drift_anchor_falls_back_to_the_midpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shot = Shot(start_s=0.0, end_s=7.0, duration_s=7.0, stability_score=1.0)
    _patch_probe(monkeypatch, {})

    picked = shot_calibration.pick_drift_anchor(
        tmp_path / "sample.mp4", shot, _fixture_calibration(), probes=8
    )

    assert picked == pytest.approx(3.5)


def test_pick_drift_anchor_falls_back_when_frames_are_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shot = Shot(start_s=0.0, end_s=7.0, duration_s=7.0, stability_score=1.0)

    def unreadable(path: Path, t_s: float) -> np.ndarray:
        raise FileNotFoundError(path)

    monkeypatch.setattr(shot_calibration, "frame_at", unreadable)

    picked = shot_calibration.pick_drift_anchor(
        tmp_path / "sample.mp4", shot, _fixture_calibration(), probes=8
    )

    assert picked == pytest.approx(3.5)


def test_calibration_at_measures_the_track_against_the_picked_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "sample.mp4"
    cache = tmp_path / "cache"
    _seed_shot_cache(cache, video)
    _patch_probe(monkeypatch, {1: 5.0, 2: 1.0, 3: 4.0, 4: 6.0, 5: 2.0, 6: 3.0, 7: 7.0, 8: 8.0})
    captured: dict[str, object] = {}

    def fake_measure(video_path: Path, shot: Shot, *, anchor_t: float | None = None, step_s: float = 0.3):
        captured["anchor_t"] = anchor_t
        return [DriftSample(t_s=1.0, matrix=np.eye(3), ok=True)]

    monkeypatch.setattr(shot_calibration, "measure_drift_track", fake_measure)

    corrected = shot_calibration.calibration_at(video, 2.0, cache_dir=cache)

    # Probes run inset 10% from both ends: linspace(1.2, 2.8, 8); the fake
    # worst table makes the key-2 group (t >= 2.11...) the best, and the
    # measurement must be handed exactly that timestamp.
    assert captured["anchor_t"] == pytest.approx(2.1142857, abs=1e-4)
    assert corrected is not None


def test_calibration_at_does_not_probe_when_the_track_is_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "sample.mp4"
    cache = tmp_path / "cache"
    _seed_shot_cache(cache, video)
    shot_calibration.save_drift_track(
        [DriftSample(t_s=1.0, matrix=np.eye(3), ok=True)],
        cache / f"{video.stem}_shot_1.0_3.0_drift.json",
        video="sample.mp4", anchor_t=2.0, step_s=0.3,
    )
    probes: list[float] = []

    def counting_pick(video_path: Path, shot: Shot, cal: Calibration, *, probes: int = 8) -> float:
        probes.append(shot.start_s)
        return 2.0

    monkeypatch.setattr(shot_calibration, "pick_drift_anchor", counting_pick)

    corrected = shot_calibration.calibration_at(video, 2.0, cache_dir=cache)

    assert corrected is not None
    assert probes == []


def test_cached_shot_drift_remeasures_when_the_step_differs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "sample.mp4"
    cache = tmp_path / "cache"
    _seed_shot_cache(cache, video)
    path = cache / f"{video.stem}_shot_1.0_3.0_drift.json"
    shot_calibration.save_drift_track(
        [DriftSample(t_s=1.0, matrix=np.eye(3), ok=True)], path,
        video="sample.mp4", anchor_t=2.0, step_s=0.5,
    )
    fresh = [DriftSample(t_s=1.0, matrix=np.eye(3), ok=True)]

    def fake_measure(video_path: Path, shot: Shot, *, anchor_t=None, step_s: float = 0.3):
        return fresh

    monkeypatch.setattr(shot_calibration, "measure_drift_track", fake_measure)
    shot = Shot(start_s=1.0, end_s=3.0, duration_s=2.0, stability_score=0.9)

    samples = shot_calibration.cached_shot_drift(video, shot, cache, step_s=0.3)

    assert samples == fresh
    import json as _json

    assert _json.loads(path.read_text())["step_s"] == 0.3


def test_calibration_for_time_can_skip_the_drift_correction(tmp_path: Path) -> None:
    """``use_drift=False`` answers with the shot's representative matrix itself."""
    video = tmp_path / "sample.mp4"
    cache = tmp_path / "cache"
    _seed_shot_cache(cache, video)
    shot_calibration.save_drift_track(
        [DriftSample(t_s=2.0, matrix=_translate(10.0, -3.0), ok=True)],
        cache / f"{video.stem}_shot_1.0_3.0_drift.json",
        video="sample.mp4", anchor_t=2.0, step_s=0.3,
    )
    representative = load_calibration(cache / f"{video.stem}_shot_1.0_3.0.json")

    plain = shot_calibration.calibration_for_time(video, 2.0, cache_dir=cache, use_drift=False)

    assert plain is not None
    assert np.array_equal(plain.H, representative.H)
    # outside every static shot the explicit failure stays, for either mode
    assert shot_calibration.calibration_for_time(video, 10.0, cache_dir=cache) is None
    assert shot_calibration.calibration_for_time(video, 10.0, cache_dir=cache, use_drift=False) is None


def test_calibration_for_time_applies_a_written_drift_track(tmp_path: Path) -> None:
    """A known translation in the cache moves the ON answer only."""
    video = tmp_path / "sample.mp4"
    cache = tmp_path / "cache"
    _seed_shot_cache(cache, video)
    shot_calibration.save_drift_track(
        [DriftSample(t_s=2.0, matrix=_translate(10.0, -3.0), ok=True)],
        cache / f"{video.stem}_shot_1.0_3.0_drift.json",
        video="sample.mp4", anchor_t=2.0, step_s=0.3,
    )
    representative = load_calibration(cache / f"{video.stem}_shot_1.0_3.0.json")

    corrected = shot_calibration.calibration_for_time(video, 2.0, cache_dir=cache)
    plain = shot_calibration.calibration_for_time(video, 2.0, cache_dir=cache, use_drift=False)

    assert corrected is not None and plain is not None
    assert corrected.H == pytest.approx(_translate(10.0, -3.0) @ representative.H)
    assert not np.allclose(corrected.H, plain.H)


def test_calibration_for_time_does_not_reparse_the_cached_drift_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached drift track is parsed from disk once per file version.

    Every frame of a shot asks ``calibration_for_time``; re-reading and
    re-parsing the (multi-megabyte) drift JSON per frame is exactly what
    the cache must prevent - while a rewritten file must still be picked
    up, or a re-measured track would be invisible.
    """
    video = tmp_path / "sample.mp4"
    cache = tmp_path / "cache"
    _seed_shot_cache(cache, video)
    drift_path = cache / f"{video.stem}_shot_1.0_3.0_drift.json"
    shot_calibration.save_drift_track(
        [DriftSample(t_s=1.0, matrix=np.eye(3), ok=True),
         DriftSample(t_s=3.0, matrix=_translate(10.0, -3.0), ok=True)],
        drift_path, video="sample.mp4", anchor_t=2.0, step_s=0.3,
    )
    drift_reads = 0
    real_read_text = Path.read_text

    def counting_read_text(self: Path, *args: object, **kwargs: object) -> str:
        nonlocal drift_reads
        if Path(self) == drift_path:
            drift_reads += 1
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read_text)

    first = shot_calibration.calibration_for_time(video, 2.0, cache_dir=cache)
    assert first is not None
    assert drift_reads >= 1
    after_first = drift_reads
    for _ in range(5):
        again = shot_calibration.calibration_for_time(video, 2.0, cache_dir=cache)
        assert again is not None
        assert again.H == pytest.approx(first.H)
    assert drift_reads == after_first, "the cached drift JSON was re-parsed"

    monkeypatch.setattr(Path, "read_text", real_read_text)
    shot_calibration.save_drift_track(
        [DriftSample(t_s=1.0, matrix=_translate(20.0, 4.0), ok=True),
         DriftSample(t_s=3.0, matrix=_translate(20.0, 4.0), ok=True)],
        drift_path, video="sample.mp4", anchor_t=2.0, step_s=0.3,
    )

    updated = shot_calibration.calibration_for_time(video, 2.0, cache_dir=cache)
    representative = load_calibration(cache / f"{video.stem}_shot_1.0_3.0.json")

    assert updated is not None
    assert updated.H == pytest.approx(_translate(20.0, 4.0) @ representative.H)


def test_calibration_for_time_reads_cached_shots_and_calibration_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The shot list and the pooled calibration are read once per version too."""
    video = tmp_path / "sample.mp4"
    cache = tmp_path / "cache"
    _seed_shot_cache(cache, video)
    shots_path = cache / f"{video.stem}_shots_step0.5.json"
    cal_path = cache / f"{video.stem}_shot_1.0_3.0.json"
    reads = {shots_path.name: 0, cal_path.name: 0}
    real_read_text = Path.read_text

    def counting_read_text(self: Path, *args: object, **kwargs: object) -> str:
        name = Path(self).name
        if name in reads:
            reads[name] += 1
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read_text)

    for _ in range(3):
        plain = shot_calibration.calibration_for_time(
            video, 2.0, cache_dir=cache, use_drift=False
        )
        assert plain is not None
    assert reads == {shots_path.name: 1, cal_path.name: 1}

    monkeypatch.setattr(Path, "read_text", real_read_text)
    rewritten = Calibration(
        H=np.diag([3.0, 3.0, 1.0]),
        reproj_error_px=1.0,
        inlier_lines=9,
        support=0.98,
        court_coverage=0.6,
        confidence="high",
        source_frames=[11],
    )
    save_calibration(rewritten, cal_path, video=video.name)

    plain = shot_calibration.calibration_for_time(video, 2.0, cache_dir=cache, use_drift=False)

    assert plain is not None
    assert plain.H == pytest.approx(np.diag([3.0, 3.0, 1.0]))


def test_calibration_for_time_falls_back_when_no_drift_is_trusted(tmp_path: Path) -> None:
    """An all-untrusted track yields the representative coordinates, not an error.

    The result must not hide that the correction failed to apply: the
    corrected matrix equals the plain one point for point.
    """
    video = tmp_path / "sample.mp4"
    cache = tmp_path / "cache"
    _seed_shot_cache(cache, video)
    shot_calibration.save_drift_track(
        [DriftSample(t_s=1.0, matrix=np.eye(3), ok=False),
         DriftSample(t_s=3.0, matrix=np.eye(3), ok=False)],
        cache / f"{video.stem}_shot_1.0_3.0_drift.json",
        video="sample.mp4", anchor_t=2.0, step_s=0.3,
    )

    corrected = shot_calibration.calibration_for_time(video, 2.0, cache_dir=cache)
    plain = shot_calibration.calibration_for_time(video, 2.0, cache_dir=cache, use_drift=False)

    assert corrected is not None and plain is not None
    assert np.array_equal(corrected.H, plain.H)
