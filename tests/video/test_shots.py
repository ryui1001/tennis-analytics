"""Tests for static shot detection and its four safeguards.

Frame sampling and motion estimation are monkeypatched so each test drives
``detect_static_shots`` with an explicit motion-magnitude series instead of a
real video file. Each series entry is the magnitude for one sampled interval;
``None`` makes the fake estimator raise ``ValueError`` (a cut or a frame too
degenerate to trust).
"""

import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from tennis_analytics.video import shots
from tennis_analytics.video.shots import Shot, detect_static_shots

VIDEO = Path("/nonexistent/sample.mp4")


def _patch_video(
    monkeypatch: pytest.MonkeyPatch,
    magnitudes: list[float | None],
    sample_interval_s: float = 0.5,
    height: int = 48,
) -> None:
    """Drive the sampling seam with an explicit magnitude series.

    The fake is stateless: a frame carries its global sample index in two
    bytes, so a window (or a forked worker) can look its slice up without a
    shared iterator, and series longer than 256 samples survive. ``None``
    entries make the fake estimator raise. ``height`` sets the reported
    frame height for resolution-aware defaults.
    """
    duration_s = (len(magnitudes) + 1) * sample_interval_s

    def fake_probe(path):
        from tennis_analytics.io.video import VideoInfo

        assert path == VIDEO
        return VideoInfo(10.0, int(10 * duration_s), duration_s, 64, height)

    def fake_window(path, *, start_s, stop_s, step_s):
        k_min = math.ceil((start_s - 1e-9) / sample_interval_s)
        k_max = min(math.floor((stop_s + 1e-9) / sample_interval_s), len(magnitudes))
        for k in range(k_min, k_max + 1):
            frame = np.zeros((8, 8, 3), np.uint8)
            frame[:, :, 0] = k % 256
            frame[:, :, 1] = k // 256
            yield k * sample_interval_s, frame

    def fake_estimate_motion(prev_frame, curr_frame):
        index = int(curr_frame[0, 0, 0]) + 256 * int(curr_frame[0, 0, 1])
        value = magnitudes[index - 1]
        if value is None:
            raise ValueError("not enough trackable features to estimate motion")
        return value, 0.0, 0.0

    monkeypatch.setattr(shots, "probe", fake_probe)
    monkeypatch.setattr(shots, "iter_frames_window", fake_window)
    monkeypatch.setattr(shots, "estimate_motion", fake_estimate_motion)


def test_shot_dataclass_exposes_expected_fields() -> None:
    shot = Shot(start_s=12.5, end_s=20.0, duration_s=7.5, stability_score=0.9)
    assert shot.start_s == 12.5
    assert shot.end_s == 20.0
    assert shot.duration_s == 7.5
    assert shot.stability_score == 0.9


def test_shot_is_frozen() -> None:
    shot = Shot(start_s=0.0, end_s=6.0, duration_s=6.0, stability_score=0.8)
    with pytest.raises(FrozenInstanceError):
        shot.start_s = 1.0  # type: ignore[misc]


def test_static_video_yields_single_full_length_shot(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_video(monkeypatch, [1.0] * 40)
    result = detect_static_shots(VIDEO)
    assert len(result) == 1
    shot = result[0]
    assert isinstance(shot, Shot)
    assert shot.start_s == pytest.approx(0.0)
    assert shot.end_s == pytest.approx(20.0)
    assert shot.duration_s == pytest.approx(20.0)
    assert 0.0 < shot.stability_score <= 1.0


def test_segments_shorter_than_min_duration_are_excluded(monkeypatch: pytest.MonkeyPatch) -> None:
    # 3 s of static, 6 s of motion, 3 s of static: both candidates are < 5 s.
    _patch_video(monkeypatch, [1.0] * 6 + [30.0] * 12 + [1.0] * 6)
    assert detect_static_shots(VIDEO) == []


def test_only_segments_meeting_min_duration_survive(monkeypatch: pytest.MonkeyPatch) -> None:
    # 3 s short segment, 6 s gap, then a 12 s static shot.
    _patch_video(monkeypatch, [1.0] * 6 + [30.0] * 12 + [1.0] * 24)
    result = detect_static_shots(VIDEO)
    assert len(result) == 1
    assert result[0].start_s == pytest.approx(9.0)
    assert result[0].duration_s == pytest.approx(12.0)


def test_hand_jitter_below_threshold_does_not_fragment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Realistic handheld jitter: values swing widely but stay under 4.0.
    jitter = [0.3, 3.7, 1.2, 3.9] * 10
    _patch_video(monkeypatch, jitter)
    result = detect_static_shots(VIDEO)
    assert len(result) == 1
    assert result[0].duration_s == pytest.approx(20.0)


def test_single_spike_above_threshold_is_smoothed_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    magnitudes = [1.0] * 40
    magnitudes[20] = 5.5  # one sample of jitter past the threshold
    _patch_video(monkeypatch, magnitudes)
    result = detect_static_shots(VIDEO)
    assert len(result) == 1
    assert result[0].duration_s == pytest.approx(20.0)


def test_high_resolution_default_threshold_scales_to_20(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 2160p: the same camera shake and the moving players push pixel motion
    # far past 4.0, so the default threshold scales up and the shot survives.
    _patch_video(monkeypatch, [10.0] * 40, height=2160)
    result = detect_static_shots(VIDEO)
    assert len(result) == 1
    assert result[0].duration_s == pytest.approx(20.0)


def test_1080p_default_threshold_stays_at_4(monkeypatch: pytest.MonkeyPatch) -> None:
    # The scaling is for above-1080p only: at 1080p a magnitude of 10.0 is
    # real motion and must still break the shot.
    _patch_video(monkeypatch, [10.0] * 40, height=1080)
    assert detect_static_shots(VIDEO) == []


def test_explicit_threshold_is_not_rescaled_on_4k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Only the untouched default adapts; a caller-chosen threshold is honoured
    # at any resolution.
    _patch_video(monkeypatch, [10.0] * 40, height=2160)
    assert detect_static_shots(VIDEO, motion_threshold=8.0) == []


def test_nearby_segments_are_merged_into_one_shot(monkeypatch: pytest.MonkeyPatch) -> None:
    # 8 s static, a 1 s wobble of clearly-moving samples, 8 s static again.
    _patch_video(monkeypatch, [1.0] * 16 + [30.0] * 2 + [1.0] * 16)
    result = detect_static_shots(VIDEO)
    assert len(result) == 1
    assert result[0].start_s == pytest.approx(0.0)
    assert result[0].end_s == pytest.approx(17.0)
    assert result[0].duration_s == pytest.approx(17.0)


def test_hard_camera_jump_during_gap_is_not_merged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 8 s static, a brief 1 s jump with large pan motion, 8 s static again.
    # A large pan jump shifts the scene and must not be merged into one shot.
    _patch_video(monkeypatch, [1.0] * 16 + [120.0] * 2 + [1.0] * 16)
    result = detect_static_shots(VIDEO)
    assert len(result) == 2
    assert result[0].start_s == pytest.approx(0.0)
    assert result[0].end_s == pytest.approx(8.0)
    assert result[1].start_s == pytest.approx(9.0)
    assert result[1].end_s == pytest.approx(17.0)



def test_distant_segments_stay_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    # Same as the merge case but with a 3 s gap: too long to be negligible.
    _patch_video(monkeypatch, [1.0] * 16 + [30.0] * 6 + [1.0] * 16)
    result = detect_static_shots(VIDEO)
    assert len(result) == 2
    assert result[0].start_s == pytest.approx(0.0)
    assert result[0].end_s == pytest.approx(8.0)
    assert result[1].start_s == pytest.approx(11.0)
    assert result[1].end_s == pytest.approx(19.0)


def test_max_shots_keeps_the_most_stable_candidates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Five static shots of 6, 10, 12, 8 and 7 s separated by 3 s motion gaps.
    durations_s = [6.0, 10.0, 12.0, 8.0, 7.0]
    magnitudes: list[float | None] = []
    for index, duration_s in enumerate(durations_s):
        magnitudes += [1.0] * int(duration_s / 0.5)
        if index < len(durations_s) - 1:
            magnitudes += [30.0] * 6
    _patch_video(monkeypatch, magnitudes)
    all_shots = detect_static_shots(VIDEO, max_shots=15)
    assert [s.duration_s for s in all_shots] == pytest.approx(durations_s)

    _patch_video(monkeypatch, magnitudes)  # fresh series for the second run
    capped = detect_static_shots(VIDEO, max_shots=3)
    assert len(capped) == 3
    # The three longest (10, 12, 8 s) survive, returned in time order.
    assert [s.duration_s for s in capped] == pytest.approx([10.0, 12.0, 8.0])


def test_default_max_shots_keeps_twenty_shots(monkeypatch: pytest.MonkeyPatch) -> None:
    # Twenty 6 s shots separated by 3 s motion gaps: the default cap must let
    # all of them through so every rally of a multi-shot video survives.
    magnitudes: list[float | None] = []
    for index in range(20):
        magnitudes += [1.0] * 12
        if index < 19:
            magnitudes += [30.0] * 6
    _patch_video(monkeypatch, magnitudes)
    result = detect_static_shots(VIDEO)
    assert len(result) == 20
    assert all(shot.duration_s == pytest.approx(6.0) for shot in result)


def test_unreadable_interval_breaks_shot_without_crashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A hard cut in the middle: estimate_motion raises ValueError there.
    _patch_video(monkeypatch, [1.0] * 14 + [None] + [1.0] * 14)
    result = detect_static_shots(VIDEO)
    assert len(result) == 2
    assert result[0].end_s == pytest.approx(7.0)
    assert result[1].start_s == pytest.approx(7.5)


def test_video_with_too_few_frames_returns_no_shots(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_video(monkeypatch, [])
    assert detect_static_shots(VIDEO) == []


def test_stability_finds_calmer_segment_more_stable(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two equal 6 s shots; the second carries jitter near the threshold.
    _patch_video(monkeypatch, [0.5] * 12 + [30.0] * 6 + [3.5] * 12)
    result = detect_static_shots(VIDEO)
    assert len(result) == 2
    assert result[0].stability_score > result[1].stability_score


def test_non_positive_sample_interval_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_video(monkeypatch, [1.0] * 12)
    with pytest.raises(ValueError):
        detect_static_shots(VIDEO, sample_interval_s=0.0)


def test_parallel_detection_matches_serial(monkeypatch) -> None:
    magnitudes = [1.0] * 16 + [30.0] * 6 + [1.0] * 40 + [None] + [1.0] * 30
    _patch_video(monkeypatch, magnitudes)
    serial = detect_static_shots(VIDEO, workers=1)
    _patch_video(monkeypatch, magnitudes)
    parallel = detect_static_shots(VIDEO, workers=5)
    assert [s.start_s for s in parallel] == pytest.approx([s.start_s for s in serial])
    assert [s.end_s for s in parallel] == pytest.approx([s.end_s for s in serial])
    assert [s.stability_score for s in parallel] == pytest.approx(
        [s.stability_score for s in serial]
    )
    assert len(parallel) == len(serial) >= 2


def test_workers_clamped_for_short_video(monkeypatch) -> None:
    _patch_video(monkeypatch, [1.0] * 10)  # 5 s: too short for even one window
    assert detect_static_shots(VIDEO, workers=64) == detect_static_shots(VIDEO, workers=1)


def test_cut_on_window_boundary_stays_a_break(monkeypatch) -> None:
    # workers=4 over 90 pairs clamps to W=3, boundaries at pair indices 30, 60:
    # the cut (index 30) lands exactly on a window boundary and must not join.
    magnitudes = [1.0] * 30 + [None] + [1.0] * 59
    _patch_video(monkeypatch, magnitudes)
    serial = detect_static_shots(VIDEO, workers=1)
    _patch_video(monkeypatch, magnitudes)
    parallel = detect_static_shots(VIDEO, workers=4)
    assert len(parallel) == 2 == len(serial)
    assert [s.end_s for s in parallel] == pytest.approx([s.end_s for s in serial])
    assert [s.start_s for s in parallel] == pytest.approx([s.start_s for s in serial])


def test_window_missing_one_magnitude_raises(monkeypatch) -> None:
    # 120 pairs split into four windows of 30; the window starting at 15 s
    # yields its last frame, so its series comes one magnitude short. The
    # length guard must fail loudly instead of returning a silently shorter
    # (and timestamp-shifted) series.
    _patch_video(monkeypatch, [1.0] * 120)
    full_window = shots.iter_frames_window

    def short_window(path, *, start_s, stop_s, step_s):
        frames = list(full_window(path, start_s=start_s, stop_s=stop_s, step_s=step_s))
        if abs(start_s - 15.0) < 1e-9:
            frames.pop()
        yield from frames

    monkeypatch.setattr(shots, "iter_frames_window", short_window)
    with pytest.raises(RuntimeError, match="incomplete magnitude series"):
        detect_static_shots(VIDEO, workers=4)


def test_window_failure_propagates(monkeypatch) -> None:
    def broken_window(path, *, start_s, stop_s, step_s):
        raise ValueError("cannot decode window")
        yield  # pragma: no cover

    _patch_video(monkeypatch, [1.0] * 200)
    monkeypatch.setattr(shots, "iter_frames_window", broken_window)
    with pytest.raises(ValueError):
        detect_static_shots(VIDEO, workers=4)
