"""Tests for the per-shot calibration and drift cache warm-up script.

The heavy seams (shot scan, pooled calibration, drift measurement) are
monkeypatched; what these tests pin down is the script's own job: walk every
detected shot, ask for both caches, and only then claim the files are there.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np

from tennis_analytics.court.calibration import Calibration
from tennis_analytics.pose.shot_calibration import shot_calibration_path, shot_drift_path
from tennis_analytics.video.shots import Shot

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "build_shot_calibration_cache.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("build_shot_calibration_cache_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _fake_calibration() -> Calibration:
    return Calibration(
        H=np.eye(3),
        reproj_error_px=1.0,
        inlier_lines=6,
        support=0.9,
        court_coverage=0.5,
        confidence="high",
        source_frames=[1],
    )


def test_build_cache_writes_calibration_and_drift_for_every_shot(tmp_path: Path) -> None:
    module = _load_script_module()
    video = tmp_path / "clip.mp4"
    cache = tmp_path / "cache"
    shots = [
        Shot(start_s=0.0, end_s=12.0, duration_s=12.0, stability_score=0.5),
        Shot(start_s=30.0, end_s=40.0, duration_s=10.0, stability_score=0.6),
    ]
    measured: list[Shot] = []

    def fake_scan(video_path: Path, step_s: float, cache_dir: Path | None) -> list[Shot]:
        assert video_path == video
        assert step_s == 0.5
        assert cache_dir == cache
        return shots

    def fake_calibration(video_path: Path, shot: Shot, cache_dir: Path) -> Calibration:
        path = shot_calibration_path(video_path, shot, cache_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
        return _fake_calibration()

    def fake_drift(video_path: Path, shot: Shot, cache_dir: Path, **kwargs: object) -> list:
        measured.append(shot)
        path = shot_drift_path(video_path, shot, cache_dir)
        path.write_text("{}\n", encoding="utf-8")
        return []

    module.scan_shots = fake_scan
    module.cached_shot_calibration = fake_calibration
    module.cached_shot_drift = fake_drift

    count = module.build_cache(video, cache)

    assert count == 2
    for shot in shots:
        assert shot_calibration_path(video, shot, cache).is_file()
        assert shot_drift_path(video, shot, cache).is_file()
    assert measured == shots


def test_build_cache_fails_loudly_when_a_cache_file_is_missing(tmp_path: Path) -> None:
    """A shot whose drift file did not appear must not be reported as done."""
    module = _load_script_module()
    video = tmp_path / "clip.mp4"
    cache = tmp_path / "cache"
    shot = Shot(start_s=0.0, end_s=12.0, duration_s=12.0, stability_score=0.5)

    module.scan_shots = lambda video_path, step_s, cache_dir: [shot]

    def write_calibration(video_path: Path, s: Shot, cache_dir: Path) -> Calibration:
        path = shot_calibration_path(video_path, s, cache_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}\n", encoding="utf-8")
        return _fake_calibration()

    module.cached_shot_calibration = write_calibration
    module.cached_shot_drift = lambda video_path, s, cache_dir, **kwargs: []

    try:
        module.build_cache(video, cache)
    except RuntimeError as error:
        assert "drift" in str(error)
    else:
        raise AssertionError("build_cache accepted a missing drift cache file")


def test_rescan_discards_the_stale_shot_list(tmp_path: Path) -> None:
    """Detection parameters changed, so the cached shot list must be droppable.

    Without ``rescan`` the file stays and the scan replays it; with it the
    stale list is gone before the scan runs, so the new parameters take hold.
    """
    module = _load_script_module()
    video = tmp_path / "clip.mp4"
    cache = tmp_path / "cache"
    stale = cache / "clip_shots_step0.5.json"
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("[]", encoding="utf-8")
    existed_at_scan: list[bool] = []

    def fake_scan(video_path: Path, step_s: float, cache_dir: Path | None) -> list[Shot]:
        existed_at_scan.append(stale.exists())
        return []

    module.scan_shots = fake_scan

    assert module.build_cache(video, cache) == 0
    assert module.build_cache(video, cache, rescan=True) == 0
    assert existed_at_scan == [True, False]
    assert not stale.exists()
