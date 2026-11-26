"""Tests for the continuous court-track CLI.

The heavy pipeline (initializer, segment discovery, tracking) is monkeypatched;
what these tests pin down is the script's own job: build the track once, write
the v2 npz, print the summary and, when annotations are given, score the track.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tennis_analytics.court.rig import POSE_ABSENT, FrameCameraPose, SegmentRig
from tennis_analytics.court.track_io import (
    CourtTrack,
    TrackSegment,
    court_track_cache_path,
    save_court_track,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "track_court.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("track_court_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


RIG = SegmentRig(
    segment_id=0,
    start_s=0.0,
    end_s=2.0,
    camera_pos_m=(0.0, -30.0, 10.0),
    base_focal_px=1500.0,
    k1=-0.05,
    image_shape=(480, 640),
)


def _pose(t_s: float, state: str = "locked") -> FrameCameraPose:
    return FrameCameraPose(
        t_s=t_s,
        segment_id=0,
        rotvec_rad=(0.1, 0.2, 0.03),
        log_zoom=0.0,
        state=state,
        support=0.8,
        reproj_error_px=1.0,
        inlier_lines=9,
    )


def _track() -> CourtTrack:
    return CourtTrack(
        video="clip.mp4",
        segments=(
            TrackSegment(
                rig=RIG,
                poses=(_pose(0.0), _pose(1.0), _pose(2.0, state=POSE_ABSENT)),
            ),
        ),
    )


def _install_fake_pipeline(monkeypatch, track: CourtTrack) -> None:
    from tennis_analytics.pose import shot_calibration

    monkeypatch.setattr(shot_calibration, "build_initializer", lambda mode: "initializer")
    monkeypatch.setattr(shot_calibration, "discover_rig_segments", lambda video, init: [])
    monkeypatch.setattr(shot_calibration, "ensure_court_track", lambda *args, **kwargs: track)


def test_track_court_writes_the_v2_cache(tmp_path: Path, monkeypatch) -> None:
    module = _load_script_module()
    _install_fake_pipeline(monkeypatch, _track())
    video = tmp_path / "clip.mp4"

    code = module.main(["--video", str(video), "--cache-dir", str(tmp_path / "cache")])

    assert code == 0
    path = court_track_cache_path(video, tmp_path / "cache")
    assert path.is_file()
    npz = np.load(path, allow_pickle=False)
    assert npz["pose_times"].shape == (3,)


def test_track_court_copies_to_output_npz(tmp_path: Path, monkeypatch) -> None:
    module = _load_script_module()
    _install_fake_pipeline(monkeypatch, _track())
    out = tmp_path / "out" / "track.npz"

    code = module.main(
        [
            "--video",
            str(tmp_path / "clip.mp4"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--output-npz",
            str(out),
        ]
    )

    assert code == 0
    assert out.is_file()


def test_track_court_scores_annotations_when_given(tmp_path: Path, monkeypatch) -> None:
    module = _load_script_module()
    _install_fake_pipeline(monkeypatch, _track())
    annotations = tmp_path / "annotations"
    annotations.mkdir()
    (annotations / "clip.json").write_text(
        json.dumps(
            {
                "video": "clip.mp4",
                "frame_index": 0,
                "frame_time_s": 0.5,
                "corners_px": [[100, 400], [540, 400], [500, 200], [140, 200]],
            }
        ),
        encoding="utf-8",
    )

    code = module.main(
        [
            "--video",
            str(tmp_path / "clip.mp4"),
            "--cache-dir",
            str(tmp_path / "cache"),
            "--annotations",
            str(annotations),
        ]
    )

    assert code == 0
    report = json.loads((tmp_path / "cache" / "clip_court_track_eval.json").read_text("utf-8"))
    assert report["locked_or_coasting_rate"] == pytest.approx(2.0 / 3.0)
    assert report["poses"] == 3


def test_track_court_reports_failure_without_segments(tmp_path: Path, monkeypatch) -> None:
    module = _load_script_module()
    _install_fake_pipeline(monkeypatch, CourtTrack(video="clip.mp4", segments=()))

    code = module.main(
        ["--video", str(tmp_path / "clip.mp4"), "--cache-dir", str(tmp_path / "cache")]
    )

    assert code == 1
    assert not court_track_cache_path(tmp_path / "clip.mp4", tmp_path / "cache").is_file()


def test_track_court_passes_force_to_the_pipeline(tmp_path: Path, monkeypatch) -> None:
    """``--force`` is the user's rebuild button; the script only forwards it."""
    module = _load_script_module()
    from tennis_analytics.pose import shot_calibration

    seen: list[dict] = []

    def fake_ensure(*args, **kwargs):
        seen.append(kwargs)
        return _track()

    monkeypatch.setattr(shot_calibration, "ensure_court_track", fake_ensure)
    video = str(tmp_path / "clip.mp4")
    cache = str(tmp_path / "cache")

    assert module.main(["--video", video, "--cache-dir", cache]) == 0
    assert not seen[0].get("force"), "the default run must not bypass the cache"

    assert module.main(["--video", video, "--cache-dir", cache, "--force"]) == 0
    assert seen[1].get("force") is True


def test_track_court_keeps_a_cache_the_pipeline_already_wrote(
    tmp_path: Path, monkeypatch
) -> None:
    """ensure_court_track owns the cache file; the script must not rewrite it.

    The build pass saves the v2 npz itself, so a second write from the script
    is pure extra IO on a file that can run to hundreds of megabytes.
    """
    module = _load_script_module()
    from tennis_analytics.pose import shot_calibration

    video = tmp_path / "clip.mp4"
    cache = tmp_path / "cache"
    path = court_track_cache_path(video, cache)

    def fake_ensure(*args, **kwargs):
        save_court_track(_track(), path)
        return _track()

    saves: list[Path] = []
    real_save = module.save_court_track
    monkeypatch.setattr(shot_calibration, "ensure_court_track", fake_ensure)
    monkeypatch.setattr(
        module,
        "save_court_track",
        lambda track, p: (saves.append(Path(p)), real_save(track, p))[1],
    )

    assert module.main(["--video", str(video), "--cache-dir", str(cache)]) == 0

    assert path.is_file()
    assert path not in saves, "the script rewrote a cache the pipeline had just written"
