"""CourtTrack: the single v2 cache, SO(3) time lookup and the legacy bridge.

These tests pin the contract Task 6 adds: one ``*_court_track_v2.npz`` file
answers every "where was the camera at time t" question, ``shot_calibration``
prefers it whenever it exists and falls back to the legacy shot path when it
does not, and ``evaluate_court_track`` scores the continuous trajectory.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tennis_analytics.court.annotation import CornerAnnotation
from tennis_analytics.court.bundle import RigSegment
from tennis_analytics.court.calibration import CONFIDENCE_HIGH
from tennis_analytics.court.evaluation import evaluate_court_track
from tennis_analytics.court.geometry import COURT_CORNERS_M
from tennis_analytics.court.homography import court_to_image
from tennis_analytics.court.rig import (
    POSE_ABSENT,
    POSE_COASTING,
    POSE_LOCKED,
    FrameCameraPose,
    SegmentRig,
    matrix_to_rodrigues,
    pose_to_calibration,
    rodrigues_to_matrix,
)
from tennis_analytics.court.track_io import (
    CourtTrack,
    TrackSegment,
    court_track_cache_path,
    load_court_track,
    save_court_track,
)
from tennis_analytics.pose import shot_calibration
from tennis_analytics.video.shots import Shot

CAMERA_M = (0.0, -30.0, 10.0)
FOCAL_PX = 1500.0
IMAGE_SHAPE = (1080, 1920)


def _look_at_rotvec(camera: tuple[float, float, float], target: tuple[float, float, float]):
    """Rodrigues vector of an OpenCV-frame camera looking at ``target``."""
    forward = np.asarray(target, dtype=float) - np.asarray(camera, dtype=float)
    forward /= float(np.linalg.norm(forward))
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= float(np.linalg.norm(right))
    down = np.cross(forward, right)
    return matrix_to_rodrigues(np.stack([right, down, forward]))


def _rig(segment_id: int = 0, start_s: float = 0.0, end_s: float = 10.0) -> SegmentRig:
    return SegmentRig(
        segment_id=segment_id,
        start_s=start_s,
        end_s=end_s,
        camera_pos_m=CAMERA_M,
        base_focal_px=FOCAL_PX,
        k1=-0.05,
        image_shape=IMAGE_SHAPE,
    )


def _pose(
    t_s: float,
    segment_id: int = 0,
    rotvec: tuple[float, float, float] | None = None,
    state: str = POSE_LOCKED,
    support: float = 0.8,
    log_zoom: float = 0.0,
    reproj_error_px: float = 1.0,
    inlier_lines: int = 9,
    rot_cov: np.ndarray | None = None,
) -> FrameCameraPose:
    if rotvec is None:
        rotvec = tuple(float(value) for value in _look_at_rotvec(CAMERA_M, (0.0, 0.0, 0.0)))
    return FrameCameraPose(
        t_s=t_s,
        segment_id=segment_id,
        rotvec_rad=tuple(float(value) for value in rotvec),
        log_zoom=log_zoom,
        state=state,
        support=support,
        reproj_error_px=reproj_error_px,
        inlier_lines=inlier_lines,
        rot_cov=rot_cov,
    )


def _two_segment_track() -> CourtTrack:
    return CourtTrack(
        video="clip.mp4",
        segments=(
            TrackSegment(
                rig=_rig(0, 0.0, 10.0),
                poses=(_pose(0.0), _pose(2.0), _pose(10.0)),
            ),
            TrackSegment(
                rig=_rig(1, 20.0, 30.0),
                poses=(_pose(20.0, 1), _pose(30.0, 1)),
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Cache path and save / load round trip
# ---------------------------------------------------------------------------


def test_court_track_cache_path_names_the_v2_file(tmp_path: Path) -> None:
    path = court_track_cache_path(tmp_path / "sample1.mp4", tmp_path / "cache")
    assert path == tmp_path / "cache" / "sample1_court_track_v2.npz"


def test_save_and_load_round_trip_keeps_every_field(tmp_path: Path) -> None:
    cov = np.diag([1e-6, 2e-6, 3e-6])
    track = CourtTrack(
        video="clip.mp4",
        segments=(
            TrackSegment(
                rig=_rig(0, 0.0, 10.0),
                poses=(
                    _pose(0.0),
                    _pose(
                        1.0,
                        state=POSE_COASTING,
                        support=0.5,
                        log_zoom=0.1,
                        reproj_error_px=2.5,
                        inlier_lines=7,
                        rot_cov=cov,
                    ),
                    _pose(2.0, state=POSE_ABSENT, support=0.1),
                ),
            ),
            TrackSegment(rig=_rig(1, 20.0, 30.0), poses=(_pose(20.0, 1),)),
        ),
    )
    path = tmp_path / "clip_court_track_v2.npz"

    save_court_track(track, path)
    loaded = load_court_track(path)

    assert loaded.video == "clip.mp4"
    assert len(loaded.segments) == 2
    assert loaded.segments[0].rig == track.segments[0].rig
    assert loaded.segments[1].rig == track.segments[1].rig

    middle = loaded.segments[0].poses[1]
    assert middle.t_s == pytest.approx(1.0)
    assert middle.rotvec_rad == pytest.approx(track.segments[0].poses[1].rotvec_rad)
    assert middle.segment_id == 0
    assert middle.state == POSE_COASTING
    assert middle.support == pytest.approx(0.5)
    assert middle.log_zoom == pytest.approx(0.1)
    assert middle.reproj_error_px == pytest.approx(2.5)
    assert middle.inlier_lines == 7
    assert middle.rot_cov is not None
    assert np.asarray(middle.rot_cov) == pytest.approx(track.segments[0].poses[1].rot_cov)

    assert loaded.segments[0].poses[2].state == POSE_ABSENT
    assert loaded.segments[0].poses[2].rot_cov is None
    assert loaded.segments[1].poses[0].segment_id == 1


def test_saved_file_is_pickle_free(tmp_path: Path) -> None:
    track = CourtTrack(video="clip.mp4", segments=(TrackSegment(rig=_rig(), poses=(_pose(0.0),)),))
    path = tmp_path / "clip_court_track_v2.npz"

    save_court_track(track, path)

    with np.load(path, allow_pickle=False) as data:
        assert {"meta", "pose_times", "pose_rotvec", "pose_rot_cov"} <= set(data.files)


# ---------------------------------------------------------------------------
# pose_at: segment lookup, SO(3) interpolation, absent handling
# ---------------------------------------------------------------------------


def test_pose_at_picks_the_segment_containing_the_time() -> None:
    track = _two_segment_track()

    found = track.pose_at(25.0)
    assert found is not None
    rig, pose = found
    assert rig.segment_id == 1
    assert pose.segment_id == 1
    assert track.pose_at(15.0) is None
    assert track.pose_at(-1.0) is None
    assert track.pose_at(35.0) is None


def test_pose_at_interpolates_rotation_on_so3_not_by_rotvec_average() -> None:
    first = _pose(0.0, rotvec=(1.2, 0.0, 0.0))
    second = _pose(2.0, rotvec=(0.0, 1.2, 0.0))
    track = CourtTrack(
        video="clip.mp4",
        segments=(TrackSegment(rig=_rig(0, 0.0, 2.0), poses=(first, second)),),
    )

    found = track.pose_at(1.0)
    assert found is not None
    _, pose = found

    r_first = rodrigues_to_matrix(first.rotvec_rad)
    r_second = rodrigues_to_matrix(second.rotvec_rad)
    expected = rodrigues_to_matrix(0.5 * matrix_to_rodrigues(r_second @ r_first.T)) @ r_first
    got = rodrigues_to_matrix(pose.rotvec_rad)
    assert got == pytest.approx(expected, abs=1e-9)
    naive = rodrigues_to_matrix((0.15, 0.15, 0.0))
    assert not np.allclose(got, naive, atol=1e-3)
    assert pose.t_s == pytest.approx(1.0)


def test_pose_at_blends_scalars_and_covariance_linearly() -> None:
    cov_a = np.eye(3) * 1e-6
    cov_b = np.eye(3) * 3e-6
    first = _pose(0.0, support=0.8, log_zoom=0.0, reproj_error_px=1.0, inlier_lines=9, rot_cov=cov_a)
    second = _pose(
        2.0,
        state=POSE_COASTING,
        support=0.4,
        log_zoom=0.2,
        reproj_error_px=3.0,
        inlier_lines=5,
        rot_cov=cov_b,
    )
    track = CourtTrack(
        video="clip.mp4",
        segments=(TrackSegment(rig=_rig(0, 0.0, 2.0), poses=(first, second)),),
    )

    early = track.pose_at(0.5)
    late = track.pose_at(1.5)
    assert early is not None and late is not None
    _, early_pose = early
    _, late_pose = late

    assert early_pose.support == pytest.approx(0.7)
    assert early_pose.log_zoom == pytest.approx(0.05)
    assert early_pose.reproj_error_px == pytest.approx(1.5)
    assert early_pose.inlier_lines == 8
    assert early_pose.state == POSE_LOCKED
    assert np.asarray(early_pose.rot_cov) == pytest.approx(0.75 * cov_a + 0.25 * cov_b)
    assert late_pose.support == pytest.approx(0.5)
    assert late_pose.state == POSE_COASTING


def test_pose_at_returns_none_at_and_across_absent_samples() -> None:
    track = CourtTrack(
        video="clip.mp4",
        segments=(
            TrackSegment(
                rig=_rig(0, 0.0, 2.0),
                poses=(
                    _pose(0.0),
                    _pose(1.0, state=POSE_ABSENT, support=0.05),
                    _pose(2.0),
                ),
            ),
        ),
    )

    assert track.pose_at(1.0) is None
    assert track.pose_at(0.5) is None
    assert track.pose_at(1.5) is None
    assert track.pose_at(0.0) is not None
    assert track.pose_at(2.0) is not None


# ---------------------------------------------------------------------------
# calibration_at and visible_intervals
# ---------------------------------------------------------------------------


def test_calibration_at_matches_pose_to_calibration_and_none_outside() -> None:
    track = CourtTrack(
        video="clip.mp4",
        segments=(
            TrackSegment(
                rig=_rig(0, 0.0, 2.0),
                poses=(_pose(0.0), _pose(1.0, state=POSE_ABSENT), _pose(2.0)),
            ),
        ),
    )

    cal = track.calibration_at(0.0)
    assert cal is not None
    assert cal.confidence == CONFIDENCE_HIGH
    expected = pose_to_calibration(track.segments[0].rig, track.segments[0].poses[0])
    assert cal.H == pytest.approx(expected.H)
    assert cal.image_shape == IMAGE_SHAPE
    assert track.calibration_at(1.0) is None
    assert track.calibration_at(99.0) is None


def test_visible_intervals_merges_locked_and_coasting_runs() -> None:
    track = CourtTrack(
        video="clip.mp4",
        segments=(
            TrackSegment(
                rig=_rig(0, 0.0, 4.0),
                poses=(
                    _pose(0.0),
                    _pose(1.0),
                    _pose(2.0, state=POSE_COASTING, support=0.3),
                    _pose(3.0, state=POSE_ABSENT, support=0.05),
                    _pose(4.0),
                ),
            ),
        ),
    )

    shots = track.visible_intervals()

    assert all(isinstance(shot, Shot) for shot in shots)
    assert [(shot.start_s, shot.end_s) for shot in shots] == [(0.0, 2.0), (4.0, 4.0)]
    assert shots[0].duration_s == pytest.approx(2.0)
    assert 0.0 <= shots[0].stability_score <= 1.0


def test_shot_at_returns_the_visible_interval_containing_the_time() -> None:
    track = CourtTrack(
        video="clip.mp4",
        segments=(
            TrackSegment(
                rig=_rig(0, 0.0, 4.0),
                poses=(
                    _pose(0.0),
                    _pose(2.0, state=POSE_COASTING),
                    _pose(3.0, state=POSE_ABSENT),
                    _pose(4.0),
                ),
            ),
        ),
    )

    shot = track.shot_at(1.0)
    assert shot is not None
    assert (shot.start_s, shot.end_s) == (0.0, 2.0)
    assert track.shot_at(3.0) is None
    assert track.shot_at(4.0) is not None


# ---------------------------------------------------------------------------
# The transparent bridge in pose.shot_calibration
# ---------------------------------------------------------------------------


def _write_v2_cache(tmp_path: Path, track: CourtTrack) -> tuple[Path, Path]:
    video = tmp_path / "clip.mp4"
    cache = tmp_path / "cache"
    cache.mkdir()
    save_court_track(track, court_track_cache_path(video, cache))
    return video, cache


def test_calibration_for_time_prefers_the_cached_court_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    track = CourtTrack(
        video="clip.mp4",
        segments=(TrackSegment(rig=_rig(0, 0.0, 10.0), poses=(_pose(0.0), _pose(10.0))),),
    )
    video, cache = _write_v2_cache(tmp_path, track)

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("the legacy shot path must not run when a v2 track exists")

    monkeypatch.setattr(shot_calibration, "scan_shots", forbidden)
    monkeypatch.setattr(shot_calibration, "detect_static_shots", forbidden)

    cal = shot_calibration.calibration_for_time(video, 5.0, cache_dir=cache)
    assert cal is not None
    assert cal.confidence == CONFIDENCE_HIGH
    assert shot_calibration.calibration_for_time(video, 100.0, cache_dir=cache) is None


def test_shot_at_prefers_the_cached_court_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    track = CourtTrack(
        video="clip.mp4",
        segments=(
            TrackSegment(
                rig=_rig(0, 0.0, 4.0),
                poses=(
                    _pose(0.0),
                    _pose(2.0),
                    _pose(3.0, state=POSE_ABSENT),
                    _pose(4.0),
                ),
            ),
        ),
    )
    video, cache = _write_v2_cache(tmp_path, track)

    def forbidden(*args: object, **kwargs: object) -> object:
        raise AssertionError("the legacy shot path must not run when a v2 track exists")

    monkeypatch.setattr(shot_calibration, "scan_shots", forbidden)

    shot = shot_calibration.shot_at(video, 1.0, cache_dir=cache)
    assert shot is not None
    assert (shot.start_s, shot.end_s) == (0.0, 2.0)
    assert shot_calibration.shot_at(video, 3.0, cache_dir=cache) is None


def test_lookups_fall_back_to_the_legacy_path_without_a_track(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shots = [Shot(start_s=0.0, end_s=10.0, duration_s=10.0, stability_score=0.5)]
    monkeypatch.setattr(shot_calibration, "scan_shots", lambda video, step_s, cache_dir: shots)

    shot = shot_calibration.shot_at(
        tmp_path / "clip.mp4", 5.0, cache_dir=tmp_path / "no_track_here"
    )

    assert shot == shots[0]


# ---------------------------------------------------------------------------
# ensure_court_track
# ---------------------------------------------------------------------------


def test_ensure_court_track_builds_once_and_caches_the_npz(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "clip.mp4"
    cache = tmp_path / "cache"
    segment = RigSegment(
        segment_id=0,
        start_s=0.0,
        end_s=2.0,
        score=1.0,
        rig_init=(_rig(0, 0.0, 0.0), _pose(0.0)),
    )
    refined_rig = replace(_rig(0, 0.0, 0.0), base_focal_px=2100.0)
    tracked = [_pose(0.0), _pose(1.0), _pose(2.0)]
    modes: list[str] = []

    def fake_initializer(mode: str) -> str:
        modes.append(mode)
        return "initializer"

    def fake_window(path: Path, *, start_s: float, stop_s: float, step_s: float):
        assert (start_s, stop_s) == (0.0, 2.0)
        assert step_s == pytest.approx(1.0)
        return [(0.0, np.zeros((8, 8, 3), np.uint8)), (1.0, None), (2.0, None)]

    monkeypatch.setattr(shot_calibration, "build_initializer", fake_initializer)
    monkeypatch.setattr(shot_calibration, "discover_rig_segments", lambda v, init, **kw: [segment])
    monkeypatch.setattr(shot_calibration, "iter_frames_window", fake_window)
    monkeypatch.setattr(
        shot_calibration,
        "refine_segment_rig",
        lambda frames, rig, pose, **kwargs: (refined_rig, [_pose(0.0)]),
    )
    monkeypatch.setattr(
        shot_calibration,
        "track_segment_rotations_streaming",
        lambda frames, rig, anchors, **kwargs: tracked,
    )

    track = shot_calibration.ensure_court_track(
        video, cache, target_hz=1.0, initializer_mode="geometric"
    )

    assert modes == ["geometric"]
    assert len(track.segments) == 1
    assert track.segments[0].rig.base_focal_px == pytest.approx(2100.0)
    assert (track.segments[0].rig.start_s, track.segments[0].rig.end_s) == (0.0, 2.0)
    assert [pose.t_s for pose in track.segments[0].poses] == [0.0, 1.0, 2.0]

    path = court_track_cache_path(video, cache)
    assert path.is_file()
    reloaded = load_court_track(path)
    assert [pose.t_s for pose in reloaded.segments[0].poses] == [0.0, 1.0, 2.0]

    monkeypatch.setattr(
        shot_calibration,
        "discover_rig_segments",
        lambda v, init, **kw: pytest.fail("the cached track must not rebuild"),
    )
    again = shot_calibration.ensure_court_track(video, cache, target_hz=1.0)
    assert [pose.t_s for pose in again.segments[0].poses] == [0.0, 1.0, 2.0]


def test_ensure_court_track_keeps_a_segment_without_anchors_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "clip.mp4"
    cache = tmp_path / "cache"
    segment = RigSegment(
        segment_id=0, start_s=0.0, end_s=2.0, score=1.0, rig_init=(_rig(), _pose(0.0))
    )
    monkeypatch.setattr(shot_calibration, "build_initializer", lambda mode: "initializer")
    monkeypatch.setattr(shot_calibration, "discover_rig_segments", lambda v, init, **kw: [segment])
    monkeypatch.setattr(
        shot_calibration,
        "iter_frames_window",
        lambda path, **kwargs: [(0.0, np.zeros((8, 8, 3), np.uint8))],
    )
    monkeypatch.setattr(
        shot_calibration, "refine_segment_rig", lambda frames, rig, pose, **kwargs: (rig, [])
    )

    track = shot_calibration.ensure_court_track(video, cache)

    assert track.segments == ()
    assert not court_track_cache_path(video, cache).is_file()


# ---------------------------------------------------------------------------
# evaluate_court_track
# ---------------------------------------------------------------------------


def test_evaluate_court_track_reports_locked_rate_jitter_and_jump() -> None:
    still = CourtTrack(
        video="clip.mp4",
        segments=(
            TrackSegment(
                rig=_rig(0, 0.0, 2.0),
                poses=(
                    _pose(0.0),
                    _pose(1.0),
                    _pose(2.0, state=POSE_ABSENT, support=0.05),
                ),
            ),
        ),
    )

    result = evaluate_court_track(still, [])

    assert result["poses"] == 3
    assert result["segments"] == 1
    assert result["locked_or_coasting_rate"] == pytest.approx(2.0 / 3.0)
    assert result["far_baseline_jitter_median_m"] == pytest.approx(0.0, abs=1e-6)
    assert result["max_corner_step_jump_px"] == pytest.approx(0.0, abs=1e-6)

    turned = replace(
        _pose(1.0),
        rotvec_rad=tuple(
            float(value)
            for value in (
                matrix_to_rodrigues(
                    rodrigues_to_matrix((0.05, 0.0, 0.0))
                    @ rodrigues_to_matrix(_look_at_rotvec(CAMERA_M, (0.0, 0.0, 0.0)))
                )
            )
        ),
    )
    moving = CourtTrack(
        video="clip.mp4",
        segments=(TrackSegment(rig=_rig(0, 0.0, 1.0), poses=(_pose(0.0), turned)),),
    )

    result = evaluate_court_track(moving, [])

    assert result["far_baseline_jitter_median_m"] > 0.01
    assert result["max_corner_step_jump_px"] > 1.0


def test_evaluate_court_track_never_pairs_poses_across_segments() -> None:
    second_rotvec = tuple(
        float(value) for value in _look_at_rotvec(CAMERA_M, (25.0, -20.0, 0.0))
    )
    track = CourtTrack(
        video="clip.mp4",
        segments=(
            TrackSegment(rig=_rig(0, 0.0, 1.0), poses=(_pose(0.0), _pose(1.0))),
            TrackSegment(
                rig=_rig(1, 20.0, 21.0),
                poses=(_pose(20.0, 1, second_rotvec), _pose(21.0, 1, second_rotvec)),
            ),
        ),
    )

    result = evaluate_court_track(track, [])

    assert result["segments"] == 2
    assert result["max_corner_step_jump_px"] == pytest.approx(0.0, abs=1e-6)


def test_evaluate_court_track_scores_annotations_and_negatives() -> None:
    track = CourtTrack(
        video="clip.mp4",
        segments=(TrackSegment(rig=_rig(0, 0.0, 1.0), poses=(_pose(0.0), _pose(1.0))),),
    )
    cal = track.calibration_at(0.0)
    assert cal is not None
    corners = court_to_image(
        cal.H, COURT_CORNERS_M, k1=cal.k1, image_shape=cal.image_shape
    ).tolist()
    annotations = [
        CornerAnnotation(
            video="clip.mp4", frame_index=0, frame_time_s=0.2, corners_px=corners
        ),
        CornerAnnotation(
            video="other.mp4", frame_index=0, frame_time_s=0.2, corners_px=[[0, 0], [100, 0], [100, 100], [0, 100]]
        ),
    ]

    result = evaluate_court_track(track, annotations, video="clip.mp4", negatives=[50.0])

    assert result["median_corner_error_px"] is not None
    assert result["median_corner_error_px"] < 0.5
    assert result["negative_frames"] == 1
    assert result["false_success_on_negative"] == 0

    on_court = evaluate_court_track(track, [], negatives=[0.0])
    assert on_court["false_success_on_negative"] == 1


def test_evaluate_court_track_reports_unmeasured_without_evidence() -> None:
    track = CourtTrack(video="clip.mp4", segments=())

    result = evaluate_court_track(track, [])

    assert result["poses"] == 0
    assert result["locked_or_coasting_rate"] == 0.0
    assert result["median_corner_error_px"] is None
    assert result["far_baseline_jitter_median_m"] is None
    assert result["max_corner_step_jump_px"] is None
