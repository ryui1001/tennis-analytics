"""Shot-level calibration: equidistant sampling and player-free pooling."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from tennis_analytics.court import calibration
from tennis_analytics.court.bundle import RigSegment
from tennis_analytics.court.calibration import calibrate_shot
from tennis_analytics.court.geometry import court_markings
from tennis_analytics.court.homography import court_to_image, quadrilateral_homography
from tennis_analytics.court.lines import court_line_mask
from tennis_analytics.court.rig import FrameCameraPose, SegmentRig
from tennis_analytics.pose import shot_calibration
from tennis_analytics.video.shots import Shot

SURROUND = (90, 110, 90)
SURFACE = (200, 120, 60)
PLAYER_SHIRT = (240, 240, 240)
FRAME_SIZE = (480, 640)
FPS = 10.0
_COURT_CORNERS = np.array(
    [[-5.485, -11.885], [5.485, -11.885], [5.485, 11.885], [-5.485, 11.885]]
)


def _ground_truth_H() -> np.ndarray:
    """The behind-the-baseline view of ``test_calibration``, fitted into 640x480."""
    return quadrilateral_homography(
        _COURT_CORNERS,
        np.array([[5.0, 445.0], [635.0, 445.0], [410.0, 100.0], [230.0, 100.0]]),
    )


def _render_court(H: np.ndarray) -> np.ndarray:
    """Paint a court-coloured surface and its markings as a camera would see them."""
    frame = np.full((*FRAME_SIZE, 3), SURROUND, np.uint8)
    corners = np.round(court_to_image(H, _COURT_CORNERS)).astype(np.int32)
    cv2.fillConvexPoly(frame, corners, SURFACE)
    for line in court_markings():
        ends = court_to_image(H, np.array([line.p0, line.p1], dtype=float))
        cv2.line(
            frame,
            tuple(np.round(ends[0]).astype(int)),
            tuple(np.round(ends[1]).astype(int)),
            (255, 255, 255),
            3,
        )
    return frame


def _draw_player(frame: np.ndarray, x: int) -> None:
    """A white-shirted player crossing the court at ``x``; the worst occluder."""
    cv2.rectangle(frame, (x, 170), (x + 24, 370), PLAYER_SHIRT, -1)


def _write_video(path: Path, frames: list[np.ndarray]) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


def _corner_deviation(H: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.linalg.norm(
        court_to_image(H, _COURT_CORNERS) - court_to_image(truth, _COURT_CORNERS), axis=1
    )


def test_calibrate_shot_samples_equidistant_timestamps_across_the_interval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    requested: list[float] = []
    base = _render_court(_ground_truth_H())

    def fake_frame_at(path: Path, t_s: float) -> np.ndarray:
        requested.append(t_s)
        return base

    monkeypatch.setattr(calibration, "frame_at", fake_frame_at)
    shot = Shot(start_s=2.0, end_s=4.0, duration_s=2.0, stability_score=1.0)

    cal = calibrate_shot(tmp_path / "clip.mp4", shot, num_samples=5)

    assert requested == pytest.approx([2.0, 2.5, 3.0, 3.5, 4.0])
    assert cal.confidence in {"high", "low"}
    assert cal.source_frames == [0, 1, 2, 3, 4]

    calibrate_shot(tmp_path / "clip.mp4", shot)
    assert len(requested) == 15  # the five above plus the 10 the default samples


def test_the_running_player_reaches_the_per_frame_masks(tmp_path: Path) -> None:
    """Guards the occlusion test below: a player compression dropped before
    the mask stage would leave the consensus nothing to remove, and the test
    would pass without ever exercising player removal."""
    clip = tmp_path / "running.mp4"
    court = _render_court(_ground_truth_H())
    _write_video(clip, [court.copy()] * 30)
    frame_with_player = _render_court(_ground_truth_H())
    _draw_player(frame_with_player, 300)

    white_with_player = int((court_line_mask(frame_with_player) > 0).sum())
    white_without = int((court_line_mask(court) > 0).sum())
    assert white_with_player - white_without > 500


def test_calibrate_shot_votes_a_running_player_out_of_the_pool(tmp_path: Path) -> None:
    H = _ground_truth_H()
    court = _render_court(H)
    frames = []
    for index in range(30):
        frame = court.copy()
        _draw_player(frame, 40 + index * 19)
        frames.append(frame)
    clip = tmp_path / "running.mp4"
    _write_video(clip, frames)
    shot = Shot(start_s=0.5, end_s=2.5, duration_s=2.0, stability_score=0.9)

    cal = calibrate_shot(clip, shot, num_samples=10)

    assert cal.confidence == "high"
    assert len(cal.keypoints) == 14
    assert float(np.median(_corner_deviation(cal.H, H))) < 5.0

    clean_clip = tmp_path / "clean.mp4"
    _write_video(clean_clip, [court] * 30)
    clean = calibrate_shot(clean_clip, shot, num_samples=10)
    assert clean.confidence == "high"
    drift = np.linalg.norm(
        court_to_image(cal.H, _COURT_CORNERS) - court_to_image(clean.H, _COURT_CORNERS),
        axis=1,
    )
    assert float(np.max(drift)) < 3.0


def test_calibrate_shot_fails_on_an_unreadable_video(tmp_path: Path) -> None:
    shot = Shot(start_s=0.0, end_s=2.0, duration_s=2.0, stability_score=0.9)
    cal = calibrate_shot(tmp_path / "absent.mp4", shot)
    assert cal.confidence == "failed"


def test_calibrate_shot_fails_on_an_invalid_video(tmp_path: Path) -> None:
    clip = tmp_path / "broken.mp4"
    clip.write_bytes(b"definitely not a video stream")
    shot = Shot(start_s=0.0, end_s=2.0, duration_s=2.0, stability_score=0.9)
    cal = calibrate_shot(clip, shot)
    assert cal.confidence == "failed"


def test_calibrate_shot_fails_when_the_interval_has_no_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(path: Path, t_s: float) -> np.ndarray:
        raise AssertionError("a degenerate interval must not decode frames")

    monkeypatch.setattr(calibration, "frame_at", forbidden)
    shot = Shot(start_s=3.0, end_s=3.0, duration_s=0.0, stability_score=0.9)
    cal = calibrate_shot(tmp_path / "clip.mp4", shot)
    assert cal.confidence == "failed"


def test_calibrate_shot_fails_when_the_interval_runs_past_the_video(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    _write_video(clip, [_render_court(_ground_truth_H())] * 30)
    shot = Shot(start_s=2.4, end_s=6.0, duration_s=3.6, stability_score=0.9)
    cal = calibrate_shot(clip, shot)
    assert cal.confidence == "failed"


# ---------------------------------------------------------------------------
# ensure_court_track: the per-frame pass must stay streaming
# ---------------------------------------------------------------------------


def _rig(segment_id: int = 0, start_s: float = 0.0, end_s: float = 100.0) -> SegmentRig:
    return SegmentRig(
        segment_id=segment_id,
        start_s=start_s,
        end_s=end_s,
        camera_pos_m=(0.0, -30.0, 10.0),
        base_focal_px=1500.0,
        k1=-0.05,
        image_shape=(1080, 1920),
    )


def _pose(t_s: float) -> FrameCameraPose:
    return FrameCameraPose(t_s=t_s, segment_id=0, rotvec_rad=(0.0, 0.0, 0.0))


def test_ensure_court_track_streams_frames_instead_of_materializing_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The per-frame pass must never hold the whole window in RAM.

    A 4K segment at ``target_hz`` is hundreds of gigabytes of frames when
    materialised, which OOM-killed the build; only a small anchor pool may
    be a list, and the tracking pass must receive a lazy stream.
    """
    video = tmp_path / "clip.mp4"
    cache = tmp_path / "cache"
    segment = RigSegment(
        segment_id=0,
        start_s=0.0,
        end_s=100.0,
        score=1.0,
        rig_init=(_rig(), _pose(0.0)),
    )
    decoded: list[float] = []
    window_calls: list[dict] = []

    def fake_window(path: Path, *, start_s: float, stop_s: float, step_s: float):
        window_calls.append({"start_s": start_s, "stop_s": stop_s, "step_s": step_s})

        def frames():
            timestamp = start_s
            while timestamp <= stop_s + 1e-9:
                decoded.append(timestamp)
                yield timestamp, np.zeros((8, 8, 3), np.uint8)
                timestamp += step_s

        return frames()

    anchor_frames_seen: list = []

    def fake_refine(frames, rig, pose, **kwargs):
        anchor_frames_seen.extend(frames)
        return rig, [_pose(0.0)]

    captured: dict = {}

    def fake_streaming(frames, rig, anchors, **kwargs):
        captured["frames"] = frames
        return [_pose(0.0)]

    def forbidden_batch(frames, rig, anchors, **kwargs):
        raise AssertionError("the batch tracker must not receive the segment's frames")

    monkeypatch.setattr(shot_calibration, "build_initializer", lambda mode: "initializer")
    monkeypatch.setattr(shot_calibration, "discover_rig_segments", lambda v, init: [segment])
    monkeypatch.setattr(shot_calibration, "iter_frames_window", fake_window)
    monkeypatch.setattr(shot_calibration, "refine_segment_rig", fake_refine)
    monkeypatch.setattr(
        shot_calibration, "track_segment_rotations", forbidden_batch, raising=False
    )
    monkeypatch.setattr(
        shot_calibration,
        "track_segment_rotations_streaming",
        fake_streaming,
        raising=False,
    )

    shot_calibration.ensure_court_track(video, cache, target_hz=15.0)

    # The refinement only gets a small anchor pool spread over the segment,
    # sampled at >= 1 s steps, never the full 15 Hz window.
    assert len(anchor_frames_seen) <= 49

    # The tracking pass receives a lazy stream: at the moment of the call
    # only the anchor pool has been decoded, not the 15 Hz frames.
    stream = captured["frames"]
    assert not isinstance(stream, (list, tuple))
    assert len(decoded) <= 49
    timestamp, frame, exclude_bboxes = next(iter(stream))
    assert timestamp == pytest.approx(0.0)
    assert frame.shape == (8, 8, 3)
    assert exclude_bboxes == []
    # One consumed frame decodes exactly one frame - the window opens lazily.
    assert len(decoded) <= 50

    anchor_call, tracking_call = window_calls
    assert (anchor_call["start_s"], anchor_call["stop_s"]) == (0.0, 100.0)
    assert anchor_call["step_s"] == pytest.approx(max(1.0, 100.0 / 48.0))
    assert (tracking_call["start_s"], tracking_call["stop_s"]) == (0.0, 100.0)
    assert tracking_call["step_s"] == pytest.approx(1.0 / 15.0)
