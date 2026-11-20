"""Shot-level calibration: equidistant sampling and player-free pooling."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from tennis_analytics.court import calibration
from tennis_analytics.court.calibration import calibrate_shot
from tennis_analytics.court.geometry import court_markings
from tennis_analytics.court.homography import court_to_image, quadrilateral_homography
from tennis_analytics.court.lines import court_line_mask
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
