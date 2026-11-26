"""CourtTrack: the single v2 cache of the continuous camera trajectory (Task 6).

One ``*_court_track_v2.npz`` file replaces the whole legacy chain of per-shot
calibration and drift caches: it stores the per-segment rig together with the
per-frame poses produced by :mod:`~tennis_analytics.court.trajectory`, and
answers every "where was the camera at time t" question from that one file.

The file format is deliberately boring — a JSON metadata string plus flat
float arrays, loaded with ``allow_pickle=False``. Rotations are stored as
Rodrigues vectors and interpolated on SO(3) (log/exp SLERP), never by blending
matrices or rotvecs linearly. A sample whose state is ``absent`` yields ``None``
rather than an extrapolated guess, which keeps the legacy contract that there
is no calibration outside a visible interval.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.court.calibration import Calibration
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
from tennis_analytics.video.shots import Shot

_CACHE_SUFFIX = "_court_track_v2.npz"
_STATE_NAMES = (POSE_LOCKED, POSE_COASTING, POSE_ABSENT)


@dataclass(frozen=True)
class TrackSegment:
    """One rig and the per-frame poses tracked under it."""

    rig: SegmentRig
    poses: tuple[FrameCameraPose, ...]


@dataclass(frozen=True)
class CourtTrack:
    """The continuous trajectory of one video: every rig, every frame."""

    video: str
    segments: tuple[TrackSegment, ...]

    # -- time lookups -------------------------------------------------------

    def _segment_at(self, t_s: float) -> TrackSegment | None:
        for segment in self.segments:
            if segment.rig.start_s <= t_s <= segment.rig.end_s:
                return segment
        return None

    def pose_at(self, t_s: float) -> tuple[SegmentRig, FrameCameraPose] | None:
        """The rig and interpolated pose at ``t_s``, or None when not visible.

        Rotations are interpolated on SO(3); the scalar quality fields blend
        linearly. A time outside every segment, or bracketed by (or exactly on)
        an ``absent`` sample, returns None instead of a guess.
        """
        segment = self._segment_at(t_s)
        if segment is None or not segment.poses:
            return None
        times = np.array([pose.t_s for pose in segment.poses], dtype=np.float64)
        index = int(np.searchsorted(times, t_s))
        if index < len(times) and abs(float(times[index]) - t_s) < 1e-9:
            pose = segment.poses[index]
            if pose.state == POSE_ABSENT:
                return None
            return segment.rig, pose
        if index == 0 or index >= len(times):
            return None
        left = segment.poses[index - 1]
        right = segment.poses[index]
        if left.state == POSE_ABSENT or right.state == POSE_ABSENT:
            return None
        span = float(times[index]) - float(times[index - 1])
        alpha = 0.0 if span <= 0.0 else float(np.clip((t_s - left.t_s) / span, 0.0, 1.0))
        rotvec = matrix_to_rodrigues(
            _interpolate_rotation(
                rodrigues_to_matrix(left.rotvec_rad), rodrigues_to_matrix(right.rotvec_rad), alpha
            )
        )
        rot_cov = None
        if left.rot_cov is not None and right.rot_cov is not None:
            rot_cov = (1.0 - alpha) * np.asarray(left.rot_cov) + alpha * np.asarray(right.rot_cov)
        pose = FrameCameraPose(
            t_s=float(t_s),
            segment_id=segment.rig.segment_id,
            rotvec_rad=tuple(float(value) for value in rotvec.reshape(3)),
            log_zoom=(1.0 - alpha) * left.log_zoom + alpha * right.log_zoom,
            state=left.state if alpha < 0.5 else right.state,
            support=(1.0 - alpha) * left.support + alpha * right.support,
            reproj_error_px=(1.0 - alpha) * left.reproj_error_px + alpha * right.reproj_error_px,
            inlier_lines=round((1.0 - alpha) * left.inlier_lines + alpha * right.inlier_lines),
            rot_cov=rot_cov,
        )
        return segment.rig, pose

    def calibration_at(self, t_s: float) -> Calibration | None:
        """The homography calibration at ``t_s``, or None when not visible."""
        found = self.pose_at(t_s)
        if found is None:
            return None
        rig, pose = found
        return pose_to_calibration(rig, pose)

    def visible_intervals(self) -> list[Shot]:
        """Contiguous LOCKED/COASTING runs as ``Shot`` intervals."""
        shots: list[Shot] = []
        for segment in self.segments:
            run_start: float | None = None
            run_end = 0.0
            supports: list[float] = []
            for pose in segment.poses:
                if pose.state == POSE_ABSENT:
                    if run_start is not None:
                        shots.append(_make_shot(run_start, run_end, supports))
                        run_start = None
                    continue
                if run_start is None:
                    run_start = pose.t_s
                    supports = []
                run_end = pose.t_s
                supports.append(pose.support)
            if run_start is not None:
                shots.append(_make_shot(run_start, run_end, supports))
        return shots

    def shot_at(self, t_s: float) -> Shot | None:
        """The visible interval containing ``t_s``, or None."""
        for shot in self.visible_intervals():
            if shot.start_s <= t_s <= shot.end_s:
                return shot
        return None


def _make_shot(start_s: float, end_s: float, supports: list[float]) -> Shot:
    stability = float(np.mean(supports)) if supports else 0.0
    return Shot(
        start_s=float(start_s),
        end_s=float(end_s),
        duration_s=float(end_s - start_s),
        stability_score=stability,
    )


def _interpolate_rotation(r_from: np.ndarray, r_to: np.ndarray, alpha: float) -> np.ndarray:
    """SLERP between two rotations: exp(alpha * log(R_to R_from^T)) R_from."""
    delta = np.asarray(r_to, dtype=float) @ np.asarray(r_from, dtype=float).T
    step = cv2.Rodrigues(delta)[0].reshape(3)
    return rodrigues_to_matrix(alpha * step) @ np.asarray(r_from, dtype=float)


# ---------------------------------------------------------------------------
# Cache path and (de)serialisation
# ---------------------------------------------------------------------------


def court_track_cache_path(video: Path, cache_dir: Path) -> Path:
    """The v2 cache file for ``video`` inside ``cache_dir``."""
    return Path(cache_dir) / f"{Path(video).stem}{_CACHE_SUFFIX}"


def save_court_track(track: CourtTrack, path: Path) -> None:
    """Write the whole track as one pickle-free ``.npz``."""
    poses = [pose for segment in track.segments for pose in segment.poses]
    count = len(poses)

    meta_segments = []
    offset = 0
    for segment in track.segments:
        meta_segments.append(
            {
                "segment_id": segment.rig.segment_id,
                "start_s": float(segment.rig.start_s),
                "end_s": float(segment.rig.end_s),
                "camera_pos_m": [float(v) for v in segment.rig.camera_pos_m],
                "base_focal_px": float(segment.rig.base_focal_px),
                "k1": float(segment.rig.k1),
                "image_shape": [int(v) for v in segment.rig.image_shape],
                "pose_start": offset,
                "pose_count": len(segment.poses),
            }
        )
        offset += len(segment.poses)

    meta = {"video": track.video, "segments": meta_segments}
    rot_cov = np.zeros((count, 3, 3), dtype=np.float32)
    has_cov = np.zeros(count, dtype=bool)
    for index, pose in enumerate(poses):
        if pose.rot_cov is not None:
            rot_cov[index] = np.asarray(pose.rot_cov, dtype=np.float32)
            has_cov[index] = True

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        meta=json.dumps(meta),
        pose_times=np.array([pose.t_s for pose in poses], dtype=np.float64),
        pose_rotvec=np.array(
            [pose.rotvec_rad for pose in poses], dtype=np.float64
        ).reshape(-1, 3),
        pose_states=np.array([_STATE_NAMES.index(pose.state) for pose in poses], dtype=np.uint8),
        pose_support=np.array([pose.support for pose in poses], dtype=np.float32),
        pose_log_zoom=np.array([pose.log_zoom for pose in poses], dtype=np.float32),
        pose_reproj=np.array([pose.reproj_error_px for pose in poses], dtype=np.float32),
        pose_inliers=np.array([pose.inlier_lines for pose in poses], dtype=np.int32),
        pose_rot_cov=rot_cov,
        pose_has_cov=has_cov,
    )


def load_court_track(path: Path) -> CourtTrack:
    """Read back a file written by :func:`save_court_track`."""
    with np.load(Path(path), allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        times = data["pose_times"]
        rotvec = data["pose_rotvec"]
        states = data["pose_states"]
        support = data["pose_support"]
        log_zoom = data["pose_log_zoom"]
        reproj = data["pose_reproj"]
        inliers = data["pose_inliers"]
        rot_cov = data["pose_rot_cov"]
        has_cov = data["pose_has_cov"]

    segments = []
    for entry in meta["segments"]:
        start = int(entry["pose_start"])
        stop = start + int(entry["pose_count"])
        poses = tuple(
            FrameCameraPose(
                t_s=float(times[i]),
                segment_id=int(entry["segment_id"]),
                rotvec_rad=tuple(float(v) for v in rotvec[i]),
                log_zoom=float(log_zoom[i]),
                state=_STATE_NAMES[int(states[i])],
                support=float(support[i]),
                reproj_error_px=float(reproj[i]),
                inlier_lines=int(inliers[i]),
                rot_cov=rot_cov[i].copy() if bool(has_cov[i]) else None,
            )
            for i in range(start, stop)
        )
        rig = SegmentRig(
            segment_id=int(entry["segment_id"]),
            start_s=float(entry["start_s"]),
            end_s=float(entry["end_s"]),
            camera_pos_m=tuple(float(v) for v in entry["camera_pos_m"]),
            base_focal_px=float(entry["base_focal_px"]),
            k1=float(entry["k1"]),
            image_shape=tuple(int(v) for v in entry["image_shape"]),
        )
        segments.append(TrackSegment(rig=rig, poses=poses))
    return CourtTrack(video=str(meta["video"]), segments=tuple(segments))
