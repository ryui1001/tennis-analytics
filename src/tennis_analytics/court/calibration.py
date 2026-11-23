"""Calibration result, confidence classification and the on-disk format."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.court.geometry import COURT_CORNERS_M
from tennis_analytics.court.homography import court_to_image
from tennis_analytics.court.lines import (
    cluster_collinear,
    court_line_mask,
    detect_segments,
    line_angle_from_horizontal,
)
from tennis_analytics.court.solve import HORIZONTAL_TOL_DEG, FitResult, Keypoint, fit_court
from tennis_analytics.io.video import frame_at
from tennis_analytics.video.shots import Shot

CONFIDENCE_HIGH = "high"
CONFIDENCE_LOW = "low"
CONFIDENCE_FAILED = "failed"
MAX_REPROJ_ERROR_PX = 20.0
MIN_INLIER_LINES = 4
MIN_COURT_COVERAGE = 0.10
MIN_SUPPORT = 0.4
MIN_SUPPORT_FOR_HIGH = 0.7
# Lines are required to be this fraction of the frame width, so that the
# threshold means the same thing at 1080p and at 4K, as the acceptance criteria
# are written in 1080p terms.
MIN_SEGMENT_LENGTH_FRACTION = 0.06
CLUSTER_ANGLE_TOL_DEG = 3.0
CLUSTER_OFFSET_TOL_PX = 10.0
# A pooled line is kept only if the frames that saw the court show white near
# it this often. A player or a shadow never stands still long enough to reach
# the share, while every real line survives every frame. The vote is cast on
# dilated masks because a thin 4K line lands on a slightly different pixel row
# in each frame (compression noise, frame-adaptive thresholding), and exact
# pixel agreement erases such a line although it is visible everywhere.
POOL_WHITE_CONSENSUS = 0.35
POOL_VOTE_TOLERANCE_PX = 3.0
# Of the pixels the frames agree on, only the ridge of the vote survives: the
# rows whose share is within this of the strongest row nearby. A line whose
# per-frame position wobbles across the whole vote tolerance would otherwise
# pool into a multi-row band, which line clustering shreds into short weak
# fragments - and a fragmented true line loses to phantom lines drawn through
# static fence and net bands.
POOL_RIDGE_TOLERANCE = 0.1


@dataclass(frozen=True, eq=False)
class Calibration:
    """A court homography together with the evidence for trusting it.

    ``support`` is the fraction of samples on court markings the fit was *not*
    computed from that land within a few pixels of a detected white line.
    ``H`` maps court metres to ideal (undistorted) pixels; ``k1`` is the radial
    distortion that carries them onto the real image, whose size ``image_shape``
    gives the distortion centre for. ``keypoints`` are the 14 court
    intersections projected through ``(H, k1)``, each with its visibility.
    """

    H: np.ndarray
    reproj_error_px: float
    inlier_lines: int
    support: float
    court_coverage: float
    confidence: str
    source_frames: list[int]
    k1: float = 0.0
    image_shape: tuple[int, int] = (1080, 1920)
    keypoints: tuple[Keypoint, ...] = ()

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Calibration):
            return NotImplemented
        return (
            np.array_equal(self.H, other.H)
            and self.reproj_error_px == other.reproj_error_px
            and self.inlier_lines == other.inlier_lines
            and self.support == other.support
            and self.court_coverage == other.court_coverage
            and self.confidence == other.confidence
            and list(self.source_frames) == list(other.source_frames)
            and self.k1 == other.k1
            and tuple(self.image_shape) == tuple(other.image_shape)
            and tuple(self.keypoints) == tuple(other.keypoints)
        )


def classify_confidence(
    *,
    reproj_error_px: float,
    inlier_lines: int,
    coverage: float,
    support: float,
) -> str:
    """Map the measurements to ``high``, ``low`` or ``failed``.

    ``support`` decides between ``failed`` and ``low``. Four detected lines can
    always be fitted exactly by some homography, so a fit that the unwatched
    markings contradict is no calibration at all, however few pixels it claims.
    """
    if inlier_lines < MIN_INLIER_LINES or support < MIN_SUPPORT:
        return CONFIDENCE_FAILED
    if (
        reproj_error_px > MAX_REPROJ_ERROR_PX
        or coverage < MIN_COURT_COVERAGE
        or support < MIN_SUPPORT_FOR_HIGH
    ):
        return CONFIDENCE_LOW
    return CONFIDENCE_HIGH


def court_coverage(H: np.ndarray, image_shape: tuple[int, int], *, k1: float = 0.0) -> float:
    """Return the fraction of the image covered by the projected court."""
    height, width = image_shape
    court = court_to_image(H, COURT_CORNERS_M, k1=k1, image_shape=image_shape).astype(np.float32)
    image = np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]], dtype=np.float32
    )
    area, _ = cv2.intersectConvexConvex(court, image)
    return float(area / (width * height))


def _keypoint_to_json(keypoint: Keypoint) -> dict:
    return {
        "name": keypoint.name,
        "court_xy_m": list(keypoint.court_xy_m),
        "image_xy_px": list(keypoint.image_xy_px),
        "status": keypoint.status,
    }


def _keypoint_from_json(payload: dict) -> Keypoint:
    court_xy = [float(value) for value in payload["court_xy_m"]]
    image_xy = [float(value) for value in payload["image_xy_px"]]
    return Keypoint(
        str(payload["name"]),
        (court_xy[0], court_xy[1]),
        (image_xy[0], image_xy[1]),
        str(payload["status"]),
    )


def save_calibration(cal: Calibration, path: Path, *, video: str) -> None:
    """Write the calibration in the format documented in ``docs/architecture.md``."""
    payload = {
        "video": video,
        "H": cal.H.tolist(),
        "reproj_error_px": cal.reproj_error_px,
        "inlier_lines": cal.inlier_lines,
        "support": cal.support,
        "court_coverage": cal.court_coverage,
        "confidence": cal.confidence,
        "source_frames": list(cal.source_frames),
        "k1": cal.k1,
        "image_shape": list(cal.image_shape),
        "keypoints": [_keypoint_to_json(keypoint) for keypoint in cal.keypoints],
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")


def load_calibration(path: Path) -> Calibration:
    """Read a calibration file, rejecting a homography that is not 3x3.

    Files written before ``support``, ``k1``, ``image_shape`` and ``keypoints``
    existed stay readable: those fields fall back to their dataclass defaults,
    and a support of zero keeps such a file out of any decision the field
    gates.
    """
    payload = json.loads(Path(path).read_text())
    H = np.asarray(payload["H"], dtype=float)
    if H.shape != (3, 3):
        raise ValueError(f"homography must be 3x3, got {H.shape}")
    image_shape = tuple(int(value) for value in payload.get("image_shape", (1080, 1920)))
    return Calibration(
        H=H,
        reproj_error_px=float(payload["reproj_error_px"]),
        inlier_lines=int(payload["inlier_lines"]),
        support=float(payload.get("support", 0.0)),
        court_coverage=float(payload["court_coverage"]),
        confidence=str(payload["confidence"]),
        source_frames=[int(frame) for frame in payload["source_frames"]],
        k1=float(payload.get("k1", 0.0)),
        image_shape=image_shape,
        keypoints=tuple(
            _keypoint_from_json(keypoint) for keypoint in payload.get("keypoints", ())
        ),
    )


def _failed_calibration(source_frames: list[int], image_shape: tuple[int, int]) -> Calibration:
    return Calibration(
        np.eye(3),
        0.0,
        0,
        0.0,
        0.0,
        CONFIDENCE_FAILED,
        source_frames,
        image_shape=image_shape,
    )


def _calibration_from_fit(
    result: FitResult,
    image_shape: tuple[int, int],
    source_frames: list[int],
) -> Calibration:
    coverage = court_coverage(result.H, image_shape, k1=result.k1)
    confidence = classify_confidence(
        reproj_error_px=result.reproj_error_px,
        inlier_lines=result.inlier_lines,
        coverage=coverage,
        support=result.support,
    )
    return Calibration(
        H=result.H,
        reproj_error_px=result.reproj_error_px,
        inlier_lines=result.inlier_lines,
        support=result.support,
        court_coverage=coverage,
        confidence=confidence,
        source_frames=source_frames,
        k1=result.k1,
        image_shape=image_shape,
        keypoints=result.keypoints,
    )


def _fit_mask(mask: np.ndarray, min_length_px: float) -> FitResult | None:
    segments = detect_segments(mask, min_length_px=min_length_px)
    if not segments:
        return None
    lines = cluster_collinear(
        segments,
        angle_tol_deg=CLUSTER_ANGLE_TOL_DEG,
        offset_tol_px=CLUSTER_OFFSET_TOL_PX,
    )
    return fit_court(lines, mask)


def calibrate(
    frame: np.ndarray, *, source_frame: int = 0, mask: np.ndarray | None = None
) -> Calibration:
    """Estimate the court homography for one frame.

    Every early exit returns ``confidence="failed"`` with an identity matrix and
    zeroed measurements, so a caller can never mistake a failure for a usable
    transform. A caller that already computed ``court_line_mask`` may pass it
    in as ``mask`` to avoid doing that work twice.
    """
    image_shape = (int(frame.shape[0]), int(frame.shape[1]))
    failed = _failed_calibration([source_frame], image_shape)

    if mask is None:
        mask = court_line_mask(frame)
    if not mask.any():
        return failed
    min_length_px = max(40.0, MIN_SEGMENT_LENGTH_FRACTION * frame.shape[1])
    result = _fit_mask(mask, min_length_px)
    if result is None:
        return failed

    return _calibration_from_fit(result, image_shape, [source_frame])


def temporal_consensus_mask(masks: Sequence[np.ndarray]) -> np.ndarray | None:
    """Pool per-frame white-line masks so that only paint survives.

    A line counts as seen when at least ``POOL_WHITE_CONSENSUS`` of the
    frames put white within ``POOL_VOTE_TOLERANCE_PX`` of it: a thin 4K line
    lands on a slightly different pixel row in each frame, and exact
    agreement would erase lines every frame sees. The vote is cast on dilated
    masks, but the result keeps only pixels some frame really saw as white,
    and only where the vote is at its local strongest (``POOL_RIDGE_TOLERANCE``
    below the strongest row nearby), so an agreed line collapses onto the
    frames' median row instead of pooling into a band. Players and shadows
    move and never reach the share. ``None`` when no frame saw any white line.
    """
    valid_masks = [mask for mask in masks if mask.any()]
    if not valid_masks:
        return None
    scale = max(1.0, valid_masks[0].shape[1] / 1920.0)
    radius = max(1, round(POOL_VOTE_TOLERANCE_PX * scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    votes = np.mean([cv2.dilate(mask > 0, kernel) for mask in valid_masks], axis=0)
    agreed = votes >= POOL_WHITE_CONSENSUS
    row_max = cv2.dilate(votes, np.ones((2 * radius + 1, 1), np.float32))
    ridge = votes >= row_max - POOL_RIDGE_TOLERANCE
    seen = np.any([mask > 0 for mask in valid_masks], axis=0)
    pooled = seen & agreed & ridge
    return np.where(pooled, 255, 0).astype(np.uint8)


def _may_hold_court(mask: np.ndarray, min_length_px: float) -> bool:
    """True when a frame's own mask carries line families a court could explain.

    ``mask.any()`` would credit crowd rows and replay banners as detections;
    requiring two horizontal and two slanted line clusters is the cheapest
    structure a court homography needs, so a frame joins the pooling
    majority only when it plausibly sees the court at all.
    """
    segments = detect_segments(mask, min_length_px=min_length_px)
    if not segments:
        return False
    lines = cluster_collinear(
        segments,
        angle_tol_deg=CLUSTER_ANGLE_TOL_DEG,
        offset_tol_px=CLUSTER_OFFSET_TOL_PX,
    )
    horizontals = sum(1 for line in lines if line_angle_from_horizontal(line) <= HORIZONTAL_TOL_DEG)
    slanted = len(lines) - horizontals
    return horizontals >= 2 and slanted >= 2


def calibrate_video(
    frames: Sequence[np.ndarray],
    *,
    source_frames: Sequence[int] | None = None,
    masks: Sequence[np.ndarray] | None = None,
) -> Calibration:
    """Estimate one calibration from several frames of the same fixed camera.

    Each frame's white-line mask is pooled with a temporal consensus (see
    ``temporal_consensus_mask``): lines the frames agree on within a pixel
    tolerance survive, moving players and shadows do not, and the fit is
    computed once for the whole video instead of drifting frame by frame.
    """
    if source_frames is None:
        src_ids = list(range(len(frames)))
    else:
        src_ids = [int(frame) for frame in source_frames]
    if masks is not None and len(masks) != len(frames):
        raise ValueError("masks must hold one mask per frame")
    if not frames:
        return _failed_calibration(src_ids, (1080, 1920))

    frame_masks = list(masks) if masks is not None else [court_line_mask(frame) for frame in frames]
    first_frame = frames[0]
    if first_frame is None:
        # The evaluation script keeps only masks and calibrations; a supplied
        # mask carries the same image shape as the frame it came from.
        image_shape = tuple(frame_masks[0].shape[:2]) if frame_masks else (1080, 1920)
    else:
        image_shape = (int(first_frame.shape[0]), int(first_frame.shape[1]))
    failed = _failed_calibration(src_ids, image_shape)

    min_length_px = max(40.0, MIN_SEGMENT_LENGTH_FRACTION * image_shape[1])
    if sum(1 for mask in frame_masks if _may_hold_court(mask, min_length_px)) * 2 < len(frames):
        return failed

    pooled_cal: Calibration | None = None
    pooled_mask = temporal_consensus_mask(frame_masks)
    if pooled_mask is not None:
        result = _fit_mask(pooled_mask, min_length_px)
        if result is not None:
            pooled_cal = _calibration_from_fit(result, image_shape, src_ids)
            if pooled_cal.confidence == CONFIDENCE_HIGH:
                return pooled_cal

    # When temporal consensus fails or yields low confidence (e.g. due to camera drift
    # during a long handheld shot), fall back to individual frame masks, starting from the midpoint.
    mid_idx = len(frame_masks) // 2
    order = sorted(range(len(frame_masks)), key=lambda i: abs(i - mid_idx))
    best_candidate: Calibration | None = None
    for i in order:
        mask = frame_masks[i]
        if not mask.any():
            continue
        res = _fit_mask(mask, min_length_px)
        if res is not None:
            cand = _calibration_from_fit(res, image_shape, [src_ids[i]])
            if cand.confidence == CONFIDENCE_HIGH:
                return cand
            if best_candidate is None or cand.inlier_lines > best_candidate.inlier_lines:
                best_candidate = cand

    if pooled_cal is not None:
        return pooled_cal
    if best_candidate is not None:
        return best_candidate
    return failed


def calibrate_shot(
    video_path: Path, shot: Shot, *, num_samples: int = 10
) -> Calibration:
    """Estimate one calibration for a whole static shot of the video.

    ``num_samples`` frames are read at equidistant timestamps across
    ``[shot.start_s, shot.end_s]`` and their white-line masks pooled through
    ``temporal_consensus_mask`` inside ``calibrate_video``: a player running
    across the court covers any given line pixel in only one or two of the
    samples and never reaches the consensus share, while every painted line
    survives all of them, so the interval is calibrated as though it had been
    played to an empty court. Fitting once for the shot also gives the
    interval a single representative ``H`` instead of a dozen drifting ones.

    An unreadable video, an interval that holds no time and a sample past
    the end of the file all return ``confidence="failed"`` instead of
    raising: the caller walks a list of shots and must be able to skip one
    it cannot read instead of guarding every iteration.
    """
    if num_samples < 1 or shot.end_s <= shot.start_s:
        return _failed_calibration([], (1080, 1920))

    try:
        # Only the masks outlive the loop: a 4K frame is tens of megabytes,
        # and ``calibrate_video`` reads the image shape off a supplied mask.
        masks = [
            court_line_mask(frame_at(video_path, float(timestamp)))
            for timestamp in np.linspace(shot.start_s, shot.end_s, num_samples)
        ]
    except (OSError, ValueError, cv2.error):
        return _failed_calibration([], (1080, 1920))

    return calibrate_video([None] * len(masks), masks=masks)
