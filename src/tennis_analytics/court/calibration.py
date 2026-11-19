"""Calibration result, confidence classification and the on-disk format."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from tennis_analytics.court.geometry import HALF_LENGTH_M, HALF_WIDTH_M
from tennis_analytics.court.homography import court_to_image
from tennis_analytics.court.lines import cluster_collinear, court_line_mask, detect_segments
from tennis_analytics.court.solve import fit_court

CONFIDENCE_LEVELS = ("high", "low", "failed")
MAX_REPROJ_ERROR_PX = 20.0
MIN_INLIER_LINES = 4
MIN_COURT_COVERAGE = 0.4
MIN_SUPPORT = 0.4
MIN_SUPPORT_FOR_HIGH = 0.7
# Lines are required to be this fraction of the frame width, so that the
# threshold means the same thing at 1080p and at 4K, as the acceptance criteria
# are written in 1080p terms.
MIN_SEGMENT_LENGTH_FRACTION = 0.06
CLUSTER_ANGLE_TOL_DEG = 3.0
CLUSTER_OFFSET_TOL_PX = 10.0

_COURT_CORNERS = np.array(
    [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ],
    dtype=float,
)


@dataclass(frozen=True, eq=False)
class Calibration:
    """A court homography together with the evidence for trusting it.

    ``support`` is the fraction of samples on court markings the fit was *not*
    computed from that land within a few pixels of a detected white line.
    """

    H: np.ndarray
    reproj_error_px: float
    inlier_lines: int
    support: float
    court_coverage: float
    confidence: str
    source_frames: list[int]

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
        return "failed"
    if (
        reproj_error_px > MAX_REPROJ_ERROR_PX
        or coverage < MIN_COURT_COVERAGE
        or support < MIN_SUPPORT_FOR_HIGH
    ):
        return "low"
    return "high"


def court_coverage(H: np.ndarray, image_shape: tuple[int, int]) -> float:
    """Return the fraction of the image covered by the projected court."""
    height, width = image_shape
    court = court_to_image(H, _COURT_CORNERS).astype(np.float32)
    image = np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]], dtype=np.float32
    )
    area, _ = cv2.intersectConvexConvex(court, image)
    return float(area / (width * height))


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
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")


def load_calibration(path: Path) -> Calibration:
    """Read a calibration file, rejecting a homography that is not 3x3."""
    payload = json.loads(Path(path).read_text())
    H = np.asarray(payload["H"], dtype=float)
    if H.shape != (3, 3):
        raise ValueError(f"homography must be 3x3, got {H.shape}")
    return Calibration(
        H=H,
        reproj_error_px=float(payload["reproj_error_px"]),
        inlier_lines=int(payload["inlier_lines"]),
        support=float(payload["support"]),
        court_coverage=float(payload["court_coverage"]),
        confidence=str(payload["confidence"]),
        source_frames=[int(frame) for frame in payload["source_frames"]],
    )


def calibrate(frame: np.ndarray, *, source_frame: int = 0) -> Calibration:
    """Estimate the court homography for one frame.

    Every early exit returns ``confidence="failed"`` with an identity matrix and
    zeroed measurements, so a caller can never mistake a failure for a usable
    transform.
    """
    failed = Calibration(np.eye(3), 0.0, 0, 0.0, 0.0, "failed", [source_frame])

    mask = court_line_mask(frame)
    if not mask.any():
        return failed
    min_length_px = max(40.0, MIN_SEGMENT_LENGTH_FRACTION * frame.shape[1])
    segments = detect_segments(mask, min_length_px=min_length_px)
    if not segments:
        return failed
    lines = cluster_collinear(
        segments,
        angle_tol_deg=CLUSTER_ANGLE_TOL_DEG,
        offset_tol_px=CLUSTER_OFFSET_TOL_PX,
    )
    result = fit_court(lines, mask)
    if result is None:
        return failed

    coverage = court_coverage(result.H, frame.shape[:2])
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
        source_frames=[source_frame],
    )
