"""Bind a frame time to its static shot and that shot's court calibration.

Both lookups are cached under a caller-chosen directory so annotating ten
frames of a video scans and calibrates each shot once, not ten times.

On top of the per-shot representative matrix, a drift track (see
:mod:`tennis_analytics.video.drift`) lets a caller ask for the calibration
*at a time*: the track is interpolated to that instant and composed onto the
shot's ``H``, so a hand-shaken interval projects through the camera pose its
pixels were shot with instead of the interval's average.

Since S1 v2 a continuous :class:`~tennis_analytics.court.track_io.CourtTrack`
can answer the same questions from one ``*_court_track_v2.npz`` file. When
such a file exists under ``cache_dir`` every time lookup prefers it; the
legacy shot scan / pooled calibration / drift chain stays as the fallback
for videos that have not been tracked yet.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import TypeVar, cast

import cv2
import numpy as np

from tennis_analytics.court.bundle import discover_rig_segments, refine_segment_rig
from tennis_analytics.court.calibration import (
    Calibration,
    calibrate_shot,
    load_calibration,
    save_calibration,
)
from tennis_analytics.court.evaluation import per_marking_median_distance_px
from tennis_analytics.court.initializers import build_initializer
from tennis_analytics.court.lines import court_line_mask
from tennis_analytics.court.rig import FrameCameraPose
from tennis_analytics.court.solve import Keypoint
from tennis_analytics.court.track_io import (
    CourtTrack,
    TrackSegment,
    court_track_cache_path,
    load_court_track,
    save_court_track,
)
from tennis_analytics.court.trajectory import track_segment_rotations_streaming
from tennis_analytics.io.video import frame_at, iter_frames_window
from tennis_analytics.video.drift import DriftSample, measure_drift_track
from tennis_analytics.video.shots import Shot, detect_static_shots

MAX_GAP_S = 2.0
"""Longest run of untrusted grid points an interpolation may bridge.

A longer gap means the camera went somewhere the track never measured;
falling back to the uncorrected shot matrix states that honestly instead
of extrapolating a pose.
"""

_T = TypeVar("_T")

_CacheKey = tuple[Path, int, int]
"""A file's content identity: resolved path, mtime_ns and size."""

_file_cache: dict[_CacheKey, object] = {}
"""Parsed cache artifacts, re-read from disk only when a file's version
changes. Writers below invalidate (or refresh) their own path, so even a
same-size rewrite within one clock tick cannot serve a stale entry."""


def _file_version(path: Path) -> _CacheKey | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (Path(path).resolve(), stat.st_mtime_ns, stat.st_size)


def _invalidate(path: Path) -> None:
    resolved = Path(path).resolve()
    for key in [key for key in _file_cache if key[0] == resolved]:
        del _file_cache[key]


def _cached_value(path: Path, parse: Callable[[Path], _T]) -> _T | None:
    """Parse ``path`` at most once per file version; ``None`` when unreadable."""
    version = _file_version(path)
    if version is None:
        return None
    try:
        return cast(_T, _file_cache[version])
    except KeyError:
        pass
    value = parse(path)
    _file_cache[version] = value
    return value


_trusted_cache: dict[int, tuple[np.ndarray, np.ndarray, object]] = {}
"""Sorted trusted (times, matrices) keyed by ``id(samples)`` for ``drift_at``.

Each entry keeps its samples object alive, so a cached id can never be
reused by a different sequence underneath the entry.
"""

_TRUSTED_CACHE_MAX = 32


def _sorted_trusted(
    samples: Sequence[DriftSample],
) -> tuple[np.ndarray, np.ndarray]:
    trusted = sorted((sample for sample in samples if sample.ok), key=lambda s: s.t_s)
    times = np.array([sample.t_s for sample in trusted], dtype=float)
    if trusted:
        matrices = np.stack([np.asarray(sample.matrix, dtype=float) for sample in trusted])
    else:
        matrices = np.empty((0, 3, 3))
    return times, matrices


def _register_trusted(samples: object, times: np.ndarray, matrices: np.ndarray) -> None:
    if len(_trusted_cache) >= _TRUSTED_CACHE_MAX:
        _trusted_cache.clear()
    _trusted_cache[id(samples)] = (times, matrices, samples)


def _trusted_arrays(samples: Sequence[DriftSample]) -> tuple[np.ndarray, np.ndarray]:
    entry = _trusted_cache.get(id(samples))
    if entry is not None and entry[2] is samples:
        return entry[0], entry[1]
    times, matrices = _sorted_trusted(samples)
    _register_trusted(samples, times, matrices)
    return times, matrices


def shot_at(
    video: Path,
    t_s: float,
    *,
    step_s: float = 0.5,
    cache_dir: Path | None = None,
) -> Shot | None:
    """Return the static shot containing ``t_s``, or ``None`` when no shot does.

    The default step matches ``detect_static_shots``: at 1 s the moving
    players of ``sample2`` push single intervals above the motion threshold
    and whole shots vanish, so 0.5 s is the only step that reproduces the
    shots S1 recorded.

    With ``cache_dir`` the scan result is stored as JSON and re-read on later
    calls for the same video and scan step. When a v2 court track exists for
    the video it answers instead: its visible intervals are the shots.
    """
    video = Path(video)
    if cache_dir is not None:
        track = _cached_court_track(video, cache_dir)
        if track is not None:
            return track.shot_at(t_s)
    shots = scan_shots(video, step_s, cache_dir)
    for shot in shots:
        if shot.start_s <= t_s <= shot.end_s:
            return shot
    return None


def _shot_cache_stem(video: Path, shot: Shot) -> str:
    """Base file name every cache artifact of one shot shares."""
    return f"{Path(video).stem}_shot_{shot.start_s:.1f}_{shot.end_s:.1f}"


def shot_calibration_path(video: Path, shot: Shot, cache_dir: Path) -> Path:
    """The cache file a shot's pooled calibration lives in."""
    return Path(cache_dir) / f"{_shot_cache_stem(video, shot)}.json"


def cached_shot_calibration(
    video: Path, shot: Shot, cache_dir: Path, *, num_samples: int = 10
) -> Calibration:
    """Return the shot's calibration, computing it only if the cache is empty.

    The cached file is written through ``save_calibration``, so a rerun reads
    exactly what the first run decided, confidence included.
    """
    video = Path(video)
    cache_dir = Path(cache_dir)
    path = shot_calibration_path(video, shot, cache_dir)
    if path.is_file():
        cached = _cached_value(path, load_calibration)
        if cached is not None:
            return cached
    cal = calibrate_shot(video, shot, num_samples=num_samples)
    cache_dir.mkdir(parents=True, exist_ok=True)
    save_calibration(cal, path, video=video.name)
    _invalidate(path)
    version = _file_version(path)
    if version is not None:
        _file_cache[version] = cal
    return cal


def save_drift_track(
    samples: Sequence[DriftSample],
    path: Path,
    *,
    video: str,
    anchor_t: float,
    step_s: float,
) -> None:
    """Write a drift track, untrusted points included (carrying identity)."""
    payload = {
        "video": video,
        "anchor_t": anchor_t,
        "step_s": step_s,
        "samples": [
            {
                "t": sample.t_s,
                "ok": bool(sample.ok),
                "matrix": np.asarray(sample.matrix, dtype=float).tolist(),
            }
            for sample in samples
        ],
    }
    Path(path).write_text(json.dumps(payload, indent=2) + "\n")
    _invalidate(path)


def load_drift_track(path: Path) -> list[DriftSample]:
    """Read a drift track written by ``save_drift_track``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        DriftSample(
            t_s=float(sample["t"]),
            matrix=np.asarray(sample["matrix"], dtype=float),
            ok=bool(sample["ok"]),
        )
        for sample in payload["samples"]
    ]


def shot_drift_path(video: Path, shot: Shot, cache_dir: Path) -> Path:
    """The cache file a shot's drift track lives in."""
    name = f"{_shot_cache_stem(video, shot)}_drift.json"
    return Path(cache_dir) / name


def drift_track_metadata(path: Path) -> dict:
    """The ``video``/``anchor_t``/``step_s`` a saved track was measured with."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "video": str(payload["video"]),
        "anchor_t": float(payload["anchor_t"]),
        "step_s": float(payload["step_s"]),
    }


def _parse_drift_entry(
    path: Path,
) -> tuple[float, tuple[DriftSample, ...], np.ndarray, np.ndarray]:
    """One JSON parse yielding ``(step_s, samples, trusted times, trusted matrices)``.

    ``drift_track_metadata`` and ``load_drift_track`` used to parse the same
    (multi-megabyte) file twice per frame; this parses it once and keeps the
    sorted trusted arrays ``drift_at`` needs ready.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    step_s = float(payload["step_s"])
    samples = tuple(
        DriftSample(
            t_s=float(sample["t"]),
            matrix=np.asarray(sample["matrix"], dtype=float),
            ok=bool(sample["ok"]),
        )
        for sample in payload["samples"]
    )
    times, matrices = _sorted_trusted(samples)
    return step_s, samples, times, matrices


def cached_shot_drift(
    video: Path,
    shot: Shot,
    cache_dir: Path,
    *,
    cal: Calibration | None = None,
    anchor_t: float | None = None,
    step_s: float = 0.3,
) -> list[DriftSample]:
    """Return the shot's drift track, measuring it only if the cache is empty.

    The track is one decode-and-estimate pass over the whole shot, so it is
    worth the file: every later frame of the shot asks only for an
    interpolation. A cached track answers for its own anchor and grid step -
    re-probing or re-measuring per call would defeat the cache - unless the
    requested ``step_s`` differs, which needs a different pass and is done.
    On a miss the anchor is ``anchor_t`` when given, else the frame best
    matching ``cal`` (``pick_drift_anchor``), else the midpoint.

    A cached file is parsed once per version: the returned list is fresh
    per call, but its samples and the trusted interpolation arrays are the
    cached ones, so a frame lookup touches neither disk nor JSON.
    """
    video = Path(video)
    cache_dir = Path(cache_dir)
    path = shot_drift_path(video, shot, cache_dir)
    if path.is_file():
        cached = _cached_value(path, _parse_drift_entry)
        if cached is not None:
            cached_step, samples, times, matrices = cached
            if cached_step == step_s:
                result = list(samples)
                _register_trusted(result, times, matrices)
                return result
    if anchor_t is None:
        anchor_time = (
            pick_drift_anchor(video, shot, cal) if cal is not None
            else (shot.start_s + shot.end_s) / 2.0
        )
    else:
        anchor_time = anchor_t
    samples = measure_drift_track(video, shot, anchor_t=anchor_time, step_s=step_s)
    cache_dir.mkdir(parents=True, exist_ok=True)
    save_drift_track(samples, path, video=video.name, anchor_t=anchor_time, step_s=step_s)
    version = _file_version(path)
    if version is not None:
        times, matrices = _sorted_trusted(samples)
        _file_cache[version] = (step_s, tuple(samples), times, matrices)
    return samples


def pick_drift_anchor(
    video: Path, shot: Shot, cal: Calibration, *, probes: int = 8
) -> float:
    """Choose the grid-free anchor whose lines best match ``cal``.

    Drift correction is exact relative to its anchor: whatever offset the
    anchor frame itself carries against the pooled calibration becomes a
    constant every corrected frame inherits. The midpoint is therefore not
    the safe default it looks like - a frame the camera happened to sit
    still in is. So ``probes`` timestamps across the shot are decoded,
    their white-line distances measured against ``cal``, and the best is
    the anchor. When nothing can be measured the midpoint answers - the
    old behaviour, never a guess of a better one.
    """
    midpoint = (shot.start_s + shot.end_s) / 2.0
    if probes < 2:
        return midpoint
    # Stay a tenth of the duration inside both ends: a frame at the very
    # edge of a shot can already belong to the neighbouring camera move,
    # and an anchor so far from the middle halves would strand the other
    # end's grid points beyond the displacement cap.
    inset = 0.1 * (shot.end_s - shot.start_s)
    lo, hi = shot.start_s + inset, shot.end_s - inset
    if lo >= hi:
        return midpoint
    best_t: float | None = None
    best_error = float("inf")
    for timestamp in np.linspace(lo, hi, probes):
        try:
            mask = court_line_mask(frame_at(Path(video), float(timestamp)))
        except (OSError, ValueError, cv2.error):
            continue
        if not mask.any():
            continue
        errors = per_marking_median_distance_px(cal, mask)
        if not errors:
            continue
        error = max(errors.values())
        if error < best_error:
            best_error = error
            best_t = float(timestamp)
    return midpoint if best_t is None else best_t


def calibration_for_time(
    video: Path,
    t_s: float,
    *,
    cache_dir: Path,
    use_drift: bool = True,
    scan_step_s: float = 0.5,
    step_s: float = 0.3,
) -> Calibration | None:
    """Return the calibration valid at ``t_s``, with the drift mode chosen.

    ``use_drift`` decides whether the shot's representative matrix passes
    through the drift track: ``True`` composes the interpolated drift onto
    it, ``False`` answers with the representative matrix itself. ``None``
    when ``t_s`` lies in no static shot - the same explicit failure as
    :func:`shot_at`, never a calibration borrowed from a neighbouring
    shot. Everything else is cache-backed: the shot scan, the pooled
    calibration and (for the corrected mode) the drift track are each
    computed at most once.

    When a v2 court track exists for the video under ``cache_dir`` it answers
    directly - its per-frame poses already carry the drift - and the legacy
    chain below never runs.
    """
    video = Path(video)
    track = _cached_court_track(video, cache_dir)
    if track is not None:
        return track.calibration_at(t_s)
    shot = shot_at(video, t_s, step_s=scan_step_s, cache_dir=cache_dir)
    if shot is None:
        return None
    cal = cached_shot_calibration(video, shot, cache_dir)
    if not use_drift:
        return cal
    track = cached_shot_drift(video, shot, cache_dir, cal=cal, step_s=step_s)
    return corrected_calibration(cal, track, t_s)


def calibration_at(
    video: Path,
    t_s: float,
    *,
    cache_dir: Path,
    scan_step_s: float = 0.5,
    step_s: float = 0.3,
) -> Calibration | None:
    """Return the calibration valid at ``t_s``, drift correction included.

    A thin wrapper over :func:`calibration_for_time` kept for the callers
    that always want the corrected matrix.
    """
    return calibration_for_time(
        video, t_s, cache_dir=cache_dir, scan_step_s=scan_step_s, step_s=step_s
    )


def _cached_court_track(video: Path, cache_dir: Path) -> CourtTrack | None:
    """The v2 track for ``video``, parsed once per file version, None if absent."""
    path = court_track_cache_path(video, cache_dir)
    version = _file_version(path)
    if version is None:
        return None
    cached = _file_cache.get(version)
    if isinstance(cached, CourtTrack):
        return cached
    track = load_court_track(path)
    _file_cache[version] = track
    return track


def ensure_court_track(
    video: Path,
    cache_dir: Path,
    *,
    target_hz: float = 15.0,
    initializer_mode: str = "auto",
    allow_zoom: bool = False,
    force: bool = False,
) -> CourtTrack:
    """Build the continuous per-frame track for ``video``, or load the cache.

    One call per video is enough for everything downstream: the v2 file
    answers every later time lookup, so the pipeline - first lock, pooled rig
    refinement, per-frame odometry - runs at most once. A segment whose rig
    cannot be refined against anchors is skipped rather than tracked blind.
    ``force=True`` ignores an existing cache and rebuilds it, overwriting the
    file: the repair path when a track was built by an older rig or tracker.

    Memory stays flat by construction: the refinement samples a small anchor
    pool (at most ~48 frames, >= 1 s apart) and the per-frame pass streams
    the window lazily through :func:`track_segment_rotations_streaming`, so
    a 4K video at ``target_hz`` never materialises its frames - a full
    ``list(iter_frames_window(...))`` here would need hundreds of gigabytes.
    The scan already thinned and retained that anchor pool, so it is reused
    instead of decoded a second time, and its per-frame lock poses seed the
    refinement. The same initializer that found the court answers the
    tracker's relock calls: when a segment's corridor stays lost, one lost
    frame goes back through ``propose`` and the best credible lock pose - if
    any - restarts the chain.
    """
    video = Path(video)
    cache_dir = Path(cache_dir)
    path = court_track_cache_path(video, cache_dir)
    if not force and path.is_file():
        track = load_court_track(path)
        version = _file_version(path)
        if version is not None:
            _file_cache[version] = track
        return track

    initializer = build_initializer(initializer_mode)

    def relock_fn(t_s: float, gray: np.ndarray) -> FrameCameraPose | None:
        """One lost frame back through first lock; None if nothing credible."""
        proposals = initializer.propose([(float(t_s), gray)])
        credible = [p for p in proposals if p.rig_init is not None]
        if not credible:
            return None
        best = max(credible, key=lambda p: p.score)
        return replace(best.rig_init[1], t_s=float(t_s))

    step_s = 1.0 / float(target_hz)
    built: list[TrackSegment] = []
    for segment in discover_rig_segments(video, initializer, collect_frames=True):
        if segment.rig_init is None:
            continue
        rig_init, pose_init = segment.rig_init
        if segment.retained_frames:
            anchor_frames = list(segment.retained_frames)
        else:
            anchor_step_s = max(1.0, (segment.end_s - segment.start_s) / 48.0)
            anchor_frames = list(
                iter_frames_window(
                    video, start_s=segment.start_s, stop_s=segment.end_s, step_s=anchor_step_s
                )
            )
        rig, anchors = refine_segment_rig(
            anchor_frames, rig_init, pose_init, init_poses=segment.anchor_inits or None
        )
        if not anchors:
            continue

        def stream(
            start_s: float = segment.start_s,
            stop_s: float = segment.end_s,
        ) -> Iterator[tuple[float, np.ndarray, list[tuple[float, float, float, float]]]]:
            """Yield the segment's frames lazily; this pass detects no players."""
            for timestamp, frame in iter_frames_window(
                video, start_s=start_s, stop_s=stop_s, step_s=step_s
            ):
                yield timestamp, frame, []

        poses = track_segment_rotations_streaming(
            stream(), rig, anchors, allow_zoom=allow_zoom, relock_fn=relock_fn
        )
        if not poses:
            continue
        rig = replace(rig, start_s=segment.start_s, end_s=segment.end_s)
        built.append(TrackSegment(rig=rig, poses=tuple(poses)))
    track = CourtTrack(video=video.name, segments=tuple(built))
    if built:
        save_court_track(track, path)
        version = _file_version(path)
        if version is not None:
            _file_cache[version] = track
    return track


def drift_at(samples: list[DriftSample] | tuple[DriftSample, ...], t_s: float) -> np.ndarray | None:
    """Return the drift matrix at ``t_s`` by interpolating trusted samples.

    Interpolation is linear per matrix element, which is exact for the
    translation-dominated maps a handheld static shot produces. ``None`` -
    not a guess - when ``t_s`` lies outside the trusted span, when the
    bracketing trusted pair is further apart than ``MAX_GAP_S``, or when no
    sample is trusted.

    The sorted trusted times and matrices are cached per ``samples``
    object, so repeated lookups into the same track - one per frame -
    binary-search precomputed arrays instead of re-sorting and scanning.
    """
    times, matrices = _trusted_arrays(samples)
    if times.size == 0:
        return None
    if t_s < times[0] - 1e-9 or t_s > times[-1] + 1e-9:
        return None
    upper = int(np.searchsorted(times, t_s - 1e-9, side="left"))
    if upper >= times.size:
        upper = times.size - 1
    lower = max(int(np.searchsorted(times, t_s + 1e-9, side="right")) - 1, 0)
    if lower == upper:
        return matrices[lower].copy()
    if times[upper] - times[lower] > MAX_GAP_S:
        return None
    weight = (t_s - times[lower]) / (times[upper] - times[lower])
    return (1.0 - weight) * matrices[lower] + weight * matrices[upper]


def corrected_calibration(
    cal: Calibration, samples: list[DriftSample] | tuple[DriftSample, ...], t_s: float
) -> Calibration:
    """Rebind ``cal``'s homography to the camera pose ``t_s`` was filmed at.

    ``H' = D @ H`` composes the interpolated drift onto the shot's
    representative matrix; where the track cannot be trusted ``D`` is the
    identity, which reproduces the uncorrected shot calibration exactly.
    Only ``H`` and the keypoints' image coordinates move - the confidence,
    support and other evidence still belong to the fit of the whole
    interval, and a few pixels of drift change no keypoint's visibility.
    The input calibration is never mutated.
    """
    matrix = drift_at(samples, t_s)
    if matrix is None:
        matrix = np.eye(3)
    # The affine expansion below is exact: a drift matrix always carries the
    # bottom row [0, 0, 1], so no homogeneous division is needed, and the
    # homography helpers carry distortion semantics a pixel-to-pixel drift
    # must not pick up.
    keypoints = tuple(
        Keypoint(
            keypoint.name,
            keypoint.court_xy_m,
            (
                matrix[0, 0] * keypoint.image_xy_px[0]
                + matrix[0, 1] * keypoint.image_xy_px[1]
                + matrix[0, 2],
                matrix[1, 0] * keypoint.image_xy_px[0]
                + matrix[1, 1] * keypoint.image_xy_px[1]
                + matrix[1, 2],
            ),
            keypoint.status,
        )
        for keypoint in cal.keypoints
    )
    return replace(cal, H=matrix @ cal.H, keypoints=keypoints)


def _parse_shot_list(path: Path) -> list[Shot]:
    return [Shot(**entry) for entry in json.loads(path.read_text(encoding="utf-8"))]


def scan_shots(video: Path, step_s: float, cache_dir: Path | None) -> list[Shot]:
    """Return the static shots of ``video``, cached as a JSON list under ``cache_dir``.

    The scan keeps up to 30 shots of at least 4 s so every rally of a
    multi-shot video such as ``sample2`` survives, not just the fifteen
    longest. A cached file is parsed once per version; each call gets its
    own list.
    """
    if cache_dir is None:
        return detect_static_shots(
            video, sample_interval_s=step_s, max_shots=30, min_duration_s=4.0
        )
    cache_dir = Path(cache_dir)
    path = cache_dir / f"{video.stem}_shots_step{step_s:g}.json"
    if path.is_file():
        cached = _cached_value(path, _parse_shot_list)
        if cached is not None:
            return list(cached)
    shots = detect_static_shots(
        video, sample_interval_s=step_s, max_shots=30, min_duration_s=4.0
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = [asdict(shot) for shot in shots]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    version = _file_version(path)
    if version is not None:
        _file_cache[version] = list(shots)
    return shots
