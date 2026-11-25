"""Tests for the chroma-independent white ridge mask and the 1D corridor
measurement (S1 v2, Task 2).

The two mandated scenarios from the plan are covered here:

* a low-saturation grey-green court split in two by the net's black band,
  where ``white_ridge_mask`` must recover both the far baseline and the net's
  white tape without gaps, and must stay silent over a large flat white area;
* a synthetic frame rendered from a known ``(rig, pose)`` measured with the
  pose rotated 0.4 deg off the truth, where the subpixel corridor residuals
  ``delta s_k`` must agree with the true normal offsets within 0.15 px, and a
  white noise rectangle painted on a line must be completely ignored once its
  bbox is passed through ``exclude_bboxes``. Lines that the chosen viewpoint
  stacks on top of each other (the net tape and the far service line) are
  checked one at a time, because a corridor that holds two lines cannot pin a
  position to 0.15 px in any implementation.
"""

import cv2
import numpy as np
import pytest

from tennis_analytics.court import ridge
from tennis_analytics.court.geometry import court_markings_3d, sample_segment_3d
from tennis_analytics.court.ridge import (
    CorridorMeasurement,
    measure_corridor_profiles,
    white_ridge_mask,
)
from tennis_analytics.court.rig import (
    FrameCameraPose,
    SegmentRig,
    project_points_3d,
    rodrigues_to_matrix,
)

IMAGE_SHAPE = (720, 1280)
CAM_POS_M = (0.0, -24.0, 6.0)
TARGET_M = (0.0, 1.0, 0.0)
FOCAL_PX = 1000.0
HALF_WINDOW_PX = 16


def _look_at_rotvec(cam_pos_m, target_m):
    """Rodrigues vector of a world->camera rotation whose ``+z_c`` aims at the target.

    ``cv2.Rodrigues`` is used on purpose: the fixture must not be built with
    the conversions the rig module provides.
    """
    cam = np.asarray(cam_pos_m, dtype=float)
    target = np.asarray(target_m, dtype=float)
    z_axis = target - cam
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.array([1.0, 0.0, 0.0])
    x_axis = x_axis - float(x_axis @ z_axis) * z_axis
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    R = np.vstack([x_axis, y_axis, z_axis])
    assert np.isclose(np.linalg.det(R), 1.0)
    return cv2.Rodrigues(R)[0].reshape(3)


def _rig() -> SegmentRig:
    return SegmentRig(
        segment_id=1,
        start_s=0.0,
        end_s=8.0,
        camera_pos_m=CAM_POS_M,
        base_focal_px=FOCAL_PX,
        k1=0.0,
        image_shape=IMAGE_SHAPE,
    )


def _pose(rotvec, t_s: float = 0.5) -> FrameCameraPose:
    return FrameCameraPose(t_s=t_s, segment_id=1, rotvec_rad=tuple(float(v) for v in rotvec))


def _pitched(pose: FrameCameraPose, deg: float) -> FrameCameraPose:
    """The pose turned ``deg`` degrees about its own (camera ``x``) axis."""
    R = rodrigues_to_matrix((np.radians(deg), 0.0, 0.0)) @ rodrigues_to_matrix(pose.rotvec_rad)
    return _pose(cv2.Rodrigues(R)[0].reshape(3), t_s=pose.t_s)


def _point_segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab)
    t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0) if denom > 0.0 else np.zeros(len(points))
    return np.linalg.norm(points - (a + t[:, np.newaxis] * ab), axis=1)


def _rect_distance(points: np.ndarray, rect) -> np.ndarray:
    u0, v0, u1, v1 = rect
    du = np.maximum(np.maximum(u0 - points[:, 0], points[:, 0] - u1), 0.0)
    dv = np.maximum(np.maximum(v0 - points[:, 1], points[:, 1] - v1), 0.0)
    return np.hypot(du, dv)


def _marking_width_px(rig, pose, marking) -> float:
    """Predicted apparent width of ``marking`` at its midpoint, for rendering."""
    direction = np.asarray(marking.p1, dtype=float) - np.asarray(marking.p0, dtype=float)
    direction /= np.linalg.norm(direction)
    offset = (
        np.array([0.0, 0.0, 1.0])
        if marking.p0[2] > 0.0
        else np.array([-direction[1], direction[0], 0.0])
    )
    mid = (np.asarray(marking.p0, dtype=float) + np.asarray(marking.p1, dtype=float)) / 2.0
    plus, _ = project_points_3d(mid + 0.5 * marking.width_m * offset, rig, pose)
    minus, _ = project_points_3d(mid - 0.5 * marking.width_m * offset, rig, pose)
    return float(np.clip(np.linalg.norm(plus[0] - minus[0]), 1.2, 14.0))


def _render_frame(rig, pose_true, names=None) -> np.ndarray:
    """Grey-green court with the named markings drawn at their true subpixel place.

    ``names=None`` draws every marking. Lines are rendered analytically
    (distance to the projected segment with a one-pixel anti-aliasing ramp) so
    the true line centre is exactly the projected 3D point: no rasteriser
    quantisation may pollute the 0.15 px subpixel assertion.
    """
    height, width = IMAGE_SHAPE
    grid_v, grid_u = np.mgrid[0:height, 0:width]
    pixels = np.column_stack([grid_u.ravel(), grid_v.ravel()]).astype(float)
    image = np.full(height * width, 120.0)
    for marking in court_markings_3d():
        if names is not None and marking.name not in names:
            continue
        ends, _ = project_points_3d(np.array([marking.p0, marking.p1]), rig, pose_true)
        if not np.isfinite(ends).all():
            continue
        line_width = _marking_width_px(rig, pose_true, marking)
        distance = _point_segment_distance(pixels, ends[0], ends[1])
        ramp = np.clip(line_width / 2.0 + 0.5 - distance, 0.0, 1.0)
        np.maximum(image, 120.0 + ramp * (235.0 - 120.0), out=image)
    return image.reshape(height, width).astype(np.uint8)


def _marking_polys(rig, pose_true, names=None, n: int = 40) -> dict:
    """True rendered polylines of the named markings, for crossing checks."""
    polys = {}
    for marking in court_markings_3d():
        if names is not None and marking.name not in names:
            continue
        points = sample_segment_3d(marking.p0, marking.p1, n)
        projected, _ = project_points_3d(points, rig, pose_true)
        polys[marking.name] = projected
    return polys


def _truth_deltas(meas: CorridorMeasurement, rig, pose_true) -> np.ndarray:
    """True normal offset: (true pixel - predicted pixel) projected on ``n_k``."""
    true_pixels, _ = project_points_3d(meas.points_xyz_m, rig, pose_true)
    return np.einsum("ki,ki->k", true_pixels - meas.pixels_uv, meas.normals)


def _clean_samples(meas, polys, avoid_rects=(), margin: float = 18.0) -> np.ndarray:
    """Samples whose whole corridor stays ``margin`` px clear of every other marking."""
    steps = np.arange(-(HALF_WINDOW_PX + 2), HALF_WINDOW_PX + 3, dtype=float)
    corridor = meas.pixels_uv[:, np.newaxis, :] + steps[np.newaxis, :, np.newaxis] * meas.normals[
        :, np.newaxis, :
    ]
    flat = corridor.reshape(-1, 2)
    clean = np.ones(len(meas.points_xyz_m), dtype=bool)
    for name, poly in polys.items():
        if name == meas.line_name:
            continue
        for index in range(len(poly) - 1):
            distance = _point_segment_distance(flat, poly[index], poly[index + 1])
            clean &= distance.reshape(clean.size, -1).min(axis=1) > margin
    for rect in avoid_rects:
        clean &= _rect_distance(flat, rect).reshape(clean.size, -1).min(axis=1) > 1.0
    return clean


# ---------------------------------------------------------------------------
# white_ridge_mask
# ---------------------------------------------------------------------------


def _split_court_frame() -> np.ndarray:
    """Low-chroma grey-green court cut by the net's black band, plus a flat banner."""
    height, width = IMAGE_SHAPE
    frame = np.full((height, width, 3), (110, 125, 115), dtype=np.uint8)
    white = (235, 235, 235)
    cv2.rectangle(frame, (150, 149), (1130, 151), white, -1)  # far baseline, 3 px
    cv2.rectangle(frame, (60, 656), (1220, 664), white, -1)  # near baseline, 9 px
    cv2.line(frame, (170, 150), (90, 660), white, 4)  # left sideline
    cv2.line(frame, (1110, 150), (1190, 660), white, 4)  # right sideline
    cv2.rectangle(frame, (0, 330), (width - 1, 378), (35, 35, 35), -1)  # net black band
    cv2.rectangle(frame, (0, 322), (width - 1, 329), white, -1)  # net white tape, 8 px
    cv2.rectangle(frame, (40, 40), (240, 140), white, -1)  # flat white banner
    return frame


def test_white_ridge_mask_finds_far_baseline_and_net_tape_across_split_court():
    """The mandated split-court case: far baseline and net tape, no gaps."""
    mask = white_ridge_mask(_split_court_frame())

    assert mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 255}

    far = mask[149:152, 300:1000].any(axis=0)
    assert far.mean() >= 0.98, f"far baseline coverage {far.mean():.3f}"

    tape = mask[324:328, 100:1180].any(axis=0)
    assert tape.mean() >= 0.98, f"net tape coverage {tape.mean():.3f}"

    near = mask[658:663, 300:1000].any(axis=0)
    assert near.mean() >= 0.98, f"near baseline coverage {near.mean():.3f}"


def test_white_ridge_mask_ignores_flat_white_area_and_black_band():
    """Wide white blobs and the net band itself must not enter the mask."""
    mask = white_ridge_mask(_split_court_frame())

    assert not mask[60:120, 60:220].any(), "flat banner interior leaked into the mask"
    assert not mask[340:370, 100:1180].any(), "black net band interior leaked into the mask"


# ---------------------------------------------------------------------------
# measure_corridor_profiles
# ---------------------------------------------------------------------------


def test_corridor_deltas_match_true_normal_offset_under_04deg_rotation():
    """The mandated rotated-rig case: subpixel residuals within 0.15 px."""
    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M))
    pose_meas = _pitched(pose_true, 0.4)
    frame = _render_frame(rig, pose_true)

    measurements = measure_corridor_profiles(
        frame,
        rig,
        pose_meas,
        half_window_px=HALF_WINDOW_PX,
        samples_per_line=24,
    )
    assert len(measurements) == 10
    assert all(isinstance(m, CorridorMeasurement) for m in measurements)
    assert {m.line_name for m in measurements} == {m.name for m in court_markings_3d()}
    by_name = {m.line_name: m for m in measurements}

    polys = _marking_polys(rig, pose_true)
    checked = 0
    for name in (
        "baseline_far",
        "baseline_near",
        "sideline_left",
        "sideline_right",
        "singles_left",
        "singles_right",
        "service_near",
        "centre_service",
    ):
        meas = by_name[name]
        truth = _truth_deltas(meas, rig, pose_true)
        usable = _clean_samples(meas, polys) & (meas.weights > 0.0) & np.isfinite(meas.deltas_px)
        assert usable.sum() >= 3, f"{name}: only {usable.sum()} usable samples"
        error = np.abs(meas.deltas_px[usable] - truth[usable])
        assert error.max() <= 0.15, f"{name}: max error {error.max():.3f} px"
        checked += int(usable.sum())
    assert checked >= 40


@pytest.mark.parametrize("name", ["net_top", "service_far"])
def test_corridor_delta_matches_true_normal_offset_on_isolated_marking(name: str):
    """The two lines this view stacks on each other, measured one at a time.

    The far service line runs 8 px below the net tape, so each one sits inside
    the other's corridor and neither can be checked against the 0.15 px
    tolerance on a full frame. Drawing one of them alone keeps its corridor
    single-line; the rotation and the tolerance are the same as above.
    """
    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M))
    pose_meas = _pitched(pose_true, 0.4)
    frame = _render_frame(rig, pose_true, names={name})

    measurements = measure_corridor_profiles(
        frame,
        rig,
        pose_meas,
        half_window_px=HALF_WINDOW_PX,
        samples_per_line=24,
    )
    selected = [m for m in measurements if m.line_name == name]
    assert len(selected) == 1
    meas = selected[0]

    truth = _truth_deltas(meas, rig, pose_true)
    usable = (meas.weights > 0.0) & np.isfinite(meas.deltas_px)
    assert usable.sum() >= 20, f"{name}: only {usable.sum()} usable samples"
    error = np.abs(meas.deltas_px[usable] - truth[usable])
    assert error.max() <= 0.15, f"{name}: max error {error.max():.3f} px"


def test_corridor_ignores_white_noise_inside_exclude_bboxes():
    """The mandated exclude_bboxes case: noise rectangles are fully ignored."""
    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M))
    pose_meas = _pitched(pose_true, 0.4)
    frame = _render_frame(rig, pose_true)

    reference = {m.line_name: m for m in measure_corridor_profiles(frame, rig, pose_meas)}
    sideline = reference["sideline_left"]
    index = int(np.argmax(sideline.pixels_uv[:, 1]))  # the nearest sample
    u, v = sideline.pixels_uv[index]
    # A white rectangle that hangs off one side of the line: asymmetric, so an
    # unprotected corridor peak is dragged sideways by it.
    bbox = (u - 6.0, v - 45.0, u + 55.0, v + 45.0)
    noisy = frame.copy()
    cv2.rectangle(noisy, (int(u - 6), int(v - 45)), (int(u + 55), int(v + 45)), 240, -1)

    unprotected = {m.line_name: m for m in measure_corridor_profiles(noisy, rig, pose_meas)}
    truth = _truth_deltas(unprotected["sideline_left"], rig, pose_true)
    assert np.isfinite(unprotected["sideline_left"].deltas_px[index])
    assert (
        abs(unprotected["sideline_left"].deltas_px[index] - truth[index]) > 0.5
    ), "the noise rectangle did not corrupt the unprotected reading"

    protected = {
        m.line_name: m
        for m in measure_corridor_profiles(
            noisy, rig, pose_meas, exclude_bboxes_per_frame=[[bbox]]
        )
    }
    meas = protected["sideline_left"]
    inflated = (bbox[0] - 4.0, bbox[1] - 4.0, bbox[2] + 4.0, bbox[3] + 4.0)
    inside = (
        (meas.pixels_uv[:, 0] >= inflated[0])
        & (meas.pixels_uv[:, 0] <= inflated[2])
        & (meas.pixels_uv[:, 1] >= inflated[1])
        & (meas.pixels_uv[:, 1] <= inflated[3])
    )
    assert inside.sum() >= 1
    assert np.all(meas.weights[inside] == 0.0)
    assert np.all(np.isnan(meas.deltas_px[inside]))
    assert meas.support < unprotected["sideline_left"].support

    polys = _marking_polys(rig, pose_true)
    truth = _truth_deltas(meas, rig, pose_true)
    usable = (
        _clean_samples(meas, polys, avoid_rects=(inflated,))
        & (meas.weights > 0.0)
        & np.isfinite(meas.deltas_px)
    )
    assert usable.sum() >= 3
    error = np.abs(meas.deltas_px[usable] - truth[usable])
    assert error.max() <= 0.15, f"max error {error.max():.3f} px with the bbox excluded"


def test_batched_corridor_matches_single_frame():
    """A B=8 batch (torch grid_sample when CUDA is present) equals per-frame runs.

    Two things are checked. The samplers must agree on every corridor, line
    crossings included, to 0.01 grey levels — a few hundredths of a pixel on a
    line edge, and far below the 0.15 px the measurement itself must hold. The
    measurements are compared only on samples whose corridor holds a single
    line: at a crossing the response curve has two near-equal peaks and float32
    noise alone can move ``argmax`` from one to the other, which is a property
    of the scene, not of the backend.
    """
    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M))
    frame = _render_frame(rig, pose_true)
    poses = [_pitched(pose_true, 0.4 + 0.05 * i) for i in range(8)]
    frames = np.stack([frame] * 8)

    marking = court_markings_3d()[0]
    _, pixels, normals, _ = ridge._marking_geometry(rig, poses[0], marking, 24)
    coords = np.nan_to_num(ridge._corridor_coordinates(pixels, normals, HALF_WINDOW_PX))
    from_cv = ridge._sample_profiles_cv2(frame, coords)
    pytest.importorskip("torch")
    from_torch = ridge._sample_profiles_torch(frames[:1], coords[np.newaxis])[0]
    assert isinstance(from_torch, np.ndarray)
    assert from_torch.dtype == from_cv.dtype == np.float64
    np.testing.assert_allclose(from_cv, from_torch, atol=1e-2)

    batch = measure_corridor_profiles(frames, rig, poses)
    assert len(batch) == 80
    assert sorted({m.frame_index for m in batch}) == list(range(8))

    polys = _marking_polys(rig, pose_true)
    compared = 0
    for index, pose in enumerate(poses):
        single = measure_corridor_profiles(frame, rig, pose)
        per_frame = [m for m in batch if m.frame_index == index]
        assert len(per_frame) == len(single)
        for batched, alone in zip(per_frame, single):
            assert batched.line_name == alone.line_name
            np.testing.assert_allclose(batched.pixels_uv, alone.pixels_uv, atol=1e-9)
            np.testing.assert_allclose(batched.normals, alone.normals, atol=1e-9)
            decisive = (
                _clean_samples(batched, polys)
                & np.isfinite(batched.deltas_px)
                & np.isfinite(alone.deltas_px)
            )
            if not decisive.any():
                continue
            np.testing.assert_allclose(
                batched.deltas_px[decisive], alone.deltas_px[decisive], atol=1e-3
            )
            np.testing.assert_allclose(
                batched.weights[decisive], alone.weights[decisive], atol=1e-3
            )
            compared += int(decisive.sum())
    assert compared >= 8 * 40


def test_torch_sampling_keeps_gpu_batches_small(monkeypatch):
    """A large batch must reach grid_sample in chunks of at most 16 frames.

    The 4K regression: one call fed the whole batch — source, grid and the
    sampled output — to the GPU at once, and a 40-frame 2160p batch blew past
    the VRAM budget. The chunked result must still equal the independent cv2
    sampler to float32 noise.
    """
    pytest.importorskip("torch")
    import torch.nn.functional

    rig = _rig()
    pose_true = _pose(_look_at_rotvec(CAM_POS_M, TARGET_M))
    frame = _render_frame(rig, pose_true)
    batch = 40
    poses = [_pitched(pose_true, 0.4 + 0.01 * i) for i in range(batch)]
    frames = np.stack([frame] * batch)
    markings = court_markings_3d(include_net=True)
    coords = np.stack(
        [
            np.concatenate(
                [
                    ridge._corridor_coordinates(g[1], g[2], HALF_WINDOW_PX)
                    for g in (
                        ridge._marking_geometry(rig, pose, marking, 24) for marking in markings
                    )
                ],
                axis=0,
            )
            for pose in poses
        ]
    )
    coords = np.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)

    real_grid_sample = torch.nn.functional.grid_sample
    seen_batches: list[int] = []

    def spy_grid_sample(source, grid, **kwargs):
        seen_batches.append(int(source.shape[0]))
        return real_grid_sample(source, grid, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "grid_sample", spy_grid_sample)
    chunked = ridge._sample_profiles_torch(frames, coords)

    assert seen_batches, "grid_sample was never called"
    assert sum(seen_batches) == batch
    assert max(seen_batches) <= 16, f"grid_sample saw a {max(seen_batches)}-frame batch"

    # The chunked path must answer exactly what the same sampler answers one
    # frame at a time.
    for index in range(batch):
        alone = ridge._sample_profiles_torch(frames[index : index + 1], coords[index : index + 1])
        np.testing.assert_allclose(chunked[index], alone[0], atol=1e-9)

    # ... and agree with the independent cv2 sampler to float32 grid noise:
    # normalising u > 1000 to [-1, 1] costs ~0.01 grey levels, far below the
    # 0.15 px the measurement itself must hold.
    for index in range(batch):
        np.testing.assert_allclose(
            chunked[index],
            ridge._sample_profiles_cv2(frames[index], coords[index]),
            atol=2e-2,
        )


def test_backend_selection(monkeypatch):
    """grid_sample only for B >= 8 with torch+CUDA; everything else uses cv2."""
    assert ridge._resolve_backend(1) == "cv2"
    assert ridge._resolve_backend(7) == "cv2"

    monkeypatch.setattr(ridge, "_torch_cuda_available", lambda: False)
    assert ridge._resolve_backend(8) == "cv2"
    assert ridge._resolve_backend(64) == "cv2"

    monkeypatch.setattr(ridge, "_torch_cuda_available", lambda: True)
    assert ridge._resolve_backend(8) == "torch"
    assert ridge._resolve_backend(7) == "cv2"


def test_corridor_pose_looking_away_has_no_support():
    """A camera pointed at the sky yields zero-weight, NaN measurements."""
    rig = _rig()
    pose = _pose(_look_at_rotvec(CAM_POS_M, (0.0, -30.0, 40.0)))
    frame = np.full(IMAGE_SHAPE, 120, dtype=np.uint8)

    measurements = measure_corridor_profiles(frame, rig, pose)
    assert len(measurements) == 10
    for meas in measurements:
        assert meas.support == 0.0
        assert np.all(meas.weights == 0.0)
        assert np.all(np.isnan(meas.deltas_px))
