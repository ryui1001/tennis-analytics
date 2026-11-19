# S1 コート校正改善（アプローチB：全ライン裏取り・レンズ歪み補正・14交点抽出・マルチフレーム統合）実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 単一フレームおよび固定カメラの複数フレームから、コート全9ラインの裏取り・放射状レンズ歪み補正（$k_1$）・14交点（座標と可視状態）を備えた高精度なコート校正を自動推定する。

**Architecture:** 既存の白線マスク抽出をマルチスケール化・解像度正規化し、横線・縦線の複数ペア候補から初期ホモグラフィを生成して全9ライン（特に未選択の横線）で裏取りすることで誤った奥行きの縮みを防ぐ。さらに奥のラインを含めた対応付けの後に4隅＋放射歪み $k_1$ の9変数を同時最適化し、14交点の座標と可視状態（`visible` / `occluded` / `out_of_frame`）およびマルチフレーム統合（`calibrate_video`）を出力する。

**Tech Stack:** Python 3.11+, numpy, opencv-python-headless, scipy, pytest, ruff (managed by uv).

**Spec:** `docs/designs/2026-11-19-s1-court-calibration-design.md`

## Global Constraints

- Python 3.11 以降、公開関数には型ヒントを付与し、ワイルドカードインポート禁止。
- 実行時依存パッケージは標準ライブラリ＋`numpy`, `opencv-python-headless`, `scipy` のみ。
- 幾何・物理量はメートルと秒で表す（コート原点 $(0, 0)$ はネット中央、ダブルス長 23.77 m、幅 10.97 m、シングルス幅 8.23 m、ネット〜サービスライン 6.40 m）。
- 信頼できる結果を出せない場合は推測値で埋めず、明示的に `confidence="failed"` を返す。
- コード・コメント・コミットメッセージは英語、ドキュメント（`docs/`, `STATUS.md`）は自然な日本語。

## Review Focus

1. ネット白帯やサービスラインを奥ベースラインと取り違えて奥行きが縮んだホモグラフィ候補は、全9ライン裏取り（未選択の横線への白線一致チェック）によって棄却されなければならない。
2. 放射状レンズ歪み $k_1 \neq 0$ がある画像において、`court_to_image` と `image_to_court` の往復変換（ラウンドトリップ）がサブピクセル精度（誤差 $< 10^{-4}\text{ px/m}$）で一致しなければならない。
3. 近景構図（`sample1`）のように手前角が画面外にあるフレームでは、画面外の交点が `status="out_of_frame"`、画面内の白線上の交点が `status="visible"`、白線が欠損した画面内交点が `status="occluded"` と正しく分類されなければならない。
4. `calibrate_video` にコートが写っていない負フレーム群（または有効フレームが過半数未満のフレーム群）を渡した場合は、例外を出さず `confidence="failed"` を返さなければならない。
5. 既存の `calibration.json` 読み込みや `court_to_image(H, pts_m)` の2引数呼び出しは、デフォルト引数により100%後方互換を保たなければならない。

---

### Task 1: 14交点（`CourtKeypoint`）テンプレートの定義

**Files:**
- Modify: `src/tennis_analytics/court/geometry.py`
- Test: `tests/court/test_geometry.py`

**Interfaces:**
- Consumes: `HALF_WIDTH_M`, `HALF_LENGTH_M`, `HALF_SINGLES_WIDTH_M`, `SERVICE_LINE_Y_M` in `src/tennis_analytics/court/geometry.py`.
- Produces:
  - `CourtKeypoint(name: str, xy_m: tuple[float, float])` (frozen dataclass)
  - `court_keypoints() -> tuple[CourtKeypoint, ...]` returning the 14 court intersections in the exact spec order.

- [ ] **Step 1: Write the failing test in `tests/court/test_geometry.py`**

```python
from tennis_analytics.court.geometry import CourtKeypoint, court_keypoints


def test_court_keypoints_has_fourteen_named_intersections() -> None:
    kps = court_keypoints()
    assert len(kps) == 14
    assert all(isinstance(kp, CourtKeypoint) for kp in kps)
    names = [kp.name for kp in kps]
    assert names[:4] == [
        "baseline_far_left",
        "baseline_far_right",
        "baseline_near_left",
        "baseline_near_right",
    ]
    by_name = {kp.name: kp.xy_m for kp in kps}
    assert np.allclose(by_name["baseline_far_left"], (-5.485, 11.885))
    assert np.allclose(by_name["service_near_left"], (-4.115, -5.485))
    assert np.allclose(by_name["centre_near"], (0.0, -5.485))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/court/test_geometry.py -v`
Expected: FAIL with `ImportError: cannot import name 'CourtKeypoint'`

- [ ] **Step 3: Implement `CourtKeypoint` and `court_keypoints()` in `src/tennis_analytics/court/geometry.py`**

Define `@dataclass(frozen=True) class CourtKeypoint` with `name: str` and `xy_m: tuple[float, float]`, and `court_keypoints() -> tuple[CourtKeypoint, ...]` returning the 14 intersections listed in Section 1 of the spec.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/court/test_geometry.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/tennis_analytics/court/geometry.py tests/court/test_geometry.py
git commit -m "feat(court): add 14 court keypoint template definitions"
```

---

### Task 2: 放射状レンズ歪み補正（$k_1$）と双方向座標変換

**Files:**
- Modify: `src/tennis_analytics/court/homography.py`
- Test: `tests/court/test_homography.py`

**Interfaces:**
- Consumes: `_apply_homography(H, pts)` in `src/tennis_analytics/court/homography.py`.
- Produces:
  - `undistort_points(pts_px: np.ndarray, k1: float, image_shape: tuple[int, int]) -> np.ndarray`
  - `distort_points(pts_undist_px: np.ndarray, k1: float, image_shape: tuple[int, int]) -> np.ndarray`
  - `court_to_image(H: np.ndarray, pts_m: np.ndarray, *, k1: float = 0.0, image_shape: tuple[int, int] | None = None) -> np.ndarray`
  - `image_to_court(H: np.ndarray, pts_px: np.ndarray, *, k1: float = 0.0, image_shape: tuple[int, int] | None = None) -> np.ndarray`

- [ ] **Step 1: Write the failing tests in `tests/court/test_homography.py`**

```python
from tennis_analytics.court.homography import (
    court_to_image,
    distort_points,
    image_to_court,
    undistort_points,
)


def test_distort_and_undistort_round_trip() -> None:
    shape = (1080, 1920)
    pts = np.array([[100.0, 200.0], [960.0, 540.0], [1800.0, 950.0]])
    for k1 in (-0.08, 0.0, 0.06):
        undist = undistort_points(pts, k1, shape)
        recovered = distort_points(undist, k1, shape)
        assert np.allclose(recovered, pts, atol=1e-5)


def test_court_and_image_round_trip_with_radial_distortion() -> None:
    H = np.array([[100.0, 0.0, 960.0], [0.0, 80.0, 540.0], [0.0, 0.0, 1.0]])
    shape = (1080, 1920)
    pts_m = np.array([[-5.485, -11.885], [0.0, 0.0], [5.485, 5.485]])
    px = court_to_image(H, pts_m, k1=-0.05, image_shape=shape)
    back = image_to_court(H, px, k1=-0.05, image_shape=shape)
    assert np.allclose(back, pts_m, atol=1e-6)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/court/test_homography.py -v`
Expected: FAIL with `ImportError: cannot import name 'distort_points'`

- [ ] **Step 3: Implement radial distortion functions in `src/tennis_analytics/court/homography.py`**

With $c = (W / 2.0, H / 2.0)$ and $f = float(\max(W, H))$ for `image_shape = (H, W)`:
- `undistort_points(pts_px, k1, image_shape)`:
  $d = \text{pts\_px} - c$, $r_d^2 = (d_x^2 + d_y^2) / f^2$, return $c + d \cdot (1 + k_1 r_d^2)$.
- `distort_points(pts_undist_px, k1, image_shape)`:
  If `k1 == 0.0`, return copy of `pts_undist_px`. Otherwise solve $d_d (1 + k_1 \|d_d\|^2 / f^2) = d_u$ using 8 steps of damped fixed-point / Newton iteration starting from $d_d = d_u$:
  In each step, $r^2 = (d_{dx}^2 + d_{dy}^2) / f^2$, scale $s = 1 + k_1 r^2$, derivative $s' = 1 + 3 k_1 r^2$, update $d_d \leftarrow d_d - (d_d \cdot s - d_u) / \text{np.maximum}(s', 0.2)$.
- In `court_to_image`: map with `_apply_homography(H, pts_m)` first; if `k1 != 0.0` and `image_shape is not None`, apply `distort_points`.
- In `image_to_court`: if `k1 != 0.0` and `image_shape is not None`, apply `undistort_points` first, then `_apply_homography(np.linalg.inv(H), ...)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/court/test_homography.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/tennis_analytics/court/homography.py tests/court/test_homography.py
git commit -m "feat(court): add radial lens distortion model to coordinate transforms"
```

---

### Task 3: マルチスケール白線マスク（遠方の細線保持と解像度スケーリング）

**Files:**
- Modify: `src/tennis_analytics/court/lines.py`
- Test: `tests/court/test_lines.py`

**Interfaces:**
- Consumes: `court_region` in `src/tennis_analytics/court/lines.py`.
- Produces:
  - `court_line_mask(frame: np.ndarray, *, tophat_min: int = LINE_TOPHAT_MIN, chroma_max: float = LINE_CHROMA_MAX, tophat_px: int | None = None) -> np.ndarray` that detects both thin far lines (1-2 px) and thick near lines across 1080p and 4K.

- [ ] **Step 1: Write the failing test in `tests/court/test_lines.py`**

```python
def test_court_line_mask_keeps_both_thin_far_line_and_thick_near_line_at_4k() -> None:
    frame = np.full((2160, 3840, 3), (170, 110, 50), np.uint8)
    # 1px thin line in shaded far court, and 24px thick line in lit near court
    cv2.line(frame, (800, 600), (3000, 600), (215, 215, 215), 1)
    cv2.line(frame, (400, 1800), (3400, 1800), (240, 240, 240), 24)
    mask = court_line_mask(frame)
    assert mask[600, 1900] == 255
    assert mask[1800, 1900] == 255
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/court/test_lines.py::test_court_line_mask_keeps_both_thin_far_line_and_thick_near_line_at_4k -v`
Expected: FAIL (`mask[1800, 1900] == 0` because fixed 21px kernel erases a 24px line at 4K)

- [ ] **Step 3: Update `court_line_mask` and `court_region` scaling in `src/tennis_analytics/court/lines.py`**

Scale morphological kernel sizes by `scale = max(1.0, frame.shape[1] / 1920.0)` when default sizes are used:
- In `court_line_mask`: if `tophat_px is None`, combine two elliptical top-hat responses on `lightness`: a fine kernel `fine_px = max(7, int(round(9 * scale)) | 1)` and a coarse kernel `coarse_px = max(21, int(round(31 * scale)) | 1)`, taking `raised = np.maximum(tophat_fine, tophat_coarse)`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/court/test_lines.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/tennis_analytics/court/lines.py tests/court/test_lines.py
git commit -m "feat(court): make white line mask multi-scale and 4K aware"
```

---

### Task 4: 全ライン裏取り・横線候補拡張・レンズ歪み $k_1$ 同時最適化・14交点抽出ソルバー

**Files:**
- Modify: `src/tennis_analytics/court/solve.py`
- Test: `tests/court/test_solve.py`

**Interfaces:**
- Consumes: `court_markings`, `court_keypoints`, `CourtLine`, `CourtKeypoint` from `geometry.py`; `court_to_image`, `quadrilateral_homography` from `homography.py`; `InfiniteLine` from `lines.py`.
- Produces:
  - `Keypoint(name: str, court_xy_m: tuple[float, float], image_xy_px: tuple[float, float], status: str)` (frozen dataclass)
  - `FitResult(H: np.ndarray, reproj_error_px: float, inlier_lines: int, support: float, k1: float = 0.0, keypoints: tuple[Keypoint, ...] = ())`
  - `extract_keypoints(H: np.ndarray, mask: np.ndarray, *, k1: float = 0.0) -> tuple[Keypoint, ...]`
  - `fit_court(lines: Sequence[InfiniteLine], mask: np.ndarray, *, n_samples: int = REFINE_SAMPLES, tolerance_px: float = SUPPORT_TOLERANCE_PX) -> FitResult | None`

- [ ] **Step 1: Write the failing tests in `tests/court/test_solve.py`**

```python
from tennis_analytics.court.solve import Keypoint, extract_keypoints, fit_court


def test_fit_rejects_shortened_court_when_far_baseline_is_present() -> None:
    # Render a full court + a strong net strap line at y = 1.5m (projected near the middle).
    # Verify fit_court locks onto the true far baseline (y = 11.885m), not a shortened court.
    H = _BroadcastView.H()
    mask, lines = _BroadcastView.rendered_with_net_and_far_lines()
    result = fit_court(lines, mask)
    assert result is not None
    corners_est = court_to_image(result.H, _COURT_CORNERS, k1=result.k1, image_shape=mask.shape)
    corners_true = court_to_image(H, _COURT_CORNERS)
    assert np.max(np.linalg.norm(corners_est - corners_true, axis=1)) < 5.0


def test_extract_keypoints_classifies_visible_occluded_and_out_of_frame() -> None:
    H = _BroadcastView.H()
    mask, _ = _BroadcastView.rendered()
    # Erase white pixels around centre_near (0.0, -5.485) to simulate player occlusion
    pt = np.round(court_to_image(H, np.array([[0.0, -5.485]]))[0]).astype(int)
    cv2.circle(mask, (int(pt[0]), int(pt[1])), 15, 0, -1)
    kps = {kp.name: kp for kp in extract_keypoints(H, mask)}
    assert len(kps) == 14
    assert kps["centre_near"].status == "occluded"
    assert kps["service_near_left"].status == "visible"
```

Also add a test where one near corner is outside the image frame (`u < 0`) and assert its `status == "out_of_frame"`.

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/court/test_solve.py -v`
Expected: FAIL with `ImportError: cannot import name 'Keypoint'`

- [ ] **Step 3: Implement multi-seed search, full-marking evidence, $k_1$ refinement, and `extract_keypoints` in `src/tennis_analytics/court/solve.py`**

Key implementation details in `src/tennis_analytics/court/solve.py`:
1. Scale pixel tolerances by `scale = max(1.0, mask.shape[1] / 1920.0)`:
   `tol_px = tolerance_px * scale`, `assoc_tol_px = 15.0 * scale`.
2. **Candidate seeds**:
   In `fit_court`, rank horizontal lines and slanted lines by `weight` (keep top 8 of each to bound combinations).
   Try horizontal pair assignments:
   `("baseline_near", "service_near")`, `("baseline_near", "service_far")`, `("baseline_near", "baseline_far")`, `("service_near", "service_far")`.
   Try vertical pair assignments: `("sideline_left", "sideline_right")` (and `("singles_left", "singles_right")` when outer sidelines are clipped).
3. **Full-court scoring (`_score_candidate`)**:
   Evaluate `_line_evidence` across **all 9 markings** in `court_markings()`.
   - Require the 3 interior check lines (`singles_left`, `singles_right`, `centre_service`) to have visible mean support $\ge 0.45$.
   - Count `supported_lines`: how many of the 9 markings that project inside the image have line support fraction $\ge 0.50$.
   - Compute a combined score that rewards **both** mean support across all visible markings (weighted by marking importance, including `baseline_far` and `service_far`) and the number of supported horizontal markings, so a candidate that matches `baseline_near + service_near + service_far + baseline_far` always beats a shortened court that only matches 2 horizontals.
4. **Association & refinement (`_associate` and `_refine`)**:
   - In `_associate(H, lines, assoc_tol_px)`: match lines from `ALL_FIT_LINE_NAMES` (all 9 markings except `centre_service`, or all 9 markings) within `assoc_tol_px`.
   - Also reject any horizontal line associated with `baseline_far` if another unassociated horizontal line exists further up (smaller `v`) that has strong white-pixel support along the projected court width—or let the multi-seed search directly include `(baseline_near, baseline_far)` so the true far baseline is already in the winning seed!
   - In `_refine(H, pairs, mask_shape, n_samples)`: optimize 9 parameters `[corners_8..., k1]` with `least_squares(..., bounds=([-np.inf]*8 + [-0.25], [np.inf]*8 + [0.25]), loss="soft_l1", f_scale=2.0)`. Only accept non-zero `k1` if it reduces the cost by at least 5% over `k1 = 0.0` and requires at least 5 matched lines (to avoid overfitting 4 lines with 9 parameters).
5. **`extract_keypoints(H, mask, *, k1=0.0)`**:
   For each `ckp` in `court_keypoints()`, project `ckp.xy_m` with `court_to_image(H, ..., k1=k1, image_shape=mask.shape)`.
   - If `u < 0 or u >= W or v < 0 or v >= H`: `status = "out_of_frame"`.
   - Else check a circular/square patch of radius `int(round(6 * scale))` in `mask`: if any white pixel is within that radius, `status = "visible"`, else `status = "occluded"`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/court/test_solve.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/tennis_analytics/court/solve.py tests/court/test_solve.py
git commit -m "feat(court): add full-court evidence, radial distortion refinement, and 14 keypoints"
```

---

### Task 5: `Calibration` データ拡張・`calibrate_video`（マルチフレーム統合）・オーバーレイ描画更新

**Files:**
- Modify: `src/tennis_analytics/court/calibration.py`
- Modify: `src/tennis_analytics/viz/overlay.py`
- Modify: `src/tennis_analytics/court/evaluation.py`
- Test: `tests/court/test_calibration.py`
- Test: `tests/viz/test_overlay.py`

**Interfaces:**
- Consumes: `FitResult`, `Keypoint`, `extract_keypoints`, `fit_court` from `solve.py`; `court_markings` from `geometry.py`; `court_to_image` from `homography.py`.
- Produces:
  - `MIN_COURT_COVERAGE = 0.10` in `calibration.py`
  - `Calibration` with additional fields `k1: float = 0.0`, `image_shape: tuple[int, int] = (1080, 1920)`, `keypoints: tuple[Keypoint, ...] = ()`
  - `calibrate_video(frames: Sequence[np.ndarray], *, source_frames: Sequence[int] | None = None) -> Calibration`
  - Updated `save_calibration` / `load_calibration` persisting `k1`, `image_shape`, `keypoints` (while remaining backward compatible with JSONs lacking those keys)
  - Updated `draw_court_overlay(frame: np.ndarray, cal: Calibration) -> np.ndarray` drawing all 9 markings (sampled polylines with `k1`) and the 14 keypoints (`visible` in green, `occluded` in yellow).

- [ ] **Step 1: Write the failing tests in `tests/court/test_calibration.py` and `tests/viz/test_overlay.py`**

```python
from tennis_analytics.court.calibration import calibrate_video


def test_calibrate_video_eliminates_transient_occlusions_and_stabilises_corners() -> None:
    H = _synthetic_H()
    base = _render_court(H, size=(480, 640))
    frames = []
    for i in range(6):
        f = base.copy()
        # Simulate a moving player occluding a different part of the lines on each frame
        cv2.rectangle(f, (80 + i * 70, 150), (140 + i * 70, 380), (40, 90, 40), -1)
        frames.append(f)
    cal = calibrate_video(frames)
    assert cal.confidence == "high"
    assert len(cal.keypoints) == 14
    assert cal.source_frames == [0, 1, 2, 3, 4, 5]


def test_calibrate_video_fails_when_frames_have_no_court() -> None:
    blank = np.full((480, 640, 3), (40, 90, 40), np.uint8)
    cal = calibrate_video([blank, blank, blank])
    assert cal.confidence == "failed"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/court/test_calibration.py tests/viz/test_overlay.py -v`
Expected: FAIL with `ImportError: cannot import name 'calibrate_video'`

- [ ] **Step 3: Implement `calibrate_video`, updated `Calibration` serialization, and 9-line + 14-keypoint `draw_court_overlay`**

In `src/tennis_analytics/court/calibration.py`:
- Set `MIN_COURT_COVERAGE = 0.10`.
- Add `k1: float = 0.0`, `image_shape: tuple[int, int] = (1080, 1920)`, `keypoints: tuple[Keypoint, ...] = ()` to `Calibration`.
- In `calibrate_video(frames, *, source_frames=None)`:
  1. If `not frames`, return failed `Calibration`.
  2. Compute `court_line_mask(f)` for each frame. Keep indices where `mask.any()`. If fewer than half of `frames` produce a non-empty mask, return failed `Calibration`.
  3. Build a temporal consensus mask: `pooled_mask = np.where(np.mean([m > 0 for m in valid_masks], axis=0) >= 0.35, 255, 0).astype(np.uint8)`.
  4. Run segment detection, collinear clustering, and `fit_court` on `pooled_mask`. If that succeeds, return the resulting `Calibration` with `source_frames`.
- In `src/tennis_analytics/viz/overlay.py`:
  - Draw interior 5 markings in yellow/cyan `(0, 220, 255)` and outer 4 template lines in red `(0, 0, 255)` by sampling 25 points along each segment and passing `k1=cal.k1, image_shape=cal.image_shape` to `court_to_image`, drawing with `cv2.polylines`.
  - Draw `cal.keypoints` (or compute from `court_keypoints()` if empty): skip `"out_of_frame"`, draw `"visible"` as filled green circles `(0, 255, 0)` and `"occluded"` as yellow circles `(0, 215, 255)`.
- In `src/tennis_analytics/court/evaluation.py`:
  - Pass `k1=cal.k1, image_shape=cal.image_shape` when projecting `_CORNERS_M` in `_corner_error_px`.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest -v`
Expected: All tests PASS, `uv run ruff check .` clean.

- [ ] **Step 5: Commit**

```bash
git add src/tennis_analytics/court/calibration.py src/tennis_analytics/court/evaluation.py src/tennis_analytics/viz/overlay.py tests/court/test_calibration.py tests/viz/test_overlay.py
git commit -m "feat(court): add multi-frame calibrate_video and 9-line 14-keypoint overlays"
```

---

### Task 6: 実映像（`sample1`・`sample2`）での受入検証と `STATUS.md` 更新

**Files:**
- Modify: `scripts/evaluate_calibration.py`
- Modify: `STATUS.md`

**Interfaces:**
- Consumes: `calibrate`, `calibrate_video`, `draw_court_overlay`, `evaluate_calibration`.
- Produces:
  - Updated `scripts/evaluate_calibration.py` supporting `--pool-video` / reporting per-marking white-pixel median errors, corner drift across the video, and keypoint visibility counts.
  - Acceptance evidence under `results/s1/sample1-50f/` and `results/s1/sample2-50f/`.
  - Updated `STATUS.md` in Japanese (< 150 lines).

- [ ] **Step 1: Update `scripts/evaluate_calibration.py` and run on both sample videos**

Run `evaluate_calibration.py` on `sample1-near-1080p60.mp4` (50 frames, step 28s) and `sample2-wide-2160p60.mp4` (50 frames, step 12s).
Verify:
- On `sample2`, the projected far baseline lands on the true far baseline (error $\le 3\text{ px}$), not on the service line.
- On `sample1` and `sample2`, per-frame marking errors and multi-frame corner drift meet S1 thresholds.

- [ ] **Step 2: Record measured values in `STATUS.md` and commit**

```bash
git add scripts/evaluate_calibration.py STATUS.md docs/designs/2026-11-19-s1-court-calibration-design.md docs/superpowers/plans/2026-11-20-s1-court-calibration-refinement.md
git commit -m "docs(s1): record S1 refinement design, plan, and verification results"
```
