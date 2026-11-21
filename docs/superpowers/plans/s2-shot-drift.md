# 静止ショット内ドリフト追従補正 実装計画

作成日: 2026-11-22

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 静止ショット内のカメラ微小ドリフトを代表フレームからの直接推定で追従し、区間内のどの時刻でも `Calibration` がコート線に一致するようにする。

**Architecture:** 新 `video/drift.py` がアンカーフレーム基準の部分アフィン微小運動（720p 作業解像度の LK + RANSAC）とショット全域グリッドトラックを作る。`pose/shot_calibration.py` がトラックの JSON キャッシュと線形補間を担い、`H' = D @ H` を合成した `Calibration` を `calibration_at` で返す。`scripts/evaluate_drift.py` が白線マスクとの距離で受入を測る。

**Tech Stack:** Python 3.11+, numpy, OpenCV, pytest（既存 uv 環境・依存追加なし）。

**Spec:** `docs/designs/s2-shot-drift-design.md`

## Global Constraints

- テスト先行。見たことのない失敗のないテストは禁止。テストを弱めて通さない。
- 公開関数に型注釈、ワイルドカードインポート禁止、単位は秒・メートル。
- 信頼できない結果は明示的失敗（`ValueError` / `ok=False` / `None`）。 Guess しない。
- ドリフトグリッド既定 0.3 s、アンカー既定はショット中点、`MAX_CENTER_DISPLACEMENT_PX = 64.0`、`MAX_ROTATION_DEG = 2.0`、`OUTLIER_TOLERANCE_PX = 16.0`、`MAX_GAP_S = 2.0`、`DRIFT_TARGET_HEIGHT = 720`。
- 受入基準（人承認 2026-11-22）: sample2 shot00 で補正後線距離のフレーム毎最大マーキング距離系列が中央値 ≤ 1.0 px・最大 ≤ 2.0 px。sample1 で補正量（中心変位）中央値 ≤ 0.5 px・補正前後の線距離差 ≤ 0.2 px・再投影 0.0 px 維持。
- コミットメッセージは英語。`docs/`・`STATUS.md` は日本語。既存テスト（183 件）を緑に保つ。

## Review Focus

- ショット内でもトラックの `ok` 対がギャップ `MAX_GAP_S` 超で挟む時刻 → 補正なし（恒等）へ明示的に倒れる（タスク 3 で固定）。
- トラック全点が `ok=False` のショット → `calibration_at` は代表校正と同一の行列・同一 confidence を返す（タスク 4 で固定）。
- どのショットにも属さない `t_s` → `None`（最寄りの校正を返さない）。既存 `shot_at` と同じ失敗の形（タスク 4 で固定）。
- 60.0077 fps の sample2 でもグリッドは秒で決まり逐次デコードが唯一の時刻源（タスク 2 の fake window で固定）。
- 作業解像度へ縮小される高解像度フレームでも行列は入力フレームのピクセルで返る（タスク 1 の縮小経路テストで固定）。

---

### Task 1: アンカー基準のドリフト推定（`video/drift.py`）

**Files:**
- Create: `src/tennis_analytics/video/drift.py`
- Test: `tests/video/test_drift.py`

**Interfaces:**
- Consumes: なし（`video/motion.py` の `_to_working_gray` は私有なので、720p 版を本モジュールに自前でもつ）
- Produces: `estimate_drift(anchor_frame: np.ndarray, frame: np.ndarray) -> np.ndarray`（3×3 部分アフィン。アンカー画素 → 実フレーム画素。信頼不能は `ValueError`）

- [ ] **Step 1: 失敗テストを書く**（`tests/video/test_drift.py`）

固定シードのノイズ + ガウシアンぼかし (480, 640) をアンカー画像とする（`rng = np.random.default_rng(7)`）。既知の部分アフィン

```python
def _similarity(angle_deg: float, scale: float, tx: float, ty: float) -> np.ndarray:
    a = math.radians(angle_deg)
    return np.array(
        [
            [scale * math.cos(a), -scale * math.sin(a), tx],
            [scale * math.sin(a), scale * math.cos(a), ty],
            [0.0, 0.0, 1.0],
        ]
    )
```

で `moved = cv2.warpAffine(anchor, truth[:2], (640, 480))` を作り、
`estimate_drift(anchor, moved)` が truth に-close であることを
probe 点（四隅・中心の 5 点）での像のズレで検証する:

- `test_estimate_drift_recovers_known_motion`: truth = `_similarity(0.4, 1.0005, 12.5, -7.25)`。全 probe 点で `‖(D − truth) @ p_h‖ < 0.75 px`。
- `test_estimate_drift_ignores_moving_players`: anchor に半径 30 の白円、moved には warp 後 **別の位置**に白円（動体 2 個）を描いても同じ許容で回復。
- `test_estimate_drift_scales_back_to_input_pixels`: 高さ 1200・幅 1600 のノイズ画像（作業解像度へ縮小される）で tx = 12 px の平行移動を検出し、返る行列が**入力ピクセル**で 12 px であることを検証（ズレ < 1.0 px）。
- `test_estimate_drift_rejects_featureless_frames`: 単色フレーム 2 枚は `ValueError`。
- `test_estimate_drift_rejects_motion_beyond_cap`: truth = `_similarity(0, 1, 300, 0)` は `ValueError`（中心変位 64 px 超）。

- [ ] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/video/test_drift.py -v`
Expected: FAIL（`ModuleNotFoundError: tennis_analytics.video.drift`）

- [ ] **Step 3: `video/drift.py` を実装**

定数: `DRIFT_TARGET_HEIGHT = 720` / `MAX_CORNERS = 400` / `MIN_TRACKS = 12` /
`MIN_INLIER_RATIO = 0.25` / `RANSAC_THRESHOLD_PX = 1.5` /
`MAX_CENTER_DISPLACEMENT_PX = 64.0` / `MAX_ROTATION_DEG = 2.0`。

手順: 両フレームを gray 化し高さ 720 に縮小（`motion.py` と同じ INTER_AREA、
拡大はしない。私有ヘルパは真似て自前に置く）→ アンカーで
`goodFeaturesToTrack` → `calcOpticalFlowPyrLK`（winSize (21, 21)、maxLevel 3）→
`estimateAffinePartial2D(..., method=cv2.RANSAC, ransacReprojThreshold=1.5)`。
作業解像度の行列 `M` を `M_in = S⁻¹ @ M @ S`（`S = diag(factor, factor, 1)`、
`factor = 720 / 高さ`、未縮小なら 1.0）で入力ピクセルへ戻す。
失敗条件（いずれも `ValueError`）: 特徴点・追跡点・インライアが `MIN_TRACKS` 未満 /
インライア率が `MIN_INLIER_RATIO` 未満 / 画像中心での変位ノルムが
`MAX_CENTER_DISPLACEMENT_PX` 超 / 回転成分（`atan2(m10, m00)`）が `MAX_ROTATION_DEG` 超。
形状不一致・非 uint8 は `estimate_motion` と同じメッセージで `ValueError`。

- [ ] **Step 4: 実行して全パス確認**

Run: `uv run pytest tests/video/test_drift.py -v` → PASS

- [ ] **Step 5: コミット**

```bash
git add src/tennis_analytics/video/drift.py tests/video/test_drift.py
git commit -m "feat(video): estimate sub-pixel camera drift from an anchor frame"
```

---

### Task 2: ショット全体のドリフトトラック計測

**Files:**
- Modify: `src/tennis_analytics/video/drift.py`
- Test: `tests/video/test_drift.py`（追記）

**Interfaces:**
- Consumes: `estimate_drift`（Task 1）、`tennis_analytics.io.video.frame_at` / `iter_frames_window`、`video.shots.Shot`
- Produces: `DriftSample(t_s: float, matrix: np.ndarray, ok: bool)`（frozen dataclass、`eq=False`）、`measure_drift_track(video_path: Path, shot: Shot, *, anchor_t: float | None = None, step_s: float = 0.3) -> list[DriftSample]`（グリッドをショット両端込みで覆う。失敗点は `ok=False` に恒等行列）

- [ ] **Step 1: 失敗テストを書く**

`test_shots.py` と同様に seam を monkeypatch する（`drift.frame_at`、
`drift.iter_frames_window`、`drift.estimate_drift`）。fake のフレームは
`np.full((8, 8, 3), k % 256)` でグリッド番号を運び、fake `estimate_drift` は
番号から引いた平行移動 `_similarity(0, 1, shifts[k], 0.0)` を返す（`None` は
`ValueError`）。`Shot(0.0, 2.0, 2.0, 1.0)`、`step_s=0.5`、shifts =
`[0.0, 1.0, 90.0, None, 0.0]` のとき:

- `test_track_covers_grid_and_anchors_at_midpoint`: 返り値は `t = 0.0 … 2.0` を 0.5 刻みで覆い、`frame_at` が呼ばれるのは `t=1.0`（既定アンカー = 中点）。
- `test_track_marks_failures_as_identity`: `ValueError` 点は `ok=False` で行列は単位行列。
- `test_track_flags_outlier_samples`: 隣接 `ok` 点の中央値から `OUTLIER_TOLERANCE_PX`（16 px）以上離れた 90 px 点は `ok=False`、正常点（0・1 px）は `ok=True`。
- `test_explicit_anchor_time_is_used`: `anchor_t=0.5` を渡すと `frame_at` は 0.5 で呼ばれる。

- [ ] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/video/test_drift.py -v` → 新テストのみ FAIL（ImportError 相当）

- [ ] **Step 3: `DriftSample` と `measure_drift_track` を実装**

逐次デコード（`iter_frames_window(start_s=shot.start_s, stop_s=shot.end_s,
step_s=step_s)`）で各グリッド点を作り、`estimate_drift(アンカー, フレーム)`。
生推定をすべて集めた後に外れ値後処理: 各点の中心変位ノルム `c_i` を、窓
（インデックス ±1、自分自身を含む `ok` 点のみ）の中央値 `m_i` と比較し、
`|c_i − m_i| > OUTLIER_TOLERANCE_PX` なら `ok=False` に落とす（窓が端・欠落で
1 点だけのときは比較しない）。失敗点は最初から `ok=False` + 単位行列。
推定内容は絶対に補完しない。

- [ ] **Step 4: 実行して全パス確認**

Run: `uv run pytest tests/video/test_drift.py -v` → PASS

- [ ] **Step 5: コミット**

```bash
git add src/tennis_analytics/video/drift.py tests/video/test_drift.py
git commit -m "feat(video): measure drift tracks across a static shot"
```

---

### Task 3: 補間と校正合成（純粋関数）

**Files:**
- Modify: `src/tennis_analytics/pose/shot_calibration.py`
- Test: `tests/pose/test_pose_shot_calibration.py`（追記）

**Interfaces:**
- Consumes: `DriftSample`（Task 2）、`Calibration`（`court.calibration`）
- Produces: `MAX_GAP_S = 2.0` / `drift_at(samples: Sequence[DriftSample], t_s: float) -> np.ndarray | None`（`ok` 対の要素ごと線形補間。範囲外・ギャップ超・全滅は `None`）/ `corrected_calibration(cal: Calibration, samples: Sequence[DriftSample], t_s: float) -> Calibration`（`H' = D @ H`。`D=None` は恒等。`keypoints` の `image_xy_px` のみ D で写し `status` は不変、証跡フィールドは親から据え置き）

- [ ] **Step 1: 失敗テストを書く**

`DriftSample(0.0, I, True)`, `DriftSample(1.0, _t(10, 0), True)`（`_t` は平行移動 3×3）で:

- `test_drift_at_interpolates_between_samples`: `drift_at(samples, 0.5)` の並進成分が (5, 0)、グリッド点上は厳密一致（`pytest.approx`）。
- `test_drift_at_returns_none_outside_and_across_gaps`: `t=-0.1` と `t=1.1` は `None`。`ok` 対が 0.0 と 2.5 にしかないと `t=1.25` も `None`（`MAX_GAP_S` 超）。`ok=False` サンプルは補間に使われない。
- `test_corrected_calibration_composes_and_preserves_evidence`: 平行移動 `D` で `H' ≈ D @ H`（`np.allclose`）、`keypoints` の `image_xy_px` が D で移動し `court_xy_m`・`status` は同一、`confidence` / `support` / `reproj_error_px` / `k1` / `image_shape` は親と同じ。`corrected_calibration(cal, [], 0.5)` は `cal.H` と同一の行列を返す（補正なし＝従来動作）。呼び出し後に `cal` が不変であることも assert。

- [ ] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/pose/test_pose_shot_calibration.py -v` → 新テストのみ FAIL

- [ ] **Step 3: `drift_at` と `corrected_calibration` を実装**

`drift_at`: `ok` サンプルを `t_s` 昇順ソートし、`np.interp` を行列要素ごとに適用
（`D ≈ 恒等` の近傍なので要素ごと線形で十分）。前後の `ok` 対の間隔が
`MAX_GAP_S` を超えたら `None`。
`corrected_calibration`: `dataclasses.replace(cal, H=D @ cal.H, keypoints=...)`。
keypoint 変換は同次座標で `D @ [x, y, 1]`（`court.homography` は経由しない —
`D` は実画素間の写像で歪み空間のまま）。

- [ ] **Step 4: 実行して全パス確認**

Run: `uv run pytest tests/pose/test_pose_shot_calibration.py -v` → PASS

- [ ] **Step 5: コミット**

```bash
git add src/tennis_analytics/pose/shot_calibration.py tests/pose/test_pose_shot_calibration.py
git commit -m "feat(pose): interpolate drift tracks and compose corrected calibrations"
```

---

### Task 4: キャッシュと対話インタフェース（`calibration_at`）

**Files:**
- Modify: `src/tennis_analytics/pose/shot_calibration.py`
- Modify: `docs/architecture.md`（「データの受け渡し」にドリフトトラック JSON 契約を追記）
- Test: `tests/pose/test_pose_shot_calibration.py`（追記）

**Interfaces:**
- Consumes: `measure_drift_track` / `DriftSample`（Task 2）、`corrected_calibration` / `drift_at`（Task 3）、既存 `shot_at` / `cached_shot_calibration`
- Produces: `save_drift_track(samples: Sequence[DriftSample], path: Path, *, video: str, anchor_t: float, step_s: float) -> None` / `load_drift_track(path: Path) -> list[DriftSample]` / `cached_shot_drift(video: Path, shot: Shot, cache_dir: Path, *, anchor_t: float | None = None, step_s: float = 0.3) -> list[DriftSample]`（ファイル名 `{video.stem}_shot_{start:.1f}_{end:.1f}_drift.json`）/ `calibration_at(video: Path, t_s: float, *, cache_dir: Path, scan_step_s: float = 0.5, step_s: float = 0.3) -> Calibration | None`

- [ ] **Step 1: 失敗テストを書く**

tmp の `cache_dir` に既知の `sample_shot_1.0_3.0.json`（動画名は
`sample.mp4`、`stem` は `sample`。代表校正: 恒等 `H` の `Calibration` を
`save_calibration` で書いたもの）と
`sample_shots_step0.5.json`（`Shot(1.0, 3.0, 2.0, 0.9)` 1 件を
`_scan_shots` の書式で）を置く。`measure_drift_track` は monkeypatch で
平行移動のトラックを返す偽物にする（計測は走らせない）。

- `test_cached_shot_drift_writes_once_and_replays`: 初回呼び出しは monkeypatch した計測が 1 度走り JSON が生成される。2 回目は計測を呼ばずに同一のトラックを返す（呼び出し回数カウンタ）。
- `test_drift_track_json_roundtrip`: `save_drift_track` → `load_drift_track` で `t_s` / `ok` / 行列が復元される。
- `test_calibration_at_returns_corrected_calibration`: `t=2.0` で `H' = D(2.0) @ H`。ファイルは読み取りのみ（計測 seam が呼ばれないこと）。
- `test_calibration_at_is_identity_when_nothing_is_trusted`: トラック全点 `ok=False` → 返る行列は代表校正と同一。
- `test_calibration_at_returns_none_outside_shots`: `t=10.0` は `None`。

- [ ] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/pose/test_pose_shot_calibration.py -v` → 新テストのみ FAIL

- [ ] **Step 3: 実装**

JSON 書式: `{"video": …, "shot": [start, end], "anchor_t": …, "step_s": …,
"samples": [{"t": …, "ok": …, "matrix": [[…]], …}]}`（`ok=False` も恒等行列を
保存する — 計測しなかったことと計測して失敗したことを区別するためではなく、
ロード側が単純で済む）。`calibration_at` は `shot_at(video, t_s, step_s=scan_step_s,
cache_dir=cache_dir)` → `None` なら `None` → `cached_shot_calibration` →
`cached_shot_drift` → `corrected_calibration`。
`docs/architecture.md` の `calibration.json` 節の後にドリフトトラック JSON の
契約（上の書式と意味）を日本語で追記する。

- [ ] **Step 4: 実行して全パス確認**

Run: `uv run pytest tests/pose/test_pose_shot_calibration.py -v` → PASS

- [ ] **Step 5: コミット**

```bash
git add src/tennis_analytics/pose/shot_calibration.py docs/architecture.md tests/pose/test_pose_shot_calibration.py
git commit -m "feat(pose): cache shot drift tracks and expose calibration_at"
```

---

### Task 5: 受入評価スクリプト（`scripts/evaluate_drift.py`）

**Files:**
- Create: `scripts/evaluate_drift.py`
- Test: `tests/test_evaluate_drift_script.py`

**Interfaces:**
- Consumes: `cached_shot_calibration` / `cached_shot_drift` / `corrected_calibration`（Task 4）、`shot_at`、`court.lines.court_line_mask`、`court.evaluation.per_marking_median_distance_px`、`viz.overlay.draw_court_overlay`
- Produces: CLI `--video --shot-start --shot-end --out --cache-dir --step 0.3 --overlay-times …`。stdout に計測表と `drift acceptance: passed/NOT passed`、`{video.stem}_shot_{start}_{end}_drift_eval.json` へ `{video, shot, calibration: {confidence, …}, track: {anchor_t, step_s, n_samples, ok_fraction, center_displacement_median_px}, per_frame: [{t, raw_max_median_px, corrected_max_median_px, raw_error}], raw: {median_px, p95_px, max_px} | null, corrected: {…} | null}`

- [ ] **Step 1: 失敗テストを書く**（`tests/test_evaluate_drift_script.py`）

`test_evaluate_calibration_script.py` と同様に `cv2.VideoWriter` の無地 tiny mp4 を
作り、`--shot-start 0.0 --shot-end 0.1` でスクリプトを実行する smoke として:
`Traceback` が stderr に出ないこと、stdout に `drift acceptance: NOT passed` が
出ること（無地動画ではショットが検出できず shot_at が `None`）、exit code が 1、
評価 JSON が `per_frame: []` と `corrected: null` で書かれていることを assert する。

- [ ] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/test_evaluate_drift_script.py -v` → FAIL（No such file）

- [ ] **Step 3: スクリプト実装**

流れ: `shot_at` でショット解決（失敗時 NOT passed / exit 1）→
`cached_shot_calibration`（`high` でなければ NOT passed / exit 1）→
`cached_shot_drift` → JSON へトラック情報を写す。
`iter_frames_window(shot)` を `--step` グリッドで逐次デコードし、各点で
`per_marking_median_distance_px(raw, mask)` / `…(corrected, mask)` を測る。
フレームの値は「各マーキング距離中央値の最大値」。集計は
`median` / `p95` / `max` / `ok_fraction`（距離が測れた点の比率）と
トラックの `center_displacement_median_px`。
`--overlay-times` の各時刻で代表・補正のオーバーレイ PNG 2 枚を保存
（`{stem}_t{t:07.1f}_raw.png` / `_corrected.png`）。
`per_frame` は `[{t, raw_max_median_px, corrected_max_median_px, raw_error}]` の配列。
合否は補正後のみ、`MAX_CORRECTED_MEDIAN_PX = 1.0` / `MAX_CORRECTED_MAX_PX = 2.0`。
測定は逐次デコードの単一プロセスで行い、`workers` 引数は設けない。

- [ ] **Step 4: 実行して全パス確認**

Run: `uv run pytest tests/test_evaluate_drift_script.py -v` → PASS
（既存の全テスト: `uv run pytest -q` → 全パス。`uv run ruff check src scripts tests` → クリーン）

- [ ] **Step 5: コミット**

```bash
git add scripts/evaluate_drift.py tests/test_evaluate_drift_script.py
git commit -m "feat(scripts): evaluate drift correction against white-line masks"
```

---

### Task 6: 実動画受入と記録

**Files:**
- Create: `results/s2/drift/` 配下（gitignore 対象・コミットしない）
- Modify: `STATUS.md`

**Interfaces:**
- Consumes: Task 5 のスクリプト、既存キャッシュ `results/s2/shot_calibration/*.json`
- Produces: 受入証跡と `STATUS.md` の最新状態

- [ ] **Step 1: sample2 shot00 の受入実行**

```bash
uv run python scripts/evaluate_drift.py \
  --video datasets/samples/sample2-wide-2160p60.mp4 \
  --shot-start 72.5 --shot-end 91.0 \
  --cache-dir results/s2/shot_calibration \
  --out results/s2/drift/sample2 \
  --overlay-times 73.0 75.0 80.0 85.0 90.0
```

Expected: `drift acceptance: passed`（補正後 中央値 ≤ 1.0 px・最大 ≤ 2.0 px）。
代表 1 行列では 17.4 / 10.8 px 出ていた t=73.0・80.0 の補正後距離と
オーバーレイ PNG を人で確認できる状態にする。

- [ ] **Step 2: sample1 回帰実行（アンカー中点の単一ショット）**

```bash
uv run python scripts/evaluate_drift.py \
  --video datasets/samples/sample1-near-1080p60.mp4 \
  --shot-start 0.5 --shot-end 1394.5 \
  --cache-dir results/s2/shot_calibration \
  --out results/s2/drift/sample1 \
  --overlay-times 60.0 600.0 1300.0
```

Expected: `drift acceptance: passed`、`center_displacement_median_px ≤ 0.5`、
補正前後の距離差 ≤ 0.2 px、`ok_fraction` が高率。

- [ ] **Step 3: 失敗したときの記録**

基準を満たさないフレームがある場合、コードを直す前に `STATUS.md` へ
実測値（時刻・距離・`ok` 比率）と原因候補を追記する（AGENTS.md テストルール）。

- [ ] **Step 4: `STATUS.md` 更新（150 行以内）**

ドリフト追従補正の導入、sample1 精度不変の証跡、sample2 shot00 の補正前後
数値（17.4 → 実測）、`results/s2/drift/` への導線を追記・更新。

- [ ] **Step 5: 最終確認とコミット**

```bash
uv run pytest -q
uv run ruff check src scripts tests
git add STATUS.md docs/designs/s2-shot-drift-design.md docs/superpowers/plans/s2-shot-drift.md
git commit -m "docs(s2): record shot drift correction design, plan and acceptance status"
```
