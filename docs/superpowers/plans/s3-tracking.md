# S3 追跡とチーム 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**作成日:** 2026-11-22

**Goal:** S2 のフレーム単位観測を、動画を開かない観測キャッシュ経由で動画横断の4本選手トラック（`player_id` 1〜4、チーム `A`/`B`）に束ね、`players.csv` 契約7列と `track_quality.json` を書き出し、roadmap の S3 4基準を 4 ラン（sample1/sample2 × 60fps 原本/30fps 派生）で満たす。

**Architecture:** S2 側に「高信頼静止ショット内を 15 Hz に間引いて検出し、HSV 3帯中央値とコート換算体格まで CSV に書き出す」エクスポートを1本足す（案A 本線）。S3 はそのキャッシュだけを輸入し、コート平面等速カルマン（dt 秒）→ ハンガリアン法（`linear_sum_assignment`）の一対一割り当て → 4スロット状態機（`tracked`/`predicted`/`lost`）で ID・チームを追う。初期化はコンセンサス窓（手前2・奥2の安定 1.2 s）で遅延させ、アンカーより前は負の dt で逆向き走査して紐付ける。チーム判定はウェア代表色の合算で動画を通じて一度だけ決め、ペア内2人が識別困難な場合は断定せず低信頼度とあいまい性フラグで報告する。

**Tech Stack:** Python 3.12（実機）、numpy、opencv-python-headless、scipy（`scipy.optimize.linear_sum_assignment`）、pytest、ruff（uv）。新規依存は増やさない。

**Spec:** `docs/designs/s3-tracking-design.md`

## 前提（最新のマージ状態）

- 対象コミット: HEAD = `aa71615`（feat(s2): widen the baseline margin to 5.5 m per human ruling）。ドリフト補正既定 ON 化は `cf76607`。
- 既存テストは `tests/` で **349 件 collected・全件パス**、`uv run ruff check src tests scripts` はクリーン。この状態を壊さない（新規テストは増えてよいが、既存を緩める・消す変更は禁止）。
- 校正は `pose/shot_calibration.calibration_for_time(video, t_s, cache_dir=..., use_drift=True)` の時刻依存校正（ドリフト追従既定 ON）を使う。`confidence == "high"` の静止ショットのみが測定対象。
- コート領域フィルタは `pose/evaluate.within_court_zone`（`COURT_MARGIN_X_M = 2.0` / `COURT_MARGIN_Y_M = 5.5`、境界 `|y| <= 17.385 m`）を**インポートして再利用**する。値のコピーは書かない（Task 3 の境界テストで担保）。
- 本線バックエンドは `detect/yolo_pose.py`（登録名 `yolo_pose`）。`scripts/export_observations.py` は `--backend-module tennis_analytics.detect.yolo_pose` で読む。
- 設計書 `docs/designs/s3-tracking-design.md` と本計画はまだ未コミット。Task 1 着手前に2ファイルだけ先にコミットする:

```bash
git add docs/designs/s3-tracking-design.md docs/superpowers/plans/s3-tracking.md
git commit -m "docs(s3): add tracking design and implementation plan"
```

## Global Constraints

- **S3 は動画を一切開かない**: `src/tennis_analytics/track/` 配下のモジュールはキャッシュ（CSV/JSON）と秒・メートル・確信度・軽量特徴量だけを入力とし、動画パスを受け取らない。ピクセルに触るのは S2 側の `detect/appearance.py` と `scripts/export_observations.py` まで。CLI（`track_players.py` / `evaluate_tracking.py`）はオーバーレイ描画のためにフレームを読むが、追跡・評価の本体ロジックには渡さない（Task 10 の境界テストで担保）。
- 依存は既存のまま（numpy / opencv-python-headless / scipy）。ハンガリアン法は `scipy.optimize.linear_sum_assignment`。
- Python 3.11 以上、public 関数に型注釈、`import *` 禁止、ruff `line-length = 100` を維持。
- 距離はメートル、時間は秒。**すべての窓・閾値・状態遷移・補間は秒**で定義し、「60フレームぶん」等のフレーム数依存を書いてはいけない。間引きは `stride = round(fps / 15)`（秒定義）。
- `contact_m`（`x_m`/`y_m`）が空の観測は追跡に入れない。推測で埋めないが、キャッシュ行自体は保持する（後から理由を辿れるように）。
- 出力は `players.csv` 契約の7列（`t,player_id,team,x_m,y_m,confidence,track_state`）のみ。契約にない情報は `track_quality.json` の sidecar に逃がす。`lost` 行は `x_m`/`y_m` を**空**にする。
- 受入4基準としきい値（10分あたり入れ替わり ≤ 2、チーム正答率 ≥ 0.99、カバレッジ ≥ 0.95、遮蔽再現率 ≥ 0.90 = 18/20 以上）は人間が決めた値。事後緩和しない。届かなかったランは**実測値と推定原因**を `STATUS.md` に書いてからでなければ設計・実装を変えない。
- テストは `tests/track/` にモジュールを鏡写しで置く。合成シーケンスの決定論的テスト（交差・遮蔽・エンド交代・お揃いユニフォーム・4人揃い遅延出現）を欠かない。
- 検査は `uv run pytest -q` と `uv run ruff check src tests scripts`。
- 動画・モデルの重み・`results/` 配下・`datasets/annotations/` はコミットしない。
- コード・コメント・コミットメッセージは英語。`docs/` と `STATUS.md` は自然な日本語。
- GPU を使う工程は「使ってよい量の上限」を明示して確保し（S2 実測: 推論中央値 34〜89 ms/枚、ピーク占有 365〜445 MB）、確保に失敗したら CPU に落とす。Strata（ローカルLLM）の設定は変更しない。起動前に既存プロセスと GPU 使用量を確認し、重複起動しない。
- 設計 §9 の数値（カルマン過程雑音、コスト重み内訳、副次特徴マージン等）は既定値から動かしてよいが、変更は受入記録に理由を残す。`docs/designs/s3-tracking-design.md` §8 の確定値（1.2 s / 1.6 s / 0.15 / 1.5 m / 15 Hz / 30fps 相当グリッド）は動かさない。

## Review Focus

1. **接地なし・壊れた観測**: `contact_u/v` と `x_m/y_m` が空の行は追跡から除外しつつキャッシュには残り、壊れた行（非数・列不足）は無視せず行番号付きで失敗すること。推測で座標を埋めないこと → Task 3。
2. **フレームレート耐性**: すべての窓・間引き・補間が秒定義で、60fps 原本と30fps派生版のメッシュ（約0.067 s 刻み）が一致し、同じ追跡コードが両方で同じ結果になること → Task 2（stride 定義とメッシュ一致テスト）と Task 13（実測での対比表）。
3. **`lost` の正直さ**: `players.csv` の `lost` 行は `x_m`/`y_m` を空にし、`player_id` と `team` だけ埋めること。2秒前に消えた人の座標を「らしさ」で書かないこと → Task 10。
4. **ペア内の断定拒否**: お揃いユニフォームで副次特徴のスコア差がマージン（0.15）内に収まる2人は、どちらかを断定せず `ambiguous_with` と低信頼度であいまい区間として報告すること。誤スワップを低い確信度の裏に隠さないこと → Task 9・10。
5. **第5の人物（主審等）**: 1メッシュに5人以上現れても4スロットだけ割り当て、残り観測はコート圏内・圏外を S2 と同じ基準で別欄に報告すること → Task 7・10。

---

### Task 1: 外観特徴抽出 `detect/appearance.py`

**Files:**
- Create: `src/tennis_analytics/detect/appearance.py`
- Create: `tests/detect/test_appearance.py`

**Interfaces:**
- Consumes: `tennis_analytics.detect.base.PersonObservation`（`bbox_px` のみ使用）、`tennis_analytics.court.calibration.Calibration`、`tennis_analytics.court.project.to_court_meters`
- Produces:
  - `SHIRT_BAND = (0.20, 0.45)`、`SHORT_BAND = (0.45, 0.70)`、`SHOE_BAND = (0.85, 1.00)`（bbox 高さ比。設計 §5.2 の3帯）
  - `MIN_BAND_AREA_RATIO = 0.05`（帯の有効画素が bbox 面積比5%未満ならその帯は `None`。推測で埋めない）
  - `COURT_COLOUR_MAX_DIST = 40.0`（帯内でコート色・白線とみなす HSV 距離の暫定値。§9 の細部。変更可だが受入記録に理由を残す）
  - `@dataclass(frozen=True) class AppearanceFeatures: height_m: float | None; width_m: float | None; shirt_hsv: tuple[float, float, float] | None; short_hsv: tuple[float, float, float] | None; shoe_hsv: tuple[float, float, float] | None`
  - `extract_appearance(frame_bgr: np.ndarray, obs: PersonObservation, cal: Calibration) -> AppearanceFeatures`

体格の算出（設計 §5.2）: bbox 上下端の中央点を `to_court_meters` でコート平面へ射影し、そのコート平面距離を `height_m`、bbox 左右下端の中点同士の距離を `width_m` とする。射影が画面外・非数で壊れる場合は `None` を返す（例外は投げない）。コート色・影の除外は、校正済みコート面と白線を `court_to_image` で画像側に写したマスクと HSV 輝度差で行い、実装細部は §9 の範囲で実装者が決める。HSV は OpenCV の `BGR2HSV` 基準（H 0〜180 ではなく **0〜180 の値をそのまま CSV に書く**。S3 側の距離関数も同じ基準）。

- [x] **Step 1: 失敗するテストを書く** `tests/detect/test_appearance.py`

合成フレーム（コートを一様な緑、白線を1本引き、人物長方形を shirt=赤・short=青・shoe=白の3帯に塗り分ける）と既知の `Calibration` で検証する。

```python
def test_band_medians_are_the_three_stripe_colours() -> None: ...
def test_court_and_line_coloured_pixels_are_excluded_from_the_median() -> None: ...  # 斜めに入った白線・コート緑が中央値を汚さない
def test_band_below_five_percent_valid_pixels_is_none() -> None: ...                  # bbox のほぼ全域がコート色 → shirt_hsv is None
def test_height_m_is_the_bbox_projection_distance_in_metres() -> None: ...            # 1.7 m 相当の人型で ±0.1 m
def test_projections_that_miss_the_frame_return_none_not_a_guess() -> None: ...       # bbox 上端が horizon より上 → height_m is None
def test_extract_never_raises_on_a_one_pixel_bbox() -> None: ...                       # None 揃いの AppearanceFeatures を返す
```

- [x] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/detect/test_appearance.py -q`
Expected: FAIL（`No module named 'tennis_analytics.detect.appearance'`）

- [x] **Step 3: 実装**

bbox→帯スライス→HSV 変換→コート色マスク除外→中央値→面積比判定→`AppearanceFeatures`、の順の純関数。射影は `to_court_meters` を経由する（`image_to_court` を直接呼ばない — S2 Task 4 の集約原則）。

- [x] **Step 4: 実行して成功を確認 → ruff**

Run: `uv run pytest tests/detect/test_appearance.py -q && uv run ruff check src tests scripts`
Expected: PASS、クリーン

- [x] **Step 5: Commit**

```bash
git add src/tennis_analytics/detect/appearance.py tests/detect/test_appearance.py
git commit -m "feat(detect): add court-projected appearance features for tracking"
```

---

### Task 2: 観測キャッシュエクスポート CLI `scripts/export_observations.py`

**Files:**
- Create: `scripts/export_observations.py`
- Create: `tests/test_export_observations_script.py`
- Create: `tests/fixtures/s3_stub_backend.py`

**Interfaces:**
- Consumes: `tennis_analytics.io.video.probe`、`tennis_analytics.pose.shot_calibration.calibration_for_time(video, t_s, cache_dir=..., use_drift=True)`、`tennis_analytics.detect.base.get_backend / register_backend / with_court_position`、Task 1 の `extract_appearance`
- Produces:

```
--video PATH            必須
--backend NAME          必須（登録名。本線は yolo_pose）
--backend-module TEXT   追加 import モジュール（既定 tennis_analytics.detect.yolo_pose）
--out DIR               既定 results/s3/observations → <out>/<動画語幹>/observations.csv
--cache-dir DIR         既定 results/s2/shot_calibration（S2 の校正キャッシュを再利用）
--target-hz FLOAT       既定 15.0。stride = round(fps / target-hz)（60fps→4、30fps→2）
--limit-frames INT      既定 0（0=無制限。乾式確認とテスト用）
```

CSV ヘッダは設計 §5.1 と**正確に**同じ24列:

```
t,det_index,shot,x0,y0,x1,y1,contact_u,contact_v,x_m,y_m,confidence,contact_conf,height_m,width_m,shirt_h,shirt_s,shirt_v,short_h,short_s,short_v,shoe_h,shoe_s,shoe_v
```

同じディレクトリに `export_report.json`（`frames_scanned`、`frames_kept`、`detections`、`no_contact`、`skipped_outside_high_shot`、帯ごとの `None` 件数、`backend.stats()`）。`calibration_for_time` が `None`（静止ショット外）または `confidence != "high"` のフレームは検出せずカウントだけ残す。バッチ推論はバックエンド内部（yolo_pose の姿勢段は crop バッチ済み）に任せ、スクリプト側に新的なバッチ機構は足さない。

- [x] **Step 1: 失敗するテストを書く** `tests/test_export_observations_script.py`

`tests/fixtures/s3_stub_backend.py` に `register_backend("s3_stub", ...)` を実行するモジュールを用意する（観測リストを JSON で受け取る `tests/fixtures/s2_stub_backend.py` の系譜。環境変数 `S3_STUB_PLAN` で時刻順の観測列を返し、GPU 不要）。合成静止動画（`tests/fixtures/synthetic_video.py` 利用）に対し、`cache_dir` に**高信頼 `Calibration` JSON と shots JSON をあらかじめ配置**して、実校正・実検出に依存せず決定論的に走るようにする。

```python
def test_csv_header_matches_the_design_columns(tmp_path: Path) -> None: ...     # 24列の一致を文字列で固定
def test_stride_keeps_a_sixty_fps_video_at_fifteen_hertz(tmp_path: Path) -> None: ...   # 出力 t が約 0.0667 s 刻み
def test_thirty_fps_input_lands_on_the_same_mesh(tmp_path: Path) -> None: ...            # stride 2 の派生版 t 列と 60fps 版 t 列が ±0.5/fps 以内に一致
def test_frames_outside_high_shots_are_skipped_with_a_count(tmp_path: Path) -> None: ...  # report.skipped_outside_high_shot
def test_no_contact_observations_keep_the_row_without_metres(tmp_path: Path) -> None: ... # x_m,y_m 空。height 等は計算される
def test_appearance_columns_follow_the_band_medians(tmp_path: Path) -> None: ...          # Task 1 の extract_appearance と同値
```

- [x] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/test_export_observations_script.py -q`
Expected: FAIL（`scripts/export_observations.py` が無い）

- [x] **Step 3: 実装**

`probe` で fps・長さを取り、`index % stride == 0` のフレームを通す。フレームごとに `calibration_for_time(..., use_drift=True)` → `None`/非 high ならスキップ計上、`backend.detect` → `with_court_position(obs, cal)` → `extract_appearance(frame, obs, cal)` → 行を書く。`shot` 列は `calibration_for_time` 内部と同じ `shot_at` で得たショット始端秒。`det_index` はフレーム内の観測順（0起点）。

- [x] **Step 4: 実行して成功を確認 → ruff**

Run: `uv run pytest tests/test_export_observations_script.py -q && uv run ruff check src tests scripts`
Expected: PASS、クリーン

- [x] **Step 5: Commit**

```bash
git add scripts/export_observations.py tests/test_export_observations_script.py tests/fixtures/s3_stub_backend.py
git commit -m "feat(scripts): export thinned high-shot observations with appearance features"
```

---

### Task 3: 観測キャッシュの読み込みと検証 `track/observation.py`

**Files:**
- Create: `src/tennis_analytics/track/__init__.py`（中身は空。既存 `pose/__init__.py` に倣う）
- Create: `src/tennis_analytics/track/observation.py`
- Create: `tests/track/__init__.py`、`tests/track/test_observation.py`

**Interfaces:**
- Consumes: `tennis_analytics.pose.evaluate.within_court_zone`（**インポートのみ**。値の実装コピー禁止）
- Produces:
  - `@dataclass(frozen=True) class AppearanceSample: height_m: float | None; width_m: float | None; shirt_hsv: tuple[float, float, float] | None; short_hsv: tuple[float, float, float] | None; shoe_hsv: tuple[float, float, float] | None`（CSV 空セル → `None`）
  - `@dataclass(frozen=True) class TrackObservation: t_s: float; det_index: int; shot_start_s: float; contact_m: tuple[float, float]; confidence: float; contact_conf: float; appearance: AppearanceSample`
  - `@dataclass(frozen=True) class LoadedObservations: usable: tuple[TrackObservation, ...]; no_contact_count: int`
  - `class ObservationFileError(ValueError)`（`row` 番号と理由を持つ）
  - `load_observations(path: Path) -> LoadedObservations`（ヘッダは Task 2 の24列と一致必須。`t` 昇順に整列して返す）
  - `filter_court_zone(observations: Sequence[TrackObservation]) -> tuple[list[TrackObservation], list[TrackObservation]]`（返り値は (圏内, 圏外)。`within_court_zone` を通らない観測と `shot` 境界をまたぐ同一 `det_index` の継続がないことのみ確認する）

壊れた行（数値列の非数・列数不足・ヘッダ不一致）は `ObservationFileError(f"row {n}: ...")`。接地なし行は `usable` に入れず `no_contact_count` に計上する（キャッシュに残る観測なので失敗にはしない）。

- [x] **Step 1: 失敗するテストを書く** `tests/track/test_observation.py`

```python
def test_round_trip_loads_all_columns(tmp_path: Path) -> None: ...                # Task 2 と同じ列順の CSV を手書き → 全フィールド一致
def test_row_without_contact_is_counted_not_used(tmp_path: Path) -> None: ...     # usable に入らず no_contact_count == 1
def test_malformed_row_raises_with_the_row_number(tmp_path: Path) -> None: ...    # "row 4" を含む ObservationFileError
def test_header_mismatch_is_rejected(tmp_path: Path) -> None: ...
def test_empty_appearance_cells_become_none(tmp_path: Path) -> None: ...
def test_court_zone_filter_splits_the_umpire_out() -> None: ...                   # (0.0, 18.0) は圏外（|y| > 17.385）、(0.0, 16.0) は圏内
def test_zone_check_is_the_imported_pose_function() -> None: ...                  # observation.within_court_zone is pose.evaluate.within_court_zone
def test_track_package_never_redefines_the_margin_constants() -> None: ...        # src/tennis_analytics/track 配下の AST 走査で COURT_MARGIN_* への代入が無いこと
```

- [x] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/track/test_observation.py -q`
Expected: FAIL（`No module named 'tennis_analytics.track'`）

- [x] **Step 3: 実装**

`csv.DictReader` + 1行ずつの `_row_to_observation(n)` で検証しながら読む。モジュール冒頭に `from tennis_analytics.pose.evaluate import within_court_zone` を置き、フィルタはその参照だけを使う。

- [x] **Step 4: 実行して成功を確認 → ruff と全体**

Run: `uv run pytest tests/track/test_observation.py -q && uv run ruff check src tests scripts && uv run pytest -q`
Expected: 新規 PASS・既存349件維持・ruff クリーン

- [x] **Step 5: Commit**

```bash
git add src/tennis_analytics/track tests/track
git commit -m "feat(track): load and validate the observation cache through the shared court gate"
```

---

### Task 4: コート平面等速カルマン `track/kalman.py`

**Files:**
- Create: `src/tennis_analytics/track/kalman.py`
- Create: `tests/track/test_kalman.py`

**Interfaces:**
- Consumes: numpy のみ
- Produces:
  - `DEFAULT_PROCESS_NOISE_SD_M = 1.0`、`DEFAULT_MEASUREMENT_SD_M = 0.3`（§9 の暫定値。動かす場合は受入記録に理由を残す）
  - `@dataclass(frozen=True) class KalmanState: pos_m: tuple[float, float]; vel_m_s: tuple[float, float]; cov: np.ndarray`（`cov` は (x, y, vx, vy) の 4×4 float64）
  - `new_state(pos_m: tuple[float, float], vel_m_s: tuple[float, float] = (0.0, 0.0), *, pos_sd_m: float = 0.5, vel_sd_m_s: float = 3.0) -> KalmanState`
  - `predict(state: KalmanState, dt_s: float, *, process_noise_sd_m: float = DEFAULT_PROCESS_NOISE_SD_M) -> KalmanState`（**負の dt を接受**し、後方紐付けに同じ機構を使う。過程雑音は `abs(dt_s)` から作る）
  - `mahalanobis(predicted: KalmanState, z_m: tuple[float, float], *, measurement_sd_m: float = DEFAULT_MEASUREMENT_SD_M) -> float`（予測位置に対する観測の新息マハラノビス距離。予測共分散 + 観測雑音の 2×2 innovation 共分散で測る）
  - `update(predicted: KalmanState, z_m: tuple[float, float], *, measurement_sd_m: float = DEFAULT_MEASUREMENT_SD_M) -> KalmanState`

- [x] **Step 1: 失敗するテストを書く** `tests/track/test_kalman.py`

```python
def test_predict_moves_position_by_velocity_times_dt() -> None: ...
def test_predict_grows_the_covariance_monotonically_with_dt() -> None: ...        # 0.5 s → 1.0 s → 2.0 s で位置共分散の対角が単調増加
def test_negative_dt_runs_the_same_mechanism_backwards() -> None: ...             # predict(0.8).predict(-0.8) の pos/vel が元と 1e-9 以内
def test_mahalanobis_is_zero_at_the_predicted_position() -> None: ...
def test_mahalanobis_grows_with_the_innovation() -> None: ...                     # 1 m ずれ < 3 m ずれ
def test_update_pulls_state_towards_the_observation_and_cuts_covariance() -> None: ...
def test_repeated_updates_at_the_same_place_converge_to_it() -> None: ...         # 10回の update で pos が z に 0.05 m 以内
```

- [x] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/track/test_kalman.py -q`
Expected: FAIL（`No module named 'tennis_analytics.track.kalman'`）

- [x] **Step 3: 実装**

標準的な等速モデル（`F = [[I, dt*I], [0, I]]`、離散時間加速度白過程の Q）。閉形式で4×4を扱う。リポジトリに状態オブジェクトの可変ミュータブル状態を残さない（`frozen`）。

- [x] **Step 4: 実行して成功を確認 → ruff**

Run: `uv run pytest tests/track/test_kalman.py -q && uv run ruff check src tests scripts`
Expected: PASS、クリーン

- [x] **Step 5: Commit**

```bash
git add src/tennis_analytics/track/kalman.py tests/track/test_kalman.py
git commit -m "feat(track): add court-plane constant-velocity kalman in seconds"
```

---

### Task 5: 外観距離関数 `track/features.py`

**Files:**
- Create: `src/tennis_analytics/track/features.py`
- Create: `tests/track/test_features.py`

**Interfaces:**
- Consumes: Task 3 の `AppearanceSample`
- Produces:
  - `NEUTRAL_APPEARANCE_DISTANCE = 0.5`（比較可能な成分が1つもないときの中立値。「同一」「別」を推測で区別しない）
  - `DEFAULT_APPEARANCE_WEIGHTS: Mapping[str, float] = {"shirt": 0.5, "short": 0.5, "shoe": 1.0, "physique": 1.0}`（割当既定。ペア内識別は shoe + 体格が主、設計 §5.6）
  - `TEAM_APPEARANCE_WEIGHTS: Mapping[str, float] = {"shirt": 1.0, "short": 1.0}`（チーム判定はウェア合算、設計 §5.7）
  - `band_hsv_distance(a: tuple[float, float, float] | None, b: tuple[float, float, float] | None) -> float | None`（色相は円周距離 `min(|dh|, 360 - |dh|) / 180`、彩度・明度は絶対差 / 255、比較可能成分の平均。どちらかが `None` なら `None`）
  - `physique_distance(a: AppearanceSample, b: AppearanceSample) -> float | None`（`|Δheight_m| / 0.4` と `|Δwidth_m| / 0.25` をそれぞれ [0,1] に clip した比較可能成分の平均。スケールは暫定定数 `PHYSIQUE_HEIGHT_SCALE_M = 0.4` / `PHYSIQUE_WIDTH_SCALE_M = 0.25`）
  - `appearance_distance(a: AppearanceSample, b: AppearanceSample, *, weights: Mapping[str, float] = DEFAULT_APPEARANCE_WEIGHTS) -> float`（比較可能成分の加重平均を [0,1] に正規化。全部 `None` なら `NEUTRAL_APPEARANCE_DISTANCE`）

- [x] **Step 1: 失敗するテストを書く** `tests/track/test_features.py`

```python
def test_hue_350_and_10_are_close_on_the_circle() -> None: ...      # 0.06 以下（直線差 340/180 = 1.89 にならない）
def test_hue_0_and_180_are_opposite() -> None: ...                   # == 1.0
def test_saturated_violet_differs_from_white() -> None: ...          # 彩度・明度差が効く
def test_missing_band_is_skipped_and_weights_renormalise() -> None: ...   # shoe None でも残りで距離が求まる
def test_two_fully_empty_samples_stay_neutral() -> None: ...         # == 0.5
def test_distance_stays_in_the_unit_interval() -> None: ...
def test_same_heights_score_zero_physique_distance() -> None: ...
def test_height_one_metre_apart_saturates_to_one() -> None: ...
```

- [x] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/track/test_features.py -q`
Expected: FAIL（`No module named 'tennis_analytics.track.features'`）

- [x] **Step 3: 実装**

NaN・None 耐性は「その成分を重みから外して再正規化」で実装し、埋めることだけはしない。

- [x] **Step 4: 実行して成功を確認 → ruff**

Run: `uv run pytest tests/track/test_features.py -q && uv run ruff check src tests scripts`
Expected: PASS、クリーン

- [x] **Step 5: Commit**

```bash
git add src/tennis_analytics/track/features.py tests/track/test_features.py
git commit -m "feat(track): add hsv-circle and physique appearance distances"
```

---

### Task 6: チーム判定 `track/team.py`

**Files:**
- Create: `src/tennis_analytics/track/team.py`
- Create: `tests/track/test_team.py`

**Interfaces:**
- Consumes: Task 5 の `appearance_distance` / `TEAM_APPEARANCE_WEIGHTS`
- Produces:
  - `TEAM_SPLITS: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (((0,1),(2,3)), ((0,2),(1,3)), ((0,3),(1,2)))`（4スロットの2分割3通り全列挙）
  - `TEAM_MARGIN_MIN = 0.15`（暫定。受入前に正解なしの分布を見て確定し、動かしたら受入記録に理由を残す）
  - `@dataclass(frozen=True) class TeamJudgement: team_of_slot: tuple[str, str, str, str]; best_cost: float; margin: float; low_confidence: bool`
  - `judge_teams(samples: Sequence[AppearanceSample], *, margin_min: float = TEAM_MARGIN_MIN) -> TeamJudgement`

コスト定義（設計 §5.7、テストで固定）: 分割ごとに「チーム内ペア距離の和 − チーム間ペア距離の和」を最小化する（距離は `appearance_distance(..., weights=TEAM_APPEARANCE_WEIGHTS)`）。`margin` は最良と次善のコスト差で、`margin < margin_min` なら `low_confidence=True`（全4人が完全同一ウェアの稀なケースの正直な出口）。A/B ラベルの付け方は決定的にする: `TEAM_SPLITS` の最良分割でスロット0の所属組に `"A"`、もう一方に `"B"`。

- [x] **Step 1: 失敗するテストを書く** `tests/track/test_team.py`

```python
def test_two_red_and_two_blue_split_by_colour() -> None: ...
def test_labels_follow_the_slot_zero_rule() -> None: ...             # スロット0の組が "A"
def test_margin_is_the_gap_to_the_second_best() -> None: ...
def test_four_identical_colours_flag_low_confidence() -> None: ...   # low_confidence True。最良分割自体は返す
def test_all_empty_appearances_still_return_a_judgement() -> None: ...  # 例外にしない。low_confidence True
```

- [x] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/track/test_team.py -q`
Expected: FAIL（`No module named 'tennis_analytics.track.team'`）

- [x] **Step 3: 実装**

3分割のループと6ペア距離の事前計算。`len(samples) != 4` は `ValueError`。

- [x] **Step 4: 実行して成功を確認 → ruff**

Run: `uv run pytest tests/track/test_team.py -q && uv run ruff check src tests scripts`
Expected: PASS、クリーン

- [x] **Step 5: Commit**

```bash
git add src/tennis_analytics/track/team.py tests/track/test_team.py
git commit -m "feat(track): judge teams by enumerating the three colour splits"
```

> **実装メモ（Task 6 完了時）**: 実装は人手側の指定インターフェースで確定した。
> 関数は `judge_teams_from_anchor(samples: Sequence[TrackObservation])`（`AppearanceSample` ではなく `TrackObservation` を受け、距離は `team_appearance_distance`）、
> 閾値は `MIN_TEAM_MARGIN = 0.05`、`TeamJudgement` は `team_a_indices` / `team_b_indices` / `within_team_dist` /
> `cross_team_dist` / `score` / `runner_up_score` / `margin` / `confidence`（`"high"` / `"low"`）の8フィールド。
> スコアは分割ごとの「チーム内ペア距離の平均 − チーム間ペア距離の平均」、`margin` は次善スコア − 最良スコア。
> `team_a` はスロット0を含む組で、この点だけ計画書と同じ決定的ルール。
> 後続タスクは読み替えが必要: Task 8 の `judge_teams` → `judge_teams_from_anchor`、`low_confidence` → `confidence == "low"`、
> `TEAM_MARGIN_MIN = 0.15` → `MIN_TEAM_MARGIN = 0.05`。

---

### Task 7: コスト行列とハンガリアン割り当て `track/assoc.py`

**Files:**
- Create: `src/tennis_analytics/track/assoc.py`
- Create: `tests/track/test_assoc.py`

**Interfaces:**
- Consumes: Task 4 の `KalmanState` / `mahalanobis`、Task 3 の `TrackObservation`、Task 5 の `appearance_distance`
- Produces:
  - `POSITION_WEIGHT = 0.6`、`APPEARANCE_WEIGHT = 0.4`（設計 §5.5 の初期値）
  - `MAHALANOBIS_GATE = 4.0`（暫定。受入前に分布を見て確定可）
  - `CROSS_SIDE_PENALTY = 0.2`（異チーム間がネットをまたがない軟性ペナルティ。閘門ではなくコスト加算）
  - `@dataclass(frozen=True) class AssignmentPair: slot_index: int; obs_index: int; position_cost: float; appearance_cost: float; cost: float; margin: float`（`margin` はそのスロット行の次善コスト − 割当コスト。`track_quality.json` の割り当てマージンに使う）
  - `@dataclass(frozen=True) class AssocResult: pairs: tuple[AssignmentPair, ...]; unassigned_obs: tuple[int, ...]; unassigned_slots: tuple[int, ...]`
  - `assign_slots(predicted: Sequence[KalmanState], observations: Sequence[TrackObservation], slot_sides: Sequence[int], *, position_weight: float = POSITION_WEIGHT, appearance_weight: float = APPEARANCE_WEIGHT, gate: float = MAHALANOBIS_GATE, cross_side_penalty: float = CROSS_SIDE_PENALTY) -> AssocResult`

コスト = `position_weight × min(mahalanobis / gate, 1) + appearance_weight × appearance_distance`。`slot_sides[i]` はスロットの予測 y の符号（+1 奥 / −1 手前、未定なら 0）で、観測の y 符号と食い違うペアに `cross_side_penalty` を加える。`mahalanobis > gate` のセルはコスト `1e6`（BIG-M）で行列に入れ、`linear_sum_assignment` 後に対応ペアから除外して `unassigned_obs` / `unassigned_slots` へ落とす。スロット4本固定なので 5人目の観測は必ず unassigned になる。

- [x] **Step 1: 失敗するテストを書く** `tests/track/test_assoc.py`

```python
def test_crossing_targets_keep_their_own_tracks() -> None: ...      # 交差直後で入れ替わり状の観測でも、予測 velocity 込みのマハラノビスで元の ID に付く
def test_appearance_rescues_close_slots() -> None: ...              # 0.3 m 離れで向きが同じ2スロット: 位置のみ(weight 1/0)ならswap、既定重みなら外観で正しく付く
def test_observation_beyond_the_gate_is_unassigned() -> None: ...
def test_fifth_observation_is_left_unassigned() -> None: ...        # 5観測 → 4 pairs + 1 unassigned_obs
def test_one_observation_is_taken_by_only_one_slot() -> None: ...   # 共有 bbox: 2スロットが同一観測を欲しがっても1 pair、もう一方は unassigned_slots
def test_cross_side_moves_pay_a_soft_penalty() -> None: ...         # 反対側スロットのコストが高い。ただし penalty だけではゲート通過は止めない
def test_pair_margin_reports_the_second_best_cost() -> None: ...
```

- [x] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/track/test_assoc.py -q`
Expected: FAIL（`No module named 'tennis_analytics.track.assoc'`）

- [x] **Step 3: 実装**

`scipy.optimize.linear_sum_assignment` は長方形行列も扱えるが、ここでは 4×N。`margin` は行列の行から BIG-M 抜きの生コストで再計算する。

- [x] **Step 4: 実行して成功を確認 → ruff**

Run: `uv run pytest tests/track/test_assoc.py -q && uv run ruff check src tests scripts`
Expected: PASS、クリーン

- [x] **Step 5: Commit**

```bash
git add src/tennis_analytics/track/assoc.py tests/track/test_assoc.py
git commit -m "feat(track): assign slots to observations with hungarian costs and gates"
```

---

### Task 8: コンセンサス初期化 `track/anchor.py`

**Files:**
- Create: `src/tennis_analytics/track/anchor.py`
- Create: `tests/track/test_anchor.py`

**Interfaces:**
- Consumes: Task 3 の `TrackObservation`、Task 6 の `judge_teams`
- Produces:
  - `ANCHOR_WINDOW_S = 1.2`（候補 1.0〜2.0。§8 確定値）、`ANCHOR_STEP_S = 1.0`、`PAIR_SEPARATION_MIN_M = 1.0`
  - `@dataclass(frozen=True) class SlotInit: player_id: int; team: str; pos_m: tuple[float, float]; vel_m_s: tuple[float, float]`
  - `@dataclass(frozen=True) class AnchorFound: start_s: float; end_s: float; centre_s: float; slot_inits: tuple[SlotInit, ...]; colour_consistent: bool`
  - `find_anchor(observations: Sequence[TrackObservation], *, window_s: float = ANCHOR_WINDOW_S, step_s: float = ANCHOR_STEP_S, pair_separation_m: float = PAIR_SEPARATION_MIN_M) -> AnchorFound | None`

アルゴリズム（設計 §5.4。テストで固定する規則）:
1. 観測時刻の min から `step_s` ずつ進める。窓 `[t, t + window_s]` 内の**各観測時刻で圏内観測がちょうど4件**（1人欠けた4人・5人以上は不採用）かつ各時刻で手前2人（`y < 0`）・奥2人（`y > 0`）が分かれ、手前同士・奥同士が y 方向に `pair_separation_m` 以上離れている、を全メッシュで満たす最初の窓をアンカーとする。
2. ID は窓末端のアンカー時刻で手前2人を x 昇順に 1, 2、奥2人を x 昇順に 3, 4。チームは手前ペア `A`・奥ペア `B`。
3. 初速は窓先端から末端の変位 / 窓秒数（メッシュ1点なら `(0.0, 0.0)`）。
4. `colour_consistent`: 窓中央時刻の4人の `AppearanceSample` を `judge_teams` にかけて、最良分割が「手前2人・奥2人」と一致すれば True。不一致でも**初期化は撤回せず** False を返す（§5.4 のフラグ報告）。

後方紐付け（アンカーより前の逆向き走査）は機構を Task 10 の tracker が負の `dt` で担い、このモジュールは窓検出と初期状態だけを作る。

- [x] **Step 1: 失敗するテストを書く** `tests/track/test_anchor.py`

ヘルパーで「t 秒に4人が (x, ∓y) に揃う観測列」を生成する合成観測で検証する。

```python
def test_anchor_waits_for_the_first_stable_four() -> None: ...       # 0〜2 s は3人 → start_s は 2.0 s 付近の最初の安定窓
def test_a_fifth_person_in_the_window_rejects_the_window() -> None: ...
def test_pairs_closer_than_one_metres_are_not_an_anchor() -> None: ...
def test_ids_follow_x_order_within_their_side() -> None: ...         # 手前 x 昇順 → 1, 2。奥 x 昇順 → 3, 4。チームは手前 A・奥 B
def test_velocity_is_the_window_displacement_over_seconds() -> None: ...
def test_mismatched_near_pair_colours_flag_without_rejecting() -> None: ...  # colour_consistent False。start_s は不変
def test_none_when_no_window_ever_aligns() -> None: ...
```

- [x] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/track/test_anchor.py -q`
Expected: FAIL（`No module named 'tennis_analytics.track.anchor'`）

- [x] **Step 3: 実装**

窓内は観測時刻で groupby してから条件評価。候補窓が複数あっても**最初の**安定窓を採用する（決定論）。

- [x] **Step 4: 実行して成功を確認 → ruff**

Run: `uv run pytest tests/track/test_anchor.py -q && uv run ruff check src tests scripts`
Expected: PASS、クリーン

- [x] **Step 5: Commit**

```bash
git add src/tennis_analytics/track/anchor.py tests/track/test_anchor.py
git commit -m "feat(track): find the consensus anchor for delayed initialisation"
```

> **実装メモ（Task 8 完了時）**: 実装は人手側の指定インターフェースで確定した。定数は `ANCHOR_STABILITY_WINDOW_S = 1.2` /
> `ANCHOR_MIN_SEPARATION_Y_M = 1.0`（`ANCHOR_STEP_S` は廃止し、候補窓の始端は観測時刻のみ）。
> `SlotInit` は `slot_id` / `player_id` / `team` / `initial_state`（`KalmanState`。窓末端メッシュの実測位置 +
> 窓先端から末端の変位/経過秒の速度）/ `initial_observation`（`TrackObservation`）の5フィールド。
> `find_anchor` は常に `AnchorResult`（`start_t` / `end_t` / `slots` 4本 / `team_judgement`（`TeamJudgement`）/
> `team_color_match`）を返し、適窓が無い場合は `None` ではなく `AnchorNotFoundError`（`RuntimeError` 派生）を送出する。
> `team_color_match` は窓中央closestのメッシュの4人（スロット順）を `judge_teams_from_anchor` にかけて、
> 分割組が手前/奥の `{0,1}`/`{2,3}` と一致するかを見た結果で、不一致でも初期化は撤回しない。コミットメッセージは
> `feat(track): add consensus window anchor initialization`。
> 後続タスクの読み替えが必要: Task 9 の `slots_from_anchor` は上記形の `SlotInit` を受け `initial_state` をそのまま採用、
> Task 10 の `run_tracking` は `AnchorNotFound(ValueError)` 新設ではなく `anchor.AnchorNotFoundError` の再利用を推奨
> （採用可否は Task 10 着手時に人間側が決める）。

---

### Task 9: 4スロット状態機 `track/slots.py`

**Files:**
- Create: `src/tennis_analytics/track/slots.py`
- Create: `tests/track/test_slots.py`

**Interfaces:**
- Consumes: Task 4 のカルマン一式、Task 7 の `AssocResult` / `AssignmentPair`、Task 3 の `TrackObservation`、Task 5 の `appearance_distance`、Task 8 の `SlotInit`
- Produces:
  - `STATE_TRACKED = "tracked"`、`STATE_PREDICTED = "predicted"`、`STATE_LOST = "lost"`
  - `PREDICT_MAX_S = 1.6`（候補 1.5〜2.0。§8 確定値）、`AMBIGUITY_MARGIN = 0.15`（§8 確定値）、`REAPPEAR_APPEARANCE_MAX = 0.35`（再出現の「外観距離が十分近い」暫定上限）、`SWITCH_WINDOW_S = 60.0`
  - `@dataclass class Slot: player_id: int; team: str; state: str; kalman: KalmanState; predicted_for_s: float; confidence: float; ambiguous_with: int | None = None`
  - `slots_from_anchor(inits: Sequence[SlotInit]) -> list[Slot]`（状態は `tracked`、`predicted_for_s = 0.0`、`confidence = 1.0`）
  - `advance(slots: list[Slot], dt_s: float, *, process_noise_sd_m: float = DEFAULT_PROCESS_NOISE_SD_M) -> None` — 全スロットを予測し、`tracked` / `predicted` だったものは `predicted` に落として `predicted_for_s += dt_s`。`PREDICT_MAX_S` 超で `lost` 遷移（**速度予測を破棄** = 速度 0 の状態に再構成し `predicted_for_s = 0.0`）。`lost` は予測しない
  - `apply_assignment(slots: list[Slot], result: AssocResult, observations: Sequence[TrackObservation], *, ambiguity_margin: float = AMBIGUITY_MARGIN) -> None` — 割当ペアを `update` で `tracked` にし、`confidence = obs.contact_conf × obs.confidence × max(0.0, 1.0 − pair.margin)`。ペアの `margin` が `ambiguity_margin` 未満で、競合相手が**同一チーム**のスロットなら `ambiguous_with` を相手 ID に設定し confidence を 0.5 倍する（お揃いペアのあいまいは位置が救えても立てない）
  - `@dataclass(frozen=True) class Reacquisition: player_id: int; obs_index: int; confident: bool; basis: str; confidence: float`
  - `reacquire(slots: list[Slot], unassigned: Sequence[TrackObservation], *, gate: float = MAHALANOBIS_GATE, appearance_max: float = REAPPEAR_APPEARANCE_MAX) -> list[Reacquisition]` — `lost` スロットへの再出現。3条件（ゲート内・外観距離 < `appearance_max`・同一チームの生存スロットと競合しない）を全て満たして同じ ID に `tracked` 復帰 → `confident=True, basis="gate+appearance+team"`。1つでも欠ければ**空いている `lost` スロットへの暫定再割当**として扱い、根拠と低信頼を残す（`confident=False, basis="provisional:<欠けた条件>"`、`confidence = 0.4`）
  - `@dataclass(frozen=True) class SwitchEvent: start_s: float; end_s: float`
  - `detect_end_switch(history: Sequence[tuple[float, Mapping[int, float]]], *, window_s: float = SWITCH_WINDOW_S) -> SwitchEvent | None` — history はメッシュごとの (t, {player_id: y_m}) 列。4スロット全員の y 符号が `window_s` 以内に反転していたら交代事象（1事象/反転グループ）として返す

共有観測（1つの観測が2人を覆す区間）は Task 7 の一対一性で1スロットだけが更新され、もう一方は `predicted` のままになる — 「1人分の観測で2人の実測を捏造しない」はこれで担保されることをテストで示す。

- [x] **Step 1: 失敗するテストを書く** `tests/track/test_slots.py`

```python
def test_lost_after_predict_max_seconds_without_observation() -> None: ...   # 1.5 s では predicted、1.7 s 累積で lost
def test_lost_discards_the_velocity_prediction() -> None: ...                # lost 後 kalman.vel == (0, 0) で位置は保持
def test_tracked_confidence_is_observation_confidence_scaled_by_margin() -> None: ...
def test_shared_observation_updates_one_slot_and_leaves_the_other_predicted() -> None: ...  # unassigned_slots 側の pos は予測値のまま
def test_reappearance_with_all_three_conditions_keeps_the_id() -> None: ...  # confident=True
def test_reappearance_with_far_appearance_is_provisional_and_low_confidence() -> None: ...  # confident=False、basis に欠けた条件
def test_same_team_conflict_blocks_direct_return() -> None: ...              # 同チームスロットが同じ観測に既に近い → 復帰ではなく暫定
def test_ambiguous_pair_below_margin_sets_the_flag() -> None: ...            # ambiguous_with と confidence 減衰。異チーム間では立たない
def test_all_four_crossing_y_zero_within_60_s_is_a_switch_event() -> None: ...
def test_two_crossers_alone_are_not_a_switch_event() -> None: ...
```

- [x] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/track/test_slots.py -q`
Expected: FAIL（`No module named 'tennis_analytics.track.slots'`）

- [x] **Step 3: 実装**

`advance` と `apply_assignment` の呼び出し順は tracker 側が担う（予測 → 割当 → 超過で lost）。数値はテストに使う合成座標で先に決め、後から動かす場合は Global Constraints の記録義務に従う。

- [x] **Step 4: 実行して成功を確認 → ruff**

Run: `uv run pytest tests/track/test_slots.py -q && uv run ruff check src tests scripts`
Expected: PASS、クリーン

- [x] **Step 5: Commit**

```bash
git add src/tennis_analytics/track/slots.py tests/track/test_slots.py
git commit -m "feat(track): manage four slots through occlusion, loss and side changes"
```

> **実装メモ（Task 9 完了時）**: 実装は人手側の指定インターフェースで確定した（本節本文の `Slot` / `advance` / `predicted_for_s` /
> `Reacquisition` / `SwitchEvent` は使わない）。`PlayerSlot` は `slot_id` / `player_id` / `team` / `state`（`KalmanState`）/
> `track_state` / `time_since_update_s` / `last_observation` / `confidence` / `ambiguous_with` の9フィールド。
> 関数は `slots_from_anchor(inits)` / `advance_slots(slots, dt_s, *, process_noise_sd)` / `apply_assignment(slots, observations, assignment)` /
> `reacquire_lost_slots(slots, unassigned_obs, observations, *, margin)` / `detect_end_switch(y_histories, window_s, *, step_s)` で、
> **すべて新しい list を返し、渡されたスロットは変更しない**（本文の `-> None` の破壊的更新ではない）。
> `advance_slots` は `lost` を一切予測せず、`tracked`/`predicted` を `predicted` に落として `time_since_update_s += abs(dt_s)`。
> `PREDICT_MAX_S` 超で `lost` に遷移し速度を破棄する（位置は保持）。`time_since_update_s` は lost 後もリセットしない
> （最後に実測してからいつ経ったかの記録は、出力側の confidence 減衰が使うので正直に残す）。負 `dt_s` では位置を巻き戻し、
> 経過時間は正方向と同じだけ積む。
> あいまい判定は2箇所に入れる。`apply_assignment` は Task 7 の `AssignmentResult.costs` を読み、**同一チームの競合スロットとの
> コスト差**が `AMBIGUITY_SCORE_MARGIN` 未満なら `ambiguous_with` に相手 `player_id` を立てて confidence を半減する
> （異チーム間はウェア色で解けているので立たない）。`reacquire_lost_slots` は lost スロット × 未割当観測をスコア
> （位置 0.5 + ペア内外観 0.5、`DEFAULT_MAHALANOBIS_GATE` 外は 0）でハンガリアン一対一配分し、同一チームの最多得点スロットと
> margin 以内なら `ambiguous_with`、外観距離が `REAPPEAR_APPEARANCE_MAX`（0.35・§9 暫定）を超える場合は暫定として半減する。
> 同チームの**生存**スロットが「この mesh のどの観測よりもその観測を必要としている」ときは復帰させず lost のまま置く
> （生存者の実測を失踪者の証拠に転用しない）。
> `detect_end_switch` は bool を返す（事象区間は Task 10 で組み立ててよい）。y 履歴は共通グリッドの列なので、`step_s`
> （既定 `HISTORY_STEP_S = 1/30`）で秒へ換算し、60 s 窓はサンプリングレートに依存しない。4人に満たない・誰かが一度も横切らない
> 場合は False。
> Task 10 への読み替え: 復帰記録（`quality.reacquisitions`）と `switch_events` の区間は slots.py が返さないので、tracker 側が
> 状態遷移と `detect_end_switch` の結果から作る。コミットメッセージは
> `feat(track): add four-slot state machine with reacquisition and ambiguity gating`。

---

### Task 10: 追跡オーケストレーションと出力 `track/tracker.py`・`track/output.py`・`scripts/track_players.py`

**Files:**
- Create: `src/tennis_analytics/track/tracker.py`
- Create: `src/tennis_analytics/track/output.py`
- Create: `scripts/track_players.py`
- Create: `tests/track/test_tracker.py`
- Create: `tests/track/test_output.py`
- Create: `tests/test_track_players_script.py`

**Interfaces:**
- Consumes: Task 3〜9 のすべて（`load_observations`、`filter_court_zone`、カルマン一式、`assign_slots`、`find_anchor`、スロット状態機一式）
- Produces（tracker.py）:
  - `OUTPUT_STEP_S = 1.0 / 30.0`（§8 確定の既定タイムライン: 30fps 相当秒グリッド）
  - `class AnchorNotFound(ValueError)`（アンカーが見つからない動画は失敗を返す。無理な初期化をしない）
  - `@dataclass(frozen=True) class TrackPoint: player_id: int; team: str; state: str; x_m: float | None; y_m: float | None; confidence: float`（`lost` は `x_m = y_m = None`）
  - `@dataclass(frozen=True) class TrackFrame: t_s: float; points: tuple[TrackPoint, ...]`（常に4人ぶん）
  - `@dataclass(frozen=True) class TrackingResult: frames: tuple[TrackFrame, ...]; quality: dict`
  - `run_tracking(observations: Sequence[TrackObservation], *, output_step_s: float = OUTPUT_STEP_S) -> TrackingResult`
- Produces（output.py）:
  - `PLAYERS_CSV_HEADER = "t,player_id,team,x_m,y_m,confidence,track_state"`
  - `write_players_csv(result: TrackingResult, path: Path) -> None`（`lost` 行は `x_m`/`y_m` を空欄にする）
  - `write_track_quality(result: TrackingResult, path: Path) -> None`（`json.dump`、`ensure_ascii=False`、`indent=2`）
- Produces（CLI）:

```
--observations PATH     必須（observations.csv）
--video PATH            必須（probe による語幹と尺のためだけ。フレームは開かない）
--out DIR               既定 results/s3/final → <out>/<動画語幹>/players.csv + track_quality.json
--output-step-s FLOAT   既定 1/30
```

`run_tracking` の流れ: `filter_court_zone` → `find_anchor`（無ければ `AnchorNotFound`）→ アンカーの `slot_inits` から `slots_from_anchor` → **アンカー末端から動画末尾まで正方向**（メッシュ間隔 = 観測時刻差分。`advance` → `assign_slots` → `apply_assignment` → 超過 lost → 再出現 `reacquire`）、**アンカー始端から動画開始まで負の dt で逆向き走査**（`advance(slots, -dt)`。設計 §9 の「同じ機構を回す」実装）。時系列は走査後に昇順へ整列。エンド交代はメッシュごとの y 履歴を `detect_end_switch` に渡して判定し、検出区間では過程雑音を一時的に `2 × DEFAULT_PROCESS_NOISE_SD_M` に緩める（§5.6-4「交代の発着地では位置予測を緩める」）。`quality` dict は設計 §5.8 の sidecar 内容: `anchor`（窓と色整合フラグ）、`team`（`TeamJudgement` の dict）、`ambiguous_intervals`（`ambiguous_with` が立っていた区間: どの2つがいつからいつまで）、`lost_intervals`、`reacquisitions`、`switch_events`、`zone_report`（圏外観測件数と未割当観測件数。第5の人物の別欄報告）、`no_contact_count`。

出力グリッド（`output_step_s`）ごとの行は、最も近いメッシュ時刻の各スロット状態をカルマン予測で伸ばして書く: `tracked` は実測更新後状態、`predicted` は予測状態（confidence はメッシュ間隔に比例して減衰させ、実測より必ず低くする）、`lost` は座標空。

- [x] **Step 1: 失敗するテストを書く** `tests/track/test_output.py`

```python
def test_players_csv_has_the_seven_column_contract(tmp_path: Path) -> None: ...
def test_lost_rows_leave_both_coordinates_empty(tmp_path: Path) -> None: ...      # team と player_id は埋めたまま
def test_track_quality_round_trips_as_json(tmp_path: Path) -> None: ...
```

- [x] **Step 2: 実行して失敗を確認 → `output.py` を実装 → 成功を確認**

Run: `uv run pytest tests/track/test_output.py -q`
Expected: 実装前 FAIL、実装後 PASS

- [x] **Step 3: 失敗するテストを書く** `tests/track/test_tracker.py`

合成シーケンスの決定論的統合テスト。ヘルパーで「15 Hz メッシュに4人の観測（直線走行・交差・共有観測・欠損・y=0 横断・お揃い外観）を置く」関数を作る。シーケンス生成と `run_tracking` は同じ入力から毎回同じ結果になる。

```python
def test_straight_runners_keep_ids_through_a_crossing() -> None: ...
def test_full_occlusion_predicts_then_returns_the_same_id() -> None: ...          # 0.8 s の共有観測区間: 被った側は predicted、再出現で同 ID 復帰
def test_end_switch_keeps_ids_and_teams_across_y_zero() -> None: ...              # 全員が 40 s 以内に y=0 横断 → switch_events に1件。ID・チーム不変
def test_identical_uniforms_report_ambiguity_not_a_forced_swap() -> None: ...     # 4人同色: quality のあいまい区間が立ち、断定による ID 入替が起きない
def test_late_four_reappear_before_the_anchor_as_lost() -> None: ...              # アンカー前区間は lost 行（後方紐付けで紐付いた部分は tracked）
def test_anchor_not_found_raises() -> None: ...                                    # 3人しか揃わない動画は AnchorNotFound
def test_fifth_person_never_occupies_a_slot_and_is_reported() -> None: ...        # 審判観測は quality.zone_report の別欄数に入る
def test_two_runs_produce_the_identical_csv() -> None: ...                          # 同一入力で quality・frames が完全一致（決定論）
def test_track_package_never_opens_videos_or_calibration_matrices() -> None: ...   # track/ 配下の AST 走査: VideoCapture / io.video / court.calibration / video.shots の import が無い
```

- [x] **Step 4: 実行して失敗を確認 → `tracker.py` を実装 → 成功を確認**

Run: `uv run pytest tests/track/test_tracker.py -q`
Expected: 実装前 FAIL、実装後 PASS

- [x] **Step 5: 失敗するテストを書く** `tests/test_track_players_script.py`

Task 2 と同じ合成 `observations.csv` を tmp に書き、`subprocess` で CLI を回す。

```python
def test_script_writes_players_and_quality(tmp_path: Path) -> None: ...
def test_csv_header_matches_the_contract(tmp_path: Path) -> None: ...
def test_anchor_missing_exits_nonzero_with_the_reason(tmp_path: Path) -> None: ...
```

- [x] **Step 6: 実行して失敗を確認 → `scripts/track_players.py` を実装 → 成功を確認 → ruff と全体**

Run: `uv run pytest tests/test_track_players_script.py -q && uv run ruff check src tests scripts && uv run pytest -q`
Expected: 新規 PASS・既存維持・ruff クリーン

- [x] **Step 7: Commit**

```bash
git add src/tennis_analytics/track tests/track scripts/track_players.py tests/test_track_players_script.py
git commit -m "feat(track): orchestrate four-track tracking into players.csv"
```

---

### Task 11: トラック正解の読み書き・手順書・付与ツール `track/annotation.py`

**Files:**
- Create: `src/tennis_analytics/track/annotation.py`
- Create: `scripts/annotate_tracks.py`
- Create: `scripts/annotate_tracks_gui.py`
- Create: `docs/annotation-guide-tracks.md`（日本語）
- Modify: `docs/annotation-guide.md`（先頭にトラック正解手順への導線を1行追加。既存手順は書き換えない）
- Create: `tests/track/test_annotation.py`
- Create: `tests/test_annotate_tracks_script.py`

**Interfaces:**
- Consumes: `tennis_analytics.pose.shot_calibration.calibration_for_time`（`--time` が静止ショット内かの警告に使う）
- Produces（annotation.py。JSON のキーは設計 §7.1 と同じ `t` / `start_t` / `end_t` / `labels` 等）:
  - `@dataclass(frozen=True) class TrackSamplePlayer: label: str; team: str; contact_px: tuple[float, float] | None; visible: bool`
  - `@dataclass(frozen=True) class TrackSample: t_s: float; players: tuple[TrackSamplePlayer, ...]`
  - `@dataclass(frozen=True) class OcclusionMark: start_s: float; end_s: float; player_label: str; kind: str; note: str = ""`（`kind` は `player_overlap` / `foreground`）
  - `@dataclass(frozen=True) class SwitchMark: t_s: float; labels: tuple[str, ...]; evidence: str = ""`
  - `@dataclass(frozen=True) class TrackAnnotation: video: str; image_shape: tuple[int, int]; note: str; samples: tuple[TrackSample, ...]; occlusions: tuple[OcclusionMark, ...]; switch_events: tuple[SwitchMark, ...]`
  - `save_track_annotation(ann: TrackAnnotation, path: Path) -> None` / `load_track_annotation(path: Path) -> TrackAnnotation`
- Produces（CLI）:

```
--video PATH --time FLOAT   1サンプル追加。points なしなら occlusion/switch マークのみ
--points TEXT               "1:x,y;2:x,y|3:|4:x,y"（選手は |、見えない人は : の後が空）
--teams TEXT                "1=A,2=A,3=B,4=B"（ファイル初回のみ必須。以降は既存ファイルから引き継ぎ）
--add-occlusion TEXT        "start,end,label,kind"
--add-switch TEXT           "t;1,2;目視根拠メモ"
--out DIR                   既定 datasets/annotations/tracks → <out>/<動画語幹>.json
--cache-dir DIR             既定 results/s2/shot_calibration
```

検証は save / load 両方の `_validate` に集約し、壊れたファイルは書き出し時点で弾く（S2 §6.4 の方針）: 1サンプルに4人ぶんの label・重複なし・team は A/B・`visible` な人は `contact_px` が画像内・`visible: false` はクリック不要・`start_t < end_t`・サンプル時刻は重複なし昇順・`kind` は許可値のいずれか。`image_shape` は設計 §7.1 のキーに加えなかった**書式拡張**で、「画像内」検査を可能にするためのもの（feet 正解 `image_shape` の前例に従い、CLI が `probe` から埋める）。`--time` が静止ショット外・非高信頼のときは **警告を出して続行**する（`annotate_feet.py` と同じ。測定区間への混入は Task 12 の測定側で除外する）。GUI版 `annotate_tracks_gui.py` は `annotate_feet_gui.py` と同じ使い捨てスニペット様式（自動テストなし。手順書に埋める使い方も S2 に倣い、リポジトリに置くのは既存 `annotate_feet_gui.py` と同じ扱いで可）。

- [x] **Step 1: 失敗するテストを書く** `tests/track/test_annotation.py`

```python
def test_round_trip_keeps_samples_occlusions_and_switches(tmp_path: Path) -> None: ...
def test_three_players_in_one_sample_are_rejected(tmp_path: Path) -> None: ...
def test_duplicate_labels_are_rejected(tmp_path: Path) -> None: ...
def test_unknown_team_is_rejected(tmp_path: Path) -> None: ...
def test_contact_outside_the_image_is_rejected(tmp_path: Path) -> None: ...
def test_invisible_player_needs_no_contact(tmp_path: Path) -> None: ...
def test_backwards_occlusion_interval_is_rejected(tmp_path: Path) -> None: ...
def test_unknown_kind_is_rejected(tmp_path: Path) -> None: ...
def test_duplicate_sample_times_are_rejected(tmp_path: Path) -> None: ...
```

- [x] **Step 2: 実行して失敗を確認 → `annotation.py` を実装 → 成功を確認**

Run: `uv run pytest tests/track/test_annotation.py -q`
Expected: 実装前 FAIL、実装後 PASS

- [x] **Step 3: 手順書を書く** `docs/annotation-guide-tracks.md`

`docs/annotation-guide.md` と同じ体裁で次を含む（日本語）: label 1〜4 は**アンカーフレーム（4人が手前2・奥2に揃った時刻）で手前→奥・x 昇順の順に人が決め、動画全体で動かさない**／接地位置の定義は feet 正解と同じ（2足の靴底の接地点の中点）／サンプルは静止ショット内を既定15秒間隔 + 遮蔽・交代事象の前後に追加（`sample1` 全編で約100件×4人、人が1〜2時間/本で付く量）／遮蔽印は「1人の接地位置が人・前景で視認不能になった区間」で `kind` 2種の使い分け／`switch_events` はオーバーレイ目視の疑い印で**相互チェック専用**（主計測にしない理由 = モデル出力を見る正解は循環になる）／GUI ピック → `annotate_tracks.py` のコマンド例／`load_track_annotation` で読み戻して確認する締めの文。`docs/annotation-guide.md` 冒頭に導線1行。

- [x] **Step 4: 失敗するテストを書く** `tests/test_annotate_tracks_script.py`

Task 2 と同じ合成静止動画 + `cache_dir` プリプレイス様式で `subprocess` 実行する。

```python
def test_script_appends_one_sample(tmp_path: Path) -> None: ...                  # 2回目の実行で samples が2件にマージされる
def test_first_run_requires_teams(tmp_path: Path) -> None: ...                   # 終了コード非0、stdout に "teams"
def test_static_shot_outside_warns_but_writes(tmp_path: Path) -> None: ...       # 警告文言 + ファイルは書かれている
def test_occlusion_and_switch_flags_append(tmp_path: Path) -> None: ...
def test_broken_points_string_is_refused(tmp_path: Path) -> None: ...
```

- [x] **Step 5: 実行して失敗を確認 → `scripts/annotate_tracks.py`（と GUI）を実装 → 成功を確認 → ruff**

Run: `uv run pytest tests/test_annotate_tracks_script.py -q && uv run ruff check src tests scripts`
Expected: PASS、クリーン

- [ ] **Step 6: 人に引き渡す（待ち点）**

手順書どおり人が正解を `datasets/annotations/tracks/` に置くまで、Task 13 の Step 5 以降は動けない。**ここで一度人に報告し、ラベル付けを待つ**（`sample2` の25.5 s に遮蔽20件が物理的に載らない見込み。載るだけ付けて判定単位を人に明示承認してもらう段取りもこのときに伝える — 設計 §8）。

- [x] **Step 7: ruff と全体 → Commit**

```bash
uv run pytest -q && uv run ruff check src tests scripts
git add src/tennis_analytics/track/annotation.py scripts/annotate_tracks.py scripts/annotate_tracks_gui.py docs/annotation-guide.md docs/annotation-guide-tracks.md tests/
git commit -m "feat(track): add track ground-truth format, guide and picker"
```

> **実装メモ（Task 11 完了時）**: dataclass 名・JSON キーは本文のインターフェースどおり
> （`TrackSamplePlayer` / `TrackSample` / `OcclusionMark` / `SwitchMark` / `TrackAnnotation`、
> `t` / `start_t` / `end_t` / `player_label` / `labels`）で、`image_shape` だけが書式拡張。
> 検証失敗は `AnnotationFileError(ValueError)` に集約した（`observation.py` の
> `ObservationFileError` に倣い、CLI はこれを `SystemExit` に変換する）。
> ラベル固定の担保として、①サンプルどうしの label 集合一致、②遮蔽・入れ替わり印のラベルは
> サンプルに現れるものだけ、を検証に入れる（サンプル未作成＝印のみのファイルでは②を照合しない）。
> CLI の追加挙動: 同じ `--time` の再実行はそのサンプルを**置き換え**（stdout に `replaced`）、
> 印は同一内容の再実行で重複しない。既存ファイルの `video` / `image_shape` が引数と違えば拒否。
> `--points` は `|` 区切り（手打ちに配慮し `;` も許容）、ファイルの note は `--note` で書く。
> 静止ショット外・非高信頼の `--time` は警告のみで継続（`calibration_for_time(..., use_drift=False)`）。
> `tests/track/__init__.py` を追加（`tests/court/test_annotation.py` とモジュール名が衝突するため。
> Task 12 の `tests/track/test_evaluate.py` も `tests/pose/test_evaluate.py` と衝突するので、これで救われる）。
> **未実装**: `scripts/annotate_tracks_gui.py`（Step 5 の「と GUI」）。手順書は使い捨てスニペット
> （手順2の `/tmp/pick_tracks.py`）でピックする構成にしてあり、GUI スクリプトへの参照はない。
> 人が常設 GUI を望むなら別途コミットで足す。

---

### Task 12: S3 評価器 `track/evaluate.py` と受入 CLI `scripts/evaluate_tracking.py`

**Files:**
- Create: `src/tennis_analytics/track/evaluate.py`
- Create: `scripts/evaluate_tracking.py`
- Create: `tests/track/test_evaluate.py`
- Create: `tests/test_evaluate_tracking_script.py`

**Interfaces:**
- Consumes: Task 11 の `TrackAnnotation`、Task 10 の `TrackFrame`（CLI は players.csv を読んで再構築）、`scipy.optimize.linear_sum_assignment`。オーバーレイは `viz.overlay.draw_court_overlay` と `PLAYER_COLOURS` を再利用（`player_id − 1` で引く）
- Produces（track/evaluate.py。設計 §7.2 の4基準をテストで固定）:
  - `SWAPS_PER_10MIN_MAX = 2.0`、`TEAM_ACCURACY_MIN = 0.99`、`COVERAGE_MIN = 0.95`、`OCCLUSION_RECOVERY_MIN = 0.90`、`MATCH_GATE_M = 1.5`（§8 確定値）、`REACQUIRE_AFTER_S = 2.0`
  - `@dataclass(frozen=True) class TrackVideoSummary: video: str; measured_span_s: float; swap_count: int; swaps_per_10min: float; team_accuracy: float; coverage: float; occlusion_total: int; occlusion_recovered: int; occlusion_recovery: float; label_to_team: dict[str, str]; switch_mark_misses: tuple[float, ...]; skipped_times: tuple[tuple[float, str], ...]`
  - `measure(annotation: TrackAnnotation, frames: Sequence[TrackFrame], *, measured_spans_s: Sequence[tuple[float, float]], contact_to_m: Callable[[float, tuple[float, float]], tuple[float, float] | None]) -> TrackVideoSummary`
  - `passes(summary: TrackVideoSummary) -> bool`（4基準の論理積。`occlusion_total == 0` は False。判定単位が動画20件の前提が崩れる case は受入記録で人が承認するまで PASS にしない）
- Produces（CLI）:

```
--video PATH            必須（正解 JSON と校正・ショット引き当てに使う。オーバーレイのフレーム読みはここだけ）
--players PATH          必須（track_players.py の出力 players.csv）
--annotations DIR       既定 datasets/annotations/tracks
--out DIR               既定 results/s3/final → <out>/<語幹>/metrics.json + オーバーレイ PNG
--cache-dir DIR         既定 results/s2/shot_calibration
```

測定規則（§7.2 のとおり。`contact_to_m` は CLI が `calibration_at` で注入し、モジュール側は動画に依存しない）: 各サンプル時刻で `tracked` のトラック位置と正解メートル位置をハンガリアン一対一対応（ゲート 1.5 m）。入れ替わり = label ごとの「対応 `player_id`」系列で、**連続する有効対応の間**の ID 変化を1件と数え、対応付かなかったギャップをまたぐ変化は1件に丸める。総数を「測定区間（秒）/ 600」で除した10分あたり回数が ≤ 2 で合格。チーム正答は有効対応（`tracked`）のうちトラックの `team` が正解チームと一致する割合で、label→A/B 対応はサンプル全体の**多数決で一度だけ**決める。カバレッジは `visible: true` のサンプル時刻のうち `tracked`/`predicted` が付いている割合。遮蔽再現は `start_t` 直前の有効対応 ID が `end_t` 後2 s以内の有効対応でも同じなら再現、区間内に有効対応が無い遮蔽は失敗に数える。`switch_events` は人のマーク時刻 ±2 s に自動数え上げの変化があることを確認し、食い違いは `switch_mark_misses` に入れる（受入記録に原因と並べて書く）。`skipped_times` は測定区間（高信頼ショットの和集合）外のサンプル時刻と理由。

- [ ] **Step 1: 失敗するテストを書く** `tests/track/test_evaluate.py`

```python
def test_swap_counts_once_across_a_matching_gap() -> None: ...
def test_swaps_are_normalised_per_ten_minutes() -> None: ...          # 25.5 s 区間で入れ替わり1件 → 2.35回/10分 → passes False（sample2 の実質許容0件の確認）
def test_label_team_map_is_the_majority_vote() -> None: ...
def test_team_accuracy_only_counts_tracked_matches() -> None: ...
def test_visible_player_without_track_lowers_coverage() -> None: ...
def test_gate_rejects_a_two_metre_match() -> None: ...                 # 1.5 m を超えたら対応なし
def test_occlusion_id_returning_within_2_s_counts_recovered() -> None: ...
def test_occlusion_without_any_match_after_end_is_a_miss() -> None: ...
def test_sample_outside_the_high_shots_is_skipped_not_counted() -> None: ...
def test_switch_mark_without_auto_detection_lands_in_misses() -> None: ...
def test_passes_requires_all_four_criteria() -> None: ...
```

- [ ] **Step 2: 実行して失敗を確認 → `track/evaluate.py` を実装 → 成功を確認**

Run: `uv run pytest tests/track/test_evaluate.py -q`
Expected: 実装前 FAIL、実装後 PASS

- [ ] **Step 3: 失敗するテストを書く** `tests/test_evaluate_tracking_script.py`

tmp に `players.csv`（Task 10 の CLI か `write_players_csv` で合成）と正解 JSON（Task 11 の `save_track_annotation` で合成）を置き、`cache_dir` には既知の高信頼 `Calibration` をプリプレイスして `subprocess` 実行する。

```python
def test_script_writes_metrics_and_overlays(tmp_path: Path) -> None: ...          # metrics.json のキーとサンプル時刻分のオーバーレイ PNG
def test_all_pass_stub_exits_zero_and_a_swap_run_exits_one(tmp_path: Path) -> None: ...
def test_metrics_include_switch_mark_misses_list(tmp_path: Path) -> None: ...
def test_annotation_for_another_video_is_refused(tmp_path: Path) -> None: ...     # JSON の video と --video 不一致
```

- [ ] **Step 4: 実行して失敗を確認 → `scripts/evaluate_tracking.py` を実装 → 成功を確認 → ruff と全体**

Run: `uv run pytest tests/test_evaluate_tracking_script.py -q && uv run ruff check src tests scripts && uv run pytest -q`
Expected: 新規 PASS・既存維持・ruff クリーン

オーバーレイ様式: `draw_court_overlay` を敷いたフレームに、各 `TrackFrame` の `tracked`/`predicted` 位置を `PLAYER_COLOURS[player_id - 1]` の円 + `player_id:team` の文字 + `track_state` の印で描く（S2 の A/B/C 状態様式の系譜）。`lost` は描かない（空の座標を「らしさ」で描かない方針の一貫）。

- [ ] **Step 5: Commit**

```bash
git add src/tennis_analytics/track/evaluate.py scripts/evaluate_tracking.py tests/track/test_evaluate.py tests/test_evaluate_tracking_script.py
git commit -m "feat(track): measure the four S3 acceptance criteria"
```

---

### Task 13: 全編派生対応・実動画 4 ラン受入と記録

**Files:**
- Modify: `tests/test_make_30fps_script.py`（全編テストの追加のみ。既存テストは変更しない）
- Modify: `src/tennis_analytics/io/thinning.py` / `scripts/make_30fps.py`（**テストが示せば**修正。現状の実装は窓指定なし = 全編のはずなので、実測で確認してから触る）
- Create: `results/s3/acceptance.md`（日本語。git 管理外）
- Modify: `STATUS.md`（150行以内を保つ）
- Modify: `docs/roadmap.md`（4ラン全合格のときだけ S3 を「完了」にする）

- [ ] **Step 1: 全編派生の失敗テストを書いて確認**

`tests/test_make_30fps_script.py` に `test_full_length_derivation_needs_no_window(tmp_path: Path)`（合成 60fps 120フレーム動画に窓指定なしで `write_thinned_video` を走らせ、60枚・約30 fps と、奇数番号フレームが元の偶数番号フレームに対応することを既存の一致検査ヘルパーで確認）を追加する。Run: `uv run pytest tests/test_make_30fps_script.py -q`。実装が既に全編対応でテストが通るならコードは触らず、テスト追加のコミットだけにする（通ったことのないテストを足した証拠として）。

```bash
uv run ruff check src tests scripts
git add tests/test_make_30fps_script.py
git commit -m "test(io): pin full-length video thinning without a window"
```

- [ ] **Step 2: `sample1` 全編30fps派生版を新調する**

起動前に既存プロセスと GPU 使用量を確認し（`nvidia-smi`）、推論重複がないことを見る（AGENTS ルール）。長い処理は background で走らせる。

```bash
uv run python scripts/make_30fps.py --input datasets/samples/sample1-near-1080p60.mp4 \
  --out datasets/samples/sample1-near-1080p30-full.mp4
```
Expected: 約42,000枚・約30.0 fps が標準出力に出る。既存窓版 `sample1-near-1080p30.mp4`（S2 証跡が参照）とその証跡は**触らない**。`sample2` は既存窓版（78.95〜400.5 s に高信頼ショット2つを含む）をそのまま再利用する。

- [ ] **Step 3: 4ラン分の観測キャッシュをエクスポートする**

```bash
for v in sample1-near-1080p60 sample1-near-1080p30-full sample2-wide-2160p60 sample2-wide-2160p30; do
  uv run python scripts/export_observations.py --video "datasets/samples/$v.mp4" \
    --backend yolo_pose --out results/s3/observations
done
```
Expected: 各 `results/s3/observations/<語幹>/observations.csv` と `export_report.json`。`sample1` 全編は 15 Hz ≈ 21,000枚 × 34〜89 ms ≈ GPU で12〜31分の見込み（background）。GPU 確保に失敗したら CPU（48コア）に落としてよいが、かかった時間とデバイスを報告に書く。**元と派生を観測本数・接地確信度分布で並べた表**（設計 §7.3 の切り分け表。フレームレート由来か画質由来かの一次データ）を `export_report.json` から作って受入記録に載せる。間引きメッシュ一致は Task 2 のテスト済みだが、実動画でも両者の `t` 列が約0.067 s 刻みで揃っていることを実測して受入記録に書く。

- [ ] **Step 4: 4ランの追跡を実行する**

```bash
for v in sample1-near-1080p60 sample1-near-1080p30-full sample2-wide-2160p60 sample2-wide-2160p30; do
  uv run python scripts/track_players.py \
    --observations "results/s3/observations/$v/observations.csv" \
    --video "datasets/samples/$v.mp4" --out results/s3/final
done
```
Expected: 各 `results/s3/final/<語幹>/players.csv` と `track_quality.json`。`AnchorNotFound` が出たら、窓・整列条件・圏内件数を実測値付きで `STATUS.md` に記録してから原因を切り分ける（しきい値を先に触らない）。

- [ ] **Step 5: 人による正解が付くのを待つ（待ち点）**

Task 11 の手順書で `datasets/annotations/tracks/` に正解が置かれてから次へ。`sample2` は遮蔽20件が物理的に載らない見込みなので、載るだけの件数と判定単位を**人に明示承認**してもらう（基準の緩和はしない）。受入前にサンプル間隔（15秒）の重さを人が訴えた場合も、ここで人間と相談して決め、付け終わった後の変更はしない。

- [ ] **Step 6: 4ランの受入検査を回す**

```bash
for v in sample1-near-1080p60 sample1-near-1080p30-full sample2-wide-2160p60 sample2-wide-2160p30; do
  uv run python scripts/evaluate_tracking.py --video "datasets/samples/$v.mp4" \
    --players "results/s3/final/$v/players.csv" --out results/s3/final
done
```
Expected: 各 `<語幹>/metrics.json` とオーバーレイ PNG。1基準でも外れたランは終了コード1。

- [ ] **Step 7: `results/s3/acceptance.md` に記録する**

4ラン × 4基準の実測値（入れ替わり件数と10分あたり換算、チーム正答率、カバレッジ、遮蔽再現 n/n）、`switch_events` の相互チェック結果（食い違いは原因と並べて書く）、測定区間（高信頼ショット和集合）の長さ、元/派生の観測本数と確信度分布比較、あいまい区間と lost 区間の要約、GPU/CPU 別と実行時間、`track_quality.json` の読みどころ。しきい値の緩和・基準の書き換えは書かない。

- [ ] **Step 8: `STATUS.md` を更新してコミットする。判断ゲートを明記**

4ラン全合格なら `docs/roadmap.md` の S3 を「完了」にし、次の「次」を S4 へ回す。いずれかのランが1基準でも未達なら、roadmap は**未完了のまま**、`STATUS.md` に基準別の実測値と推定原因（どの動画のどの区間で、何を根拠に間違えたか）を書き、**設計・実装を変えてよいのはこの記録の後だけ**（AGENTS.md・roadmap 手順5）。その上で人間に提示する次の案は設計 §4 案B: 失敗した基準に対して Ultralytics 内蔵トラッカー（BoT-SORT / ByteTrack）の tracklet を S2 側エクスポートでキャッシュに足し、コスト行列の補助信号として併用する案A との比較検証 — 採用判断は同じ検査での数値比較で行う（推測で決め打ちしない）。

```bash
git add STATUS.md docs/roadmap.md
git commit -m "docs(s3): record the S3 tracking acceptance results"
```

`results/`・`datasets/` はコミットしない。

---

## 完了条件

- `uv run pytest -q` が全件 PASS（既存349件 + 新規）、`uv run ruff check src tests scripts` がクリーン。
- `tests/track/` にモジュール鏡写しのテストが揃い、合成シーケンスの決定論的統合テスト（交差・遮蔽・エンド交代・お揃いユニフォーム・4人揃い遅延出現・決定性）がすべて走っている。
- `src/tennis_analytics/track/` 配下に動画開き・校正行列読みが一切無いことが AST テストで担保されている（S3 純データ追跡の分離）。
- `results/s3/observations/` に4ラン分の観測キャッシュ、`results/s3/final/` に4ラン分の `players.csv`（契約7列）・`track_quality.json`・`metrics.json`・オーバーレイ画像があり、`results/s3/acceptance.md` が4基準の実測値を報告している。
- roadmap の4基準（10分あたり入れ替わり ≤ 2 / チーム正答率 ≥ 0.99 / カバレッジ ≥ 0.95 / 遮蔽再現率 ≥ 0.90）を4ランすべてで満たして S3 を閉じる。未達ランがあれば `STATUS.md` に実測値と推定原因を記録し、案B への切り替え・並べ比較は人間の承認判断で決める（しきい値の事後緩和なし）。
