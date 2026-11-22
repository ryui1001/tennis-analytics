# src/ リファクタリング実装計画（挙動不変の整理）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

作成日: 2026-11-22

**Goal:** `src/tennis_analytics/` の外部挙動を一切変えずに、AGENTS.md ルール（1 モジュール 1 責務・収まる文件大小・公開関数の型注釈）へ戻す。

**Architecture:** リスクの低い順に 3 フェーズで積み上げる。F1 は削除と定数一元化（実質挙動ゼロ変化）、F2 はファイル内関数分割、F3 は `court/solve.py` を公開顔＋候補生成＋リファイン＋計測リーフの 4 モジュールへ分割する。各タスク末尾で全テスト＋ruff が緑であり、どのコミットも単体で checkout して成立する。

**Tech Stack:** Python 3.12（repo venv・uv）、numpy、OpenCV、pytest、ruff。

**Spec:** `docs/superpowers/specs/2026-11-22-src-refactor-design.md` — 各タスクの「シンボル一覧」はこの文書の F1/F2/F3 節に依存する。計画と必ず対で読むこと。

## Global Constraints

- 挙動不変: 公開 API・CLI 出力・JSON キー・数値結果を変えない。担保は各コミット直前の `uv run pytest -q`（全件）と `uv run ruff check .`
- 編集してよいテストは次だけ: 削除関数に付随するテストの削除、移動後の import 行更新、`line_intersection` テストの移設、`test_performance_parity.py` への下限 assert `calls >= 1` 追加（Task 18）。アサーション・期待値の変更は禁止
- `batched.py` ↔ `solve.py` のスカラー/ベクトル二重実装、`lines._canonical` と `homography._normalise_line`、JSON 定型の統合は行わない（Spec ノンゴール）
- 依存パッケージの追加禁止。`datasets/`・アノテーション・受入しきい値に触れない
- src 内に新規循環 import を作らない。例外は `batched.plausible_courts` の遅延 import 1 本のみ（参照先は `solve_candidates` に変更して遅延のまま）
- コミットメッセージ・コード・コメントは英語。`STATUS.md` は日本語
- F2 の対象関数リストは Spec の通り網羅済み。リスト外で新たに「約 50 行超かつ責務混在」を見つけた場合は着手前に報告する
- 実装順は Task 番号順。F2 内（Task 8〜17）は同一ファイル同士の重なりがなければ入れ替え可

## Review Focus

挙動不変リファクタで、各タスクの既存テストが拾いにくい壊し方。各項目は指定タスクのテストで固定する:

1. **スカラー解経路の golden 数値**: F3 移動後も `fit_court` 出力が `tests/court/performance_golden.json` と一致し、かつ monkeypatch された `solve._line_evidence` が実際に呼ばれていること（下限 assert）→ Task 18
2. **角点テンプレートの順序・dtype**: 共有配列の行順（near-left, near-right, far-right, far-left）と `float64` がずれると描画・再投影が黙って狂う → Task 4
3. **confidence のシリアライズ**: 定数化後も `"high"/"low"/"failed"` の文字列が JSON・オーバーレイで不変であること → Task 3
4. **`_match_one` の `id(obs)` 割当**: ループ順序とオブジェクト同一性依存を変えると選手と測定の対応が黙って入れ替わる → Task 10
5. **共有不変配列の in-place 書換**: `COURT_CORNERS_M` を呼び出し側が書き換えると他モジュールの出力に波及する → Task 4

---

### Task 1: 死んだ関数の削除

**Files:**
- Modify: `src/tennis_analytics/court/solve.py`（`_score_candidate` = 361–399 行付近）
- Modify: `src/tennis_analytics/court/homography.py`（`transfer_line`・`point_line_distance` = 末尾 2 関数）
- Test: `tests/court/test_homography.py`（該当 2 テスト `test_transfer_line_maps_court_line_to_image_line`・`test_point_line_distance_is_perpendicular_distance` と import 2 行を削除）

**Interfaces:**
- Consumes: なし
- Produces: なし（削除のみ）

- [ ] **Step 1: 基準の全テストを緑で確認** — Run: `uv run pytest -q` / Expected: 全件 pass
- [ ] **Step 2: 削除適用** — 上記 Files の対象を削除。`grep -rn "_score_candidate\|transfer_line\|point_line_distance" src scripts tests` が空（`__pycache__` 無視）になることを確認
- [ ] **Step 3: 全テスト＋ruff** — Run: `uv run pytest -q && uv run ruff check .` / Expected: pass・clean
- [ ] **Step 4: Commit** — `git commit -am "refactor(court): delete dead solver score candidate and homography helpers"`

### Task 2: `vanishing.py` 廃止（`line_intersection` を `lines.py` へ）

**Files:**
- Delete: `src/tennis_analytics/court/vanishing.py`
- Modify: `src/tennis_analytics/court/lines.py`（`line_intersection` を追加）
- Modify: `src/tennis_analytics/court/solve.py:60`（import 元を `lines` に変更。solve は既に `lines` を import 済み）
- Test: `tests/court/test_vanishing.py` を削除、`line_intersection` の 2 テストは `tests/court/test_lines.py` へ移設（import 元のみ変更）

**Interfaces:**
- Consumes: `lines.InfiniteLine`
- Produces: `lines.line_intersection(a: InfiniteLine, b: InfiniteLine) -> np.ndarray | None`（実装は vanishing.py のものそのまま。関数定義の docstring に「vanishing point 設計は放棄済みのためここが置き場」と英語で 1 行）

- [ ] **Step 1: `line_intersection` を `lines.py` へ移し、上記シグニチャを維持** — `vanishing.py` 削除、`solve.py` とテストの import 更新
- [ ] **Step 2: 全テスト＋ruff** — Expected: pass・clean。`grep -rn "court.vanishing" src scripts tests` が空
- [ ] **Step 3: Commit** — `git commit -am "refactor(court): retire abandoned vanishing module, keep line_intersection in lines"`

### Task 3: confidence を名前定数化

**Files:**
- Modify: `src/tennis_analytics/court/calibration.py`（23 行の `CONFIDENCE_LEVELS` を 3 定数へ。産出箇所 `classify_confidence` と `_failed_calibration` を定数参照に）
- Modify: `src/tennis_analytics/court/evaluation.py`（`"failed"`/`"high"` 直比較 7 箇所: 112・116・135・149・233・235・264 行付近）
- Modify: `src/tennis_analytics/viz/overlay.py`（61・94・101 行付近）
- Test: `tests/court/test_calibration.py` に次を追加

**Interfaces:**
- Produces: `calibration.CONFIDENCE_HIGH: str = "high"`・`calibration.CONFIDENCE_LOW: str = "low"`・`calibration.CONFIDENCE_FAILED: str = "failed"`（`CONFIDENCE_LEVELS` タプルは削除）
- 比較・産出の挙動は文字列同一のまま。`scripts/` 側のリテラル比較はスコープ外（変更しない）

- [ ] **Step 1: 失敗するピンテスト追加** — `tests/court/test_calibration.py`:

```python
def test_confidence_constants_keep_serialized_values() -> None:
    assert (CONFIDENCE_HIGH, CONFIDENCE_LOW, CONFIDENCE_FAILED) == ("high", "low", "failed")
```

  Run: `uv run pytest tests/court/test_calibration.py -q` / Expected: import error で FAIL
- [ ] **Step 2: 定数導入と全比較箇所の置換**（Files に列挙した行。`grep -rn '"high"\|"low"\|"failed"' src` で src 内残存ゼロを確認。docstring 内の語はそのまま可）
- [ ] **Step 3: 全テスト＋ruff** / Expected: pass・clean
- [ ] **Step 4: Commit** — `git commit -am "refactor(court): name the confidence string constants"`

### Task 4: コート 4 角点テンプレートを単一定義へ

**Files:**
- Modify: `src/tennis_analytics/court/geometry.py`（`COURT_CORNERS_M` 追加）
- Modify: `src/tennis_analytics/court/solve.py`・`batched.py`・`calibration.py`・`evaluation.py`・`src/tennis_analytics/viz/overlay.py`（私有 `_COURT_CORNERS`/`_CORNERS_M` を削除し import 化）
- Test: `tests/court/test_geometry.py` に追加

**Interfaces:**
- Produces: `geometry.COURT_CORNERS_M: np.ndarray` — shape `(4, 2)`・`dtype=float`・行順 near-left, near-right, far-right, far-left・読み取り専用共有配列（docstring に order と read-only を明記）。`batched.COURT_CORNERS_H` は共有定義からの派生のまま

- [ ] **Step 1: 失敗するピンテスト追加** — `tests/court/test_geometry.py`:

```python
def test_court_corners_m_template() -> None:
    assert COURT_CORNERS_M.shape == (4, 2)
    assert COURT_CORNERS_M.dtype == np.float64
    assert COURT_CORNERS_M.tolist() == [
        [-HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, -HALF_LENGTH_M],
        [HALF_WIDTH_M, HALF_LENGTH_M],
        [-HALF_WIDTH_M, HALF_LENGTH_M],
    ]
```

  Run: `uv run pytest tests/court/test_geometry.py -q` / Expected: import error で FAIL
- [ ] **Step 2: 実装** — 5 コピーを削除し共有定義へ。`batched.py` の `_samples_with_w(_COURT_CORNERS)` は `_samples_with_w(COURT_CORNERS_M)` に
- [ ] **Step 3: in-place 書換チェック（Review Focus 5）** — 共有配列を使う全呼び出し側で `COURT_CORNERS_M[...] =`・`+=`・cv2 in-place API への直接渡しがないことを grep で確認
- [ ] **Step 4: 全テスト＋ruff** — `grep -rn "_COURT_CORNERS\b\|_CORNERS_M" src` が `COURT_CORNERS_M` の定義と import のみ
- [ ] **Step 5: Commit** — `git commit -am "refactor(court): single court corner template in geometry"`

### Task 5: サンプル定数 40/12 の一元化

**Files:**
- Modify: `src/tennis_analytics/court/geometry.py`（`MARKING_SAMPLES = 40`・`MIN_SAMPLES_INSIDE = 12` を追加。既存の `EVIDENCE_SAMPLES` 系は各モジュールの別名として残す）
- Modify: `src/tennis_analytics/court/solve.py`（`EVIDENCE_SAMPLES` を別名化、295・308 行付近のリテラル `12` を `MIN_SAMPLES_INSIDE` 参照へ）
- Modify: `src/tennis_analytics/court/batched.py`（`EVIDENCE_SAMPLES`・`MIN_INSIDE_SAMPLES` を別名化）
- Modify: `src/tennis_analytics/court/evaluation.py`（`MARKING_EVIDENCE_SAMPLES`・`MIN_MARKING_SAMPLES` を別名化）

**Interfaces:**
- Produces: `geometry.MARKING_SAMPLES: int = 40`・`geometry.MIN_SAMPLES_INSIDE: int = 12`。既存名 `solve.EVIDENCE_SAMPLES`・`batched.EVIDENCE_SAMPLES`・`batched.MIN_INSIDE_SAMPLES`・`evaluation.MARKING_EVIDENCE_SAMPLES`・`evaluation.MIN_MARKING_SAMPLES` は同一値の別名として維持（テストが import する）

- [ ] **Step 1: ピンテスト追加（`tests/court/test_geometry.py`）** — 5 つの別名が `MARKING_SAMPLES`/`MIN_SAMPLES_INSIDE` と同一値であることを assert。Run して import error で FAIL を確認
- [ ] **Step 2: 定義と別名化、リテラル 12 の置換**
- [ ] **Step 3: 全テスト＋ruff** / Expected: pass・clean
- [ ] **Step 4: Commit** — `git commit -am "refactor(court): single source for marking sample constants"`

### Task 6: working gray 変換の共有（motion/drift）

**Files:**
- Modify: `src/tennis_analytics/video/motion.py`（`_to_working_gray` を公開ヘルパへ）
- Modify: `src/tennis_analytics/video/drift.py`（私有 `_to_working_gray` 削除、motion のヘルパを import）

**Interfaces:**
- Produces: `motion.to_working_gray(frame: np.ndarray, target_height: int) -> np.ndarray`（元実装のまま、高さのみ引数化）
- 各呼び出し側の定数（`TARGET_HEIGHT`・`MAX_CORNERS`・`MIN_TRACKS` 8/12・`RANSAC_THRESHOLD_PX` 2.0/1.5）は各モジュールに残す。**値の統合禁止**（同名異値は意図的）

- [ ] **Step 1: ヘルパ化と両モジュールからの使用** — drift の import 方向は `drift → motion`（逆方向の import は作らない）
- [ ] **Step 2: 全テスト＋ruff**（`tests/video/test_motion.py`・`test_drift.py` が無変更で pass すること）
- [ ] **Step 3: Commit** — `git commit -am "refactor(video): share the working-gray downscale helper"`

### Task 7: 型注釈の欠落補完

**Files:**
- Modify: `src/tennis_analytics/court/geometry.py`（`def sample_segment(p0: tuple[float, float], p1: tuple[float, float], n: int) -> np.ndarray`）
- Modify: `src/tennis_analytics/court/homography.py`（`def line_from_points(p0: tuple[float, float], p1: tuple[float, float]) -> np.ndarray`）
- Modify: `src/tennis_analytics/viz/overlay.py`（`_draw_marking` の `line: CourtLine`、`geometry` から import 追加）

**Interfaces:** Consumes/Produces なし（注釈のみ。body 変更禁止）

- [ ] **Step 1: 注釈追加** — 呼び出し側（`CourtLine.p0` 等）が tuple[float, float] であることを callers grep で確認してから型を書く
- [ ] **Step 2: 全テスト＋ruff** / Expected: pass・clean
- [ ] **Step 3: Commit** — `git commit -am "style: complete missing type annotations on public helpers"`

### Task 8: `detect_static_shots` の 2 段分割

**Files:**
- Modify: `src/tennis_analytics/video/shots.py`（147–247 行）

**Interfaces:**
- Produces: 私有 `_measure_series(...) -> 計測系列`（窓計画・fork ワーカー管理・OpenCV スレッド保護・系列縫合）と私有 `_build_shots(系列, ...) -> list[Shot]`（平滑化・stationary 化・`Shot` 構築・trimming）。`detect_static_shots` のシグニチャと戻り値は不変

- [ ] **Step 1: Spec F2 の段切りで私有ヘルパ 2 本へ分割** — multiprocessing pickle 制約で `_measure_window_task` は module 最上位のまま触らない
- [ ] **Step 2: 全テスト＋ruff**（`tests/video/test_shots.py` 無変更で pass）
- [ ] **Step 3: Commit** — `git commit -am "refactor(video): split static shot detection into measure and build stages"`

### Task 9: `drift.py` の重複自己解消

**Files:**
- Modify: `src/tennis_analytics/video/drift.py`

**Interfaces:** 変更なし（`estimate_drift`・`measure_drift_track` の公開シグニチャ不変）

- [ ] **Step 1: `estimate_drift` の中心変位検査（111–118 行付近）を同ファイル `_center_displacement` 呼び出しへ置換**
- [ ] **Step 2: `measure_drift_track` の外れ値除去（190–200 行付近）を私有 `_mark_outliers` へ切り出し**
- [ ] **Step 3: 全テスト＋ruff** → **Step 4: Commit** — `git commit -am "refactor(video): reuse center displacement and extract outlier marking"`

### Task 10: `_match_one` の 3 段分割

**Files:**
- Modify: `src/tennis_analytics/pose/evaluate.py`（`_match_one` 177–266 行）

**Interfaces:** 変更なし（`match_frames` 等の公開 API 不変）。私有ヘルパは形状検証＋候補選別 / 1 対 1 割当選択 / 測定レポート構築の 3 本を目安

**制約（Review Focus 4）:** `id(obs)` を辞書キーに使う箇所（4 箇所）とループ順序はそのまま。オブジェクト同一性の扱いを変えた瞬間に割当結果が黙って変わる

- [ ] **Step 1: 3 段へ分割** — 各段の受け渡し値が元実装と同じ順序・同一オブジェクト参照であることをコメントで示さない（実装がそのもの）
- [ ] **Step 2: 全テスト＋ruff**（`tests/pose/test_evaluate.py`・`tests/test_evaluate_players_script.py` 無変更で pass）
- [ ] **Step 3: Commit** — `git commit -am "refactor(pose): split match-one into select assign and report stages"`

### Task 11: `court/evaluation.py` の分割と表駆動化

**Files:**
- Modify: `src/tennis_analytics/court/evaluation.py`

**Interfaces:** 変更なし（`evaluate_calibration` の戻り値 dict のキー文字列は scripts が読むため不変。`acceptance_verdict` の戻り値も不変）

- [ ] **Step 1: `evaluate_calibration`（67 行）を注釈マッチング部と集計部に分離**（集計は既存の `video_calibration_summary` 等の再利用にならないか確認し、ならないなら私有ヘルパへ）
- [ ] **Step 2: `acceptance_verdict`（56 行）の同一形状判定 6 ブロックを表駆動へ** — 各ブロックの (閾値定数, 判定関数, unmeasured 条件) を並べ、pass/fail/unmeasured の優先順とメッセージ文言を元と同一に保つ
- [ ] **Step 3: 全テスト＋ruff**（`tests/test_acceptance_s1.py`・`test_evaluation_shot.py` 無変更で pass）
- [ ] **Step 4: Commit** — `git commit -am "refactor(court): split evaluate calibration and table-drive the verdict"`

### Task 12: `feet_annotation._validate` のサブ検証分割

**Files:**
- Modify: `src/tennis_analytics/pose/feet_annotation.py`（83–138 行）

**Interfaces:** 変更なし（`_validate` の raise する例外型・メッセージ・発生順を 12 件すべて維持）

- [ ] **Step 1: ヘッダ検証 / ショット窓検証 / プレイヤー別検証 / 接触中点検証の私有サブ関数へ分割**（呼び出し順は元実装の raise 順と一致させる）
- [ ] **Step 2: 全テスト＋ruff**（`tests/pose/test_feet_annotation.py` の例外メッセージ assert 群が無変更で pass）
- [ ] **Step 3: Commit** — `git commit -am "refactor(pose): split feet annotation validation by section"`

### Task 13: `lines.py` — `court_region` 分割と `_Group` dataclass 化

**Files:**
- Modify: `src/tennis_analytics/court/lines.py`（`court_region` 24–79 行、`cluster_collinear` 203–243 行）

**Interfaces:** 変更なし（公開関数群のシグニチャ・戻り値の線群と順序不変）。私有 `_Group` dataclass（`normal_sum` 等を文字列キー dict から移行）

- [ ] **Step 1: `court_region` をシード検出と色相成長＋輪郭充填の 2 私有段へ**
- [ ] **Step 2: `cluster_collinear` のグループ状態を `_Group` dataclass へ** — クラスタ結果（線群・順序・weight）は不変
- [ ] **Step 3: 全テスト＋ruff** → **Step 4: Commit** — `git commit -am "refactor(court): split court region stages and type the collinearity group"`

### Task 14: `bbox_bottom_center` 共有と `detect` の分割

**Files:**
- Modify: `src/tennis_analytics/detect/base.py`（`bbox_bottom_center` 追加）
- Modify: `src/tennis_analytics/detect/yolo_pose.py`（195 行付近と `detect` 51 行の分割）
- Modify: `src/tennis_analytics/pose/evaluate.py`（280 行付近・311–312 行付近の底辺中央式）
- Test: `tests/detect/test_base.py` に追加

**Interfaces:**
- Produces: `base.bbox_bottom_center(bbox_px: tuple[float, float, float, float]) -> tuple[float, float]` — 戻り値 `((x0 + x1) / 2.0, y1)`
- `YoloPoseBackend.detect` の私有ヘルパ化: キー座標のフレーム射影（179–182 行付近）と足首→接地点フォールバック（184–196 行付近）。`detect` の公開シグニチャ・`PersonObservation` の中身は不変

- [ ] **Step 1: 失敗するピンテスト追加**（`tests/detect/test_base.py`）:

```python
def test_bbox_bottom_center() -> None:
    assert bbox_bottom_center((10.0, 20.0, 30.0, 40.0)) == (20.0, 40.0)
```

  Run して import error で FAIL を確認
- [ ] **Step 2: 実装** — 3 呼び出し箇所を置換。evaluate 側は `np.array([...])` で包む箇所・`math.dist` に渡す箇所それぞれ元と同じ型の流れを維持
- [ ] **Step 3: 全テスト＋ruff** → **Step 4: Commit** — `git commit -am "refactor(detect): share bbox bottom center and split pose detect"`

### Task 15: `shot_calibration` — 公開改名とキャッシュパス集約

**Files:**
- Modify: `src/tennis_analytics/pose/shot_calibration.py`
- Modify: `scripts/annotate_feet_gui.py:37,464`（import 改名追従）
- Test: `tests/test_annotate_feet_gui_script.py:264`（monkeypatch 対象名 `_scan_shots` → `scan_shots` のみ変更）

**Interfaces:**
- Produces: `shot_calibration.scan_shots(video: Path, step_s: float, cache_dir: Path | None) -> list[Shot]`（旧 `_scan_shots` の公開化。実装不変）
- 私有キャッシュパスヘルパ 1 本: `{video.stem}_shot_{start:.1f}_{end:.1f}` 定型（80・129・315 行付近の三重定義）を `def _cache_stem(video: Path, shot: Shot) -> str` に集約

- [ ] **Step 1: 改名と集約を適用**（呼び出し側 3 ファイル追従。テストの assert 内容変更は禁止、名前の追従のみ）
- [ ] **Step 2: `corrected_calibration`（292–307 行）の手展開行列積を `homography` の既存ヘルパで置換するか判断** — 置換版で `uv run pytest tests/pose/test_pose_shot_calibration.py -v` が全件 pass するなら採用。1 件でも fail したら置換を諦め現状維持とし、手展開を残す根拠を 1 行コメントで追記
- [ ] **Step 3: 全テスト＋ruff** → **Step 4: Commit** — `git commit -am "refactor(pose): publish scan_shots and centralise the cache stem"`

### Task 16: `contact._strip_touching_body` の可読化

**Files:**
- Modify: `src/tennis_analytics/pose/contact.py`（98–121 行）

**Interfaces:** 変更なし

- [ ] **Step 1: くり返し式（`max(int(bottom) - int(_BODY_EDGE_MARGIN_PX), 0)` 等）を局所変数へ。リテラル `120` と `_court_brightness` の `60/20/100` に意味のある私有定数名**（値は変更禁止）。`estimate_contact` の信頼度リテラル `0.9`/`0.6` も意味の通る私有定数へ
- [ ] **Step 2: 全テスト＋ruff**（`tests/pose/test_contact.py` 無変更で pass）→ **Step 3: Commit** — `git commit -am "refactor(pose): name the contact strip and brightness literals"`

### Task 17: `write_thinned_video` のループ本体切り出し

**Files:**
- Modify: `src/tennis_analytics/io/thinning.py`（59–72 行のループ本体）

**Interfaces:** 変更なし（`seen`/`index`/`written` の window 内リセット規則を含む挙動不変）

- [ ] **Step 1: ループ本体を私有ヘルパへ切り出し**（カウンタ 3 つの受け渡しは実装者判断。戻り値の書き出しカウントと manifest 出力は不変）
- [ ] **Step 2: 全テスト＋ruff**（`tests/test_make_30fps_script.py`・`test_evaluate_players_script.py` 経由で pass）→ **Step 3: Commit** — `git commit -am "refactor(io): extract the thinned video copy loop"`

### Task 18: F3 開始 — `solve_measure.py` リーフ切り出し

**Files:**
- Create: `src/tennis_analytics/court/solve_measure.py`（`_distance_map`、`_visible_samples`、`_line_distance`。`solve*` と `batched` を import しない）
- Modify: `src/tennis_analytics/court/solve.py`（上記 3 つを削除し import。`_line_evidence` は solve.py に残す）
- Test: `tests/court/test_performance_parity.py` に下限 assert 追加・`tests/court/test_solve_centerline.py` の `_distance_map` import 更新

**Interfaces:**
- Produces: `solve_measure` の 3 関数は solve.py の現行シグニチャのまま（`_distance_map(mask: np.ndarray) -> np.ndarray`、`_visible_samples(...)`、`_line_distance(H: np.ndarray, line: CourtLine, observed: InfiniteLine) -> float | None`）
- **契約固定（Review Focus 1）**: `solve._line_evidence` と `solve._summarise` は solve.py に残り、`_summarise` は `_line_evidence` をモジュール大域参照で呼ぶ

- [ ] **Step 1: 下限 assert を先に追加** — `test_performance_parity.py` の monkeypatch 後 assert に `assert calls >= 1`（現状のコードで pass することを確認 = 契約が現状成立していることの記録）
- [ ] **Step 2: リーフ切り出しと import 更新** — `test_batched.py` の `_line_evidence` import は solve のまま変更なし
- [ ] **Step 3: 全テスト＋ruff**（golden JSON・monkeypatch パリティ含む）→ **Step 4: Commit** — `git commit -am "refactor(court): extract the scalar measurement leaf from solve"`

### Task 19: F3 — `solve_candidates.py` 切り出し

**Files:**
- Create: `src/tennis_analytics/court/solve_candidates.py`（Spec F3 の「候補生成・割当・妥当性」シンボル一覧をそのまま移動）
- Modify: `src/tennis_analytics/court/solve.py`（移動分の削除と import。`homography_from_line_pairs` は再エクスポート維持で `test_solve.py` の import を無変更）
- Modify: `src/tennis_analytics/court/batched.py:201-206`（遅延 import の参照先を `solve_candidates` へ。遅延のまま docstring に理由 1 行）
- Modify: `src/tennis_analytics/court/solve.py:60`（`line_intersection` は Task 2 で `lines` 由来。`_sides` 移動に伴い import も移動）
- Test: `tests/court/test_batched.py`（`_corner_order_is_valid`・`_is_plausible` の import 元更新）、`tests/court/test_solve_centerline.py`（`_select_best_candidate` の import 元更新）

**Interfaces:**
- Produces: `solve_candidates` の各シンボルは現行の私有名・現行挙動のまま。`solve.py` は `homography_from_line_pairs` を再エクスポート
- import 方向: `solve_candidates → {batched(遅延), lines, geometry, homography, vanishing 由来の名前}`。`solve_candidates` は `solve`・`solve_refine` を import しない

- [ ] **Step 1: 移動と import 再構成**（テスト 2 ファイルの import 行のみ追従。アサーション不変）
- [ ] **Step 2: 全テスト＋ruff** → **Step 3: Commit** — `git commit -am "refactor(court): extract candidate generation from solve"`

### Task 20: F3 — `solve_refine.py` 切り出しと長関数分割

**Files:**
- Create: `src/tennis_analytics/court/solve_refine.py`（Spec F3 の「対応付け・リファイン」シンボル一覧。`_refine` 131 行は Spec の 5 段で私有ヘルパへ分割、`_distance_residuals` 62 行は 3 責務へ分割）
- Modify: `src/tennis_analytics/court/solve.py`（移動分の削除と import。`SUPPORT_TOLERANCE_PX`・`ASSOCIATION_TOLERANCE_PX`・`FIT_LINE_NAMES`・`REFINE_SAMPLES` は `solve_refine` に置き `solve.py` が再 import — 循環なし）
- Test: `tests/court/test_solve_centerline.py`（`_associate`・`_refine` の import 元を `solve_refine` へ更新）

**Interfaces:**
- Produces: `solve_refine._refine(...) -> tuple[np.ndarray, float]`（H と k1。現行の戻り値構造のまま）、`solve_refine._associate(...)` は現行シグニチャのまま
- import 方向: `solve_refine → solve_measure`（`_visible_samples` を使うため）。`solve_refine` は `solve`・`solve_candidates` を import しない

- [ ] **Step 1: 移動と `_refine`/`_distance_residuals` の分割**（段の切り出しで `least_squares` の初期値・境界・`max_nfev` など探索挙動に影響する引数を一切変えない）
- [ ] **Step 2: 全テスト＋ruff** — 特に `test_performance_parity.py`（golden 同値・`calls >= 1`）と `test_solve_centerline.py`
- [ ] **Step 3: Commit** — `git commit -am "refactor(court): extract refinement from solve and split its long stages"`

### Task 21: F3 — 公開顔の仕上げ

**Files:**
- Modify: `src/tennis_analytics/court/solve.py`

**Interfaces:**
- Produces: `solve.py` の公開顔 = `fit_court`・`Keypoint`・`FitResult`・`extract_keypoints`・`homography_from_line_pairs`（再エクスポート）・`HORIZONTAL_TOL_DEG`・`SUPPORT_TOLERANCE_PX`（refine 由来）ほか Spec の公開顔一覧。`calibration.py`・`pose/shot_calibration.py`・`viz/overlay.py` の import は無変更のまま成立すること
- `fit_court` は段組みパイプラインとして ~50 行以内（スケール正規化・族分割・シード復元などを私有ヘルパへ）

- [ ] **Step 1: `fit_court` の段切り出しと、ファイル末尾の再エクスポート群を 1 箇所にまとめて docstring（「公開顔。実体は solve_candidates/solve_refine/solve_measure」）を付与**
- [ ] **Step 2: 行数確認** — `wc -l src/tennis_analytics/court/solve.py` < 500
- [ ] **Step 3: 全テスト＋ruff** → **Step 4: Commit** — `git commit -am "refactor(court): thin the solve facade to a readable pipeline"`

### Task 22: 完了検証と `STATUS.md` 追記

**Files:**
- Modify: `STATUS.md`（「完了」節に 1 行。日本語）

- [ ] **Step 1: 完了基準の機械確認** — ①`uv run pytest -q` 全件 pass・`uv run ruff check .` clean ②`solve.py` < 500 行 ③src 内 100 行超関数ゼロ（監査時の AST スニペットを再実行）④`grep -rn "_score_candidate\|CONFIDENCE_LEVELS\|court.vanishing\|_COURT_CORNERS\b" src` が空 ⑤`solve.py:295,308` 相当の裸の `12` が消えている
- [ ] **Step 2: `STATUS.md` に追記** — 例: 「src/ 挙動不変リファクタ（2026-11-22）: 死代码削除・定数一元化・`solve.py` 4 分割（`solve_candidates`/`solve_refine`/`solve_measure`）。全テスト・ruff 緑」。docs は日本語ルールに従い自然な日本語で
- [ ] **Step 3: Commit** — `git commit -m "docs(status): record the behavior-preserving src refactor"`

---

## Self-Review 記録（作成時に実施）

- Spec coverage: F1-1〜8 → Task 1〜7、F2 全項目 → Task 8〜17、F3 → Task 18〜21、完了基準 → Task 22。Spec の私の判断事項（別名維持・再エクスポート・遅延 import 維持・条件付き置換）は対応タスクに反映済み
- Step scan: 実装本体を書き写したステップはなし。置換箇所は行番号とテスト名で特定済み
- Type consistency: `line_intersection`・`bbox_bottom_center`・`scan_shots`・`to_working_gray`・`COURT_CORNERS_M`・`MARKING_SAMPLES`/`MIN_SAMPLES_INSIDE` の名前と型は全タスクで同名
- Review Focus 5 項目は Task 18・4・3・10・4 にテスト/検証ステップ済み
- Proportion: 本計画は Spec を参照し、コードはピンテストのみ記載（トランスクリプト化を避けた）
