# S1 コート校正 計算効率化 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans or superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** S1 の手法・受入基準・出力値を保ったまま、`evaluate_calibration.py` の 4K 50 フレーム実行を数分以内に短縮する。

**Architecture:** 候補ホモグラフィの生成と全9ライン採点を numpy のバッチ演算に移し、フレームごとの白線マスクを共有し、フレーム取得と単フレーム校正を `fork` ワーカーへ分散する。

**Tech Stack:** Python 3.11+, numpy, opencv-python-headless, scipy, pytest, ruff (managed by uv).

**Spec:** `docs/designs/2026-11-20-s1-calibration-performance-design.md`

## Global Constraints

- 実行時依存は標準ライブラリ＋`numpy`, `opencv-python-headless`, `scipy` のみ。GPU は使わない。
- 候補列挙順、スコア式、しきい値、精密化、`failed` 判定を変更しない。
- 既存の公開 API は後方互換を保つ。新しい引数は省略可能にする。
- 数値差は 1e-6 程度の丸め誤差まで許容する。`confidence` とキーポイントの状態は一致しなければならない。
- コード・コメント・コミットメッセージは英語、ドキュメントは自然な日本語。
- 動画・重み・実行結果はコミットしない。

## Review Focus

1. 候補のバッチ採点が、スカラ実装と同じ候補を選ぶこと。特に同点、horizon、枠外サンプル、白線サンプル 12 個未満の境界。
2. 4 角順序チェックと画枠収まりチェックのベクトル化が、スカラ実装と同じ候補を棄却すること。
3. ネット白帯・サービスライン欠損・歪みありの合成ケースで、改修前と同じ `H` / `support` / キーポイントが出ること。
4. マスク再利用を渡した場合と渡さない場合で `calibrate` / `calibrate_video` の結果が同じこと。
5. プロセス並列の結果が順番どおりで、シリアル実行と同じ JSON が出ること。親プロセスがフレームを抱えすぎないこと。

## Interfaces

- Task 1 が作る `batched.py` のカーネルを Task 2 が `solve.py` から呼ぶ。引数は `(N, 12, 9)` の制約、`(9, 41, 3)` のテンプレートサンプル、距離マップ、許容値。
- Task 3 が `calibrate` / `calibrate_video` に追加する省略可能引数 `mask` / `masks` を Task 4 の評価スクリプトが使う。
- Task 4 のワーカーが返す `(index, Calibration, mask)` を Task 5 の受入実行が使う。

---

### Task 1: ベクトル化された幾何カーネルの追加

**Files:**
- Add: `src/tennis_analytics/court/batched.py`
- Add: `tests/court/test_batched.py`

**Interfaces:**
- Produces:
  - `MARKING_SAMPLES_H: np.ndarray` shape `(9, 41, 3)`
  - `SEED_CONSTRAINT_Q: np.ndarray` shape `(4, 3, 9)`
  - `homographies_from_constraints(constraints: np.ndarray) -> tuple[np.ndarray, np.ndarray]`
  - `project_samples(H_batch: np.ndarray, samples_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]`
  - `line_supports(H_batch, samples_h, distance, tolerance_px) -> tuple[np.ndarray, np.ndarray]`
  - `corners_in_valid_order(H_batch: np.ndarray) -> np.ndarray`
  - `plausible_courts(H_batch: np.ndarray, image_shape) -> np.ndarray`

- [ ] **Step 1: スカラ実装との一致テストを先に書く**

`tests/court/test_batched.py` に、既存の `homography_from_line_pairs`, `court_to_image`, `_line_evidence`, `_corner_order_is_valid`, `_is_plausible` を参照実装として使うテストを書く。ランダムに摂動した 8 通りの `H` について、バッチ出力とスカラ出力が 1e-6 以内で一致することを確認する。

- [ ] **Step 2: テストが失敗することを確認する**

Run: `uv run pytest tests/court/test_batched.py -q`
Expected: FAIL with `ImportError: cannot import name 'batched'`

- [ ] **Step 3: カーネルを実装する**

- [ ] **Step 4: テストと全体スイートが通ることを確認する**

Run: `uv run pytest tests/court/test_batched.py -q` の後 `uv run pytest -q`
Expected: 両方とも pass、既存 120 テストが壊れていないこと。

**Commit:** `perf(court): add vectorized geometry kernels`

---

### Task 2: `fit_court` をバッチ採点へ切り替える

**Files:**
- Modify: `src/tennis_analytics/court/solve.py`
- Add: `tests/court/fixtures/performance_golden.json`（`results/s1/perf-baseline/golden.json` の synthetic 部分）
- Add: `tests/court/test_performance_parity.py`

**Interfaces:**
- Consumes: Task 1 の `batched` カーネル。
- Produces: 既存シグネチャの `fit_court(lines, mask) -> FitResult | None`。

- [ ] **Step 1: ゴールデン値回帰テストを先に書く**

合成 4 ケースを `tests/court/test_solve.py` のヘルパーで作り、`performance_golden.json` の `H`, `support`, `inlier_lines`, `k1`, キーポイント座標・状態と 1e-6 以内で一致することを確認する。

- [ ] **Step 2: テストが失敗することを確認する**

Run: `uv run pytest tests/court/test_performance_parity.py -q`
Expected: FAIL（バッチ採点へ切り替えていないため、候補の探索順は同じでも将来の変更を検出できない状態であることを確認する。ゴールデン値自体は現在の実装で通るため、この時点では pass する場合はゴールデン値の記録が正しいことを意味する。その場合は次のステップへ進む前に、カーネルを呼ぶことを検証するテストを追加する）

- [ ] **Step 3: `fit_court` を書き換える**

- [ ] **Step 4: 全テストが通ることを確認する**

Run: `uv run pytest -q`
Expected: 124 テスト以上が pass。

**Commit:** `perf(court): score all homography candidates in batches`

---

### Task 3: 白線マスクの再利用

**Files:**
- Modify: `src/tennis_analytics/court/calibration.py`
- Modify: `scripts/evaluate_calibration.py`
- Add: `tests/court/test_mask_reuse.py`

**Interfaces:**
- Consumes: `court_line_mask`。
- Produces: `calibrate(..., mask=None)`, `calibrate_video(..., masks=None)`。

- [ ] **Step 1: 再利用テストを先に書く**

同じフレームに対して、マスクを渡す呼び出しと渡さない呼び出しで `Calibration` が一致すること、`calibrate_video` も同様であることを確認する。

- [ ] **Step 2: 失敗を確認する**

Run: `uv run pytest tests/court/test_mask_reuse.py -q`
Expected: FAIL with `TypeError: calibrate() got an unexpected keyword argument 'mask'`

- [ ] **Step 3: 省略可能引数を追加し、スクリプトを配線する**

- [ ] **Step 4: 全テスト**

Run: `uv run pytest -q`
Expected: pass。

**Commit:** `perf(court): reuse computed line masks across calibration passes`

---

### Task 4: フレーム取得と校正のプロセス並列

**Files:**
- Modify: `scripts/evaluate_calibration.py`
- Add: `tests/test_evaluate_calibration_script.py` にテストを追加

**Interfaces:**
- Consumes: Task 3 の `mask` 引数。
- Produces: `collect_calibrations(video, step_s, max_frames, out_dir, workers)` が `(timestamps, cals, masks)` を返す。

- [ ] **Step 1: 並列実行がシリアルと同じ結果を返すテストを先に書く**

小さな動画で workers=1 と workers=2 を比べ、タイムスタンプ・`Calibration`・マスクが一致することを確認する。

- [ ] **Step 2: 失敗を確認する**

Run: `uv run pytest tests/test_evaluate_calibration_script.py -q`
Expected: FAIL with `ImportError` または `AttributeError`（`collect_calibrations` がまだない）

- [ ] **Step 3: `fork` ベースのワーカーを実装する**

- [ ] **Step 4: 全テスト**

Run: `uv run pytest -q`
Expected: pass。

**Commit:** `perf(script): calibrate sampled frames in forked workers`

---

### Task 5: 実動画での受入再実行と証跡

**Files:**
- Modify: `STATUS.md`
- Add: `results/s1/perf-baseline/` 配下のベンチマーク・JSON（git 管理外）

**Interfaces:**
- Consumes: Task 1〜4 のすべて。

- [ ] **Step 1: 合成ゴールデン値との再比較**

Run: `uv run pytest tests/court/test_performance_parity.py -q`
Expected: pass。

- [ ] **Step 2: 実動画 3 フレームを改修後にもう一度計算し、保存済みゴールデン値と比較する**

Run: 比較スクリプトを実行（一時スクリプトは workspace に置く）。
Expected: `confidence` とキーポイント状態が完全一致、数値差が 1e-6 以内。

- [ ] **Step 3: 実行時間のベンチマーク**

Run: `evaluate_calibration.py` を 3 フレームと 50 フレームで実行し、時間を記録。
Expected: 3 フレームの時間が改修前 97 秒（プロファイラ付き）に対して有意に短いこと。50 フレームが数分以内であること。

- [ ] **Step 4: `STATUS.md` に結果を記録する**

**Commit:** `docs(s1): record calibration performance results`

---

## Review Focus（エージェントへの補足）

- 同点の候補、horizon に近い候補、枠外サンプルが 12 個に満たない marking は、スカラ実装と同じ扱いになること。
- バッチ処理で例外が出た場合は、そのチャンクだけスカラ実装にフォールバックして результат を変えないこと。
- ワーカー数は CPU 論理コア数以下に制限し、fork 時にフレーム配列を pickle しないこと。
