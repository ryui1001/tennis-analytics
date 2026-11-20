# S1 静止区間（Shot）コート校正 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** カメラの画角変化（パン・チルト・ズーム）に頑健な静止区間（Shot）自動検出と、区間内マルチフレーム統合による高精度・高速なコート校正を実現し、物理面誤差基準を満たす基盤を確立する。

**Architecture:** 360p縮小フレームでの軽量グローバル動意推定（LK/位相相関）により安定した静止区間（Shot）を高速抽出。各区間内で10枚サンプリングした時間多数決マスクから区間代表の校正パラメータ $(H, k_1)$ を推定し、high判定のみを成功として集計する。過敏分割を防ぐ4つのガードレール（最小区間長、平滑化不感帯、区間マージ、最大区間数制限）を内包する。

**Tech Stack:** Python 3.11+, numpy, opencv-python-headless, scipy, pytest, ruff (uv).

**Spec:** `docs/designs/2026-11-20-s1-shot-calibration-design.md`

## Global Constraints

- 依存ライブラリは標準ライブラリ＋`numpy`, `opencv-python-headless`, `scipy` のみ（GPU不要、追加依存なし）。
- コード・コメント・コミットメッセージは英語、ドキュメント・STATUSは自然な日本語。
- 1関数・1モジュールの単一責任原則を守り、関数には型ヒントを付与する。
- 動画ファイル、重み、実行結果バイナリはコミットしない。
- テスト先行（TDD）で進め、既存の140件のテストスイートを破壊しない。

## Review Focus

1. **過敏分割防止**: わずかな三脚の振動や手振れで数秒未満の微小区間に細切れにされないこと（最小区間長 $\ge 5.0\text{ s}$ の担保）。
2. **高速性**: 10分動画に対する全編動意推定が 2秒以内（360p縮小）で完了すること。
3. **選手消去**: 静止区間内の10フレーム多数決で、走る選手が白線マスクから確実に消去されること。
4. **偽コート排除**: 誤検出（A1: low だが support 1.00）を成功としてカウントせず、正しく判定できること。
5. **後方互換性**: 既存の `calibrate()`, `calibrate_video()` のシグネチャと単体テストがそのまま動作すること。

---

### Task 1: S0 基盤の受入証跡記録と整合完了

**Files:**
- Create: `docs/annotation-guide.md`
- Create: `scripts/extract_frames.py`
- Test: `tests/io/test_video.py`

**Interfaces:**
- Produces: S0 基準を満たす導入手順、フレーム抽出スクリプト、正解付け手順書。

- [ ] **Step 1: フレーム抽出スクリプトのテストを書く**

`tests/io/test_extract_frames.py` に、指定動画から等間隔に指定枚数のフレームを書き出し JSON サマリーを保存するテストを追加。

- [ ] **Step 2: テストが失敗することを確認する**

Run: `uv run pytest tests/io/test_extract_frames.py -q`
Expected: FAIL (ModuleNotFoundError)

- [ ] **Step 3: `scripts/extract_frames.py` と `docs/annotation-guide.md` を作成**

- [ ] **Step 4: テストを実行してパスを確認**

Run: `uv run pytest tests/io/test_extract_frames.py -q`
Expected: PASS

- [ ] **Step 5: コミット**

```bash
git add docs/annotation-guide.md scripts/extract_frames.py tests/io/test_extract_frames.py
git commit -m "feat(s0): add frame extraction script and annotation guide"
```

---

### Task 2: 軽量グローバル動意推定モジュール `motion.py`

**Files:**
- Create: `src/tennis_analytics/video/motion.py`
- Create: `tests/video/test_motion.py`

**Interfaces:**
- Produces:
  - `estimate_motion(prev_frame: np.ndarray, curr_frame: np.ndarray) -> tuple[float, float, float]`
    （並進移動量 $dx, dy$ [px] およびスケール変化 $ds$ [倍率-1.0]）
  - `motion_magnitude(dx: float, dy: float, ds: float) -> float`

- [ ] **Step 1: 動意推定のテストを書く**

`tests/video/test_motion.py` に、完全一致フレーム（動意0）、並進移動させた合成画像、ズームさせた合成画像に対する推定値テストを書く。

- [ ] **Step 2: テストが失敗することを確認**

Run: `uv run pytest tests/video/test_motion.py -q`
Expected: FAIL (ModuleNotFoundError)

- [ ] **Step 3: `src/tennis_analytics/video/motion.py` を実装**

360p 縮小グレースケール変換後、Good Features To Track + Lucas-Kanade Optical Flow（または Phase Correlation）で頑健かつ数ミリ秒で $dx, dy, ds$ を算出。

- [ ] **Step 4: テストを実行してパスを確認**

Run: `uv run pytest tests/video/test_motion.py -q`
Expected: PASS

- [ ] **Step 5: コミット**

```bash
git add src/tennis_analytics/video/motion.py tests/video/test_motion.py
git commit -m "feat(video): add lightweight global motion estimation"
```

---

### Task 3: ガードレール付き静止区間（Shot）検出

**Files:**
- Modify: `src/tennis_analytics/video/motion.py`
- Create: `src/tennis_analytics/video/shots.py`
- Create: `tests/video/test_shots.py`

**Interfaces:**
- Produces:
  - `@dataclass class Shot: start_s: float; end_s: float; duration_s: float; stability_score: float`
  - `detect_static_shots(video_path: Path, *, min_duration_s: float = 5.0, sample_interval_s: float = 0.5, max_shots: int = 15) -> list[Shot]`

- [ ] **Step 1: 静止区間検出と4つのガードレールのテストを書く**

`tests/video/test_shots.py` に、動意系列モックを用いて、微小断片（<5s）の除外、手振れ不感帯、近接区間マージ、上限数（max_shots）制限のテストを書く。

- [ ] **Step 2: テストが失敗することを確認**

Run: `uv run pytest tests/video/test_shots.py -q`
Expected: FAIL

- [ ] **Step 3: `src/tennis_analytics/video/shots.py` を実装**

動画から 0.5秒おきにフレームをサンプリングし、動意系列を平滑化して静止区間をクラスタリング・マージする。

- [ ] **Step 4: テストを実行してパスを確認**

Run: `uv run pytest tests/video/test_shots.py -q`
Expected: PASS

- [ ] **Step 5: コミット**

```bash
git add src/tennis_analytics/video/shots.py tests/video/test_shots.py
git commit -m "feat(video): add static shot detector with safeguards"
```

---

### Task 4: 区間内マルチフレーム統合コート校正 `calibrate_shot`

**Files:**
- Modify: `src/tennis_analytics/court/calibration.py`
- Create: `tests/court/test_shot_calibration.py`

**Interfaces:**
- Produces:
  - `calibrate_shot(video_path: Path, shot: Shot, *, num_samples: int = 10) -> Calibration`

- [ ] **Step 1: 区間内校正のテストを書く**

`tests/court/test_shot_calibration.py` に、静止区間内の10フレームサンプリングから選手が除去された多数決マスクが作られ、1回の校正で有効な Calibration が返るテストを書く。

- [ ] **Step 2: テストが失敗することを確認**

Run: `uv run pytest tests/court/test_shot_calibration.py -q`
Expected: FAIL

- [ ] **Step 3: `calibrate_shot` を `calibration.py` に実装**

区間内の時刻列 $[t_0, \dots, t_9]$ を等間隔生成し、`court_line_mask` をバッチ生成 → `temporal_consensus_mask` → `fit_court` で区間代表解を得る。

- [ ] **Step 4: テストを実行してパスを確認**

Run: `uv run pytest tests/court/test_shot_calibration.py -q`
Expected: PASS

- [ ] **Step 5: コミット**

```bash
git add src/tennis_analytics/court/calibration.py tests/court/test_shot_calibration.py
git commit -m "feat(court): add shot-level multi-frame calibration"
```

---

### Task 5: 評価スクリプトの Shot 単位拡張と判定厳格化

**Files:**
- Modify: `scripts/evaluate_calibration.py`
- Modify: `src/tennis_analytics/court/evaluation.py`
- Modify: `src/tennis_analytics/viz/overlay.py`
- Test: `tests/test_evaluate_calibration_script.py`

**Interfaces:**
- `evaluate_calibration`: `high` 判定のみを成功としてカウント（B1対応）。
- `draw_court_overlay`: `low` 判定時は半透明または黄色・破線で描画し、`high`（緑）と明確に視覚分離（C3対応）。
- `evaluate_calibration.py --mode shot`: 静止区間検出 → 区間別校正を実行し、区間単位の安定性と判定を出力。

- [ ] **Step 1: 判定厳格化と Shot モードのテストを書く**

- [ ] **Step 2: テストが失敗することを確認**

Run: `uv run pytest tests/test_evaluate_calibration_script.py -q`

- [ ] **Step 3: 評価・描画ロジックを更新**

- [ ] **Step 4: 全体テストスイートがパスすることを確認**

Run: `uv run pytest -q && uv run ruff check src tests scripts`
Expected: PASS

- [ ] **Step 5: コミット**

```bash
git add scripts/evaluate_calibration.py src/tennis_analytics/court/evaluation.py src/tennis_analytics/viz/overlay.py tests/
git commit -m "feat(eval): add shot-based calibration evaluation and strict high-only success"
```

---

### Task 6: 実動画（sample1, sample2）での受入測定と検証記録

**Files:**
- Modify: `STATUS.md`

- [ ] **Step 1: `sample1`（1080p）で Shot 単位評価を実行**

Run: `uv run python scripts/evaluate_calibration.py --video datasets/samples/sample1-near-1080p60.mp4 --mode shot --out results/s1/sample1-shot`

- [ ] **Step 2: `sample2`（4Kズーム）で Shot 単位評価を実行**

Run: `uv run python scripts/evaluate_calibration.py --video datasets/samples/sample2-wide-2160p60.mp4 --mode shot --out results/s1/sample2-shot`
確認ポイント: 静止区間が 5〜10 区間程度に綺麗に分割され、各区間の動画単位校正が pass すること。

- [ ] **Step 3: `STATUS.md` を実測値で更新（150行以内）**

- [ ] **Step 4: コミット**

```bash
git add STATUS.md
git commit -m "docs(s1): record shot-based calibration acceptance measurements"
```
