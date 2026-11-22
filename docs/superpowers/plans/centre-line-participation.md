# S2 コート校正の正確性と出力経路の統合 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** コート校正がセンターラインの証拠を黙って捨てる欠陥を直し、ドリフト補正を受入経路でデフォルト ON にし、S2 の結果表示コマンドを `evaluate_players.py` へ一本化する。

**Architecture:** `court/solve_refine.py` のマスク段残差に、関連付けの有無にかかわらずセンターライン自身の白ピクセル距離を参加させる（角度ズレを見る唯一の手段）。`pose/shot_calibration.py` に「時刻 → 行列（ドリフト補正の ON/OFF 選択付き）」を集中させ、`scripts/evaluate_players.py` だけがその新しい経路で受入を出す。`scripts/render_showcase.py` は削除し、S2 の画像出力経路を 1 本にする。

**Tech Stack:** Python 3.11+ / numpy / OpenCV 5 / scipy（既存依存のみ・追加なし）、pytest。

**Spec:** `docs/designs/s2-player-pose-design.md`（判定エリアとしきい値は不変）、`docs/designs/s2-shot-drift-design.md`（ドリフト補正の階層）、`docs/superpowers/specs/2026-11-22-src-refactor-design.md`（`solve_refine.py` は `solve` を import しない、という承認済みの import 制約）

## Global Constraints

- 作業ブランチは `fix-centre-line-junction`（`s3-gemini` の HEAD `5687436` から作成済み）。`s3-gemini` へはコミットしない
- 受入基準（検出率 0.95・誤差中央値 0.5 m・p90 1.0 m・足首取得率 0.90）とアノテーション、しきい値は変更しない
- 依存パッケージの追加禁止。公開 API の改名・削除禁止
- 既存テストを削除・弱化して通すこと。skip や pending を pass に数えること
- `src/`・コメント・コミットメッセージは英語。`README.md`・`docs/`・`STATUS.md` は自然な日本語
- 証跡は `results/`（git 管理外）へ書き、メインツリーの `results/` に既存のものと混ぜない。修正前の校正 JSON は削除せず退避する
- 実行環境は GPU（CUDA device 0 = RTX A6000、Strata と同居）。YOLO プロセスの CUDA 上限 3 GB は維持

## Review Focus

- 静止ショットに属さない時刻を受入に入力した場合 → 従来どおり `skipped` に理由 `no static shot` が残り、ドリフト ON でも例外落ちしない
- ドリフトトラックの全点が `ok=False` のショットで補正 ON を実行した場合 → 補正は単位行列で代表行列と同一の座標になり、`metrics.json` には `enabled: true` が記録される（補正が効かなかったことを隠さない）
- 修正前の行列キャッシュを残したまま受入を再実行して、旧行列と新行列の証跡が混ざることがないこと（タスク 1 で退避、タスク 4 で全ランの再計算を必須とする）
- センターラインが描かれていない／全面遮蔽の映像で、常時参加が fit を壊さないこと（12 px の cap と候補段の `CENTRE_SERVICE_MIN_SUPPORT` が効き続けることをテストで固定する）
- 4K でも 1080p と同じ意味でしきい値が効くこと（参加させる残差も `MASK_FIT_CAP_PX` と 8 px 信頼域の幅スケールの内側にある）

---

## テスト実行予算（2026-11-22 実測）

実行は必ず **`PYTHONPATH=src` を付けて**、メインツリーの venv を使う（`PYTHONPATH` 無しだと `tennis_analytics` が `/home/inui/デスクトップ/interests/tennis_yolo/src` を拾い、**この worktree の変更をテストしない**）。測定の基準は `pytest -q`・`testpaths=["tests"]`・345 件。

| 単位 | 実行範囲 | 実測 | 使う頻度 |
|---|---|---|---|
| 内側ループ | 変更点に対応する 1 ファイル（`tests/court/test_solve_centerline.py` 6 件／`tests/pose/test_pose_shot_calibration.py` 19 件／`tests/detect` 16 件） | 1.1 s／3.7 s／0.6 s | 失敗を確認する時と、実装の每一往復 |
| middle | `tests/court`（114 件） | 10.1 s | 実装が通った直後に 1 回 |
| CLI | `tests/test_evaluate_players_script.py`（15 件） | 22.7 s | `evaluate_players.py` を触った後の 1 回だけ（サブプロセス起動が 1 件 1.5 秒） |
| 外侧ゲート | 全件（345 件） | 65.4 s | commit 直前に 1 回だけ |

- 内側ループは `-x` を付けて早期失敗させる。全件を往復に混ぜない（1 回 65 秒）
- 実行の定型: `cd <worktree> && PYTHONPATH=src /home/inui/デスクトップ/interests/tennis_yolo/.venv/bin/python -m pytest -q -x <範囲>`
- `pytest-xdist` 等の追加依存は入れない（依存追加の原則に従い、削除で得る分だけで速くする）
- タスク 4 でショーケースのテスト 4 本（実測 10.9 秒）が消えるが、タスク 3 でドリフト計測が CLI に加わり、実測は 349 件 65.6 秒（CLI ファイル 22.7 → 33.8 秒）
- `ruff check .` は commit 直前に 1 回（実測値は実行時に `acceptance.md` かコミット本文に記録する）

---

### Task 1: センターラインをマスク段に常時参加させる

**Files:**
- Modify: `src/tennis_analytics/court/solve_refine.py`（`_marking_distance_residuals`、`_distance_residuals`、`_service_t_distance_residuals` の呼び出し）
- Test: `tests/court/test_solve_centerline.py`

**Interfaces:**
- Consumes: `solve_measure._visible_samples`、`geometry.court_markings`、既存の `MASK_FIT_CAP_PX` / `MASK_CORNER_TRUST_PX`（変更しない）
- Produces: `_distance_residuals(values, pairs, distance, n_samples) -> np.ndarray` の署名は不変。内部で `mask_lines: list[CourtLine]`（関連付けされた線 ＋ 未関連付けなら `centre_service`）を使う。行数は `n_samples+1` 行 × `len(mask_lines)` ＋ 2（サービス T 字路）。関連付け済みなら行数は現状と同一

- [x] **Step 1: 失敗するテストを書く（機構の固定）**

`tests/court/test_solve_centerline.py` に追加する。`_associate` された 8 本だけの `pairs`（センターラインは入らない）でマスク段残差を組み、センターライン分の行が必ず含まれることを行数で固定する。

```python
def test_mask_stage_pulls_the_centre_marking_even_without_association() -> None:
    """The centre line's own paint must reach the fit even when no detected
    line was associated with it: the production Hough floor (115.2 px at
    1080p) is longer than the centre line ever spans at this camera."""
    H = sample_camera_H()
    mask = _render_mask(H)
    distance = _distance_map(mask)
    lines = cluster_collinear(
        detect_segments(mask, min_length_px=115.2), angle_tol_deg=3.0, offset_tol_px=10.0
    )
    pairs = _associate(H, lines, ASSOCIATION_TOLERANCE_PX)
    assert "centre_service" not in {line.name for line, _ in pairs}  # 実写と同じ前提

    residuals = _distance_residuals(
        np.concatenate([court_to_image(H, CORNERS_M).ravel(), [0.0]]), pairs, distance, REFINE_SAMPLES
    )
    rows_per_line = REFINE_SAMPLES + 1
    assert residuals.size == rows_per_line * (len(pairs) + 1) + 2
```

- [x] **Step 2: 失敗することを確認する**

Run: `uv run pytest tests/court/test_solve_centerline.py -v -k centre_marking_even_without`
Expected: FAIL（現状は `+1` 行ぶんの行数が足りず、`assert ... == ` が壊れる）

- [x] **Step 3: `_marking_distance_residuals` をコート線のリストを受け取るようにする**

`pairs: Sequence[tuple[CourtLine, InfiniteLine]]` を受けている引数を `lines: Sequence[CourtLine]` に変える（観測線はマスク段では一切使われていない）。ループは `for court_line, _ in pairs` → `for court_line in lines`。docstring の「associated line」の記述を「projected marking」に直す。

- [x] **Step 4: `_distance_residuals` でセンターラインを常時参加させる**

`lines = [line for line, _ in pairs]` を作り、`centre_service` が含まれていなければ `court_markings()` から探して追加し、それとサービス T 字路残差（条件なしで必ず 1 回追加）を繋ぐ。`junction_count` による条件分岐は削除する。追加する線には観測線が不要なので、`lines` の要素型は `CourtLine` のままにしておく。docstring に「関連付けできなくてもセンターラインの白は参加する。T 字路 2 点だけでは交差点を軸にした角度ズレが見えない（実写で 3.1 px が無反応だった）」という理由を英語で 1 段落追記する。

- [x] **Step 5: 機構のテストがパスすること、既存の全テストがパスすることを確認する**

Run: `uv run pytest tests/court -q` → Expected: 全件 PASS（既存の gate・深層ドリフト・fence 偽コートのテストは不動）

- [x] **Step 6: 実写相当のリグレッションと、効かせ方の境界をテストで固定する**

同じファイルに 3 本追加する。

1. `test_fit_puts_the_centre_line_on_its_paint_at_the_production_hough_floor` — 9 本を塗ったマスクを作り、`detect_segments(mask, min_length_px=115.2)` で線を作る（センターラインは長さ不足で線にならない＝実写と同じ前提）。既存の深層ドリフトテストと同じ手で、遠側の 4 本だけを数 px 右に塗って外周線の証拠を偏らせ、`fit_court` を走らせる。結果行列で投影したセンターラインの中点と遠側 T 字路が、**描いた**センターラインから 1.0 px 以内であることを assert する。合成入力であれほどの偏差が出ない場合は、この 1 本は「1.0 px 以内」の維持だけを固定し、実値の判定はタスク 2 Step 2 の実写測定に任せる（どちらの場合も Step 1 の機構テストが主軸になる）
2. `test_the_added_centre_residuals_stay_capped_at_four_k` — 白の全く無いマスク（`distance` が全点 `MASK_FIT_CAP_PX * 2` 相当）で `_distance_residuals` を呼び、センターライン分の行が `MASK_FIT_CAP_PX * 2` に頭打ちになることを assert する。4K でも 1080p と同じ 12 px 相当以上の引き込みが起きないことの固定
3. ~~`test_a_court_without_a_painted_centre_line_is_still_rejected`~~ — **実施済みと判断（追加しない）**: 既存の `test_fit_rejects_an_outer_fence_false_court_without_a_centre_line` が同じことを固定しており、常時参加の修正後も通っていることを実測で確認済み。重複テストは増やさない

Run: `uv run pytest tests/court -q` → Expected: 全件 PASS（Step 1 の機構テスト＋この 3 本が通り、既存の gate・深層ドリフト・fence テストは不動）

- [x] **Step 7: commit**

```bash
git add src/tennis_analytics/court/solve_refine.py tests/court/test_solve_centerline.py
git commit -m "fix(court): let the centre line's own paint reach the mask fit"
```

### Task 2: 修正を交わした校正キャッシュを退避し、S1 受入を再実行する

**Files:**
- 退避: `/home/inui/デスクトップ/interests/tennis_yolo/results/s2/shot_calibration/` → `shot_calibration_pre_centre_fix/`
- 再計算: 同 `shot_calibration/`（`*_shot_*.json` 4 本と `*_drift.json` は作り直し。`*_shots_step0.5.json` は退避不要）
- 証跡: `/home/inui/デスクトップ/interests/tennis_yolo/results/s1/centre-fix/`

**Interfaces:**
- Consumes: `calibrate_shot`（タスク 1 後の solver）、`scripts/evaluate_calibration.py --mode shot`
- Produces: 4 ショットぶんの新しい代表行列 JSON（`support` と `reproj_error_px` が以後のタスクの基準になる）

- [x] **Step 1: 既存の校正キャッシュを退避する**

```bash
cd /home/inui/デスクトップ/interests/tennis_yolo/results/s2
mv shot_calibration shot_calibration_pre_centre_fix
mkdir shot_calibration && cp shot_calibration_pre_centre_fix/*_shots_step0.5.json shot_calibration/
```

- [x] **Step 2: 4 ショットぶんの代表行列を作り直す**

`sample1-near-1080p60`（t=156.0 のフレーム）と `sample1-near-1080p30`（t=6.0 のフレーム）で、`per_marking_median_distance_px` の `centre_service` 残差を測り、**両方 1.0 px 以下**であることを確認する（スパイク実測では 3.10 → 0.00 px、`support` 0.942 → 0.992）。他の 8 本は現在値（最大 1.0 px）以下を維持すること。測定の数値は `results/s1/centre-fix/markings.md` に表で残す。

- [x] **Step 3: S1 受入を再実行する**

```bash
uv run python scripts/evaluate_calibration.py --mode shot \
  --video datasets/samples/sample1-near-1080p60.mp4 --out results/s1/centre-fix/sample1 --workers 16
uv run python scripts/evaluate_calibration.py --mode shot \
  --video datasets/samples/sample2-wide-2160p60.mp4 --out results/s1/centre-fix/sample2 --workers 16
```
Expected: 2 本とも `S1 acceptance: passed`・high 成功率 1.00。再投影誤差が 0.0 px から動いた場合は**数値をそのまま記録して人間に報告する**（合格ラインの緩め方はしない）

### Task 3: ドリフト補正を ON/OFF 機能にし、受入経路でデフォルト ON とする

**Files:**
- Modify: `src/tennis_analytics/pose/shot_calibration.py`
- Modify: `scripts/evaluate_players.py:281-288`（`shot_at` + `cached_shot_calibration` の呼び出し）
- Test: `tests/pose/test_pose_shot_calibration.py`、`tests/test_evaluate_players_script.py`

**Interfaces:**
- Consumes: 既存の `shot_at`、`cached_shot_calibration`、`cached_shot_drift`、`corrected_calibration`（変更しない）
- Produces: `calibration_for_time(video: Path, t_s: float, *, cache_dir: Path, use_drift: bool = True, scan_step_s: float = 0.5, step_s: float = 0.3) -> Calibration | None`。`None` は「静止ショットに属さない時刻」。`scripts/evaluate_players.py` は `--no-drift`（`argparse` の `dest="drift"`、既定 `True`）を受け取り、`metrics.json` に `"drift": {"enabled": <bool>, "step_s": 0.3}` を書く

- [x] **Step 1: 失敗するテストを書く（関数の挙動）**

`tests/pose/test_pose_shot_calibration.py` に 3 本追加する（静止ショット外の時刻は 1 本目の assert に含める）。動画は `tests/fixtures/synthetic_video.py` の `write_static_video(path, fps=..., frames=..., marker_speed_px=0.0)`（戻り値なし・`path` に書き出す）。ドリフトの差分は動画の手ブレ再現に頼らず、`save_drift_track` で既知の平行移動を書き込んで決定的に検証する。

```python
def test_calibration_for_time_can_skip_the_drift_correction(tmp_path: Path) -> None:
    video = tmp_path / "static.mp4"
    write_static_video(video, fps=60.0, frames=120)
    cache = tmp_path / "cache"
    shot = shot_at(video, 1.0, cache_dir=cache)
    assert shot is not None
    representative = cached_shot_calibration(video, shot, cache)

    plain = calibration_for_time(video, 1.0, cache_dir=cache, use_drift=False)
    assert plain is not None and np.array_equal(plain.H, representative.H)
    assert calibration_for_time(video, 10_000.0, cache_dir=cache) is None


def test_the_written_drift_moves_the_calibration_it_returns(tmp_path: Path) -> None:
    """既知の 20 px 平行移動を書けば、ON のときだけ行列が動く。"""
    ...
    shifted = np.array([[1.0, 0.0, 20.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    save_drift_track(
        [DriftSample(t_s=t, matrix=shifted, ok=True) for t in np.arange(0.0, 2.0, 0.3)],
        shot_drift_path(video, shot, cache),
        video=video.name, anchor_t=1.0, step_s=0.3,
    )
    corrected = calibration_for_time(video, 1.0, cache_dir=cache, use_drift=True)
    plain = calibration_for_time(video, 1.0, cache_dir=cache, use_drift=False)
    assert corrected is not None and plain is not None
    assert not np.allclose(corrected.H, plain.H)
```

3 本目に `test_an_untrusted_drift_track_falls_back_to_the_representative_matrix` を追加する。`save_drift_track` で全点 `ok=False`（行列は単位行列）のトラックをキャッシュに書き、`calibration_for_time(..., use_drift=True)` の `H` が `use_drift=False` のそれと一致し、例外が起きないことを assert する。補正が効かなかったことを結果に埋めない（＝代表行列と同一の座標になる）ことを固定する

- [x] **Step 2: 失敗することを確認する**

Run: `uv run pytest tests/pose/test_pose_shot_calibration.py -v -k calibration_for_time`
Expected: FAIL（`ImportError: cannot import name 'calibration_for_time'`）

- [x] **Step 3: `calibration_for_time` を実装する**

`pose/shot_calibration.py` に追加する。`shot_at` でショットを引き当て（なしなら `None`）、`cached_shot_calibration` で代表行列を読み、`use_drift` が真なら `cached_shot_drift` と `corrected_calibration` を通す。既存の `calibration_at` は `calibration_for_time(..., use_drift=True)` の薄いラッパーにし、実装を 1 本に寄せる（`render_showcase.py` はタスク 4 で消えるが、import が壊れないようにラッパーは残す）

- [x] **Step 4: `evaluate_players.py` を新しい経路に切り替え、`--no-drift` を増やす**

`shot_at` と `cached_shot_calibration` を呼んでいる箇所を `calibration_for_time` の 1 呼び出しに置換し、`None` → `skipped` の理由 `no static shot`、`cal.confidence != "high"` → 従来どおりの理由を残す。`--no-drift`（既定 ON）と `metrics["drift"]` の記録を追加する

- [x] **Step 5: CLI のテストを 2 本足す**

`tests/test_evaluate_players_script.py` に、(a) 既定では `metrics.json` の `drift.enabled` が `true`、(b) `--no-drift` を渡すと `false` になり、`skipped` と検出率の判定は変わらないことを書く

- [x] **Step 6: 該当テストと全テストがパスすることを確認する**

Run: `uv run pytest -q` → Expected: 全件 PASS

- [x] **Step 7: commit**

```bash
git add src/tennis_analytics/pose/shot_calibration.py scripts/evaluate_players.py tests/
git commit -m "feat(s2): correct drift by default in the acceptance path"
```

### Task 4: S2 の画像出力を evaluate_players に一本化する

**Files:**
- Delete: `scripts/render_showcase.py`、`tests/test_render_showcase_script.py`
- Modify: `STATUS.md`、`docs/`（`showcase` への言及を実行コマンドごと更新）、`src/tennis_analytics/viz/overlay.py` の docstring 言及（`PLAYER_COLOURS` は共用なので残す）

**Interfaces:**
- Consumes: `evaluate_players.py` の既存オーバーレイ（A/B/C 状態様式・選手別カラー・誤差 m・GT マーカー）
- Produces: S2 の結果画像を出すコマンドは `scripts/evaluate_players.py` のみ。`scripts/render_showcase.py` は存在しない（`--times` の無注釈描画は廃止）

- [x] **Step 1: 削除と置換の範囲を確認する**

Run: `grep -rn "render_showcase\|showcase" --include="*.py" --include="*.md" . | grep -v docs/reports`
Expected: `scripts/render_showcase.py`、`tests/test_render_showcase_script.py`、`STATUS.md`、`viz/overlay.py` の docstring に該当が出る（`docs/reports/` の spike 記録は過去のものなので触らない）

- [x] **Step 2: スクリプトとテストを削除する**

```bash
git rm scripts/render_showcase.py tests/test_render_showcase_script.py
```

- [x] **Step 3: 参照を実コマンドに直す**

`STATUS.md` の「S2 受入検査」と `viz/overlay.py` の docstring を、`evaluate_players.py`（ドリフト補正既定 ON）を使う現在の実経路に合わせて書き直す。ショーケース PNG を再生成する手順への言及は消す

- [x] **Step 4: 全テストがパスし、対象スクリプトが消えていることを確認する**

Run: `uv run pytest -q && ls scripts/`
Expected: 全件 PASS。`scripts/` に `render_showcase.py` は無い

- [x] **Step 5: commit**

```bash
git add -A && git commit -m "refactor(s2): unify result rendering into evaluate_players"
```

### Task 5: S2 受入を 4 ラン再実行し、判定を人間の判断に返す

**Files:**
- 証跡: `/home/inui/デスクトップ/interests/tennis_yolo/results/s2/acceptance/`（4 ランを上書き。既存の `acceptance.md` には旧表を「過去の受入履歴」として保持済み）
- Modify: `STATUS.md`

**Interfaces:**
- Consumes: タスク 2 で作り直した代表行列キャッシュ、タスク 3 の `--no-drift` 既定 OFF 化
- Produces: 4 ランの `metrics.json`（`drift.enabled = true` 付き）・`detections.csv`・オーバーレイ PNG 各 10 枚、`acceptance.md` の新しい結果表

- [x] **Step 1: 4 ランを実行する**

既存記録と同一のコマンド（`--timing 10`、30fps 派生版は `--annotation-video` と `--time-offset 150.0 / 78.95`）を、`--no-drift` なし（＝補正 ON）で 4 本まわす。sample2 の 30fps 派生版にはドリフトトラックのキャッシュが無いので、初回は計測が入ることをログに残す

- [x] **Step 2: 数値を表に起こし、旧表と並べて記録する**

`acceptance.md` の先頭に新表（検出率・誤差中央値・p90・足首取得率・測定/正解人数・skipped・判定・`drift` の状態）を書き、「従来（ドリフト補正 OFF・修正前の行列）」との差分を 1 段落で説明する。合格しなかった項目は**実測値と原因の推定をそのまま書き、しきい値は触らない**

- [x] **Step 3: 全テストの再実行と ruff**

Run: `uv run pytest -q && uv run ruff check .`
Expected: 全件 PASS、ruff クリーン

- [x] **Step 4: STATUS.md を更新し、commit して人間の判断を待つ**

`STATUS.md` の「現在の段階」に、修正の内容、ドリフト補正を既定 ON にしたことで受入数値が作り直されたこと、新旧の判定（PASS 数が動いた場合はその値）を書く。**S2 完了の再宣言はせず、人間の承認を待つ状態として記録する**

```bash
git add STATUS.md && git commit -m "docs(status): record the centre-line fix and drift-on acceptance re-run"
```
