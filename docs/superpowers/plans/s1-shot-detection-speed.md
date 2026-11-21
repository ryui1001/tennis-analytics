# S1 ショット検出 高速化 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 静止区間検出 `detect_static_shots` の動画読み出しを逐次＋区間並列に変え、1080p・23 分のショット検出を 1 分以内にする（検出結果は現状と同一）。

**Architecture:** `io/video.py` に「1 回オープン・1 回シーク・`grab()` スキップ」の窓付き逐次サンプラを追加し、`video/shots.py` を「magnitude 列の採取」と「magnitude 列 → ショット変換」に分離する。採取だけ ProcessPoolExecutor で区間並列し、変換側（平滑化・ギャップ結合・最短時間・max_shots の 4 セーフガード）は変更しない。

**Tech Stack:** Python 3.11+, numpy, OpenCV (cv2), pytest, uv, ruff。追加依存なし。

**Spec:** `docs/designs/s1-shot-detection-speed-design.md`

## Global Constraints

- 依存追加なし（標準ライブラリ + numpy + OpenCV のまま。ffmpeg は導入しない、インストールもしない）
- GPU は使用しない（CPU のみ。既定ワーカー数は `min(16, CPU 数)` まで）
- 検出結果の非破壊: 4 つの過剰分割防止セーフガードとしきい値の semantics は変更しない。速さのために間引き・しきい値変更をしない
- デコード不能な区間は握りつぶさず `ValueError` を伝播させる（「推測しない」ルール）
- 既存テスト（183 件）を弱化しない。テストの monkeypatch シーム変更は機械的作業として許容するが、アサーションは変更しない
- コード・コメント・コミットメッセージは英語、`docs/` と `STATUS.md` は日本語
- 実行は `uv run pytest -q` / `uv run ruff check` を使う

## Review Focus

- 実動画のキーフレーム間隔が窓の長さを大きく超える場合（H.264・60fps）: シーク後の `grab()` 送りで全窓がずれずにグリッド時刻へ到達すること。合成動画（全画面 intra）では検証できないため、Task 5 の実動画一致で担保する
- フレームレートが端数の動画（sample2 は fps 60.0077）: グリッド時刻は `k * step_s` で決まり、fps 端数で窓境界のサンプル数がずれないこと（Task 3 の直列・並列一致テスト、Task 5 の JSON 一致）
- 動画が 2 サンプル未満のとき: 例外ではなく空リスト（既存テストが Task 2 の新シームでも通ること）
- ワーカーの 1 つがデコードに失敗した場合: 検出自体は `ValueError` で失敗し、その窓だけ silent に欠落した系列でショットを出さないこと（Task 3）
- `workers` が実サンプル数や CPU 数を超える場合: クランプして動作し、出力は workers=1 と同一（Task 3）

---

### Task 1: `iter_frames_window`（io/video.py の窓付き逐次サンプラ）

**Files:**
- Modify: `src/tennis_analytics/io/video.py`（`iter_frames` の後ろに追加。既存関数は変更しない）
- Test: `tests/io/test_video.py`

**Interfaces:**
- Consumes: 既存 `probe`、テストの既存ヘルパー `_make_video`（30 フレーム・10fps・64x48、フレーム値は `(index * 8) % 256`）
- Produces: `iter_frames_window(path: Path, *, start_s: float, stop_s: float, step_s: float) -> Iterator[tuple[float, np.ndarray]]` — グリッド時刻 `k * step_s` のうち `start_s <= k * step_s <= stop_s` に該当するものについて、**その時刻以上で最初のフレーム**を `(グリッド時刻, フレーム)` で yield。フレーム切れで yield できなければそこで終える（例外なし）。`start_s < 0` または `stop_s < start_s` は `ValueError`

テストに使う偽造動画のフレームは全画面 intra（mp4v）なので、`cv2.CAP_PROP_POS_FRAMES` はシーク後も次の読み取りフレームの実番号を返す、という OpenCV の挙動に relies する（実動画は Task 5 で検証）。

- [ ] **Step 1: 失敗するテストを書く**（`tests/io/test_video.py` に追加。既存 import 行に `iter_frames_window` を足す）

```python
def test_iter_frames_window_yields_grid_times(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    samples = [t for t, _ in iter_frames_window(path, start_s=1.0, stop_s=1.75, step_s=0.5)]
    assert samples == [1.0, 1.5]


def test_iter_frames_window_picks_first_frame_at_or_after_target(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    # Grid 1.25 s picks frame 13 (frame time 1.3 s); mp4v decodes flat-gray
    # frames off by ~2.7 while neighbouring frames differ by ~8.
    samples = list(iter_frames_window(path, start_s=1.25, stop_s=1.25, step_s=0.25))
    assert [t for t, _ in samples] == [1.25]
    assert abs(float(samples[0][1].mean()) - float((13 * 8) % 256)) < 5.0


def test_iter_frames_window_stops_when_frames_run_out(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    samples = [t for t, _ in iter_frames_window(path, start_s=2.5, stop_s=10.0, step_s=0.5)]
    assert samples == [2.5]  # the clip ends at 3.0 s (last index 29)


def test_iter_frames_window_rejects_bad_window(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    with pytest.raises(ValueError):
        list(iter_frames_window(path, start_s=-0.5, stop_s=1.0, step_s=0.5))
    with pytest.raises(ValueError):
        list(iter_frames_window(path, start_s=2.0, stop_s=1.0, step_s=0.5))
```

- [ ] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/io/test_video.py -q`
Expected: `ImportError`（`iter_frames_window` が無い）で collect error

- [ ] **Step 3: 実装**

`src/tennis_analytics/io/video.py` に `math` を import し、方針:

1. 引数検証（`ValueError`）と `probe` で fps・duration を取る
2. グリッド対象のインデックスを `k_min = ceil((start_s - 1e-9) / step_s)` 〜 `k_max = floor((stop_s + 1e-9) / step_s)`、時刻は `target_k = k * step_s`（**累積ではなく乗算**。sample2 のような端数 fps でも窓境界がずれない）
3. 1 度だけ `capture.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)` してシーク
4. ループ: 毎フレーム **grab 前に** `capture.get(cv2.CAP_PROP_POS_FRAMES) / fps` を実時刻とみなし、`実時刻 >= target_k - 1e-6`（浮動小数安全マージのみ。半フレーム分の早 adoption は意味と食い違うため不可）なら `retrieve()` して `(target_k, frame)` を yield、次の target へ。以降のフレームは `grab()` だけ送る
5. `grab()` 失敗で終了

- [ ] **Step 4: 実行してパスを確認**

Run: `uv run pytest tests/io/test_video.py -q && uv run ruff check`
Expected: 全パス・クリーン

- [ ] **Step 5: コミット**

```bash
git add src/tennis_analytics/io/video.py tests/io/test_video.py
git commit -m "feat: add sequential window frame sampler to io.video"
```

---

### Task 2: `measure_magnitudes` 分離と shots.py の逐次リファクタ

**Files:**
- Modify: `src/tennis_analytics/video/shots.py`
- Modify: `tests/video/test_shots.py`（ヘルパー `_patch_video` のみ書き換え。アサーションは不変）

**Interfaces:**
- Consumes: Task 1 の `iter_frames_window(path, *, start_s, stop_s, step_s)`、既存 `estimate_motion` / `motion_magnitude`
- Produces:
  - `measure_magnitudes(video_path: Path, *, start_s: float, stop_s: float, sample_interval_s: float) -> tuple[list[float], list[float]]` — 窓内のグリッドサンプル時刻列と、連続ペアの motion magnitude 列（`estimate_motion` の `ValueError` は `math.inf` に変換。既存と同じ）。モジュールレベル関数（ワーカーから picklable な名前で呼ぶ）
  - `detect_static_shots(video_path, *, min_duration_s=5.0, sample_interval_s=0.5, max_shots=15, motion_threshold=4.0)` のシグネチャは不変。内部で `probe`（Duration 取得）と `measure_magnitudes` を呼ぶ

テストヘルパーの書き換え方針（**stateless 化**: fork した子プロセスでも同じ結果になるよう、共有イテレータではなく時刻から値を引く）:

- [ ] **Step 1: テストヘルパーを新シームへ書き換え、全テストが通ることを確認（リファクタの起点）**

`tests/video/test_shots.py` の `_patch_video` を差し替える:

```python
def _patch_video(
    monkeypatch: pytest.MonkeyPatch,
    magnitudes: list[float | None],
    sample_interval_s: float = 0.5,
) -> None:
    """Drive the sampling seam with an explicit magnitude series.

    The fake is stateless: a frame's brightness carries its global sample
    index, so a window (or a forked worker) can look its slice up without a
    shared iterator. ``None`` entries make the fake estimator raise.
    """
    duration_s = (len(magnitudes) + 1) * sample_interval_s

    def fake_probe(path):
        from tennis_analytics.io.video import VideoInfo

        assert path == VIDEO
        return VideoInfo(10.0, int(10 * duration_s), duration_s, 64, 48)

    def fake_window(path, *, start_s, stop_s, step_s):
        k_min = math.ceil((start_s - 1e-9) / sample_interval_s)
        k_max = min(math.floor((stop_s + 1e-9) / sample_interval_s), len(magnitudes))
        for k in range(k_min, k_max + 1):
            yield k * sample_interval_s, np.full((8, 8, 3), k % 256, np.uint8)

    def fake_estimate_motion(prev_frame, curr_frame):
        index = int(curr_frame[0, 0, 0])
        value = magnitudes[index - 1]
        if value is None:
            raise ValueError("not enough trackable features to estimate motion")
        return value, 0.0, 0.0

    monkeypatch.setattr(shots, "probe", fake_probe)
    monkeypatch.setattr(shots, "iter_frames_window", fake_window)
    monkeypatch.setattr(shots, "estimate_motion", fake_estimate_motion)
```

- [ ] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/video/test_shots.py -q`
Expected: 全テスト FAIL（`shots` に `probe` / `iter_frames_window` が無い）

- [ ] **Step 3: `shots.py` を実装**

- import を `from tennis_analytics.io.video import iter_frames_window, probe` に変更（`iter_frames` は使わない）
- `measure_magnitudes` を追加: `iter_frames_window(path, start_s=start_s, stop_s=stop_s, step_s=sample_interval_s)` を回し、隣接サンプルで `estimate_motion` → `motion_magnitude`。`ValueError` は `math.inf`
- `detect_static_shots` の採取部を置換:

```python
info = probe(Path(video_path))
sample_count = int(math.floor((info.duration_s - 1e-9) / sample_interval_s)) + 1
if sample_count < 2:
    return []
timestamps, magnitudes = measure_magnitudes(
    Path(video_path),
    start_s=0.0,
    stop_s=(sample_count - 1) * sample_interval_s,
    sample_interval_s=sample_interval_s,
)
```

- 変換部（`trusted` / `smoothed` / `stationary` / runs / candidates）は 1 行も変更しない。旧実装の `samples = list(iter_frames(...))` とイテレーションのみ削除
- docstring の読み出し説明を新挙動へ更新（英語）

- [ ] **Step 4: 実行してパスを確認**

Run: `uv run pytest tests/video/test_shots.py -q && uv run ruff check`
Expected: 14 件全パス（テスト数は増減なし）・クリーン

- [ ] **Step 5: 全テストで退行確認してコミット**

Run: `uv run pytest -q`（Expected: 183 件パス）

```bash
git add src/tennis_analytics/video/shots.py tests/video/test_shots.py
git commit -m "refactor: sample shot magnitudes through a sequential window driver"
```

---

### Task 3: 区間並列化（`workers` 追加と直列一致）

**Files:**
- Modify: `src/tennis_analytics/video/shots.py`
- Test: `tests/video/test_shots.py`

**Interfaces:**
- Consumes: Task 2 の `measure_magnitudes`
- Produces: `detect_static_shots(..., workers: int | None = None)` — `None` は `min(16, os.cpu_count() or 1)`。マージ規則: 窓はペア index 区間 `[a, b)` で、サンプル `a..b` を読む（次窓最初の 1 サンプルをオーバーラップ）。窓 0 の timestamps に各窓の magnitudes（窓 0 以外はその最初の 1 値を除外… 実際には magnitudes は窓ごとに `b - a` 個で重複なし）を順に連結し、timestamps は窓 0 の列に各窓 `timestamps[1:]` を連結する

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_parallel_detection_matches_serial(monkeypatch) -> None:
    magnitudes = [1.0] * 16 + [30.0] * 6 + [1.0] * 40 + [None] + [1.0] * 30
    _patch_video(monkeypatch, magnitudes)
    serial = detect_static_shots(VIDEO, workers=1)
    _patch_video(monkeypatch, magnitudes)
    parallel = detect_static_shots(VIDEO, workers=5)
    assert [s.start_s for s in parallel] == pytest.approx([s.start_s for s in serial])
    assert [s.end_s for s in parallel] == pytest.approx([s.end_s for s in serial])
    assert [s.stability_score for s in parallel] == pytest.approx(
        [s.stability_score for s in serial]
    )
    assert len(parallel) == len(serial) >= 2


def test_workers_clamped_for_short_video(monkeypatch) -> None:
    _patch_video(monkeypatch, [1.0] * 10)  # 5 s: too short for even one window
    assert detect_static_shots(VIDEO, workers=64) == detect_static_shots(VIDEO, workers=1)


def test_cut_on_window_boundary_stays_a_break(monkeypatch) -> None:
    # workers=4 over 90 pairs clamps to W=3, boundaries at pair indices 30, 60:
    # the cut (index 30) lands exactly on a window boundary and must not join.
    magnitudes = [1.0] * 30 + [None] + [1.0] * 59
    _patch_video(monkeypatch, magnitudes)
    serial = detect_static_shots(VIDEO, workers=1)
    _patch_video(monkeypatch, magnitudes)
    parallel = detect_static_shots(VIDEO, workers=4)
    assert len(parallel) == 2 == len(serial)
    assert [s.end_s for s in parallel] == pytest.approx([s.end_s for s in serial])
    assert [s.start_s for s in parallel] == pytest.approx([s.start_s for s in serial])


def test_window_failure_propagates(monkeypatch) -> None:
    def broken_window(path, *, start_s, stop_s, step_s):
        raise ValueError("cannot decode window")
        yield  # pragma: no cover

    _patch_video(monkeypatch, [1.0] * 200)
    monkeypatch.setattr(shots, "iter_frames_window", broken_window)
    with pytest.raises(ValueError):
        detect_static_shots(VIDEO, workers=4)
```

（既存テストは全て `workers` 未指定 = 既定動作のまま通ること。テスト内で ProcessPoolExecutor を monkeypatch しないこと — fork 継承の monkeypatch で回る設計なので、pool の spawn ではなく結果一致で検証する）

- [ ] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/video/test_shots.py -q -k "parallel or clamped or boundary or propagates"`
Expected: FAIL（`workers` 引数不存在で TypeError）

- [ ] **Step 3: 実装**

- `MIN_PAIRS_PER_WINDOW = 30` を定数追加
- `detect_static_shots` に `workers: int | None = None` を追加（`workers < 1` は `ValueError`）
- `sample_count` を算出後、`pairs = sample_count - 1`、`W = max(1, min(effective_workers, math.ceil(pairs / MIN_PAIRS_PER_WINDOW)))`
- `W == 1` なら Task 2 の単窓呼び出し（プールを作らない）
- `W > 1` なら窓境界をペア index で等分（`bounds = [round(i * pairs / W) for i in range(W + 1)]`）し、窓ごとの引数を `(video_path, bounds[i] * sample_interval_s, bounds[i + 1] * sample_interval_s, sample_interval_s)` のタプル列にする（窓 i は `stop_s` のサンプル = 次窓最初のサンプルまで読む。最後の窓は `stop_s = (sample_count - 1) * sample_interval_s`）
- `concurrent.futures.ProcessPoolExecutor` を `mp.get_context("fork")` と共に使い、`pool.map` のタプル引数は `itertools.starmap` に倣うか、ラッパ無しで済むよう `map` + `lambda` 不可なので窓リストをモジュール関数に食わせる形にする（`_measure_task = operator.methodcaller` でもよいが、`pool.map(lambda...)` は fork でも pickle 対象にならないため不可。fork コンテキストならモジュールレベルの `measure_magnitudes` を引数タプルと組にして呼ぶこと）

実装上の注意（決定事項）: `ProcessPoolExecutor.map` は単一引数しか取れない。fork コンテキストではあるが pickle は走るため、引数タプルをばらして呼ぶ**モジュールレベルの薄いラッパ**（例: `_measure_window_task(task: tuple[Path, float, float, float]) -> tuple[list[float], list[float]]`）を `shots.py` に置く

- マージは Interfaces block の規則どおり。`trusted` 以降の変換コードは不変
- マージ後に `len(magnitudes) != sample_count - 1` なら `RuntimeError`（系列欠落の silent 受け入れ防止）

- [ ] **Step 4: 実行してパスを確認**

Run: `uv run pytest tests/video/test_shots.py -q && uv run ruff check`
Expected: 18 件全パス・クリーン

- [ ] **Step 5: 全テスト確認してコミット**

Run: `uv run pytest -q`（Expected: 187 件パス）

```bash
git add src/tennis_analytics/video/shots.py tests/video/test_shots.py
git commit -m "perf: parallelize shot magnitude sampling across video windows"
```

---

### Task 4: `evaluate_calibration.py` の shot モードに `--workers` を通す

**Files:**
- Modify: `scripts/evaluate_calibration.py:132`（`run_shot_mode`）
- Modify: `tests/test_evaluate_calibration_script.py:212,286`（monkeypatch の lambda に `workers` 受け口を足す機械的修正のみ）
- Test: `tests/test_evaluate_calibration_script.py`

**Interfaces:**
- Consumes: Task 3 の `detect_static_shots(video, workers=...)`、既存 CLI の `--workers`
- Produces: `--mode shot` 実行時、`args.workers` がそのまま `detect_static_shots` に渡る

- [ ] **Step 1: 失敗するテストを書く**

```python
def test_shot_mode_forwards_workers(tmp_path, monkeypatch, capsys) -> None:
    module = _load_module()
    seen: dict[str, object] = {}

    def fake_detect(video, *, workers=None):
        seen["workers"] = workers
        return []

    monkeypatch.setattr(module, "detect_static_shots", fake_detect)
    monkeypatch.setattr(sys, "argv", [..., "--mode", "shot", "--workers", "5", ...])
    with pytest.raises(SystemExit):  # no shots found exits 1
        module.main()
    assert seen["workers"] == 5
```

（`[...]` は既存テストが組んでいる `--video`・`--out` の argv を同じ流儀で埋める）

- [ ] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/test_evaluate_calibration_script.py -q -k forwards_workers`
Expected: FAIL（`seen["workers"]` が None）

- [ ] **Step 3: 実装**

`scripts/evaluate_calibration.py:132` を `shots = detect_static_shots(args.video, workers=args.workers)` に変更。既存テストの lambda 2 箇所（:212, :286）を `lambda video, workers=None: ...` に修正（アサーション不変）

- [ ] **Step 4: 実行してパスを確認**

Run: `uv run pytest tests/test_evaluate_calibration_script.py -q && uv run ruff check`
Expected: 全パス・クリーン

- [ ] **Step 5: コミット**

```bash
git add scripts/evaluate_calibration.py tests/test_evaluate_calibration_script.py
git commit -m "feat: pass --workers through to shot detection in evaluation"
```

---

### Task 5: 実動画での速度受入と証跡（S1 再受入）

**Files:**
- Create: `results/s1/speedup/`（`sample1-detect.log`, `sample2-detect.log`, 再受入 JSON・オーバーレイ一式）
- Modify: `STATUS.md`（測定セクションに実行時間を追記）

**Interfaces:**
- Consumes: Task 3 の `detect_static_shots(video, workers=...)`、既存 `scripts/evaluate_calibration.py --mode shot`
- Produces: 受入結論（1 分以内か / 実測値と原因）。次の分岐: 目標超過なら NVDEC 案（設計書・案 2）の判断をユーザーへ諮る

テストコードは書かない（性能測定と結果一致の検証タスク）。一致比較は `pytest.approx` 相当の許容 1e-6 で JSON を突き合わせる。

- [ ] **Step 1: 検出速度を測る**（`uv run python - <<'PY'` で `detect_static_shots` のみを呼び、`time.perf_counter` と `logging` で経過を出力し `results/s1/speedup/sample1-detect.log` へ保存。sample1 で `time` 実測を記録）

Run: `uv run python - <<'PY'（sample1）; PY` → 同様に sample2
Expected: sample1 < 60 s、sample2 < 60 s（4K は目安。超過時は中断せず計測を続けて実測を記録する）

- [ ] **Step 2: 検出結果の一致確認**

`results/s1/sample1-shot/sample1-near-1080p60_shots.json` と `results/s1/sample2-shot/sample2-wide-2160p60_shots.json` の `shots` 配列（start_s / end_s / duration_s / stability_score）が、新実装の結果と 1e-6 以内で一致することを確認。一致しなければ `STATUS.md` に差分値と原因候補を記録し、コードを変える前に相談する

- [ ] **Step 3: ショットモード再受入（評価スクリプト全体）**

Run:
```
uv run python scripts/evaluate_calibration.py --video datasets/samples/sample1-near-1080p60.mp4 --mode shot --workers 16 --out results/s1/speedup/sample1-shot
uv run python scripts/evaluate_calibration.py --video datasets/samples/sample2-wide-2160p60.mp4 --mode shot --workers 16 --out results/s1/speedup/sample2-shot
```
Expected: `S1 acceptance: passed`、high 成功率 1.00、旧 `results/s1/*-shot/` の JSON と shots が一致

- [ ] **Step 4: 全テスト・lint・コミット**

Run: `uv run pytest -q && uv run ruff check`
`STATUS.md` の測定セクションに旧値（11 分 39 秒 / 32 分 17 秒 → 実測）と新値を追記（日本語）

```bash
git add STATUS.md
git commit -m "docs: record shot detection speedup acceptance"
```

---

## 自己レビュー結果（記録）

- Spec 対応: 逐次化（Task 1）、採取/変換分離（Task 2）、並列化とワーカー既定（Task 3）、CLI 配線（Task 4）、メモリ定在化（Task 1 の逐次化で自動達成。Task 1 のテストは結果のみ検証）、実動画受入（Task 5）。欠けなし
- Review Focus の 5 項目は Task 1/3/5 のテストに割り当て済み
- 命名の一体性: `iter_frames_window` / `measure_magnitudes` / `_measure_window_task` / `MIN_PAIRS_PER_WINDOW` は全 Task で同名・同一シグネチャ
