# S2 選手と姿勢 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** フレーム内の人物を検出し、足首キーポイントから靴底の接地点を推定し、S1 のコート校正でコート平面のメートル位置へ変換して、S2 の受入3基準を動画2本×フレームレート2通りで満たす。

**Architecture:** 検出・姿勢の方式に依存しない土台（正解データの読み込み、校正の当て直し、接地点の幾何、マッチングと指標、受入 CLI）を先に作り、人物検出の部品は差し替え可能なバックエンドとして登録する。A（既製の姿勢モデル）と B（torch を実行環境に入れない軽量構成）を git 管理外の使い捨てスパイクとして同じ検査に通し、比較表から勝者を1つ選んで本線へ昇格する。人が付けた接地位置の正解だけが検証の基準であり、モデル出力を正解に流さない。

**Tech Stack:** Python 3.12（実機）、numpy、opencv-python-headless、scipy、pytest、ruff（uv）。モデル実行部はスパイク期間だけ隔離 venv に置き、勝者の依存のみ Task 13 で本線へ移す。

**Spec:** `docs/designs/s2-player-pose-design.md`

**実行方式:** Native（この会話で自らが全タスクを実装する）。合意により Task 7（判定規則）と Task 14（受入記録）の書き上がりに、fresh な view での査読を1回ずつ挟む。

## Global Constraints

- 本線の依存は標準ライブラリ＋`numpy` + `opencv-python-headless` + `scipy` のまま。それ以外を `pyproject.toml` に足すのは Task 13 で勝者が決まってから（Task 10・11 は `spikes/*/.venv` の隔離環境だけで動かす）。
- Python 3.11 以上、public 関数に型注釈、`import *` 禁止。`ruff` の `line-length = 100` を維持。
- 距離はメートル、時間は秒。フレーム数を時間の代わりとして保存しない。
- trustworthy でない結果は `None` または低い確信度で返す。bbox 下端や足首のピクセルを接地点の代用にしない。
- テスト先行。通ったことのないテストは認めない。既存テストを緩めて通すことを禁止する（183件を壊さない）。
- 動画・モデルの重み・`results/` 配下はコミットしない。`datasets/annotations/` も対象外（`datasets/` が ignore 済み）。
- コード・コメント・コミットメッセージは英語。`docs/` と `STATUS.md` は自然な日本語。
- 検査は `uv run pytest -q` と `uv run ruff check .`。
- GPU を使う処理は「使ってよい量の上限」を明示して確保し、確保に失敗したら CPU に落とす。Strata（ローカルLLM）の設定は変更しない。
- システムパッケージ（apt 等）は導入しない。このマシンに ffmpeg / ffprobe は無い前提で書く。
- `spikes/` は git 管理外（Task 10 で `.gitignore` に追記する）。

## Review Focus

1. **影を足と誤る**: 体に続く長い影が足元方向へ伸びるフレームで、影を接地点にせず `contact_px = None` または低い確信度になること → Task 6。
2. **両足が接近／片足のみ**: 両足を揃えた姿勢（左右の靴底が数 px）と、片方の靴だけ見える姿勢で、ツールが正当な入力を弾かず、接地点が1件だけ出ること → Task 1・2・6。
3. **校正が高信頼でないフレーム**: 測定対象から外し、理由を報告すること。低い信頼度の `H` で誤差を数えないこと → Task 9。
4. **30fps 派生版の時刻対応**: 間引き後のファイルが元の偶数番号フレームに対応し、fps と枚数が期待どおりであること → Task 8。
5. **選手でない人**: 審判・ボールキッズ・観客・隣のコートの人が検出されても検出率の分子分母に入らず、コートの内側／外側に分けた誤検出件数として報告されること → Task 7。
6. **かぶり**: 1つの bbox になった検出が2人の正解を兼ねる場合、両方を検出成功に数えつつ `shared_count` に現れること。2人を無理に割らないこと → Task 7。

---

### Task 1: 足元正解データの読み書き `pose/feet_annotation.py`

**Files:**
- Create: `src/tennis_analytics/pose/feet_annotation.py`
- Create: `tests/pose/test_feet_annotation.py`
- Create: `src/tennis_analytics/pose/__init__.py`（中身は空でよい。既存の `court/__init__.py` に倣う）

**Interfaces:**
- Produces:
  - `MIN_PLAYERS = 2`、`MAX_PLAYERS = 5`、`MIN_FOOT_SEPARATION_PX = 8.0`
  - `contact_from_feet(feet_px: Sequence[tuple[float, float]]) -> tuple[float, float]`
  - `@dataclass(frozen=True) class AnnotatedPlayer: label: str; feet_px: tuple[tuple[float, float], ...]; contact_px: tuple[float, float]; fully_in_frame: bool; both_feet_visible: bool; note: str = ""`
  - `@dataclass(frozen=True) class FeetAnnotation: video: str; frame_time_s: float; frame_index: int; image_shape: tuple[int, int]; shot_start_s: float; shot_end_s: float; players: tuple[AnnotatedPlayer, ...]`
  - `save_feet_annotation(ann: FeetAnnotation, path: Path, *, preview: np.ndarray | None = None, preview_path: Path | None = None) -> None`
  - `load_feet_annotation(path: Path) -> FeetAnnotation`

JSON の形は設計 §6.4 と同じ（`frame_index` は `round(frame_time_s × 30.0)` ではなく、呼び出し側が渡した値を書く。`contact_px` は `feet_px` の中点）。検証は `save_feet_annotation` と `load_feet_annotation` の両方で行い、壊れたファイルは書き出し時点で弾く。

- [x] **Step 1: 失敗するテストを書く** `tests/pose/test_feet_annotation.py`

```python
def test_round_trip_keeps_players_and_contact() -> None: ...
def test_contact_from_feet_is_the_midpoint_of_two_clicks() -> None:
    assert contact_from_feet([(10.0, 20.0), (12.0, 24.0)]) == (11.0, 22.0)

def test_one_visible_foot_is_kept_as_is() -> None:
    assert contact_from_feet([(10.0, 20.0)]) == (10.0, 20.0)

def test_single_player_file_is_rejected() -> None: ...          # ValueError, "player" を含む
def test_duplicate_labels_are_rejected() -> None: ...
def test_coordinate_outside_the_image_is_rejected() -> None: ...
def test_time_outside_the_shot_window_is_rejected() -> None: ...
def test_two_feet_closer_than_8_px_in_one_player_are_rejected() -> None: ...
def test_two_players_whose_feet_are_3_px_apart_are_accepted() -> None: ...
def test_preview_marks_every_contact_point(tmp_path: Path) -> None: ...
```

- [x] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/pose/test_feet_annotation.py -q`
Expected: FAIL（`No module named 'tennis_analytics.pose'`）

- [x] **Step 3: `src/tennis_analytics/pose/feet_annotation.py` を実装する**

検証は `_validate(ann)` に集約し、`save` は `_validate` → JSON 書き出し（`ensure_ascii=False`, `indent=2`）→ 必要なら `preview` に接地点クロマと `label` を描いて `preview_path` へ PNG、の順。読み込み時は欠落キー・型・範囲を同じ `_validate` と `_player_from_json` で通す。

- [x] **Step 4: 実行して成功を確認**

Run: `uv run pytest tests/pose/test_feet_annotation.py -q`
Expected: PASS

- [x] **Step 5: ruff と全体**

Run: `uv run ruff check . && uv run pytest -q`
Expected: クリーン、既存183件も含め全件 PASS

- [x] **Step 6: Commit**

```bash
git add src/tennis_analytics/pose tests/pose
git commit -m "feat(pose): add foot contact ground truth reader and writer"
```

---

### Task 2: 校正済み静止ショットの引き当てと正解書き出しツール

**Files:**
- Create: `src/tennis_analytics/pose/shot_calibration.py`
- Create: `scripts/annotate_feet.py`
- Create: `tests/pose/test_shot_calibration.py`
- Create: `tests/test_annotate_feet_script.py`

**Interfaces:**
- Consumes: `tennis_analytics.video.shots.detect_static_shots(...) -> list[Shot]`、`tennis_analytics.court.calibration.calibrate_shot(video_path: Path, shot: Shot, *, num_samples: int = 10) -> Calibration`、`save_calibration` / `load_calibration`、Task 1 の `save_feet_annotation`
- Produces:
  - `shot_at(video: Path, t_s: float, *, step_s: float = 1.0) -> Shot | None`（`t_s` を含む静止ショット。無ければ `None`）
  - `cached_shot_calibration(video: Path, shot: Shot, cache_dir: Path, *, num_samples: int = 10) -> Calibration`（`cache_dir / f"{video.stem}_shot_{start_s:.1f}_{end_s:.1f}.json"` に保存。既存取引は読み込む。`detect_static_shots` の結果を `cache_dir / f"{video.stem}_shots.json"` に保存し、2回目以降の走査を省く）

`scripts/annotate_feet.py` の CLI（GUI ピックは Task 3 の手順書にある使い捨てスニペットが行い、このスクリプトは座標列を受け付けて正解ファイルを書く。4隅の `scripts/annotate_corners.py` と同じ役割分担）:

```
--video PATH            必須
--time FLOAT            必須（秒）
--points TEXT           必須 "x1,y1;x2,y2|x1,y2" （選手は | 、足は ; ）
--out-of-frame TEXT     画面外として印する label のカンマ区切り（既定は空）
--one-foot TEXT         片足のみ visible な label のカンマ区切り（既定は空）
--out DIR               既定 datasets/annotations/feet
--frame-dir DIR         既定 results/s2/frames（ピック用 PNG の書き出し先）
--preview PATH          既定 results/s2/feet_preview.png
--cache-dir DIR         既定 results/s2/shot_calibration
--write-frame           指定時、対象フレームを --frame-dir に PNG で出して終了する
```

- [x] **Step 1: 失敗するテストを書く** `tests/pose/test_shot_calibration.py`

```python
def test_shot_at_returns_the_containing_static_shot(tmp_path: Path) -> None: ...
def test_shot_at_returns_none_outside_any_shot(tmp_path: Path) -> None: ...
def test_cached_shot_calibration_writes_then_reuses_the_file(tmp_path: Path, monkeypatch) -> None: ...
```

`test_cached_shot_calibration_...` は `monkeypatch` で `calibrate_shot` を偽 `Calibration` に置き換え、呼び出し回数が1回になること（2回目呼び出しで偽関数が呼ばれないこと）でキャッシュを証明する。

- [x] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/pose/test_shot_calibration.py -q`
Expected: FAIL（`shot_at` が無い）

- [x] **Step 3: `shot_at` と `cached_shot_calibration` を実装**

`shot_at` は `detect_static_shots`（既定の `step_s` を `step_s` 引数で渡す）で走査し、`shot.start_s <= t_s <= shot.end_s` を返す。走査結果が重い場合は上記の shots JSON キャッシュを使う。

- [x] **Step 4: 失敗するテストを書く** `tests/test_annotate_feet_script.py`

`tests/fixtures/` に静的な合成コート動画（60fps・120フレーム、Task 8 のヘルパーを先に作って共通化してよい）を置くヘルパーを使い、`subprocess` で実行する。

```python
def test_script_writes_annotation_and_preview(tmp_path: Path) -> None: ...      # datasets 外へ --out を向ける
def test_script_refuses_a_time_outside_a_static_shot(tmp_path: Path) -> None: ...  # 終了コード非0、stdout に "shot"
def test_script_marks_out_of_frame_and_one_foot_labels(tmp_path: Path) -> None: ...
def test_write_frame_flag_only_exports_the_png(tmp_path: Path) -> None: ...
```

- [x] **Step 5: 実行して失敗を確認 → `scripts/annotate_feet.py` を実装 → 成功を確認**

Run: `uv run pytest tests/test_annotate_feet_script.py -q`
Expected: 実装前は FAIL、実装後は PASS

実装の要点: `probe` で解像度と fps を取り、`shot_at` が `None` なら `raise SystemExit("no static shot contains ...")`。`calibrate_shot` 経由の `confidence != "high"` は**警告を出して続行**する（人が選んだフレームの取り直しを軽くするため。合否判定で Task 9 が除外する）。`frame_index` は `round(time × fps)`。`contact_px` は `contact_from_feet`。

- [x] **Step 6: ruff と全体 → Commit**

```bash
uv run ruff check . && uv run pytest -q
git add src/tennis_analytics/pose/shot_calibration.py scripts/annotate_feet.py tests/
git commit -m "feat(pose): add foot annotation writer with shot gate"
```

---

### Task 3: 足元の正解付け手順書と、人がラベルを付ける待ち点

**Files:**
- Create: `docs/annotation-guide-feet.md`（日本語）
- Modify: `docs/annotation-guide.md`（先頭に足元手順への導線を1行追加。4隅の手順は書き換えない）

**Interfaces:**
- Consumes: Task 2 の `scripts/annotate_feet.py`、`load_feet_annotation`
- Produces: 人が 20 フレーム分の正解を付けるための手順。後続タスクは `datasets/annotations/feet/*.json` がこの手順で生成される前提で書く。

- [x] **Step 1: 手順書を書く**

`docs/annotation-guide.md` と同じ体裁で、次を含む: 接地位置の定義（**2足の靴底の接地点の中点**。片足のみ視認ならその足）／ピックは左足→右足の順、片足なら Enter で1点確定／`f` 画面外、`o` 片足のみ、`u` 1人戻る、`q` 中止／`--write-frame` で PNG を出す命令、GUI なしの環境なので 4隅と同じ使い捨て GUI 環境（`uv run --no-project --with numpy --with opencv-python`）でピックする、得られた座標列を `--points` に貼る、`--preview` で4人分の印を目視確認する、`load_feet_annotation` で読み戻して確認する。使い捨てのピック用スニペットは手順書に埋め込み、リポジトリには置かない（4隅の手順と同じ扱い）。

- [x] **Step 2: フレーム選びの条件を書き、候補時刻を出す**

手順書に明記する条件: **`high` の静止ショットの中**／4人全員が頭頂から靴底まで画面内、放送用オーバーレイ（`sample1` の左上スコアボード等）に1pxも重ならない／影が靴底と繋がって見えてよい（影判定の実力は Task 14 で見える）。`sample2` は安定ショットが 72.5〜91.0 s と 393.5〜400.5 s、`sample1` は動画全域の1ショット。10フレームは派生版のコストを抑えるため短い窓に固めて選ぶ。候補時刻表を `results/s2/frame-candidates.md` に出す（git 管理外）。

- [x] **Step 3: 手順書どおりの乾式確認**

`sample2` の shot00 内で1時刻を選び、`--write-frame` → 適当な座標8点 → `--preview` → `load_feet_annotation` の読み戻しまで、`--out results/s2/guide-check/` で通す（`datasets/annotations/feet/` には書かない）。

Run: `uv run python scripts/annotate_feet.py --video datasets/samples/sample2-wide-2160p60.mp4 --time 80.0 --write-frame --frame-dir results/s2/guide-check`
Expected: PNG が1枚出て、`shape` が `(2160, 3840, 3)` と表示される

- [x] **Step 4: Commit**

```bash
git add docs/annotation-guide.md docs/annotation-guide-feet.md
git commit -m "docs(s2): add foot contact annotation guide"
```

- [x] **Step 5: 人に引き渡す（待ち点）**

人が 20 フレーム分の正解を `datasets/annotations/feet/` に置く。Task 4〜9 は正解が無くても進め、Task 10 以降は正解が必要。**ここで一度人に報告し、ラベル付けを待つ。**

---

### Task 4: 校正変換の集約 `court/project.py`

**Files:**
- Create: `src/tennis_analytics/court/project.py`
- Create: `tests/court/test_project.py`

**Interfaces:**
- Consumes: `tennis_analytics.court.calibration.Calibration`（`H`, `k1`, `image_shape`）、`court.homography.image_to_court` / `court_to_image`
- Produces:
  - `to_court_meters(cal: Calibration, pts_px: np.ndarray) -> np.ndarray`
  - `to_image_pixels(cal: Calibration, pts_m: np.ndarray) -> np.ndarray`

- [x] **Step 1: 失敗するテストを書く** `tests/court/test_project.py`

```python
def test_round_trip_through_project_recovers_court_points() -> None: ...   # k1 != 0 で 1e-6 m 以内
def test_project_applies_distortion_that_the_bare_homography_does_not() -> None:
    # k1 = -0.2 の Calibration で、to_court_meters の結果が
    # image_to_court(cal.H, pts)（k1 無指定）と異なることを示す
def test_only_project_calls_the_bare_conversion_functions() -> None:
    # src/tennis_analytics 配下で image_to_court( / court_to_image( を呼ぶのは
    # court パッケージ内と court/project.py のだけに限定されていることを assert する
```

- [x] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/court/test_project.py -q`
Expected: FAIL（`No module named 'tennis_analytics.court.project'`）

- [x] **Step 3: 実装**

`to_court_meters` は `image_to_court(cal.H, pts, k1=cal.k1, image_shape=cal.image_shape)` の薄いラッパー、`to_image_pixels` は逆方向。座標入力 `(N, 2)` を受け、1点 `(2,)` は内部で `(1, 2)` に直して `(2,)` で返す。

- [x] **Step 4: 実行して成功を確認 → ruff → Commit**

```bash
uv run pytest tests/court/test_project.py -q && uv run ruff check .
git add src/tennis_analytics/court/project.py tests/court/test_project.py
git commit -m "feat(court): funnel court-pixel conversions through one projection module"
```

---

### Task 5: 観測のデータ契約とバックエンド登録 `detect/base.py`

**Files:**
- Create: `src/tennis_analytics/detect/base.py`
- Create: `src/tennis_analytics/detect/__init__.py`
- Create: `tests/detect/test_base.py`

**Interfaces:**
- Consumes: Task 4 の `to_court_meters`
- Produces:
  - `@dataclass(frozen=True) class PersonObservation`（設計 §6.2 と同一のフィールド: `bbox_px: tuple[float, float, float, float]`、`key_px: dict[str, tuple[float, float]]`、`key_conf: dict[str, float]`、`contact_px: tuple[float, float] | None`、`contact_m: tuple[float, float] | None`、`contact_conf: float`、`confidence: float`、`backend: str`）
  - `ANKLE_KEYS = ("left_ankle", "right_ankle")`
  - `class PersonBackend(Protocol): name: str; def detect(self, frame_bgr: np.ndarray) -> list[PersonObservation]: ...; def stats(self) -> dict[str, float]: ...`（`stats` は既定で `return {}` を実装できる形状にする）
  - `register_backend(name: str, factory: Callable[[], PersonBackend]) -> None`
  - `get_backend(name: str) -> PersonBackend`（未登録は `KeyError`。メッセージに `available_backends()` を列挙）
  - `available_backends() -> tuple[str, ...]`
  - `with_court_position(obs: PersonObservation, cal: Calibration) -> PersonObservation`（`contact_px` が `None` なら `contact_m = None` のまま同じオブジェクトを返す）

- [x] **Step 1: 失敗するテストを書く** `tests/detect/test_base.py`

```python
def test_registered_backend_is_returned_by_name() -> None: ...
def test_unknown_backend_lists_the_available_names() -> None: ...
def test_with_court_position_fills_contact_m() -> None: ...
def test_with_court_position_keeps_none_contact() -> None: ...
```

- [x] **Step 2: 実行して失敗を確認 → Step 3: 実装 → Step 4: 成功を確認**

Run: `uv run pytest tests/detect/test_base.py -q`
Expected: 実装前 FAIL、実装後 PASS

- [x] **Step 5: ruff → Commit**

```bash
uv run ruff check . && uv run pytest -q
git add src/tennis_analytics/detect tests/detect
git commit -m "feat(detect): add person observation contract and backend registry"
```

---

### Task 6: 接地点の幾何 `pose/contact.py`

**Files:**
- Create: `src/tennis_analytics/pose/contact.py`
- Create: `tests/pose/test_contact.py`

**Interfaces:**
- Consumes: なし（画像と座標だけを受ける）
- Produces:
  - `MIN_CONTACT_CONF = 0.3`
  - `@dataclass(frozen=True) class ContactEstimate: px: tuple[float, float] | None; conf: float; reason: str`（`reason` は `"ok"` / `"no_feet_visible"` / `"in_shadow"` / `"off_frame"`）
  - `estimate_contact(image_bgr: np.ndarray, ankles_px: Sequence[tuple[float, float]], person_bottom_px: float) -> ContactEstimate`

- [x] **Step 1: 失敗するテストを書く** `tests/pose/test_contact.py`

合成フレーム（コートを均一な青、影を一様な暗い細長領域として描く）で検証する。

```python
def test_contact_sits_at_the_shoe_bottom_under_the_ankle() -> None: ...
def test_two_ankles_average_to_the_midpoint() -> None: ...
def test_one_ankle_is_used_as_is() -> None: ...
def test_no_ankles_reports_no_feet_visible_with_zero_confidence() -> None: ...
def test_long_uniform_shadow_is_not_taken_as_the_contact_point() -> None:
    # 足元から手前へ数 m 伸びる一様な暗い影を描いたフレームで、
    # result.reason == "in_shadow" かつ result.px が影の内部にないこと
def test_contact_below_the_image_edge_is_reported_off_frame() -> None: ...
def test_confidence_is_zero_when_px_is_none() -> None: ...
```

- [x] **Step 2: 実行して失敗を確認**

Run: `uv run pytest tests/pose/test_contact.py -q`
Expected: FAIL

- [x] **Step 3: 実装**

候補点は足首（複数なら中点）から `person_bottom_px` まで縦に下ろした点。影の判定は、候補点付近のパッチ輝度と、その上下左右のコート面輝度の比が既定の暗さ比（`SHADOW_DARKNESS_RATIO = 0.6`）を下回り、かつ暗い連結成分が縦長（高さ/幅 ≥ 3）で人物側端まで続いている場合 `in_shadow`。数値はテストの合成画像で決める（実装者が動かしてよいが、テストを緩めて通すことは禁止）。

- [x] **Step 4: 実行して成功を確認 → ruff → Commit**

```bash
uv run pytest tests/pose/test_contact.py -q && uv run ruff check .
git add src/tennis_analytics/pose/contact.py tests/pose/test_contact.py
git commit -m "feat(pose): estimate ground contact point with shadow rejection"
```

---

### Task 7: マッチングと受入指標 `pose/evaluate.py`

**Files:**
- Create: `src/tennis_analytics/pose/evaluate.py`
- Create: `tests/pose/test_evaluate.py`

**Interfaces:**
- Consumes: Task 1 `FeetAnnotation`、Task 5 `PersonObservation` / `ANKLE_KEYS`、`court.geometry.HALF_LENGTH_M` / `HALF_WIDTH_M`
- Produces:
  - `DETECTION_RATE_MIN = 0.95`、`ERROR_MEDIAN_MAX_M = 0.5`、`ERROR_P90_MAX_M = 1.0`、`ANKLE_RATE_MIN = 0.9`、`ANKLE_CONF_MIN = 0.3`、`BBOX_EXPAND_RATIO = 0.05`、`COURT_MARGIN_M = 2.0`
  - `@dataclass(frozen=True) class PlayerMeasurement: video: str; frame_time_s: float; label: str; detected: bool; error_m: float | None; ankle_visible: bool | None; shared: bool; in_denominator: bool`
  - `@dataclass(frozen=True) class FrameReport: video: str; frame_time_s: float; players: tuple[PlayerMeasurement, ...]; unmatched_on_court: int; unmatched_off_court: int`
  - `@dataclass(frozen=True) class VideoSummary: video: str; n_annotated: int; n_scored: int; detection_rate: float; error_median_m: float | None; error_p90_m: float | None; ankle_rate: float; spurious_on_court: int; spurious_off_court: int; shared_count: int`
  - `match_frames(annotations: Sequence[FeetAnnotation], observations: Mapping[float, Sequence[PersonObservation]]) -> list[FrameReport]`
  - `summarise(reports: Sequence[FrameReport]) -> list[VideoSummary]`
  - `passes(summary: VideoSummary) -> bool`

判定規則（設計 §6.6 と同じ。テストで固定する）:

- 候補 = `contact_m` がコート（外周＋`COURT_MARGIN_M`）の内側か、`contact_m` が `None` のときは `bbox_px` の下辺中点を変換した点が内側、のいずれかを満たす観測。外側は誤検出候補に回す。
- マッチ = 候補のうち、bbox を高さの `BBOX_EXPAND_RATIO` だけ上下左右に拡張した矩形が正解の `contact_px` を含むもの。複数なら `confidence` 最大を1件採用。
- 1件の観測が2人分の正解に採用されたら、両方 `detected=True`・`shared=True`。
- `error_m` は正解 `contact_px` を `to_court_meters` した点と `contact_m` のユークリッド距離。採用した観測の `contact_m` が `None` なら `error_m = None`（検出成功、誤差分布には入れない）。
- `ankle_visible` は `ANKLE_KEYS` のいずれかの `key_conf >= ANKLE_CONF_MIN`。未検出なら `None`。
- `in_denominator` は `fully_in_frame` の人だけ `True`。検出率の分母はこれ。
- どの正解にも採用されなかった候補は `unmatched_on_court`、コート外は `unmatched_off_court`。

- [x] **Step 1: 失敗するテストを書く** `tests/pose/test_evaluate.py`

```python
def test_error_is_the_metric_distance_between_truth_and_output() -> None: ...   # 0.5 m 一致の例
def test_missed_player_counts_against_detection_rate_only() -> None: ...        # error_m は分布に入らない
def test_player_not_fully_in_frame_leaves_the_denominator() -> None: ...
def test_one_bbox_covering_two_players_marks_both_shared() -> None: ...         # shared_count == 1
def test_umpire_outside_the_court_margin_is_off_court_spurious() -> None: ...   # 検出率に影響しない
def test_low_contact_confidence_is_still_counted_as_detected() -> None: ...
def test_ankle_below_confidence_threshold_is_not_visible() -> None: ...
def test_p90_uses_the_agreed_percentile_of_the_error_list() -> None: ...        # 10件で9番目
def test_passes_requires_all_three_thresholds_for_one_video() -> None: ...
```

- [x] **Step 2: 実行して失敗を確認 → Step 3: 実装 → Step 4: 成功を確認**

Run: `uv run pytest tests/pose/test_evaluate.py -q`
Expected: 実装前 FAIL、実装後 PASS

- [x] **Step 5: ruff → Commit**

```bash
uv run ruff check . && uv run pytest -q
git add src/tennis_analytics/pose/evaluate.py tests/pose/test_evaluate.py
git commit -m "feat(pose): add player measurement matching and acceptance metrics"
```

---

### Task 8: 30fps 派生版を作る `scripts/make_30fps.py`

**Files:**
- Create: `src/tennis_analytics/io/thinning.py`
- Create: `scripts/make_30fps.py`
- Create: `tests/test_make_30fps_script.py`
- Modify: `tests/fixtures/`（合成動画ヘルパー `tests/fixtures/synthetic_video.py` を新規、既存の `tests/court/fixtures/` には触れない）

**Interfaces:**
- Consumes: `tennis_analytics.io.video.probe`
- Produces:
  - `scripts/make_30fps.py --input PATH --out PATH [--start-s FLOAT] [--end-s FLOAT] [--keep-every INT=2]`
  - `write_thinned_video(input_path: Path, out_path: Path, *, start_s: float | None, end_s: float | None, keep_every: int = 2) -> tuple[int, float]`（書き出した枚数と出力 fps。`scripts/make_30fps.py` から import できる形で `src` 側に置くのは `tennis_analytics/io/thinning.py`）

`cv2.VideoWriter_fourcc(*"mp4v")` を使い、`probe(input).fps / keep_every` を `VideoWriter` の fps に渡す。音源は扱わない。`--start-s` / `--end-s` で窓を絞れるようにする（設計 §4 の派生コスト抑制）。

- [x] **Step 1: 失敗するテストを書く** `tests/test_make_30fps_script.py`

`tests/fixtures/synthetic_video.py` に `write_static_video(path: Path, *, fps: float, frames: int, marker_offset: int = 0) -> None`（縦縞の位置をフレーム番号に比例させた合成フレームを `mp4v` で書く）を用意し、それを使う。

```python
def test_thinned_video_has_half_the_frames_at_half_the_rate(tmp_path: Path) -> None: ...
def test_thinned_frame_matches_the_even_source_frame(tmp_path: Path) -> None:
    # 派生版の t 秒のフレームが、元の 2*round(t*fps) 番のフレームと
    # 隣接フレームより一致することを縮小画像の平均絶対差で示す
def test_window_flags_limit_the_written_range(tmp_path: Path) -> None: ...
def test_keep_every_other_than_two_is_applied(tmp_path: Path) -> None: ...
```

- [x] **Step 2: 実行して失敗を確認 → Step 3: `src/tennis_analytics/io/thinning.py` と `scripts/make_30fps.py` を実装 → Step 4: 成功を確認**

Run: `uv run pytest tests/test_make_30fps_script.py -q`
Expected: 実装前 FAIL、実装後 PASS

- [x] **Step 5: ruff → Commit**

```bash
uv run ruff check . && uv run pytest -q
git add src/tennis_analytics/io/thinning.py scripts/make_30fps.py tests/test_make_30fps_script.py tests/fixtures/synthetic_video.py
git commit -m "feat(io): add frame-thinned video writer for 30fps checks"
```

---

### Task 9: 受入検査 CLI `scripts/evaluate_players.py`

**Files:**
- Create: `scripts/evaluate_players.py`
- Create: `tests/test_evaluate_players_script.py`
- Create: `tests/fixtures/s2_stub_backend.py`

**Interfaces:**
- Consumes: Task 1 `load_feet_annotation`、Task 2 `shot_at` / `cached_shot_calibration`、Task 5 `get_backend` / `register_backend` / `with_court_position`、Task 7 `match_frames` / `summarise` / `passes`、`viz.overlay.draw_court_overlay`
- Produces:

```
--video PATH            必須
--annotations DIR       既定 datasets/annotations/feet
--backend NAME          必須（登録名）
--backend-module TEXT   追加 import するモジュールパス（スパイク用。既定は空）
--out DIR               既定 results/s2/final
--cache-dir DIR         既定 results/s2/shot_calibration
--timing INT            指定件数だけ追加で流し、処理速度と backend.stats() を metrics.json に足す
```

出力は `<out>/<video stem>/` に `detections.csv`（列: `t, backend, det_index, x0, y0, x1, y1, contact_u, contact_v, x_m, y_m, confidence, contact_conf`）、`metrics.json`（`VideoSummary` を dict にしたもの、`--timing` があれば `timing` と `backend_stats` も）、オーバレイ PNG（コートの重ね描き＋観測の bbox・接地点・`label` 正解印）。合否が基準外なら終了コード 1。

- [x] **Step 1: 失敗するテストを書く** `tests/test_evaluate_players_script.py`

`tests/fixtures/s2_stub_backend.py` に `register_backend("stub", StubBackend)` を実行するモジュールを用意する（`StubBackend.detect` は、環境変数 `S2_STUB_PLAN` に指定した JSON で観測リストを時系列ごと返す。GPU 不要）。合成動画＋合成 `FeetAnnotation`（`--annotations` は一時ディレクトリ）で `subprocess` 実行する。

```python
def test_script_writes_csv_metrics_and_overlays(tmp_path: Path) -> None: ...
def test_csv_header_matches_the_agreed_columns(tmp_path: Path) -> None: ...
def test_all_missed_stub_exits_nonzero(tmp_path: Path) -> None: ...
def test_frame_in_a_low_confidence_shot_is_skipped_with_a_reason(tmp_path: Path) -> None:
    # metrics.json の "skipped" に時刻と理由 "confidence=low" が入ること
def test_backend_module_flag_registers_an_extra_backend(tmp_path: Path) -> None: ...
def test_timing_flag_adds_speed_and_backend_stats(tmp_path: Path) -> None: ...
```

- [x] **Step 2: 実行して失敗を確認 → Step 3: 実装 → Step 4: 成功を確認**

Run: `uv run pytest tests/test_evaluate_players_script.py -q`
Expected: 実装前 FAIL、実装後 PASS

実装の要点: 正解を `frame_time_s` 順に並べ、`shot_at` で_shot_を引き当て、`cached_shot_calibration` の `confidence != "high"` は観測を通さず `skipped` に記録。`get_backend` の `detect` は 1フレームずつ呼び、`with_court_position(obs, cal)` で `contact_m` を埋めてから `match_frames` へ渡す。`--backend-module` は `importlib.import_module` で読み、登録副作用を待つ。

- [x] **Step 5: ruff と全体 → Commit**

```bash
uv run ruff check . && uv run pytest -q
git add scripts/evaluate_players.py tests/test_evaluate_players_script.py tests/fixtures/s2_stub_backend.py
git commit -m "feat(eval): add player detection acceptance evaluator"
```

---

### Task 10: スパイク A（既製の姿勢モデル）

テスト先行のタスクではない。設計 §6.7 のとおり、数値が出たら終わり。プロダクトコードには何も足さない。

**Files:**
- Create: `spikes/s2_a/requirements.txt`
- Create: `spikes/s2_a/__init__.py`、`spikes/s2_a/ultralytics_backend.py`
- Create: `results/s2/spike-comparison.md`（A 用の行を埋める）
- Modify: `.gitignore`（`spikes/` を追記する。`spikes/` 配下は git に載せないが、`.gitignore` の変更自体はコミットする。設計 §5 の `spikes/s2-a/` は import できるよう `spikes/s2_a/` とアンダースコアにする）

**Interfaces:**
- Consumes: Task 5 `PersonObservation` / `register_backend`、Task 6 `estimate_contact`、Task 9 の CLI
- Produces: `register_backend("ultralytics", ...)` を登録するモジュール `spikes.s2_a.ultralytics_backend`（`PYTHONPATH=.` で import できる位置に置く）と、`results/s2/spike-a/<video stem>/` の検査出力

- [x] **Step 1: 隔離環境を作る**（プロジェクト環境には torch を入れない）

```bash
mkdir -p spikes/s2_a && uv venv spikes/s2_a/.venv
uv pip install --python spikes/s2_a/.venv/bin/python -e . ultralytics "torch>=2.4"
```

Expected: `spikes/s2_a/.venv/bin/python -c "import ultralytics, tennis_analytics"` が成功する。依存衝突（`opencv-python` と `opencv-python-headless`）で止まったら、`--override` ではなく `uv pip install --no-deps` と必要パッケージの明示指定で解決する。

- [x] **Step 2: バックエンドを作る**

`UltralyticsBackend`（`name = "ultralytics"`）は `YOLO(<重み>)` を `imgsz=1280` で呼び、COCO 17点を `key_px` / `key_conf` へ写し、人物マスクは `model(..., ret_masks=True)` が無ければ bbox 下端＋`estimate_contact` で代用する。`stats()` は `torch.cuda.max_memory_allocated()` を MB に換えた `{"peak_gpu_mb": ...}` を返す。GPU は `torch.cuda.set_per_process_memory_fraction` で**上限 3 GB** を確保し、`torch.cuda.OutOfMemoryError` を捕まえて CPU に落ち、その旨を `stats()["device"]` に出す。重みは `weights/` に置く。

- [x] **Step 3: 正解20フレームに検査を通す**

```bash
PYTHONPATH=. spikes/s2_a/.venv/bin/python scripts/evaluate_players.py \
  --video datasets/samples/sample1-near-1080p60.mp4 --backend ultralytics \
  --backend-module spikes.s2_a.ultralytics_backend --out results/s2/spike-a
```
Expected: `results/s2/spike-a/sample1-near-1080p60/metrics.json` が出る（`sample2` も同様）。人が付けた正解がまだなら Task 3 の待ち点まで待つ。

- [x] **Step 4: 速度実測（300フレーム）**

```bash
PYTHONPATH=. spikes/s2_a/.venv/bin/python scripts/evaluate_players.py \
  --video datasets/samples/sample1-near-1080p60.mp4 --backend ultralytics \
  --backend-module spikes.s2_a.ultralytics_backend --out results/s2/spike-a --timing 300
```
Expected: `metrics.json` の `timing` に 1フレームあたり秒数と使用デバイス、`backend_stats` にピーク GPU MB が入る。CPU と GPU で1回ずつ。

- [x] **Step 5: 比較表に A の列を埋めて Commit（結果ファイルはコミットしない）**

`results/s2/spike-comparison.md` に設計 §5 の軸どおり数値を記入し、失敗・未計測は空欄と理由を書く。コミットするのは `.gitignore` と、`spike-comparison.md` を `docs/` 等に写すならそのドキュメントのみ。

---

### Task 11: スパイク B（torch を実行環境に入れない構成）

Task 10 と同じ形のプロブ。設計 §5-B の取り決め（公式配布のみ／変換は使い捨て環境で一度だけ／半日を上限）を守る。

**Files:**
- Create: `spikes/s2_b/requirements.txt`
- Create: `spikes/s2_b/__init__.py`、`spikes/s2_b/<backend>_backend.py`
- Create: `spikes/s2_b/SOURCES.md`（ダウンロード元 URL と SHA256）

- [x] **Step 1: 重みを確定する（半日箱の開始）**

第一候補は MoveNet MultiPose Thunder（検出ボックス＋17点、Apache-2.0）。公式配布のアーティファクトのみを使い、`SOURCES.md` に URL と SHA256 を記録する。公式に非 torch 実行のアーティファクトが無く、MMPose `.pth` からの変換が必要な場合、変換は `uv run --no-project --with ...` の使い捨て環境で行い、**半日を超えたら打ち切って「B案は公式の非 torch アーティファクトが無いため比較不能」を比較表に書く**。

- [x] **Step 2: バックエンドを実装**（`register_backend("torchfree", ...)`）

前処理（リサイズ／正規化）と後処理（NMS、キーポイント復号）を自前で書く。`PersonObservation` への写像と接地点は Task 6 を共通利用する。`stats()` はプロセス RSS MB と推論1件の中央値秒を返す。

- [x] **Step 3: Task 10 の Step 3・4 を同じコマンドで繰り返す**（`--backend torchfree --backend-module spikes.s2_b.<...>_backend --out results/s2/spike-b`）

- [x] **Step 4: 比較表に B の列を埋める**

動かなかった場合は、試したコマンドと失敗理由を同じ表に記録する（数値の空欄だけで終わらせない）。

---

### Task 12: 比較表の確定と本線の決定（人間が判断する待ち点）

**Files:**
- Modify: `results/s2/spike-comparison.md`

- [x] **Step 1: 表を完成させる**（A・B・（動かなければ）不能理由。軸は設計 §5 の比較表の見出しどおり）

- [x] **Step 2: 人に渡して判断を仰ぐ（待ち点）**

表と、各列の数字が出た理由を日本語で添えて報告する。**勝者をこちらで決めずに**待ってください（設計の合意は「総合的に判断する」）。判断結果を `results/s2/spike-comparison.md` の末尾に日付付きで記録する。

- [x] **Step 3: 判断を STATUS.md に一行追記して Commit**

```bash
git add STATUS.md
git commit -m "docs(s2): record the chosen detection backend from the spike comparison"
```

---

### Task 13: 勝者を本線へ昇格

**Files:**
- Create: `src/tennis_analytics/detect/<winner>.py`（`<winner>` は Task 12 の判断で決める。例: `pose_model.py` に寄せる）
- Create: `tests/detect/test_<winner>.py`
- Modify: `pyproject.toml`（勝者の依存を追加。A なら `ultralytics` と torch 系の GPU 版インデックス指定、B なら実行時ランタイム1つ）
- Modify: `README.md`（導入手順に重みの取得を追記、日本語）

**Interfaces:**
- Consumes: Task 5 の契約（`PersonBackend`）、Task 6 の `estimate_contact`
- Produces: `register_backend("<winner>", ...)` を import 副作用で登録する本線モジュール。`scripts/evaluate_players.py` は `--backend-module tennis_analytics.detect.<winner>` で読む（既定の import にはしない。既製の torch 系を毎回読み込まないため）

- [x] **Step 1: 失敗するテストを書く**（モデル本体は呼ばない）

```python
def test_keypoints_map_to_coco_names_and_confidence() -> None: ...   # 偽の推論結果を受け取る
def test_contact_is_taken_from_estimate_contact_and_projected() -> None: ...
def test_contact_is_none_when_the_estimator_refuses() -> None: ...
def test_importing_the_module_registers_the_backend_name() -> None: ...
def test_gpu_memory_fraction_is_capped_before_inference(monkeypatch) -> None: ...
```

推論部は `_run_inference(frame: np.ndarray) -> list[dict]` のように推論だけを切り出した薄い関数にし、テストは monkeypatch で偽結果を返す。GPU が無い環境でも `pytest` が通るようにする。

- [x] **Step 2: 実行して失敗を確認 → Step 3: 昇格実装＋依存追加 → Step 4: 成功を確認**

Run: `uv sync && uv run pytest -q`
Expected: 新規テスト含め全件 PASS（`uv sync` で解決できない GPU 版 torch は `[tool.uv.sources]` / `[[tool.uv.index]]` で公式インデックスを指定して解決する。解決できなければ人間に報告し、`uv run --no-project` 運用にしない理由を添える）

- [x] **Step 5: ruff と全体 → Commit**

```bash
uv run ruff check . && uv run pytest -q
git add pyproject.toml src/tennis_analytics/detect tests/detect README.md
git commit -m "feat(detect): promote the chosen person backend into the package"
```

---

### Task 14: 受入実行と記録

**Files:**
- Create: `results/s2/acceptance.md`（日本語。git 管理外）
- Modify: `STATUS.md`（150行以内を保つ）
- Modify: `docs/roadmap.md`（S2 の状態。合格なら「完了」、次の「次」は S3）

- [x] **Step 1: 正解フレームを含む窓で 30fps 派生版を作る**

```bash
uv run python scripts/make_30fps.py --input datasets/samples/sample1-near-1080p60.mp4 \
  --out datasets/samples/sample1-near-1080p30.mp4 --start-s <窓開始> --end-s <窓終了>
```
Expected: 標準出力に書き出し枚数と fps。`frame_at` で窓内の1時刻を読み、元の偶数番号フレームと見かけが一致することを人が1枚確認する。

- [x] **Step 2: 4通り（動画2 × フレームレート2）で受入検査を回す**

```bash
for v in sample1-near-1080p60 sample1-near-1080p30 sample2-wide-2160p60 sample2-wide-2160p30; do
  uv run python scripts/evaluate_players.py --video "datasets/samples/$v.mp4" \
    --backend <winner> --backend-module tennis_analytics.detect.<winner> --out results/s2/final
done
```
Expected: 各 `results/s2/final/<stem>/metrics.json`。`passes()` が False の組み合わせがあれば終了コード 1。

- [x] **Step 3: `results/s2/acceptance.md` に記録する**

4通りそれぞれの `VideoSummary`（検出率、誤差の中央値・90pt、足首キーポイント取得率、測定人数、`skipped` の内訳）、コートの内/外の誤検出件数、`shared_count`、オーバレイ画像のパス、GPU/CPU の別とピーク占有、そして**基準を満たさなかった項目の実測値と推定原因**。基準の緩和は書かない。

- [x] **Step 4: `STATUS.md` と `docs/roadmap.md` を更新して Commit**

```bash
git add STATUS.md docs/roadmap.md
git commit -m "docs(s2): record stage S2 acceptance results"
```

`STATUS.md` は150行以内、`results/s2/` はコミットしない。基準を1つでも満たしていれば roadmap の S2 は「未完了」のまま、測定値と原因を `STATUS.md` に書く（roadmap を閉じない）。

---

## 完了条件

- `uv run pytest -q` が全件 PASS、`uv run ruff check .` がクリーン。
- `results/s2/spike-comparison.md` に A と B（または不能の理由）が並び、勝者が記録されている。
- `results/s2/acceptance/` に 4 通りの `metrics.json` とオーバーレイ画像があり、`results/s2/acceptance.md` が実測値を報告している。
- 接地誤差・検出率・足首キーポイントの3基準について、sample1 60fps および sample2 60fps/30fps の 3 ランで完全達成。sample1 30fps の p90 のみ 1.229 m であったが、t=151/152 の完全被り・GTクリック欠陥による例外として人間パートナーの明示承認を受け（2026-11-22）、Stage S2 を正式に完了とした。
