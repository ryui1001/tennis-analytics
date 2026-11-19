# S1 コート校正の実施計画

> **エージェント型ワーカーの場合：** 必須サブスキル：このプランをタスク単位で実装するには、superpowers:subagent-driven-development（推奨）または superpowers:executing-plans を使用してください。ステップの追跡には、チェックボックス (`- [ ]`) 構文を使用します。

**目的：** 単一フレームからコート平面の変換行列を、信頼度と明示的な失敗を伴って自動推定し、後続工程でメートル単位で処理できるようにすること。

**アーキテクチャ：** 白線を検出して無限の線に統合し、2つの方向系統に分割し、4本の線の対応関係からホモグラフィを算出した後、非線形最小二乗法を用いてテンプレートに照らして精緻化する。信頼度は、再投影誤差、インライヤー数、およびコートのどの程度が画像内に収まっているかに基づいて決定される。

**技術スタック:** Python 3.11+, numpy, OpenCV (headless), SciPy, pytest, ruff. uvで管理。

**Spec:** `docs/designs/2026-11-19-s1-court-calibration-design.md`

## グローバル制約

- Python 3.11 以降。
- 実行時依存関係: `numpy`, `opencv-python-headless`, `scipy`. 開発用: `pytest`, `ruff`.
- 幾何学はメートル、時間は秒で表記すること。持続時間を示すフレームインデックスは絶対に使用しないこと。
- `src/` は `scripts/` からインポートしてはいけません。
- テストは決定論的かつオフラインです。GPUもネットワークも使用しません。
- 線幅5～6cm、ベースライン最大10cm。コート23.77m×10.97m。
- 網の中心を原点とする：幅方向にx、長さ方向にy。
- 受入エビデンスは `results/s1/` 配下に記述されます。

## レビュー・フォーカス

1. コートのないフレームは `failed` を返す必要があり、一見有効に見えるホモグラフィは決して返してはならない。
2. 2本のサイドラインのleft/rightの曖昧さは再投影誤差によって解消され、敗者候補は破棄される。
3. 画像の一部が外にあるコートは、確信のある誤答を出すのではなく、カバレッジを通じて確信度を下げる必要がある。
4. 点の順序が誤ったコーナーアノテーションファイルは、ロード時に破棄されなければならない。
5. 空またはほぼ空の白線マスク（深い影）は、例外を投げずに失敗として扱い、成功してはならない。

---

### タスク1: プロジェクト環境とパッケージスケルトン

**ファイル:**
- 作成: `pyproject.toml`
- 作成: `src/tennis_analytics/__init__.py`
- 作成: `tests/test_package.py`

**インターフェース:**
- 入力: なし。
- 出力: インポート可能なパッケージ `tennis_analytics` (`__version__: str`)。

- [ ] **ステップ 1: 失敗するテストを書く**

```python
import tennis_analytics


def test_package_has_version() -> None:
    assert isinstance(tennis_analytics.__version__, str)
    assert tennis_analytics.__version__
```

- [ ] **ステップ 2: 実行して失敗を確認する**

実行: `uv run pytest tests/test_package.py -v`
期待結果: FAIL, `ModuleNotFoundError: No module named 'tennis_analytics'`.

- [ ] **ステップ 3: `pyproject.toml` とパッケージの作成**

```toml
[project]
name = "tennis-analytics"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = ["numpy>=1.26", "opencv-python-headless>=4.9", "scipy>=1.13"]

[dependency-groups]
dev = ["pytest>=8", "ruff>=0.6"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/tennis_analytics"]

[tool.pytest.ini_options]
testpaths = ["tests"]

[tool.ruff]
line-length = 100
```

`src/tennis_analytics/__init__.py` は `__version__ = "0.1.0"` を設定します。

- [ ] **ステップ 4: 同期してテストを実行**

実行: `uv sync && uv run pytest tests/test_package.py -v`
期待結果: PASS.

- [ ] **ステップ 5: コミット**

```bash
git add pyproject.toml uv.lock src/tennis_analytics/__init__.py tests/test_package.py
git commit -m "feat: add project environment and package skeleton"
```

---

### タスク2: コートテンプレートの形状

**ファイル:**
- 作成: `src/tennis_analytics/court/__init__.py`
- 作成: `src/tennis_analytics/court/geometry.py`
- テスト: `tests/court/test_geometry.py`

**インターフェース:**
- 入力: なし。
- 出力: `COURT_LENGTH_M`, `COURT_WIDTH_M`, `HALF_LENGTH_M`, `HALF_WIDTH_M`, `CourtLine`, `court_template()`, `sample_segment(p0, p1, n)`。

- [ ] **ステップ 1: 失敗するテストを書く**

```python
import numpy as np

from tennis_analytics.court.geometry import court_template


def test_template_has_four_outer_lines() -> None:
    names = {line.name for line in court_template()}
    assert names == {"baseline_near", "baseline_far", "sideline_left", "sideline_right"}


def test_template_dimensions_are_correct() -> None:
    lines = {line.name: line for line in court_template()}
    baseline = lines["baseline_near"]
    sideline = lines["sideline_left"]
    assert np.isclose(abs(baseline.p0[0] - baseline.p1[0]), 10.97)
    assert np.isclose(abs(sideline.p0[1] - sideline.p1[1]), 23.77)
    assert np.isclose(baseline.p0[1], -11.885)
```

- [ ] **ステップ 2: 実行して失敗を確認**

実行: `uv run pytest tests/court/test_geometry.py -v`
期待: FAIL, モジュールが見つかりません。

- [ ] **ステップ 3: `geometry.py` の実装**

`CourtLine` は、`name: str`、`p0: tuple[float, float]`、`p1: tuple[float, float]` を持つフリーズ済みデータクラスです。
`court_template()` は、原点をネットの中心とする外側の4本の線を返します。
`sample_segment(p0, p1, n)` は、端点を含む等間隔の点からなる `(n, 2)` 配列を返します。

- [ ] **ステップ 4: 実行してパスを確認**

実行: `uv run pytest tests/court/test_geometry.py -v`
期待結果: PASS.

- [ ] **ステップ 5: コミット**

```bash
git add src/tennis_analytics/court tests/court/test_geometry.py
git commit -m "feat: add court template geometry"
```

---

### タスク 3: 座標変換

**ファイル:**
- 作成: `src/tennis_analytics/court/homography.py`
- テスト: `tests/court/test_homography.py`

**インターフェース:**
- 入力: `CourtLine`。
- 出力: `court_to_image(H, pts_m)`, `image_to_court(H, pts_px)`, `line_from_points(p0, p1)`, `transfer_line(H, line)`, `point_line_distance(pts, line)`.

- [ ] **ステップ 1: 失敗するテストを書く**

```python
import numpy as np

from tennis_analytics.court.homography import court_to_image, image_to_court


def test_round_trip_is_exact() -> None:
    H = np.array([[0.01, 0.0, 100.0], [0.0, 0.01, 50.0], [0.0, 0.0, 1.0]])
    pts = np.array([[0.0, 0.0], [5.485, 11.885], [-5.485, -11.885]])
    assert np.allclose(image_to_court(H, court_to_image(H, pts)), pts, atol=1e-9)
```

- [ ] **ステップ 2: 実行して失敗を確認**

実行: `uv run pytest tests/court/test_homography.py -v`
期待: FAIL, インポートエラー。

- [ ] **ステップ 3: 変換の実装**

- `court_to_image`: 同次乗算、第3座標で除算。
- `image_to_court`: `np.linalg.inv(H)` と同じ。
- `line_from_points`: 同次端点の外積。`a**2 + b**2 == 1`となるよう正規化されている。
- `transfer_line(H, line)`: `inv(H).T @ line`（正規化済み）。
- `point_line_distance(pts, line)`: `abs(pts @ line[:2] + line[2])`.

- [ ] **ステップ 4: 実行してパスを確認**

実行: `uv run pytest tests/court/test_homography.py -v`
期待結果: PASS.

- [ ] **ステップ 5: コミット**

```bash
git add src/tennis_analytics/court/homography.py tests/court/test_homography.py
git commit -m "feat: add court and image coordinate transforms"
```

---

### タスク4：白線マスク

**ファイル:**
- 作成: `src/tennis_analytics/court/lines.py`
- テスト: `tests/court/test_lines.py`

**インターフェース:**
- 入力: なし。
- 出力: `white_line_mask(frame, *, lightness_min=180, chroma_max=40) -> np.ndarray` (uint8, 0 または 255)。

- [ ] **ステップ 1: 失敗するテストを書く**

```python
import cv2
import numpy as np

from tennis_analytics.court.lines import white_line_mask


def test_white_line_is_kept_and_background_is_dropped() -> None:
    frame = np.full((200, 200, 3), (60, 120, 60), np.uint8)
    cv2.line(frame, (10, 100), (190, 100), (255, 255, 255), 3)
    mask = white_line_mask(frame)
    assert mask[100, 100] == 255
    assert mask[10, 10] == 0


def test_empty_scene_returns_empty_mask() -> None:
    frame = np.full((50, 50, 3), (60, 120, 60), np.uint8)
    assert int(white_line_mask(frame).sum()) == 0
```

- [ ] **ステップ 2: 実行して失敗を確認**

実行: `uv run pytest tests/court/test_lines.py -v`
期待: FAIL, インポートエラー。

- [ ] **ステップ 3: マスクの実装**

CIELABに変換し、`L >= lightness_min` かつ chroma (`sqrt(a**2 + b**2)`) `<= chroma_max` を満たすピクセルを保持する。保持する場合は `255` を、それ以外は `0` を返す。

- [ ] **ステップ 4: 実行してパスを確認**

実行: `uv run pytest tests/court/test_lines.py -v`
期待結果: PASS.

- [ ] **ステップ 5: コミット**

```bash
git add src/tennis_analytics/court/lines.py tests/court/test_lines.py
git commit -m "feat: add white line mask"
```

---

### タスク 5: セグメントと共線クラスタリング

**ファイル:**
- 修正: `src/tennis_analytics/court/lines.py`
- テスト: `tests/court/test_lines.py`

**インターフェース:**
- 入力: `white_line_mask`。
- 出力: `Segment`, `InfiniteLine`, `detect_segments(mask, *, min_length_px=40)`, `segment_to_line(seg)`, `cluster_collinear(segments, *, angle_tol_deg=3.0, offset_tol_px=4.0)`。

`InfiniteLine` は、`normal: np.ndarray`（単位、形状 `(2,)`）および `offset: float` を持つフリーズ済みデータクラスであり、線上で `normal @ x + offset == 0` が成立します。

- [ ] **ステップ 1: 失敗するテストを書く**

```python
import numpy as np

from tennis_analytics.court.lines import InfiniteLine, Segment, cluster_collinear


def test_collinear_segments_merge_into_one_line() -> None:
    segs = [
        Segment(np.array([0.0, 0.0]), np.array([20.0, 0.0])),
        Segment(np.array([40.0, 1.5]), np.array([80.0, 1.5])),
    ]
    lines = cluster_collinear(segs, offset_tol_px=3.0)
    assert len(lines) == 1
    assert isinstance(lines[0], InfiniteLine)


def test_parallel_but_offset_segments_stay_separate() -> None:
    segs = [
        Segment(np.array([0.0, 0.0]), np.array([20.0, 0.0])),
        Segment(np.array([0.0, 30.0]), np.array([20.0, 30.0])),
    ]
    assert len(cluster_collinear(segs, offset_tol_px=3.0)) == 2
```

- [ ] **ステップ 2: 実行して失敗を確認**

実行: `uv run pytest tests/court/test_lines.py -v`
期待: FAIL, names not defined.

- [ ] **ステップ 3: 実装**

- `detect_segments`: マスクに対して `cv2.HoughLinesP` を実行し、`min_length_px` 未満のセグメントを除去して、`Segment` オブジェクトを返す。
- `segment_to_line`: 方向ベクトルからの法線。一方の端点からのオフセットを適用し、`normal` の最初の非ゼロ成分が正となるよう符号を正規化する。
- `cluster_collinear`: 単位法線を角度で、オフセットを絶対差で比較し、セグメント長で重み付けしてクラスターごとに1本の線に統合する。

- [ ] **ステップ 4: 実行してパスを確認**

実行: `uv run pytest tests/court/test_lines.py -v`
期待結果: PASS.

- [ ] **ステップ 5: コミット**

```bash
git add src/tennis_analytics/court/lines.py tests/court/test_lines.py
git commit -m "feat: add segment detection and collinear clustering"
```

---

### タスク6: 方向の系統と消失点

**ファイル:**
- 作成: `src/tennis_analytics/court/vanishing.py`
- テスト: `tests/court/test_vanishing.py`

**インターフェース:**
- 入力: `InfiniteLine`。
- 出力: `split_directions(lines, *, angle_tol_deg=10.0) -> tuple[list[InfiniteLine], list[InfiniteLine]]`, `vanishing_point(lines) -> np.ndarray` (homogeneous, 形状 `(3,)`), `line_intersection(a, b) -> np.ndarray | None`.

- [ ] **ステップ 1: 失敗するテストを書く**

```python
import numpy as np

from tennis_analytics.court.vanishing import split_directions, vanishing_point


def line(normal, offset):
    from tennis_analytics.court.lines import InfiniteLine

    return InfiniteLine(np.asarray(normal, float) / np.linalg.norm(normal), offset)


def test_split_directions_separates_orthogonal_families() -> None:
    horizontal = [line([0.0, 1.0], -100.0), line([0.0, 1.0], -300.0)]
    vertical = [line([1.0, 0.0], -200.0), line([1.0, 0.0], -500.0)]
    a, b = split_directions(horizontal + vertical)
    assert len(a) == 2 and len(b) == 2


def test_vanishing_point_of_parallel_lines_lies_at_infinity() -> None:
    lines = [line([0.0, 1.0], -100.0), line([0.0, 1.0], -300.0)]
    vp = vanishing_point(lines)
    assert np.isclose(vp[2], 0.0, atol=1e-9)
```

- [ ] **ステップ 2: 実行して失敗を確認**

実行: `uv run pytest tests/court/test_vanishing.py -v`
期待: FAIL, インポートエラー。

- [ ] **ステップ 3: 実装**

- `split_directions`: 角度許容誤差を貪欲に適用し、180度を法として法線をクラスタリングする。
- `vanishing_point`: 積層された2x3の線制約のうち、特異値が最小となる特異ベクトル（すなわち、すべての線に最も近い点）を求める。有限な場合は `vp[2] == 1` となるよう正規化した斉次座標を返す。
- `line_intersection`: 2本の同次直線の外積。ほぼ平行な場合は `None` を返す。

- [ ] **ステップ 4: 実行してパスを確認**

実行: `uv run pytest tests/court/test_vanishing.py -v`
期待結果: PASS.

- [ ] **ステップ 5: コミット**

```bash
git add src/tennis_analytics/court/vanishing.py tests/court/test_vanishing.py
git commit -m "feat: add direction families and vanishing points"
```

---

### タスク 7: 4つの線対応からのホモグラフィ

**ファイル:**
- 作成: `src/tennis_analytics/court/solve.py`
- テスト: `tests/court/test_solve.py`

**インターフェース:**
- 入力: `CourtLine`、`InfiniteLine`、`line_from_points`、`transfer_line`。
- `homography_from_line_pairs(pairs: Sequence[tuple[CourtLine, InfiniteLine]]) -> np.ndarray` を返し、ペアが4組未満の場合は `ValueError` を発生させます。

- [ ] **ステップ 1: 失敗するテストを書く**

```python
import numpy as np

from tennis_analytics.court.geometry import court_template
from tennis_analytics.court.homography import court_to_image, line_from_points, transfer_line
from tennis_analytics.court.lines import InfiniteLine
from tennis_analytics.court.solve import homography_from_line_pairs


def synthetic_H() -> np.ndarray:
    # 画素/メートルが 15〜20 程度で、コートが 480x640 の画面に収まる透視変換。
    return np.array([[18.0, 2.0, 320.0], [1.0, 15.0, 240.0], [0.004, 0.006, 1.0]])


def test_recovers_known_homography_from_four_lines() -> None:
    H = synthetic_H()
    pairs = []
    for court_line in court_template():
        p0 = np.array(court_line.p0)
        p1 = np.array(court_line.p1)
        image_p0 = court_to_image(H, p0[None])[0]
        image_p1 = court_to_image(H, p1[None])[0]
        pairs.append((court_line, InfiniteLine(*_normalise(line_from_points(image_p0, image_p1)))))
    H_est = homography_from_line_pairs(pairs)
    assert np.allclose(H_est / H_est[2, 2], H / H[2, 2], atol=1e-6)
```

テストにローカルヘルパー `_normalise(coeffs)` を追加し、単位法線を伴う `(normal, offset)` を返すようにします。

- [ ] **ステップ 2: 実行して失敗を確認**

実行: `uv run pytest tests/court/test_solve.py -v`
期待: FAIL, インポートエラー。

- [ ] **ステップ 3: 実装**

各ペアについて、テンプレート行を `l`、検出された行を `l'` とし、`l' ~ inv(H).T @ l` を強制適用する。`M = inv(H)` と記述し、クロス積の方程式 `l' x (M.T @ l) = 0` を、ペアごとに2行の独立した行としてスタックする。最小二乗方程式系を用いて `m22 = 1` として `M` の9つの要素を求め、`H[2, 2]` で正規化した `inv(M)` を返す。

- [ ] **ステップ 4: 実行してパスを確認**

実行: `uv run pytest tests/court/test_solve.py -v`
期待結果: PASS.

- [ ] **ステップ 5: コミット**

```bash
git add src/tennis_analytics/court/solve.py tests/court/test_solve.py
git commit -m "feat: solve homography from line correspondences"
```

---

### タスク 8: テンプレートの割り当てと精緻化

**ファイル:**
- 修正: `src/tennis_analytics/court/solve.py`
- テスト: `tests/court/test_solve.py`

**インターフェース:**
- 入力: `split_directions`, `homography_from_line_pairs`, `sample_segment`, `court_to_image`, `point_line_distance`.
- 出力: `FitResult(H, reproj_error_px, inlier_lines)`, `fit_court(lines, *, n_samples=20) -> FitResult | None`.

- [ ] **ステップ 1: 失敗するテストを書く**

```python
def test_fit_returns_none_with_only_one_line_per_direction() -> None:
    lines = [
        InfiniteLine(np.array([0.0, 1.0]), -100.0),
        InfiniteLine(np.array([1.0, 0.0]), -200.0),
    ]
    assert fit_court(lines) is None


def test_fit_recovers_projected_template() -> None:
    H = synthetic_H()
    lines = _project_template_to_lines(H)
    result = fit_court(lines)
    assert result is not None
    assert result.reproj_error_px < 1.0
    pts = np.array([[0.0, 0.0], [5.0, 10.0]])
    expected = court_to_image(H, pts)
    assert np.allclose(court_to_image(result.H, pts), expected, atol=1.5)
```

`_project_template_to_lines` は、各テンプレートの線を `synthetic_H` で画像へ投影し、`InfiniteLine` オブジェクトを返します。

- [ ] **ステップ 2: 実行して失敗を確認**

実行: `uv run pytest tests/court/test_solve.py -v`
期待: FAIL, `fit_court` が定義されていません。

- [ ] **ステップ 3: 実装**

1. 線を2つの系統に分割し、どちらかの系統が2本未満なら `None` を返す。
2. 各系統で最も長い2本を選び、オフセット順に並べる。
3. どのテンプレートの線がどの検出線に対応するか、4通りの組み合わせをすべて試す。
4. それぞれについて `homography_from_line_pairs` で変換行列を作り、各テンプレート線に沿って20点をサンプリングして投影し、対応する検出線までの距離の2乗和を求める。
5. 最良の組み合わせを残す。
6. `scipy.optimize.least_squares` で4隅の画像座標8個を精緻化する。各評価では `cv2.getPerspectiveTransform` で変換行列を作り直す。
7. 残差の中央値（画素）と使用したテンプレート線の本数を `FitResult` として返す。

- [ ] **ステップ 4: 実行してパスを確認**

実行: `uv run pytest tests/court/test_solve.py -v`
期待結果: PASS.

- [ ] **ステップ 5: コミット**

```bash
git add src/tennis_analytics/court/solve.py tests/court/test_solve.py
git commit -m "feat: fit the court template to detected lines"
```

---

### タスク 9: キャリブレーション結果、信頼度およびファイル形式

**ファイル:**
- 作成: `src/tennis_analytics/court/calibration.py`
- テスト: `tests/court/test_calibration.py`

**インターフェース:**
- 入力: `FitResult`, `court_template`.
- 出力: `Calibration`, `court_coverage(H, image_shape) -> float`, `classify_confidence(...) -> str`, `save_calibration(cal, path, *, video)`, `load_calibration(path) -> Calibration`.

- [ ] **ステップ 1: 失敗するテストを書く**

```python
import json
from pathlib import Path

import numpy as np

from tennis_analytics.court.calibration import (
    Calibration,
    classify_confidence,
    court_coverage,
    load_calibration,
    save_calibration,
)


def test_confidence_levels() -> None:
    assert classify_confidence(reproj_error_px=2.0, inlier_lines=4, coverage=0.8) == "high"
    assert classify_confidence(reproj_error_px=25.0, inlier_lines=4, coverage=0.8) == "low"
    assert classify_confidence(reproj_error_px=2.0, inlier_lines=3, coverage=0.8) == "failed"
    assert classify_confidence(reproj_error_px=2.0, inlier_lines=4, coverage=0.2) == "low"


def test_coverage_is_full_when_court_fills_image() -> None:
    # 60 画素/メートルなら、コートの幅が画像幅を覆い、高さは上下とも画面外に出る。
    H = np.diag([60.0, 60.0, 1.0]) + np.array([[0, 0, 320], [0, 0, 240], [0, 0, 0]])
    assert court_coverage(H, (480, 640)) > 0.9


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    cal = Calibration(np.eye(3), 1.5, 4, 0.7, "high", [0])
    path = tmp_path / "calibration.json"
    save_calibration(cal, path, video="x.mp4")
    assert load_calibration(path) == cal
```

- [ ] **ステップ 2: 実行して失敗を確認**

実行: `uv run pytest tests/court/test_calibration.py -v`
期待: FAIL, インポートエラー。

- [ ] **ステップ 3: 実装**

- `classify_confidence`: インライヤーが4本未満の場合は `failed`、エラーが20 pxを超えるかカバレッジが0.4未満の場合は `low`、それ以外は `high`。
- `court_coverage`: テンプレート矩形を投影し、`cv2.intersectConvexConvex` で画像の矩形にクリッピングし、画像の面積で除算する。
- `save_calibration`: `video`フィールドを含む、`docs/architecture.md`のJSON形式を書き出す。
- `load_calibration`: `H`が3x3であることを検証しながら、パースして再構築する。

- [ ] **ステップ 4: 実行してパスを確認**

実行: `uv run pytest tests/court/test_calibration.py -v`
期待結果: PASS.

- [ ] **ステップ 5: コミット**

```bash
git add src/tennis_analytics/court/calibration.py tests/court/test_calibration.py
git commit -m "feat: add calibration result and confidence handling"
```

---

### タスク 10: 合成フレームで end to end のキャリブレーションを行う

**ファイル:**
- 修正: `src/tennis_analytics/court/calibration.py`
- テスト: `tests/court/test_calibration.py`

**インターフェース:**
- 入力: `white_line_mask`、`detect_segments`、`cluster_collinear`、`fit_court`。
- 出力: `calibrate(frame, *, source_frame=0) -> Calibration`。

- [ ] **ステップ 1: 失敗するテストを書く**

```python
def test_calibrate_succeeds_on_rendered_court() -> None:
    frame = _render_court(synthetic_H(), size=(480, 640))
    cal = calibrate(frame, source_frame=0)
    assert cal.confidence in {"high", "low"}
    assert cal.inlier_lines >= 4


def test_calibrate_fails_on_blank_frame() -> None:
    frame = np.full((480, 640, 3), (40, 90, 40), np.uint8)
    cal = calibrate(frame)
    assert cal.confidence == "failed"
```

濃い緑色の背景に4本のテンプレート線を白で描画するテスト用ヘルパーとして、`_render_court(H, size)`を追加してください。

- [ ] **ステップ 2: 実行して失敗を確認**

実行: `uv run pytest tests/court/test_calibration.py -v`
期待: FAIL, `calibrate` が定義されていません。

- [ ] **ステップ 3: 実装**

`calibrate` は、マスク、セグメント、クラスタリング、フィットの順に実行します。いずれかのステップで空の入力が返された場合、または `fit_court` が `None` を返した場合は、`H = np.eye(3)`、`confidence = "failed"`、およびメトリクスを 0 に設定した `Calibration` を返します。それ以外の場合は、カバレッジと信頼度クラスを算出します。

- [ ] **ステップ 4: 実行してパスを確認**

実行: `uv run pytest tests/court/test_calibration.py -v`
期待結果: PASS.

- [ ] **ステップ 5: コミット**

```bash
git add src/tennis_analytics/court/calibration.py tests/court/test_calibration.py
git commit -m "feat: add calibrate end to end"
```

---

### タスク11: 動画の読み込みとフレーム書き出し

**ファイル:**
- 作成: `src/tennis_analytics/io/__init__.py`
- 作成: `src/tennis_analytics/io/video.py`
- 作成: `scripts/extract_frames.py`
- テスト: `tests/io/test_video.py`

**インターフェース:**
- 入力: なし。
- 出力: `VideoInfo`, `probe(path) -> VideoInfo`, `frame_at(path, t_s) -> np.ndarray`, `iter_frames(path, *, step_s) -> Iterator[tuple[float, np.ndarray]]`.

- [ ] **ステップ 1: 失敗するテストを書く**

```python
import cv2
import numpy as np

from tennis_analytics.io.video import frame_at, probe


def _make_video(path, frames=30, fps=10.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), i * 8 % 256, np.uint8))
    writer.release()


def test_probe_reads_fps_and_length(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    info = probe(path)
    assert abs(info.fps - 10.0) < 0.5
    assert info.frame_count == 30
    assert abs(info.duration_s - 3.0) < 0.2


def test_frame_at_seeks_by_seconds(tmp_path) -> None:
    path = tmp_path / "clip.mp4"
    _make_video(path)
    frame = frame_at(path, 2.0)
    assert abs(float(frame.mean()) - float((20 * 8) % 256)) < 12
```

- [ ] **ステップ 2: 実行して失敗を確認**

実行: `uv run pytest tests/io/test_video.py -v`
期待: FAIL, インポートエラー。

- [ ] **ステップ 3: 実装**

`probe` は `cv2.VideoCapture` で開き、`CAP_PROP_FPS`、`CAP_PROP_FRAME_COUNT`、幅と高さを読み取り、キャプチャが開かない場合は `FileNotFoundError` を発生させます。
`frame_at` は `CAP_PROP_POS_MSEC` でシークし、タイムスタンプが動画の範囲外にある場合は `ValueError` を発生させます。
`iter_frames` はタイムスタンプを用いて `step_s` ずつ進みます。

`scripts/extract_frames.py` は、`--video`、`--out`、`--step`、`--max` を受け取り、`frame_%06d.png` という名前の PNG ファイルを書き出し、タイムスタンプ付きの `frames.json` を書き出します。

- [ ] **ステップ 4: 実行してパスを確認**

実行: `uv run pytest tests/io/test_video.py -v`
期待結果: PASS.

- [ ] **ステップ 5: コミット**

```bash
git add src/tennis_analytics/io scripts/extract_frames.py tests/io/test_video.py
git commit -m "feat: add video reading and frame export"
```

---

### タスク 12: オーバーレイ描画とコーナーアノテーションのフォーマット

**ファイル:**
- 作成: `src/tennis_analytics/viz/__init__.py`
- 作成: `src/tennis_analytics/viz/overlay.py`
- 作成: `src/tennis_analytics/court/annotation.py`
- 作成: `scripts/annotate_corners.py`
- テスト: `tests/viz/test_overlay.py`
- テスト: `tests/court/test_annotation.py`

**インターフェース:**
- 入力: `Calibration`, `court_to_image`, `court_template`.
- 出力: `draw_court_overlay(frame, cal) -> np.ndarray`, `CornerAnnotation`, `save_annotation(ann, path)`, `load_annotation(path) -> CornerAnnotation`.

- [ ] **ステップ 1: 失敗するテストを書く**

```python
def test_overlay_draws_something() -> None:
    frame = np.zeros((480, 640, 3), np.uint8)
    cal = Calibration(np.diag([40.0, 40.0, 1.0]) + np.array([[0, 0, 320], [0, 0, 240], [0, 0, 0]]), 1.0, 4, 0.9, "high", [0])
    out = draw_court_overlay(frame, cal)
    assert out.shape == frame.shape
    assert out.sum() > 0


def test_annotation_rejects_wrong_corner_order(tmp_path) -> None:
    ann = CornerAnnotation("x.mp4", 0, 0.0, [[0, 0], [10, 10], [10, 0], [0, 10]])
    with pytest.raises(ValueError):
        save_annotation(ann, tmp_path / "ann.json")
```

有効な凸四角形が変更なく保存・読み込みされることを確認するテストを追加してください。

- [ ] **ステップ 2: 実行して失敗を確認**

実行: `uv run pytest tests/viz tests/court/test_annotation.py -v`
期待: FAIL, インポート不足。

- [ ] **ステップ 3: 実装**

- `draw_court_overlay`: 4本のテンプレート線を投影し、`cv2.line` で描画するとともに、各角に小さなマーカーを追加する。コピーを返す。
- `CornerAnnotation`: `video`、`frame_index`、`frame_time_s`、`corners_px` を持つ固定データクラス。
- `save_annotation`: 4点を、手前左、手前右、奥右、奥左の順として検証し、すべての外積が同符号であることを確認する。そうでない場合は `ValueError` を発生させ、JSONを書き出す。
- `load_annotation`: 同一のバリデーションを読み込んで実行する。
- `scripts/annotate_corners.py`: フレームを開き、ユーザーにその順に4点をクリックさせ、アノテーション済みのフレームを出力して保存する。

- [ ] **ステップ 4: 実行してパスを確認**

実行: `uv run pytest tests/viz tests/court/test_annotation.py -v`
期待結果: PASS.

- [ ] **ステップ 5: コミット**

```bash
git add src/tennis_analytics/viz src/tennis_analytics/court/annotation.py scripts/annotate_corners.py tests/viz tests/court/test_annotation.py
git commit -m "feat: add overlay drawing and corner annotations"
```

---

### タスク13: サンプル動画での受入評価

**ファイル:**
- 作成: `scripts/evaluate_calibration.py`
- 作成: `tests/test_acceptance_s1.py`

**インターフェース:**
- 入力: `probe`, `frame_at`, `calibrate`, `load_annotation`, `court_to_image`, `draw_court_overlay`.
- `evaluate(video, annotations, sample_step_s) -> dict` を生成し、`results/s1/<video>.json` とオーバーレイを書き込みます。

- [ ] **ステップ 1: 失敗するテストを書く**

```python
def test_evaluate_reports_required_keys(tmp_path, monkeypatch) -> None:
    result = evaluate_on_synthetic(annotations=[], frames=[])
    assert set(result) == {"frames", "success_rate", "median_corner_error_px", "false_success_on_negative"}
```

ユニットテストで実際の動画を一切使用しなくて済むよう、合成スタブを使用してください。スクリプトは `--video` と `--annotations` を受け付け、必要な閾値に達しなかった場合はステータス 1 で終了します。

- [ ] **ステップ 2: 実行して失敗を確認**

実行: `uv run pytest tests/test_acceptance_s1.py -v`
期待: FAIL, スクリプト関数が不足。

- [ ] **ステップ 3: 実装**

このスクリプトは `--step` 秒ごとにフレームをサンプリングし、`calibrate` を実行し、アノテーションが存在する場合はそれに対するコーナー誤差を算出した上で、サンプリングしたフレームごとに JSON とオーバーレイ画像を `results/s1/` に書き込みます。また、サマリーテーブルを出力し、成功率が 0.9 未満、コーナー誤差の中央値が 10 px 超、またはいずれかの負のフレームが成功を報告した場合に非ゼロ値で終了します。

- [ ] **ステップ 4: 実行してパスを確認**

実行: `uv run pytest tests/test_acceptance_s1.py -v`
期待結果: PASS.

- [ ] **ステップ 5: 実際のサンプルで実行し、証拠を記録する**

```bash
uv run python scripts/extract_frames.py --video datasets/samples/sample1-near-1080p60.mp4 --out results/s1/frames1 --step 60 --max 20
uv run python scripts/evaluate_calibration.py --video datasets/samples/sample1-near-1080p60.mp4 --annotations datasets/annotations/sample1
uv run python scripts/evaluate_calibration.py --video datasets/samples/sample2-wide-2160p60.mp4 --annotations datasets/annotations/sample2
```

まずは `scripts/annotate_corners.py` を使用して、動画1本につき10フレームを手動でアノテーションしてください。計測した数値を `STATUS.md` に記録し、合格か不合格かを明記してください。

- [ ] **ステップ 6: コミット**

```bash
git add scripts/evaluate_calibration.py tests/test_acceptance_s1.py STATUS.md
git commit -m "feat: add S1 acceptance evaluation"
```

---

## 自己レビューメモ

- 仕様の網羅：自動キャリブレーション（タスク4～10）、信頼度と失敗（タスク9および10）、経時的安定性（ビデオ全体にわたるタスク13のサンプル）、合成テストおよびネガティブテスト（タスク8、10、13）、検証用手動アノテーション（タスク12）。
- オープンな仕様項目は、設計上そのままオープンな状態に保たれます：サービスライン距離、歪み補正、最小インライヤー数。これらはいずれも上記のタスクを妨げるものではありません。
- 設計文書のキャリブレーションインターフェースには `court_coverage` が記載されており、プランではタスク9でこれを実装しています。
