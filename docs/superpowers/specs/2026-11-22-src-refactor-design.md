# src/ リファクタリング設計（挙動不変の整理）

作成日: 2026-11-22。承認待ち。

## 意図と理由

S2 完了・S3 着手の節目で、`src/tennis_analytics/`（実質 23 モジュール・約 5,000 行）を
AGENTS.md のルール（1 モジュール 1 責務、ファイルを文脈に収まるサイズに、公開関数へ型注釈）に
戻す。特に `court/solve.py` は 944 行と唯一ルール違反レベルに肥大しており、S3 の追跡実装が
乗る前に整理しておくと維持負担が下がる。外部仕様（公開 API・CLI 挙動・出力ファイル・
数値結果）は一切変えない。

## ゴール

- 未使用コード（src 内で参照ゼロと grep 検証済み）の削除
- `solve.py` を 500 行未満の複数モジュールへ分割し、131 行の `_refine` などを分割する
- src 内の長い関数（約 50 行超・責務混在）を 1 責務単位に分割する
- 同一値の多重定義（コート 4 角点テンプレート 5 重、サンプル定数 40/12 の 3 重）を単一定義へ
- 公開関数の型注釈欠落（3 箇所）を補う

## ノンゴール（やらないこと）

- `batched.py` ↔ `solve.py` のスカラー/ベクトル二重実装の統合 — 「スカラーが参照実装」と
  明記されたパリティ・オラクル設計で、`test_batched.py` と `test_performance_parity.py` が
  それを契約として固定している。統合は挙動リスクに見合わない
- `lines._canonical` と `homography._normalise_line` の統一 — offset 符号の規約が異なり、
  統合は挙動変更になりうる
- JSON write/read 定型（4 箇所）の共通化 — encoding・ensure_ascii の変種があり、同じく危険
- `scripts/`・`tests/` のコード品質整理（import 追従の変更のみ許容）
- 受入基準・しきい値・アノテーションの変更
- 空ディレクトリ `analytics/` `events/` `track/` の削除 — S3 以降で埋まる予定のため維持

## Anti-goals（これでは失敗とみなす状態）

- 数値結果（golden JSON・再投影誤差・判定）が動いたのに「許容範囲」と通す
- 生きているコードのテストを削除・弱化して通過させる
- 依存パッケージの追加、公開 API の改名・削除

## 制約（挙動不変の担保）

- 各フェーズ終了時に `uv run pytest -q`（全件）と `ruff check` を通す。テスト実行は
  `uv run` で行う。証跡はコミットメッセージに件数と結果を記録（本件はステージ受入ではない
  ため `results/` は使わない）
- `tests/court/test_performance_parity.py` は `performance_golden.json` で数値を固定し、
  `solve._line_evidence` を monkeypatch する。**`_line_evidence` は `court.solve` モジュールの
  属性として存在し続け、`fit_court` 経路から実際に呼ばれる**ことが契約。現状の assert は
  上限（`calls <= 20`）だけで、 patched 関数が一度も呼ばれても（`calls == 0`）通ってしまう。
  F3 でこの契約が構造的に保たれるよう設計し（下記 F3）、加えて **`calls >= 1` の下限 assert
  追加（追強）を認める**。弱化・隠蔽ではなく契約の強制可能化であり、この 1 点に限定する
- `tests/court/test_solve_centerline.py` は私有名（`_associate`、`_distance_map`、`_refine`、
  `_select_best_candidate`）を直接 import している。配置移動時の import 更新は「追従」であり
  許容。ただしテスト本体（アサーション・数値）の変更は禁止
- コート 4 角点テンプレートは 5 コピーすべて `dtype=float`・順序（near-left, near-right,
  far-right, far-left）一致を grep で確認済み。共有定義への集約時も順序と dtype を変えない。
  共有配列は読み取り専用（cv2 へ渡す前に側でコピーされる箇所あり。呼び出し側で in-place
  変更していないことを実装時に確認）
- `pose/evaluate.py` の `id(obs)` を辞書キーにする同一性依存（177–266 行）はループ順序と
  合わせて触らない

## アプローチ（検討済みの choices）

- **案 A（採用・人間パートナー選択済み）: 段階積み上げ。** F1 低リスク整理 → F2 ファイル内
  関数分割 → F3 `solve.py` 分割。各フェーズ独立でコミットし、途中で止まっても各フェーズが
  単体で成立する
- 案 B: `solve.py` 一点集中（オラクル境界に沿った 2 分割）。最小リスクだが 101・90 行の
  長関数が残るため不採用
- 案 C: A に加え光フロー骨格・距離マップ読取・線正規化の横断統合まで踏み込む。同名異値定数
  （`MIN_TRACKS` 8/12 など）の同値性保証コストが高く「挙動不変」が怪しくなるため不採用

## 設計決定

### F1: 削除・注釈・定数一元化（挙動影響 実質ゼロ）

1. `solve._score_candidate`（361–399 行、39 行）削除。src/scripts/tests 参照ゼロを確認済み
2. `court/vanishing.py` 廃止。`split_directions`・`vanishing_point` は放棄設計の残骸で削除
  （`solve.py` の docstring 自身が 2 族分割の失敗を記述）。`line_intersection` だけが
  生存利用（`solve.py:404-405`）なので `court/lines.py` へ移す。付随して
   `tests/court/test_vanishing.py` の 2 関数のテストを削除、`line_intersection` の 2 テストは
   `tests/court/test_lines.py` へ移す
3. `homography.transfer_line`・`point_line_distance` 削除（src 参照ゼロ）。`test_homography.py`
   の該当 2 テストと import 2 行を削除
4. `calibration.CONFIDENCE_LEVELS`（23 行）は参照ゼロの死んだタプル。→ **私の判断**:
   3 値を `CONFIDENCE_HIGH = "high"` / `CONFIDENCE_LOW = "low"` / `CONFIDENCE_FAILED = "failed"`
   の名前定数に置き換え、`calibration.classify_confidence` の産出値と `evaluation.py`・
   `overlay.py` の文字列リテラル比較箇所を定数参照へ寄せる（文字列等値は同一のまま）。
   広めの diff になるため、嫌なら「定数ごと削除」に差し替え可
5. 共有サンプル定数: `MARKING_SAMPLES = 40`・`MIN_SAMPLES_INSIDE = 12` を置く。定義場所は
   循環 import のない場所なら実装者判断（候補: 新規 `court/sampling.py` または `geometry.py`）。
   既存名 `solve.EVIDENCE_SAMPLES`・`batched.EVIDENCE_SAMPLES`・
   `evaluation.MARKING_EVIDENCE_SAMPLES`・`batched.MIN_INSIDE_SAMPLES` はテストが import する
   ため**同一値の別名として残す**。`solve.py:295` と `308` のリテラル `12` を定数参照へ
6. コート 4 角点テンプレートを `geometry.COURT_CORNERS_M`（`dtype=float`）の 1 定義へ。
   `solve.py`・`batched.py`・`calibration.py`・`evaluation.py`・`overlay.py` の私有コピーを
   削除して import 化する。`batched.COURT_CORNERS_H` は共有定義から派生したまま据え置き。
   `scripts/render_showcase.py:92` の 6 番目コピーは scripts 側の話なので今回スコープ外
7. 型注釈補完: `geometry.sample_segment` の `p0, p1`、`homography.line_from_points` の
   `p0, p1`、`overlay._draw_marking` の `line: CourtLine`
8. `video/drift.py` と `video/motion.py` の `_to_working_gray`（`TARGET_HEIGHT` 以外の差なし）を
   共通ヘルパへ（定義場所は `video/` 内で実装者判断、`target_height` を引数で受ける）。
   各呼び出し側の定数値（TARGET_HEIGHT・MAX_CORNERS 400・MIN_TRACKS 8/12・
   RANSAC_THRESHOLD_PX 2.0/1.5）は**同名異値のまま各モジュールに残す**。値の統合禁止

### F2: ファイル内関数分割（配置はそのファイルのまま）

対象と分割のねらい（細部の関数名・粒度は実装者判断。各関数 50 行前後を目安）:

- `video/shots.detect_static_shots`（101 行）→ 計測系列の収集（窓計画・fork・縫合）と
  `Shot` 構築（平滑化・stationary 化・trimming）の 2 段
- `pose/evaluate._match_one`（90 行）→ 候補選別 / 1 対 1 割当選択 / 報告構築の 3 段。
  `id(obs)` 依存とループ順序は不変に保つ
- `court/evaluation.evaluate_calibration`（67 行）→ 注釈マッチングと集計に分離。
  `acceptance_verdict`（56 行）→ 同一形状の pass/fail/unmeasured 判定 6 ブロックを表駆動へ。
  戻り値 dict のキー文字列は不変（scripts が読む）
- `pose/feet_annotation._validate`（56 行・raise 12 個）→ 検証群ごとのサブ関数。
  エラーメッセージと発生順は変えない
- `court/lines.court_region`（56 行）→ シード検出と色相成長の 2 段。
  `cluster_collinear` の文字列キー dict（`"normal_sum"` 等）→ 私有 `_Group` dataclass 化。
  グループ分けの結果（線群とその順序）は不変
- `detect/yolo_pose.YoloPoseBackend.detect`（51 行）→ キー座標のフレーム射影と
  足首→接地点フォールバックを私有ヘルパへ
- `video/drift.estimate_drift` の中心変位検査（111–118 行）は同ファイルの
  `_center_displacement` 呼び出しへ置換。`measure_drift_track`（54 行）→ 外れ値除去を
  `_mark_outliers` へ
- `pose/shot_calibration.py`: 私有 `_scan_shots` を公開 `scan_shots` へ改名
  （`scripts/annotate_feet_gui.py:37` と `tests/test_annotate_feet_gui_script.py:264` の
  monkeypatch 対象名を追従）。キャッシュパス定型（80・129・315 行の同型 f-string）を
  私有ヘルパ 1 個へ。**`corrected_calibration` の手展開行列積（292–307 行）の
  `homography` ヘルパ再利用への置換は「既存テストが同一結果なら実施、1 bit でも違えば
  現状維持＋根拠コメント」** を条件付きで認める
- `pose/contact._strip_touching_body`（98–121 行）: くり返し現れる
  `max(int(bottom) - int(_BODY_EDGE_MARGIN_PX), 0)` 等を局所変数へ。リテラル `120`・`60/20/100`
  に意味のある名前を付ける（値は変えない）
- `io/thinning.write_thinned_video`（56 行）→ `seen`/`index`/`written` の 3 カウンタを回す
  ループ本体（59–72 行）を私有ヘルパへ切り出す
- `detect/base.py` に `bbox_bottom_center(bbox)` を追加し、`yolo_pose.py:195` と
  `pose/evaluate.py:280, 311-312` の底辺中央式を置換。各呼び出し側の int/float の扱いが
  元の実装と同一になるよう戻り値の型を合わせる
- 上記リストは網羅済み。リスト外の関数は原則触らない。ただし実装中に「約 50 行超かつ責務
  混在」の新たな該当を見つけた場合は、着手前にコミット単位として切り出して報告する

### F3: `solve.py` を 4 モジュールへ（案 A の切断線＋共有測るリーフ）

`_refine` 移動後の `solve` ↔ `solve_refine` 循環（`_refine` 経由の `_visible_samples` 依存と
`fit_court` 経由の `_refine` 依存）を避けるため、2 モジュール以上から共有されるスカラー計測
部品をインポートリーフに切り出す。**新規リーフを除き、分割モジュール間の import は
`solve.py` → 各モジュールの一方向のみ**（関数内遅延 import で循環をごまかさない）。

実行結果による補訂（2026-11-22）: 一方向制約に例外が 1 本、`solve_refine` →
`solve_candidates` のエッジを許容する。`_refine` の妥当性ゲートが `_is_plausible` を呼ぶため、
このエッジなしには挙動不変を（スカラー門の複製・batched ベクトル版への切替・`_refine` の
署名変更なしには）維持できない。`solve_candidates` は `solve_refine` を import せず、
循環は存在しない（実行時 import 実測で確認済み）。全体は依然として一方向非巡回である。

- `court/solve_measure.py`（リーフ。`solve*` と `batched` を import しない） —
  `_distance_map`、`_visible_samples`、`_line_distance`。`_markings_by_name` など
  候補側とリファイン側の両方から使われるヘルパもここに置く（最終判断は実装者）
- `court/solve_candidates.py` — 候補生成・割当・妥当性:
  `MAX_CANDIDATE_LINES_PER_FAMILY`、`MIN_NEAR_WIDTH_FRACTION`〜`MIN_AREA_FRACTION`、
  `EVIDENCE_NAMES`、`CENTRE_SERVICE_MIN_SUPPORT`、`HORIZONTAL_MARKING_NAMES`、
  `HORIZONTAL_ASSIGNMENTS`、`VERTICAL_ASSIGNMENTS`、`EVIDENCE_MIN_SUPPORT`、
  `SUPPORTED_LINE_SUPPORT`、`CANDIDATE_CHUNK`、`homography_from_line_pairs`、
  `_corner_order_is_valid`、`_is_plausible`、`_sides`、`_build_candidates`、
  `_candidate_constraints`、`_select_best_candidate`
- `court/solve_refine.py` — 対応付け・リファイン:
  `ASSOCIATION_TOLERANCE_PX`、`REFINE_SAMPLES`、`STRONG/FIT/REFINE_LINE_NAMES`、
  `MIN_LINES_FOR_K1`〜`MASK_CORNER_TRUST_PX`、`_SERVICE_T_JUNCTIONS`、
  `_associate`、`_residuals`、`_distance_residuals`、`_refit_line`、`_refine`。
  `_refine`（131 行）は「強い線の再推定→k1=0 角点最小二乗→9 パラメータ joint＋k1 グリッド→
  距離マップ磨き上げ→妥当性ゲート」の段で私有ヘルパへ分割する。`_distance_residuals`
  （62 行）も 3 責務（9 パラメータベクトル→H 再構成 / 行別サンプルの距離マップ読取 /
  サービス T 接合点残差）に分割する
- `court/solve.py`（残る公開顔） — `fit_court`、`Keypoint`、`FitResult`、
  `extract_keypoints`、`_probe_has_white`、`_summarise`、`_line_evidence`、
  `HORIZONTAL_TOL_DEG`、`SUPPORT_TOLERANCE_PX`、`KEYPOINT_PROBE_RADIUS_PX`、
  `EVIDENCE_SAMPLES`（F1 で別名化）、`COURT_CORNERS_M` 参照。
  **`_line_evidence` と `_summarise` は必ずこのモジュールに置き**、`_summarise` は
  `_line_evidence` をモジュール大域参照で呼ぶ（`fit_court → _summarise → _line_evidence`
  の経路が monkeypatch 契約の実体）。計測部品は `solve_measure` から import する
- **公開顔の据え置き（私の判断）**: `solve.py` は `fit_court`・`Keypoint`・`FitResult`・
  `extract_keypoints`・`homography_from_line_pairs` を再エクスポートし、`calibration.py`・
  `pose/shot_calibration.py`・`viz/overlay.py` の import を変えない。私有名は再エクスポート
  せず、直接 import している `test_solve_centerline.py`・`test_batched.py` の import を
  配置された新モジュールへ更新する（追従は配置のみ。アサーション不変。
  `test_performance_parity.py` には下限 assert を追加 — 制約節参照）
- `batched.plausible_courts` 内の `MIN_*` 定数遅延 import は参照先を `solve_candidates` に
  変えて**遅延のまま残す**（`solve_candidates` → `batched` の import が残るため循環は解消
  しない。src 内で唯一許す遅延 import として docstring に理由を記す）。`fit_court` は
  段組みの可読パイプラインとして ~50 行以内に収める

### コミットと検証の単位

- F1: まとめて 1〜3 コミット（削除／注釈／定数一元化で分けてよい）、F2: モジュール群で
  2〜4 コミット、F3: 分割 1 コミット＋テスト import 追従。各コミット前に全テスト＋ruff
- どのフェーズのどのコミットも、単体で checkout してテストが通る状態を保つ

## 実装者に委ねる範囲

- 新私有ヘルパ・新モジュール内の関数分割の粒度と命名（AGENTS.md の命名方針に従う範囲で）
- F1-4 の採用可否（差替判断が必要なほど diff が膨らむ場合は人間パートナーへ戻す）
- `test_solve_centerline.py`・`test_batched.py` の import 更新の書き方（alias import の是非含む）
- F2 の対象関数で、50 行前後に収めるため additional な私有関数を作るか素直に 2 分割するか

## 完了基準

- 全テストパス・ruff クリーン（F1〜F3 各段階で）
- `src/tennis_analytics/court/solve.py` < 500 行、src 内に 100 行超の関数なし
- `src/` 内の grep で、削除対象シンボル・角点テンプレートのコピー・リテラル 12（solve の 2 箇所）が残存しない
- `git diff` でスクリプトの公開挙動（CLI 出力・JSON キー）が変わっていないこと
- `STATUS.md` に整理実施を 1 行追記
