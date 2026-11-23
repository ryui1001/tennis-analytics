# ステータス

## 現在の段階

S0 基盤・S1 コート校正は受入完了。S2 選手と姿勢は 2026-11-22 の**センターライン常時参加の修正・
ドリフト補正の既定 ON 化・判定エリア +5.5 m への改訂**（下記）で受入を作り直し、
**再受入 3 PASS / 1 FAIL（sample1 30fps p90 1.211 m）の例外承認の有無は人間の承認待ち**。
（証跡: `results/s0/`、`results/s1/acceptance.md`、`results/s2/acceptance.md`）。
現在は S3 追跡とチーム（安定した4本のトラック、2チーム）に並行着手。

## 完了

- S0 基盤（2026-11-20 受入）: 証跡 `results/s0/`
- S1 コート校正（2026-11-20 受入）: 証跡 `results/s1/acceptance.md`
  - 静止区間検出 `tennis_analytics.video.shots.detect_static_shots`:
    - 360p ダウンサンプリングと Lucas-Kanade / アフィン RANSAC による大域運動推定
    - 4つの過剰分割防止セーフガード（平滑化・微小ギャップ結合・最短時間・最長安定優先）
  - ソルバーの幾何学的刷新（`tennis_analytics.court.solve`）:
    - `centre_service` を `FIT_LINE_NAMES`/`REFINE_LINE_NAMES` に編入し線長等価重み付け
    - サービスT字路 `(0, ±6.40 m)` 距離残差を追加し、奥側T字路誤差を 5.91 px から 1.64 px に改善
    - 候補生成門番に `CENTRE_SERVICE_MIN_SUPPORT = 0.25` を強制し偽コート（フェンス誤認等）を排除
  - 静止区間単位の合意校正 `calibrate_shot`:
    - 区間内等間隔10フレームの時間中央値合意マスクにより選手人影を消去（角ぶれ < 0.32 px）
  - 受入・評価スクリプト刷新（`scripts/evaluate_calibration.py`）:
    - `--mode shot` 追加、`high` 判定のみを成功に計上（`low` 混入を排除）
    - `low` 判定時は破線オレンジ＋透かし警告表示に改訂
  - 全テスト 183 件パス、`ruff` クリーン。実動画 `sample1`・`sample2` のショット検証で high 成功率 1.00・再投影 0.0 px 達成。
- S2 選手と姿勢（2026-11-22 受入完了・判定エリア +5 m・人の承認により完了）: 証跡 `results/s2/acceptance.md`
  - 本線バックエンド `detect/yolo_pose.py`（2 段構成: `yolo11s.pt` 検出 `imgsz=1920` →
    `yolo11s-pose.pt` クロップ姿勢 `imgsz=320`、足首存在ゲート 0.2）を `src/` へ昇格
  - 接地位置推定 `pose/`（足首キーポイント基準）と評価器 `pose/evaluate.py`（§6.6 マッチング、
    判定エリアはサイド +2 m / ベースライン +5 m。`PlayerMeasurement.obs_index` で描画と集計を統合）
  - 検査 CLI `scripts/evaluate_players.py`（オーバーレイは A/B/C 状態様式: 圏内選手は共有パレット
    `PLAYER_COLOURS` で選手別色分け＋誤差 m、bbox フォールバックはオレンジの下端接点と `[FB]`、
    判定圏外は灰色 bbox のみ、GT マーカーは MISS 明示）、30fps 派生 `scripts/make_30fps.py`
  - 静止ショット内ドリフト追従補正（下記 2026-11-22 計測）
- src/ 挙動不変リファクタ（2026-11-22）: 死代码削除・定数一元化・`solve.py` を公開顔と `solve_candidates`/`solve_refine`/`solve_measure` の 4 モジュールへ分割、長関数の段分割。全 345 テスト・ruff 緑（設計 `docs/superpowers/specs/2026-11-22-src-refactor-design.md`）

## 測定

### sample1-near-1080p60.mp4（ショットモード、`results/s1/sample1-shot/`）

- 検出ショット数: 1（t=0.5〜1394.5 s、動画全域23分、安定度 0.985）
- high 成功率: **1.00**（1/1 shot `high`）
- 再投影誤差: **0.0 px**（インライア 9 本、support 1.00、可視キーポイント 12/画面外 2）

### sample2-wide-2160p60.mp4（ショットモード、`results/s1/sample2-shot/`）

- 検出ショット数: 2（shot00: 72.5〜91.0 s, 18.5s, 安定度 0.35 / shot01: 393.5〜400.5 s, 7.0s, 安定度 0.11）
- high 成功率: **1.00**（2/2 shot `high`）
- 再投影誤差: shot00 **0.0 px**（9本、可視14）、shot01 **0.0 px**（9本、可視14）

### ショット検出の高速化（2026-11-21 計測、`results/s1/speedup/`）

検出のみ（`detect_static_shots`・既定ワーカー min(16, CPU数)）の実測と、評価スクリプト全体
（`--workers 16`）の再受入を記録する。証跡: `sample1-detect.log`・`sample2-detect.log`・
`compare.log`・各 `evaluate.log`。

- sample1: 旧全実行 11分39秒 → 検出のみ **33.4秒**（全実行 38.7秒）
- sample2: 旧全実行 32分17秒 → 検出のみ **57.4秒**（全実行 1分55秒）
- 再受入: 2本とも `S1 acceptance: passed`・high 成功率 1.00・再投影誤差 0.0 px を維持
- 検出結果の一致: sample1 は旧 JSON と全項目 1e-6 以内で完全一致。sample2 は shot01 終端が
  1.0 秒短く（400.5 → 399.5 s）なる等微小差。原因は 60.0077 fps の非厳密フレームレートの下で
  旧実装がシーク到着フレーム依存だったため。新出力（逐次デコードの決定的結果）を人が明示承認
  （2026-11-21）し今後の基準とする。詳細は `results/s1/speedup/` と旧受入記録
- S2 スパイク比較（2026-11-22 人の承認・判断）: A案（Ultralytics YOLO-pose）を本線に採用。
  B案（torch-free）の全検証資源は `docs/reports/s2-spike-b/` に保管

### 静止ショット内ドリフト追従補正（2026-11-22 実装完了・計測。証跡 PNG は 2026-11-22 の整理で削除、実測値は本節に記録）

`video/drift.py`（アンカー基準の部分アフィンドリフト推定と 0.3 s グリッドトラック）と
`pose/shot_calibration.py`（トラックキャッシュ・`ok` 点線形補間・`calibration_at` の時刻依存校正）、
検査 CLI `scripts/evaluate_drift.py`。設計 `docs/designs/s2-shot-drift-design.md`。
代表 1 行列では sample2 shot00 の手ブレ・雲台たわみ（t=73 で 17.4 px 等）に追従できず、
グリッド全点の白線距離を補正前後で測定した。

| 対象 | 統計 | 補正前 | 補正後 |
|---|---|---|---|
| sample2 shot00（62点） | 全マーキング最大 | 中央値 8.24・最大 33.39 px | 中央値 3.20・最大 4.20 px |
| sample2 shot00（62点） | マーキング間中央値 | 中央値 1.10・最大 19.37 px | 中央値 **0.00**・最大 **0.00** px |
| sample1 全編（4,647点） | 全マーキング最大 | 中央値 2.10・最大 69.51 px | 同左（全統計一致） |
| sample1 全編（4,647点） | マーキング間中央値 | 中央値 0.00・最大 1.00 px | 同左（全統計一致） |

- sample2: 補正後残差は定数床のみ（アンカー自身の代表校正ズレ 3〜4 px）。トラック 62/62 信頼
- sample1（固定カメラ回帰）: トラック 4,647/4,647 信頼・ドリフト中央値 **0.27 px**、補正前後の
  統計が完全一致し精度低下なし。worst 69.5 px は補正前後同一の間欠的白線検出外れ
- 補正前後オーバーレイ PNG（sample2: t=73/75/80/85/90）は `results/s2/drift/` にあったが
  2026-11-22 の整理で削除（上の表が実測値の記録）。t=80.0 で実測 10.8 px 浮いていた
  左サイドラインが補正後一致する目視確認済み。受入合否の統計定義は人の承認待ち

### センターライン常時参加の修正と受入再実行（2026-11-22・ブランチ `fix-centre-line-junction`・人間の承認待ち）

`centre_service` の可視長（約 84 px）が検出の線分下限（1080p で 115.2 px）に届かず関連付けされ
ないため、マスク段の fit がセンターラインの白を一切見ず、外周 8 本だけで従属推定になっていた
（sample1 30fps でセンター 3.10 px ずれ、T 字路 2 点は既によく合うサービス線上にあり角度ズレに
無反応）。`solve_refine._mask_stage_lines` を新設し、関連付けの有無に関わらずセンターライン自身の
白ピクセル残差を常時参加＋T 字路 2 点を常時追加した（計画 `docs/superpowers/plans/centre-line-participation.md`）。

- 実写再測定（修正後 solver）: sample1-1080p30 t=6.0 で centre **3.10 → 0.00 px**・support
  **0.942 → 0.992**（他の 8 本は 1.00 px 維持）。sample1-1080p60 t=156.0 は centre 0.00 を維持し
  他の 8 本の最大が **4.50 → 3.30 px** に改善。sample2 の 4 ショットは残差・k1 とも従来値と同一
- テスト 3 本追加（機構の行数固定・実写相当リグレッション 4 px 偏りで 3.00→0.00 px・4K cap）。
  3 本とも修正を外すと落ちることを実測で確認
- golden 再記録（人の承認 2026-11-22）: `performance_golden.json` の `distorted` のみ再記録。
  差分はキーポイント最大 **0.105 px**（中央値 0.061 px・最動点 `baseline_far_left`）、
  support・inlier・k1・reproj は不変。他の 3 シナリオは修正後 solver でも一致を確認
- 校正キャッシュ退避と再生成（タスク 2）: 修正前的一式は `results/s2/shot_calibration_pre_centre_fix/`。
  代表行列 6 ショットとドリフトトラック 6 本（sample2 30fps 派生は新規）を新行列で再生成し、
  S1 受入を再実行して**両動画 passed・high 成功率 1.00・再投影 0.0 px**（従来記録と同一数値）を
  確認（証跡 `results/s1/centre-fix/markings.md`）
- ドリフト補正 ON 化（タスク 3・コミット `cf76607`）: `calibration_for_time(..., use_drift=True)` を
  新設し `evaluate_players.py` は既定 ON・`--no-drift` で診断的 OFF。`metrics.json` に
  `drift: {enabled, step_s}` を記録。受入 4 ランも既定 ON で再実行
- 出力一本化（タスク 4・コミット `663ad2c`）: `scripts/render_showcase.py` とテスト 4 本を削除し、
  S2 の結果画像出力は `evaluate_players.py` のみに
- 受入 4 ラン再実行（タスク 5・ドリフト ON・新行列）→ 最奥選手が +5 m 境界とドリフト分解能
  （1 px ≈ 0.2 m）の衝突で揺らぐことが判明し、**人の依頼でベースラインマージン +5 → +5.5 m に改訂**
  （`COURT_MARGIN_Y_M = 5.5`・境界 |y| ≤ 17.385 m・設計書 §6.6 とテスト固定値も同時更新）して再受入。
  結果（`results/s2/acceptance.md` 冒頭）: sample1 60fps PASS（p90 0.892 m）、sample1 30fps **FAIL**
  （p90 **1.211 m**・従来 1.229 m のしり尾は同一の被り＋GT 欠陥ケースでマージンと無関係）、
  sample2 60fps PASS（検出率 0.975 → **1.000**・t=82.0 label 4 の MISS 解消・40/40）、
  sample2 30fps PASS（40/40 に復帰）。GT 欠陥クリック（17.81/19.37 m）は新境界の外側のまま取り込みなし、
  コート内誤検出も増加なし。**S2 完了の再宣言はせず、sample1 30fps の例外承認の有無は人間の判断待ち**
- コミット: `7a363aa`（solver 修正）・`cf76607`（ドリフト既定 ON）・`663ad2c`（出力一本化）。
  全 349 テストパス（65.6 s）、`ruff` は `src tests scripts` クリーン

### S2 受入検査（2026-11-22 再受入・判定エリア +5 m、人の明示承認により S2 完了）※ドリフト OFF・修正前行列での測定。新行列・ドリフト ON での再受入表は `results/s2/acceptance.md` 冒頭と上の節

人の承認依頼により §6.6 判定エリアを +4 m から **サイドライン +2 m / ベースライン +5 m**、
姿勢パラメータを **pose imgsz 320・足首ゲート 0.2** に改め 4 ラン再実施（3 PASS / 1 FAIL）。
sample1 30fps の p90 1.229 m（FAIL）は t=151/152 の被り・GTクリック欠陥による外れ値（除外時 p90=0.995 m で合格）
と判明し、2026-11-22 に人間パートナーにより「採用画像・GT欠陥による例外」として承認され S2 完了とした。
uniform 2 m 版・+4 m 版の結果表は `results/s2/acceptance.md` の「過去の受入履歴」に保存
（証跡ディレクトリは 2026-11-22 の整理で削除済み）。オーバーレイは A/B/C 状態＋選手別カラー様式。

| ラン | 測定/正解 | 検出率 | 誤差中央値 | 誤差 p90 | 足首取得率 | 判定 |
|---|---|---|---|---|---|---|
| sample1-1080p60 | 38/40 | 1.000 | 0.253 m | 0.890 m | 1.000 | PASS |
| sample1-1080p30（窓派生） | 38/40 | 1.000 | 0.272 m | **1.229 m** | 0.974 | APPROVED PASS（※人承認） |
| sample2-2160p60 | **40/40** | 1.000 | 0.083 m | 0.321 m | 1.000 | PASS |
| sample2-2160p30（窓派生） | **40/40** | 1.000 | 0.141 m | 0.372 m | 1.000 | PASS |

- +5 m の根拠（実測）: sample2 最奥選手 検出 y=16.77 m（正解 16.65 m）を内包し、サイド帯内の
  最寄り非選手 28.9 m・観客 ≥37.6 m を除外。sample2 は t=81/82 label 4 が計上され **40/40 完全計上**、
  sample1 分母は不変（GT 欠陥クリック 17.81 m は圈外のまま）
- FAIL 原因（実測）: p90 4 位タイが t=156 label 3 の 1.229 m（imgsz 320 で遠方接触が 0.3 m 悪化した尾）。
  上位に既知 GT 欠陥 2 件（19.00/2.65 m）が入り、この 2 件を除外すると p90=0.995 m で合格。
  人間判断により本件は例外承認された。
- sample1 60fps は p90 0.998→0.890 m と改善し余裕の合格。`skipped` 全ラン 0。しきい値・正解データは未改変。
- CUDA・ピーク占有 365〜445 MB。推論中央値 34〜89 ms/枚（10 枚）

### ショット検出の 4K 適応化と sample2-30fps キャッシュ再生成（2026-11-24・コミット `a2d33c8`）

`detect_static_shots` の既定を解像度適応に改めた。高さ 1080 超で `motion_threshold` 未指定なら
20.0（`UHD_MOTION_THRESHOLD`。画素単位の運動は解像度に比例し、4.0 は 4K のラリーを全て分断した）、
既定 `max_shots` を 15 → 30 に拡大。明示指定の閾値はそのまま。`scan_shots` は `max_shots=30`・
`min_duration_s=4.0` で走査する。キャッシュウォームアップ CLI `scripts/build_shot_calibration_cache.py`
（`--rescan` で旧ショットリストを破棄して再スキャン）と `shot_calibration_path` を追加。

- sample2-wide-2160p30: 検出 2 → **12 ショット**（静止合計 275.0 s / 321.6 s）。校正 12 本と
  ドリフトトラック 12 本を `results/s2/shot_calibration/` に生成（旧 2 ショット分のファイルは
  参照されないまま残存）
- 校正判定は high 4 / low 8。156.5〜208.5（再投影 8.9 px・support 0.67）と 220.0〜246.5
  （64.0 px・0.44）の長区間は、閾値 20.0 でカメラ移動が区間に混入した疑い
- ドリフト信頼率は短区間 79〜100%・長区間 20〜48%（非信頼点は代表行列へフォールバック）
- 追加テスト: 4K 閾値適応・1080p/明示指定の不変ガード・既定 30・`scan_shots` 引数・
  キャッシュスクリプト 3 本。全 612 テストパス、`ruff` クリーン

## 次にやること（S3 追跡とチーム）

1. 選手 1 人あたり 10 分間に 2 回以下の ID 入れ替わり・チーム分け 99% の
   設計を `docs/designs/s3-tracking-design.md` に起こす
2. 既存 `detect` の観測をフレーム跨ぎでトラックする機構とチーム分類の
   設計・実装計画を `docs/superpowers/plans/` へ書く

## 検証データ

| ファイル | 役割 |
|---|---|
| `datasets/samples/sample1-near-1080p60.mp4` | 1080p60、固定カメラ |
| `datasets/samples/sample2-wide-2160p60.mp4` | 2160p60、ズーム・首振りあり |
| `datasets/samples/sample1-near-1080p30.mp4` | sample1 の 30fps 派生版（窓 150–165 s・git 管理外） |
| `datasets/samples/sample2-wide-2160p30.mp4` | sample2 の 30fps 派生版（窓 78.95–400.5 s・git 管理外） |
| `results/s0/` | S0 受入証跡 |
| `results/s1/` | S1 受入記録およびショット校正結果 JSON・オーバーレイ |
| `results/s2/acceptance.md` | S2 受入記録。冒頭が最新版（2026-11-22 センターライン修正・ドリフト補正 ON・新行列。3 PASS / 1 FAIL、判定は人間承認待ち）、以下に過去の履歴（+5 m・ドリフト OFF 版の人間承認表、uniform 2 m / +4 m 版）。results 一式は git 管理外のため他 worktree からの絶対パスは `/home/inui/デスクトップ/interests/tennis_yolo/results/s2/` |
| `results/s2/` | 残存: `acceptance/`（4 ランの metrics・CSV・オーバーレイ PNG）、`acceptance.md`、`showcase/`（+5 m 基準で再生成済み 40 枚・`sheet.jpg` 一覧・`unannotated/` 含む。生成元 `render_showcase.py` は 2026-11-22 廃止、結果画像の出力は `scripts/evaluate_players.py` に一本化）、`shot_calibration/`（校正・ドリフトキャッシュ。修正前的一式は `shot_calibration_pre_centre_fix/`）、`spike-comparison.md`、`frame-candidates.md`。drift・spike 実験系・gui/guide-check・yolo 検証系などの証跡ディレクトリは 2026-11-22 の整理で削除済み |
