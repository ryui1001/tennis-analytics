# ステータス

## 現在の段階

S0 基盤・S1 コート校正は受入完了。S2 は 2026-11-22 に判定エリア改訂（サイドライン +2 m /
ベースライン +4 m）で再受入し **3 PASS / 1 FAIL**（閾値 5 mm 超え・人間判断待ち。証跡:
`results/s0/`、`results/s1/acceptance.md`、`results/s2/acceptance.md`）。
次は **S3 追跡とチーム**（安定した4本のトラック、2チーム）。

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
- S2 選手と姿勢（2026-11-22 再受入・3 PASS / 1 FAIL・人間判断待ち）: 証跡 `results/s2/acceptance.md`
  - 本線バックエンド `detect/yolo_pose.py`（A案 2 段構成: `yolo11s.pt` 検出
    `imgsz=1920` → `yolo11s-pose.pt` クロップ姿勢）を `src/` へ昇格
  - 接地位置推定 `pose/`（足首キーポイント基準）と評価器 `pose/evaluate.py`（§6.6 マッチング）
  - 検査 CLI `scripts/evaluate_players.py`、30fps 派生 `scripts/make_30fps.py`
  - 静止ショット内ドリフト追従補正（下記 2026-11-22 計測）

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

検出のみ（`detect_static_shots`・既定ワーカー min(16, CPU数)）の実測と、
評価スクリプト全体（`--workers 16`）の再受入を記録する。
証跡: `sample1-detect.log`・`sample2-detect.log`・`compare.log`・各 `evaluate.log`。

- sample1: 旧全実行 11分39秒 → 検出のみ **33.4秒**（全実行 38.7秒）
- sample2: 旧全実行 32分17秒 → 検出のみ **57.4秒**（全実行 1分55秒）
- 再受入: 2本とも `S1 acceptance: passed`・high 成功率 1.00・再投影誤差 0.0 px を維持
- 検出結果の一致: sample1 は旧 JSON と全項目 1e-6 以内で完全一致。
  sample2 は一致せず（shot00 安定度 0.34614 対 旧 0.35270、shot01 は
  393.5〜399.5 s・安定度 0.13244 で、旧の 393.5〜400.5 s・安定度 0.10769
  に対し終端が 1.0 秒短く 400.5 → 399.5 s、時間 7.0 → 6.0 s）。
- 原因候補: sample2 のフレームレートは 60.0077 fps で厳密な 60 fps ではない。
  旧実装は各時刻へ別々にシーク（POS_MSEC）していたのに対し、新実装は
  逐次デコードでサンプル時刻以上の最初のフレームを採るため、同じグリッド時刻でも
  1フレームずれた実フレームを採ることがあり、運動量と平滑化結果がわずかにずれる。
  厳密 60.000 fps の sample1 では完全一致している。
- 方針: 新出力を今後の基準として採用する。±1 フレーム差は決定的な逐次デコードに
  由来するもので、旧値はシーク到着フレーム依存の副産物だった。人が定めた受入基準
  （high 成功率と再投影誤差）は新証跡で clear。今後の再受入比較の基準は
  `results/s1/speedup/sample2-shot/*.json`。
- 承認: 「新出力を基準採用」の方針について人が明示承認（2026-11-21）。
  S2 側は候補時刻 sample2 t=400.0 → 395.0 への差し替えと、
  Worktree 側の旧キャッシュ再生成を要する（`results/s2/frame-candidates.md`）。
- S2 スパイク比較（2026-11-22 人の承認・判断）:
  A案（Ultralytics YOLO-pose）を本線に採用。B案（torch-free）の全検証資源
  （コード・重み取得元・実験スクリプト）は `docs/reports/s2-spike-b/` に保管。
- 静止ショット内ドリフト追従補正（2026-11-22 実装完了・証跡 `results/s2/drift/`）:
  - `video/drift.py`: アンカーフレーム基準の部分アフィンドリフト推定（720p LK+RANSAC、
    入力ピクセル系の 3×3 行列）とショット全域 0.3 s グリッドトラック（外れ値は恒等化）
  - `pose/shot_calibration.py`: トラック JSON キャッシュ、`ok` 点線形補間（ギャップ
    2.0 s 超は補正なしに明示的に倒す）、`H' = D @ H` 合成、`calibration_at` が
    `Calibration` 型そのままの時刻依存校正を返す
  - アンカーは中点でなく代表 H と最一致の計測フレーム（両端 10% 内側の 8 探査点）
  - `scripts/evaluate_drift.py`: 全グリッド点の白線距離を補正前後・2統計で測定
  - 設計 `docs/designs/s2-shot-drift-design.md` / 計画 `docs/superpowers/plans/s2-shot-drift.md`
  - 受入合否の統計定義（フレーム毎全マーキング最大距離 vs マーキング間中央値）は
    人の承認待ち（下記実測を並べて提示済み）

### 静止ショット内ドリフト追従補正（2026-11-22 計測、`results/s2/drift/`）

代表 1 行列では sample2 shot00 の手ブレ・雲台たわみ（t=73 で 17.4 px 等）に
追従できず、グリッド全点の白線距離（フレーム毎・全マーキング最大距離の系列と
マーキング間中央値の系列の 2 統計）を補正前後で測定した。

| 対象 | 統計 | 補正前 | 補正後 |
|---|---|---|---|
| sample2 shot00（62点） | 全マーキング最大 | 中央値 8.24・最大 33.39 px | 中央値 3.20・最大 4.20 px |
| sample2 shot00（62点） | マーキング間中央値 | 中央値 1.10・最大 19.37 px | 中央値 **0.00**・最大 **0.00** px |
| sample1 全編（4,647点） | 全マーキング最大 | 中央値 2.10・最大 69.51 px | 同左（全統計一致） |
| sample1 全編（4,647点） | マーキング間中央値 | 中央値 0.00・最大 1.00 px | 同左（全統計一致） |

- sample2: ドリフト変動（0〜33 px）は除去され、補正後残差は定数床のみ。
  床はアンカーフレーム自身の代表校正ズレ（横線 1 本 3〜4 px）で、
  ドリフト誤差ではない。トラック 62/62 信頼・アンカー t=85.7。
- sample1（固定カメラ回帰）: トラック 4,647/4,647 信頼・ドリフト中央値
  **0.27 px**、補正前後の統計が完全一致し精度低下なし。worst 69.5 px
  （t=387.6 等）は補正前後同一の間欠的白線検出外れでドリフトとは無関係。
- 補正前後オーバーレイ PNG（sample2: t=73/75/80/85/90）は
  `results/s2/drift/sample2/` に保存。t=80.0 で実測 10.8 px 浮いていた
  左サイドラインが補正後一致を目視確認。

### S2 受入検査（2026-11-22 再受入、`results/s2/acceptance.md`）

人の承認で §6.6 判定エリアを uniform 2 m から **サイドライン +2 m / ベースライン +4 m** に改め 4 ラン再実施（3 PASS / 1 FAIL）。
旧 uniform 2 m の証跡は `results/s2/acceptance-uniform2m-20261122/`。ショーケースの表示判定も同一基準。

| ラン | 測定/正解 | 検出率 | 誤差中央値 | 誤差 p90 | 足首取得率 | 判定 |
|---|---|---|---|---|---|---|
| sample1-1080p60 | 38/40 | 1.000 | 0.301 m | 0.998 m | 1.000 | PASS |
| sample1-1080p30（窓派生） | 38/40 | 1.000 | 0.326 m | **1.005 m** | 0.974 | **FAIL** |
| sample2-2160p60 | 38/40 | 1.000 | 0.073 m | 0.271 m | 1.000 | PASS |
| sample2-2160p30（窓派生） | 38/40 | 1.000 | 0.140 m | 0.441 m | 1.000 | PASS |

- FAIL 原因（実測）: ベースライン +4 m で t=151.0/153.0・label 3 が分母に追加。t=151 の誤差 2.65 m
  （正解クリックが遮蔽奥側選手の胴体に乗る既知の GT 欠陥）が境界値 t=164 label 3（1.005 m）を
  p90 ランク（4 位）へ押し上げ、閾値を 5 mm 超過。追加 2 人を除けば 0.900 m に戻る。
  足首 <0.3 の 1 人は追加 2 人のうち片側（遮蔽の t=151 と推定）
- `skipped` 全ラン 0。しきい値・正解データは未改変。GT やり直し / マッチ距離上限規則追加 /
  uniform 2 m への逆戻りは人間判断待ち（詳細 `results/s2/acceptance.md`）
- CUDA・ピーク占有 約 365 MB。推論中央値 37〜89 ms/枚（10 枚）。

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
| `results/s2/acceptance.md` | S2 受入記録（3 PASS / 1 FAIL）。results 一式は git 管理外のため他 worktree からの絶対パスは `/home/inui/デスクトップ/interests/tennis_yolo/results/s2/`（acceptance/、acceptance-uniform2m-20261122/、showcase/、drift/、shot_calibration/） |
| `results/s2/showcase/` | S0-S2 展示用 20 枚（コート線塗り＋選手BOX/キーポイント＋正解誤差、`sheet.jpg` に一覧） |
| `results/s2/drift/` | ドリフト追従補正の受入証跡（評価 JSON・補正前後オーバーレイ） |
