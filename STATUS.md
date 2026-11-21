# ステータス

## 現在の段階

S0 基盤・S1 コート校正は受入完了（証跡: `results/s0/`, `results/s1/acceptance.md`）。
次は **S2 選手と姿勢**（検出、キーポイント、接地位置）。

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

## 次にやること（S2 選手と姿勢）

1. Task 13: 勝者 A案（Ultralytics YOLO-pose）を本線へ昇格（`src/tennis_analytics/detect/`）:
   - `imgsz=1920` または上位モデルによる遠景検出率の向上（目標 ≥ 95%）
   - S1 コート校正に基づくコート外・審判領域フィルタの実装
   - 接地点と bbox 位置関係に基づく評価マッチング規則の改修
2. Task 14: S2 受入検査の実施（2動画 × 2フレームレートの計4通り）と証跡保存

## 検証データ

| ファイル | 役割 |
|---|---|
| `datasets/samples/sample1-near-1080p60.mp4` | 1080p60、固定カメラ |
| `datasets/samples/sample2-wide-2160p60.mp4` | 2160p60、ズーム・首振りあり |
| `results/s0/` | S0 受入証跡 |
| `results/s1/` | S1 受入記録およびショット校正結果 JSON・オーバーレイ |
