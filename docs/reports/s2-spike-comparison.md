# S2 スパイク比較表（確定値・正解20フレーム）

設計 §5「A と B を両方作る」に従い、共通の `scripts/evaluate_players.py`
で同じ正解20フレームを通して比較した。**2026-11-21 確定**。

- 正解: sample1 t=150〜153・156〜158・162〜164、sample2 t=80〜84・395〜399
  （`datasets/annotations/feet/`、人が付けた接地位置のみが基準）
- 出力: `results/s2/spike-a/`・`spike-a-cpu/`・`spike-b/`（動画別の
  `metrics.json`・`detections.csv`・オーバーレイ PNG）
- 人数の定義は設計 §6.6（`fully_in_frame` かつ コート+2 m 内のみが分母。
  sample1 38人/40人、sample2 33人/40人。外れた人は「観客・審判側」の定義）

## 実行方法（共通）

```
PYTHONPATH=. spikes/s2_a/.venv/bin/python scripts/evaluate_players.py \
  --backend ultralytics --backend-module spikes.s2_a.ultralytics_backend \
  --video <video> --annotations datasets/annotations/feet \
  --out results/s2/spike-a --timing 300

PYTHONPATH=. spikes/s2_b/.venv/bin/python scripts/evaluate_players.py \
  --backend torchfree --backend-module spikes.s2_b.torchfree_backend \
  --video <video> --annotations datasets/annotations/feet \
  --out results/s2/spike-b --timing 300
```

- 速度は sample1 の同一300フレーム（入力1280、1秒刻み）。`--timing` は
  `backend.detect()` のみの中央値で両者同一計測。sample2 の速度は非計測（比較軸外）。
- A の GPU は 3 GB 上限（設計 §5-A）。B は CPU 専用（torch なし）。

## 比較軸（確定値）

| 軸 | A（Ultralytics YOLO11n-pose） | B（MediaPipe pose + LiteRT） | 測り方 |
|---|---|---|---|
| 接地誤差 中央値 / 90pt（sample1） | 0.472 m / **17.81 m** | 0.466 m / 2.497 m | 基準: 中央値≤0.5・90pt≤1.0 |
| 接地誤差 中央値 / 90pt（sample2） | **0.255 m / 0.551 m**（基準内） | 検出0名のため算出不能 | 同上 |
| 検出率（sample1 / sample2） | 0.632（24/38） / 0.818（27/33） | 0.237（9/38） / **0.000（0/33）** | 基準 ≥0.95。両者未達 |
| 足首キーポイント取得率（s1 / s2） | 1.000 / 1.000 | 0.778 / 0.000 | 基準 ≥0.9 |
| 誤検出 内/外（s1 / s2） | 0/10 ・ 1/21 | 21/0 ・ 0/1 | 報告のみ |
| shared（1bbox=2人） | 5 / 0 | 1 / 0 | 報告のみ |
| 所有コード行数 | 111 行 | 392 行 | `wc -l spikes/s2_[ab]/*_backend.py` |
| フレーム処理速度（同一300枚） | GPU **23.6 ms** / CPU 93.3 ms | CPU **18.3 ms** | `--timing 300` 中央値 |
| GPU メモリ占有ピーク | 83.8 MB（上限3 GB 内） | 0（CPU・RSS 470 MB） | torch 実績 / RSS |
| 導入の壊れにくさ | 隔離 venv で解決。初回起動成功 | 隔離 venv で解決。初回起動成功 | `uv` 解決と依存衝突の有無 |
| ライセンス | AGPL-3.0（ultralytics） | Apache-2.0（MediaPipe モデル） | 再配布条件は本線側で判断 |

## 読み方（判断材料の整理）

1. **B は sample2（4K ワイド）で全滅**（検出0名・足首0）。検出段 224 px
   レターボックスでは遠側コートの人物が崩れるためで、本受入構成では
   実用不可。速さ（18.3 ms）とライセンスの良さを精度が帳消しにしている。
2. **A は sample2 で誤差基準を内側からクリア**（0.255 / 0.551 m）。
   弱点は sample1 の2点に集中:
   - 検出率 0.632 — 遠側コートの2人を大半のフレームで見逃し（入力1280で
     遠側人物が約50 px）。sample2 では同じ2人を検出できているので、
     解像度・スライス系の対処余地がある。
   - p90 17.81 m — 近側選手の縦長 bbox 拡張矩形に遠側選手の正解接地点が
     飛び込む誤マッチ＋ベースライン後方の射影発散領域の重ね技。
     マッチ規則（bbox 拡張 5%）と射影の信頼域の見直しで改善の見込み。
3. 検出率 0.95 は両者未達。勝者を決めた後、Task 13 昇格時に対応策
   （imgsz 増大・スライス、マッチ規則の改良）を盛る必要がある。
   数値の緩め方はしない。

## 判断結果（2026-11-22 確定）

**人の判断により、A案（Ultralytics YOLO-pose）を本線方針として採用。**

- **選定理由**:
  - A案は `imgsz=1920` により遠景を含め検出数 `35/40`（sample1）・`40/40`（sample2）と高検出率を達成可能であり、GPU 推論速度も約 20 ms と高速。
  - B案（MediaPipe / MoveNet MultiPose）は 4K 遠景での検出精度が著しく劣るか、検出を改善しようとすると CPU で 167〜177 ms（A GPU の 5〜9 倍）を要し、受入基準を満たすことが困難。
- **B案リソースの保管**:
  - B案の検証結果・実装コード・依存・重み取得元・各種プローブスクリプトは、将来の非 torch / LiteRT / ONNX 化の検討リソースとして `docs/reports/s2-spike-b/` に整理・保管した。
- **本線（Task 13）での対応項目**:
  - 現状の課題である「遠側選手の検出率不足」「審判・コート外観客の誤検出」「マッチング規則の誤判定（外れ値）」を解決するため、Task 13 昇格実装にて以下を組み込む：
    1. 高解像度（`imgsz=1920`）または上位モデル（`yolo11s-pose` 等）の適用
    2. S1 コート校正に基づくコート外・審判領域フィルタの導入
    3. 接地点とバウンディングボックス下端位置関係に基づく適正なマッチング規則への改修

## 追加調査（2026-11-21 夕方・勝者判断前）

### A: imgsz=1920 でbboxカバー（YOLO11n 直接プローブ・GPU・同一20フレーム）

| 構成 | sample1 | sample2 | 推論中央値 |
|---|---|---|---|
| imgsz=1280（現行） | 25/40 | 33/40 | 18〜25 ms |
| imgsz=1920 | **35/40** | **40/40** | 19.6〜21.5 ms |

A の p90 17.81 m の外れ値は検出ではなく**マッチ規則の欠陥**と確定（上位4件
すべて、近側選手の bbox 拡張矩形へ遠側選手の正解接地点がbbox中部で飛び込む
誤マッチ）。マッチを「bbox 下端付近を通過する観測のみ合格」にすれば消える
見込み（Task 13 の実装修正で対応）。

### B 救済①: タイリング（`spikes/s2_b/tile_probe.py`・既存 BlazePose 検出段のまま）

| 構成 | sample1 | sample2 | フレーム中央値 |
|---|---|---|---|
| 現行（全画面→224px） | 9/40 | 0/40 | 18 ms |
| tile 2×2 | 6/40 | 0/40 | 69〜144 ms |
| tile 3×3 | 9/40 | 1/40 | 166〜227 ms |

`pose_detection.tflite` は顔ボックス検出器で、学習分布（顔が入力の2〜5割）
に対しテニス遠景は分布外。タイリングでは救えない。

### B 救済②: MoveNet MultiPose Lightning fp16 への張替（`spikes/s2_b/multipose_probe.py`）

検出段だけを MultiPose（NMS 内蔵・torch 不要）に張った箱推論。人物スコアが
遠景では 0.05〜0.18 と低いためしきい値 0.05 / 0.1 で別集計。

| 入力 | sample1 (0.05 / 0.1) | sample2 (0.05 / 0.1) | フレーム中央値 (CPU) |
|---|---|---|---|
| 192 | 23 / 23 | 12 / 11 | 23〜25 ms |
| 256 | 25 / 25 | 14 / 13 | 40〜43 ms |
| 384 | 31 / 29 | 23 / 20 | 91〜96 ms |
| 448 | 33 / 32 | 21 / 21 | 129〜134 ms |
| 512 | 33 / 32 | 30 / 27 | 167〜177 ms |

MultiPose 張替で B の検出は劇的に改善する（sample2 で 0→30）が、A の
imgsz=1920（35/40・40/40・GPU 約20 ms）には全構成で及ばない。CPU コストは
A GPU の 5〜9 倍。人物スコア分布が低く信頼できるゲートが置けない、
6人上限、MultiPose のボックス下端は足首付近で靴底ではない、の弱点あり。
