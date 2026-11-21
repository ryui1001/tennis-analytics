# S2 スパイク B（torch-free 構成）アーカイブ

本ディレクトリは、S2「選手と姿勢」のスパイク検討において検証された **B案（PyTorch を実行環境に導入しない torch-free 構成）** の実装コード、実験スクリプト、依存関係、重み取得元を整理・保管したアーカイブです。

2026-11-22 の人の判断により本線採用は A案（Ultralytics YOLO-pose）となりましたが、将来的に推論環境を PyTorch 非依存（LiteRT / TFLite / ONNX）で軽量化する際の技術的資産として参照・再利用できます。

---

## 1. 構成概要と試行モデル

### 1-1. MediaPipe BlazePose + LiteRT (`torchfree_backend.py`)
- **人物検出器**: `weights/pose_detection.tflite`（MediaPipe 公式 BlazePose 検出段、224×224 レターボックス）
- **姿勢推定器**: `weights/pose_landmark_heavy.tflite`（MediaPipe 公式 Heavy ランドマーク、256×256）
- **特徴**: Anchor デコード、重み付き NMS、ROI アライメント・回転補正をすべて NumPy / OpenCV で自前実装（392行）。
- **結果**:
  - `sample1` (1080p): 検出率 0.237（9/38）、誤差中央値 0.466 m、CPU 18.3 ms。
  - `sample2` (4K ワイド): 検出率 **0.000（0/33）**。
  - **課題**: 検出器が顔主体の近景（顔が画面の 20〜50%）を想定して学習されているため、4K ワイドの遠側選手（顔が十数ピクセル）を検出不可。

### 1-2. タイリング救済プローブ (`tile_probe.py`)
- 全画面を 2×2 / 3×3 分割して BlazePose 検出器に入力。
- **結果**: 3×3 分割でも `sample2` は 1/40 のみ検出、フレームあたり 166〜227 ms に悪化し解決せず。

### 1-3. MoveNet MultiPose 差し替えプローブ (`multipose_probe.py`)
- **モデル**: `weights/movenet_multipose_lightning_fp16.tflite`（入力可変、NMS 内蔵、torch 不要、Apache-2.0）
- **結果**:
  - `sample2` でも 30/40 まで検出が回復。
  - **課題**: CPU で 167〜177 ms（A案 GPU の 5〜9 倍の計算コスト）。遠景人物の信頼度スコアが 0.05〜0.18 と低く閾値設定が極めてシビア、6人検出上限、bbox 下端が足首付近で靴底接地点とズレる等の制約あり。

---

## 2. ファイル一覧

| ファイル | 内容 |
|---|---|
| `README.md` | 本書（構成、実験結果、再現手順） |
| `SOURCES.md` | 公式配布モデルのダウンロード元 URL、SHA256 チェックサム、実測に基づくパラメータ設定 |
| `requirements.txt` | 実行に必要な最小限の依存関係（`ai-edge-litert` または `tflite-runtime`、`opencv-python`、`numpy`） |
| `torchfree_backend.py` | MediaPipe 検出段＋Heavy 姿勢推定段の完全な自前実装（`register_backend("torchfree", ...)` 準拠） |
| `multipose_probe.py` | MoveNet MultiPose Lightning fp16 を用いた解像度別・スコア閾値別のプローブ検証スクリプト |
| `tile_probe.py` | 画面分割（タイリング）による遠景人物救済検証スクリプト |

---

## 3. 再現・実行方法

```bash
# 1. 隔離仮想環境の作成と依存導入
mkdir -p spikes/s2_b && uv venv spikes/s2_b/.venv
uv pip install --python spikes/s2_b/.venv/bin/python -r docs/reports/s2-spike-b/requirements.txt -e .

# 2. モデル重みの取得（SOURCES.md 参照）
mkdir -p weights
curl -L -o weights/pose_detection.tflite https://storage.googleapis.com/mediapipe-assets/pose_detection.tflite
curl -L -o weights/pose_landmark_heavy.tflite https://storage.googleapis.com/mediapipe-assets/pose_landmark_heavy.tflite
curl -L -o weights/movenet_multipose_lightning_fp16.tflite "https://tfhub.dev/google/lite-model/movenet/multipose/lightning/tflite/float16/1?lite-format=tflite"

# 3. 評価スクリプトの実行（正解20フレームに対する評価）
PYTHONPATH=. spikes/s2_b/.venv/bin/python scripts/evaluate_players.py \
  --backend torchfree \
  --backend-module docs.reports.s2-spike-b.torchfree_backend \
  --video datasets/samples/sample1-near-1080p60.mp4 \
  --annotations datasets/annotations/feet \
  --out results/s2/spike-b-repro \
  --timing 300
```
