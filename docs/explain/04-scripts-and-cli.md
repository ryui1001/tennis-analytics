# 04. スクリプト早見表と実行フロー（`scripts/`）

`scripts/` フォルダには、現在 **15本** のコマンドラインツールがあります。すべてリポジトリ直下で `uv run python scripts/<ファイル名>` の形式で実行します。

---

## 1. 本番パイプライン（動画から追跡結果を作る）

普段、新しい動画を解析するときに使うメインのスクリプト群です。

| スクリプト | 役割 | 主な入力 | 主な出力 |
|---|---|---|---|
| `export_trt_engines.py` | YOLO の `.pt` 重みを TensorRT `.engine` (FP16) に変換（任意・高速化用） | `weights/yolo11s*.pt` | `weights/yolo11s*.engine` |
| `export_observations.py` | 動画から静止ショット抽出・校正・ドリフト補正・人物/姿勢検出・外観抽出を一括実行 | 動画 `.mp4` | `observations.csv`, `export_report.json` |
| `track_players.py` | `observations.csv` から4人を追跡し、チーム分け・平滑化を実行（動画は開かない） | `observations.csv` | `players.csv`, `track_quality.json` |
| `render_2d_court.py` | `players.csv` から真上2Dコート図（または元動画との比較動画）を描画 | `players.csv`（＋任意で動画） | `.mp4` 動画 |

### 典型的な実行の流れ
1. （初回のみ・GPU高速化したい場合）`export_trt_engines.py` で `.engine` を生成
2. `export_observations.py --video <動画>` で `observations.csv` を書き出し
3. `track_players.py --observations <observations.csv>` で `players.csv` を生成
4. `render_2d_court.py --players <players.csv> --video <動画>` で目視確認用の動画を書き出し

---

## 2. キャッシュ作成・動画加工ユーティリティ

| スクリプト | 役割 | 備考 |
|---|---|---|
| `build_shot_calibration_cache.py` | 動画の全静止ショットに対して、校正キャッシュとドリフトキャッシュだけを事前生成する | アノテーションや評価を素早く回すためのウォームアップ用 |
| `extract_frames.py` | 指定した動画からタイムスタンプ間隔で静止画（PNG）を書き出す | S0 基盤の確認やサンプルフレーム確認用 |
| `make_30fps.py` | 60fps などの動画からフレームを間引いて 30fps 版の動画を作成する | 30fps 耐性の受入テストデータ作成用 |

---

## 3. 正解データ（アノテーション）作成ツール

受入基準の検証用 Ground Truth（`datasets/annotations/`）を手動で作成・追記するためのツールです。

| スクリプト | 対象段階 | 役割 |
|---|---|---|
| `annotate_corners.py` | S1 | 1フレームのコート4隅のピクセル座標を手動で記録する |
| `annotate_feet.py` | S2 | 静止ショット内の1フレームを書き出し、クリックした4選手の足元座標を JSON に保存する |
| `annotate_feet_gui.py` | S2 | GUI（ズームウィンドウ付き）でフレームを送りながら連続して足元座標をクリック保存する |
| `annotate_tracks.py` | S3 | 追跡用の正解ファイル（選手位置サンプル・遮蔽区間・入替イベント）に1件ずつ追記する |

---

## 4. 受入評価スクリプト（ベンチマーク・精度検証）

各段階（S1〜S3）の受入基準を満たしているか自動採点し、`results/` 配下に証跡（`metrics.json` やオーバーレイ画像）を残すツールです。

| スクリプト | 対象段階 | 何を測るか |
|---|---|---|
| `evaluate_calibration.py` | S1 | 自動校正の成功率、再投影誤差、4隅誤差、コート外フレームでの誤成功0件、時間方向ドリフト |
| `evaluate_drift.py` | S2補助 | ショット内ドリフト補正あり／なしでの白線一致度の改善量 |
| `evaluate_players.py` | S2 | 選手検出率、足元接地位置のメートル誤差（中央値・90パーセンタイル）、足首取得率 |
| `evaluate_tracking.py` | S3 | ID入替頻度（/10分）、チーム分類精度、カバレッジ、遮蔽後の再取得率 |
