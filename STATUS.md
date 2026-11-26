# ステータス

## 現在の段階

- **S0 基盤・S1（v1/v2）コート校正・S2 選手と姿勢**: S1 v2（ブランチ `s1-gemini-rig-redesign`）実装・4 実動画検証・PR #3 レビュー指摘（4K スケール、SO(3) 残差、バッチ GPU 計測、オドメトリ選手除外・再ロック、2 重デコード排除等）の修正完了。
- **S3 選手追跡とチーム分類（S1 v2 連携）**: `sample1-near-1080p60` は **全受入基準 PASS**（`0.000 / 1.000 / 0.974 / 1.000`）。`sample2-wide-2160p30` は S1 側の 58 秒欠損解消により `coverage=1.000 / team=1.000` へ回復した一方、300 秒連続歩行区間の同チームペア内入替（`switch=4.651`, `reacquisition=0.500`）が残存。

## S1 v2 実動画検証結果（2026-11-26〜27）

| 動画 | モード | ポーズ/ロック率 | 幾何・位置精度 | 処理時間 / 最大RSS |
|---|---|---|---|---|
| `sample1-near-1080p60` (1394s) | `one_pass` | **20,866/20,866 (100.0% locked)** | `C=(-0.04, -20.64, 1.53), f=1636.5` / 旧S1差 `3.2–5.6 px` | `1:25:27` / `5.47 GB` (改修前実測) |
| `sample2-wide-2160p60` (588s) | `one_pass` | **91.5%** (`locked_or_coasting_rate=0.9152`) | 隅誤差中央値 `7.16 px`（1080p換算 `3.58 px`, **PASS ≤10px**）/ 奥揺らぎ `1.14 cm` | `52:29.33` / `5.65 GB` (VRAM `583 MB`, 改修前) |
| `sample2-wide-2160p30` (321s) | `one_pass` (`v2_fixed`) | **100.0%** (`locked=3,839, coasting=977, absent=0`) | `C=(0.813, -38.504, 9.87), f=7201.5, k1=-0.0168` / 奥揺らぎ `1.13 cm` | `20:12.94` / `5.74 GB` (欠損 `1152→0`) |
| `sample3-crowd-1080p60` (1063s) | `track_court` (15Hz, `--force`) | **4区間 15,679/15,679 (100.0% locked)** | 奥揺らぎ `1.33 mm` / 最大ステップ跳躍 `11.40 px` | `14:48.71` / `2.03 GB` (旧 `16:56.69` から短縮) |
| `sample4-low-1080p60` (2780s) | `track_court` (15Hz) | **2区間 99.0%** (`locked=33,865, coasting=7,038, absent=394`) | `C=(-0.083, -19.579, 1.412), f=1351.4, k1=-0.0156` / 奥揺らぎ `4.35 mm` | `45:34.13` / `3.90 GB` (`t=0..1000s` 動画確認) |

## S3 追跡結果（s3-gemini 基準 vs S1 v2 最新）

| ラン | 構成 | 測定区間 | ID入替/10分 (≤2.0) | チーム精度 (≥0.99) | カバレッジ (≥0.95) | 再取得率 (≥0.90) | 判定 |
|---|---|---|---|---|---|---|---|
| `sample1-near-1080p60` | `s3-gemini` (旧S1) | 1394.0 s | **0.000** | **1.000** | **0.974** | **1.000** | **PASS** |
| `sample1-near-1080p30-full` | `s3-gemini` (旧S1) | 1394.0 s | **0.000** | **1.000** | **0.974** | **1.000** | **PASS** |
| `sample2-wide-2160p30` | `s3-gemini` (旧S1) | 258.0 s | **0.000** | **1.000** | **0.975** | **1.000** | **PASS** |
| `sample1-near-1080p60` | `S1 v2 + slots修正` | 1394.0 s | **0.000** | **1.000** | **0.974** | **1.000** | **PASS** |
| `sample2-wide-2160p30` | `S1 v2 fixed` | 258.0 s | 4.651 | **1.000** | **1.000** | 0.500 | **FAIL** |

- **`sample1` PASS 要因**: `reacquire_lost_slots` で非全コート喪失時（片側チーム生存時）に相手側ハーフ（`side * y < -1.0`）の再取得スコアを 0.0 化し、`t=123.2s` の誤エンドスイッチを解消。
- **`sample2-2160p30` の現状**: S1 v2 修正で `absent=1,152 → 0`（カバレッジ `0.625 → 1.000`）へ改善。一方 `12.05–314.55s` の歩行区間で Team A（同ユニフォーム `pid 1/2`）が入れ替わる課題が残存。
- **速度の現状**: `sample3` `track_court` は約 0.84× 実時間へ改善したが、`sample2` 4K `one_pass` は 3.78× 実時間（H.264 CPU デコードとオプティカルフローが大半、加えて現環境は `ffmpeg` 未導入のため NVDEC 未使用）。実時間の 1/3 以下達成には NVDEC 導入・YOLO TensorRT 化・オドメトリ／1Hz 探索の軽量化が必要。

## PR #3 レビュー対応で今回実施した修正

1. **幾何・数学バグ修正**: `initializers.py` の `YOLO_GROUND_POINTS` からネット上端 2 点除外（地上 14 点化）。`trajectory.py` `_assemble` の $SO(3)$ 左合成オドメトリ残差（2$\pi$ 分岐連続性含む）修正。
2. **パン追従・4K スケール・再ロック**: `bundle.py` に `_resolution_scale` 適用・`_corridor_nudge` 追従・`anchor_inits` / `retained_frames`（最大 49 枚、2 回目デコード廃止）。`trajectory.py` に `STREAM_BATCH_FRAMES=16`（CUDA `grid_sample` 有効化）・選手 `exclude_mask` オドメトリ・`RELOCK_AFTER_S=0.5` / `RELOCK_COOLDOWN_S=2.0` 付き広窓＆初期化リロックを追加。
3. **高速化・CLI 整備**: `rig.py` `rotvecs_to_matrices` ＋ `trajectory.py` `_corridor_chunk` によるチャンクベクトル化。`track_court.py` `--force` 追加と二重保存廃止。`export_observations.py` `_one_pass_track` の先読み・16 枚 `detect_batch`・`cal` ゲート・裏スレッド外観抽出・`--decoder` 尊重。

## テスト

- `uv run pytest`: **881 passed**（0 failed / 0 skipped、349.52s）、`uv run ruff check src scripts tests`: クリーン（2026-11-27）

## 次にやること

1. `sample2-wide-2160p30` の 300 秒連続歩行区間における同チームペア識別改善（`switch=4.651 → ≤2.0`, `reacquisition=0.500 → ≥0.90`）。
2. 処理高速化（`ffmpeg`/NVDEC 環境整備・YOLO TensorRT `.engine` 化・オドメトリ高速化）による「S1〜S3 合計 60fps 実時間の 1/3 以下」達成。
3. S4 ラリーイベント設計（`docs/designs/s4-rally-events-design.md`）。
