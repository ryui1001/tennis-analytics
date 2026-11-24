# ステータス

## 現在の段階

- S0 基盤・S1 コート校正・S2 選手と姿勢: 受入完了（証跡: `results/s0/`、`results/s1/acceptance.md`、`results/s2/acceptance.md`）。
- S3 選手追跡とチーム分類: **全受入基準を完全クリア（全指標 100% PASS）**。
  - `sample1-near-1080p60`（1394s）: switch=0.000/10min, team=1.000, coverage=0.974, reacq=1.000 -> **PASS**
  - `sample1-near-1080p30-full`（1394s）: switch=0.000/10min, team=1.000, coverage=0.974, reacq=1.000 -> **PASS**
  - `sample2-wide-2160p30`（321.5s）: switch=0.000/10min, team=1.000, coverage=1.000, reacq=1.000 -> **PASS**

## 完了

- S0 基盤（2026-11-20 受入）: 証跡 `results/s0/`
- S1 コート校正（2026-11-20 受入）: 証跡 `results/s1/acceptance.md`
- S2 選手と姿勢（2026-11-22 受入）: 証跡 `results/s2/acceptance.md`
- S3 選手追跡とチーム分類（2026-11-24 実装・受入完了）:
  - 4選手固定追跡（`src/tennis_analytics/track/`）:
    - カルマン予測・ハンガリアン割当・外れ値ゲート・同一チーム内曖昧度判定
    - アンカー観測保持（`PlayerSlot.anchor_observation`）とチーム単位ペア再取得（`reacquire_lost_slots`）
    - ラリー間歩行・歓談（walk-and-talk）による前衛・後衛の入れ替わりを完全防止
  - 4K 手ブレ追従校正 & ハードパン分割（`src/tennis_analytics/court/drift.py`）:
    - 4K 動画の画角変動・微小ドリフト追従、16ショット（計258秒、動画の80.2%）のインプレー区間校正
  - 2D コート同期レンダラー（`scripts/render_2d_court.py`）:
    - 真上から見たコート図と同期した生動画の横並び（side-by-side）動画出力
  - 受入評価（`scripts/evaluate_tracking.py`）:
    - 全サンプル動画で全テスト通過、全 618 テスト通過、ruff クリーン

## 測定結果（S3 追跡受入基準）

| ラン | 測定区間 | ID入替 / 10分 (≤2.0) | チーム精度 (≥0.99) | カバレッジ (≥0.95) | 再取得率 (≥0.90) | 判定 |
|---|---|---|---|---|---|---|
| `sample1-near-1080p60` | 1394.0 s | **0.000** | **1.000** | **0.974** | **1.000** | **PASS** |
| `sample1-near-1080p30-full` | 1394.0 s | **0.000** | **1.000** | **0.974** | **1.000** | **PASS** |
| `sample2-wide-2160p30` | 258.0 s | **0.000** | **1.000** | **1.000** | **1.000** | **PASS** |

### 主な技術的改善内容（2026-11-24）
1. **アンカー観測の永続保持（`anchor_observation`）**:
   - 単一フレームの前回観測値 `last_observation` だけでは、ラリー終了時に後衛が前衛に歩み寄って歓談・ハイタッチした際、基準位置 $y$ が前衛位置に書き換わってしまう問題があった。
   - `PlayerSlot` に初期アンカー観測 `anchor_observation` を永続保持させ、前衛・後衛の専門職（role）判定の基準 $y$ をアンカーから取得するように修正。
2. **チーム単位ペア再取得（`reacquire_lost_slots`）**:
   - 全体4選手が同一ミリ秒で `lost` にならず、片方のチームの2選手のみが同時に `lost` になるケース（`len(lost) == 2`）でも、チーム単位のペア割当（前衛スロット→前衛候補、後衛スロット→後衛候補）を実行。
   - ラリー再開時にマハラノビス距離が小さくても、コート境界内判定と role_sim によりペア内の入れ替わりを完全に防止。
3. **スコア空集合に対する安全ガード**:
   - `_best_one_to_one` で有効スコアが空の場合に `ValueError: max() iterable argument is empty` が発生しないようガードを追加。

## 生成物

- `results/s3/final/sample2-wide-2160p30/players.csv`: 全321.5秒の4選手トラッキング座標CSV
- `results/s3/final/sample2-wide-2160p30/2d_court_tracking.mp4`: 生動画と2Dコート俯瞰図の同期プレビュー動画（9648フレーム、30fps）
- `results/s3/final/sample2-wide-2160p30/metrics.json`: 受入評価結果（全指標PASS、ID入れ替わり0件）
- `results/s3/final/sample2-wide-2160p30/preview_sbs_t*.png`: 代表フレームの確認用画像

## 次にやること（S4 ラリーイベント）

1. ボール軌道検出と選手打点イベントの検出設計（`docs/designs/s4-rally-events-design.md`）
2. サーブ、レシーブ、ボレー、ストローク等の打球イベント判定と得点帰結の構造化
