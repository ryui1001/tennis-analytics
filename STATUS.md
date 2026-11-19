# ステータス

## 現在の段階

S1 コート校正。設計完了、実装未着手。

## 完了

- 非公開の GitHub リポジトリ `ryui1001/tennis-analytics`、ブランチ `main`。
- ディレクトリ構成: `src/tennis_analytics/`、`docs/`、`scripts/`、
  `notebooks/`、`tests/`、`datasets/`、`results/`、`weights/`。
- `datasets/samples/` にサンプル動画2本とメタ情報 JSON を保存済み。
  - `sample1-near-1080p60.mp4`、1920×1080、60fps、23分15秒、H.264。
  - `sample2-wide-2160p60.mp4`、3840×2160、60fps、9分55秒、VP9。
- `docs/architecture.md`: 構成図、データの受け渡し、モジュール構成。
- `docs/roadmap.md`: 受入基準つきの段階 S0〜S9。
- `docs/designs/2026-11-19-s1-court-calibration-design.md`。

## 次にやること

1. S1 が必要とするプロジェクト環境とフレーム抽出を用意する。
2. S1 の実装計画を `docs/superpowers/plans/` に書く。
3. S1 をタスクごとにテスト先行で実装する。

## 未決事項

- ネットからサービスラインまでの距離は、公開資料の間で表記が揺れている。
  サービスラインを制約に使う前に、公式ルールブックで確認する。
- 4K の広角サンプルで、校正の前に歪み補正が必要かを判断する。
- 信頼度ごとに必要なインライア線の最小本数は、最初の実測の後に決める。

## 検証データ

| ファイル | 役割 |
|---|---|
| `datasets/samples/sample1-near-1080p60.mp4` | 近めの構図、1080p60 |
| `datasets/samples/sample2-wide-2160p60.mp4` | 遠め・高い位置の構図、2160p60 |
| 30fps 版 | 1枚おきに間引いて作る |

## 既知のリスク

- クレーコートで影が強い場合の白線検出と、コート外にある白い物体。
- 近めの構図のサンプルではコートの一部が画面外に出る可能性があり、
  校正に使えるコートの範囲が制限される。
