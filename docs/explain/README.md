# 技術解説ドキュメント（`docs/explain/`）

このフォルダは、**「現在のコードベースにどんな機能があり、裏側でどのような処理が動いているのか」**を、実装の詳細に立ち入らずに全体像から振り返るための解説書です。

設計書（`docs/designs/`）や実装計画（`docs/superpowers/plans/`）が「作る前の仕様」であるのに対し、この `docs/explain/` は**「今実際に動いている仕組み」**を日本語で平易に整理しています。

---

## 目次

| ファイル | 内容 | 主な対象モジュール |
|---|---|---|
| [01-video-and-court.md](01-video-and-court.md) | 動画読み込み、静止ショット分割、コート自動校正、カメラドリフト補正 | `io/`, `video/`, `court/` |
| [02-detect-and-pose.md](02-detect-and-pose.md) | 2段階YOLOによる人物・姿勢推定、足元接地位置、外観特徴、TensorRT/NVDEC高速化 | `detect/`, `pose/`, `export_observations.py` |
| [03-tracking-and-team.md](03-tracking-and-team.md) | 4人追跡、静止人物除外、アンカー探索、前後双方向カルマン/RTS平滑、チーム分類・エンドスイッチ | `track/`, `viz/`, `track_players.py`, `render_2d_court.py` |
| [04-scripts-and-cli.md](04-scripts-and-cli.md) | `scripts/` にある全15本のCLIツールの早見表と実行フロー | `scripts/` |
| [05-branch-reference.md](05-branch-reference.md) | コート・人物・姿勢の条件分岐・定数しきい値・課題候補の完全リファレンス | `court/`, `detect/`, `pose/`, `track/` |

---

## 現在の実装範囲（S0〜S3 完了）

現在、ロードマップ（`docs/roadmap.md`）のうち **S0〜S3** が実装・受入完了しています。

- **S0 基盤**: 時刻（秒）ベースの動画読み込み、30fps間引き動画生成、フレーム書き出し
- **S1 コート校正**: 静止ショットの自動切り出し、白線検出によるコート座標（メートル）への自動変換（ホモグラフィ推定）
- **S2 選手と姿勢**: 高解像度人物検出＋クロップ姿勢推定による足元の接地位置（メートル）算出、カメラ微小揺れ（ドリフト）補正
- **S3 追跡とチーム**: 4選手の連続追跡、チーム（A/B）分類、エンドスイッチ（コートチェンジ）追従、2Dコート俯瞰動画の生成

> **S4 以降（未着手）**: 出力スキーマ確定・ヒートマップ（S4）、ボール軌道（S5）、打球・バウンドイベント（S6）、ポイント勝敗（S7）、サーブ統計（S8）、汎化（S9）はこれから実装予定です。

---

## 動画1本を解析すると裏で何が起きているか（5分まとめ）

現在のメインパイプラインは、大きく **「前処理（動画 → 観測CSV）」** と **「追跡（観測CSV → 選手軌跡CSV）」** の2段階に分かれています。

```mermaid
flowchart TD
    V[試合動画 .mp4] --> S[1. 静止ショット検出<br/>video/shots.py]
    S --> C[2. コート校正 & ドリフト補正<br/>court/calibration.py, video/drift.py]
    V --> D[3. 人物検出 & 姿勢推定<br/>detect/yolo_pose.py]
    C --> P[4. 足元をコート座標へ変換 & 外観特徴抽出<br/>pose/contact.py, detect/appearance.py]
    D --> P
    P --> CSV1[(observations.csv<br/>15Hzに間引かれた観測キャッシュ)]

    CSV1 --> F[5. 非プレイヤー除外 & コート領域フィルタ<br/>track/non_players.py]
    F --> A[6. 合意アンカー探索<br/>2対2が成立する開始点を特定<br/>track/anchor.py]
    A --> T[7. 前後双方向カルマン追跡<br/>再取得・チーム判定・エンドスイッチ検出<br/>track/tracker.py, track/slots.py]
    T --> R[8. DLTノイズモデル & RTS平滑化<br/>track/noise_model.py, track/kalman.py]
    R --> CSV2[(players.csv & track_quality.json<br/>4人分の位置・チーム・状態)]
    CSV2 --> VIZ[9. 2Dコート俯瞰動画の描画<br/>scripts/render_2d_court.py]
```

### 設計上の4つのこだわり

1. **すべての幾何計算は「コート平面上のメートル」で行う**
   カメラ位置や解像度（1080p / 4K）の違いを吸収するため、画像座標（ピクセル）は入口と出口だけにとどめ、追跡や距離判定はすべてネット中心を原点 `(0, 0)` とするメートル座標で行います。
2. **「フレーム数」ではなく「秒」で管理する**
   60fps の動画と 30fps の動画が同じ挙動になるよう、窓幅・タイムアウト・間引き間隔はすべて秒単位です。観測書き出し時はデフォルト `15 Hz` の共通タイムメッシュに揃えます。
3. **追跡器（`track/`）は動画ファイルを一切開かない**
   重い推論（YOLO・動画デコード）を `export_observations.py` に閉じ込め、`observations.csv` だけを `track_players.py` に渡す設計のため、追跡アルゴリズムの検証や再実行が数秒で回ります。
4. **分からないときは「推測でごまかさず」明示的に失敗・欠損にする**
   コート線が読めない低角度映像（`confidence="low"`）や、観客・隣コートの選手で4人が特定できない映像では、無理に初期値を作らずエラーや `lost`（欠損）として報告します。
