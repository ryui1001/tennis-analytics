# コート4隅の正解付け手順書

足元の接地点の正解を付ける場合は `docs/annotation-guide-feet.md` を参照。

トラック（4人の接地位置サンプル・遮蔽区間・入れ替わり事象）の正解を付ける場合は
`docs/annotation-guide-tracks.md` を参照。

この手順書は、動画のフレームに映るコートの4つの角のピクセル座標を、
人が目視で正解データとして記録するための手順を定める。作成品は
`datasets/annotations/corners/` に JSON で置き、S1 以降の受入検査
（例: `scripts/evaluate_calibration.py --annotations`）が同じ読み込み経路で読む。

## 4隅の定義

- 対象はダブルスコートの**外周4交点**。ベースライン外縁とサイドライン外縁が
  交わる角を指す（コート寸法 23.77 m × 10.97 m は白線外縁までの寸法なので、
  白線の外側の角を使う）。内側の角や、白線の中心を指さない。
- 指定の順序は **左手前 → 右手前 → 右奥 → 左奥**（時計回り、カメラ側左手前始まり）。
  順序が違うと読み込み時に拒否される。
- 単位はピクセル。x は右方向、y は下方向、左上の画素中心が (0, 0)（OpenCV 規約）。
  小数可（目視で交点中心と判断した位置を 0.5 刻み程度で置いてよい）。

## フレームの選び方

- 4隅すべてが画面に写っており、人・影・ネット帯で交差点が隠れていないこと。
- 大会用サンプルでは `sample2-wide-2160p60.mp4` の t=120 s 前後が使いやすい
  （`sample1-near-1080p60.mp4` は手前2隅が画面外に出るため使えない）。

## 手順

### 1. フレームを PNG に切り出す

対象時刻のフレーム1枚を、本番と同じ seeking 経路（`frame_at`）で PNG に出す。

```
mkdir -p results/s0/pick
uv run python -c "
from pathlib import Path
import cv2
from tennis_analytics.io.video import frame_at
frame = frame_at(Path('datasets/samples/sample2-wide-2160p60.mp4'), 120.0)
cv2.imwrite('results/s0/pick/sample2-wide-2160p60_t120.0.png', frame)
print('wrote results/s0/pick/sample2-wide-2160p60_t120.0.png', frame.shape)
"
```

### 2. 座標を選ぶ（フレーム表示＋クリック）

次のスニペットを `/tmp/pick_corners.py` として保存し、PNG を引数に実行すると
ウィンドウが開く。**1隅ずつ**、まず全体画面でおおよその角をクリックし、続いて
拡大画面が勝手に開くので、白線外縁の交点に合わせて正確にクリックする。
4隅分（左手前 → 右手前 → 右奥 → 左奥の順で）進むと、最後にコマンド用文字列が
ターミナルに出力される。取り消しは次のキーで、いずれも押し間違いをその場で
やり直せる。

- 全体画面: `u` で1つ前の角まで戻る（最初の角では無視）。`q` または `Esc` で中止
- 拡大画面: `b` でこの角だけをざっくり選択からやり直し。`q` または `Esc` で中止

プロジェクトの仮想環境は GUI なしの `opencv-python-headless` なので、この手順だけは
使い捨ての GUI 環境で実行する（プロジェクトの環境には影響しない）。

```
uv run --no-project --with numpy --with opencv-python \
  /tmp/pick_corners.py --frame results/s0/pick/sample2-wide-2160p60_t120.0.png
```

```python
"""Click the four court corners on a frame PNG, print the CLI corner string."""
import argparse
from pathlib import Path

import cv2

ORDER = ("near-left", "near-right", "far-right", "far-left")
VIEW_WIDTH = 1600.0  # 全体表示は横幅この値に縮小してよい
CROP_HALF = 120      # 拡大画面は中心の ±120 px（原寸）


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=Path, required=True, help="frame PNG to annotate")
    args = parser.parse_args()

    frame = cv2.imread(str(args.frame))
    if frame is None:
        raise SystemExit(f"cannot read image: {args.frame}")
    height, width = frame.shape[:2]
    scale = min(1.0, VIEW_WIDTH / width)
    view = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame

    corners: list[list[float]] = []
    state = {"x": 0.0, "y": 0.0, "clicked": False, "back": False}

    def remember(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state["x"], state["y"] = float(x), float(y)
            state["clicked"] = True

    def wait_click(window: str, back_key: int) -> bool:
        """True = clicked, False = back pressed. q/Esc aborts."""
        state["clicked"] = state["back"] = False
        while True:
            if state["clicked"]:
                return True
            if state["back"]:
                return False
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                cv2.destroyAllWindows()
                raise SystemExit("cancelled")
            if key == back_key:
                state["back"] = True

    idx = 0
    while idx < 4:
        # ウィンドウ名は ASCII 限定（Qt が高GUIウィンドウIDに日本語を渡せない）
        label = ORDER[idx]
        title = f"{label} ({idx + 1}/4) rough click  [u=back q=abort]"
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(title, remember)
        canvas = view.copy()
        for i, (cx, cy) in enumerate(corners):
            cv2.circle(canvas, (int(cx * scale), int(cy * scale)), 8, (0, 0, 255), 2)
            cv2.putText(canvas, str(i + 1), (int(cx * scale) + 10, int(cy * scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(title, canvas)
        if not wait_click(title, ord("u")):
            cv2.destroyWindow(title)
            if idx > 0 and corners:
                corners.pop()
                idx -= 1
            continue
        cv2.destroyWindow(title)
        rough_x, rough_y = state["x"] / scale, state["y"] / scale

        x0 = int(min(max(rough_x - CROP_HALF, 0), width - 2 * CROP_HALF))
        y0 = int(min(max(rough_y - CROP_HALF, 0), height - 2 * CROP_HALF))
        crop = frame[y0:y0 + 2 * CROP_HALF, x0:x0 + 2 * CROP_HALF].copy()
        crop_title = f"{label}: click outer corner (zoomed)  [b=redo this q=abort]"
        cv2.namedWindow(crop_title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(crop_title, remember)
        cv2.circle(crop, (int(rough_x - x0), int(rough_y - y0)), 6, (0, 255, 255), 1)
        cv2.imshow(crop_title, crop)
        clicked = wait_click(crop_title, ord("b"))
        cv2.destroyWindow(crop_title)
        if not clicked:
            continue  # b: この角のざっくり選択からやり直し
        corners.append([round(x0 + state["x"], 2), round(y0 + state["y"], 2)])
        idx += 1

    cv2.destroyAllWindows()
    print("--corners \"" + ";".join(f"{x},{y}" for x, y in corners) + "\"")


if __name__ == "__main__":
    main()
```

`pick_corners.py` は使い捨ての手順補助で、リポジトリには置かない。

### 3. 正解ファイルを書き出す

前ステップの出力（`--corners "..."` の部分）をそのまま貼って実行する。

```
uv run python scripts/annotate_corners.py \
  --video datasets/samples/sample2-wide-2160p60.mp4 \
  --time 120.0 \
  --corners "x1,y1;x2,y2;x3,y3;x4,y4" \
  --out datasets/annotations/corners/sample2-wide-2160p60_t120.0.json \
  --preview results/s0/annotation_preview.png
```

- 保存先は `datasets/annotations/corners/` 固定。
- ファイル名は `<動画ファイル名の語幹>_t<時刻の秒>.json`。
- 読み込み時に「4点・凸四角形・順序」の検証が入り、壊れたファイルは書き出し時
  に弾かれる。

### 4. 目視確認

`--preview` に出る画像で、印4つが実際の角（白線外縁の交点）に乗っていることを
確認する。ずれていたら手順2に戻る。ここで「正しい角を指しているか」を判断するのは
人であり、スクリプトの検証は形の整合しか見ていない。

### 5. 後続段階から読めることの確認

受入検査と同じ `load_annotation` で読み、値が戻ることを確認する。

```
uv run python -c "
from pathlib import Path
from tennis_analytics.court.annotation import load_annotation
a = load_annotation(Path('datasets/annotations/corners/sample2-wide-2160p60_t120.0.json'))
print(a.video, a.frame_index, a.corners_px)
"
```

`evaluate_calibration.py --annotations datasets/annotations/corners/` は、この
ディレクトリの `*.json` を同じ関数でまとめて読む。

## JSON 形式（参考・人が手で編集しない）

```json
{
  "video": "sample2-wide-2160p60.mp4",
  "frame_index": 7200,
  "frame_time_s": 120.0,
  "corners_px": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]]
}
```

`frame_index` は `round(frame_time_s × fps)` で自動計算される。編集はせず、
付け直す場合は手順2からやり直す。
