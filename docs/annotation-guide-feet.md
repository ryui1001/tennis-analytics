# 足元の接地点の正解付け手順書

この手順書は、選手ごとの靴底の接地点を人が目視で記録するための手順を定める。
作成品は `datasets/annotations/feet/` に JSON で置き、S2 の受入検査
（`scripts/evaluate_players.py`）が `load_feet_annotation` 経由で読む。
コート4隅の手順は `docs/annotation-guide.md` を参照。

## 接地位置の定義

- 正解は**両足の靴底の接地点の中点**。片足しか視認できない場合は、その足の
  靴底の接地点1点を正解とする。
- 靴の輪郭の中心ではなく、コート面に触れている点を指す。影が靴底と繋がって
  見えてよい（影の誤判定は受入検査で可視化して確認する）。
- ピックは**選手から見て左足 → 右足**の順で2点を打つ。画像の左右ではない。
  足がクロスして選手の左右を判別できない場合は、画像で左側に見える足から
  打ってよい。接地点は2点の中点なので、順番が違っても記録される座標と
  受入結果は変わらない。
- 片方の足しか写っていない場合は、その足の靴底の接地点1点だけを記録する。
  GUI では `ONE FOOT (o)` ボタン、または `o` キーで1点をクリックし Enter で
  確定する（`both_feet_visible=false` として保存される）。
- 選手同士が重なって靴底が隠れた場合も、**推測で点を置かない**。その選手の
  靴底が1つだけでも判別できるなら `ONE FOOT (o)` でその1点を記録する。両足とも判別
  できないなら、そのフレームは正解に使わず `s` で飛ばして別の時刻に差し替える。
- `f`（画面外）は**選手全体がフレーム外にある場合だけ**に使う。足が他人に
  隠れているだけの選手に `f` を付けると、受入の分母から外れて検出率が
  不正に上がるため禁止する。
- 2人の靴底が重なって1つの点に見える場合、同じ点を2人の正解として記録しない。
  片方の選手の足だと判別できる点だけを使い、残る選手は別の時刻で記録する。
- 単位はピクセル。x は右方向、y は下方向、左上の画素中心が (0, 0)
  （OpenCV 規約）。小数可。
- 選手は4人全員を記録する。審判やボールキッパーは記録しない。

## フレームの選び方

次の条件を**すべて**満たすフレームを20枚選ぶ（動画ごとに10枚）。

- 校正の確信度が `high` の静止ショットの中であること。
- 4人全員が頭頂から靴底まで画面内に収まっていること。
- 放送用オーバーレイ（`sample1` の左上スコアボードなど）に選手の体が
  1ピクセルも重ならないこと。
- 影が靴底と繋がっていてもよい。
- 選手同士が重なり、いずれかの選手の靴底を1点も判別できないフレームは使わない
  （片足だけ判別できる場合は `ONE FOOT (o)` で記録してよい。詳細は前節のルール）。

静止ショットは 0.5 秒刻みで走査した結果を使う。対象は次の3区間のみ。

| 動画 | 静止ショット | 候補時刻 |
|---|---|---|
| `sample1-near-1080p60.mp4` | 0.5〜1394.5 s（動画全域） | 150.0〜159.0 s を1秒刻みで10枚 |
| `sample2-wide-2160p60.mp4` | 72.5〜91.0 s | 80.0〜84.0 s を1秒刻みで5枚 |
| `sample2-wide-2160p60.mp4` | 393.5〜400.5 s | 396.0〜400.0 s を1秒刻みで5枚 |

詳細な候補時刻表は `results/s2/frame-candidates.md`（git 管理外）を参照。
10枚ずつを短い窓に固めるのは、30 fps 派生版を作るコストを抑えるため。
候補時刻で4人が全部画面内に収まっていない場合は、同じショット内の別の時刻に
差し替えてよい。差し替えたら候補時刻表も更新する。

## おすすめ: クリックして直接保存する

`scripts/annotate_feet_gui.py` を使うと、フレームのPNG書き出し・座標列のコピペ・
`--points` の貼り付けが不要で、4人分を指定して Enter を押した時点で
`datasets/annotations/feet/` に JSON とプレビュー PNG が保存される。
GUI なしのプロジェクト環境を壊さないため、4隅と同じ使い捨て環境で実行する
（`opencv-python` と、校正の読み込みに必要な `scipy` を追加する）。

```
PYTHONPATH=src uv run --no-project --with numpy --with opencv-python --with scipy \
  python scripts/annotate_feet_gui.py \
  --video datasets/samples/sample2-wide-2160p60.mp4 \
  --times 80,81,82,83,84,396,397,398,399,400
```

```
PYTHONPATH=src uv run --no-project --with numpy --with opencv-python --with scipy \
  python scripts/annotate_feet_gui.py \
  --video datasets/samples/sample1-near-1080p60.mp4 \
  --times 150,151,152,153,154,155,156,157,158,159
```

- 指定した時刻を順番に処理し、1枚保存すると次のフレームへ自動で進む。
  **全体表示のウィンドウは開いたまま**で、中身だけが次のフレームに切り替わる。
- 選手1〜4について、選手から見て左足 → 右足の順にクリックする。足がクロスして
  判別できないときは画像左側の足からでよい（中点なので結果は変わらない）。
  全体表示で大まかにクリックし、開く拡大表示で靴底の接地点を正確にクリックする。
- 画面のボタン: 全体表示に `ONE FOOT (o)` と `OFF SCREEN (f)` と
  `UNDO (u)` と `SKIP (s)`、4人揃った確認画面に `SAVE (Enter)` と
  `UNDO (u)` と `SKIP (s)`、拡大表示に `RETRY (b)` がある。
  キー操作と同じ効果で、マウスだけで最後まで完了できる。
- 片方の足しか写っていないときは、全体表示の `ONE FOOT (o)` ボタンをクリック
  （または `o` キーを押す）。見えている足の接地点1点をクリックして Enter で
  確定する。`both_feet_visible=false` として保存され、その1点が正解の接地点になる。
- 選手全体が画面外にあるときは `OFF SCREEN (f)` ボタン（または `f` キー）。
  近似位置を1点クリックして Enter で確定し、`fully_in_frame=false` として
  保存される（受入の分母から除外される）。足が隠れているだけの場合は使わない。
- 誤ってクリックした点の戻し方:
  - 拡大表示で点を打ち直す: `RETRY (b)` ボタン、または `b` キー。同じ拡大枠で
    やり直せず、全体表示に戻ってその足を最初から指定し直す。
  - 選手のクリックを始める前の全体表示: `UNDO (u)` ボタン、または `u` キーで
    直前の選手をやり直す。
  - 4人分が揃った確認画面: `UNDO (u)` ボタン、または `u` キーで選手4をやり直す。
  - どうしても戻せないときは `SKIP (s)` ボタン、または `s` キーでそのフレームを
    飛ばす（保存は SAVE/Enter 後なので、この時点では JSON は出来ていない）。
    同じ時刻を再実行すれば最初からやり直せる。`q` で全部中断してもよい。
- 4人分が揃った画面で `SAVE (Enter)` ボタン、または Enter を押すと保存。
  `q` で中断するとウィンドウが閉じる。
- `high` の静止ショットに無い時刻や、すでに JSON がある時刻は理由を表示して
  飛ばす（再開に安全）。書き直したいときは `--overwrite` を付ける。

## 予備: 座標列を貼り付ける方式

以下は GUI が使えない場合の予備手順。通常は上記の直接保存方式を使う。

### 1. フレームを PNG に切り出す

本番と同じ `frame_at` 経由で1枚を PNG に出す。時刻ごとに繰り返す。

```
mkdir -p results/s2/guide-check
uv run python scripts/annotate_feet.py \
  --video datasets/samples/sample2-wide-2160p60.mp4 \
  --time 80.0 \
  --write-frame \
  --frame-dir results/s2/guide-check
```

Expected: `exported results/s2/guide-check/sample2-wide-2160p60_t80.0.png
shape=(2160, 3840, 3)` と表示される。

### 2. 座標を選ぶ（フレーム表示＋クリック）

次のスニペットを `/tmp/pick_feet.py` として保存し、PNG を引数に実行する。
選手1から順に、全体画面でおおよその靴底をクリックし、続いて開く拡大画面で
正確な接地点をクリックする。2点目を打つと次の選手に進む。

操作キーは次のとおり。

- 左クリック: 足の位置を指定（選手から見て左足 → 右足の順。クロスして
  判別できない場合は画像左側の足から。中点なので結果は変わらない）
- `o`: 片足のみ。1点クリックして **Enter** で確定（`--one-foot` にラベルを渡す）
- `f`: その選手が画面外。予備方式では1点だけ近似位置をクリックし、
  `--out-of-frame` にラベルを渡す（直接保存方式では自動で処理される）
- `u`: 1人戻る（直前の選手の指定を消してやり直す）
- `q` または `Esc`: 中止

誤って点を打った場合、このスニペットでも1点目・2点目を打った直後に
その点だけを取り消すキーはない。選手の指定を始める前なら `u` で1人戻り、
クリック中なら `q` で中止して最初からやり直す（終了時に座標列は出力されない）。

プロジェクトの仮想環境は GUI なしの `opencv-python-headless` なので、この
手順だけは4隅と同じ使い捨て GUI 環境で実行する（プロジェクト環境には影響しない）。

```
uv run --no-project --with numpy --with opencv-python \
  /tmp/pick_feet.py --frame results/s2/guide-check/sample2-wide-2160p60_t80.0.png
```

```python
"""Click both shoe soles for each of four players, print the annotate_feet CLI.

Throwaway GUI helper for docs/annotation-guide-feet.md (not stored in git).
Run with a throwaway GUI environment:
  uv run --no-project --with numpy --with opencv-python /tmp/pick_feet.py --frame PNG

Keys: two left clicks per player (left sole then right sole); ``o`` = one foot
(click once, press Enter to confirm), ``f`` = player off-screen, ``u`` = redo
the previous player, ``q``/Esc = abort.
"""

import argparse
from pathlib import Path

import cv2

ORDER = ("1", "2", "3", "4")
VIEW_WIDTH = 1600.0
CROP_HALF = 110


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=Path, required=True)
    args = parser.parse_args()
    frame = cv2.imread(str(args.frame))
    if frame is None:
        raise SystemExit(f"cannot read image: {args.frame}")
    height, width = frame.shape[:2]
    scale = min(1.0, VIEW_WIDTH / width)
    view = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame

    players: list[list[tuple[float, float]]] = []
    out_of_frame: list[str] = []
    one_foot: list[str] = []
    click = {"x": 0.0, "y": 0.0, "done": False}

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            click["x"], click["y"], click["done"] = float(x), float(y), True

    def show(title: str, image) -> None:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(title, on_mouse)
        cv2.imshow(title, image)
        cv2.waitKey(30)

    def abort() -> None:
        cv2.destroyAllWindows()
        raise SystemExit("cancelled")

    def check_key(key: int) -> None:
        if key in (27, ord("q")):
            abort()

    def wait_rough() -> tuple[float, float] | None:
        """Wait for a full-view click; control keys return None."""
        click["done"] = False
        while not click["done"]:
            key = cv2.waitKey(30) & 0xFF
            check_key(key)
            if key in (ord("o"), ord("f"), ord("u")):
                return None
        return click["x"] / scale, click["y"] / scale

    def refine(rough: tuple[float, float], title: str) -> tuple[float, float]:
        """Zoom around a rough click and take the exact sole position."""
        x, y = rough
        x0 = int(min(max(x - CROP_HALF, 0), max(width - 2 * CROP_HALF, 0)))
        y0 = int(min(max(y - CROP_HALF, 0), max(height - 2 * CROP_HALF, 0)))
        crop = frame[y0 : y0 + 2 * CROP_HALF, x0 : x0 + 2 * CROP_HALF].copy()
        zoom = f"{title} zoom - click the sole exactly  [q=abort]"
        click["done"] = False
        show(zoom, crop)
        while not click["done"]:
            check_key(cv2.waitKey(30) & 0xFF)
        cv2.destroyWindow(zoom)
        return x0 + click["x"], y0 + click["y"]

    player_index = 0
    while player_index < 4:
        label = ORDER[player_index]
        title = f"player {label} ({player_index + 1}/4) [o=one foot f=off-screen u=back q=abort]"
        canvas = view.copy()
        for previous in players:
            for u, v in previous:
                cv2.drawMarker(canvas, (round(u * scale), round(v * scale)), (0, 0, 255),
                               cv2.MARKER_CROSS, 10, 2)
        show(title, canvas)
        click["done"] = False
        skip_pick = False

        mode = "two"
        while True:
            key = cv2.waitKey(30) & 0xFF
            check_key(key)
            if key == ord("u"):
                cv2.destroyWindow(title)
                click["done"] = False
                if player_index > 0:
                    player_index -= 1
                    previous_label = ORDER[player_index]
                    if previous_label in out_of_frame:
                        out_of_frame.remove(previous_label)
                    if previous_label in one_foot:
                        one_foot.remove(previous_label)
                    players.pop()
                break
            if key == ord("f"):
                out_of_frame.append(label)
                players.append([])
                player_index += 1
                skip_pick = True
                cv2.destroyWindow(title)
                break
            if key == ord("o"):
                mode = "one"
                click["done"] = False
                break
            if click["done"]:
                break

        if skip_pick:
            continue
        if mode == "one":
            first = wait_rough()
            if first is None:
                continue
            soles = [refine(first, title)]
            # Enter confirms the single sole; q aborts, u redoes the player.
            while True:
                key = cv2.waitKey(30) & 0xFF
                check_key(key)
                if key in (13, 10, 32):  # Enter / Space
                    break
            one_foot.append(label)
            players.append(soles)
            cv2.destroyWindow(title)
            player_index += 1
            continue

        if player_index >= len(players) or len(players[player_index]) == 0:
            # Two-sole mode: the click captured above is the left sole.
            if click["done"]:
                left = (click["x"] / scale, click["y"] / scale)
            else:
                left = wait_rough()
                if left is None:
                    continue
            soles = [refine(left, title)]
            right = wait_rough()
            if right is None:
                continue
            soles.append(refine(right, title))
            if len(players) <= player_index:
                players.append(soles)
            else:
                players[player_index] = soles
            cv2.destroyWindow(title)
            player_index += 1

    cv2.destroyAllWindows()
    point_text = "|".join(";".join(f"{u:.1f},{v:.1f}" for u, v in soles) for soles in players)
    pieces = [f"--points \"{point_text}\""]
    if out_of_frame:
        pieces.append("--out-of-frame \"" + ",".join(out_of_frame) + "\"")
    if one_foot:
        pieces.append("--one-foot \"" + ",".join(one_foot) + "\"")
    print(" ".join(pieces))


if __name__ == "__main__":
    main()
```

`pick_feet.py` は使い捨ての手順補助であり、リポジトリには置かない。

### 3. 正解ファイルを書き出す

手順2の出力（`--points "..."` 以降の文字列）をそのまま貼って実行する。

```
uv run python scripts/annotate_feet.py \
  --video datasets/samples/sample2-wide-2160p60.mp4 \
  --time 80.0 \
  --points "x1,y1;x2,y2|x3,y3;x4,y4|..." \
  --out datasets/annotations/feet/sample2-wide-2160p60_t80.0.json \
  --preview results/s2/feet_preview.png
```

- 選手は `|` で、1人の2点は `;` で区切る。順序は選手1〜4。
- 画面外の選手がいる場合は `--out-of-frame "3"` のようにラベルを渡す。
- 片足のみの選手がいる場合は `--one-foot "2"` のようにラベルを渡す。
- 保存先は `datasets/annotations/feet/` 固定。
  ファイル名は `<動画ファイル名の語幹>_t<時刻の秒>.json`。

### 4. 目視確認

`--preview` の画像で、4人分の印が実際の靴底の接地点に乗っていることを確認する。
ずれていたら手順2からやり直す。「正しい接地点を指しているか」を判断するのは
人であり、スクリプトの検証は形式の整合しか見ていない。

### 5. 後続段階から読めることの確認

受入検査と同じ `load_feet_annotation` で読み、値が戻ることを確認する。

```
uv run python -c "
from pathlib import Path
from tennis_analytics.pose.feet_annotation import load_feet_annotation
a = load_feet_annotation(Path('datasets/annotations/feet/sample2-wide-2160p60_t80.0.json'))
print(a.video, a.frame_time_s, [p.contact_px for p in a.players])
"
```

`evaluate_players.py --annotations datasets/annotations/feet/` は、この
ディレクトリの `*.json` を同じ関数でまとめて読む。

## JSON 形式（参考・人が手で編集しない）

```json
{
  "video": "sample2-wide-2160p60.mp4",
  "frame_time_s": 80.0,
  "frame_index": 4800,
  "image_shape": [2160, 3840],
  "shot_start_s": 72.5,
  "shot_end_s": 91.0,
  "players": [
    {
      "label": "1",
      "feet_px": [[x1, y1], [x2, y2]],
      "contact_px": [u, v],
      "fully_in_frame": true,
      "both_feet_visible": true
    }
  ]
}
```

`contact_px` は2点の中点（片足ならその点）から自動計算され、`frame_index` は
`round(frame_time_s × fps)` で求まる。編集はせず、付け直す場合は手順2からやり直す。

## 30 fps 派生版の窓

20枚のうち各動画の10枚は、派生コストを抑えるため短い窓に固める。派生版は
`scripts/make_30fps.py` で同じ時刻帯だけを切り出して作る（時刻は元動画の秒）。

```
uv run python scripts/make_30fps.py \
  --input datasets/samples/sample2-wide-2160p60.mp4 \
  --out results/s2/sample2-wide-2160p60_30fps.mp4 \
  --start-s 80.0 --end-s 85.0
```
