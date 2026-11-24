# トラック正解の付け手順書（4人の接地位置・遮蔽・入れ替わり）

この手順書は、S3 の追跡（4人の選手トラックとチーム A/B）を検査するための正解を、
人が目視で記録するための手順を定める。作成品は `datasets/annotations/tracks/` に
**動画1本につき1個の JSON** で置き、受入検査（`scripts/evaluate_tracking.py`）が
`load_track_annotation` 経由で同じ読み込み経路で読む。

足元の接地点を1フレームずつ付ける S2 の正解は `docs/annotation-guide-feet.md`、
コート4隅は `docs/annotation-guide.md` を参照。本手順書の接地位置の定義は
足元正解と同じなので、用語・単位・OpenCV 規約（x 右方向、y 下方向、
左上の画素中心が (0, 0)、小数可）をそのまま使う。

## 何を記録するか

| 欄 | 意味 | 検査での使われ方 |
|---|---|---|
| `samples` | ある時刻の4人ぶんの靴底の接地点（ピクセル） | **主計測**。ID入れ替わり・チーム正答率・カバレッジの正解 |
| `occlusions` | 1人の接地位置が人・前景で視認不能になった区間 | 遮蔽再現率の正解（20件のうち18件以上） |
| `switch_events` | 「入れ替わった疑い」と人が目視した時刻 | 自動数え上げとの**相互チェック専用**（主計測にしない） |

`contact_px` は人がクリックした接地位置そのものとして保存される。検査側が
`calibration_at` でメートルへ変換するので、人がメートル値を書くことはない。

## ラベル 1〜4 の決め方（動画全体で動かさない）

- 最初に**アンカーフレーム**を選ぶ。4人が手前2人・奥2人に揃って分かれて見える
  時刻で、追跡の初期化窓と同じ姿の時刻がよい（`results/s3/final/<語幹>/track_quality.json`
  の `anchor` に tracker が見つけた窓が書いてあるので、そこから時刻を取ってもよい）。
- ラベルは **手前ペアを x 昇順に 1, 2、奥ペアを x 昇順に 3, 4**。この4人は動画全体で
  動かさない。人が追える範囲で「同じ人」に同じラベルを続ける。
- `team` は人が見たウェアの色などから決めた A / B を書く。**動画を通じて同じ対応を
  保つ**こと（label 1 が A なら、その人はどこまでも A）。入れ替わって見え方が変わっても
  人が確信できるまで書き換えない。検査側はファイル全体の多数決で1度に絞る。
- アンカーフレームの時刻と決め事は `--note` に残す。例:
  `--note "アンカー t=152.0 s で 1〜4 を確定（手前 x 昇順 1,2 / 奥 x 昇順 3,4）"`

ラベルを間違えて付けたことに後で気づいた場合は、その時刻のサンプルだけを
同じ `--time` で付け直す（同じ時刻の実行は上書きになる）。ラベルの番号そのものを
動画途中で変えることは、検証が拒否するのでできない。

## 接地位置の定義（足元正解と同じ）

- 正解は**両足の靴底の接地点の中点**。片足しか視認できない場合は、その足の
  靴底の接地点1点を正解とする。
- 靴の輪郭の中心ではなく、コート面に触れている点を指す。影が靴底と繋がって
  見えてよい。
- **推測で点を置かない**。接地位置が人・前景・映像オーバーレイに隠れて判別
  できない人はクリックせず、`visible: false`（座標なし）で記録する。
  隠れている人に点を置くのは、正解が推測になるため禁止。
- 選手がフレーム外で接地位置そのものが画面にない場合も `visible: false` とする。
  （足が他人に隠れているだけの状態と、体ごと画面外の状態は、どちらも「測れない」
  として扱われる。見えている人にのみ点を付ける。）
- 選手同士が重なって2人の靴底が1点にしか見えない場合は、判別できるほうの
  選手だけに点を付け、もう1人は `visible: false` にする。同じ点を2人に付けるのは
  禁止（足元正解と同じ規則）。

## サンプルの打ち方

- 対象は校正確信度 `high` の静止ショットの中。既定は **15秒間隔**で、その上に
  遮蔽区間とエンド交代の前後を足す（遮蔽の開始1〜2 s 前と終了1〜2 s 後、
  交代の発着地は人が「どちらがどちらか」を確信できる時刻）。
- 量は `sample1` 全編で**約100件×4人**（人が1〜2時間/本で付く量）を目安にする。
  間隔を密にする判断は付け始める前に人と相談して決め、付け終わったあとに変えない。
- 1サンプルには必ず4人ぶんを書く。`--points` に4人ぶんのラベルが揃っていない
  書き出しは拒否される。
- `--time` が静止ショット外・非高信頼のとき、CLI は**警告を出してそのまま書く**
  （足元正解と同じ）。検査はそうした時刻を測定区間外として数えにいくので、
  時刻を選び直したければ警告の意味どおりやり直す。

## 遮蔽印（`occlusions`）

- 意味は「**1人の接地位置が人・前景で視認不能になった区間**」。接地位置が
  判別できなくなった瞬間から、再び判別できるようになった瞬間までを秒で書く
  （0.1 s 刻み程度でよい）。
- `kind` は2種の使い分け:
  - `player_overlap` — 他の選手（または重なった2人）に接地位置が隠れた区間。
    追跡が「1人ぶんの観測を2人に分けられない」状態の正解になる。
  - `foreground` — 選手以外に隠れた区間。ネット・正審・カメラマン・ボールキッズ・
    映像オーバーレイなどがここに入る。
- `label` は隠された側の選手。隠れる人が複数いるなら、人ごとに別々の印を書く。
- `--add-occlusion "start,end,label,kind[,メモ]"` で追記する。メモはカンマで
  区切られないので、`正審が前を通った` のように自由に書いてよい。
- 目標は動画あたり20件（判定は「20件中18件以上、`start_t` 直前の ID が
  `end_t` 後2秒以内に戻っているか」）。`sample2` のように窓の都合で20件が
  物理的に載らない動画は、**載るだけ付けて**、判定単位は人と明示的に決める。
- 再出現しなかった（ずっと見失われた）遮蔽も正直に書く。検査はそれを失敗に
  数えるので、「見つからないから書かない」は基準の隠蔽になる。
- `start_t < end_t` でない印、`kind` の誤字、サンプルのどこにも出てこないラベルの
  印は書き出し時点で拒否される。

## 入れ替わり事象（`switch_events`）

- 追跡の出力に選手の位置を重ねて再生し（`scripts/evaluate_tracking.py` が
  `results/s3/final/<語幹>/` に出すオーバーレイ画像を並べてもよい）、
  「この2人が入れ替わった疑いがある」と思った時刻に印を付ける。
- `--add-switch "t;ラベル,ラベル;目視根拠メモ"` で追記する。ラベルは**人が思う
  本来の人物**ではなく、**入れ替わって見える2人のラベル**を書く。
- これは**自動数え上げとの相互チェック専用**で、主計測ではない。モデルの出力を
  見て付けた印を正解にすると、自分の答えを自分の採点に使うことになり循環する。
  独立した裏取りは `samples` の位置正解のほうが担う。食い違いは受入記録に
  原因と並べて書かれる（`metrics.json` の `switch_mark_misses`）。
- 印の付け忘れは基準の合否を左右しないが、付け忘れが多いと自動数え上げの
  妥当性を裏取りできなくなる。目視した範囲については漏らさない。

## 手順

### 1. フレーム PNG を切り出す

`frame_at` は本番と同じ seeking 経路なので、ここで見た位置が検査でもそのまま
再現される（`docs/annotation-guide.md` と同じ手順）。

```
mkdir -p results/s3/pick
uv run python -c "
from pathlib import Path
import cv2
from tennis_analytics.io.video import frame_at
frame = frame_at(Path('datasets/samples/sample1-near-1080p60.mp4'), 152.0)
cv2.imwrite('results/s3/pick/sample1-near-1080p60_t152.0.png', frame)
print('wrote results/s3/pick/sample1-near-1080p60_t152.0.png', frame.shape)
"
```

### 2. 座標を選ぶ（フレーム表示＋クリック）

次のスニペットを `/tmp/pick_tracks.py` として保存し、PNG を引数に実行すると
ウィンドウが開く。ラベル順（1 → 2 → 3 → 4）に**靴底の接地点**をクリックしていく。
隠れている人は `x` キーで「見えない」と記録して次へ進む。

- `u` で1人前に戻る（押し間違いはその場でやり直し）
- `q` または `Esc` で中止

プロジェクトの仮想環境は GUI なしの `opencv-python-headless` なので、この手順だけは
使い捨ての GUI 環境で実行する（プロジェクトの環境には影響しない）。

```
uv run --no-project --with numpy --with opencv-python \
  /tmp/pick_tracks.py --frame results/s3/pick/sample1-near-1080p60_t152.0.png
```

```python
"""Click the four sole contact points, print the CLI --points string."""
import argparse
from pathlib import Path

import cv2

VIEW_WIDTH = 1600.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=Path, required=True, help="frame PNG to annotate")
    parser.add_argument("--labels", default="1,2,3,4", help="labels in click order")
    args = parser.parse_args()

    frame = cv2.imread(str(args.frame))
    if frame is None:
        raise SystemExit(f"cannot read image: {args.frame}")
    height, width = frame.shape[:2]
    scale = min(1.0, VIEW_WIDTH / width)
    view = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1.0 else frame

    state = {"x": 0.0, "y": 0.0, "clicked": False}
    marks: list[tuple[str, tuple[float, float] | None]] = []

    def remember(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["x"] = min(max(float(x) / scale, 0.0), width - 0.1)
            state["y"] = min(max(float(y) / scale, 0.0), height - 0.1)
            state["clicked"] = True

    def show(label: str) -> None:
        canvas = view.copy()
        for name, point in marks:
            if point is None:
                continue
            u, v = int(point[0] * scale), int(point[1] * scale)
            cv2.circle(canvas, (u, v), 8, (0, 0, 255), 2)
            cv2.putText(canvas, name, (u + 10, v), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(TITLE, canvas)

    TITLE = f"{frame.shape[1]}x{frame.shape[0]}  [x=hidden u=undo q=abort]"
    cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(TITLE, remember)

    labels = [part.strip() for part in args.labels.split(",") if part.strip()]
    index = 0
    while index < len(labels):
        show(labels[index])
        state["clicked"] = False
        while True:
            if state["clicked"]:
                marks.append((labels[index], (round(state["x"], 1), round(state["y"], 1))))
                break
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                cv2.destroyAllWindows()
                raise SystemExit("cancelled")
            if key == ord("x"):
                marks.append((labels[index], None))
                break
            if key == ord("u") and marks:
                marks.pop()
                index = max(0, index - 1)
                break
        index += 1

    cv2.destroyAllWindows()
    parts = []
    for name, point in marks:
        text = f"{name}:{'' if point is None else f'{point[0]},{point[1]}'}"
        parts.append(text)
    print('--points "' + "|".join(parts) + '"')


if __name__ == "__main__":
    main()
```

`pick_tracks.py` は使い捨ての手順補助で、リポジトリには置かない。

### 3. 正解ファイルに追記する

前ステップの出力（`--points "..."` の部分）をそのまま貼って実行する。1回につき
1サンプル（＋必要なら遮蔽・入れ替わり印）を追加し、ファイルは**動画1本1個**に
増えていく。

```
# 最初の1回だけ --teams が必須（以降は既存ファイルから引き継がれる）
uv run python scripts/annotate_tracks.py \
  --video datasets/samples/sample1-near-1080p60.mp4 \
  --time 152.0 \
  --points "1:1856.4,716.2|2:1204.8,640.5|3:908.0,301.5|4:" \
  --teams "1=A,2=A,3=B,4=B" \
  --note "アンカー t=152.0 s で 1〜4 を確定（手前 x 昇順 1,2 / 奥 x 昇順 3,4）"

# 2回目以降は --teams なしでよい。同じ --time はそのサンプルの付け直し
uv run python scripts/annotate_tracks.py \
  --video datasets/samples/sample1-near-1080p60.mp4 \
  --time 167.0 \
  --points "1:1790.2,702.0|2:1188.5,655.1|3:921.0,299.8|4:1512.7,610.4"

# 遮蔽印と入れ替わり印（サンプルを打たない実行もある）
uv run python scripts/annotate_tracks.py \
  --video datasets/samples/sample1-near-1080p60.mp4 \
  --add-occlusion "121.3,122.6,2,player_overlap" \
  --add-occlusion "640.1,641.9,4,foreground,正審が前を通った" \
  --add-switch "640.5;1,2;オーバーレイ目視で手前2人のIDが入れ替わった疑い"
```

- 既定の保存先は `datasets/annotations/tracks/<動画語幹>.json`。
- `--points` は `ラベル:x,y` を `|` でつないだ文字列で、`ラベル:` の後ろが空の人は
  `visible: false`（クリックしない）を意味する。
- 同じラベルのチームはファイル内で一致必須。ファイルにないラベルのチームは
  追加できない（ラベルはアンカーフレームで固定だから）。
- CLI は既存ファイルを読み込んでから書くので、印の追記でサンプルが消えることはない。

### 4. 中身を確認する

書き出した JSON を、検査と同じ `load_track_annotation` で読み戻して確認する。
`--points` に書いた位置が実際の靴底に乗っているかは、ここで人がPNGと見比べる。
検証が機械的に見ているのは形（4人ぶん・重複なし・画像内・時刻の並び）だけだ。

```
uv run python -c "
from pathlib import Path
from tennis_analytics.track.annotation import load_track_annotation
ann = load_track_annotation(Path('datasets/annotations/tracks/sample1-near-1080p60.json'))
print(ann.video, ann.image_shape, 'samples', len(ann.samples))
for sample in ann.samples:
    print(round(sample.t_s, 1), [(p.label, p.team, p.contact_px) for p in sample.players])
print('occlusions', [(o.start_s, o.end_s, o.player_label, o.kind) for o in ann.occlusions])
print('switches', [(s.t_s, s.labels) for s in ann.switch_events])
"
```

壊れた内容は**書き出し時点で弾かれる**ので、読み戻しが通れば形式上は検査に
出せる。弾かれたとき既存ファイルは変更されない。

## JSON 形式（参考・人が手で編集しない）

```json
{
  "video": "sample1-near-1080p60.mp4",
  "image_shape": [1080, 1920],
  "note": "アンカー t=152.0 s で 1〜4 を確定（手前 x 昇順 1,2 / 奥 x 昇順 3,4）",
  "samples": [
    {
      "t": 152.0,
      "players": [
        {"label": "1", "team": "A", "contact_px": [1856.4, 716.2], "visible": true},
        {"label": "2", "team": "A", "contact_px": [1204.8, 640.5], "visible": true},
        {"label": "3", "team": "B", "contact_px": [908.0, 301.5], "visible": true},
        {"label": "4", "team": "B", "contact_px": null, "visible": false}
      ]
    }
  ],
  "occlusions": [
    {"start_t": 121.3, "end_t": 122.6, "player_label": "2", "kind": "player_overlap", "note": ""}
  ],
  "switch_events": [
    {"t": 640.5, "labels": ["1", "2"], "evidence": "オーバーレイ目視で手前2人のIDが入れ替わった疑い"}
  ]
}
```

`image_shape` は「クリックが画像内か」を検査できるようにするための欄で、CLI が
`probe` から自動で埋める。人が編集する必要はない。

### 検証される項目

- 1サンプルに4人ぶんの `label`・重複なし・空ラベルなし
- サンプルどうしのラベル集合が一致する（動画全体で同じ4人）
- `team` は `A` / `B` のいずれか
- `visible: true` の人は `contact_px` があり、`image_shape` の中に収まる
- `visible: false` の人は `contact_px` が `null`（クリックしない）
- サンプル時刻は重複なしの昇順・負の値なし
- 遮蔽は `start_t < end_t`・`kind` は `player_overlap` / `foreground`・印のラベルは
  サンプルに現れるもの
- 入れ替わり印はラベルが1件以上・重複なし・既知のラベルのみ
