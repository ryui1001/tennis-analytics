# 連続ショット追跡ガード 実装計画

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**作成日:** 2026-11-23

**Goal:** ショット途切れのない連続走査（continuous shot）で起きる3つの事故を防ぐガードを `track/slots.py` と `track/tracker.py` に入れる: (1) 観測にマッチしなかった予測中スロットの速度を減衰させ、マッチ更新後の速度を人速上限でクリップする。(2) 凍結したマハラノビス・ゲートの外へ自分の半面内で歩いた lost スロットを、同側フォールバックで再取得できるようにし、相手半面のボックスはクロスネット・ガードで拒否する。(3) 高共分散スロットが未マッチのスロットより近いボックスを飲み込む（swallow）割り当てを却下する。

**Architecture:** 既存の `advance_slots → assign_slots → apply_assignment → reacquire_lost_slots` のループに変更を入れない。ガードは apply_assignment の速度処理、reacquire_lost_slots のスコアと状態リセット、tracker の `_scan` に置く割り当て後フィルタとして実装する。閾値はすべてこの計画に明記された定数とし、既存テスト（`tests/track/`）は1件も緩めない。

**Tech Stack:** Python 3.12、numpy、scipy、pytest、ruff（uv）。新規依存なし。

**Spec:** 依頼メッセージ（2026-11-23、人間パートナーによる直接指定）。リーチ可能な design 文書はこの増分には無いため、依頼文が spec そのもの。

## 前提

- 対象コミット: HEAD = `24736e9`（fix(track): pair teams by court side on multi-shot reacquisition and tune rally process noise）。ブランチ `s3-gemini`。
- 既存テストは全件パス、`uv run ruff check src/ tests/ scripts/` クリーン。この状態を壊さない。
- コート寸法: `HALF_WIDTH_M = 5.485`、`HALF_LENGTH_M = 11.885`（`court/geometry.py`）。

## グローバル制約

- 距離はメートル、時間は秒。
- 公開関数に型注釈。ワイルドインポート禁止。
- 既存テストを緩める・消す変更は禁止。新しいガードが既存テストと衝突した場合は、勝手に既存テストを直さず台帳に Ruling を残して人間に報告する。

## Task 1: apply_assignment の速度減衰と速度クランプ

**Files:**
- Modify: `src/tennis_analytics/track/slots.py`
- Test: `tests/track/test_slots.py`

**追加する定数（`slots.py`）:**

```python
MAX_PLAYER_SPEED_M_S = 5.0
_PREDICT_VELOCITY_DAMPING = 0.65
```

- [ ] RED: `tests/track/test_slots.py` に次を書く。
  1. `test_an_unmatched_predicted_slot_has_its_velocity_damped`: 速度 vx=4.0 のスロット0と、ボックスにマッチするスロット1を用意し、スロット0が unmatched で `STATE_PREDICTED` になったとき `mean[2]` が `4.0 * 0.65` になること（位置は動かさないこと）。
  2. `test_a_matched_slots_velocity_is_clamped_to_the_human_speed_limit`: 平均速度 (4.8, 3.6)（|v|=6.0）のスロットがボックスにマッチして更新された後、速度の大きさが `MAX_PLAYER_SPEED_M_S` 以下になり、方向が保たれること（(4.0, 3.0) になること）。
- Expected: 2件とも失敗（減衰もクランプもまだ無い）。
- [ ] GREEN: `apply_assignment` を実装。
  - 非 lost スロットで観測にマッチしなかった場合（`obs is None` または `obs.contact_m is None`）、格納前に予測速度を減衰させる:

    ```python
    mean = slot.state.mean.copy()
    mean[2] *= _PREDICT_VELOCITY_DAMPING
    mean[3] *= _PREDICT_VELOCITY_DAMPING
    damped = KalmanState(mean=mean, covariance=slot.state.covariance)
    updated.append(replace(slot, state=damped, track_state=STATE_PREDICTED))
    ```

  - マッチして `state, _ = update(...)` した直後、速度の大きさを `MAX_PLAYER_SPEED_M_S` にクランプする:

    ```python
    spd = math.hypot(float(state.mean[2]), float(state.mean[3]))
    if spd > MAX_PLAYER_SPEED_M_S:
        mean = state.mean.copy()
        mean[2] *= MAX_PLAYER_SPEED_M_S / spd
        mean[3] *= MAX_PLAYER_SPEED_M_S / spd
        state = KalmanState(mean=mean, covariance=state.covariance)
    ```

- [ ] `uv run pytest tests/track/test_slots.py -q` → 全件パス。既存の unmatched 系テスト（速度0）もパスすること。
- [ ] commit（英語メッセージ）。

## Task 2: 連続再取得スコアと同側フォールバック

**Files:**
- Modify: `src/tennis_analytics/track/slots.py`
- Test: `tests/track/test_slots.py`

**追加する定数・インポート（`slots.py`）:**

```python
from tennis_analytics.court.geometry import HALF_LENGTH_M, HALF_WIDTH_M

_REACQUIRE_RESET_DIST_M = 2.0
_REACQUIRE_RESET_INIT_VAR_M2 = 0.5
```

- [ ] RED: `tests/track/test_slots.py` に次を書く。
  1. `test_a_lost_slot_that_walked_off_its_gate_on_its_own_half_comes_back`: チームAの lost スロット0を (0,-8)（共分散は小さいまま＝凍結ゲート）、生存チームメイト slot1 を (2,-6)、チームBを (-2,6),(2,6) に置き、自分の半面 (0,-3)（スロット0から約5 m でゲート外）のボックスに対して再取得されること。状態はボックス位置にリセット（平均＝ボックス、速度0）。
  2. `test_a_box_on_the_opponents_half_never_returns_a_lost_slot`: 同上でボックスを相手半面 (0,4) に置くと lost のまま。
  3. `test_a_box_inside_a_live_teammates_territory_does_not_resurrect_a_slot`: lost スロット0 (0,-8) から見て生存チームメイト (2,-6) のすぐそば (2.3,-6.2) のボックス（チームメイトのベストボックスとは別にもう1つ良いボックスを mesh に置く）では復活しないこと。
- Expected: 1と3は失敗（`_fit_score` だけだとゲート外で0点）、2は現状も通る可能性がある（通ってよいがガードの意図を固定する）。
- [ ] GREEN: ヘルパー2つと `reacquire_lost_slots` の変更を実装。
  - `_team_side(team: str, slots: Sequence[PlayerSlot]) -> int | None`:
    1. 同チームの生存スロット（`track_state != STATE_LOST`）で `abs(y) > 1.0` のものだけ見て、全部正なら 1、全部負なら -1。
    2. 次に対チームの生存スロットで `abs(y) > 1.0`: 全部正なら -1、全部負なら 1。
    3. 次的同チームの全スロット（lost 含む）で `abs(y) > 1.0`: 全部正なら 1、全部負なら -1。
    4. それ以外 None。
  - `_continuous_reacquire_score(slot, obs, slots) -> float`（`reacquire_lost_slots` で `full_court` でない使い方）:
    - `obs.contact_m is None` → 0.0。
    - `side = _team_side(slot.team, slots)`。`side` が非 None かつ `side * obs.contact_m[1] < -1.0` → 0.0（クロスネット・ガード）。
    - `d_self = hypot(obs.x - slot.mean[0], obs.y - slot.mean[1])`。生存チームメイト other（`other.slot_id != slot.slot_id and other.team == slot.team and other.track_state != STATE_LOST`）に対し `d_other` を同様に求め、`d_self > 1.5 and (d_other < 0.85 or (d_self > 3.5 and d_other * 2.0 < d_self))` → 0.0（生存チームメイトのボックス/テリトリの盗難防止）。
    - `base = _fit_score(slot, obs)`。`base > 0.0` → base。
    - 同側フォールバック（凍結共分散でゲートに弾かれた観測を救う）: `side` が非 None かつ `side * obs.contact_m[1] >= -0.5` かつ `abs(obs.x) <= HALF_WIDTH_M + _IN_PLAY_MARGIN_M` かつ `abs(obs.y) <= HALF_LENGTH_M + 3.0` のとき:

      ```python
      pos_s = 1.0 - min(d_self / 25.0, 0.9)
      team_d = NEUTRAL_APPEARANCE_DISTANCE if slot.last_observation is None else team_appearance_distance(slot.last_observation, obs)
      pair_d = _appearance_distance(slot, obs)
      app_s = 0.5 * (1.0 - min(team_d, 1.0)) + 0.5 * (1.0 - min(pair_d, 1.0))
      return 0.2 * pos_s + 0.4 * app_s
      ```

      それ以外 → 0.0。
  - `reacquire_lost_slots`: スコア生成を `full_court` なら `_full_reacquire_score(slot, obs)`、そうでなければ `_continuous_reacquire_score(slot, obs, slots)` に変更。
  - 再取得時の状態更新を次で置き換える（旧 `_REACQUIRE_RESET_COV_M2 = 10.0` 条件は廃止し、定数も削除）:

    ```python
    d_reacq = math.hypot(obs.contact_m[0] - float(slot.state.mean[0]), obs.contact_m[1] - float(slot.state.mean[1]))
    if float(slot.state.covariance[0, 0]) > 0.1 or d_reacq > _REACQUIRE_RESET_DIST_M:
        state = init_kalman(obs.contact_m[0], obs.contact_m[1], pos_var=_REACQUIRE_RESET_INIT_VAR_M2)
    else:
        state, _ = update(slot.state, obs.contact_m[0], obs.contact_m[1])
    ```

- [ ] `uv run pytest tests/track/test_slots.py -q` → 全件パス（既存の再取得テスト含む）。
- [ ] commit。

## Task 3: tracker の割り当て後スワロウ・フィルタ

**Files:**
- Modify: `src/tennis_analytics/track/tracker.py`
- Test: `tests/track/test_tracker.py`

**追加する定数・インポート（`tracker.py`）:**

```python
from tennis_analytics.track.assoc import AssignmentResult, assign_slots

_TRACKER_MAHALANOBIS_GATE = 5.5
_MAX_ASSIGN_STEP_M = 4.0
_SWALLOW_STEP_M = 2.5
_SWALLOW_MARGIN_M = 0.5
```

- [ ] RED: `tests/track/test_tracker.py` に `_filter_swallowed_matches` の単体テストを書く。
  1. 高共分散スロット0 (0,0) が、未マッチのスロット1 (3.0,0) より遠いボックス (3.2,0) を取った割り当て → 却下され、スロット0は `unmatched_slots`、ボックスは `unmatched_observations` へ移ること。
  2. 未マッチのスロットがいなくても 4.0 m 超のボックス（例: (4.5,0)）は却下されること。
  3. 2.5 m 以内のマッチ（例: d=2.0）は、未マッチのスロットがより近くても保持されること。また d=3.0 で未マッチ他スロットが d=2.8 の場合（2.8+0.5 < 3.0 不成立）も保持されること。
- Expected: 失敗（`_filter_swallowed_matches` がまだ無い）。
- [ ] GREEN: `_filter_swallowed_matches(live, mesh, assignment) -> AssignmentResult` を実装。
  - マッチ `(sid, oidx)` ごとにスロット予測位置と `obs.contact_m` のユークリッド距離 `d_self` を求め、
    - `d_self > _MAX_ASSIGN_STEP_M` → 却下、または
    - `d_self > _SWALLOW_STEP_M` かつ `assignment.unmatched_slots` の生存スロット other で `d_other + _SWALLOW_MARGIN_M < d_self` を満たすものが存在 → 却下。
  - 却下した sid を `unmatched_slots`、oidx を `unmatched_observations` へ移し、`AssignmentResult` の構造（matches は slot 順、unmatched は昇順、costs はそのまま）を保つ。
  - `_scan`: `assign_slots(live, mesh, gate=_TRACKER_MAHALANOBIS_GATE)` の結果を `_filter_swallowed_matches(live, mesh, assignment)` へ通す。
- [ ] `uv run pytest tests/track/test_tracker.py -q` → 全件パス。
- [ ] commit。

## Task 4: 全体検証

- [ ] `uv run pytest -q` → 全件パス。
- [ ] `uv run ruff check src/ tests/ scripts/` → クリーン。
- [ ] 既存テストとの衝突があれば台帳に記録し、人間へ報告（テストを緩めて通すことは禁止）。
