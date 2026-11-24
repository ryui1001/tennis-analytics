"""Tests for the consensus anchor that delays tracker initialisation.

The anchor is the first window ``ANCHOR_STABILITY_WINDOW_S`` seconds wide in
which **every** observation mesh shows exactly four players in two-versus-two
formation: two in front (``y < 0``), two behind (``y > 0``), the pair on each
side at least ``ANCHOR_MIN_SEPARATION_Y_M`` apart along y (design §5.4).
Entrances and warmups — missing players or a lopsided 3-to-1 side split —
must never initialise the tracker, and a window is only ever rejected, never
rescued: the first window that holds wins.
"""

from collections.abc import Callable, Sequence

import pytest

from tennis_analytics.track.anchor import (
    ANCHOR_MIN_SEPARATION_Y_M,
    ANCHOR_STABILITY_WINDOW_S,
    AnchorNotFoundError,
    find_anchor,
)
from tennis_analytics.track.observation import AppearanceSample, TrackObservation

RED_SHIRT = (0.0, 200.0, 200.0)
BLUE_SHIRT = (120.0, 200.0, 200.0)
BLACK_SHORTS = (0.0, 0.0, 40.0)

# Synthetic meshes every 0.5 s from 0.0 s to 6.0 s.
TIMES = [0.5 * i for i in range(13)]

Position = Callable[[float], tuple[float, float]]
Player = tuple[Position, tuple[float, float, float]]


def _player(
    t_s: float,
    det_index: int,
    x_m: float,
    y_m: float,
    *,
    shirt_hsv: tuple[float, float, float] = RED_SHIRT,
) -> TrackObservation:
    """One in-court observation at ``(x_m, y_m)`` wearing the given shirt."""
    return TrackObservation(
        t_s=t_s,
        det_index=det_index,
        shot_start_s=0.0,
        contact_m=(x_m, y_m),
        confidence=0.9,
        contact_conf=0.9,
        appearance=AppearanceSample(
            height_m=1.70,
            width_m=0.50,
            shirt_hsv=shirt_hsv,
            short_hsv=BLACK_SHORTS,
            shoe_hsv=None,
        ),
    )


def _still(x_m: float, y_m: float) -> Position:
    def position(_t_s: float) -> tuple[float, float]:
        return x_m, y_m

    return position


def _moving(x_m: float, y_m: float, vx_m_s: float, vy_m_s: float) -> Position:
    def position(t_s: float) -> tuple[float, float]:
        return x_m + vx_m_s * t_s, y_m + vy_m_s * t_s

    return position


def _default_players() -> list[Player]:
    """Near pair (red, y -1.5 / -4.0) and far pair (blue, y 1.5 / 4.0), at rest."""
    return [
        (_still(-1.0, -1.5), RED_SHIRT),
        (_still(1.5, -4.0), RED_SHIRT),
        (_still(-0.5, 1.5), BLUE_SHIRT),
        (_still(2.0, 4.0), BLUE_SHIRT),
    ]


def _mesh_at(players: Sequence[Player], t_s: float) -> list[TrackObservation]:
    return [
        _player(t_s, index, x_m, y_m, shirt_hsv=shirt)
        for index, (position, shirt) in enumerate(players)
        for x_m, y_m in (position(t_s),)
    ]


def _mesh(players: Sequence[Player], times: Sequence[float] = TIMES) -> list[TrackObservation]:
    return [obs for t_s in times for obs in _mesh_at(players, t_s)]


def test_default_window_constants_follow_the_design() -> None:
    assert ANCHOR_STABILITY_WINDOW_S == pytest.approx(1.2)
    assert ANCHOR_MIN_SEPARATION_Y_M == pytest.approx(1.0)


def test_first_window_of_four_stable_meshes_sets_the_start() -> None:
    # 0〜2 s は奥の1人が欠けた3人。4人が揃い始めた2.0 sが最初の安定窓になる。
    players = _default_players()
    observations = [
        obs
        for t_s in TIMES
        for index, obs in enumerate(_mesh_at(players, t_s))
        if not (t_s < 2.0 and index == 3)
    ]

    result = find_anchor(observations)

    assert result.start_t == pytest.approx(2.0)
    assert result.end_t == pytest.approx(2.0 + ANCHOR_STABILITY_WINDOW_S)


def test_a_fifth_observation_in_the_window_rejects_the_window() -> None:
    # 2.5 sだけ審判が圏内に入る → その時刻を含む窓は不採用で、次の窓がアンカー。
    players = _default_players()
    observations = [
        obs
        for t_s in TIMES
        for index, obs in enumerate(_mesh_at(players, t_s))
        if not (t_s < 2.0 and index == 3)
    ]
    observations.append(_player(2.5, 9, 0.5, -2.7, shirt_hsv=(30.0, 200.0, 200.0)))

    result = find_anchor(observations)

    assert result.start_t == pytest.approx(3.0)


def test_pairs_closer_than_one_metre_apart_are_not_an_anchor() -> None:
    # 手前2人は y 差0.8 m・x 差0.5 m: 縦にも横にも詰まっていて 2対2 の窓にならない。
    # （x に開いた並列フォーメーションなら第2パスが通すが、このペアはそれも満たさない。）
    players = [
        (_still(-1.0, -1.5), RED_SHIRT),
        (_still(-0.5, -2.3), RED_SHIRT),
        (_still(-0.5, 1.5), BLUE_SHIRT),
        (_still(2.0, 4.0), BLUE_SHIRT),
    ]

    with pytest.raises(AnchorNotFoundError):
        find_anchor(_mesh(players))


def test_separation_of_exactly_one_metre_is_stable() -> None:
    players = [
        (_still(-1.0, -1.5), RED_SHIRT),
        (_still(1.5, -2.5), RED_SHIRT),
        (_still(-0.5, 1.5), BLUE_SHIRT),
        (_still(2.0, 4.0), BLUE_SHIRT),
    ]

    result = find_anchor(_mesh(players))

    assert result.start_t == pytest.approx(0.0)


def test_ids_follow_x_order_within_their_side() -> None:
    # 入力は逆順でも結果は決定的。窓末端メッシュ(1.0 s)の手前2人を x 昇順で 1, 2、
    # 奥2人を x 昇順で 3, 4。チームは手前 "A"・奥 "B"。静止しているので初速は0。
    result = find_anchor(list(reversed(_mesh(_default_players()))))

    assert result.start_t == pytest.approx(0.0)
    assert [(slot.slot_id, slot.player_id, slot.team) for slot in result.slots] == [
        (0, 1, "A"),
        (1, 2, "A"),
        (2, 3, "B"),
        (3, 4, "B"),
    ]
    assert [slot.initial_observation.t_s for slot in result.slots] == [1.0] * 4
    assert [slot.initial_observation.contact_m for slot in result.slots] == [
        (-1.0, -1.5),
        (1.5, -4.0),
        (-0.5, 1.5),
        (2.0, 4.0),
    ]
    assert result.slots[0].initial_state.mean[:2] == pytest.approx((-1.0, -1.5))
    assert result.slots[0].initial_state.mean[2:] == pytest.approx((0.0, 0.0))
    # ウェア色は手前/奥の組と一致しているので判定も True。
    assert result.team_color_match is True
    assert result.team_judgement.team_a_indices == (0, 1)
    assert result.team_judgement.team_b_indices == (2, 3)


def test_velocity_is_the_window_displacement_over_seconds() -> None:
    # 等速で動く4人: 窓先端から末端の変位 / 経過秒(1.0 s)が初期速度になる。
    players = [
        (_moving(-1.0, -1.5, 0.5, 0.0), RED_SHIRT),
        (_still(1.5, -4.0), RED_SHIRT),
        (_still(-0.5, 1.5), BLUE_SHIRT),
        (_moving(2.0, 4.0, 0.0, 1.0), BLUE_SHIRT),
    ]

    result = find_anchor(_mesh(players))

    assert result.start_t == pytest.approx(0.0)
    velocities = [tuple(slot.initial_state.mean[2:]) for slot in result.slots]
    assert velocities[0] == pytest.approx((0.5, 0.0))
    assert velocities[1] == pytest.approx((0.0, 0.0))
    assert velocities[2] == pytest.approx((0.0, 0.0))
    assert velocities[3] == pytest.approx((0.0, 1.0))
    # 初期位置は窓末端メッシュ(1.0 s)の実測座標。
    assert result.slots[0].initial_state.mean[:2] == pytest.approx((-0.5, -1.5))
    assert result.slots[3].initial_state.mean[:2] == pytest.approx((2.0, 5.0))


def test_mismatched_colours_flag_without_rejecting_the_window() -> None:
    # ウェア色が左右で分かれている(手前左と奥左が同じ赤)と、色の分割は
    # 手前/奥の組と不一致になる。ただし初期化は撤回せずフラグだけ立つ。
    players = [
        (_still(-1.0, -1.5), RED_SHIRT),
        (_still(1.5, -4.0), BLUE_SHIRT),
        (_still(-0.5, 1.5), RED_SHIRT),
        (_still(2.0, 4.0), BLUE_SHIRT),
    ]

    result = find_anchor(_mesh(players))

    assert result.team_color_match is False
    assert result.start_t == pytest.approx(0.0)
    assert result.team_judgement.team_a_indices == (0, 2)
    assert result.team_judgement.team_b_indices == (1, 3)


@pytest.mark.parametrize(
    "never_aligns",
    ["empty", "always-three", "three-to-one"],
)
def test_anchor_not_found_when_the_four_never_line_up(never_aligns: str) -> None:
    if never_aligns == "empty":
        observations: list[TrackObservation] = []
    elif never_aligns == "always-three":
        observations = _mesh(_default_players()[:3])
    else:  # 手前3人・奥1人。4人揃っても2対2でなければ不採用。
        observations = _mesh(
            [
                (_still(-1.0, -1.5), RED_SHIRT),
                (_still(1.5, -4.0), RED_SHIRT),
                (_still(-0.5, -2.7), RED_SHIRT),
                (_still(2.0, 4.0), BLUE_SHIRT),
            ]
        )

    with pytest.raises(AnchorNotFoundError):
        find_anchor(observations)


# --------------------------------------------------------------------------
# the parallel second pass
# --------------------------------------------------------------------------


def _parallel_players() -> list[Player]:
    """Partners standing abreast: the pairs split along x, not along y."""
    return [
        (_still(-2.0, -4.5), RED_SHIRT),
        (_still(2.0, -4.2), RED_SHIRT),
        (_still(-1.5, 4.2), BLUE_SHIRT),
        (_still(1.5, 4.5), BLUE_SHIRT),
    ]


def test_a_parallel_line_up_anchors_when_no_stacked_window_holds() -> None:
    result = find_anchor(_mesh(_parallel_players()))

    assert result.start_t == pytest.approx(0.0)
    # Slot order is unchanged: near pair by ascending x, then far pair.
    assert [(s.slot_id, s.team) for s in result.slots] == [
        (0, "A"),
        (1, "A"),
        (2, "B"),
        (3, "B"),
    ]
    assert result.slots[0].initial_observation.contact_m == pytest.approx((-2.0, -4.5))
    assert result.slots[1].initial_observation.contact_m == pytest.approx((2.0, -4.2))
    assert result.slots[2].initial_observation.contact_m == pytest.approx((-1.5, 4.2))
    assert result.slots[3].initial_observation.contact_m == pytest.approx((1.5, 4.5))


def test_a_stacked_window_still_wins_over_an_earlier_parallel_one() -> None:
    """Pass one runs over the whole video before pass two touches anything."""
    parallel = _mesh(_parallel_players(), [t for t in TIMES if t < 3.0])
    stacked = _mesh(_default_players(), [t for t in TIMES if t >= 3.0])

    result = find_anchor([*parallel, *stacked])

    assert result.start_t == pytest.approx(3.0)


def test_the_parallel_pass_still_demands_two_players_per_side() -> None:
    lopsided = [
        (_still(-2.0, -4.5), RED_SHIRT),
        (_still(2.0, -4.2), RED_SHIRT),
        (_still(0.0, -1.0), RED_SHIRT),
        (_still(1.5, 4.5), BLUE_SHIRT),
    ]

    with pytest.raises(AnchorNotFoundError):
        find_anchor(_mesh(lopsided))


def test_the_parallel_pass_still_demands_separated_partners() -> None:
    huddled = [
        (_still(-0.2, -4.5), RED_SHIRT),
        (_still(0.2, -4.2), RED_SHIRT),
        (_still(-1.5, 4.2), BLUE_SHIRT),
        (_still(1.5, 4.5), BLUE_SHIRT),
    ]

    with pytest.raises(AnchorNotFoundError):
        find_anchor(_mesh(huddled))
