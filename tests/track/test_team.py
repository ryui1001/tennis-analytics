"""Tests for the one-off team judgement made from the four anchored players.

The split is decided by enumerating the three ways to divide four players
into two pairs and minimising "within-team kit distance − cross-team kit
distance" (design §5.7), where the kit distance is
``team_appearance_distance``: shirt + shorts, nothing else.
"""

import pytest

from tennis_analytics.track.observation import AppearanceSample, TrackObservation
from tennis_analytics.track.team import MIN_TEAM_MARGIN, judge_teams_from_anchor

RED_SHIRT = (0.0, 200.0, 200.0)
BLUE_SHIRT = (120.0, 200.0, 200.0)
BLACK_SHORTS = (0.0, 0.0, 40.0)

# OpenCV keeps hue in 0..180, so hue 0 and hue 120 are 60 apart on the circle:
# (60 / 90) / 3 for the shirt, 0 for the identical shorts, halved as the kit mean.
RED_BLUE_KIT = (60.0 / 90.0) / 3.0 / 2.0


def _players(shirts: list[tuple[float, float, float]]) -> list[TrackObservation]:
    """One observation per player, all in the same black shorts, shirt as given."""
    return [
        TrackObservation(
            t_s=12.0,
            det_index=index,
            shot_start_s=10.0,
            contact_m=(index * 0.5, 3.0),
            confidence=0.9,
            contact_conf=0.9,
            appearance=AppearanceSample(
                height_m=1.70,
                width_m=0.50,
                shirt_hsv=shirt,
                short_hsv=BLACK_SHORTS,
                shoe_hsv=None,
            ),
        )
        for index, shirt in enumerate(shirts)
    ]


def test_two_red_and_two_blue_split_by_colour() -> None:
    judgement = judge_teams_from_anchor(_players([RED_SHIRT, RED_SHIRT, BLUE_SHIRT, BLUE_SHIRT]))

    assert judgement.team_a_indices == (0, 1)
    assert judgement.team_b_indices == (2, 3)
    assert judgement.within_team_dist == pytest.approx(0.0)
    assert judgement.cross_team_dist == pytest.approx(RED_BLUE_KIT)
    assert judgement.confidence == "high"


def test_blue_team_in_odd_slots_still_pairs_the_colours() -> None:
    # Slot 0's group is always team A, so the labels follow the colours, not the order.
    judgement = judge_teams_from_anchor(_players([RED_SHIRT, BLUE_SHIRT, RED_SHIRT, BLUE_SHIRT]))

    assert judgement.team_a_indices == (0, 2)
    assert judgement.team_b_indices == (1, 3)
    assert judgement.confidence == "high"


def test_margin_is_the_gap_to_the_second_best() -> None:
    judgement = judge_teams_from_anchor(_players([RED_SHIRT, RED_SHIRT, BLUE_SHIRT, BLUE_SHIRT]))

    assert judgement.score == pytest.approx(-RED_BLUE_KIT)
    assert judgement.runner_up_score == pytest.approx(RED_BLUE_KIT / 2.0)
    assert judgement.margin == pytest.approx(RED_BLUE_KIT * 1.5)
    assert judgement.margin > MIN_TEAM_MARGIN


def test_four_identical_colours_are_low_confidence() -> None:
    judgement = judge_teams_from_anchor(_players([RED_SHIRT] * 4))

    assert judgement.confidence == "low"
    assert judgement.margin == pytest.approx(0.0)
    assert judgement.margin < MIN_TEAM_MARGIN
    # The judgement itself is still returned: the caller decides what to do with it.
    assert judgement.team_a_indices == (0, 1)
    assert judgement.team_b_indices == (2, 3)


def test_just_a_hue_apart_is_low_confidence() -> None:
    players = _players(
        [
            (0.0, 200.0, 200.0),
            (2.0, 200.0, 200.0),
            (10.0, 200.0, 200.0),
            (12.0, 200.0, 200.0),
        ]
    )

    judgement = judge_teams_from_anchor(players)

    assert judgement.confidence == "low"
    assert 0.0 < judgement.margin < MIN_TEAM_MARGIN


@pytest.mark.parametrize("count", [0, 1, 3, 5])
def test_judgement_needs_exactly_four_observations(count: int) -> None:
    shirts = [RED_SHIRT, BLUE_SHIRT, RED_SHIRT, BLUE_SHIRT, RED_SHIRT][:count]

    with pytest.raises(ValueError, match="four"):
        judge_teams_from_anchor(_players(shirts))
