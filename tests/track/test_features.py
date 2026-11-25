"""Tests for the appearance distances that decide team membership and pair identity.

Two questions, two functions: ``team_appearance_distance`` compares the
matching kit (shirt + shorts), ``pairwise_player_distance`` tells the two
players of one pair apart through shoes and physique only.
"""

import pytest

from tennis_analytics.track.features import (
    NEUTRAL_APPEARANCE_DISTANCE,
    hsv_distance,
    intra_pair_distance,
    pairwise_player_distance,
    physique_distance,
    team_appearance_distance,
    upright_stature_m,
)
from tennis_analytics.track.observation import AppearanceSample, TrackObservation

RED_SHIRT = (0.0, 200.0, 200.0)
BLUE_SHIRT = (120.0, 200.0, 200.0)
BLACK_SHORTS = (0.0, 0.0, 40.0)
WHITE_SHOES = (0.0, 0.0, 240.0)
ORANGE_SHOES = (10.0, 220.0, 230.0)


def _observation(
    *,
    shirt: tuple[float, float, float] | None = None,
    short: tuple[float, float, float] | None = None,
    shoe: tuple[float, float, float] | None = None,
    height_m: float | None = None,
    width_m: float | None = None,
) -> TrackObservation:
    """A cached detection carrying only the appearance under test."""
    return TrackObservation(
        t_s=0.0,
        det_index=0,
        shot_start_s=0.0,
        contact_m=None,
        confidence=0.9,
        contact_conf=0.9,
        appearance=AppearanceSample(
            height_m=height_m,
            width_m=width_m,
            shirt_hsv=shirt,
            short_hsv=short,
            shoe_hsv=shoe,
        ),
    )


def test_identical_hsv_bands_score_zero() -> None:
    assert hsv_distance(RED_SHIRT, RED_SHIRT) == pytest.approx(0.0)


def test_fully_opposite_hsv_bands_score_one() -> None:
    # Hue 90 apart is the farthest two OpenCV hues can be on the circle.
    assert hsv_distance((0.0, 0.0, 0.0), (90.0, 255.0, 255.0)) == pytest.approx(1.0)


def test_hue_wraps_around_the_opencv_circle() -> None:
    # 175 and 5 are 10 apart around the circle, not 170 along the line.
    distance = hsv_distance((175.0, 100.0, 100.0), (5.0, 100.0, 100.0))
    assert distance == pytest.approx((10.0 / 90.0) / 3.0)


def test_hsv_distance_is_none_when_either_band_is_missing() -> None:
    assert hsv_distance(None, RED_SHIRT) is None
    assert hsv_distance(RED_SHIRT, None) is None


def test_same_physique_scores_zero() -> None:
    assert physique_distance(1.70, 0.50, 1.70, 0.50) == pytest.approx(0.0)


def test_height_difference_is_normalised_by_its_scale() -> None:
    # 0.2 m on a 0.4 m scale is half way.
    assert physique_distance(1.50, None, 1.70, None) == pytest.approx(0.5)


def test_width_difference_is_normalised_by_its_scale() -> None:
    # 0.125 m on a 0.25 m scale is half way.
    assert physique_distance(None, 0.50, None, 0.625) == pytest.approx(0.5)


def test_physique_difference_saturates_at_one() -> None:
    # 1 m of height difference is 2.5 scales deep and must not exceed 1.0.
    assert physique_distance(1.50, None, 2.50, None) == pytest.approx(1.0)


def test_physique_skips_the_missing_dimension() -> None:
    # Width is measured on one side only, so the height term stands alone.
    assert physique_distance(1.60, None, 1.80, 0.90) == pytest.approx(0.5)


def test_physique_is_none_when_nothing_is_comparable() -> None:
    assert physique_distance(None, None, 1.70, 0.50) is None
    assert physique_distance(1.70, 0.50, None, None) is None


def test_team_distance_ignores_shoes_and_physique() -> None:
    # Soft tennis pairs wear matching kit: shoes and height say nothing about teams.
    player_one = _observation(
        shirt=RED_SHIRT, short=BLACK_SHORTS, shoe=WHITE_SHOES, height_m=1.60
    )
    teammate = _observation(
        shirt=RED_SHIRT, short=BLACK_SHORTS, shoe=ORANGE_SHOES, height_m=1.90
    )
    assert team_appearance_distance(player_one, teammate) == pytest.approx(0.0)


def test_team_distance_averages_shirt_and_short_differences() -> None:
    # Shirts fully opposite (1.0), shorts identical (0.0) → mean 0.5.
    one = _observation(shirt=(0.0, 0.0, 0.0), short=BLACK_SHORTS)
    other = _observation(shirt=(90.0, 255.0, 255.0), short=BLACK_SHORTS)
    assert team_appearance_distance(one, other) == pytest.approx(0.5)


def test_team_distance_renormalises_when_a_band_is_missing() -> None:
    # Shirt missing on one side: the shorts carry the full weight, not half.
    one = _observation(short=(240.0, 100.0, 100.0))
    other = _observation(shirt=RED_SHIRT, short=(240.0, 200.0, 100.0))
    assert team_appearance_distance(one, other) == pytest.approx(100.0 / 255.0 / 3.0)


def test_team_distance_is_neutral_when_nothing_is_comparable() -> None:
    # No kit at all on either side: stay undecided instead of guessing.
    one = _observation(height_m=1.50, width_m=0.40)
    other = _observation(height_m=1.90, width_m=0.60)
    assert team_appearance_distance(one, other) == pytest.approx(NEUTRAL_APPEARANCE_DISTANCE)


def test_pairwise_distance_ignores_the_matching_kit() -> None:
    # Shirt and shorts differ wildly but shoes and physique match: same pair.
    player_one = _observation(
        shirt=RED_SHIRT,
        short=BLACK_SHORTS,
        shoe=WHITE_SHOES,
        height_m=1.60,
        width_m=0.50,
    )
    partner = _observation(
        shirt=BLUE_SHIRT,
        short=(100.0, 255.0, 255.0),
        shoe=WHITE_SHOES,
        height_m=1.60,
        width_m=0.50,
    )
    assert pairwise_player_distance(player_one, partner) == pytest.approx(0.0)


def test_pairwise_distance_separates_players_by_shoes_and_physique() -> None:
    # Shoes fully opposite (1.0), physique half way on height alone (0.25) → 0.625.
    player_one = _observation(
        shirt=RED_SHIRT,
        short=BLACK_SHORTS,
        shoe=(0.0, 0.0, 0.0),
        height_m=1.60,
        width_m=0.50,
    )
    partner = _observation(
        shirt=RED_SHIRT,
        short=BLACK_SHORTS,
        shoe=(90.0, 255.0, 255.0),
        height_m=1.80,
        width_m=0.50,
    )
    assert pairwise_player_distance(player_one, partner) == pytest.approx(0.625)


def test_pairwise_distance_is_neutral_when_nothing_is_comparable() -> None:
    one = _observation(shirt=RED_SHIRT)
    other = _observation(short=BLACK_SHORTS)
    assert pairwise_player_distance(one, other) == pytest.approx(NEUTRAL_APPEARANCE_DISTANCE)


def test_appearance_distances_stay_within_the_unit_interval() -> None:
    one = _observation(
        shirt=(0.0, 0.0, 0.0),
        short=(90.0, 255.0, 255.0),
        shoe=(179.0, 128.0, 128.0),
        height_m=1.90,
        width_m=0.70,
    )
    other = _observation(
        shirt=(179.0, 255.0, 255.0),
        short=(0.0, 0.0, 0.0),
        shoe=(89.0, 0.0, 0.0),
        height_m=1.40,
        width_m=0.40,
    )
    for distance in (
        team_appearance_distance(one, other),
        pairwise_player_distance(one, other),
    ):
        assert 0.0 <= distance <= 1.0


# --------------------------------------------------------------------------
# upright stature and the intra-pair distance
# --------------------------------------------------------------------------


def _sample(
    height_m: float | None = 1.70,
    width_m: float | None = 0.45,
    shoe: tuple[float, float, float] | None = None,
) -> AppearanceSample:
    return AppearanceSample(
        height_m=height_m,
        width_m=width_m,
        shirt_hsv=None,
        short_hsv=None,
        shoe_hsv=shoe,
    )


def _obs_with(appearance: AppearanceSample) -> TrackObservation:
    return TrackObservation(
        t_s=1.0,
        det_index=0,
        shot_start_s=0.0,
        contact_m=(0.0, 0.0),
        confidence=0.9,
        contact_conf=0.9,
        appearance=appearance,
    )


def test_upright_stature_trusts_a_tall_bbox() -> None:
    assert upright_stature_m(_sample(height_m=1.70, width_m=0.45)) == pytest.approx(1.70)


def test_upright_stature_refuses_a_lunging_bbox() -> None:
    assert upright_stature_m(_sample(height_m=1.0, width_m=0.8)) is None


def test_upright_stature_needs_both_dimensions() -> None:
    assert upright_stature_m(_sample(height_m=1.70, width_m=None)) is None
    assert upright_stature_m(_sample(height_m=None, width_m=0.45)) is None


def test_intra_pair_distance_mixes_shoes_and_upright_stature() -> None:
    a = _obs_with(_sample(shoe=(0.0, 100.0, 100.0)))
    same_kit = _obs_with(_sample(height_m=1.75, shoe=(0.0, 100.0, 100.0)))
    other_shoes = _obs_with(_sample(shoe=(90.0, 100.0, 100.0)))

    near = intra_pair_distance(a, same_kit)
    far = intra_pair_distance(a, other_shoes)

    # shoes identical (0) + stature 0.05/0.4 = 0.125 -> mean 0.0625
    assert near == pytest.approx(0.0625)
    assert far > near


def test_intra_pair_distance_drops_a_non_upright_stature() -> None:
    upright = _obs_with(_sample(shoe=(0.0, 100.0, 100.0)))
    lunging = _obs_with(_sample(height_m=1.0, width_m=0.8, shoe=(0.0, 100.0, 100.0)))

    # The lunge must not read as a height difference: shoes alone decide.
    assert intra_pair_distance(upright, lunging) == pytest.approx(0.0)


def test_intra_pair_distance_is_neutral_when_nothing_is_comparable() -> None:
    blank = _obs_with(_sample(height_m=None, width_m=None, shoe=None))

    assert intra_pair_distance(blank, blank) == pytest.approx(
        NEUTRAL_APPEARANCE_DISTANCE
    )
