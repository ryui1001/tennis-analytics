"""Appearance distances that help attach an observation to a track slot.

Two questions, two functions. :func:`team_appearance_distance` asks whether
two observations could belong to the same team, so it compares the kit a pair
wears together (shirt and shorts). :func:`pairwise_player_distance` asks
whether two observations can be told apart as the two players of one pair, so
it looks at shoes and physique only — shirt and shorts match by design and
carry no signal there.

Every component is optional. A component whose measurement is missing on
either side drops out of the weighted mean and the remaining weights
renormalise. When nothing at all is comparable the answer is the neutral
value: the tracker never trades a guess for a measurement.
"""

from collections.abc import Callable, Mapping

from tennis_analytics.track.observation import AppearanceSample, TrackObservation

NEUTRAL_APPEARANCE_DISTANCE = 0.5

UPRIGHT_MIN_ASPECT = 2.0
"""The smallest height/width bbox ratio that still reads as a standing person.

A lunging or crouching player projects a short, wide box; its ``height_m``
is not their stature, so the measurement drops out instead of scoring the
lunge as a height difference.
"""

# Provisional scales turning a metre difference into a [0, 1] distance;
# revisit them against the acceptance evidence, not against a feeling.
PHYSIQUE_HEIGHT_SCALE_M = 0.4
PHYSIQUE_WIDTH_SCALE_M = 0.25

# Team judgement is made on the kit alone (design §5.7).
TEAM_APPEARANCE_WEIGHTS: Mapping[str, float] = {"shirt": 1.0, "short": 1.0}
# Within-pair identification is made on shoes and physique (design §5.6).
PLAYER_APPEARANCE_WEIGHTS: Mapping[str, float] = {"shoe": 1.0, "physique": 1.0}

# OpenCV 8-bit HSV keeps hue in 0..180, so the farthest two hues can be is 90.
_HUE_CIRCLE = 180.0
_HUE_SPAN = 90.0


def hsv_distance(
    a: tuple[float, float, float] | None,
    b: tuple[float, float, float] | None,
) -> float | None:
    """Mean of the circular hue difference (/90) and the S and V differences (/255).

    ``None`` when either band is missing — "not measured" must not read as
    "completely different".
    """
    if a is None or b is None:
        return None
    hue_delta = abs(a[0] - b[0])
    hue = min(hue_delta, _HUE_CIRCLE - hue_delta) / _HUE_SPAN
    saturation = abs(a[1] - b[1]) / 255.0
    value = abs(a[2] - b[2]) / 255.0
    return (hue + saturation + value) / 3.0


def physique_distance(
    h1: float | None,
    w1: float | None,
    h2: float | None,
    w2: float | None,
) -> float | None:
    """Mean of the height and width differences, each saturated at 1.0.

    ``None`` when no dimension is measured on both sides.
    """
    differences: list[float] = []
    if h1 is not None and h2 is not None:
        differences.append(abs(h1 - h2) / PHYSIQUE_HEIGHT_SCALE_M)
    if w1 is not None and w2 is not None:
        differences.append(abs(w1 - w2) / PHYSIQUE_WIDTH_SCALE_M)
    if not differences:
        return None
    return sum(min(d, 1.0) for d in differences) / len(differences)


_COMPARATORS: Mapping[str, Callable[[AppearanceSample, AppearanceSample], float | None]] = {
    "shirt": lambda a, b: hsv_distance(a.shirt_hsv, b.shirt_hsv),
    "short": lambda a, b: hsv_distance(a.short_hsv, b.short_hsv),
    "shoe": lambda a, b: hsv_distance(a.shoe_hsv, b.shoe_hsv),
    "physique": lambda a, b: physique_distance(a.height_m, a.width_m, b.height_m, b.width_m),
}


def _weighted_distance(
    a: AppearanceSample,
    b: AppearanceSample,
    weights: Mapping[str, float],
) -> float:
    """Weighted mean over the comparable components, or the neutral value."""
    comparable_weight = 0.0
    weighted_sum = 0.0
    for name, weight in weights.items():
        distance = _COMPARATORS[name](a, b)
        if distance is None:
            continue
        weighted_sum += weight * distance
        comparable_weight += weight
    if comparable_weight == 0.0:
        return NEUTRAL_APPEARANCE_DISTANCE
    return weighted_sum / comparable_weight


def team_appearance_distance(obs1: TrackObservation, obs2: TrackObservation) -> float:
    """Kit distance between two observations: shirt and shorts only."""
    return _weighted_distance(obs1.appearance, obs2.appearance, TEAM_APPEARANCE_WEIGHTS)


def pairwise_player_distance(obs1: TrackObservation, obs2: TrackObservation) -> float:
    """Distance between the two players of one pair: shoes and physique only."""
    return _weighted_distance(obs1.appearance, obs2.appearance, PLAYER_APPEARANCE_WEIGHTS)


def upright_stature_m(appearance: AppearanceSample) -> float | None:
    """Standing height, trusted only when the bbox reads as an upright person.

    ``None`` when either dimension is missing or the box is too wide for its
    height - a lunge is not a shorter player.
    """
    if appearance.height_m is None or appearance.width_m is None:
        return None
    if appearance.height_m < UPRIGHT_MIN_ASPECT * appearance.width_m:
        return None
    return appearance.height_m


def intra_pair_distance(obs1: TrackObservation, obs2: TrackObservation) -> float:
    """Distance between the two players of one pair: shoes and upright stature.

    Like :func:`pairwise_player_distance` this ignores shirt and shorts, but
    it refuses a stature read from a non-upright box rather than counting
    the lunge as height difference. The neutral value when nothing compares.
    """
    total = 0.0
    weight = 0.0
    shoe = hsv_distance(obs1.appearance.shoe_hsv, obs2.appearance.shoe_hsv)
    if shoe is not None:
        total += shoe
        weight += 1.0
    stature_a = upright_stature_m(obs1.appearance)
    stature_b = upright_stature_m(obs2.appearance)
    if stature_a is not None and stature_b is not None:
        total += min(abs(stature_a - stature_b) / PHYSIQUE_HEIGHT_SCALE_M, 1.0)
        weight += 1.0
    if weight == 0.0:
        return NEUTRAL_APPEARANCE_DISTANCE
    return total / weight
