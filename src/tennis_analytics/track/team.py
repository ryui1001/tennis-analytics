"""Decide the two teams once per video from the kit colour of four players.

Soft tennis doubles puts a pair on each side, and ``players.csv`` keeps a
player's team for the whole video, so the judgement is made once, at the
anchor moment, and then pinned to the slots (design §5.7).

Four players split into two teams in exactly three ways. All three are
scored with the kit distance of :mod:`tennis_analytics.track.features`
(shirt + shorts — shoes and physique carry no team signal), and the split
minimising "within-team distance − cross-team distance" wins. When the two
best splits are almost as good as each other the colours cannot separate the
players, which is stated as ``confidence == "low"`` instead of a coin flip.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

from tennis_analytics.track.features import team_appearance_distance
from tennis_analytics.track.observation import TrackObservation

# Every way to split four slots into two pairs, slot 0 always in the first pair.
TEAM_SPLITS: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    ((0, 1), (2, 3)),
    ((0, 2), (1, 3)),
    ((0, 3), (1, 2)),
)

# Below this gap to the runner-up split the colours do not decide the teams.
MIN_TEAM_MARGIN = 0.05

CONFIDENCE_HIGH = "high"
CONFIDENCE_LOW = "low"


@dataclass(frozen=True)
class TeamJudgement:
    """The winning split plus the evidence for how sure it is.

    ``within_team_dist`` and ``cross_team_dist`` are the means over the two
    within-team pairs and the four cross pairs of the winning split, and
    ``score`` is their difference. ``margin`` is ``runner_up_score − score``.
    ``team_a_indices`` is always the team holding slot 0.
    """

    team_a_indices: tuple[int, int]
    team_b_indices: tuple[int, int]
    within_team_dist: float
    cross_team_dist: float
    score: float
    runner_up_score: float
    margin: float
    confidence: str


@dataclass(frozen=True)
class _SplitScore:
    team_a: tuple[int, int]
    team_b: tuple[int, int]
    within_team_dist: float
    cross_team_dist: float

    @property
    def score(self) -> float:
        return self.within_team_dist - self.cross_team_dist


def judge_teams_from_anchor(samples: Sequence[TrackObservation]) -> TeamJudgement:
    """Split four anchored observations into two teams by kit colour.

    Raises:
        ValueError: when ``samples`` does not hold exactly four observations.
            A team judgement from three or five players is a guess about who
            is missing, not a measurement.
    """
    if len(samples) != 4:
        raise ValueError(
            f"team judgement needs exactly four observations, got {len(samples)}"
        )

    pair_dist = {
        (first, second): team_appearance_distance(samples[first], samples[second])
        for first, second in combinations(range(4), 2)
    }
    scored = sorted(
        (_score_split(split, pair_dist) for split in TEAM_SPLITS),
        key=lambda split: (split.score, split.team_a, split.team_b),
    )
    best, runner_up = scored[0], scored[1]
    margin = runner_up.score - best.score
    return TeamJudgement(
        team_a_indices=best.team_a,
        team_b_indices=best.team_b,
        within_team_dist=best.within_team_dist,
        cross_team_dist=best.cross_team_dist,
        score=best.score,
        runner_up_score=runner_up.score,
        margin=margin,
        confidence=CONFIDENCE_LOW if margin < MIN_TEAM_MARGIN else CONFIDENCE_HIGH,
    )


def _score_split(
    split: tuple[tuple[int, int], tuple[int, int]],
    pair_dist: dict[tuple[int, int], float],
) -> _SplitScore:
    """Mean within-team and cross-team kit distance for one of the three splits."""
    team_a, team_b = split
    within = [pair_dist[_pair(*indices)] for indices in (team_a, team_b)]
    cross = [
        pair_dist[_pair(first, second)]
        for first in team_a
        for second in team_b
    ]
    return _SplitScore(
        team_a=team_a,
        team_b=team_b,
        within_team_dist=sum(within) / len(within),
        cross_team_dist=sum(cross) / len(cross),
    )


def _pair(first: int, second: int) -> tuple[int, int]:
    """Key of ``pair_dist``: the two slot indices in ascending order."""
    return (first, second) if first < second else (second, first)
