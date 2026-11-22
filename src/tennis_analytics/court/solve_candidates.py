"""Candidate seeding, template assignment and validity checks of the solver.

A fit is seeded from two image horizontals and two slanted lines, tried
against several template assignments, and each candidate is built in one
vectorized batch: the line correspondences become stacked linear
constraints, their smallest singular vectors are the candidate
homographies, and survivors are scored against every painted marking in
chunks. :mod:`solve` keeps the public face and the refinement; this module
is the search that precedes it and never imports ``solve`` or
``solve_refine``, so the batched kernels can share its thresholds back.
"""

from collections.abc import Sequence
from itertools import combinations, permutations

import numpy as np

from tennis_analytics.court import batched
from tennis_analytics.court.geometry import COURT_CORNERS_M, CourtLine
from tennis_analytics.court.homography import court_to_image, line_from_points
from tennis_analytics.court.lines import InfiniteLine, line_intersection, line_y_intercept

MIN_NEAR_WIDTH_FRACTION = 0.20
MIN_FAR_WIDTH_FRACTION = 0.03
# Perspective must not run backwards: seen from behind a baseline, the near end
# of the court is wider than the far end. The margin is small on purpose. A
# high camera looking down a long way gives a near-orthographic view, where a
# larger margin would reject a court that is merely flat rather than mislabelled.
MIN_NEAR_TO_FAR_RATIO = 1.02
MIN_AREA_FRACTION = 0.02
# Longest lines carry the most trustworthy angles, and bounding the pool keeps
# the candidate search (pairs of pairs of template assignments) fast. At 4K a
# stadium holds more bright slanted edges than a small hall, and a pool that
# drops a true court line to keep a few short ones loses the court outright.
MAX_CANDIDATE_LINES_PER_FAMILY = 12

# Markings held out of the candidate gate's consensus and used to test it.
EVIDENCE_NAMES = ("singles_left", "singles_right", "centre_service")
# A painted rectangle - an outer fence, a sponsor banner - can map the court
# template onto its rails and one interior stroke and score through its
# singles-line evidence, yet have nothing at all where the centre service
# line should run. A candidate must find that central cross on white pixels
# before it competes; a real court's centre line can lose most of its paint
# to occlusion and still clear this floor.
CENTRE_SERVICE_MIN_SUPPORT = 0.25
HORIZONTAL_MARKING_NAMES = ("baseline_near", "service_near", "service_far", "baseline_far")

# Template pairs the two selected image horizontals may be, in image order
# (lower, upper). Fixing the pair to (baseline_near, service_near) shortens
# the court whenever the near service line is hidden or the net is mistaken
# for it, so several assignments compete on evidence instead. Seeding from the
# two service lines is not offered: it fixes no line at the near end, so it
# floats the whole court upward, and on the sample2 frames it was the false
# winner the evidence check had to fight rather than an alternative that ever
# describes the court honestly.
HORIZONTAL_ASSIGNMENTS = (
    ("baseline_near", "service_near"),
    ("baseline_near", "service_far"),
    ("baseline_near", "baseline_far"),
)
# Template pair for the two slanted lines: the doubles side lines. The outer
# most lengthwise lines of a cropped court could in principle be the singles
# lines, but offering that assignment lets a painted rectangle fool the
# evidence check - its two interior strokes land on the singles template and
# the interior evidence gate has nothing left to object to.
VERTICAL_ASSIGNMENTS = (("sideline_left", "sideline_right"),)
# A candidate must reproduce the held-out interior lines, and its score sums
# the support of all nine markings with the horizontals counted once more, so
# a full-length court that matches three or four horizontals always beats a
# shortened court whose far baseline sits on the net or on the far service
# line.
EVIDENCE_MIN_SUPPORT = 0.40
SUPPORTED_LINE_SUPPORT = 0.50

# Scoring projects every marking of every candidate, so the batch is walked
# in chunks to keep the intermediate arrays inside a predictable footprint.
CANDIDATE_CHUNK = 2048


def homography_from_line_pairs(
    pairs: Sequence[tuple[CourtLine, InfiniteLine]],
) -> np.ndarray:
    """Return ``H`` mapping court metres to pixels from line correspondences.

    Each pair contributes ``l' ~ inv(H).T @ l``. With ``M = inv(H)`` this is a
    linear system in the nine entries of ``M``; the smallest singular vector of
    the stacked constraints is the solution.
    """
    if len(pairs) < 4:
        raise ValueError("at least four line correspondences are required")

    rows: list[np.ndarray] = []
    for court_line, image_line in pairs:
        a, b, c = line_from_points(court_line.p0, court_line.p1)
        l0, l1, l2 = image_line.normal[0], image_line.normal[1], image_line.offset

        # q = M.T @ l, expanded over m = [M00, M01, M02, M10, M11, M12, M20, M21, M22].
        q0 = np.array([a, 0.0, 0.0, b, 0.0, 0.0, c, 0.0, 0.0])
        q1 = np.array([0.0, a, 0.0, 0.0, b, 0.0, 0.0, c, 0.0])
        q2 = np.array([0.0, 0.0, a, 0.0, 0.0, b, 0.0, 0.0, c])

        rows.append(l1 * q2 - l2 * q1)
        rows.append(l2 * q0 - l0 * q2)
        rows.append(l0 * q1 - l1 * q0)

    constraints = np.vstack(rows)
    _, singular_values, vh = np.linalg.svd(constraints)
    if singular_values[-2] < 1e-9:
        raise ValueError("line correspondences do not constrain a homography")
    M = vh[-1].reshape(3, 3)
    H = np.linalg.inv(M)
    if np.isclose(H[2, 2], 0.0):
        raise ValueError("degenerate homography")
    return H / H[2, 2]


def _corner_order_is_valid(H: np.ndarray) -> bool:
    """Check that the court is seen from behind a baseline, not from the side.

    Four outer lines leave the court's eight symmetries indistinguishable: any
    bijection of template lines to detected lines fits with zero error. The
    convention pins it down. The near baseline is the lower one in the image,
    the left side line is the left one, and the corner order near-left,
    near-right, far-right, far-left winds the same way as it does in court
    coordinates.
    """
    near_left, near_right, far_right, far_left = court_to_image(H, COURT_CORNERS_M)
    corners = [near_left, near_right, far_right, far_left]
    if not np.all(np.isfinite(corners)):
        return False
    if float(near_left[1] + near_right[1]) <= float(far_left[1] + far_right[1]):
        return False
    if float(near_left[0] + far_left[0]) >= float(near_right[0] + far_right[0]):
        return False
    area = 0.0
    for index, point in enumerate(corners):
        following = corners[(index + 1) % 4]
        area += point[0] * following[1] - following[0] * point[1]
    return area < 0.0


def _is_plausible(H: np.ndarray, image_shape: tuple[int, int]) -> bool:
    """Reject homographies whose court is not a plausible court in this image."""
    height, width = image_shape
    corners = court_to_image(H, COURT_CORNERS_M)
    if not np.all(np.isfinite(corners)):
        return False
    if np.any(corners < -0.5 * max(height, width)) or np.any(corners > 1.5 * max(height, width)):
        return False
    near_width = float(np.linalg.norm(corners[1] - corners[0]))
    far_width = float(np.linalg.norm(corners[2] - corners[3]))
    if near_width < MIN_NEAR_WIDTH_FRACTION * width:
        return False
    if far_width < MIN_FAR_WIDTH_FRACTION * width:
        return False
    if near_width < MIN_NEAR_TO_FAR_RATIO * far_width:
        return False
    x = corners[:, 0]
    y = corners[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return area >= MIN_AREA_FRACTION * width * height


def _sides(near: InfiniteLine, first: InfiniteLine, second: InfiniteLine):
    """Order two side lines as (left, right) where they cross the near baseline."""
    first_hit = line_intersection(near, first)
    second_hit = line_intersection(near, second)
    if first_hit is None or second_hit is None:
        return None
    return (first, second) if first_hit[0] < second_hit[0] else (second, first)


def _build_candidates(
    horizontal: Sequence[InfiniteLine],
    slanted: Sequence[InfiniteLine],
    marking_index: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate seed candidates as index arrays instead of per-candidate work.

    The enumeration order is the same as the original nested loops, so an
    equal score still lets the earlier candidate win.
    """
    descriptors: list[tuple[int, int, int, int]] = []
    names: list[tuple[int, int, int, int]] = []
    coefficients: list[list[np.ndarray]] = []
    for near_i, upper_i in permutations(range(len(horizontal)), 2):
        near, upper = horizontal[near_i], horizontal[upper_i]
        if line_y_intercept(near) <= line_y_intercept(upper):
            continue
        for first_i, other_i in combinations(range(len(slanted)), 2):
            sides = _sides(near, slanted[first_i], slanted[other_i])
            if sides is None:
                continue
            left_i, right_i = (
                (first_i, other_i) if sides[0] is slanted[first_i] else (other_i, first_i)
            )
            for near_name, upper_name in HORIZONTAL_ASSIGNMENTS:
                for left_name, right_name in VERTICAL_ASSIGNMENTS:
                    descriptors.append((near_i, upper_i, left_i, right_i))
                    names.append(
                        (
                            marking_index[near_name],
                            marking_index[upper_name],
                            marking_index[left_name],
                            marking_index[right_name],
                        )
                    )
                    coefficients.append(
                        [
                            np.array([line.normal[0], line.normal[1], line.offset])
                            for line in (near, upper, sides[0], sides[1])
                        ]
                    )
    return (
        np.asarray(descriptors, dtype=int).reshape(-1, 4),
        np.asarray(names, dtype=int).reshape(-1, 4),
        np.asarray(coefficients, dtype=float).reshape(-1, 4, 3),
    )


def _candidate_constraints(name_indices: np.ndarray, coefficients: np.ndarray) -> np.ndarray:
    """Build the stacked line-correspondence constraints for every candidate."""
    q = batched.SEED_CONSTRAINT_Q[name_indices]
    l0 = coefficients[..., 0:1]
    l1 = coefficients[..., 1:2]
    l2 = coefficients[..., 2:3]
    rows = np.concatenate(
        [
            l1 * q[:, :, 2, :] - l2 * q[:, :, 1, :],
            l2 * q[:, :, 0, :] - l0 * q[:, :, 2, :],
            l0 * q[:, :, 1, :] - l1 * q[:, :, 0, :],
        ],
        axis=2,
    )
    return rows.reshape(len(rows), 12, 9)


def _select_best_candidate(
    H_batch: np.ndarray,
    valid: np.ndarray,
    distance: np.ndarray,
    tolerance_px: float,
    marking_index: dict[str, int],
) -> tuple[int | None, int]:
    """Score surviving candidates in chunks, keeping the first best one."""
    interior = np.array([marking_index[name] for name in EVIDENCE_NAMES])
    horizontals = np.array([marking_index[name] for name in HORIZONTAL_MARKING_NAMES])
    centre = marking_index["centre_service"]
    best_index: int | None = None
    best_score = -np.inf
    best_supported = 0
    for start in range(0, len(H_batch), CANDIDATE_CHUNK):
        stop = min(start + CANDIDATE_CHUNK, len(H_batch))
        supports, measured = batched.line_supports(
            H_batch[start:stop], batched.MARKING_SAMPLES_H, distance, tolerance_px
        )
        interior_ok = measured[:, interior]
        interior_count = np.count_nonzero(interior_ok, axis=1)
        interior_sum = np.where(interior_ok, supports[:, interior], 0.0).sum(axis=1)
        interior_mean = np.divide(
            interior_sum,
            interior_count,
            out=np.zeros_like(interior_sum),
            where=interior_count > 0,
        )
        gate = (
            (interior_count > 0)
            & (interior_mean >= EVIDENCE_MIN_SUPPORT)
            & (supports[:, centre] >= CENTRE_SERVICE_MIN_SUPPORT)
        )
        horizontal_supports = supports[:, horizontals]
        supported = np.count_nonzero(horizontal_supports >= SUPPORTED_LINE_SUPPORT, axis=1)
        scores = supports.sum(axis=1) + 0.5 * horizontal_supports.sum(axis=1)
        scores = np.where(valid[start:stop] & gate, scores, -np.inf)
        local = int(np.argmax(scores))
        if scores[local] > best_score:
            best_score = float(scores[local])
            best_index = start + local
            best_supported = int(supported[local])
    return best_index, best_supported
