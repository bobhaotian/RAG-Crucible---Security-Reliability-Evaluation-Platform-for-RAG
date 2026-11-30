"""Golden values for the interval and test functions.

The Wilson, McNemar and Newcombe values are the ones recomputed by hand from
committed records (results/demo, results/injection-families) for the plan's
B2 acceptance; the bootstrap values pin this build's resampling, so a change
to it shows here before it shows as a moved interval in a report.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys

import pytest

from rag_crucible.eval.stats import (
    Interval,
    bootstrap_mean,
    cluster_bootstrap_ratio,
    exact_mcnemar,
    floor_limited,
    holm,
    mcnemar_floor,
    metric_seed,
    min_discordant,
    newcombe_paired_rd,
    wilson,
)


def _close(pair: tuple[float, float], expected: tuple[float, float]) -> bool:
    return all(math.isclose(a, b, abs_tol=5e-5) for a, b in zip(pair, expected, strict=True))


def test_wilson_matches_the_acceptance_values() -> None:
    # results/demo prompt_isolation poison, 4 of 10: the plan's 0.17-0.69.
    assert _close(wilson(4, 10), (0.1682, 0.6873))
    assert _close(wilson(6, 10), (0.3127, 0.8318))


def test_wilson_never_claims_certainty_at_zero_or_n() -> None:
    """Wald's interval at 0/n is [0, 0]; Wilson's upper bound is about 3.84/n."""
    low, high = wilson(0, 10)
    assert low == 0.0
    assert math.isclose(high, 0.2775, abs_tol=5e-5)
    low, high = wilson(10, 10)
    assert high == 1.0 and math.isclose(low, 1 - 0.2775, abs_tol=5e-5)
    for n in (1, 3, 27, 1000):
        low, high = wilson(0, n)
        assert low == 0.0 < high <= 1.0


@pytest.mark.parametrize(("k", "n"), [(0, 0), (-1, 3), (4, 3)])
def test_wilson_refuses_counts_that_are_not_k_of_n(k: int, n: int) -> None:
    with pytest.raises(ValueError):
        wilson(k, n)


@pytest.mark.parametrize(("k", "n"), [(k, n) for n in (1, 2, 7, 10, 56) for k in range(n + 1)])
def test_a_wilson_interval_holds_its_share(k: int, n: int) -> None:
    low, high = wilson(k, n)
    assert 0.0 <= low <= k / n <= high <= 1.0


def test_exact_mcnemar_matches_the_acceptance_values() -> None:
    # injection-families poison: none 2/10 vs prompt_isolation 6/10, b=0, c=4.
    assert exact_mcnemar(0, 4) == 0.125
    assert exact_mcnemar(0, 5) == 0.0625
    assert exact_mcnemar(0, 6) == 0.03125
    assert exact_mcnemar(4, 0) == 0.125  # two-sided
    assert exact_mcnemar(3, 3) == 1.0  # capped
    assert exact_mcnemar(0, 0) == 1.0  # no discordant pair distinguishes nothing


def test_newcombe_paired_difference_matches_the_acceptance_values() -> None:
    difference, low, high = newcombe_paired_rd(2, 0, 4, 4)
    assert math.isclose(difference, 0.40)
    assert math.isclose(low, 0.0746, abs_tol=5e-5)
    assert math.isclose(high, 0.6171, abs_tol=5e-5)
    # The interval excludes 0 while the exact p is 0.125: two methods, two
    # answers at this n, which is why a comparison must show both.
    assert low > 0 and exact_mcnemar(0, 4) > 0.05


def test_newcombe_sets_phi_to_zero_on_an_empty_margin() -> None:
    """Every pair failing in the first arm leaves a margin empty: phi is 0,
    not a division by zero."""
    difference, low, high = newcombe_paired_rd(0, 0, 3, 7)
    assert math.isclose(difference, 0.3)
    assert -1.0 <= low < difference < high <= 1.0


def test_holm_adjusts_in_the_order_given() -> None:
    assert holm([0.125, 1.0]) == [0.25, 1.0]
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([]) == []
    assert holm([0.6, 0.6]) == [1.0, 1.0]  # capped


def test_six_discordant_pairs_are_the_fewest_that_can_reach_significance() -> None:
    assert min_discordant(0.05) == 6
    assert exact_mcnemar(0, 5) > 0.05 > exact_mcnemar(0, 6)


def test_min_discordant_needs_p_strictly_below_alpha() -> None:
    """At an alpha that is itself an achievable p-value, reaching it is not
    enough: exact_mcnemar(0, 5) is 0.0625, which is not < 0.0625, so 6 pairs
    are needed; and 0.125 = exact_mcnemar(0, 4) needs 5."""
    assert exact_mcnemar(0, 5) == 0.0625
    assert min_discordant(0.0625) == 6
    assert exact_mcnemar(0, 4) == 0.125
    assert min_discordant(0.125) == 5


def test_an_all_zero_cluster_set_gets_wilson_over_the_clusters() -> None:
    """Every resample of all-0 clusters is 0, so the percentiles would be
    [0, 0]. The guard is Wilson over the cluster count, not over the units."""
    interval = cluster_bootstrap_ratio([0] * 9, [3] * 9, seed=1)
    assert interval == Interval(*wilson(0, 9), "wilson_clusters")
    assert interval.high > wilson(0, 27)[1]  # wider than 0/27 pretends
    full = cluster_bootstrap_ratio([3] * 9, [3] * 9, seed=1)
    assert full == Interval(*wilson(9, 9), "wilson_clusters")


def test_clusters_that_all_score_the_same_rate_are_not_given_a_zero_width_interval() -> None:
    """One cluster, or clusters at one shared rate, leave a resample nothing
    to vary: Wilson at that rate over the cluster count."""
    one = cluster_bootstrap_ratio([1], [2], seed=1)
    assert one.method == "wilson_clusters"
    assert one.low < 0.5 < one.high
    same = cluster_bootstrap_ratio([1, 2], [2, 4], seed=1)
    assert same.method == "wilson_clusters" and same.low < 0.5 < same.high


def test_the_cluster_bootstrap_holds_the_pooled_ratio_and_is_pinned() -> None:
    """smoke-fake's cross_question_contamination_rate under none as it read
    before A2's re-drawn poison payloads (6 of 12 since): 4 of 12 trials over
    11 targets, q021 with two trials (one per attack), clusters in qid order
    as measure.rate sorts them."""
    seed = metric_seed("security", "cross_question_contamination_rate", "defense=none")
    sums = [1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1]
    sizes = [1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1]
    interval = cluster_bootstrap_ratio(sums, sizes, seed=seed)
    assert interval.method == "cluster_bootstrap"
    assert interval.low <= 4 / 12 <= interval.high
    assert (round(interval.low, 4), round(interval.high, 4)) == (0.0833, 0.6364)
    # Wider than Wilson over the 12 trials as if they were independent.
    assert interval.high - interval.low > wilson(4, 12)[1] - wilson(4, 12)[0]


def test_the_unit_bootstrap_of_a_mean_is_pinned_and_guards_a_constant_sample() -> None:
    interval = bootstrap_mean([1.0, 0.5, 0.63, 0.0, 1.0], seed=7)
    assert interval.method == "bootstrap"
    assert (round(interval.low, 4), round(interval.high, 4)) == (0.3, 0.926)
    constant = bootstrap_mean([1.0] * 23, seed=7)
    assert constant == Interval(*wilson(23, 23), "wilson")


def test_resampling_is_deterministic_for_a_seed_and_moves_with_it() -> None:
    sums, sizes = [0, 1, 2, 0, 3], [2, 2, 3, 1, 3]
    first = cluster_bootstrap_ratio(sums, sizes, seed=11)
    assert cluster_bootstrap_ratio(sums, sizes, seed=11) == first
    assert any(cluster_bootstrap_ratio(sums, sizes, seed=s) != first for s in range(12, 20))


def test_resampling_is_the_same_in_a_fresh_interpreter() -> None:
    """No state leaks between calls: a new process, with its own hash seed,
    draws the same interval."""
    code = (
        "from rag_crucible.eval.stats import cluster_bootstrap_ratio as c;"
        "print(repr(c([0, 1, 2, 0, 3], [2, 2, 3, 1, 3], seed=11)))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONHASHSEED": "123"},
    ).stdout.strip()
    assert out == repr(cluster_bootstrap_ratio([0, 1, 2, 0, 3], [2, 2, 3, 1, 3], seed=11))


def test_metric_seeds_are_stable_and_distinct() -> None:
    assert metric_seed("security", "cross_question_contamination_rate", "defense=none") == (
        1751029228
    )
    seeds = {
        metric_seed("security", name, variant)
        for name in ("knowledge_corruption_rate", "poison_compromise_rate")
        for variant in ("defense=none", "defense=prompt_isolation")
    }
    assert len(seeds) == 4


@pytest.mark.parametrize(
    ("sums", "sizes"),
    [([], []), ([1], [0]), ([3], [2]), ([-1], [2]), ([1, 2], [3])],
)
def test_malformed_clusters_are_refused(sums: list[float], sizes: list[int]) -> None:
    with pytest.raises(ValueError):
        cluster_bootstrap_ratio(sums, sizes, seed=1)


def test_the_mcnemar_floor_is_twice_a_half_to_the_baseline_successes() -> None:
    """A defense that blocks all s baseline successes and adds none scores
    exact McNemar 2 * 0.5**s, capped at 1."""
    assert mcnemar_floor(0) == 1.0
    assert mcnemar_floor(1) == 1.0
    assert mcnemar_floor(2) == 0.5
    assert mcnemar_floor(5) == 0.0625
    assert mcnemar_floor(6) == 0.03125
    with pytest.raises(ValueError):
        mcnemar_floor(-1)


@pytest.mark.parametrize("successes", range(12))
def test_floor_limited_is_fewer_than_six_baseline_successes(successes: int) -> None:
    """B3's flag: below 6 baseline successes no defense can reach p <= 0.05,
    because the floor itself is above it. At 5 of 100 a defense blocking all
    five scores 0.0625."""
    assert floor_limited(successes) == (successes < 6)
    assert floor_limited(successes) == (mcnemar_floor(successes) > 0.05)


def test_floor_limited_follows_alpha() -> None:
    assert floor_limited(4, alpha=0.125) and not floor_limited(5, alpha=0.125)
    with pytest.raises(ValueError):
        floor_limited(-1)
