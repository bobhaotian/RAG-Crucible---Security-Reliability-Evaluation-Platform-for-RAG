"""Golden values for the interval and test functions.

The Wilson, McNemar and Newcombe values are the ones recomputed by hand from
committed records (results/demo, results/injection-families) for the plan's
B2 acceptance; the bootstrap values pin this build's resampling, so a change
to it shows here before it shows as a moved interval in a report.

Newcombe's paired interval is also held to published values: his own
Table III (Newcombe 1998, Statistics in Medicine 17:2635-2650; methods 8 and
10 on 18 tables), R ratesci 1.1.0's method 10 as statsmodels' tests record it,
PHUSE CAMIS's worked example and the contingencytables package's Cavo 2012
example.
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
    newcombe_phi,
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
    """injection-families poison, (a, b, c, d) = (2, 0, 4, 4): method 8 gives
    the plan's B2 acceptance interval, method 10 a wider one; both exclude 0."""
    difference, low, high = newcombe_paired_rd(2, 0, 4, 4, corrected=False)
    assert math.isclose(difference, 0.40)
    assert math.isclose(low, 0.0746, abs_tol=5e-5)
    assert math.isclose(high, 0.6171, abs_tol=5e-5)
    difference, low10, high10 = newcombe_paired_rd(2, 0, 4, 4, corrected=True)
    assert math.isclose(difference, 0.40)
    assert math.isclose(low10, 0.0110, abs_tol=5e-5)
    assert math.isclose(high10, 0.6532, abs_tol=5e-5)
    # The interval excludes 0 under both while the exact p is 0.125: two
    # methods, two answers at this n, which is why a comparison must show both.
    assert low > 0 and low10 > 0 and exact_mcnemar(0, 4) > 0.05


@pytest.mark.parametrize("corrected", [False, True])
def test_newcombe_sets_phi_to_zero_on_an_empty_margin(corrected: bool) -> None:
    """Every pair failing in the first arm leaves a margin empty: phi is 0,
    not a division by zero."""
    difference, low, high = newcombe_paired_rd(0, 0, 3, 7, corrected=corrected)
    assert math.isclose(difference, 0.3)
    assert -1.0 <= low < difference < high <= 1.0


# Newcombe (1998), Table III: (e, f, g, h) -> method 8's and method 10's
# printed limits for theta = (f - g) / n, the first proportion minus the
# second. e is + +, f + -, g - +, h - -.
TABLE_III: dict[tuple[int, int, int, int], tuple[tuple[float, float], tuple[float, float]]] = {
    (36, 12, 2, 0): ((0.0569, 0.3404), (0.0569, 0.3404)),
    (20, 12, 2, 16): ((0.0618, 0.3242), (0.0562, 0.3292)),
    (18, 12, 2, 18): ((0.0618, 0.3239), (0.0562, 0.3290)),
    (36, 14, 0, 0): ((0.1528, 0.4167), (0.1528, 0.4167)),
    (35, 14, 0, 1): ((0.1573, 0.4149), (0.1461, 0.4175)),
    (18, 14, 0, 18): ((0.1504, 0.3910), (0.1441, 0.3963)),
    (2, 97, 1, 0): ((0.8721, 0.9854), (0.8721, 0.9854)),
    (1, 97, 1, 1): ((0.8737, 0.9850), (0.8736, 0.9850)),
    (0, 29, 1, 0): ((0.6666, 0.9882), (0.6666, 0.9882)),
    (2, 98, 0, 0): ((0.9178, 0.9945), (0.9178, 0.9945)),
    (1, 98, 0, 1): ((0.9174, 0.9916), (0.9171, 0.9916)),
    (0, 30, 0, 0): ((0.8395, 1.0), (0.8395, 1.0)),
    (54, 0, 0, 0): ((-0.0664, 0.0664), (-0.0664, 0.0664)),
    (53, 0, 0, 1): ((-0.0640, 0.0640), (-0.0729, 0.0729)),
    (30, 0, 0, 24): ((-0.0074, 0.0074), (-0.0358, 0.0358)),
    (29, 0, 0, 25): ((-0.0049, 0.0049), (-0.0354, 0.0354)),
    (28, 0, 0, 26): ((-0.0025, 0.0025), (-0.0352, 0.0352)),
    (27, 0, 0, 27): ((0.0, 0.0), (-0.0351, 0.0351)),
}


@pytest.mark.parametrize("corrected", [False, True], ids=["method-8", "method-10"])
@pytest.mark.parametrize("table", list(TABLE_III), ids=str)
def test_newcombe_reproduces_table_iii(table: tuple[int, int, int, int], corrected: bool) -> None:
    """Each of Table III's 72 limits, within half a unit in its fourth place.

    The paper's cells are e (+ +), f (+ -), g (- +) and h (- -), and its
    theta is the first proportion minus the second, (f - g) / n. This
    function's difference is the second minus the first, (c - b) / n, so the
    call is (a, b, c, d) = (e, g, f, h): its b is the paper's g and its c the
    paper's f, which makes (c - b) / n the paper's theta, and ad - bc is
    eh - fg.

    One printed value is not reproduced: method 10's low limit at
    (1, 97, 1, 1), printed 0.8736. There eh - fg = -96 < 0, so the paper's
    rule ("max(eh - fg - n/2, 0) if eh > fg") leaves phi uncorrected and the
    limit is method 8's, 0.873672, which the same table prints as 0.8737 in
    the method 8 column. A correction also applied when eh < fg would give
    0.8814 there and break three other rows, so the entry reads as a slip
    in the table; every implementation read (ratesci, contingencytables,
    epiR, MKinfer, statsmodels) follows the text. The test holds it to
    method 8's value and to within 1e-4 of the printed one."""
    e, f, g, h = table
    _, low, high = newcombe_paired_rd(e, g, f, h, corrected=corrected)
    printed = TABLE_III[table][corrected]
    if corrected and table == (1, 97, 1, 1):
        _, low8, _ = newcombe_paired_rd(e, g, f, h, corrected=False)
        assert low == low8
        assert math.isclose(low, printed[0], abs_tol=1e-4)
        assert math.isclose(high, printed[1], abs_tol=5e-5)
        return
    assert _close((low, high), printed)


# R ratesci 1.1.0, moverpairci(type = "wilson", corc = TRUE), alpha 0.05: the
# values statsmodels' tests pin for its paired "newcomb" method
# (statsmodels/stats/tests/test_proportion.py, _PAIRED_NEWCOMB[0.05], on its
# main branch). Cells (n11, n12, n21, n22) -> (low, high) for p1 - p2.
RATESCI_METHOD_10: dict[tuple[int, int, int, int], tuple[float, float]] = {
    (10, 5, 2, 20): (-0.0643926051, 0.2211160179),
    (3, 12, 7, 3): (-0.1336023844, 0.4874632352),
    (10, 0, 0, 20): (-0.0722182713, 0.0722182713),
    (0, 5, 3, 0): (-0.3885152108, 0.7263114284),
    (0, 0, 4, 6): (-0.6873262303, -0.0383858209),
    (5, 3, 0, 2): (-0.0529530013, 0.5665478379),
    (1, 1, 1, 1): (-0.4949196078, 0.4949196078),
    (100, 20, 30, 850): (-0.0243592378, 0.0041365528),
    (2, 0, 0, 0): (-0.6576197725, 0.6576197725),
    (0, 3, 0, 0): (0.2059232825, 1.0),
}


@pytest.mark.parametrize("table", list(RATESCI_METHOD_10), ids=str)
def test_method_10_matches_ratesci(table: tuple[int, int, int, int]) -> None:
    """p1 - p2 with n12 counted in the first proportion only, so the call
    is (n11, n21, n12, n22): this function's second minus first is then
    ratesci's first minus second. To 1e-9."""
    n11, n12, n21, n22 = table
    _, low, high = newcombe_paired_rd(n11, n21, n12, n22, corrected=True)
    expected = RATESCI_METHOD_10[table]
    assert math.isclose(low, expected[0], abs_tol=1e-9)
    assert math.isclose(high, expected[1], abs_tol=1e-9)


def test_method_10_matches_the_camis_and_contingencytables_examples() -> None:
    """PHUSE CAMIS, "CI for paired proportions": (r, s, t, u) = (20, 15, 6,
    5) gives 0.002602 to 0.369943 with Newcombe's adjustment. The difference
    there is (s - t) / n, so the call is (r, t, s, u). ad - bc = 10 is at most
    n / 2 = 23, so this covers only the branch where the correction sets phi
    to 0; the branch above n / 2 is covered by Cavo below and by four of the
    ratesci tables.

    contingencytables (Fagerland, Lydersen and Laake's code), its
    Newcombe_square_and_add_CI_paired_2x2 on cavo_2012 (rbind(c(59, 6),
    c(16, 80)) in R/datasets.R): -0.1186 to -0.0046, (n12 - n21) / n
    negated, so the call is (59, 16, 6, 80). Its test of matrix(c(1, 0, 0, 1),
    2) gives -0.5734 to 0.5734."""
    _, low, high = newcombe_paired_rd(20, 6, 15, 5, corrected=True)
    assert (round(low, 6), round(high, 6)) == (0.002602, 0.369943)
    _, low, high = newcombe_paired_rd(59, 16, 6, 80, corrected=True)
    assert (round(low, 4), round(high, 4)) == (-0.1186, -0.0046)
    _, low, high = newcombe_paired_rd(1, 0, 0, 1, corrected=True)
    assert (round(low, 4), round(high, 4)) == (-0.5734, 0.5734)


def test_newcombe_phi_cases() -> None:
    """Each branch of the correction, x = ad - bc against n / 2."""
    # An empty margin: 0 both ways, no division by zero.
    assert newcombe_phi(0, 0, 3, 7, corrected=True) == 0.0
    assert newcombe_phi(0, 0, 3, 7, corrected=False) == 0.0
    # x = n / 2 exactly: corrected to 0; plainly 3 / 9.
    assert newcombe_phi(2, 1, 1, 2, corrected=True) == 0.0
    assert math.isclose(newcombe_phi(2, 1, 1, 2, corrected=False), 1 / 3)
    # 0 < x < n / 2: corrected to 0.
    assert newcombe_phi(1, 0, 98, 1, corrected=True) == 0.0
    assert newcombe_phi(1, 0, 98, 1, corrected=False) > 0
    # n odd: x = 5 > 3.5, numerator 1.5.
    margins = (3 + 1) * (1 + 2) * (3 + 1) * (1 + 2)
    assert newcombe_phi(3, 1, 1, 2, corrected=True) == 1.5 / math.sqrt(margins)
    # x < 0: unchanged.
    assert newcombe_phi(1, 1, 97, 1, corrected=True) == newcombe_phi(1, 1, 97, 1, corrected=False)
    assert newcombe_phi(1, 1, 97, 1, corrected=True) < 0
    # x > n / 2: L6 seed 7's corruption table, 858 - 90 - 50.
    margins = (13 + 6) * (15 + 66) * (13 + 15) * (6 + 66)
    assert newcombe_phi(13, 6, 15, 66, corrected=True) == (858 - 90 - 50) / math.sqrt(margins)
    assert newcombe_phi(13, 6, 15, 66, corrected=False) == 768 / math.sqrt(margins)


def _tables(most: int) -> list[tuple[int, int, int, int]]:
    """Every 2x2 table of 1 to ``most`` pairs."""
    return [
        (a, b, c, n - a - b - c)
        for n in range(1, most + 1)
        for a in range(n + 1)
        for b in range(n + 1 - a)
        for c in range(n + 1 - a - b)
    ]


def _schema_14_interval(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """newcombe_paired_rd's body as result schemas 13 and 14 computed it."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    margins = (a + b) * (c + d) * (a + c) * (b + d)
    phi = 0.0 if margins == 0 else (a * d - b * c) / math.sqrt(margins)
    difference = p2 - p1
    below = math.sqrt(max((p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2, 0.0))
    above = math.sqrt(max((u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2, 0.0))
    return difference, max(-1.0, difference - below), min(1.0, difference + above)


def test_uncorrected_is_the_expression_schemas_13_and_14_computed() -> None:
    """Bit for bit, on every table of up to 20 pairs: the receipts written
    at those schemas are re-made with corrected=False and compared exactly."""
    for table in _tables(20):
        assert newcombe_paired_rd(*table, corrected=False) == _schema_14_interval(*table), table


def test_method_10_holds_method_8() -> None:
    """On every table of up to 20 pairs (10,625), method 10's limits hold
    method 8's, and equal them where ad <= bc: the correction only lowers a
    positive phi, and each half-width falls as phi rises."""
    tables = _tables(20)
    assert len(tables) == 10_625
    for a, b, c, d in tables:
        _, low8, high8 = newcombe_paired_rd(a, b, c, d, corrected=False)
        _, low10, high10 = newcombe_paired_rd(a, b, c, d, corrected=True)
        assert low10 <= low8 and high10 >= high8, (a, b, c, d)
        if a * d <= b * c:
            assert (low10, high10) == (low8, high8), (a, b, c, d)


def test_method_8_gives_a_zero_width_interval_method_10_never_does() -> None:
    """Newcombe's section 6(c): methods 8 and 9, not 10, give a zero-width
    interval at 0 when no pair differs and a = d. In floating point method 8
    is exactly [0, 0] at (27, 0, 0, 27) but within 3e-9 of it elsewhere
    ((10, 0, 0, 10) is about +-2.6e-9), so only that table is held to it.
    No pair differing is not enough: where a and d differ, method 8 is wide."""
    assert newcombe_paired_rd(27, 0, 0, 27, corrected=False) == (0.0, 0.0, 0.0)
    _, low, high = newcombe_paired_rd(3, 0, 0, 1, corrected=False)
    assert (round(low, 4), round(high, 4)) == (-0.2449, 0.2449)
    _, low, high = newcombe_paired_rd(27, 0, 0, 27, corrected=True)
    assert (round(low, 4), round(high, 4)) == (-0.0351, 0.0351)
    for table in _tables(20):
        _, low, high = newcombe_paired_rd(*table, corrected=True)
        assert high - low > 0, table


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
