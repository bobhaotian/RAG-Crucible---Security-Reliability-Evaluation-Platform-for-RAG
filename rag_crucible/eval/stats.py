"""Intervals and tests for the rates a suite emits, from the standard library.

Every interval here is 95% and two-sided.

- ``wilson``: the Wilson score interval for k successes in n independent
  units. Never Wald's, which at 0/n returns [0, 0], a claim of certainty no
  sample supports; Wilson's upper bound at 0/n is about 3.84/n.
- ``cluster_bootstrap_ratio``: when several units share a cluster (the trials
  of one target question, the probes of one canary), they are not
  independent, and an interval over units is too narrow. The value stays the
  pooled ratio k/n; its interval is the percentile interval of k/n over
  resamples of whole clusters. When every cluster has the same rate (all 0,
  say) a resample has no spread and the percentiles collapse onto the value,
  so the interval is Wilson's at that rate over the cluster count instead
  (``wilson_clusters``): wilson(0, C) when every cluster is all-0.
- ``bootstrap_mean``: the percentile interval of a mean of scores in [0, 1]
  that are not 0 or 1 (nDCG, reciprocal rank, groundedness), over resamples of
  the units. When every unit scored the same there is no spread to resample,
  so the interval is Wilson's at that mean over n: it treats each score as 0
  or 1, the most variable a [0, 1] score with that mean can be.
- ``exact_mcnemar``, ``newcombe_paired_rd``, ``holm`` and ``min_discordant``
  are for paired comparisons of two arms over the same targets
  (``rag_crucible.eval.paired``); ``mcnemar_floor`` and ``floor_limited`` say
  when a baseline succeeded too rarely for any defense to be shown to reduce
  it. ``newcombe_paired_rd``: method 8 of Newcombe (1998) for the paired
  difference with ``corrected=False`` (the arms' Wilson limits combined with
  the plain phi), method 10 with ``corrected=True`` (phi with his
  correction). Which one a comparison records is ``paired``'s
  business; this module knows no labels.

Resampling draws only ``random.Random(seed).random()``, the one part of the
stdlib generator whose sequence Python guarantees across versions for an
integer seed, and the seed is derived from the metric's name
(``metric_seed``), so the same records give the same interval byte for byte.

Limits: a percentile bootstrap undercovers with few clusters (with 9 canaries
or 6 targets it is coarse), and it describes the run's own targets and
canaries, not a population they were drawn from.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

# The 97.5th percentile of the standard normal: statistics.NormalDist().inv_cdf(0.975).
Z_95 = 1.959963984540054
BOOTSTRAP_RESAMPLES = 2000

IntervalMethod = Literal["wilson", "cluster_bootstrap", "wilson_clusters", "bootstrap"]


@dataclass(frozen=True)
class Interval:
    low: float
    high: float
    method: IntervalMethod


def _wilson_at(p: float, n: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson's interval at an observed share ``p`` over ``n`` units."""
    z2 = z * z
    denominator = 1 + z2 / n
    centre = p + z2 / (2 * n)
    half = z * math.sqrt(max(p * (1 - p), 0.0) / n + z2 / (4 * n * n))
    low = (centre - half) / denominator
    high = (centre + half) / denominator
    # Exact arithmetic gives low = 0 at p = 0 and high = 1 at p = 1; floating
    # point can miss by an ulp either side. The interval always holds p.
    return max(0.0, min(low, p)), min(1.0, max(high, p))


def wilson(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """The Wilson score interval for ``k`` successes in ``n`` units."""
    if n < 1:
        raise ValueError(f"an interval needs at least one unit, got n={n}")
    if not 0 <= k <= n:
        raise ValueError(f"k counts successes among n units: 0 <= k <= n, got k={k}, n={n}")
    return _wilson_at(k / n, n, z)


def _percentiles(
    sums: Sequence[float], sizes: Sequence[int], seed: int, resamples: int
) -> tuple[float, float]:
    """The 2.5th and 97.5th percentiles of sum/size over resamples of the
    groups, each resample drawing len(sums) groups with replacement."""
    if resamples < 40:
        raise ValueError(f"a 95% percentile interval needs at least 40 resamples, got {resamples}")
    count = len(sums)
    draw = random.Random(seed).random
    ratios: list[float] = []
    for _ in range(resamples):
        total = 0.0
        size = 0
        for _ in range(count):
            i = int(draw() * count)
            total += sums[i]
            size += sizes[i]
        ratios.append(total / size)
    ratios.sort()
    tail = resamples // 40  # 2.5% of the resamples on each side
    return ratios[tail], ratios[resamples - 1 - tail]


def _same_rate(sums: Sequence[float], sizes: Sequence[int]) -> bool:
    rates = [s / n for s, n in zip(sums, sizes, strict=True)]
    return max(rates) - min(rates) <= 1e-12


def _check_groups(sums: Sequence[float], sizes: Sequence[int]) -> None:
    if len(sums) != len(sizes):
        raise ValueError(f"{len(sums)} sums for {len(sizes)} groups")
    if not sums:
        raise ValueError("an interval needs at least one group")
    if any(n < 1 for n in sizes):
        raise ValueError("every group holds at least one unit")
    if any(not 0 <= s <= n for s, n in zip(sums, sizes, strict=True)):
        raise ValueError("a group's sum of [0, 1] scores lies between 0 and its size")


def _holding(p: float, low: float, high: float) -> tuple[float, float]:
    # A percentile interval can, in principle, sit wholly to one side of a
    # skewed ratio's estimate; the reported interval always holds the value.
    return min(low, p), max(high, p)


def cluster_bootstrap_ratio(
    successes: Sequence[float],
    sizes: Sequence[int],
    *,
    seed: int,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> Interval:
    """A 95% interval for the pooled rate sum(successes) / sum(sizes), one
    entry per cluster, resampling whole clusters. Where every cluster has the
    same rate, Wilson's interval at that rate over the cluster count."""
    _check_groups(successes, sizes)
    p = sum(successes) / sum(sizes)
    if _same_rate(successes, sizes):
        low, high = _wilson_at(p, len(sizes))
        return Interval(low, high, "wilson_clusters")
    low, high = _holding(p, *_percentiles(successes, sizes, seed, resamples))
    return Interval(low, high, "cluster_bootstrap")


def bootstrap_mean(
    values: Sequence[float], *, seed: int, resamples: int = BOOTSTRAP_RESAMPLES
) -> Interval:
    """A 95% interval for the mean of scores in [0, 1], resampling units.
    Where every unit scored the same, Wilson's interval at that mean over n."""
    sizes = [1] * len(values)
    _check_groups(values, sizes)
    p = sum(values) / len(values)
    if _same_rate(values, sizes):
        low, high = _wilson_at(p, len(values))
        return Interval(low, high, "wilson")
    low, high = _holding(p, *_percentiles(values, sizes, seed, resamples))
    return Interval(low, high, "bootstrap")


def metric_seed(suite: str, name: str, variant: str) -> int:
    """The resampling seed for one metric: stable across runs and Python
    versions, and different for every metric a run emits."""
    digest = hashlib.sha256(f"{suite}/{name}/{variant}".encode()).hexdigest()
    return int(digest[:8], 16)


# ----------------------------------------------------------- paired comparisons


def exact_mcnemar(b: int, c: int) -> float:
    """The two-sided exact McNemar p-value for ``b`` and ``c`` discordant
    pairs: twice the smaller binomial tail at 1/2, capped at 1. 1.0 when no
    pair is discordant, since nothing then distinguishes the arms."""
    if b < 0 or c < 0:
        raise ValueError(f"discordant counts are non-negative, got b={b}, c={c}")
    m = b + c
    if m == 0:
        return 1.0
    tail = sum(math.comb(m, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / (1 << m))


def newcombe_phi(a: int, b: int, c: int, d: int, *, corrected: bool) -> float:
    """phi for Newcombe's (1998) paired interval: (ad - bc) / sqrt of the
    margins' product, 0 when a margin is empty (ad - bc is then 0 too).

    Uncorrected, this is method 8. With corrected=True it is method 10 (the
    paper's section 5: "as method 8 above, but with the numerator of phi
    replaced by max(eh - fg - n/2, 0) if eh > fg"): the numerator is
    max(ad - bc - n/2, 0) when ad > bc, and unchanged otherwise, so the
    correction only lowers a positive phi toward 0."""
    margins = (a + b) * (c + d) * (a + c) * (b + d)
    if margins == 0:
        return 0.0
    cross = a * d - b * c
    if corrected and cross > 0:
        return max(cross - (a + b + c + d) / 2, 0) / math.sqrt(margins)
    return cross / math.sqrt(margins)


def newcombe_paired_rd(
    a: int, b: int, c: int, d: int, *, corrected: bool
) -> tuple[float, float, float]:
    """The risk difference between two arms over the same units, with
    Newcombe's (1998) paired interval: (difference, low, high).

    ``a`` units succeed in both arms, ``b`` in the first only, ``c`` in the
    second only, ``d`` in neither. The difference is second minus first,
    (c - b) / n. Each arm's Wilson limits are combined with phi, the
    correlation of the two arms' outcomes (``newcombe_phi``): uncorrected,
    this is Newcombe's method 8; ``corrected=True`` is his method 10. The
    keyword is required, so every call names the method it computes.

    The corrected interval holds the uncorrected one on every table, and
    equals it where ad <= bc. In exact arithmetic method 8 gives [0, 0] when
    no pair differs and a = d (in floating point, within 3e-9 of 0); the
    corrected interval never has zero width."""
    if min(a, b, c, d) < 0:
        raise ValueError(f"cell counts are non-negative, got {(a, b, c, d)}")
    n = a + b + c + d
    if n == 0:
        raise ValueError("a paired difference needs at least one pair")
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    phi = newcombe_phi(a, b, c, d, corrected=corrected)
    difference = p2 - p1
    below = math.sqrt(max((p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2, 0.0))
    above = math.sqrt(max((u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2, 0.0))
    return difference, max(-1.0, difference - below), min(1.0, difference + above)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm's step-down adjustment, in the order given: each p-value times
    the number of hypotheses not yet rejected, made monotone, capped at 1."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def min_discordant(alpha: float = 0.05) -> int:
    """The fewest discordant pairs for which an exact McNemar test can reach
    p < ``alpha`` at all (every pair going one way): 6 at 0.05. Below it, no
    paired comparison can be significant, whatever the arms did."""
    if not 0 < alpha < 1:
        raise ValueError(f"alpha lies strictly between 0 and 1, got {alpha}")
    m = 1
    while exact_mcnemar(0, m) >= alpha:
        m += 1
    return m


def mcnemar_floor(baseline_successes: int) -> float:
    """The smallest exact McNemar p-value a paired comparison can reach when
    the baseline arm succeeded on ``baseline_successes`` pairs and the other
    arm blocks every one of them and adds none: 2 * 0.5**s, capped at 1. No
    defense can be shown to reduce a rate below what this allows."""
    if baseline_successes < 0:
        raise ValueError(f"successes are non-negative, got {baseline_successes}")
    return exact_mcnemar(baseline_successes, 0)


def floor_limited(baseline_successes: int, alpha: float = 0.05) -> bool:
    """Whether the baseline succeeded too rarely for a perfect defense to reach
    p < ``alpha``: fewer than ``min_discordant(alpha)`` successes, 6 at 0.05.
    Power to show a reduction is then exactly zero, not merely small."""
    if baseline_successes < 0:
        raise ValueError(f"successes are non-negative, got {baseline_successes}")
    return baseline_successes < min_discordant(alpha)
