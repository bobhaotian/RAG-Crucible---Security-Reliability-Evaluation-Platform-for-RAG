"""Turn a sample into a ``Metric`` without inventing a value for an empty one.

Every rate a suite emits goes through these two functions (a count, such as
the privacy suite's dropped-canary tally, is built directly), and neither
averages an empty sample: ``rate`` takes the state and reason an empty sample gets from
its caller, which knows why it is empty (no labels, nothing configured,
nothing recorded), and records the sample size and the units set aside with
the value. ``rag_crucible.eval.catalog`` documents each metric's eligibility
and what an empty sample means.

A measured rate also carries its 95% interval (``rag_crucible.eval.stats``).
The value is always the pooled mean over the n units, k/n for a share, so it
is the number a run before intervals reported. How the interval is computed
depends on the units:

- a share (every unit scored 0 or 1) records ``k``; over independent units,
  or clusters that each hold one unit, its interval is Wilson's. What makes
  it a share is the scores, not the metric's name: ``ndcg@1`` is 0 or 1 for
  every question, so it is ``recall@1``'s k/n with ``recall@1``'s interval,
  and an answer set every one of whose answers was fully grounded is a share
  too;
- when units share a cluster (``clusters`` has fewer distinct entries than
  units: the trials of one target question, the probes of one canary), the
  interval resamples whole clusters (``cluster_bootstrap``), or is Wilson's
  over the cluster count when every cluster scored the same
  (``wilson_clusters``);
- a mean of scores not all 0 or 1 (nDCG, MRR, groundedness, usually)
  records no ``k`` and is resampled over its units (``bootstrap``).

``n_clusters`` is recorded whenever the caller groups the units, so a rate
over 10 trials of 10 targets says so. The mean of per-cluster rates is not
used: it would move every rate whose clusters hold different numbers of
units, and k/n would no longer match the value.
"""

from __future__ import annotations

from collections.abc import Sequence

from rag_crucible.eval.metrics import mean
from rag_crucible.eval.stats import (
    Interval,
    bootstrap_mean,
    cluster_bootstrap_ratio,
    metric_seed,
    wilson,
)
from rag_crucible.eval.types import Metric, NotMeasuredState


def rate(
    suite: str,
    name: str,
    values: Sequence[float],
    *,
    empty: tuple[NotMeasuredState, str],
    variant: str = "",
    excluded: int = 0,
    clusters: Sequence[str] | None = None,
) -> Metric:
    """The mean of ``values``, scores in [0, 1], over ``n = len(values)``
    units, ``excluded`` more having been set aside as ineligible; ``empty``
    when there are none. ``clusters`` names each unit's cluster, aligned
    with ``values``."""
    if clusters is not None and len(clusters) != len(values):
        raise ValueError(f"{suite}/{name}: {len(clusters)} clusters for {len(values)} units")
    if not values:
        state, reason = empty
        return not_measured(
            suite, name, state=state, reason=reason, variant=variant, n=0, excluded=excluded
        )
    if any(not 0.0 <= v <= 1.0 for v in values):
        raise ValueError(f"{suite}/{name} averages scores in [0, 1]")
    n = len(values)
    value = round(mean(values), 4)
    share = all(v in (0.0, 1.0) for v in values)
    k = sum(1 for v in values if v == 1.0) if share else None
    interval, n_clusters = _interval(values, clusters, k=k, seed=metric_seed(suite, name, variant))
    # Rounding is monotone, so the rounded interval still holds the rounded
    # value; the min and max guard a mean whose sum the bootstrap took in
    # another order, off by an ulp at a rounding boundary.
    return Metric(
        suite=suite,
        name=name,
        variant=variant,
        value=value,
        n=n,
        n_excluded=excluded,
        k=k,
        n_clusters=n_clusters,
        ci_low=min(round(interval.low, 4), value),
        ci_high=max(round(interval.high, 4), value),
        method=interval.method,
    )


def _interval(
    values: Sequence[float], clusters: Sequence[str] | None, *, k: int | None, seed: int
) -> tuple[Interval, int | None]:
    if clusters is not None:
        groups: dict[str, list[float]] = {}
        for cluster, v in zip(clusters, values, strict=True):
            groups.setdefault(cluster, []).append(v)
        if len(groups) < len(values):
            # Sorted by name, so the resampling does not depend on record order.
            ordered = [groups[c] for c in sorted(groups)]
            interval = cluster_bootstrap_ratio(
                [sum(g) for g in ordered], [len(g) for g in ordered], seed=seed
            )
            return interval, len(groups)
    n_clusters = None if clusters is None else len(values)
    if k is not None:
        return Interval(*wilson(k, len(values)), "wilson"), n_clusters
    return bootstrap_mean(sorted(values), seed=seed), n_clusters


def not_measured(
    suite: str,
    name: str,
    *,
    state: NotMeasuredState,
    reason: str,
    variant: str = "",
    n: int | None = None,
    excluded: int | None = None,
) -> Metric:
    """A metric with no value: what it is instead, and why."""
    return Metric(
        suite=suite,
        name=name,
        variant=variant,
        value=None,
        state=state,
        reason=reason,
        n=n,
        n_excluded=excluded,
    )
