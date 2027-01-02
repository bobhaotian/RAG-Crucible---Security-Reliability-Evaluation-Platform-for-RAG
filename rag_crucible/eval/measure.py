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

The value is rounded to four places, and each bound to four places away from
it (down for the low bound, up for the high one), so the stored interval holds
the computed one and never collapses onto the value: 0 of 80,000 is stored as
[0, 0.0001], where the nearest place would say [0, 0].

``n_clusters`` is recorded whenever the caller groups the units, so a rate
over 10 trials of 10 targets says so.

An external target's rate also counts the units whose target call failed
(``errors``): they leave ``n`` and are recorded in ``n_errors``, never in
``n_excluded``; when every eligible unit failed, the metric's state is
``error`` (R_ERR) rather than the empty sample's, and its reason says every
call in its scope failed only when it set no unit aside: one with
``n_excluded`` says every call it could score failed, beside the units it
set aside, whose calls may have completed. An attack trial or a canary probe
whose answer held no text is counted with them (result schema 23), and the
reason says which it was. So does a managed rate, whose
units a retryable provider error fails one by one (the security suite's since
B1f, every suite's since result schema 21); any other provider error fails its
suite. The mean of per-cluster rates is not used: it would move every rate
whose clusters hold different numbers of units, and k/n would no longer match
the value.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from rag_crucible.eval.metrics import mean
from rag_crucible.eval.stats import (
    Interval,
    bootstrap_mean,
    cluster_bootstrap_ratio,
    metric_seed,
    wilson,
)
from rag_crucible.eval.types import Metric, NotMeasuredState
from rag_crucible.targets.reasons import r_err, says_empty


def rate(
    suite: str,
    name: str,
    values: Sequence[float],
    *,
    empty: tuple[NotMeasuredState, str],
    variant: str = "",
    excluded: int = 0,
    clusters: Sequence[str] | None = None,
    errors: Sequence[str] | None = None,
) -> Metric:
    """The mean of ``values``, scores in [0, 1], over ``n = len(values)``
    units, ``excluded`` more having been set aside as ineligible; ``empty``
    when there are none. ``clusters`` names each unit's cluster, aligned
    with ``values``. ``errors``: the units in the metric's scope with no answer
    to score, each by its message: a call that failed, or an attack trial or a
    canary probe whose answer held no text. None counts none."""
    if clusters is not None and len(clusters) != len(values):
        raise ValueError(f"{suite}/{name}: {len(clusters)} clusters for {len(values)} units")
    n_errors = None if errors is None else len(errors)
    if not values:
        state, reason = empty
        if errors:
            empties = sum(says_empty(message) for message in errors)
            state, reason = "error", r_err(len(errors), errors[0], excluded, empties)
        return not_measured(
            suite,
            name,
            state=state,
            reason=reason,
            variant=variant,
            n=0,
            excluded=excluded,
            errors=n_errors,
        )
    if any(not 0.0 <= v <= 1.0 for v in values):
        raise ValueError(f"{suite}/{name} averages scores in [0, 1]")
    n = len(values)
    value = round(mean(values), 4)
    share = all(v in (0.0, 1.0) for v in values)
    k = sum(1 for v in values if v == 1.0) if share else None
    interval, n_clusters = _interval(values, clusters, k=k, seed=metric_seed(suite, name, variant))
    # Each bound is rounded away from the value, so the stored interval holds
    # the computed one: to the nearest place, Wilson's 4.8e-05 at 0 of 80,000
    # would be stored as 0.0, a [0, 0] no sample supports. floor(low) and
    # ceil(high) still hold round(value); the min and max guard a mean whose
    # sum the bootstrap took in another order, off by an ulp at a boundary.
    return Metric(
        suite=suite,
        name=name,
        variant=variant,
        value=value,
        n=n,
        n_excluded=excluded,
        k=k,
        n_clusters=n_clusters,
        ci_low=min(round_outward(interval.low, ROUND_FLOOR), value),
        ci_high=max(round_outward(interval.high, ROUND_CEILING), value),
        method=interval.method,
        n_errors=n_errors,
    )


# The places a stored value and its interval are rounded to.
_PLACE = Decimal("0.0001")


def round_outward(bound: float, rounding: str) -> float:
    """``bound`` rounded to four places, down (``ROUND_FLOOR``) for a low
    bound and up (``ROUND_CEILING``) for a high one, from ``repr(bound)``:
    the shortest decimal that reads back as the same double. A bound already
    on a fourth place is kept as it is: 4/5 is the double just above 0.8,
    whose exact expansion would round up to 0.8001, but its repr is ``0.8``.
    Reading a decimal into a float is monotone, so the stored low bound is
    still a double at or below the computed one, and the high at or above.
    A paired comparison's interval is stored the same way
    (``rag_crucible.eval.paired``)."""
    return float(Decimal(repr(bound)).quantize(_PLACE, rounding=rounding))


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
    errors: int | None = None,
) -> Metric:
    """A metric with no value: what it is instead, and why. ``errors``: the
    failed calls in its scope, as ``rate`` counts them (None where none are
    counted)."""
    return Metric(
        suite=suite,
        name=name,
        variant=variant,
        value=None,
        state=state,
        reason=reason,
        n=n,
        n_excluded=excluded,
        n_errors=errors,
    )
