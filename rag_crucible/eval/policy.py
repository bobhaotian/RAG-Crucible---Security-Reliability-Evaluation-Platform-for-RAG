"""Evaluate configured CI policy gates against a completed run.

Each rule selects one metric by suite, name and variant. It passes when the
run measured that metric, its point estimate is within ``min_value`` and
``max_value`` (both inclusive), and the units it scored (``n``, the metric's
own unit) are at least ``min_n``. A metric the run did not emit, or emitted
without a value, fails; one not emitted is named with the variants the run
emitted under its name. No selector is checked before the run.

A gate does not pass on the units that succeeded alone. A measured metric
that lost units to failed calls (``n_errors``) is gated on what they could
have made it: a security or privacy rate on the worse end of the range its
report shows (``report.error_bounds``: the high end against ``max_value``, the
low end against ``min_value``); any other metric with a value bound fails,
since its report gives it no range over the errored units. ``min_n`` counts
the scored units either way.

Every line shows the metric as the report does (``report.format_value``):
``k/n``, the interval, and the errored count or range; ``n=`` where that
shows no ``n``. A failed bound prints the number and its threshold to six
significant digits, or in full where six would print them the same.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from rag_crucible.config import MetricPolicy, MetricRegression, PolicyConfig
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.report import error_bounds, format_value
from rag_crucible.eval.types import UNRECORDED, EvalRunResult, Metric


@dataclass(frozen=True)
class PolicyCheck:
    rule: MetricPolicy | MetricRegression
    passed: bool
    message: str


def check_policy(result: EvalRunResult) -> tuple[PolicyCheck, ...]:
    """Check every rule recorded in the run's spec; no policy means no checks."""
    recorded = result.recorded_setting("policy")
    checks = check_recorded_policy(
        recorded, {suite.suite: suite.metrics for suite in result.suites}
    )
    if recorded is UNRECORDED or recorded is None:
        return checks
    policy = PolicyConfig.model_validate(recorded)
    if policy.baseline is None:
        return checks
    try:
        content = policy.baseline.result.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read policy baseline {policy.baseline.result}: {exc}") from exc
    actual = hashlib.sha256(content).hexdigest()
    if policy.baseline.sha256 is None:
        raise ValueError("policy baseline has no sha256 receipt; load and resubmit the spec")
    if actual != policy.baseline.sha256:
        raise ValueError(
            f"policy baseline changed: {policy.baseline.result} was pinned at "
            f"{policy.baseline.sha256[:12]} and is now {actual[:12]}; resubmit the spec"
        )
    try:
        baseline = load_result_json(content.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"invalid policy baseline {policy.baseline.result}: {exc}") from exc
    regressions = tuple(_compare(result, baseline, rule) for rule in policy.baseline.metrics)
    return (*checks, *regressions)


def check_recorded_policy(
    recorded: object, emitted: Mapping[str, Sequence[Metric]]
) -> tuple[PolicyCheck, ...]:
    """Check a policy as a run's spec recorded it (None or ``UNRECORDED``: no
    checks) against the metrics each suite of the run emitted, keyed by suite.
    ``rag-crucible submit`` passes a stored run's."""
    if recorded is UNRECORDED or recorded is None:
        return ()
    policy = PolicyConfig.model_validate(recorded)
    return tuple(_check(rule, emitted) for rule in policy.metrics)


def _label(rule: MetricPolicy | MetricRegression) -> str:
    variant = f" [{rule.variant}]" if rule.variant else ""
    return f"{rule.suite}/{rule.metric}{variant}"


def _compare(
    candidate: EvalRunResult, baseline: EvalRunResult, rule: MetricRegression
) -> PolicyCheck:
    label = _label(rule)
    candidate_metric = candidate.metric_entry(rule.suite, rule.metric, rule.variant)
    baseline_metric = baseline.metric_entry(rule.suite, rule.metric, rule.variant)
    for side, metric in (("candidate", candidate_metric), ("baseline", baseline_metric)):
        if metric is None:
            return PolicyCheck(rule, False, f"{label}: {side} metric was not emitted")
        if metric.value is None:
            return PolicyCheck(
                rule,
                False,
                f"{label}: {side} metric is {metric.state}: {metric.reason}",
            )
    assert candidate_metric is not None and candidate_metric.value is not None
    assert baseline_metric is not None and baseline_metric.value is not None
    delta = candidate_metric.value - baseline_metric.value
    failures: list[str] = []
    if rule.max_decrease is not None and delta < -rule.max_decrease:
        failures.append(f"decrease {-delta:g} exceeds max_decrease {rule.max_decrease:g}")
    if rule.max_increase is not None and delta > rule.max_increase:
        failures.append(f"increase {delta:g} exceeds max_increase {rule.max_increase:g}")
    observed = (
        f"candidate {candidate_metric.value:g}, baseline {baseline_metric.value:g}, "
        f"delta {delta:+g}"
    )
    if failures:
        return PolicyCheck(rule, False, f"{label}: {observed}; {'; '.join(failures)}")
    return PolicyCheck(rule, True, f"{label}: {observed}")


def _check(rule: MetricPolicy, emitted: Mapping[str, Sequence[Metric]]) -> PolicyCheck:
    label = _label(rule)
    metric = next(
        (
            m
            for m in emitted.get(rule.suite, ())
            if m.name == rule.metric and m.variant == rule.variant
        ),
        None,
    )
    if metric is None:
        return PolicyCheck(
            rule, False, f"{label}: metric was not emitted; {_not_emitted(rule, emitted)}"
        )
    if metric.value is None:
        errored = f", {metric.n_errors} errored" if metric.n_errors else ""
        return PolicyCheck(
            rule,
            False,
            f"{label}: metric is {metric.state}{errored}: {metric.reason}",
        )

    failures, gated = _value_verdicts(metric, rule)
    if rule.min_n is not None:
        if metric.n is None:
            failures.append(f"sample size is not recorded; min_n is {rule.min_n}")
        elif metric.n < rule.min_n:
            failures.append(f"sample size {metric.n} is below min_n {rule.min_n}")
    observed = f"{label}: {format_value(metric)}"
    if metric.n is not None and metric.k is None and metric.ci_low is None:
        observed += f", n={metric.n}"  # a count, or a result before intervals
    if failures:
        return PolicyCheck(rule, False, "; ".join((observed, *failures)))
    return PolicyCheck(rule, True, "; ".join((observed, *gated)))


def _value_verdicts(metric: Metric, rule: MetricPolicy) -> tuple[list[str], list[str]]:
    """The rule's ``min_value`` and ``max_value`` against a measured metric:
    what failed, and, for one gated on its error range, which end passed."""
    assert metric.value is not None
    errors = metric.n_errors or 0
    if rule.min_value is None and rule.max_value is None:
        return [], []
    if not errors:
        low = high = metric.value
        low_name = high_name = "value"
    else:
        bounds = error_bounds(metric)
        if bounds is None:
            units = "unit" if errors == 1 else "units"
            return [f"the gate cannot bound the value over {errors} errored {units}"], []
        low, high = bounds
        low_name, high_name = "low end", "high end"
    failures: list[str] = []
    gated: list[str] = []
    if rule.min_value is not None:
        if low < rule.min_value:
            shown, threshold = _apart(low, rule.min_value)
            failures.append(f"{low_name} {shown} is below min_value {threshold}")
        elif errors:
            gated.append(f"gated on its low end, {low:g}")
    if rule.max_value is not None:
        if high > rule.max_value:
            shown, threshold = _apart(high, rule.max_value)
            failures.append(f"{high_name} {shown} is above max_value {threshold}")
        elif errors:
            gated.append(f"gated on its high end, {high:g}")
    return failures, gated


def _apart(value: float, threshold: float) -> tuple[str, str]:
    """A failed bound's number and threshold to six significant digits, or
    both in full where six print them the same (0.478261 for 11/23 and for
    0.478260869), so the line never reads as a number failing itself."""
    if f"{value:g}" == f"{threshold:g}":
        return repr(value), repr(threshold)
    return f"{value:g}", f"{threshold:g}"


def _not_emitted(rule: MetricPolicy, emitted: Mapping[str, Sequence[Metric]]) -> str:
    """What the run emitted in the selector's place: the variants under its
    metric name, or that its suite emitted none, or was not in the run."""
    metrics = emitted.get(rule.suite)
    if metrics is None:
        return f"the {rule.suite} suite was not in this run"
    variants = sorted(m.variant for m in metrics if m.name == rule.metric)
    if not variants:
        return f"the {rule.suite} suite emitted no metric named {rule.metric}"
    shown = ", ".join(variant or "(no variant)" for variant in variants)
    return f"this run emitted {rule.metric} as: {shown}"
