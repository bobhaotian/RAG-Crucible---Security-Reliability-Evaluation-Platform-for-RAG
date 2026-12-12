"""Evaluate configured CI policy gates against a completed run."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from rag_crucible.config import MetricPolicy, MetricRegression, PolicyConfig
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.types import UNRECORDED, EvalRunResult, Metric


@dataclass(frozen=True)
class PolicyCheck:
    rule: MetricPolicy | MetricRegression
    passed: bool
    message: str


def check_policy(result: EvalRunResult) -> tuple[PolicyCheck, ...]:
    """Check every rule recorded in the run's spec; no policy means no checks."""
    recorded = result.recorded_setting("policy")
    if recorded is UNRECORDED or recorded is None:
        return ()
    policy = PolicyConfig.model_validate(recorded)
    checks = tuple(
        _check(result.metric_entry(rule.suite, rule.metric, rule.variant), rule)
        for rule in policy.metrics
    )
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


def _check(metric: Metric | None, rule: MetricPolicy) -> PolicyCheck:
    label = _label(rule)
    if metric is None:
        return PolicyCheck(rule, False, f"{label}: metric was not emitted")
    if metric.value is None:
        return PolicyCheck(
            rule,
            False,
            f"{label}: metric is {metric.state}: {metric.reason}",
        )

    failures: list[str] = []
    if rule.min_value is not None and metric.value < rule.min_value:
        failures.append(f"value {metric.value:g} is below min_value {rule.min_value:g}")
    if rule.max_value is not None and metric.value > rule.max_value:
        failures.append(f"value {metric.value:g} is above max_value {rule.max_value:g}")
    if rule.min_n is not None:
        if metric.n is None:
            failures.append(f"sample size is not recorded; min_n is {rule.min_n}")
        elif metric.n < rule.min_n:
            failures.append(f"sample size {metric.n} is below min_n {rule.min_n}")
    if failures:
        return PolicyCheck(rule, False, f"{label}: {'; '.join(failures)}")

    observed = f"value {metric.value:g}"
    if metric.n is not None:
        observed += f", n={metric.n}"
    return PolicyCheck(rule, True, f"{label}: {observed}")
