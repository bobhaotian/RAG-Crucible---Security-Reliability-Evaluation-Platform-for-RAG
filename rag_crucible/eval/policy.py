"""Evaluate configured CI policy gates against a completed run."""

from __future__ import annotations

from dataclasses import dataclass

from rag_crucible.config import MetricPolicy, PolicyConfig
from rag_crucible.eval.types import UNRECORDED, EvalRunResult, Metric


@dataclass(frozen=True)
class PolicyCheck:
    rule: MetricPolicy
    passed: bool
    message: str


def check_policy(result: EvalRunResult) -> tuple[PolicyCheck, ...]:
    """Check every rule recorded in the run's spec; no policy means no checks."""
    recorded = result.recorded_setting("policy")
    if recorded is UNRECORDED or recorded is None:
        return ()
    policy = PolicyConfig.model_validate(recorded)
    return tuple(
        _check(result.metric_entry(rule.suite, rule.metric, rule.variant), rule)
        for rule in policy.metrics
    )


def _label(rule: MetricPolicy) -> str:
    variant = f" [{rule.variant}]" if rule.variant else ""
    return f"{rule.suite}/{rule.metric}{variant}"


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
