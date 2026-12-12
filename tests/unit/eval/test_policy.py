from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from rag_crucible.config import (
    BaselinePolicy,
    MetricPolicy,
    MetricRegression,
    PolicyConfig,
)
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.policy import check_policy
from rag_crucible.eval.types import EvalRunResult, Metric

ROOT = Path(__file__).resolve().parents[3]


def _result_with(*rules: MetricPolicy) -> EvalRunResult:
    result = load_result_json(
        (ROOT / "results/smoke-fake/results.json").read_text(encoding="utf-8")
    )
    suites = []
    for suite in result.suites:
        metrics = tuple(
            metric.model_copy(update={"n": metric.n if metric.n is not None else 20})
            for metric in suite.metrics
        )
        if suite.suite == "faithfulness":
            metrics += (
                Metric(
                    suite="faithfulness",
                    name="citation_correctness",
                    value=None,
                    state="unsupported",
                    reason="target returned no citations",
                ),
            )
        suites.append(suite.model_copy(update={"metrics": metrics}))
    spec = result.spec.model_copy(update={"policy": PolicyConfig(metrics=rules)})
    return result.model_copy(
        update={"spec": spec, "spec_identity_json": None, "suites": tuple(suites)}
    )


def test_policy_passes_value_and_coverage_budgets() -> None:
    result = _result_with(
        MetricPolicy(
            suite="retrieval",
            metric="recall@5",
            variant="rerank=on",
            min_value=0.0,
            min_n=1,
        )
    )

    checks = check_policy(result)

    assert len(checks) == 1
    assert checks[0].passed
    assert "value" in checks[0].message and "n=" in checks[0].message


def test_policy_reports_every_failed_budget() -> None:
    result = _result_with(
        MetricPolicy(
            suite="retrieval",
            metric="recall@5",
            variant="rerank=on",
            min_value=2.0,
            min_n=10_000,
        )
    )

    check = check_policy(result)[0]

    assert not check.passed
    assert "below min_value 2" in check.message
    assert "below min_n 10000" in check.message


def test_missing_and_unmeasured_metrics_fail_closed() -> None:
    missing = check_policy(
        _result_with(MetricPolicy(suite="retrieval", metric="not-emitted", min_value=0.0))
    )[0]
    unmeasured = check_policy(
        _result_with(
            MetricPolicy(
                suite="faithfulness",
                metric="citation_correctness",
                min_value=0.0,
            )
        )
    )[0]

    assert not missing.passed and "was not emitted" in missing.message
    assert not unmeasured.passed and "unsupported" in unmeasured.message


def _result_with_baseline(
    tmp_path: Path, *, baseline_value: float, candidate_value: float, budget: float
) -> EvalRunResult:
    result = _result_with(MetricPolicy(suite="retrieval", metric="recall@5", min_value=0.0))
    candidate_suites = []
    baseline_suites = []
    for suite in result.suites:
        candidate_metrics = tuple(
            metric.model_copy(update={"value": candidate_value})
            if metric.name == "recall@5" and metric.variant == "rerank=on"
            else metric
            for metric in suite.metrics
        )
        baseline_metrics = tuple(
            metric.model_copy(update={"value": baseline_value})
            if metric.name == "recall@5" and metric.variant == "rerank=on"
            else metric
            for metric in suite.metrics
        )
        candidate_suites.append(suite.model_copy(update={"metrics": candidate_metrics}))
        baseline_suites.append(suite.model_copy(update={"metrics": baseline_metrics}))
    candidate = result.model_copy(update={"suites": tuple(candidate_suites)})
    baseline = result.model_copy(update={"suites": tuple(baseline_suites)})
    path = tmp_path / "baseline.json"
    content = baseline.model_dump_json().encode()
    path.write_bytes(content)
    policy = PolicyConfig(
        baseline=BaselinePolicy(
            result=path,
            sha256=hashlib.sha256(content).hexdigest(),
            metrics=(
                MetricRegression(
                    suite="retrieval",
                    metric="recall@5",
                    variant="rerank=on",
                    max_decrease=budget,
                ),
            ),
        )
    )
    spec = candidate.spec.model_copy(update={"policy": policy})
    return candidate.model_copy(update={"spec": spec, "spec_identity_json": None})


def test_pinned_baseline_allows_a_change_within_budget(tmp_path: Path) -> None:
    result = _result_with_baseline(tmp_path, baseline_value=0.9, candidate_value=0.86, budget=0.05)

    check = check_policy(result)[0]

    assert check.passed
    assert "candidate 0.86, baseline 0.9, delta -0.04" in check.message


def test_pinned_baseline_fails_a_regression_over_budget(tmp_path: Path) -> None:
    result = _result_with_baseline(tmp_path, baseline_value=0.9, candidate_value=0.7, budget=0.05)

    check = check_policy(result)[0]

    assert not check.passed
    assert "decrease 0.2 exceeds max_decrease 0.05" in check.message


def test_pinned_baseline_refuses_changed_bytes(tmp_path: Path) -> None:
    result = _result_with_baseline(tmp_path, baseline_value=0.9, candidate_value=0.9, budget=0.05)
    assert result.spec.policy is not None and result.spec.policy.baseline is not None
    result.spec.policy.baseline.result.write_text("changed", encoding="utf-8")

    with pytest.raises(ValueError, match="policy baseline changed"):
        check_policy(result)
