from __future__ import annotations

from pathlib import Path

from rag_crucible.config import MetricPolicy, PolicyConfig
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
