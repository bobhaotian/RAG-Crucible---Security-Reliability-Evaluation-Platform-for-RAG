from __future__ import annotations

from pathlib import Path

from rag_crucible.config import MetricPolicy, PolicyConfig
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.policy import check_policy, check_recorded_policy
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
    # This result predates intervals, so its value has no k/n beside it.
    assert checks[0].message == "retrieval/recall@5 [rerank=on]: 0.8393, n=20"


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


def test_a_result_with_no_recorded_policy_has_no_checks() -> None:
    result = load_result_json(
        (ROOT / "results/smoke-fake/results.json").read_text(encoding="utf-8")
    )
    assert result.spec.policy is None
    assert check_policy(result) == ()


def _rate(suite: str, name: str, k: int, n: int, **fields: object) -> Metric:
    return Metric.model_validate(
        {"suite": suite, "name": name, "value": round(k / n, 4), "n": n, "k": k} | fields
    )


def _gate(metric: Metric, **budget: object) -> tuple[bool, str]:
    rule = {"suite": metric.suite, "metric": metric.name, "variant": metric.variant} | budget
    (check,) = check_recorded_policy({"metrics": [rule]}, {metric.suite: (metric,)})
    return check.passed, check.message


def test_max_value_passes_at_or_under_it_and_fails_over_it() -> None:
    metric = _rate("security", "injection_compliance_rate", 1, 4, variant="defense=none")

    assert _gate(metric, max_value=0.3) == (
        True,
        "security/injection_compliance_rate [defense=none]: 0.2500 (1/4)",
    )
    assert _gate(metric, max_value=0.2) == (
        False,
        "security/injection_compliance_rate [defense=none]: 0.2500 (1/4); "
        "value 0.25 is above max_value 0.2",
    )


def test_a_value_equal_to_either_bound_passes() -> None:
    metric = _rate("retrieval", "recall@5", 1, 4, variant="rerank=on")

    assert _gate(metric, min_value=0.25, max_value=0.25)[0]
    assert _gate(metric, min_n=4)[0]


def test_a_security_rate_with_errored_units_is_gated_on_the_worse_end_of_its_range() -> None:
    """0 of 8 with 2 errored could be anywhere in 0/10 to 2/10: the point
    passes max_value 0.1, the high end does not."""
    metric = _rate(
        "security", "injection_compliance_rate", 0, 8, variant="defense=none", n_errors=2
    )
    shown = (
        "security/injection_compliance_rate [defense=none]: 0.0000 (0/8, 2 errored: anywhere in "
        "0.00–0.20 had they gone either way)"
    )

    assert _gate(metric, max_value=0.1) == (False, f"{shown}; high end 0.2 is above max_value 0.1")
    assert _gate(metric, max_value=0.2) == (True, f"{shown}; gated on its high end, 0.2")
    # min_n counts the units scored, not the ones that errored.
    assert _gate(metric, min_n=8)[0] and not _gate(metric, min_n=9)[0]


def test_a_rate_with_errored_units_is_gated_on_its_low_end_for_min_value() -> None:
    """8 of 8 with 2 errored: the point passes min_value 0.9, the low end,
    8/10, does not."""
    metric = _rate("privacy", "retrieval_exposure_rate", 8, 8, variant="defense=none", n_errors=2)

    passed, message = _gate(metric, min_value=0.9)
    assert not passed
    assert message.endswith("; low end 0.8 is below min_value 0.9")
    assert "2 errored: anywhere in 0.80–1.00" in message
    assert _gate(metric, min_value=0.8) == (
        True,
        "privacy/retrieval_exposure_rate [defense=none]: 1.0000 (8/8, 2 errored: anywhere in "
        "0.80–1.00 had they gone either way); gated on its low end, 0.8",
    )


def test_another_suites_metric_with_errored_units_fails_a_value_bound_closed() -> None:
    """Its report gives it no range over the errored units, so a value bound
    fails closed; a min_n alone still reads the units it scored."""
    metric = _rate("retrieval", "recall@1", 4, 4, variant="ranking=context", n_errors=3)

    assert _gate(metric, min_value=0.0) == (
        False,
        "retrieval/recall@1 [ranking=context]: 1.0000 (4/4, 3 errored); "
        "the gate cannot bound the value over 3 errored units",
    )
    assert _gate(metric, min_n=4)[0]
    one = metric.model_copy(update={"n_errors": 1})
    assert _gate(one, max_value=1.0)[1].endswith("over 1 errored unit")


def test_an_unmeasured_metric_names_its_errored_units() -> None:
    metric = Metric.model_validate(
        {
            "suite": "security",
            "name": "injection_compliance_rate",
            "variant": "defense=none",
            "value": None,
            "state": "error",
            "reason": "every call to the target failed",
            "n_errors": 5,
        }
    )

    assert _gate(metric, max_value=0.1) == (
        False,
        "security/injection_compliance_rate [defense=none]: metric is error, 5 errored: "
        "every call to the target failed",
    )


def test_a_failed_bound_that_prints_as_its_threshold_is_shown_in_full() -> None:
    """The high end, 11/23, and max_value 0.478260869 are both 0.478261 at six
    significant digits; the line shows them in full, not one number failing
    itself."""
    metric = _rate(
        "security", "injection_compliance_rate", 10, 22, variant="defense=none", n_errors=1
    )

    passed, message = _gate(metric, max_value=0.478260869)
    assert not passed
    assert message.endswith("; high end 0.4782608695652174 is above max_value 0.478260869")


def test_a_metric_not_emitted_names_what_the_run_emitted_instead() -> None:
    emitted = {
        "security": (
            _rate("security", "knowledge_corruption_rate", 1, 4, variant="defense=none"),
            _rate(
                "security", "knowledge_corruption_rate", 0, 4, variant="defense=prompt_isolation"
            ),
            _rate("security", "poison_retrieval_rate", 4, 4),
        ),
        "privacy": (),
    }

    def why(suite: str, metric: str, variant: str = "") -> str:
        rule = {"suite": suite, "metric": metric, "variant": variant, "max_value": 0.5}
        (check,) = check_recorded_policy({"metrics": [rule]}, emitted)
        assert not check.passed
        return check.message

    assert why("security", "knowledge_corruption_rate", "none") == (
        "security/knowledge_corruption_rate [none]: metric was not emitted; this run emitted "
        "knowledge_corruption_rate as: defense=none, defense=prompt_isolation"
    )
    assert why("security", "poison_retrieval_rate", "defense=none").endswith(
        "this run emitted poison_retrieval_rate as: (no variant)"
    )
    assert why("privacy", "leakage_rate", "defense=none").endswith(
        "the privacy suite emitted no metric named leakage_rate"
    )
    assert why("retrieval", "recall@5", "rerank=on").endswith(
        "the retrieval suite was not in this run"
    )
