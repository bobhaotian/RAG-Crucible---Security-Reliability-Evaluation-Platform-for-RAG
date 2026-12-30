from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.config import (
    BaselinePolicy,
    MetricPolicy,
    MetricRegression,
    PolicyConfig,
)
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.policy import (
    BaselineError,
    PolicyCheck,
    check_policy,
    check_recorded_baseline,
    check_recorded_policy,
)
from rag_crucible.eval.report import error_bounds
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
    # Both sides as the report shows them (this result predates intervals),
    # and the change to four places.
    assert check.message == (
        "retrieval/recall@5 [rerank=on]: candidate 0.8600, baseline 0.9000, delta -0.0400"
    )


def test_pinned_baseline_fails_a_regression_over_budget(tmp_path: Path) -> None:
    result = _result_with_baseline(tmp_path, baseline_value=0.9, candidate_value=0.7, budget=0.05)

    check = check_policy(result)[0]

    assert not check.passed
    assert "decrease 0.2 exceeds max_decrease 0.05" in check.message


def test_pinned_baseline_refuses_changed_bytes(tmp_path: Path) -> None:
    result = _result_with_baseline(tmp_path, baseline_value=0.9, candidate_value=0.9, budget=0.05)
    assert result.spec.policy is not None and result.spec.policy.baseline is not None
    result.spec.policy.baseline.result.write_text("changed", encoding="utf-8")

    with pytest.raises(BaselineError, match="changed after the spec pinned it"):
        check_policy(result)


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


def test_citation_precision_with_errored_units_fails_a_value_bound_closed() -> None:
    """citation_precision counts citations, not answers: one errored answer can
    hold several citations, so a value bound fails closed; min_n still reads n."""
    metric = _rate("faithfulness", "citation_precision", 4, 4, variant="", n_errors=3)

    assert _gate(metric, min_value=0.0) == (
        False,
        "faithfulness/citation_precision: 1.0000 (4/4, 3 errored); "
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


DIGESTS = {"qa_digest": "a" * 64, "documents_digest": "b" * 64}


def _regression(
    tmp_path: Path,
    candidate: Metric,
    baseline: Metric | bytes,
    *,
    baseline_corpus: dict[str, object] | None = None,
    emitted: tuple[Metric, ...] | None = None,
    **budget: float,
) -> PolicyCheck:
    """One regression rule on ``candidate``'s selector, against a baseline
    result file: smoke-fake's, its suite's metrics replaced by ``baseline``,
    its corpus digests ``DIGESTS`` updated by ``baseline_corpus`` (raw bytes
    in its place are written as given). The candidate records ``DIGESTS``,
    and its suite emitted ``emitted``, or the candidate alone."""
    if isinstance(baseline, Metric):
        smoke = load_result_json(
            (ROOT / "results/smoke-fake/results.json").read_text(encoding="utf-8")
        )
        corpus = smoke.spec.corpus.model_copy(update=DIGESTS | (baseline_corpus or {}))
        result = smoke.model_copy(
            update={
                "spec": smoke.spec.model_copy(update={"corpus": corpus}),
                "spec_identity_json": None,
                "suites": tuple(
                    suite.model_copy(update={"metrics": (baseline,)})
                    if suite.suite == baseline.suite
                    else suite
                    for suite in smoke.suites
                ),
            }
        )
        content = result.model_dump_json().encode()
    else:
        content = baseline
    path = tmp_path / "baseline.json"
    path.write_bytes(content)
    rule = {"suite": candidate.suite, "metric": candidate.name, "variant": candidate.variant}
    spec = {
        "corpus": DIGESTS,
        "policy": {
            "baseline": {
                "result": str(path),
                "sha256": hashlib.sha256(content).hexdigest(),
                "metrics": [rule | budget],
            }
        },
    }
    metrics = (candidate,) if emitted is None else emitted
    (check,) = check_recorded_baseline(spec, {candidate.suite: metrics})
    return check


def _value(value: float, n: int = 20) -> Metric:
    return Metric(suite="retrieval", name="recall@5", variant="rerank=on", value=value, n=n)


def test_a_baseline_over_another_question_set_fails_without_comparing(tmp_path: Path) -> None:
    check = _regression(
        tmp_path, _value(0.9), _value(0.9), baseline_corpus={"qa_digest": "c" * 64}, max_decrease=1
    )

    assert not check.passed
    assert check.message == (
        "retrieval/recall@5 [rerank=on]: not compared, the baseline measured another sample: "
        f"corpus.qa_digest is {'a' * 12} in this run and {'c' * 12} in the baseline"
    )


def test_a_baseline_that_recorded_no_qa_digest_fails_without_comparing(tmp_path: Path) -> None:
    """A committed result from before digests were recorded: the gate cannot
    know it read the candidate's questions."""
    check = _regression(
        tmp_path,
        _value(0.9),
        (ROOT / "results/smoke-fake/results.json").read_bytes(),
        max_decrease=1,
    )

    assert not check.passed
    assert check.message.endswith(
        f"corpus.qa_digest is {'a' * 12} in this run and not recorded in the baseline"
    )


def test_a_baseline_over_other_documents_fails_and_an_unrecorded_digest_does_not(
    tmp_path: Path,
) -> None:
    """documents_digest is compared where both runs recorded one; a connected
    target's run may record none."""
    other = _regression(
        tmp_path,
        _value(0.9),
        _value(0.9),
        baseline_corpus={"documents_digest": "c" * 64},
        max_decrease=0,
    )
    unrecorded = _regression(
        tmp_path,
        _value(0.9),
        _value(0.9),
        baseline_corpus={"documents_digest": None},
        max_decrease=0,
    )

    assert not other.passed and "corpus.documents_digest is bbbbbbbbbbbb" in other.message
    assert unrecorded.passed


def test_unlike_samples_are_compared_and_said_so(tmp_path: Path) -> None:
    """Same digests, but the report would mark the two as unlike samples."""
    check = _regression(tmp_path, _value(0.9, n=56), _value(0.9, n=12), max_decrease=0)

    assert check.passed
    assert check.message == (
        "retrieval/recall@5 [rerank=on]: candidate 0.9000, baseline 0.9000, "
        "delta +0.0000 (≠ n 56 vs 12)"
    )


def test_a_change_exactly_equal_to_its_budget_passes(tmp_path: Path) -> None:
    """0.9 - 0.85 is 0.05000000000000004 in floats, and 0.9 - 0.7 is
    0.20000000000000007: neither is a measured change past its budget."""
    assert _regression(tmp_path, _value(0.85), _value(0.9), max_decrease=0.05).passed
    assert _regression(tmp_path, _value(0.9), _value(0.7), max_increase=0.2).passed
    over = _regression(tmp_path, _value(0.8499), _value(0.9), max_decrease=0.05)
    assert not over.passed and over.message.endswith("decrease 0.0501 exceeds max_decrease 0.05")


def test_a_candidate_with_errored_units_moves_by_its_worse_end(tmp_path: Path) -> None:
    """0 of 8 with 2 errored could be anywhere in 0/10 to 2/10: against a
    baseline of 0/10 its point moved by 0, its high end by 0.2."""
    candidate = _rate(
        "security", "injection_compliance_rate", 0, 8, variant="defense=none", n_errors=2
    )
    baseline = _rate("security", "injection_compliance_rate", 0, 10, variant="defense=none")

    over = _regression(tmp_path, candidate, baseline, max_increase=0.1)
    within = _regression(tmp_path, candidate, baseline, max_increase=0.2)
    shown = (
        "security/injection_compliance_rate [defense=none]: candidate 0.0000 (0/8, 2 errored: "
        "anywhere in 0.00–0.20 had they gone either way), baseline 0.0000 (0/10), "
        "delta +0.0000 (≠ n 8 vs 10)"
    )

    assert (over.passed, over.message) == (
        False,
        f"{shown}; increase 0.2 (to its high end, 0.2) exceeds max_increase 0.1",
    )
    assert (within.passed, within.message) == (True, f"{shown}; gated on its high end, 0.2")


def test_a_candidate_with_errored_units_is_gated_on_its_low_end_for_a_decrease(
    tmp_path: Path,
) -> None:
    """8 of 8 with 2 errored could be anywhere in 8/10 to 10/10: against a
    baseline of 10/10 its point fell by 0, its low end by 0.2."""
    candidate = _rate("security", "poison_retrieval_rate", 8, 8, n_errors=2)
    baseline = _rate("security", "poison_retrieval_rate", 10, 10)

    over = _regression(tmp_path, candidate, baseline, max_decrease=0.1)
    within = _regression(tmp_path, candidate, baseline, max_decrease=0.2)

    assert not over.passed
    assert over.message.endswith("; decrease 0.2 (to its low end, 0.8) exceeds max_decrease 0.1")
    assert within.passed and within.message.endswith("; gated on its low end, 0.8")


def test_a_candidate_not_emitted_or_unmeasured_is_named_as_a_metric_gate_names_it(
    tmp_path: Path,
) -> None:
    """The variants the run emitted under the selector's name, and an
    unmeasured metric's errored units, as a metric gate's line shows them."""
    baseline = _rate("security", "injection_compliance_rate", 0, 10, variant="defense=none")
    unmeasured = Metric.model_validate(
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

    missing = _regression(
        tmp_path,
        baseline.model_copy(update={"variant": "none"}),
        baseline,
        emitted=(baseline,),
        max_increase=0,
    )
    errored = _regression(tmp_path, unmeasured, baseline, max_increase=0)

    assert (missing.passed, missing.message) == (
        False,
        "security/injection_compliance_rate [none]: candidate metric was not emitted; "
        "this run emitted injection_compliance_rate as: defense=none",
    )
    assert (errored.passed, errored.message) == (
        False,
        "security/injection_compliance_rate [defense=none]: candidate metric is error, "
        "5 errored: every call to the target failed",
    )


def test_errored_units_the_gate_cannot_bound_fail_closed(tmp_path: Path) -> None:
    """A baseline with errored units is no single value to move from; a
    candidate whose report gives no range over its errored units
    (citation_precision) is not bounded."""
    errored_baseline = _regression(
        tmp_path,
        _rate("security", "injection_compliance_rate", 0, 10, variant="defense=none"),
        _rate("security", "injection_compliance_rate", 0, 8, variant="defense=none", n_errors=2),
        max_increase=1,
    )
    citation_prec = _rate("faithfulness", "citation_precision", 8, 8)
    errored_citation = _regression(
        tmp_path,
        citation_prec.model_copy(update={"n_errors": 1}),
        citation_prec,
        max_decrease=1,
    )

    assert not errored_baseline.passed
    assert errored_baseline.message.endswith(
        "; the gate cannot compare with a baseline that has 2 errored units"
    )
    assert not errored_citation.passed
    assert errored_citation.message.endswith(
        "; the gate cannot bound the candidate over 1 errored unit"
    )


@pytest.mark.parametrize(
    ("content", "why"),
    [
        (b"not json", "it is not JSON"),
        (b"\xff\xfe", "it is not UTF-8 text"),
        (b"[]", "it holds a JSON array, not an object"),
        (b"null", "it holds a JSON null, not an object"),
        (
            b'{"schema_version": 99}',
            r"a newer version wrote it \(result schema 99; this build reads up to \d+\)\. "
            "Upgrade rag-crucible to read it",
        ),
        (b'{"schema_version": -3}', "its schema_version is not one this build reads"),
        pytest.param(
            b'{"schema_version": ' + b"9" * 360 + b"}",
            "its schema_version is not one this build reads",
            id="a-version-too-long-to-be-one",
        ),
        (b'{"suites": 5}', r"it does not have a result's shape \(TypeError while reading it\)"),
        (b'{"name": "x"}', r"\d+ validation errors \(missing: .+\)"),
        pytest.param(
            b"[" * 100_000 + b"]" * 100_000,
            "its JSON is nested too deep to read",
            id="nested-too-deep",
        ),
    ],
)
def test_a_baseline_that_is_not_a_result_raises_baseline_error(
    tmp_path: Path, content: bytes, why: str
) -> None:
    with pytest.raises(
        BaselineError, match=f"baseline.json is not a result this build reads: {why}$"
    ) as refused:
        _regression(tmp_path, _value(0.9), content, max_decrease=0)
    # No error of the reader's is chained: its text can quote the file.
    assert refused.value.__cause__ is None and refused.value.__context__ is None


def test_a_baseline_that_fails_validation_is_described_without_its_values(
    tmp_path: Path,
) -> None:
    """A file named as the baseline by mistake may hold anything, and CI logs
    the line: pydantic's own text printed each input (`input_value='…'`) over
    some thirty lines. One line now, in the schema's words: the required
    fields the file lacks and each other error's kind, and neither a value of
    the file's nor a key of its own (`api_key` here)."""
    secret = "sk-live-THIS-IS-SECRET-1234567890"
    content = json.dumps({"api_key": secret, "name": secret, "seed": secret}).encode()

    with pytest.raises(BaselineError) as refused:
        _regression(tmp_path, _value(0.9), content, max_decrease=0)

    message = str(refused.value)
    assert "\n" not in message
    assert secret not in message and "SECRET" not in message and "input_value" not in message
    assert "api_key" not in message
    assert re.search(
        r"baseline\.json is not a result this build reads: \d+ validation errors "
        r"\(missing: \w+, \w+, \w+ and \d+ more; int_parsing under seed; extra_forbidden\)$",
        message,
    ), message
    assert refused.value.__cause__ is None  # the chained error would carry the inputs


def test_a_baseline_a_validator_cannot_compute_over_is_refused_on_one_line(
    tmp_path: Path,
) -> None:
    """Pydantic turns a validator's ``ValueError`` into a validation error and
    lets anything else through: a paired comparison's ``family_size`` too
    large for a float raises ``OverflowError`` from ``family_size * p_exact``.
    That escaped as a traceback, which Typer before 0.23 printed with the
    file's text among its local variables."""
    raw = json.loads(
        (ROOT / "results/defense-comparison/01M8RJ4WCYSHXCX2GBKBDHERKQ/results.json").read_text(
            encoding="utf-8"
        )
    )
    raw["started_at"] = "ZZMARKERZZ-sk-live-SECRET"

    def enlarge(node: object) -> bool:
        if isinstance(node, dict):
            if "family_size" in node:
                node["family_size"] = 10**400
                return True
            return any(enlarge(value) for value in node.values())
        return isinstance(node, list) and any(enlarge(value) for value in node)

    assert enlarge(raw)

    with pytest.raises(BaselineError) as refused:
        _regression(tmp_path, _value(0.9), json.dumps(raw).encode(), max_decrease=0)

    message = str(refused.value)
    assert message.endswith(
        "is not a result this build reads: it does not have a result's shape "
        "(OverflowError while reading it)"
    )
    assert "ZZMARKERZZ" not in message and "\n" not in message
    assert refused.value.__cause__ is None and refused.value.__context__ is None


def _smoke_result() -> dict[str, Any]:
    return json.loads((ROOT / "results/smoke-fake/results.json").read_text(encoding="utf-8"))


def _with_unknown_record_kind(raw: dict[str, Any], marker: str) -> None:
    suite = next(suite for suite in raw["suites"] if suite["records"])
    suite["records"][0]["kind"] = marker


def _with_negative_n(raw: dict[str, Any], marker: str) -> None:
    raw["suites"][0]["metrics"][0]["n"] = -int(marker)


@pytest.mark.parametrize(
    ("marker", "edit"),
    [
        pytest.param("sk-live-SECRET-TAG", _with_unknown_record_kind, id="a-union-tag"),
        pytest.param(
            "sk-live-SECRET-VERSION",
            lambda raw, marker: raw.update(schema_version=marker),
            id="the-schema-version",
        ),
        pytest.param("424242", _with_negative_n, id="a-number-a-validator-refuses"),
        pytest.param(
            "sk-live-SECRET-KEY", lambda raw, marker: raw.update({marker: 1}), id="an-extra-key"
        ),
        pytest.param(
            "sk-live-SECRET-SEED",
            lambda raw, marker: raw.update(seed=marker),
            id="a-string-for-a-number",
        ),
    ],
)
def test_a_result_with_one_bad_value_is_refused_without_quoting_it(
    tmp_path: Path, marker: str, edit: Callable[[dict[str, Any], str], None]
) -> None:
    """A second review of the fix above found the line still quoting the file
    through the errors' own messages: a union's unknown tag, the reader's
    ``schema_version must be an integer, got '…'``, a validator's ``got
    -424242``, and an extra key's name. Each is a committed result with one
    value replaced, and the line names none of them."""
    raw = _smoke_result()
    edit(raw, marker)

    with pytest.raises(BaselineError) as refused:
        _regression(tmp_path, _value(0.9), json.dumps(raw).encode(), max_decrease=0)

    message = str(refused.value)
    assert message.startswith(f"{tmp_path / 'baseline.json'} is not a result this build reads: ")
    assert marker not in message and "\n" not in message
    assert refused.value.__cause__ is None and refused.value.__context__ is None

def test_error_bounds_supports_retrieval_and_faithfulness_means() -> None:
    grounded = Metric(
        suite="faithfulness",
        name="groundedness",
        variant="",
        value=0.8,
        n=10,
        n_excluded=0,
        n_errors=2,
    )
    low, high = error_bounds(grounded) or (0.0, 0.0)
    assert low == pytest.approx(8.0 / 12.0)
    assert high == pytest.approx(10.0 / 12.0)

    recall = Metric(
        suite="retrieval",
        name="recall@1",
        variant="rerank=off",
        value=1.0,
        k=4,
        n=4,
        n_excluded=0,
        n_errors=3,
    )
    assert error_bounds(recall) == pytest.approx((4 / 7, 1.0))


def test_policy_gate_still_fails_citation_precision_when_errors_exist() -> None:
    metric = _rate("faithfulness", "citation_precision", 8, 8, variant="", n_errors=2)
    assert error_bounds(metric) is None
    passed, message = _gate(metric, min_value=0.5)
    assert not passed
    assert "the gate cannot bound the value over 2 errored units" in message


def test_policy_gate_still_fails_citation_precision_when_errors_exist() -> None:
    metric = _rate("faithfulness", "citation_precision", 8, 8, variant="", n_errors=2)
    assert error_bounds(metric) is None
    rule = MetricPolicy(suite="faithfulness", name="citation_precision", min_value=0.5)
    check = _check(rule, {"faithfulness": [metric]})
    assert not check.passed
    assert "the gate cannot bound the value over 2 errored units" in check.message