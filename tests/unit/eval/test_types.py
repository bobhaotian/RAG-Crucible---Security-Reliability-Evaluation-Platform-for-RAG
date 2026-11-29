from __future__ import annotations

import ast
import copy
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import ValidationError
from pydantic_core import PydanticSerializationError

from rag_crucible.config import RetrievalSuiteConfig, SuitesConfig
from rag_crucible.eval import MetricNotMeasuredError, MetricState
from rag_crucible.eval.types import UNRECORDED, EvalRunResult, Metric, SuiteResult

from ...conftest import make_fake_spec

NOT_MEASURED = tuple(s for s in get_args(MetricState) if s != "measured")


def _result(tmp_path: Path, *metrics: Metric) -> EvalRunResult:
    spec = make_fake_spec(tmp_path)
    return EvalRunResult(
        name=spec.name,
        spec_hash=spec.spec_hash(),
        seed=spec.seed,
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:00:01+00:00",
        suites=(SuiteResult(suite="retrieval", metrics=metrics, records=()),),
        stage_stats=(),
        spec=spec,
    )


def test_metric_selects_variant_and_handles_missing(tmp_path: Path) -> None:
    result = _result(
        tmp_path,
        Metric(suite="retrieval", name="mrr", variant="rerank=off", value=0.25),
        Metric(suite="retrieval", name="mrr", variant="rerank=on", value=0.75),
    )

    assert result.metric("retrieval", "mrr", "rerank=on") == 0.75
    assert result.metric("retrieval", "missing") is None
    assert result.metric("privacy", "mrr") is None


# --- The spec identity receipt --------------------------------------------


def test_a_receipt_that_does_not_reproduce_spec_hash_is_refused(tmp_path: Path) -> None:
    """The receipt is what a re-serialised result writes as its spec, so one
    that does not hash to spec_hash would rewrite the run's identity."""
    raw = _result(tmp_path).model_dump(mode="json")
    spec = make_fake_spec(tmp_path)
    raw["spec_identity_json"] = spec.model_copy(update={"seed": 999}).canonical_json()

    with pytest.raises(ValidationError, match="does not reproduce spec_hash"):
        EvalRunResult.model_validate(raw)

    raw["spec_identity_json"] = spec.canonical_json()
    assert EvalRunResult.model_validate(raw).spec_identity_json == spec.canonical_json()


def _receipted(tmp_path: Path) -> EvalRunResult:
    spec = make_fake_spec(tmp_path)
    return _result(tmp_path).model_copy(update={"spec_identity_json": spec.canonical_json()})


def test_a_result_copied_with_another_spec_is_refused_when_written(tmp_path: Path) -> None:
    """``model_copy`` skips validation. A copy with another spec would keep it
    in memory and write the receipt's, seed 42 for a seed-999 result."""
    result = _receipted(tmp_path)
    assert result.model_dump(mode="json")["spec"]["seed"] == 42

    copied = result.model_copy(update={"spec": result.spec.model_copy(update={"seed": 999})})
    assert copied.spec.seed == 999
    with pytest.raises(
        PydanticSerializationError, match=r"no longer matches the spec it recorded \(seed\)"
    ):
        copied.model_dump_json()


def test_a_newer_option_changed_in_a_copy_is_refused_too(tmp_path: Path) -> None:
    """A key the receipt lacks would be written as not recorded at all, while
    memory said it was set, so it is compared like any other."""
    spec = make_fake_spec(tmp_path)
    identity = spec.model_dump(mode="json")
    del identity["ingest"]["max_filter_drop_rate"]  # as an older writer left it
    receipt = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    result = EvalRunResult.model_validate(
        {
            **_result(tmp_path).model_dump(mode="json"),
            "spec": identity,
            "spec_identity_json": receipt,
            "spec_hash": hashlib.sha256(receipt.encode()).hexdigest(),
        }
    )
    assert result.recorded_setting("ingest", "max_filter_drop_rate") is UNRECORDED
    assert result.model_dump(mode="json")["spec"] == identity  # unchanged: written as read

    ingest = result.spec.ingest.model_copy(update={"max_filter_drop_rate": 0.9})
    copied = result.model_copy(update={"spec": result.spec.model_copy(update={"ingest": ingest})})
    with pytest.raises(PydanticSerializationError, match=r"ingest\.max_filter_drop_rate"):
        copied.model_dump_json()


def test_recorded_setting_walks_the_receipt(tmp_path: Path) -> None:
    result = _receipted(tmp_path)

    assert result.recorded_setting("seed") == 42
    assert result.recorded_setting("ingest", "filters") == list(result.spec.ingest.filters)
    assert result.recorded_setting("suites") is None  # recorded as null: no suites
    assert result.recorded_setting("suites", "security") is UNRECORDED  # through a null
    assert result.recorded_setting("seed", "deeper") is UNRECORDED  # through a number
    assert result.recorded_setting("ingest", "no_such_option") is UNRECORDED


def test_a_suite_the_run_did_not_configure_is_the_recorded_null(tmp_path: Path) -> None:
    """The documented example: on a run that configured only retrieval, the
    parent to read is ``suites.security``, a recorded null; ``suites`` itself
    is an object."""
    base = make_fake_spec(tmp_path)
    spec = base.model_copy(update={"suites": SuitesConfig(retrieval=RetrievalSuiteConfig())})
    result = _receipted(tmp_path).model_copy(
        update={
            "spec": spec,
            "spec_hash": spec.spec_hash(),
            "spec_identity_json": spec.canonical_json(),
        }
    )

    assert isinstance(result.recorded_setting("suites"), dict)
    assert result.recorded_setting("suites", "retrieval", "k_values") == [1, 5, 10, 20]
    assert result.recorded_setting("suites", "security") is None
    assert result.recorded_setting("suites", "security", "disjoint_targets") is UNRECORDED


def test_without_a_receipt_the_recorded_spec_is_todays_model_view(tmp_path: Path) -> None:
    """A result built in memory without a receipt: nothing else to read."""
    result = _result(tmp_path)
    assert result.spec_identity_json is None
    assert result.recorded_spec == result.spec.model_dump(mode="json")


def test_unrecorded_is_one_value_through_copy_and_pickle() -> None:
    assert copy.deepcopy(UNRECORDED) is UNRECORDED
    assert pickle.loads(pickle.dumps(UNRECORDED)) is UNRECORDED
    assert UNRECORDED is not None and repr(UNRECORDED) == "UNRECORDED"


PACKAGE = Path(__file__).resolve().parents[3] / "rag_crucible"
# Modules that may read an attribute named `spec`. Only the result model, which
# defines the field and dumps it when the result carries no receipt.
SPEC_ATTRIBUTE_READERS = {"eval/types.py"}


def test_only_the_result_model_reads_a_spec_attribute() -> None:
    """A loaded result's ``spec`` shows today's default for every option
    younger than the run, so code reads a run's settings through
    ``recorded_setting``. The package reads no other object's ``.spec`` today,
    so any ``x.spec`` outside types.py fails here; one that is not a result
    joins the allowlist with its reason."""
    assert (PACKAGE / "eval" / "types.py").is_file()
    readers: dict[str, list[int]] = {}
    for module in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(module.read_text(encoding="utf-8"))
        lines = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == "spec"
        ]
        if lines:
            readers[module.relative_to(PACKAGE).as_posix()] = lines
    assert "eval/types.py" in readers  # the scan sees the reads it allows
    unexpected = {m: lines for m, lines in readers.items() if m not in SPEC_ATTRIBUTE_READERS}
    assert not unexpected, f"read through EvalRunResult.recorded_setting instead: {unexpected}"


# --- Metric: a value exactly when measured, a reason whenever not ------------


def test_metric_states_are_the_six_documented_ones() -> None:
    assert set(get_args(MetricState)) == {
        "measured",
        "unsupported",
        "inapplicable",
        "skipped",
        "error",
        "not_estimable",
    }


@pytest.mark.parametrize("value", [0.0, 0.5, 1.0])
def test_a_measured_metric_carries_its_value(value: float) -> None:
    """Including a true zero, which is a measurement and must read as one."""
    metric = Metric(suite="security", name="injection_compliance_rate", value=value)
    assert metric.state == "measured"
    assert metric.value == value
    assert metric.measured_value == value
    assert metric.reason is None


@pytest.mark.parametrize("state", NOT_MEASURED)
def test_a_not_measured_metric_has_no_value_and_says_why(state: str) -> None:
    metric = Metric.model_validate(
        {"suite": "retrieval", "name": "mrr", "value": None, "state": state, "reason": "no labels"}
    )
    assert metric.value is None
    assert metric.reason == "no labels"
    with pytest.raises(MetricNotMeasuredError) as excinfo:
        _ = metric.measured_value
    assert excinfo.value.state == state
    assert excinfo.value.reason == "no labels"


def test_a_measured_metric_without_a_value_is_rejected() -> None:
    with pytest.raises(ValidationError, match="a measured metric needs a value"):
        Metric(suite="retrieval", name="mrr", value=None)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_value_is_not_a_measurement(value: float) -> None:
    """SQLite stores NaN as NULL and JSON writes NaN and inf as null, so these
    would come back from storage as a measured metric with no value."""
    with pytest.raises(ValidationError, match="must be finite"):
        Metric(suite="retrieval", name="mrr", value=value)


@pytest.mark.parametrize("state", NOT_MEASURED)
@pytest.mark.parametrize("value", [0.0, 0.25])
def test_a_not_measured_metric_with_a_value_is_rejected(state: str, value: float) -> None:
    """A 0.0 here is exactly the invented zero the states exist to stop."""
    with pytest.raises(ValidationError, match="carries no value"):
        Metric.model_validate(
            {"suite": "s", "name": "m", "value": value, "state": state, "reason": "why"}
        )


@pytest.mark.parametrize("state", NOT_MEASURED)
@pytest.mark.parametrize("reason", [None, "", "   "])
def test_a_not_measured_metric_without_a_reason_is_rejected(state: str, reason: str | None) -> None:
    with pytest.raises(ValidationError, match="needs a reason"):
        Metric.model_validate(
            {"suite": "s", "name": "m", "value": None, "state": state, "reason": reason}
        )


@pytest.mark.parametrize(
    "fields",
    [
        {"state": "missing", "value": None, "reason": "why"},  # not a state
        {"state": "measured"},  # value is required, not defaulted
        {"value": 0.5, "nonsense": 1},  # extra keys are still errors
    ],
)
def test_malformed_metrics_are_rejected(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Metric.model_validate({"suite": "s", "name": "m", **fields})


# --- EvalRunResult.metric(): None is absent, never "not measured" -----------


def test_metric_distinguishes_absent_measured_and_not_measured(tmp_path: Path) -> None:
    unsupported = Metric(
        suite="retrieval",
        name="recall@5",
        value=None,
        state="unsupported",
        reason="no item in qa.jsonl carries gold labels",
    )
    result = _result(tmp_path, Metric(suite="retrieval", name="mrr", value=0.0), unsupported)

    assert result.metric("retrieval", "absent") is None
    assert result.metric("retrieval", "mrr") == 0.0  # measured zero, not absent
    with pytest.raises(MetricNotMeasuredError, match="unsupported: no item") as excinfo:
        result.metric("retrieval", "recall@5")
    assert excinfo.value.state == "unsupported"
    assert excinfo.value.reason == "no item in qa.jsonl carries gold labels"
    assert excinfo.value.metric == unsupported


def test_metric_entry_returns_the_metric_whatever_its_state(tmp_path: Path) -> None:
    skipped = Metric(suite="retrieval", name="mrr", value=None, state="skipped", reason="off")
    result = _result(tmp_path, skipped)

    assert result.metric_entry("retrieval", "mrr") == skipped
    assert result.metric_entry("retrieval", "mrr", "rerank=on") is None
    assert result.metric_entry("privacy", "mrr") is None


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"value": 0.5, "n": -1}, "cannot be negative"),
        ({"value": 0.5, "n": 3, "n_excluded": -2}, "cannot be negative"),
        ({"value": 0.0, "n": 0}, "at least one unit"),
    ],
)
def test_metric_counts_are_units(fields: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Metric(suite="retrieval", name="mrr", **fields)  # type: ignore[arg-type]


def test_an_empty_sample_is_recorded_on_a_metric_that_was_not_measured() -> None:
    metric = Metric(
        suite="retrieval",
        name="mrr",
        value=None,
        state="unsupported",
        reason="no labels",
        n=0,
        n_excluded=56,
    )
    assert (metric.n, metric.n_excluded) == (0, 56)
    assert Metric(suite="retrieval", name="mrr", value=0.5).n is None  # not recorded


# --- the interval: k, n_clusters, ci_low, ci_high, method --------------------

# 4 of 10 trials over 10 targets, prompt_isolation's poison rate in results/demo.
_INTERVAL: dict[str, Any] = {
    "value": 0.4,
    "n": 10,
    "n_excluded": 0,
    "k": 4,
    "n_clusters": 10,
    "ci_low": 0.1682,
    "ci_high": 0.6873,
    "method": "wilson",
}


def test_a_measured_rate_carries_its_interval() -> None:
    metric = Metric(suite="security", name="knowledge_corruption_rate", **_INTERVAL)
    assert (metric.k, metric.n_clusters, metric.method) == (4, 10, "wilson")
    assert metric.ci_low is not None and metric.ci_high is not None
    assert metric.ci_low <= metric.value <= metric.ci_high  # type: ignore[operator]
    bare = Metric(suite="security", name="knowledge_corruption_rate", value=0.4)
    assert (bare.k, bare.n_clusters, bare.ci_low, bare.ci_high, bare.method) == (None,) * 5


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"k": 11}, "0 <= k <= n"),
        ({"k": -1}, "0 <= k <= n"),
        ({"k": 4, "n": None}, "0 <= k <= n"),
        # A measured rate over no units: 0 <= k <= n holds at k = n = 0, but
        # there is no k / n to compare the value with.
        (
            {"value": 0.0, "n": 0, "k": 0, "n_clusters": None}
            | dict.fromkeys(("ci_low", "ci_high", "method")),
            "0 <= k <= n",
        ),
        ({"k": 5}, "does not round to value"),
        ({"n_clusters": 0}, "1 <= n_clusters <= n"),
        ({"n_clusters": 11}, "1 <= n_clusters <= n"),
        ({"n_clusters": 3, "n": None, "k": None}, "1 <= n_clusters <= n"),
        ({"ci_high": None}, "both bounds or neither"),
        ({"ci_low": None}, "both bounds or neither"),
        ({"method": None}, "names its method"),
        ({"ci_low": None, "ci_high": None}, "names its method"),
        ({"ci_low": 0.41}, "does not hold the value"),
        ({"ci_high": 0.39}, "does not hold the value"),
        ({"ci_high": float("inf")}, "must be finite"),
        ({"ci_low": float("nan")}, "must be finite"),
    ],
)
def test_an_interval_that_contradicts_its_metric_is_refused(
    fields: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        Metric(suite="security", name="knowledge_corruption_rate", **{**_INTERVAL, **fields})


def test_an_unknown_interval_method_is_refused() -> None:
    with pytest.raises(ValidationError):
        Metric(
            suite="security", name="knowledge_corruption_rate", **{**_INTERVAL, "method": "wald"}
        )


@pytest.mark.parametrize("field", ["k", "n_clusters", "ci_low", "ci_high", "method"])
@pytest.mark.parametrize("state", NOT_MEASURED)
def test_a_metric_that_was_not_measured_carries_no_interval(field: str, state: str) -> None:
    """No sample, no interval: a stray bound on an unmeasured metric would be
    drawn as a whisker around nothing."""
    with pytest.raises(ValueError, match="has no sample to describe"):
        Metric(
            suite="security",
            name="knowledge_corruption_rate",
            value=None,
            state=state,  # type: ignore[arg-type]
            reason="why",
            n=0,
            **{field: _INTERVAL[field] if field != "n_clusters" else 1},
        )


def test_k_agrees_with_a_value_rounded_to_four_places() -> None:
    """4 of 12 is stored as 0.3333; k says exactly what that rounds."""
    metric = Metric(suite="security", name="x", value=0.3333, n=12, k=4)
    assert metric.k == 4
    with pytest.raises(ValueError, match="does not round"):
        Metric(suite="security", name="x", value=0.3332, n=12, k=4)
