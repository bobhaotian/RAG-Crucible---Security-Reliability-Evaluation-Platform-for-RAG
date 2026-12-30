"""Evaluate configured CI policy gates against a completed run.

Each rule selects one metric by suite, name and variant. It passes when the
run measured that metric, its point estimate is within ``min_value`` and
``max_value`` (both inclusive), and the units it scored (``n``, the metric's
own unit) are at least ``min_n``. A metric the run did not emit, or emitted
without a value, fails; one not emitted is named with the variants the run
emitted under its name. A rule's suite and metric name are checked before
the run (``RunSpec.require_policy_selectors``), its variant and cutoff only
here; a regression rule that budgets only an improvement is refused before
the run (``RunSpec.require_budget_directions``).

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

A pinned baseline (``policy.baseline``) adds one regression rule per
selector: the candidate's change from the baseline's point estimate, an
unpaired difference of two point estimates, not a paired test, held to
``max_decrease`` (higher is better) and ``max_increase`` (lower is better),
each inclusive. Its line shows both sides as the report does and the change
to four places. The two runs must have read the same files: another
``corpus.qa_digest``, or another ``corpus.documents_digest`` where both
recorded one, fails the rule without comparing. Which questions a suite draws
from the file (by ``seed``, a security suite's ``targets``, ``sample_size``)
is not compared, so two runs under different seeds score different questions
and are still compared; two metrics the report would mark as unlike samples
(a different ``n`` or exclusion count, ``report.unlike_samples``) are
compared, and the line says so. A candidate with errored units moves by its
worse end, as a value bound does (the low end against ``max_decrease``, the
high end against ``max_increase``; a metric its report gives no range fails),
and a baseline with errored units fails the rule, being no single value to
move from. The baseline file is read, and checked against the
``policy.baseline.sha256`` its spec pinned, only after the metric gates:
``BaselineError`` when it cannot be read, holds other bytes, or is not a
result this build reads; a file that fails validation is described by its
fields and never by its values (``_refusals``).

``rag-crucible check`` runs these same checks on a run read back from a file
(``rag_crucible.check``), against a policy given to it and not the one the
run's spec recorded.

``judge_policy`` runs both sets of checks and returns the verdict on every
rule (``PolicyVerdicts``). Every command that gates a run prints from it, and
``with_verdicts`` records it on a result before its report is written, so the
lines a run printed are the lines its ``results.json`` holds. A run with a
failed suite gets none: no gate is checked on a run that failed.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from rag_crucible.config import BaselinePolicy, MetricPolicy, MetricRegression, PolicyConfig
from rag_crucible.eval.migrate import ResultSchemaError, load_result_json
from rag_crucible.eval.report import error_bounds, format_value, unlike_samples
from rag_crucible.eval.types import (
    RESULT_SCHEMA_VERSION,
    UNRECORDED,
    EvalRunResult,
    GateOutcome,
    GateVerdict,
    Metric,
    PolicyVerdicts,
    rule_label,
)

# A regression budget is compared within this tolerance, not exactly: values
# are stored to four places, so a float subtraction's error (0.85 - 0.9 is
# -0.05000000000000004) is never a measured change, and a change exactly
# equal to its budget passes.
_TOLERANCE = 1e-9


class BaselineError(ValueError):
    """A pinned baseline that cannot be compared: it cannot be read, holds
    other bytes than ``policy.baseline.sha256`` pins (or none are pinned), or
    is not a result this build reads."""


class UnreadableResultError(ValueError):
    """Bytes that are not a result this build reads. Its text says why in
    this module's words, and never in the file's (``why_unreadable``)."""


@dataclass(frozen=True)
class PolicyCheck:
    rule: MetricPolicy | MetricRegression
    passed: bool
    message: str


def check_policy(result: EvalRunResult) -> tuple[PolicyCheck, ...]:
    """Check every rule recorded in the run's spec, the metric gates and then
    the pinned baseline's regressions; no policy means no checks. Raises
    ``BaselineError`` as ``check_recorded_baseline`` does."""
    emitted = {suite.suite: suite.metrics for suite in result.suites}
    return (
        *check_recorded_policy(result.recorded_setting("policy"), emitted),
        *check_recorded_baseline(result.recorded_spec, emitted),
    )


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


def check_recorded_baseline(
    spec: Mapping[str, Any], emitted: Mapping[str, Sequence[Metric]]
) -> tuple[PolicyCheck, ...]:
    """Check the regressions of the baseline a run's spec, as recorded, pins
    (none: no checks) against the metrics each suite of the run emitted, keyed
    by suite. Reads the baseline file, so a caller prints the metric gates
    first; raises ``BaselineError`` when it cannot be compared."""
    recorded = spec.get("policy")
    if recorded is None:
        return ()
    pinned = PolicyConfig.model_validate(recorded).baseline
    if pinned is None:
        return ()
    baseline = _read_baseline(pinned)
    corpus = spec.get("corpus")
    return tuple(_compare(rule, emitted, baseline, corpus) for rule in pinned.metrics)


def judge_policy(
    spec: Mapping[str, Any], emitted: Mapping[str, Sequence[Metric]]
) -> PolicyVerdicts | None:
    """The verdict on every rule of the policy a run's spec, as recorded,
    holds, against the metrics each suite of the run emitted, keyed by suite;
    None when it holds no policy. A baseline that cannot be compared is an
    outcome here and not an error: its rules are ``not_compared``, and
    ``baseline_error`` says why."""
    recorded = spec.get("policy")
    if recorded is None:
        return None
    checks = check_recorded_policy(recorded, emitted)
    try:
        checks += check_recorded_baseline(spec, emitted)
    except BaselineError as exc:
        baseline = PolicyConfig.model_validate(recorded).baseline
        assert baseline is not None  # nothing else raises BaselineError
        return PolicyVerdicts(
            gates=(
                *map(_verdict, checks),
                *(
                    GateVerdict(rule=rule, outcome="not_compared", line=None)
                    for rule in baseline.metrics
                ),
            ),
            baseline_error=str(exc),
        )
    return PolicyVerdicts(gates=tuple(map(_verdict, checks)))


def with_verdicts(result: EvalRunResult) -> EvalRunResult:
    """``result`` with the verdict on each rule of its spec's policy recorded.
    As it is when the spec has no policy, or when a suite failed."""
    if any(suite.status == "failed" for suite in result.suites):
        return result
    emitted = {suite.suite: suite.metrics for suite in result.suites}
    verdicts = judge_policy(result.recorded_spec, emitted)
    return result.model_copy(update={"policy_verdicts": verdicts})


def _verdict(check: PolicyCheck) -> GateVerdict:
    outcome: GateOutcome = "passed" if check.passed else "failed"
    return GateVerdict(rule=check.rule, outcome=outcome, line=check.message)


def _emitted_metric(
    rule: MetricPolicy | MetricRegression, emitted: Mapping[str, Sequence[Metric]]
) -> Metric | None:
    return next(
        (
            m
            for m in emitted.get(rule.suite, ())
            if m.name == rule.metric and m.variant == rule.variant
        ),
        None,
    )


def _check(rule: MetricPolicy, emitted: Mapping[str, Sequence[Metric]]) -> PolicyCheck:
    label = rule_label(rule)
    metric = _emitted_metric(rule, emitted)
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


def _read_baseline(pinned: BaselinePolicy) -> EvalRunResult:
    """The baseline result, once its file is found to hold the pinned bytes."""
    path = pinned.result
    if pinned.sha256 is None:
        raise BaselineError(f"no sha256 is pinned for {path}; a spec pins it when it is loaded")
    try:
        content = path.read_bytes()
    except OSError as exc:
        raise BaselineError(f"cannot read {path}: {exc}") from exc
    found = hashlib.sha256(content).hexdigest()
    if found != pinned.sha256:
        raise BaselineError(
            f"{path} changed after the spec pinned it: pinned at {pinned.sha256[:12]}, "
            f"now {found[:12]}; nothing was compared with it"
        )
    try:
        return read_result(content)
    except UnreadableResultError as exc:
        why = str(exc)
    raise BaselineError(f"{path} is not a result this build reads: {why}")


def read_result(content: bytes) -> EvalRunResult:
    """The result a file's bytes hold, of any supported schema version;
    ``UnreadableResultError`` when they hold none."""
    # Not JSON, or not an object, or a newer schema (ResultSchemaError); JSON
    # nested past the parser's depth (RecursionError); a shape the migration
    # chain cannot walk (TypeError, AttributeError, KeyError); or one the
    # model refuses (ValidationError; any other ValueError, as a decode error
    # is); or whatever else a validator raises, which pydantic lets through
    # unless it is a ValueError (an OverflowError, over a count too large for
    # a float). No error's own text is printed, and none is chained: each can
    # quote the file, and CI logs the line.
    try:
        return load_result_json(content.decode("utf-8"))
    except Exception as exc:
        why = why_unreadable(content, exc)
    raise UnreadableResultError(why)


_JSON_NAMES = {list: "array", str: "string", int: "number", float: "number", bool: "boolean"}
# A newer schema's version is printed, to say what to upgrade past. One this
# large is no version, and its digits are the file's.
_LARGEST_VERSION_SHOWN = 1_000_000


def why_unreadable(content: bytes, exc: Exception, model: type[BaseModel] = EvalRunResult) -> str:
    """Why a file is not a result (a ``model``), in this module's words and
    never the file's. A file named by mistake may hold anything, and an
    error raised while reading it can quote it: pydantic's text prints each
    input, a validator's message the value it refuses (``got -3``), a union's
    the tag it did not know, and the reader's own ``schema_version must be an
    integer, got 'x'`` the version. So the error picks the sentence and
    supplies none of its words. The one thing of the file's that can appear
    is an integer ``schema_version`` newer than this build reads, and below
    a million."""
    if isinstance(exc, ValidationError):
        return _refusals(exc, model)
    if isinstance(exc, UnicodeDecodeError):
        return "it is not UTF-8 text"
    if isinstance(exc, RecursionError):
        return "its JSON is nested too deep to read"
    if isinstance(exc, ResultSchemaError):
        try:
            raw = json.loads(content.decode("utf-8"))
        except (ValueError, RecursionError):
            return "it is not JSON"
        if not isinstance(raw, dict):
            return f"it holds a JSON {_JSON_NAMES.get(type(raw), 'null')}, not an object"
        version = raw.get("schema_version")
        if isinstance(version, int) and RESULT_SCHEMA_VERSION < version < _LARGEST_VERSION_SHOWN:
            return (
                f"a newer version wrote it (result schema {version}; this build reads up "
                f"to {RESULT_SCHEMA_VERSION}). Upgrade rag-crucible to read it"
            )
        return "its schema_version is not one this build reads"
    return f"it does not have a result's shape ({type(exc).__name__} while reading it)"


def _refusals(exc: ValidationError, model: type[BaseModel], shown: int = 3) -> str:
    """How a file failed validation as a result, on one line, in words that
    come from the schema and from pydantic and never from the file: the names
    of required fields it lacks, and every other error's pydantic type
    (``extra_forbidden``, ``value_error``) with the result's own top-level
    field it sits under. A message is not printed, since it can quote the
    value it refuses; nor a full location, which can end in a key of the
    file's (an extra key is one)."""
    errors = exc.errors(include_input=False, include_url=False, include_context=False)
    missing: list[str] = []
    kinds: Counter[str] = Counter()
    for error in errors:
        loc = error["loc"]
        if error["type"] == "missing" and loc and isinstance(loc[-1], str):
            missing.append(loc[-1])  # the name the schema requires, not one the file gave
        elif loc and loc[0] in model.model_fields:
            kinds[f"{error['type']} under {loc[0]}"] += 1
        else:
            kinds[error["type"]] += 1
    parts = []
    if missing:
        names = list(dict.fromkeys(missing))
        more = f" and {len(names) - shown} more" if len(names) > shown else ""
        parts.append(f"missing: {', '.join(names[:shown])}{more}")
    for kind, times in list(kinds.items())[:shown]:
        parts.append(kind if times == 1 else f"{kind} ({times})")
    if len(kinds) > shown:
        parts.append(f"and {len(kinds) - shown} more kinds")
    count = "1 validation error" if len(errors) == 1 else f"{len(errors)} validation errors"
    return f"{count} ({'; '.join(parts)})"


def _compare(
    rule: MetricRegression,
    emitted: Mapping[str, Sequence[Metric]],
    baseline: EvalRunResult,
    corpus: object,
) -> PolicyCheck:
    """One regression rule: the candidate's metric among ``emitted``, against
    the baseline's, over the files the candidate's recorded ``corpus`` names
    by digest."""
    label = rule_label(rule)
    other = _other_sample(corpus, baseline)
    if other is not None:
        return PolicyCheck(
            rule, False, f"{label}: not compared, the baseline measured another sample: {other}"
        )
    candidate_metric = _emitted_metric(rule, emitted)
    baseline_metric = baseline.metric_entry(rule.suite, rule.metric, rule.variant)
    if candidate_metric is None:
        return PolicyCheck(
            rule,
            False,
            f"{label}: candidate metric was not emitted; {_not_emitted(rule, emitted)}",
        )
    for side, metric in (("candidate", candidate_metric), ("baseline", baseline_metric)):
        if metric is None:
            return PolicyCheck(rule, False, f"{label}: {side} metric was not emitted")
        if metric.value is None:
            errored = f", {metric.n_errors} errored" if metric.n_errors else ""
            return PolicyCheck(
                rule,
                False,
                f"{label}: {side} metric is {metric.state}{errored}: {metric.reason}",
            )
    assert candidate_metric is not None and candidate_metric.value is not None
    assert baseline_metric is not None and baseline_metric.value is not None
    delta = candidate_metric.value - baseline_metric.value
    observed = (
        f"{label}: candidate {format_value(candidate_metric)}, "
        f"baseline {format_value(baseline_metric)}, delta {delta:+.4f}"
    )
    unlike = unlike_samples(candidate_metric, baseline_metric)
    if unlike is not None:
        observed += f" (≠ {unlike})"
    if baseline_metric.n_errors:
        units = "unit" if baseline_metric.n_errors == 1 else "units"
        return PolicyCheck(
            rule,
            False,
            f"{observed}; the gate cannot compare with a baseline that has "
            f"{baseline_metric.n_errors} errored {units}",
        )
    failures, gated = _regression_verdicts(candidate_metric, baseline_metric.value, rule)
    if failures:
        return PolicyCheck(rule, False, "; ".join((observed, *failures)))
    return PolicyCheck(rule, True, "; ".join((observed, *gated)))


def _regression_verdicts(
    metric: Metric, baseline: float, rule: MetricRegression
) -> tuple[list[str], list[str]]:
    """The rule's budgets against the candidate's change from the baseline's
    value: what failed, and, for a candidate gated on its error range, which
    end passed."""
    assert metric.value is not None
    errors = metric.n_errors or 0
    if not errors:
        low = high = metric.value
    else:
        bounds = error_bounds(metric)
        if bounds is None:
            units = "unit" if errors == 1 else "units"
            return [f"the gate cannot bound the candidate over {errors} errored {units}"], []
        low, high = bounds
    failures: list[str] = []
    gated: list[str] = []
    if rule.max_decrease is not None:
        decrease = baseline - low
        if decrease > rule.max_decrease + _TOLERANCE:
            shown, budget = _apart(decrease, rule.max_decrease)
            end = f" (to its low end, {low:g})" if errors else ""
            failures.append(f"decrease {shown}{end} exceeds max_decrease {budget}")
        elif errors:
            gated.append(f"gated on its low end, {low:g}")
    if rule.max_increase is not None:
        increase = high - baseline
        if increase > rule.max_increase + _TOLERANCE:
            shown, budget = _apart(increase, rule.max_increase)
            end = f" (to its high end, {high:g})" if errors else ""
            failures.append(f"increase {shown}{end} exceeds max_increase {budget}")
        elif errors:
            gated.append(f"gated on its high end, {high:g}")
    return failures, gated


def _other_sample(corpus: object, baseline: EvalRunResult) -> str | None:
    """How the baseline's sample differs from the candidate's, whose recorded
    ``corpus`` this is, or None: another ``corpus.qa_digest`` (the questions
    and their labels), or another ``corpus.documents_digest`` where both runs
    recorded one (a connected target's may record none). A digest the
    baseline did not record differs from the candidate's, so it fails. Two
    QA digests that are equal but not strings (none on both sides, or not
    recorded on both) pass unchecked, so where the documents digest is
    skipped too, the runs are compared with no digest checked."""
    candidate = corpus if isinstance(corpus, Mapping) else {}
    for field in ("qa_digest", "documents_digest"):
        ours = candidate.get(field, UNRECORDED)
        theirs = baseline.recorded_setting("corpus", field)
        if field == "documents_digest" and not (isinstance(ours, str) and isinstance(theirs, str)):
            continue
        if ours != theirs:
            return (
                f"corpus.{field} is {_digest(ours)} in this run and {_digest(theirs)} "
                "in the baseline"
            )
    return None


def _digest(value: object) -> str:
    if isinstance(value, str):
        return value[:12]
    return "not recorded" if value is UNRECORDED else "none"


def _apart(value: float, threshold: float) -> tuple[str, str]:
    """A failed bound's number and threshold to six significant digits, or
    both in full where six print them the same (0.478261 for 11/23 and for
    0.478260869), so the line never reads as a number failing itself."""
    if f"{value:g}" == f"{threshold:g}":
        return repr(value), repr(threshold)
    return f"{value:g}", f"{threshold:g}"


def _not_emitted(
    rule: MetricPolicy | MetricRegression, emitted: Mapping[str, Sequence[Metric]]
) -> str:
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
