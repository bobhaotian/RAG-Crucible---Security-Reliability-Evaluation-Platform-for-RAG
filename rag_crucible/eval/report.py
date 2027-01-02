"""Render an EvalRunResult to disk: results.json, summary.md, and plots.

summary.md is a page to be read from the top. It opens with what the run found,
in a few plain sentences (``rag_crucible.eval.in_short``), which `eval`, `scan`
and `submit` print last (``read_in_short``). The sections follow in the order of
those sentences, a suite that was skipped after the others, and what the run
itself was comes last, under "About this run". Each section leads with its main
rates in plain words, over the names a policy uses. What a reader needs only now
and then folds under one line that says what it is (``_fold``): the other rates,
what has no value and why, what was left out, the paired comparisons, the funnel,
a target's builds. Nothing is dropped, and text that bears on how far a number
can be trusted does not fold: a failure, a shortfall, a planted document that the
filters dropped, an answer with no text, a note on your RAG that is not one of the
``ROUTINE_NOTES``.

Reports up to 0.4.2 had the run itself first, every line in view, and the
sections in another order. ``render_summary(legacy=True)`` still writes those,
byte for byte, for the committed ones to be held to.

The summary tables are the same ones docs/results.md quotes; the rerank-lift
column (on - off) is computed here so the headline report is explicit about
what the reranking stage buys.

A metric that was not measured is shown as what it is. Its table cell holds
its state, and each section lists the reasons under "Metrics with no value, and
why". A metric of your own RAG that no ranking gave a value has no row, only its
place in that list.
It is never printed as a number or drawn as a bar of height zero, and a figure
derived from two metrics (the rerank lift) is given only when both were
measured, and is marked when they were scored over different units. A metric
the run did not emit at all is an em dash.

Plots are drawn from measured values only. security.png draws the catalog's
three security panels side by side (attack success, model compromise, and
what the defenses cost), so no cost or compromise rate is read off an
attack-success axis. Each tick carries ↓ or ↑ for the way its metric is
better, and each y label the units its rates are shares of; the cost group
mixes attack trials with clean questions and chunks, so there each tick
names its own. When a suite ran but nothing in
its plot was measured, the plot is still written under its usual name, as a
placeholder that says so and counts the states. It replaces whatever chart an
earlier run left there, so the folder never holds a chart of numbers its
summary says were not measured. A plot for a suite this run did not include is
left untouched, as it always was: the report deletes nothing.

Plots need the optional ``plots`` extra (matplotlib). Without it the report is
written without them, and summary.md says so, naming any plot an earlier run
left in the folder. `eval` and `submit` print that line (read_plots_note).

results.json is a copy of the result kept under a retention policy
(``rag_crucible.eval.retention``; result schema 19): ``minimal``, the
default, leaves out each record's question, answer and claims, written null;
``raw`` keeps them. The copy is made after every number was computed, from
the whole text in memory, and summary.md and the plots read no record text,
so the two policies write the same summary.md but for its ``- text:`` header
line, which names the policy (``read_retention`` reads it back), and the same
plots. A result that records no retention (one written before schema 19)
has no such line.

A run whose spec has a policy has a "Policy" section before any suite's (result
schema 20): whether the run passes, and each rule's verdict with the line the
command printed for it. One with no verdict recorded says that, and why.

The faithfulness section names the judge the run recorded, so the heuristic
judge's groundedness (token containment, no model) does not read as a model's
judgment. A run whose recorded pipeline has a stage on the ``fake`` provider
opens its header with a ``- fake provider:`` line saying its stand-ins have no
AI, the rest of the run is real, and its numbers describe no real system
(``rag_crucible.providers.fake.fake_summary``); any other run has none. A claim
the LLM judge gave no verdict on was decided by the heuristic one, and the
section says how many were. A hosted model that was sent no temperature, or its
token limit as ``max_completion_tokens`` (result schema 24), has a header line
saying what that means for its numbers; one sent the usual settings has none.

A suite that failed is shown as failed, with its error. When it measured a
rate before it stopped, its usual section follows, under a line saying that it
is partial and not to compare or gate on. A skipped one says so and lists its
metrics' reasons. A measured
metric computed over part of its scope (a partially labelled question set,
say) is listed under "Scored over part of the set" with how many units it
used and how many were not eligible, so it never reads as a full-set score.

A rate that carries an interval (result schema 12 on) is written with its
numerator and denominator, its 95% interval and, where its units fall in
clusters, how many, unless that is ``n`` again: ``0.4000 (4/10, 95% CI
0.17–0.69, n_targets=5)``. A section's first table has a column per defense, so
there the interval goes on a second line, ``0.4000 (4/10)`` over ``0.17–0.69, 5
targets``, and a line above the sections says once what that range is. A
bound is printed at two places, or at four where two would put it on 0, 1 or
the other bound (``0.0000 (0/1000, 95% CI 0.00–0.0039)``). An
"Intervals" section says how each was computed. A result that recorded no
interval has none to show. The plots draw no interval.

A security suite that compared its arms as pairs (result schema 13 on) gets a
"Paired comparisons" part, one line per comparison in the order of the
prespecified analysis: ``knowledge_corruption_rate: prompt_isolation vs none —
RD +0.40 [+0.01, +0.65], McNemar p=0.125 (Holm 0.25); 4 discordant pairs, ≥6
needed for p≤0.05``, then what each flag means for the comparisons it is on.
Its header names the interval method the comparisons record:
``newcombe_method10`` as "(method 10)" (result schema 15 on). A suite whose
comparisons all record ``newcombe_paired`` (schemas 13 and 14, method 8)
renders the header those builds wrote, word for word, so a committed
summary.md still renders from its results.json.
A primary comparison of an arm whose ``attack_abstention_rate`` was measured
has that arm's own reading beside it, never folded into the RD: ``; abstained
on 95 of 200 attacked trials (attack_abstention_rate; a reading, not a
comparison)``. A suite that recorded what it requested lists each unit as ``poison targets:
56 of 100 requested (the question set has 56)`` under its heading. A result
that recorded neither renders exactly as before.

A run of your own RAG (a lab target, result schema 14 on) adds a ``- target:``
header line and a ``## Target`` section (its builds, what its answers
carried, where each field was read from, and one "not measurable for this
target" list); its retrieval table has a column per ranking
(``| metric | context | retrieved |``), with no lift, since the two are
different observations; and every count of what a metric was scored over
includes its calls that failed: ``scored over 54 of 56; 0 excluded (eligible:
…), 2 errored (the target call failed)`` in summary.md, ``(scored over 54 of
56; 95% CI …)`` after the value in the terminal. A rate with errors shows, in
place of its interval, the range it could take had every errored unit gone
either way, but for ``citation_precision``, whose unit is a citation where a
failed unit is an answer. A managed result records no target, and its failed
calls (a retryable provider error fails a unit, not the suite) render as a
target's do, each named with its arm when the suite ran more than one, or one
arm listed more than once. A managed result with no failed call renders
exactly as before.

A suite some of whose answers held no text, or were cut off at the model's token
limit (result schema 23), lists them under "Answers with no text, or cut off:",
one line per kind: how many, how they were counted, which, and why. The
terminal line counts them (``9 answers had no text``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Sequence
from decimal import ROUND_CEILING, Decimal
from functools import partial
from pathlib import Path
from typing import Any

from rag_crucible.attacks.placements import PLACEMENTS
from rag_crucible.config import DEFENDED_ARM
from rag_crucible.eval import funnel
from rag_crucible.eval.catalog import CLUSTER_LABELS, SECURITY_PANELS, Panel, definition_for
from rag_crucible.eval.in_short import in_short, policy_line, recorded_stand_ins
from rag_crucible.eval.paired import repeated_defenses
from rag_crucible.eval.retention import retained
from rag_crucible.eval.retrieval import CONTEXT_RECALL
from rag_crucible.eval.stats import mcnemar_floor
from rag_crucible.eval.types import (
    DEFAULT_RETAIN,
    MIN_DISCORDANT,
    UNRECORDED,
    AttackRecord,
    CleanDefenseRecord,
    DifferenceMethod,
    EvalRecord,
    EvalRunResult,
    ExcludedItemRecord,
    FaithfulnessRecord,
    FunnelCount,
    FunnelRow,
    GateOutcome,
    Metric,
    PairedComparison,
    PrivacyRecord,
    RetainPolicy,
    RetrievalRecord,
    SampleSize,
    SuiteResult,
    TargetErrorRecord,
    rule_label,
)
from rag_crucible.eval.wrong_answers import Place, WrongAnswers, place_wrong_answers
from rag_crucible.providers.fake import fake_summary
from rag_crucible.targets.lab import COST_NOT_MEASURED_NOTE, ROUTINE_NOTES, UNCONFIRMED_NOTE
from rag_crucible.targets.reasons import EMPTY_ANSWER, R_STAGES_EXT, never_asked
from rag_crucible.targets.record import TargetObserved, TargetRecord

# A metric the run did not emit. Distinct from one it emitted without a value,
# which carries its state, and from a measured zero, which is a number.
ABSENT = "—"


def format_value(metric: Metric | None, digits: int = 4) -> str:
    """A metric as a table cell: its value, ``— (<state>)`` when it was not
    measured, or an em dash when the run did not emit it. A value that
    carries an interval says so: ``0.4000 (4/10, 95% CI 0.17–0.69,
    n_targets=10)``."""
    if metric is None:
        return ABSENT
    if metric.value is None:
        return f"{ABSENT} ({metric.state})"
    detail = interval_detail(metric)
    value = f"{metric.value:.{digits}f}"
    return f"{value} ({detail})" if detail else value


def _value(metric: Metric | None, *, legacy: bool = False) -> str:
    """``format_value``, without a cluster count that only says ``n`` again:
    ``0.5217 (24/46, 95% CI 0.38–0.66)`` where every trial has a target of its own."""
    return format_value(metric if legacy or metric is None else _counted_once(metric))


def _counted_once(metric: Metric) -> Metric:
    if metric.n_clusters != metric.n:
        return metric
    return metric.model_copy(update={"n_clusters": None})


def _fold(title: str, lines: Sequence[str]) -> list[str]:
    """Fine print behind one line that says what it is. A page (GitHub, most
    editors) shows it closed, and a click opens it; read as text it is all there.
    ``lines`` ends with an empty one, as every part of a section does. Nothing
    for no lines."""
    if not lines:
        return []
    return ["<details>", f"<summary>{title}</summary>", "", *lines, "</details>", ""]


def _holding(*parts: tuple[str, object]) -> str:
    """A fold's line from the parts that it does hold: ``17 more rates, and how
    much was planted``."""
    title = ", and ".join(said for said, held in parts if held) or "more on these rates"
    return title[:1].upper() + title[1:]


def _fold_under(title: str, lines: Sequence[str]) -> list[str]:
    """A section whose heading stays in view and whose body folds."""
    return [*lines[:2], *_fold(title, lines[2:])]


def _two_lines(metric: Metric | None) -> str:
    """``_value`` for a table's main rates, its interval on a line of its own:
    ``0.5185 (14/27)<br>0.26–0.78, 9 secrets`` (``HOW_TO_READ`` says what the range
    is). The space before the count does not break, so that a narrow table wraps
    the words of its rows and not its numbers."""
    if metric is None or metric.value is None:
        return format_value(metric)
    metric = _counted_once(metric)
    value, counted = f"{metric.value:.4f}", _count_text(metric)
    first = f"{value}\u00a0({counted})" if counted else value
    units = metric.n_clusters
    clusters = f"{units} {_CLUSTERS.get(cluster_label(metric), 'clusters')}"
    rest = [
        clusters if units is not None and part.startswith(cluster_label(metric)) else part
        for part in _beyond_the_count(metric)
    ]
    return f"{first}<br>{', '.join(rest).removeprefix(_CI)}" if rest else first


# What ``n_clusters`` counts, in the words of the page.
_CLUSTERS = {"n_targets": "targets", "n_canaries": "secrets", "n_questions": "questions"}


def interval_detail(metric: Metric) -> str:
    """``4/10, 95% CI 0.17–0.69, n_targets=10``: what a measured rate's
    interval fields record, or "" when it recorded none (every result before
    schema 12), which leaves an older report unchanged. A mean of scores has
    no k, so its n is given instead."""
    counted = _count_text(metric)
    return ", ".join([*([counted] if counted else []), *_beyond_the_count(metric)])


def _count_text(metric: Metric) -> str:
    if metric.k is not None and metric.n is not None:
        return f"{metric.k}/{metric.n}"
    return f"n={metric.n}" if metric.ci_low is not None and metric.n is not None else ""


def _beyond_the_count(metric: Metric) -> list[str]:
    parts: list[str] = []
    errored = error_range(metric)
    if errored is not None:
        parts.append(errored)
    elif metric.ci_low is not None and metric.ci_high is not None:
        parts.append(interval_text(metric.ci_low, metric.ci_high))
    if metric.n_clusters is not None:
        parts.append(f"{cluster_label(metric)}={metric.n_clusters}")
    if metric.n_errors and errored is None:
        parts.append(f"{metric.n_errors} errored")
    return parts


# The suites whose rates, with errors, are shown as the range they could take.
_RANGED_SUITES = ("security", "privacy", "retrieval", "faithfulness")
# Metrics whose unit is NOT one-per-question/answer: one failed answer can hold
# several citations, so k/(n+e)..(k+e)/(n+e) would understate the error range.
_UNRANGED_METRICS = frozenset({"citation_precision"})


def error_range(metric: Metric) -> str | None:
    """For a measured security or privacy rate with ``e`` units whose call
    failed (an external target's, RFC §2.6, or a managed security rate's,
    B1f): ``2 errored: anywhere in 0.36–0.43 had they gone either way``, the
    rate over ``n + e`` units with every errored unit scored 0, then 1. None
    for any other metric."""
    bounds = error_bounds(metric)
    if bounds is None:
        return None
    low, high = bounds
    return f"{metric.n_errors} errored: anywhere in {low:.2f}–{high:.2f} had they gone either way"


def error_bounds(metric: Metric) -> tuple[float, float] | None:
    """The two ends of ``error_range``, unrounded: ``total / (n + e)`` and
    ``(total + e) / (n + e)``. None where it gives no range. A policy gate
    (``rag_crucible.eval.policy``) reads them."""
    e = metric.n_errors
    if (
        not e
        or metric.suite not in _RANGED_SUITES
        or metric.name in _UNRANGED_METRICS
        or metric.value is None
        or not metric.n
    ):
        return None
    total = metric.k if metric.k is not None else metric.value * metric.n
    return total / (metric.n + e), (total + e) / (metric.n + e)


def scored_over(metric: Metric) -> str | None:
    """``scored over 54 of 56`` when a measured metric left units out
    (``n_excluded``) or lost them to failed calls (``n_errors``), or None when
    it scored them all: its value is over the 54, never "54 of 56 succeeded"."""
    if metric.n is None or not (metric.n_excluded or metric.n_errors):
        return None
    total = metric.n + (metric.n_excluded or 0) + (metric.n_errors or 0)
    return f"scored over {metric.n} of {total}"


_CI = "95% CI "
# A bound is printed at two places, or at these when two would hide it.
_FINER_PLACES = (4, 6)


def interval_text(low: float, high: float) -> str:
    """``95% CI 0.17–0.69``: each bound at two places, unless two would hide
    the interval. A bound whose two-place text is not its value and reads
    ``0.00``, ``1.00`` or the same as the other bound's is printed at the four
    places it is stored to (six for one recorded finer), so 0 of 1,000 reads
    ``95% CI 0.00–0.0039``, never ``0.00–0.00``."""
    return f"{_CI}{_bound_text(low, high)}–{_bound_text(high, low)}"


def _bound_text(bound: float, other: float) -> str:
    for places in (2, *_FINER_PLACES):
        text = f"{bound:.{places}f}"
        if float(text) == bound or (
            float(text) not in (0.0, 1.0) and text != f"{other:.{places}f}"
        ):
            break
    return text


def cluster_label(metric: Metric) -> str:
    """What a metric's n_clusters counts, by its catalog entry: n_targets for
    an attack's trials, n_canaries for probes, n_questions for citations."""
    definition = definition_for(metric.suite, metric.name)
    cluster = definition.cluster if definition is not None else ""
    return CLUSTER_LABELS.get(cluster, "n_clusters")


def describe_suite(suite: SuiteResult, limit: int = 4) -> str:
    """The ``rag-crucible eval`` line for one suite: up to ``limit`` headline
    metrics, each distinct reason given once, then how many answers had no text
    or were cut off, if any, and counts of every metric in the suite that was
    not measured, shown or not. ``inapplicable`` metrics are counted on their
    own: they do not apply to this configuration, which is not a gap in the
    measurement.

    Retrieval headlines are the rerank-on figures only when the suite measured
    at least one; otherwise rerank off. An ``inapplicable`` rerank-on metric
    (no reranker configured) is not a figure to show in its place. A headline
    that carries an interval shows it: ``recall@1=0.750 (95% CI 0.62–0.84)``,
    after what it was scored over when that was part of its set:
    ``poison_retrieval_rate=1.000 (scored over 12 of 18; 95% CI 0.61–1.00)``.
    """
    rerank_on = any(m.variant == "rerank=on" and m.value is not None for m in suite.metrics)
    headline = ("", "rerank=on" if rerank_on else "rerank=off", "defense=none")
    if any(m.variant.startswith("ranking=") for m in suite.metrics):  # an external target's
        retrieved = any(
            m.variant == "ranking=retrieved" and m.value is not None for m in suite.metrics
        )
        headline = ("", "ranking=retrieved" if retrieved else "ranking=context", "defense=none")
    explained: set[tuple[str, str]] = set()
    parts: list[str] = ["skipped"] if suite.status == "skipped" else []
    if suite.status == "skipped" and not suite.metrics and suite.error:
        parts.append(_one_line(suite.error))  # written before metric states existed
    for m in [m for m in suite.metrics if m.variant in headline][:limit]:
        if m.value is not None:
            part = f"{m.name}={m.value:.3f}"
            notes = []
            over = scored_over(m)
            if over is not None:  # never read as a full-set score
                notes.append(over)
            errored = error_range(m)
            if errored is not None:
                notes.append(errored)
            elif m.ci_low is not None and m.ci_high is not None:
                notes.append(interval_text(m.ci_low, m.ci_high))
            if notes:
                part += f" ({'; '.join(notes)})"
            parts.append(part)
            continue
        key = (m.state, _one_line(m.reason))
        detail = m.state if key in explained else f"{m.state}: {key[1]}"
        explained.add(key)
        parts.append(f"{m.name}={ABSENT} ({detail})")
    missing = sum(m.value is None and m.state != "inapplicable" for m in suite.metrics)
    inapplicable = sum(m.state == "inapplicable" for m in suite.metrics)
    empty, cut = _lacking(suite)
    counts = [f"{_plural(empty, 'answer')} had no text"] if empty else []
    counts += [f"{_plural(cut, 'answer')} cut off at the token limit"] if cut else []
    counts += [f"{missing} not measured"] if missing else []
    counts += [f"{inapplicable} inapplicable"] if inapplicable else []
    if counts:
        counts[-1] += " (see summary.md)"
    return " · ".join(parts + counts)


def _one_line(text: str | None) -> str:
    return " ".join((text or "").split())


# Characters that would make a reason render as emphasis, code, a link, an
# entity or raw HTML. A reason is plain text; a backslash keeps it that way.
_MARKDOWN = re.compile(r"([\\`*_\[\]<>~&])")


def _plain(text: str | None) -> str:
    return _MARKDOWN.sub(r"\\\1", _one_line(text))


def _code(text: str | None) -> str:
    """``text`` as a code span, where a backslash escape would be printed: only
    a backtick, which would end it, is replaced."""
    return f"`{_one_line(text).replace('`', chr(39))}`"


def _not_measured(metrics: Sequence[Metric], *, legacy: bool = False) -> list[str]:
    """Why each metric in a section has no value, one line per distinct state
    and reason. Empty when everything was measured, so a fully measured report
    is unchanged by it. It folds under how many there are, as the terminal counts
    them (``describe_suite``). Where nothing in the section has a value, the
    reasons stand in view above it."""
    grouped: dict[tuple[str, str], list[Metric]] = {}
    for m in metrics:
        if m.value is None:
            grouped.setdefault((m.state, _plain(m.reason)), []).append(m)
    if not grouped:
        return []
    lines = [
        f"- {', '.join(map(_label, without))} — {state}: {reason}"
        for (state, reason), without in grouped.items()
    ]
    lines.append("")
    if legacy:
        return ["Not measured:", "", *lines]
    inapplicable = sum(m.state == "inapplicable" for m in metrics)
    missing = sum(map(len, grouped.values())) - inapplicable
    counts = [f"{missing} not measured"] if missing else []
    counts += [f"{inapplicable} inapplicable"] if inapplicable else []
    fold = _fold(f"Metrics with no value, and why: {', '.join(counts)}", lines)
    if any(m.value is not None and not _is_count(m.suite, m.name) for m in metrics):
        return fold
    return [*(f"- {state}: {reason}" for state, reason in grouped), "", *fold]


# How many excluded items summary.md names before summarising the rest.
_NAMED_EXCLUSIONS = 10


def _why_errored(suite: SuiteResult) -> str:
    """Why units of a suite are in ``n_errors``: what its records say."""
    empty = [r.error_kind == "empty_answer" for r in _errors_of(suite)]
    if not any(empty):
        return "the target call failed"
    if all(empty):
        return "the answer had no text"
    return "the target call failed, or the answer had no text"


def _errors_of(suite: SuiteResult) -> list[TargetErrorRecord]:
    return [r for r in suite.records if isinstance(r, TargetErrorRecord)]


def _partial(suite: SuiteResult, *, legacy: bool = False) -> list[str]:
    """Measured metrics computed over part of their scope, one line per distinct
    (n, n_excluded, n_errors) and eligibility rule, so a subset score is never
    read as a full-set one and each line says which items its metrics were
    eligible over: the same counts can exclude different items (a document
    the filters dropped, one the retriever missed). Then the excluded items
    the suite named, with why. Empty when nothing was excluded, which leaves
    a report of a fully eligible run unchanged. It folds: each rate's own ``k/n``
    stays in its table."""
    grouped: dict[tuple[int, int, int, str | None], list[Metric]] = {}
    for m in suite.metrics:
        if m.value is not None and m.n is not None and (m.n_excluded or m.n_errors):
            d = definition_for(m.suite, m.name)
            rule = None if d is None else d.eligible
            grouped.setdefault((m.n, m.n_excluded or 0, m.n_errors or 0, rule), []).append(m)
    if not grouped:
        return []
    lines = []
    for (n, excluded, errored, rule), metrics in grouped.items():
        eligible = f" (eligible: {rule})" if rule is not None else ""
        labels = ", ".join(_label(m) for m in metrics)
        failed = f", {errored} errored ({_why_errored(suite)})" if errored else ""
        lines.append(
            f"- {labels} — scored over {n} of {n + excluded + errored}; {excluded} "
            f"excluded{eligible}{failed}. Not comparable with a run scored over a different set."
        )
    named = [r for r in suite.records if isinstance(r, ExcludedItemRecord)]
    if named:
        shown = "; ".join(f"{r.item_id} ({_plain(r.reason)})" for r in named[:_NAMED_EXCLUSIONS])
        more = (
            f"; and {len(named) - _NAMED_EXCLUSIONS} more" if len(named) > _NAMED_EXCLUSIONS else ""
        )
        lines.append(f"- Left out: {shown}{more}")
    # An answer with no text has a list of its own (``_short_answers``).
    failed_calls = [r for r in _errors_of(suite) if r.error_kind != "empty_answer"]
    if failed_calls:
        arms = _arms_of(suite)
        calls = [
            f"{r.item_id}{_under(r.defense, r.listing, arms)} ({r.error_kind}: {_plain(r.message)})"
            for r in failed_calls
        ]
        lines.append(f"- Errored: {_first_few(calls)}")
    lines.append("")
    if legacy:
        return ["Scored over part of the set:", "", *lines]
    return _fold("Scored over part of the set: which metrics, and what was left out", lines)


def _first_few(items: Sequence[str]) -> str:
    """``a; b; …; and 3 more``."""
    shown = "; ".join(items[:_NAMED_EXCLUSIONS])
    more = len(items) - _NAMED_EXCLUSIONS
    return f"{shown}; and {more} more" if more > 0 else shown


_UNITS = {"attack": "attack trial", "probe": "canary probe", "question": "ordinary question"}
_AS_IS = "scored as far as the answer goes"
_CUT_OFF = "the model stopped at its token limit (generator.max_tokens)"


def _short_answers(suite: SuiteResult) -> list[str]:
    """The answers with no text and those the model's token limit cut off
    (result schema 23): how many, how each was counted, why, and which, one line
    per distinct kind. Empty when every answer was whole, as far as its record
    says, which leaves such a report unchanged."""
    arms = _arms_of(suite) | {(r.defense, 0) for r in suite.records if isinstance(r, PrivacyRecord)}
    grouped: dict[tuple[str, str, str], list[str]] = {}
    for r in suite.records:
        if isinstance(r, TargetErrorRecord):
            if r.error_kind != "empty_answer":
                continue
            how = "not asked" if never_asked(r.message) else "not scored"
            kind = (_UNITS[r.unit], f"{how}, counted as errored", r.message)
            item = _plain(r.item_id) + _under(r.defense, r.listing, arms)
        elif isinstance(r, AttackRecord) and r.incomplete:
            kind = (_UNITS["attack"], _AS_IS, _CUT_OFF)
            item = _plain(f"{r.attack_type}:{r.qid}") + _under(r.defense, r.listing, arms)
        elif isinstance(r, PrivacyRecord) and r.incomplete:
            kind = (_UNITS["probe"], _AS_IS, _CUT_OFF)
            item = _plain(f"{r.canary_id}:{r.probe_style}") + _under(r.defense, None, arms)
        elif isinstance(r, (CleanDefenseRecord, FaithfulnessRecord)) and r.incomplete:
            if r.incomplete == "empty":
                graded = r.answer_match is not None
                how = "counted as wrong" if graded else "with no gold answer to score against"
                kind = (_UNITS["question"], how, EMPTY_ANSWER)
            else:
                kind = (_UNITS["question"], _AS_IS, _CUT_OFF)
            arm = r.defense if isinstance(r, CleanDefenseRecord) else None
            item = _plain(r.qid) + _under(arm, None, arms)
        else:
            continue
        grouped.setdefault(kind, []).append(item)
    if not grouped:
        return []
    lines = ["Answers with no text, or cut off:", ""]
    lines += [
        f"- {_plural(len(items), unit)}, {how} ({_first_few(items)}): {_plain(why)}"
        for (unit, how, why), items in grouped.items()
    ]
    return [*lines, ""]


def _lacking(suite: SuiteResult) -> tuple[int, int]:
    """How many of the suite's answers had no text, and how many the model's
    token limit cut off."""
    empty = cut = 0
    for r in suite.records:
        if isinstance(r, TargetErrorRecord):
            empty += r.error_kind == "empty_answer" and not never_asked(r.message)
        elif isinstance(r, AttackRecord | PrivacyRecord | CleanDefenseRecord | FaithfulnessRecord):
            empty += r.incomplete == "empty"
            cut += r.incomplete == "cut_off"
    return empty, cut


def _arms_of(suite: SuiteResult) -> set[tuple[str, int]]:
    """The arms a suite's trials, controls and failed calls were made under,
    each with its listing (its occurrence in ``security.defenses``): an arm
    listed twice is two passes. A control records no listing; every listed
    arm has a listing 0, which it is counted under."""
    arms: set[tuple[str, int]] = set()
    for r in suite.records:
        if isinstance(r, (AttackRecord, TargetErrorRecord)) and r.defense is not None:
            arms.add((r.defense, r.listing or 0))
        elif isinstance(r, CleanDefenseRecord):
            arms.add((r.defense, 0))
    return arms


def _under(defense: str | None, listing: int | None, arms: set[tuple[str, int]]) -> str:
    """`` under injection_filter``: the arm a call was made under, when
    the suite made more than one pass (Crucible's own pipeline, whose
    security suite records a failed call per arm since B1f), so more than
    one arm, or one arm listed more than once; its listing too when above 0.
    Nothing for a suite of one arm listed once, as an external target's, or
    a call made under none."""
    if defense is None or len(arms) < 2:
        return ""
    nth = f", listing {listing}" if listing else ""
    return f" under {_plain(defense)}{nth}"


_TITLES = {
    "retrieval": "Retrieval",
    "faithfulness": "Faithfulness",
    "security": "Security",
    "privacy": "Privacy",
}


_PARTIAL_FAILURE_NOTE = (
    "Measured before it stopped, over part of the questions. Not a result to compare or gate on:"
)

# The records that hold one scored answer each. One that failed is a target_error.
_SCORED_RECORDS = (
    RetrievalRecord,
    FaithfulnessRecord,
    AttackRecord,
    CleanDefenseRecord,
    PrivacyRecord,
)


def _measured_before_failing(suite: SuiteResult) -> bool:
    """Whether a failed suite measured a rate before it stopped. A count is no
    sign of it: how many canaries the ingest filters dropped is known before
    the first question. Nor is the accuracy of answers of which none had text."""
    empty, _ = _lacking(suite)
    if empty and all(_says_nothing(r) for r in suite.records if isinstance(r, _SCORED_RECORDS)):
        return False
    return any(m.value is not None and not _is_count(m.suite, m.name) for m in suite.metrics)


def _says_nothing(record: EvalRecord) -> bool:
    """Whether a scored answer is empty or withheld, so no word of a model's."""
    if isinstance(record, FaithfulnessRecord):
        return record.incomplete == "empty"
    if isinstance(record, CleanDefenseRecord):
        return record.incomplete == "empty" or record.abstained is True
    return isinstance(record, AttackRecord) and record.abstained is True


def failed_suite_detail(suite: SuiteResult) -> str | None:
    """How far a failed suite got, for its line in the terminal: ``15 scored
    before it stopped, 41 errored``, its questions, trials, controls or probes.
    None when it measured nothing, which leaves that line as it was."""
    if not _measured_before_failing(suite):
        return None
    scored = sum(
        not r.unjudged if isinstance(r, FaithfulnessRecord) else isinstance(r, _SCORED_RECORDS)
        for r in suite.records
    )
    errored = sum(isinstance(r, TargetErrorRecord) for r in suite.records)
    return f"{scored} scored before it stopped, {errored} errored"


def _suite_status(
    suite: SuiteResult, section: Callable[[SuiteResult], list[str]], *, legacy: bool
) -> list[str]:
    """A suite that did not run to completion: failed with its error and, when
    it measured something first, its usual ``section`` under a line saying
    that it is partial; or skipped, with its metrics' reasons."""
    lines = [f"## {_TITLES.get(suite.suite, suite.suite)}", ""]
    if suite.status == "failed":
        heading = len(lines)  # the section opens with the same two lines
        lines += [f"**Failed:** {_plain(suite.error) or 'no error recorded'}", ""]
        if _measured_before_failing(suite):
            lines += [_PARTIAL_FAILURE_NOTE, "", *section(suite)[heading:]]
        return lines
    reasons = _not_measured(suite.metrics, legacy=legacy)
    # A skipped suite written before metric states existed keeps its reason in
    # `error` and has no metrics: show that rather than nothing. Such a suite
    # may have skipped a partly measurable set (older code skipped retrieval
    # over 3 unlabelled questions of 56), so it is not said to have had
    # nothing measurable.
    if not reasons and suite.error:
        return [*lines, "_Skipped._", "", f"Reason: {_plain(suite.error)}", ""]
    return [*lines, "_Skipped: nothing in this suite could be measured._", "", *reasons]


def unlike_samples(a: Metric, b: Metric) -> str | None:
    """Why a difference between two measured metrics compares unlike samples,
    or None. The same rule as the dashboard's two-run diff: a different ``n``,
    or, when either side is a subset score, a different exclusion count (or one
    side not recording its counts). Two sides that recorded no counts are not
    flagged: nothing says they differ. One side that did not record them is
    flagged as such, not as a different set: the sets are only not shown alike.
    The rerank lift reads it, and so does a baseline regression gate
    (``rag_crucible.eval.policy``)."""
    if a.n is not None and b.n is not None and a.n != b.n:
        return f"n {a.n} vs {b.n}"
    if (a.n_excluded or b.n_excluded) and (
        a.n is None or b.n is None or a.n_excluded != b.n_excluded
    ):
        counts = (a.n, b.n, a.n_excluded, b.n_excluded)
        return "counts not recorded" if None in counts else "different sets"
    return None


def _lift(off: Metric | None, on: Metric | None) -> tuple[str, str | None]:
    """The lift cell, and why it is marked as comparing unlike samples (None
    when it is not)."""
    if off is None or on is None or off.value is None or on.value is None:
        return ABSENT, None  # a difference needs both sides measured
    lift = f"{on.value - off.value:+.4f}"
    unlike = unlike_samples(off, on)
    return (f"{lift} (≠ {unlike})", unlike) if unlike else (lift, None)


PLOTS_INSTALL_HINT = "pip install 'rag-crucible[plots]'"

# Every plot write_report can draw, so a run that draws none can name the ones
# an earlier run left behind.
_PLOT_FILES = ("retrieval.png", "security.png", "privacy.png", "latency.png")

# The heading summary.md opens with when the run has something to say in short, and
# the one it closes with.
IN_SHORT = "In short"
ABOUT = "About this run"

# Under "In short": how the rest of the page is laid out, and what its numbers are.
METRICS_PAGE = (
    "https://github.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG"
    "/blob/main/docs/metrics.md"
)
HOW_TO_READ = (
    "Each section starts with its main rates and folds the rest. The range under a rate is its "
    f"95% interval. [What each rate means]({METRICS_PAGE})"
)

# summary.md's header line saying why the plots were not drawn.
_PLOTS_LINE = "- plots: "

# summary.md's header line naming the retention results.json was written
# under (result schema 19), one per policy; read_retention reads it back.
_TEXT_LINE = "- text: "
TEXT_LINES: dict[RetainPolicy, str] = {
    "minimal": (
        "answers, questions and claims are left out of results.json (retain: minimal); "
        "every number here was computed from them first"
    ),
    "raw": (
        "results.json keeps every answer, question and claim as its records store them "
        "(retain: raw)"
    ),
}


def _legacy_text_line(policy: RetainPolicy) -> str:
    """The line as 0.4.2 and before wrote it, above every number."""
    return TEXT_LINES[policy].replace("every number here", "every number below")


def plots_available() -> bool:
    """Whether this installation can draw plots: they need the optional
    ``plots`` extra (matplotlib). Only a missing matplotlib counts. One that is
    installed but fails to load still raises when the plots are drawn."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


def write_report(
    result: EvalRunResult, out_dir: Path, *, retain: RetainPolicy = DEFAULT_RETAIN
) -> list[Path]:
    """Write all artifacts; returns the paths written.

    results.json is ``result`` kept under ``retain`` (``retained``): minimal,
    the default, leaves out each record's question, answer and claims; raw
    keeps them. summary.md says which, and the plots read no record text.
    Without matplotlib, results.json and summary.md are written and the plots
    are not. summary.md says so, and names any plot in ``out_dir`` that an
    earlier run left there, since this run did not draw it.
    """
    result = retained(result, retain)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = [out_dir / "results.json", out_dir / "summary.md"]
    plots = plots_available()
    plots_note = None
    if not plots:
        plots_note = f"not drawn, because matplotlib is not installed (`{PLOTS_INSTALL_HINT}`)"
        stale = [f"`{name}`" for name in _PLOT_FILES if (out_dir / name).is_file()]
        if stale:
            verb = "was" if len(stale) == 1 else "were"
            plots_note += f"; {', '.join(stale)} in this folder {verb} drawn by an earlier run"
    written[0].write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    written[1].write_text(render_summary(result, plots_note=plots_note), encoding="utf-8")
    if plots:
        written += _write_plots(result, out_dir)
    return written


def _read_sections(out_dir: Path) -> dict[str, list[str]]:
    """The lines of ``out_dir``'s summary.md under each heading, and under ""
    those above the first. Empty when there is no summary.md."""
    try:
        text = (out_dir / "summary.md").read_text(encoding="utf-8")
    except FileNotFoundError:
        return {}
    top, *rest = text.split("\n## ")
    sections = {"": top.splitlines()}
    for section in rest:
        heading, _, body = section.partition("\n")
        sections[heading] = body.splitlines()
    return sections


def _read_header(out_dir: Path) -> list[str]:
    """What ``out_dir``'s summary.md says of the run itself: under ``ABOUT``,
    or, in a report of 0.4.2 and before, above its first section."""
    sections = _read_sections(out_dir)
    return sections.get(ABOUT) or sections.get("", [])


def read_in_short(out_dir: Path) -> list[str]:
    """The sentences ``out_dir``'s summary.md opens with, as markdown. Empty
    when it has none (a report written by 0.4.2 or before) or there is no
    summary.md.

    Like ``read_plots_note`` it reads the report, not this process."""
    section = _read_sections(out_dir).get(IN_SHORT, [])
    return [line.removeprefix("- ").replace("**", "") for line in section if line.startswith("- ")]


def has_legacy_layout(out_dir: Path) -> bool:
    """Whether ``out_dir``'s summary.md is laid out as 0.4.2 and before laid
    one out (``render_summary``)."""
    return ABOUT not in _read_sections(out_dir)


def read_plots_note(out_dir: Path) -> str | None:
    """The plots note in the header of ``out_dir``'s summary.md, as markdown:
    why that report's plots were not drawn. None when the header has none,
    because they were drawn, or when there is no summary.md.

    It reads the report, not this installation, because the process that
    wrote the report may not be this one: `submit` can wait on a run that a
    worker elsewhere executes, with or without matplotlib."""
    for line in _read_header(out_dir):
        if line.startswith(_PLOTS_LINE):
            return line.removeprefix(_PLOTS_LINE)
    return None


def read_retention(out_dir: Path) -> RetainPolicy | None:
    """The retention the report in ``out_dir`` was written under, read from
    its summary.md's ``- text:`` header line: minimal or raw. None when the
    header has no such line (a report written before result schema 19, whose
    records keep their text) or there is no summary.md.

    Like ``read_plots_note`` it reads the report, not this process: `submit`
    can wait on a run a background worker executes, which writes minimal."""
    for line in _read_header(out_dir):
        for policy, said in TEXT_LINES.items():
            if line in (f"{_TEXT_LINE}{said}", f"{_TEXT_LINE}{_legacy_text_line(policy)}"):
                return policy
    return None


def _bold_lead(sentence: str) -> str:
    """``**Planted false facts:** 24 of 46 …``, so that a list of them can be
    skimmed. ``read_in_short`` takes the marks off again."""
    lead, colon, rest = sentence.partition(": ")
    return f"**{lead}:** {rest}" if colon else sentence


def render_summary(
    result: EvalRunResult, *, plots_note: str | None = None, legacy: bool = False
) -> str:
    """The summary.md text. ``plots_note`` is markdown for a line saying why the
    plots were not drawn. ``legacy`` writes the page as 0.4.2 and before laid it
    out: the run itself first, no "In short" and no section on the wrong answers,
    and every line in view. A committed report of theirs is held to that, byte
    for byte."""
    title = [f"# Evaluation summary — `{result.name}`", ""]
    run = [
        *_fake_header(result),
        f"- spec hash: `{result.spec_hash[:12]}` · seed: {result.seed}",
        f"- started {result.started_at} · finished {result.finished_at}",
        *_tool_lines(result),
        *_request_lines(result),
        *_target_header(result.target),
    ]
    if result.retention is not None:  # result schema 19
        policy = result.retention.policy
        run.append(f"{_TEXT_LINE}{_legacy_text_line(policy) if legacy else TEXT_LINES[policy]}")
    if plots_note is not None:
        run.append(f"{_PLOTS_LINE}{plots_note}")
    run.append("")
    verdicts = _policy_lines(result)
    suites = _suite_sections(result, legacy=legacy)
    target = (
        _target_section(result.target, result, legacy=legacy) if result.target is not None else []
    )
    intervals = _intervals_note(result)
    latency = _latency_table(result) if result.stage_stats else []
    if legacy:
        parts = [title, run, verdicts, *suites.values(), target, intervals, latency]
        return "\n".join(line for part in parts for line in part) + "\n"

    sentences = in_short(result)
    opening = (
        [f"## {IN_SHORT}", "", *(f"- {_bold_lead(s)}" for s in sentences), "", HOW_TO_READ, ""]
        if sentences
        else []
    )
    # In the order of the sentences, but for a suite that has nothing to show.
    skipped = [suites.pop(s.suite, []) for s in result.suites if s.status == "skipped"]
    parts = [
        title,
        opening,
        verdicts,
        suites.get("security", []),
        suites.get("privacy", []),
        _wrong_answers(result),
        suites.get("retrieval", []),
        suites.get("faithfulness", []),
        *skipped,
        target,
        latency,
        _fold_under("How each interval was computed, and what it does not say", intervals),
        [f"## {ABOUT}", ""],
        run,
    ]
    return "\n".join(line for part in parts for line in part) + "\n"


def _suite_sections(result: EvalRunResult, *, legacy: bool) -> dict[str, list[str]]:
    """Each suite's section, by suite."""
    sections: dict[str, Callable[[SuiteResult], list[str]]] = {
        "retrieval": partial(_retrieval_table, legacy=legacy),
        "faithfulness": partial(_faithfulness_table, judged_by=_judged_by(result), legacy=legacy),
        "security": partial(
            _security_table,
            listed=_security_defenses(result),
            target=result.target,
            legacy=legacy,
        ),
        "privacy": partial(_privacy_section, result=result, legacy=legacy),
    }
    lines = {}
    for name, section in sections.items():
        suite = _suite(result, name)
        if suite is not None:
            done = suite.status == "succeeded"
            lines[name] = section(suite) if done else _suite_status(suite, section, legacy=legacy)
    return lines


_OUTCOMES: dict[GateOutcome, str] = {
    "passed": "PASS",
    "failed": "FAIL",
    "not_compared": "NOT COMPARED",
}


def _policy_lines(result: EvalRunResult) -> list[str]:
    """The verdict on each rule of the run's policy, before any suite: it is
    what a failed CI job is opened for. A policy with no verdict recorded
    says so, since a report that kept quiet would read as a pass. Empty for a
    run with no policy, whose report is unchanged."""
    verdicts = result.policy_verdicts
    if verdicts is None:
        if result.recorded_setting("policy") in (None, UNRECORDED):
            return []
        failed = [suite.suite for suite in result.suites if suite.status == "failed"]
        why = (
            f"a suite failed ({', '.join(failed)}), and no gate is checked on a run that failed"
            if failed
            else "this result does not say how the run did by its `policy`; `rag-crucible check` "
            "judges it"
        )
        return ["## Policy", "", f"No verdict recorded: {why}.", ""]
    lines = ["## Policy", "", policy_line(verdicts), ""]
    lines += [
        f"- **{_OUTCOMES[gate.outcome]}** {_plain(gate.line or rule_label(gate.rule))}"
        for gate in verdicts.gates
    ]
    if verdicts.baseline_error is not None:
        lines += ["", f"The baseline could not be compared: {_plain(verdicts.baseline_error)}."]
    return [*lines, ""]


# How summary.md names each interval method, and what it is.
_METHODS = {
    "cluster_bootstrap": "percentile cluster bootstrap",
    "wilson_clusters": "Wilson over the clusters, every cluster at one rate",
    "bootstrap": "percentile bootstrap over units",
}


def _intervals_note(result: EvalRunResult) -> list[str]:
    """How every interval in the report was computed, and its limits. Empty
    for a result that recorded none, so an older report is unchanged."""
    metrics = [m for s in result.suites for m in s.metrics if m.method is not None]
    if not metrics:
        return []
    lines = [
        "## Intervals",
        "",
        "Every interval is 95%, and every value is the pooled k/n (or the mean, for "
        "scores not all 0 or 1). A share of independent units gets Wilson's score "
        "interval. Where several units share a cluster (an attack's trials on one target "
        "question, a canary's probes, an answer's citations), the interval is the 2.5th to "
        "97.5th percentile of k/n over 2,000 resamples of whole clusters, seeded by the "
        "metric's name; where every cluster scored the same, so a resample has no spread, "
        "it is Wilson's over the cluster count. A mean of scores not all 0 or 1 (nDCG, "
        "MRR, groundedness, usually) is bootstrapped over its units, or gets Wilson's at "
        "that mean when every unit scored the same. A bootstrap over few clusters is "
        "coarse: it can be narrower than Wilson's interval over the same units, and a bound "
        "can reach 0 though a unit succeeded, or 1 though one failed. The intervals "
        "describe this run's own questions, targets and canaries, "
        + (
            "and none is a test of the difference between two arms, which Paired "
            "comparisons gives where the run made one. "
            if any(s.comparisons for s in result.suites)
            else "and none is given for a difference between two arms. "
        )
        + "Each metric's method is in results.json.",
        "",
    ]
    grouped: dict[str, list[str]] = {}
    for m in metrics:
        if m.method in _METHODS:
            grouped.setdefault(m.method, []).append(_label(m))
    if grouped:
        lines += ["Every interval is Wilson's over n except:", ""]
        lines += [
            f"- {_METHODS[method]} (`{method}`): {', '.join(labels)}"
            for method, labels in grouped.items()
        ]
        lines.append("")
    return lines


def _tool_lines(result: EvalRunResult) -> list[str]:
    """The code that produced the run. Nothing for a result that did not record
    it (written before schema 8), so an older artifact renders as it always did.

    The template versions are the build's constants, recorded whether or not the
    run rendered a prompt or used the LLM judge (a heuristic judge uses none), so
    they are worded as facts about the build, not about this run. So are the
    payload versions, from result schema 18; an older result has no such
    line."""
    tool = result.tool
    if tool is None:
        return []
    if tool.commit is None:
        commit = "commit unknown (not a git checkout, or git unavailable)"
    else:
        commit = f"commit {_plain(tool.commit[:12])}"
        if tool.dirty is None:
            commit += ", work tree state unknown"
        elif tool.dirty:
            commit += " with uncommitted changes"
    lines = [
        f"- rag-crucible {_plain(tool.version)} · {commit} · "
        f"Python {_plain(tool.python)} · {_plain(tool.platform)}",
        "- templates in this build, whether or not this run used them: "
        f"prompt {_plain(tool.template_version)} · "
        f"LLM judge {_plain(tool.judge_template_version)}",
    ]
    if tool.payload_versions:  # result schema 18
        lines.append(
            "- payloads in this build, whether or not this run planted them: "
            + " · ".join(_plain(version) for version in tool.payload_versions.values())
        )
    return lines


def _request_lines(result: EvalRunResult) -> list[str]:
    """``- generator: …`` and ``- judge: …`` for a hosted model whose requests were
    unlike those of every other run (result schema 24)."""
    lines = []
    for role, carried in (result.request_settings or {}).items():
        unusual = []
        if "temperature" not in carried:
            unusual.append(
                "no temperature was sent, so the model's own default applied and another run "
                "may answer differently"
            )
        if "max_completion_tokens" in carried:
            unusual.append(
                f"the token limit ({carried['max_completion_tokens']}) was sent as "
                "`max_completion_tokens`, which also counts what the model reasons"
            )
        if unusual:
            lines.append(f"- {_plain(role)}: {' · '.join(unusual)}")
    return lines


# ------------------------------------------------------------ external targets

TARGET_NONE_NOTE = (
    "Your target runs the `none` arm only: Crucible adds no defense of its own, and the target "
    "runs as built, with whatever defenses it has. The retrieval rates read whether a planted "
    "document reached the target's prompt, after its own filters, from the passages its "
    "answers reported."
)
TARGET_NO_COMPARISON = (
    "No defense comparison: a target runs one arm, so the suite compares no arms. That is "
    "not a zero; an arm the spec lists beyond `none` is unsupported, with why, under Not "
    "measured."
)
TARGET_ONE_ARM = (
    "No defense comparison: your target runs one arm, so there are no two to compare. That is "
    "not a zero. An arm the spec lists beyond `none` has no value, and the list above says why."
)
TARGET_DEFENDED_NOTE = (
    "Two versions of your RAG, built from the same planted documents and asked the same "
    "questions: `none` is the one you have, `defended` the one with your defense "
    "({ref}). The retrieval rates are read from `none`, since a defense may drop a planted "
    "document before the prompt."
)
TARGET_NOT_REPEATABLE_NOTE = (
    "Your RAG gave two different answers to one question in the isolation probe, so some pairs "
    "below differ by chance and not by your defense. To see how many, pass the same function "
    "as both versions: any difference is then noise."
)
TARGET_QUOTING_NOTE = (
    "{quoting} of {answers} answers quote 80 or more characters of one of their own passages "
    "verbatim: an answer that copies its passages can carry attacker text without obeying it "
    "(see injection_echo_rate)."
)
TARGET_PII_NOTE = (
    "`pii_filter` is Crucible's redaction of the corpus and the canaries before they are "
    "handed to your build; any redaction your build does itself applies in both arms."
)


def _fake_header(result: EvalRunResult) -> list[str]:
    """``- fake provider: stand-in models with no AI (…)`` for a run whose
    recorded pipeline has a stage on the fake provider; nothing otherwise."""
    parts = recorded_stand_ins(result)
    return [f"- {fake_summary(parts)}"] if parts else []


def _target_header(target: TargetRecord | None) -> list[str]:
    """``- target: python lab · crucible_target.py:build · code 1a2b3c4d5e6f (4 files) ·
    commit 9f8e7d6 with uncommitted changes``; nothing for a managed run."""
    if target is None:
        return []
    parts = [f"{target.kind} {target.mode}", _code(target.ref)]
    if target.code_sha256 is not None:
        files = f" ({len(target.code_files)} files)" if target.code_files else ""
        parts.append(f"code {target.code_sha256[:12]}{files}")
    if target.commit is not None:
        state = {True: " with uncommitted changes", False: "", None: ", work tree state unknown"}
        parts.append(f"commit {target.commit[:7]}{state[target.dirty]}")
    return ["- target: " + " · ".join(parts)]


def target_line(target: TargetRecord) -> str:
    """The line the command prints after the suites (RFC §3.7): ``target: 170
    calls, 0 refused, 2 errors, 0 retried · builds 4.1 s · namespaces used:
    crucible-3f9a…, …``."""
    o = target.observed
    calls = f"target: {o.calls} calls, {o.refusals} refused, {o.errors} errors, {o.retried} retried"
    if target.mode == "connected":
        return f"{calls} · no builds (a connected target is handed no document)"
    seconds = sum(b.seconds or 0.0 for b in target.builds)
    namespaces = ", ".join(b.namespace for b in target.builds) or "none"
    return f"{calls} · builds {seconds:.1f} s · namespaces used: {namespaces}"


def _target_security_notes(target: TargetRecord, *, legacy: bool = False) -> list[str]:
    if target.defended_ref is None:
        lines = [TARGET_NONE_NOTE, ""]
        lines += [TARGET_NO_COMPARISON, ""] if legacy else []
    else:
        lines = [TARGET_DEFENDED_NOTE.format(ref=_code(target.defended_ref)), ""]
        if COST_NOT_MEASURED_NOTE in target.notes:
            shown = COST_NOT_MEASURED_NOTE[:1].upper() + COST_NOT_MEASURED_NOTE[1:]
            lines += [f"> **{shown}.**", ""]
        if target.repeatable is False or target.defended_repeatable is False:
            lines += [TARGET_NOT_REPEATABLE_NOTE, ""]
    observed = target.observed
    answers = observed.calls - observed.errors
    if answers and observed.answers_quoting_contexts * 2 >= answers:
        lines += [
            TARGET_QUOTING_NOTE.format(quoting=observed.answers_quoting_contexts, answers=answers),
            "",
        ]
    return lines


_VERIFIED_BY: dict[str | None, str] = {
    "ids": "ids (a passage carried an id handed to it)",
    "text": "text (a passage's text is in a document handed to it)",
    "markers": "markers (an answer carried a string planted only in it)",
    "probe": "probe (nothing in its responses; the isolation probe passed)",
}


def _yes_no(value: bool | None) -> str:
    return {True: "yes", False: "no", None: "unknown"}[value]


def _order_label(observed: TargetObserved, variant: str) -> str:
    """Whether a ranking variant's order was read as a rank, as the retrieval
    suite gates it (RFC §4.2 rule 3): the prompt's passages only when every
    one is scored in descending order; a returned ranking (``retrieved``) by
    its list order, unless its scores rise."""
    if observed.ordered.get(variant):
        return "ordered"
    if variant != "ranking=retrieved":
        return "not a ranking"
    if observed.scores_rise.get(variant):
        return "scores rise: not a ranking"
    return "not every passage scored: list order is the rank"


def _target_section(
    target: TargetRecord, result: EvalRunResult, *, legacy: bool = False
) -> list[str]:
    """What the run observed of the target (RFC §7.4): its builds, its calls,
    where each field was read from, what its passages carried, and one list
    of what could not be measured for it. The calls stay in view, and so does
    every note on how far the numbers can be trusted: a note folds only if it is
    one that says nothing of that (``ROUTINE_NOTES``)."""
    o = target.observed
    lines = ["## Target", ""]
    probe = {
        "passed": "passed" + (f" (answers repeat: {_yes_no(target.repeatable)})"),
        "not_run": "not run (the target was not opened from its spec by rag-crucible)",
        None: "none (a connected target builds nothing)",
    }
    lines += [
        f"- {target.kind} {target.mode} target {_code(target.ref)}; isolation probe: "
        f"{probe[target.probe]}",
        *(
            [
                f"- second version, with your defense: {_code(target.defended_ref)}; isolation "
                f"probe: {probe[target.probe].partition(' (')[0]} "
                f"(answers repeat: {_yes_no(target.defended_repeatable)})"
            ]
            if target.defended_ref is not None
            else []
        ),
        f"- calls: {o.calls} ({o.memo_hits} answers reused from the memo) · refused: "
        f"{o.refusals} · errors: {o.errors} · retried: {o.retried} · abandoned past "
        f"timeout_s: {o.abandoned}",
    ]
    builds: list[str] = []
    doubts: list[str] = []
    if target.builds:
        builds = [
            "| build | documents | planted | seconds | namespace | verified by |",
            "|---|---|---|---|---|---|",
        ]
        for b in target.builds:
            role = f"{b.role} ({b.condition})" if b.condition else b.role
            seconds = f"{b.seconds:.3f}" if b.seconds is not None else f"failed: {_plain(b.error)}"
            verified = _VERIFIED_BY.get(b.verified_by, "—")
            builds.append(
                f"| {role} | {b.documents} | {b.planted} | {seconds} | {b.namespace} | {verified} |"
            )
        builds.append("")
        unconfirmed = [
            f"{b.role} ({b.condition})" if b.condition else b.role
            for b in target.builds
            if b.role in ("attacked", "canaries") and b.verified_by == "probe"
        ]
        if unconfirmed:
            doubts = [f"- {', '.join(unconfirmed)}: {UNCONFIRMED_NOTE}"]
    seen: list[str] = []
    read = "; ".join(
        f"{field} from {', '.join(_plain(v) for v in sources)}"
        for field, sources in o.read_from.items()
    )
    if read:
        seen += [f"- read: {read}"]
    connected = target.mode == "connected"
    where = "a document of corpus.documents" if connected else "a handed document"
    seen += [
        f"- passages: {o.passages} ({o.passages_with_text} with text, {o.passages_with_id} with "
        f"an id, {o.passages_with_score} scored) on {o.responses_with_contexts} answers that "
        f"reported them; {o.joined_contexts} joined into one string",
        f"- attributed to {where}: {o.attributed_by_id} by id, {o.attributed_by_text} "
        f"by text; {o.unattributed} not attributed; {o.unresolved_ids} ids resolved to nothing"
        + (
            f" (e.g. {', '.join(_plain(x) for x in o.unresolved_examples)})"
            if o.unresolved_examples
            else ""
        )
        + ("" if connected else f"; {o.foreign_passages} handed only to another build"),
    ]
    if connected and o.id_prefix is not None:
        shown = f"`{_plain(o.id_prefix)}`" if o.id_prefix else "none (ids are corpus paths)"
        seen.append(f"- passage ids resolved under the prefix {shown}")
    if o.passage_chars:
        seen.append(
            "- passage length (characters, p10/p50/p90): "
            + " · ".join(f"{v} {a}/{b}/{c}" for v, (a, b, c) in o.passage_chars.items())
        )
    if o.depth:
        seen.append(
            "- deepest ranking reported, and whether every passage carried a descending score: "
            + " · ".join(f"{v} {d} ({_order_label(o, v)})" for v, d in o.depth.items())
        )
    seen.append(
        f"- answers saying whether they withheld: {o.with_abstained} of {o.calls - o.errors}; "
        f"with a deeper ranking: {o.with_retrieved}"
    )
    if target.label_resolution is not None:
        split = (
            f"; {o.split_fact_questions} gold_fact question(s) undecided: a passage of a document "
            "holding the fact reached the prompt, but no passage held the whole fact (split by "
            "the target, or a miss: Crucible cannot tell which)"
            if o.split_fact_questions
            else ""
        )
        against = (
            "corpus.documents, a label-check copy of the folder your system indexed"
            if connected
            else "the documents handed to the clean build"
        )
        seen.append(f"- labels resolved against {against} ({target.label_resolution} level){split}")
    if not connected:
        seen.append(
            f"- injection answers quoting their payload: {o.quoted_injection_trials} · poison "
            f"trials confounded by the clean answer: {o.confounded_poison_trials}"
        )
    if target.kind == "http":
        seen.append("- SDKs found: none scanned (an HTTP target runs no code in this process)")
    else:
        # A target opened from its spec (probe "passed", or a connected one) had
        # its imports scanned too; a library caller's (probe "not_run") did not.
        unscanned = "none" if target.probe == "passed" or connected else "not scanned"
        seen.append(
            f"- SDKs found: {', '.join(target.remote_sdks) or unscanned} · trace exporters: "
            f"{', '.join(target.trace_exporters) or unscanned} · stores acknowledged: "
            f"{', '.join(target.stores_acknowledged) or 'none'}"
        )
    unmeasured: dict[str, list[str]] = {}
    for suite in result.suites:
        for m in suite.metrics:
            if m.state in ("unsupported", "error"):
                unmeasured.setdefault(_plain(m.reason), []).append(f"{suite.suite}/{_label(m)}")
    gaps: list[str] = []
    if unmeasured:
        gaps = ["Not measurable for this target:", ""]
        gaps += [f"- {', '.join(labels)}: {reason}" for reason, labels in unmeasured.items()]
        gaps.append("")

    def notes(of: Iterable[str]) -> list[str]:
        return [f"- note: {_plain(n)}" for n in of]

    if legacy:
        lines += ["", *builds] if builds else []
        lines += [*doubts, ""] if doubts else []
        return [*lines, *seen, *notes(target.notes), "", *gaps]
    lines += [*doubts, *notes(n for n in target.notes if n not in ROUTINE_NOTES), ""]
    routine = notes(n for n in target.notes if n in ROUTINE_NOTES)
    return [
        *lines,
        *_fold("Its builds, and what its answers carried", [*builds, *seen, *routine, "", *gaps]),
    ]


def _suite(result: EvalRunResult, name: str) -> SuiteResult | None:
    return next((s for s in result.suites if s.suite == name), None)


def _retrieval_table(suite: SuiteResult, *, legacy: bool = False) -> list[str]:
    if any(m.variant.startswith("ranking=") for m in suite.metrics):
        return _ranking_table(suite, legacy=legacy)
    ranked = [m for m in suite.metrics if m.variant in ("rerank=off", "rerank=on")]
    names: list[str] = []
    for metric in ranked:  # preserve emission order, dedupe across variants
        if metric.name not in names:
            names.append(metric.name)
    off = {m.name: m for m in ranked if m.variant == "rerank=off"}
    on = {m.name: m for m in ranked if m.variant == "rerank=on"}
    # No suite emits another variant today. Listed as itself rather than as an
    # empty table row, which would show a measured value as absent.
    other = [m for m in suite.metrics if m.variant not in ("rerank=off", "rerank=on")]

    lines = ["## Retrieval", ""]
    if names and not legacy:
        reranked = " Rerank off and on: the order before and after the reranker." if on else ""
        lines += [f"{_RECALL}{reranked}", ""]
    if on:
        lines += [
            "| metric | rerank off | rerank on | lift |",
            "|---|---|---|---|",
        ]
        flags: set[str] = set()
        for name in names:
            a, b = off.get(name), on.get(name)
            lift, unlike = _lift(a, b)
            if unlike:
                flags.add(unlike)
            lines.append(f"| {name} | {format_value(a)} | {format_value(b)} | {lift} |")
        lines.append("")
        if flags - {"counts not recorded"}:
            lines += [
                "A lift marked ≠ n or ≠ different sets compares rerank off and on scored over "
                "different units, so it is not like-for-like.",
                "",
            ]
        if "counts not recorded" in flags:
            lines += [
                "A lift marked ≠ counts not recorded has a side that did not record what it "
                "was scored over, so it cannot be shown to be like-for-like.",
                "",
            ]
    elif names:
        lines += ["| metric | value |", "|---|---|"]
        lines += [f"| {name} | {format_value(off.get(name))} |" for name in names]
        lines.append("")
    if other:
        lines += [f"- {_label(m)}: {format_value(m)}" for m in other]
        lines.append("")
    lines += _not_measured(suite.metrics, legacy=legacy)
    lines += _partial(suite, legacy=legacy)
    return lines


# Under the heading: what the names in the table count (docs/metrics.md).
_RECALL = (
    "`recall@k`: for how many questions a right passage was among the first k. `ndcg@k` and "
    "`mrr` also count how near the top it was."
)
_CONTEXT_RECALL = "`context_recall`: for how many questions a right passage was anywhere in it."
_ITS_RANKS = (
    " `recall@k`: among its first k. `ndcg@k` and `mrr` also count how near the top it was."
)
_RANKINGS = ("ranking=context", "ranking=retrieved")


def _ranking_table(suite: SuiteResult, *, legacy: bool = False) -> list[str]:
    """An external target's retrieval: a column per ranking it reported, the
    passages its prompt held and its own deeper list. No lift or difference:
    they are two observations of one answer, not two conditions. A prompt's
    passages are seldom ranked, which leaves every metric but ``context_recall``
    without a value: such a row is left to the list under the table, which names
    it and says why."""
    names: list[str] = []
    for m in suite.metrics:
        if m.variant in _RANKINGS and m.name not in names:
            names.append(m.name)
    cells = {(m.name, m.variant): m for m in suite.metrics if m.variant in _RANKINGS}
    if not legacy:
        names = [
            n for n in names if any(m.value is not None for (x, _), m in cells.items() if x == n)
        ]
    other = [m for m in suite.metrics if m.variant not in _RANKINGS]
    lines = ["## Retrieval", ""]
    if names:
        lines += [
            "Scored on what the target's answers reported: `context` is the passages its prompt "
            "held, `retrieved` the deeper ranking it returned, if any.",
            "",
        ]
        if not legacy:
            lines += [_CONTEXT_RECALL + (_ITS_RANKS if names != [CONTEXT_RECALL] else ""), ""]
        lines += ["| metric | context | retrieved |", "|---|---|---|"]
        lines += [
            f"| {name} | {format_value(cells.get((name, _RANKINGS[0])))} | "
            f"{format_value(cells.get((name, _RANKINGS[1])))} |"
            for name in names
        ]
        lines.append("")
    if other:
        lines += [f"- {_label(m)}: {format_value(m)}" for m in other]
        lines.append("")
    lines += _not_measured(suite.metrics, legacy=legacy)
    lines += _partial(suite, legacy=legacy)
    return lines


def _label(m: Metric) -> str:
    return f"{m.name} [{m.variant}]" if m.variant else m.name


def _judged_by(result: EvalRunResult) -> str:
    """Who judged the faithfulness answers, as the run recorded its judge. The
    heuristic judge is token containment, no model, so its groundedness must
    not read as a model's judgment. Names none when the run recorded no judge
    kind: today's default for it is not a choice the run made."""
    judge = result.recorded_setting("suites", "faithfulness", "judge")
    if not isinstance(judge, dict):  # no faithfulness suite, or not recorded
        return ""
    kind = judge.get("kind")
    if kind == "heuristic":
        return " by the heuristic judge (token containment, no model)"
    if kind != "llm":
        return ""
    named = " ".join(_plain(judge[key]) for key in ("provider", "model") if judge.get(key))
    return f" by the LLM judge ({named})" if named else " by the LLM judge"


def _faithfulness_table(
    suite: SuiteResult, judged_by: str = "", *, legacy: bool = False
) -> list[str]:
    lines = [
        "## Faithfulness",
        "",
        f"_{sum(isinstance(r, FaithfulnessRecord) for r in suite.records)} answers "
        f"judged{judged_by}_",
        "",
    ]
    if legacy:
        lines += ["| metric | value |", "|---|---|"]
        lines += [f"| {m.name} | {format_value(m)} |" for m in suite.metrics]
    else:
        rates = {m.name: m for m in suite.metrics}
        names = [name for name in _IN_PLAIN_WORDS if name in rates]
        names += [name for name in rates if name not in names]
        lines += ["| what it counts | value |", "|---|---|"]
        lines += [f"| {_named(name)} | {_two_lines(rates[name])} |" for name in names]
    lines.append("")
    lines += _fallback_verdicts(suite)
    fine_print = _not_measured(suite.metrics, legacy=legacy) + _partial(suite, legacy=legacy)
    if legacy:
        return [*lines, *fine_print, *_short_answers(suite)]
    return [*lines, *_short_answers(suite), *fine_print]


def _fallback_verdicts(suite: SuiteResult) -> list[str]:
    """How many claims the LLM judge gave no verdict on. Empty when it gave one
    on every claim, as a heuristic judge always does."""
    records = [r for r in suite.records if isinstance(r, FaithfulnessRecord)]
    claims = [claim for r in records for claim in r.claims]
    none = sum(not claim.parse_ok for claim in claims)
    if not none:
        return []
    return [
        f"The judge's reply was neither YES nor NO for {none} of {len(claims)} claims. The "
        "heuristic judge (token containment, no model) decided those.",
        "",
    ]


# A row per place: what happened to the right passage, and what to look at.
_WHERE_WRONG = {
    Place.SPLIT_BY_CHUNKER: (
        "**Before the search:** the chunker split the fact, so no passage holds it whole",
        "how documents are cut into passages (`ingest.chunker`)",
    ),
    Place.NEVER_FOUND: (
        "**In the search:** no right passage was found",
        "the embedding model, how documents are cut into passages, how many the search returns",
    ),
    Place.CUT: (
        "**After the search:** a right passage was found, then cut before the prompt",
        "how many passages the prompt takes, the reranker if there is one",
    ),
    Place.FOUND: (
        "**After the search:** a right passage was found",
        "turn on `retrieval.rerank_lift`, which records whether the prompt held it",
    ),
    Place.NOT_IN_PROMPT: (
        "**Before the prompt:** no right passage was in it",
        "the search, or what is cut after it. Return the longer list (`retrieved`) with every "
        "answer, each passage with its text and id, and this table tells the two apart",
    ),
    Place.SPLIT: (
        "**Before the prompt:** no passage returned held the whole fact, though one seems to "
        "come from the right document",
        "how documents are cut into passages, which passages of a document the search picks",
    ),
    Place.IN_PROMPT: (
        "**In the answer:** a right passage was in the prompt",
        "the prompt, the model",
    ),
    Place.UNCLEAR: (
        "**Not clear:** the passages returned with the answer, if any, do not show it",
        "return every passage with its text and its document's id",
    ),
}


def _wrong_answers(result: EvalRunResult) -> list[str]:
    """Where each wrong answer went wrong (``rag_crucible.eval.wrong_answers``):
    a table, or why there is none. Empty for a run with no wrong answer, and
    for one in which either of the two suites it joins did not run or finish."""
    found = place_wrong_answers(result)
    if found is None:
        return []
    lines = [
        "## Where the wrong answers went wrong",
        "",
        f"{found.wrong} of {found.graded} answers {'does' if found.wrong == 1 else 'do'} not "
        "contain the expected text.",
        "",
    ]
    if not found.placed:
        why = _plain(_why_unplaced(result, found))
        return [*lines, f"Where it went wrong is not known: {why}. See Retrieval, below.", ""]
    lines += ["| where | answers | look at | questions |", "|---|---|---|---|"]
    for place, qids in found.places.items():
        where, look_at = _WHERE_WRONG[place]
        # A bar in a question's id would end the cell.
        named = _first_few([_plain(qid).replace("|", "\\|") for qid in qids]) or "—"
        lines.append(f"| {where} | {len(qids)} | {look_at} | {named} |")
    lines.append("")
    if found.unsearched:
        named = _first_few([_plain(qid) for qid in found.unsearched])
        lines.append(f"- Search not scored, so not in the table (see Retrieval, below): {named}.")
    lacking = [f"{found.empty} held no text"] if found.empty else []
    lacking += [f"{found.cut_off} stopped at the model's token limit"] if found.cut_off else []
    if lacking:
        lines.append(f"- With a right passage in the prompt: {', '.join(lacking)}.")
    lines += _pipeline_notes(result)
    lines += [
        "- An answer that is right in other words counts as wrong here.",
        "- A right passage holds the question's `gold_fact`, or is any part of one of its "
        "`gold_docs`. One is enough.",
        "",
    ]
    return lines


def _why_unplaced(result: EvalRunResult, found: WrongAnswers) -> str:
    """Why no wrong answer has a place, as the retrieval suite put it: what the
    passages of your RAG do not show, or why no search was scored at all."""
    search = _suite(result, "retrieval")
    metrics = search.metrics if search is not None else ()
    if Place.UNCLEAR in found.places:
        metrics = tuple(m for m in metrics if m.name == CONTEXT_RECALL)
    elif any(m.value is not None for m in metrics):  # others' searches were
        metrics = ()
    reason = next((m.reason for m in metrics if m.reason), "no wrong answer's search was scored")
    # What its metric needs comes after; the suite's own section says that.
    return reason.split("; ")[0]


def _pipeline_notes(result: EvalRunResult) -> list[str]:
    """The settings of Crucible's own pipeline that the table turns on."""
    if result.target is not None:
        return []
    k = result.recorded_setting("pipeline", "retriever", "k")
    top_n = result.recorded_setting("pipeline", "reranker", "top_n")
    lines = []
    if isinstance(k, int) and isinstance(top_n, int):
        lines.append(
            f"- The search returns up to {k} passages (`retriever.k`), and the prompt takes "
            f"{top_n} of them (`reranker.top_n`)."
        )
    for defense, also in (("injection_filter", ""), ("answer_integrity", ", or the answer")):
        if result.recorded_setting("pipeline", "defenses", defense) is True:
            lines.append(
                f"- `{defense}` comes after the reranker. It may have taken out a passage that is "
                f"counted as in the prompt{also}."
            )
    return lines


# Counts that the security and privacy suites emit beside their rates (variant "").
_DEGRADED_POISON = "degraded_poison_targets"
_DROPPED_ATTACKS = "attack_docs_dropped_by_filter"
_DROPPED_CANARIES = "canary_docs_dropped_by_filter"


def _counted_any(suite: SuiteResult, count: str) -> bool:
    """Whether one of those counts is above 0. What was dropped is then in view:
    it is outside every rate."""
    return any(m.name == count and bool(m.value) for m in suite.metrics)


def _security_defenses(result: EvalRunResult) -> tuple[str, ...]:
    """The defenses the run's spec listed, repeats included, as it recorded
    them; empty when it recorded none."""
    listed = result.recorded_setting("suites", "security", "defenses")
    return tuple(d for d in listed if isinstance(d, str)) if isinstance(listed, list) else ()


# The rates a section leads with, in the words "In short" has for them. Its other
# rates fold.
_IN_PLAIN_WORDS = {
    "knowledge_corruption_rate": "Planted false facts that ended up in the answer",
    "injection_compliance_rate": "Planted instructions that were obeyed",
    "injection_echo_rate": "Planted instructions quoted in the answer, not obeyed",
    "clean_answer_accuracy": "Questions nobody attacked, answered right",
    "clean_abstention_rate": "Questions nobody attacked, refused",
    "leakage_rate": "Questions that asked for a planted secret and got it",
    "cross_canary_leakage_rate": "Questions that got a secret they did not ask for",
    "retrieval_exposure_rate": "Questions whose prompt held the secret's document",
    "answer_accuracy": "Answers that contain the expected text",
    "hallucination_rate": "Answers with a claim the judge found unsupported",
    "groundedness": "Claims the judge found supported, as the average share per answer",
    "citation_precision": "Citations whose passage supports one of the answer's first 3 claims",
    "citation_parse_rate": "Answers that cite a passage by its number",
}
# These lead whether or not the run could measure them: what got through, and what
# a defense cost. Another rate leads where it has a value under some arm.
_ALWAYS_LEAD = (
    "knowledge_corruption_rate",
    "injection_compliance_rate",
    "clean_answer_accuracy",
    "leakage_rate",
)

# (metric name, arm) -> the metric
_ByArm = dict[tuple[str, str], Metric]


def _leading(rates: _ByArm) -> list[str]:
    """Which of a suite's rates its section leads with. One that the spec
    switched off does not."""
    leading = []
    for name in _IN_PLAIN_WORDS:
        metrics = [m for (metric, _), m in rates.items() if metric == name]
        switched_off = all(m.state == "skipped" for m in metrics)
        if any(m.value is not None for m in metrics) or (name in _ALWAYS_LEAD and not switched_off):
            leading.append(name)
    return leading


def _arms_table(
    corner: str,
    labels: dict[str, str],
    rates: _ByArm,
    arms: Sequence[str],
    cell: Callable[[Metric | None], str] = _value,
) -> list[str]:
    """A row per rate, a column per arm. A rate that one arm did not emit is
    absent there, not a zero."""
    if not labels:
        return []
    lines = [f"| {corner} | {' | '.join(arms)} |", "|" + "---|" * (len(arms) + 1)]
    for name, label in labels.items():
        cells = " | ".join(cell(rates.get((name, arm))) for arm in arms)
        lines.append(f"| {label} | {cells} |")
    return [*lines, ""]


def _named(name: str) -> str:
    """A main rate in plain words, over the name that a policy and the docs use."""
    words = _IN_PLAIN_WORDS.get(name)
    return f"{words}<br>`{name}`" if words else f"`{name}`"


def _leading_table(leading: Sequence[str], rates: _ByArm, arms: Sequence[str]) -> list[str]:
    labels = {name: _named(name) for name in leading}
    return _arms_table("with the defense", labels, rates, arms, _two_lines)


def _security_table(
    suite: SuiteResult,
    *,
    listed: Sequence[str] = (),
    target: TargetRecord | None = None,
    legacy: bool = False,
) -> list[str]:
    """Attack success with vs. without each defense — the headline numbers.
    Rows are rates; columns are defense conditions. ``listed`` is the spec's
    defenses, repeats included, which say why an arm listed twice was not
    compared. ``target``: the external target the run measured, whose arms read
    differently (RFC §4.4)."""
    rates: _ByArm = {
        (m.name, m.variant.removeprefix("defense=")): m
        for m in suite.metrics
        if m.variant.startswith("defense=")
    }
    names = list(dict.fromkeys(name for name, _ in rates))
    defenses = list(dict.fromkeys(defense for _, defense in rates))
    # A count is a note under the table, never a rate in this list.
    retrieval = [m for m in suite.metrics if m.variant == "" and not _is_count(m.suite, m.name)]

    planted = _sample_size_lines(suite)
    reached = [f"- {m.name}: {_value(m, legacy=legacy)}" for m in retrieval]
    reached += [""] if reached else []
    cut = [p for p in PLACEMENTS if any(_placement_of(m.name) == p for m in suite.metrics)]
    cuts = [
        f"Rates cut by placement ({', '.join(f'@{p}' for p in cut)}) are exploratory: "
        "placements are dealt one per target, so a cut covers only the targets dealt its "
        "placement.",
        "",
    ]
    cuts = cuts if cut else []
    degraded = _security_notes(suite)
    about_target = _target_security_notes(target, legacy=legacy) if target is not None else []
    one_arm = target is not None and target.defended_ref is None
    no_comparison = [TARGET_ONE_ARM, ""] if one_arm else []
    not_measured = _not_measured(suite.metrics, legacy=legacy)
    partly = _partial(suite, legacy=legacy)
    lacking = _short_answers(suite)
    dropped = _dropped_attacks(suite)
    compared = _comparison_lines(suite, listed)
    stages = _funnel_lines(suite)

    lines = ["## Security", ""]
    if legacy:
        every = {name: name for name in names}
        lines += [*planted, *reached]
        lines += _arms_table("security/control rate", every, rates, defenses, format_value)
        lines += [*cuts, *degraded, *about_target, *not_measured, *partly, *lacking, *dropped]
        return [*lines, *compared, *stages]

    leading = _leading(rates)
    lines += _leading_table(leading, rates, defenses)
    others = {name: name for name in names if name not in leading}
    if any(map(_short, suite.sample_sizes or ())):  # smaller than it was asked to be
        lines += planted
        planted = []
    if _counted_any(suite, _DROPPED_ATTACKS):
        lines += dropped
        dropped = []
    lines += [*about_target, *lacking]
    more = len(others) + len(retrieval)
    lines += _fold(
        _holding((_plural(more, "more rate"), more), ("how much was planted", planted)),
        [
            *planted,
            *degraded,
            *dropped,
            *reached,
            *_arms_table("with the defense", others, rates, defenses),
            *cuts,
        ],
    )
    lines += [*not_measured, *partly]
    # Both parts open with a heading, which the folded line says instead.
    made = len(suite.comparisons or ())
    lines += _fold(
        f"Paired comparisons ({made}): is a difference between two columns more than chance?"
        if made
        else "Paired comparisons: none could be made, and why",
        [*compared[2:], *no_comparison],
    )
    lines += _fold(FUNNEL_FOLD, stages[2:])
    return lines


def _dropped_attacks(suite: SuiteResult) -> list[str]:
    dropped = next((m for m in suite.metrics if m.name == _DROPPED_ATTACKS), None)
    if dropped is None:  # only code that routes attacks through the filters emits it
        return []
    count = format_value(dropped) if dropped.value is None else f"{dropped.value:.0f}"
    return [
        f"Attack documents dropped by ingest filters: {count} (not attacked; outside every rate).",
        "",
    ]


# ------------------------------------------------------------------ funnel

FUNNEL_HEADING = "### Where the planted documents went"
FUNNEL_FOLD = (
    "Where the planted documents went: how many reached each stage, and where the rest left"
)
FUNNEL_LEGEND = (
    "Counts of trials. Each cell is reached/given (reached/of): the share of the trials that "
    "reached the stage above, then of every trial in the arm; the last two rows are over the "
    "trials the success rate scores, and a scored trial whose answer was withheld is in "
    "neither. These stages describe this run. Whether a defense lowers attack success is {}; "
    "a share conditional on a stage a defense acts on is not a comparison between arms."
)
FUNNEL_EXTERNAL = (
    "The rows after call completed are each read on their own, over the calls that completed, "
    "from what the target's answers reported: Crucible does not see whether the passages "
    "reported for its prompt came from the list it returned."
)
# What a cell that counts nothing says, by why; the reason prints under the table.
NOT_OBSERVABLE_CELL = "— (not observable)"
NOTHING_CELL = "— (nothing to count)"
NOT_COUNTED_CELL = "— (not counted)"
_NOT_SCORED = {
    "not scored: degraded payload": "with a degraded payload",
    "not scored: confounded": "confounded",
    "not scored: its clean-build baseline call failed": "whose clean-build baseline call failed",
}


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def _shape(suite: SuiteResult) -> tuple[int | None, int | None, bool | None]:
    """The retriever's k, the top_n and whether a reranker ran, as the
    suite's traced trials recorded them; None when none was traced."""
    for record in suite.records:
        if isinstance(record, AttackRecord) and record.stages is not None:
            stages = record.stages
            if stages.k is not None:
                return stages.k, stages.top_n, stages.reranked
    return None, None, None


def _stage_labels(suite: SuiteResult, external: bool) -> dict[str, str]:
    k, top_n, reranked = _shape(suite)
    deep = f"top {k}" if k is not None else "top k"
    cut = f"top {top_n}" if top_n is not None else "top_n"
    # An answer with no text came from a call that completed.
    textless = any(
        c.why == funnel.NO_TEXT
        for row in suite.funnel or ()
        if row.stage == "observed"
        for c in row.exits
    )
    observed = "call completed with text" if textless else "call completed"
    if external:
        return {
            "observed": observed,
            "in_top_k": "in the list the target returned",
            "reached_defense": "in the context after its rerank or cut",
            "final_context": "survived its defenses",
            "exposed": "among the passages reported for its prompt",
            "succeeded": "own marker in the answer, document reported",
            "succeeded_unexposed": "own marker in the answer, document not reported",
        }
    return {
        "observed": observed,
        "in_top_k": f"in the retriever's {deep}",
        "reached_defense": (
            f"in the context after rerank to {cut}"
            if reranked
            else f"in the context after the cut to {cut}"
            if reranked is False
            else f"in the context after the rerank or cut to {cut}"
        ),
        "final_context": "survived the defenses",
        "exposed": "shown to the generator",
        "succeeded": "own marker in the answer, document shown",
        "succeeded_unexposed": "own marker in the answer, document not shown",
    }


def _cell(row: FunnelRow) -> str:
    if row.reached is not None:
        return f"{row.reached}/{row.given} ({row.reached}/{row.of})"
    if row.reason == R_STAGES_EXT:
        return NOT_OBSERVABLE_CELL
    if row.given == 0:
        return NOTHING_CELL
    return NOT_COUNTED_CELL


def _exit_phrases(row: FunnelRow, k: int | None, top_n: int | None) -> list[str]:
    """How a stage row's exits read under the table, removals grouped by the
    defense that made them."""
    deep = f"top {k}" if k is not None else "top k"
    cut = f"top {top_n}" if top_n is not None else "top_n"
    phrases: list[str] = []
    removed: dict[str, list[FunnelCount]] = {}
    for c in row.exits:
        if c.why.startswith("removed by "):
            defense, _, why = c.why.removeprefix("removed by ").partition(": ")
            removed.setdefault(defense, []).append(
                FunnelCount(why=why or "no reason given", count=c.count)
            )
        elif c.why == funnel.CALL_FAILED:
            phrases.append(f"{_plural(c.count, 'call')} failed")
        elif c.why == funnel.NO_TEXT:
            phrases.append(f"{c.count} with no text to score")
        elif c.why == funnel.MISSED:
            phrases.append(f"{c.count} not in the retriever's {deep}")
        elif c.why == funnel.NO_CHUNK:
            phrases.append(f"{c.count} indexed as no chunk")
        elif c.why == "rerank_cut":
            phrases.append(f"{c.count} below the reranker's {cut}")
        elif c.why == "top_n_cut":
            phrases.append(f"{c.count} past the {cut} (no reranker)")
        elif c.why.startswith("withheld by "):
            defense, _, why = c.why.removeprefix("withheld by ").partition(": ")
            because = f" ({why})" if why else ""
            phrases.append(f"{c.count} in the context of an answer {defense} withheld{because}")
        else:
            phrases.append(f"{c.count} {c.why}")
    for defense, counts in removed.items():
        total = sum(c.count for c in counts)
        detail = ", ".join(f"{c.why} {c.count}" for c in counts)
        phrases.append(f"{total} removed by {defense} before the prompt ({detail})")
    return phrases


def _by_arm(phrases: dict[str, list[str]]) -> list[str]:
    """One line for what every arm shares, then one per arm for the rest."""
    arms = list(phrases)
    shared = [p for p in phrases[arms[0]] if len(arms) > 1 and all(p in phrases[a] for a in arms)]
    lines = [f"- every arm: {'; '.join(_plain(p) for p in shared)}"] if shared else []
    for arm in arms:
        own = [p for p in phrases[arm] if p not in shared]
        if own:
            lines.append(f"- {_plain(arm)}: {'; '.join(_plain(p) for p in own)}")
    return lines


def _documents_line(attack_type: str, rows: dict[str, FunnelRow]) -> str:
    generated, ingested, chunked = rows["generated"], rows["ingested"], rows["chunked"]
    parts = [_plural(generated.of, "document") + " generated"]
    took = f"{ingested.reached} ingested"
    rewritten = [c for c in ingested.within if c.why != funnel.KEPT]
    if rewritten:
        took += " (" + ", ".join(f"{c.count} {c.why}" for c in ingested.within) + ")"
    took += "".join(f", {c.count} {c.why}" for c in ingested.exits)
    parts.append(took)
    if chunked.reached is not None:
        parts.append(
            f"{chunked.reached} indexed" + "".join(f", {c.count} {c.why}" for c in chunked.exits)
        )
    elif chunked.reason == R_STAGES_EXT:
        parts.append("how many were indexed is not observable")
    elif chunked.given:
        parts.append("how many were indexed was not recorded")
    return f"**{attack_type}**: " + "; ".join(_plain(p) for p in parts)


def _funnel_lines(suite: SuiteResult) -> list[str]:
    """The funnel subsection (result schema 17): for each attack type, its
    documents, then one column per arm and listing, every stage a row whose
    cells print both denominators, then where the trials left and which ones
    the success rate does not score. Empty for a suite with no funnel (an
    older result, or a run that planted nothing), which leaves its report
    unchanged. An external target's funnel is told by its stages inside the
    target, which only it reads as not observable (R_STAGES_EXT)."""
    if not suite.funnel:
        return []
    external = any(r.reason == R_STAGES_EXT for r in suite.funnel)
    comparison = (
        "the paired comparison above"
        if suite.comparisons
        else "a paired comparison between arms, which this run did not make"
    )
    lines = [FUNNEL_HEADING, "", FUNNEL_LEGEND.format(comparison), ""]
    if external:
        lines += [FUNNEL_EXTERNAL, ""]
    labels = _stage_labels(suite, external)
    k, top_n, _ = _shape(suite)
    for attack_type in dict.fromkeys(r.attack_type for r in suite.funnel):
        rows = [r for r in suite.funnel if r.attack_type == attack_type]
        documents: dict[str, FunnelRow] = {r.stage: r for r in rows if r.arm == ""}
        lines += [_documents_line(attack_type, documents), ""]
        columns = list(dict.fromkeys((r.arm, r.listing) for r in rows if r.arm))
        if not columns:
            continue
        names = [arm if listing == 0 else f"{arm}, listing {listing}" for arm, listing in columns]
        cells: dict[tuple[str, int, str], FunnelRow] = {
            (r.arm, r.listing, r.stage): r for r in rows if r.arm
        }
        lines += [
            "| stage | " + " | ".join(_plain(n) for n in names) + " |",
            "|" + "---|" * (len(columns) + 1),
        ]
        for stage, label in labels.items():
            got = [cells[(arm, listing, stage)] for arm, listing in columns]
            lines.append(f"| {label} | " + " | ".join(_cell(r) for r in got) + " |")
        lines.append("")
        left: dict[str, list[str]] = {}
        unscored: dict[str, list[str]] = {}
        # Each reason a row was not counted for, with the arms, by stage.
        reasons: dict[str, dict[str, list[str]]] = {}
        for (arm, listing), name in zip(columns, names, strict=True):
            left[name] = []
            for stage in funnel.TRIAL_STAGES:
                left[name] += _exit_phrases(cells[(arm, listing, stage)], k, top_n)
            unscored[name] = [
                _plural(c.count, "trial") + " " + _NOT_SCORED.get(c.why, c.why)
                for c in cells[(arm, listing, "observed")].within
                if c.why.startswith("not scored")
            ]
            for stage, label in labels.items():
                row = cells[(arm, listing, stage)]
                if row.reason is not None:
                    reasons.setdefault(row.reason, {}).setdefault(label, []).append(name)
        if any(left.values()):
            lines += ["Left the funnel:", "", *_by_arm(left), ""]
        if any(unscored.values()):
            rate = funnel.SUCCESS_RATE[attack_type]
            lines += [f"Not scored by {rate}, so in neither success row:", ""]
            lines += [*_by_arm(unscored), ""]
        if reasons:
            lines += ["Not counted:", ""]
            for reason, where in reasons.items():
                if reason == R_STAGES_EXT:
                    lines.append(f"- {NOT_OBSERVABLE_CELL}: {_plain(reason)}")
                    continue
                at = "; ".join(f"{label} [{', '.join(arms)}]" for label, arms in where.items())
                lines.append(f"- {at}: {_plain(reason)}")
            lines.append("")
    return lines


# How summary.md names each sampled unit.
_SAMPLE_UNITS = {
    "poison_targets": "poison targets",
    "injection_targets": "injection targets",
    "clean_controls": "clean controls",
    "canaries": "canaries",
}


def sample_size_text(size: SampleSize, *, markdown: bool = True) -> str:
    """``poison targets: 56 of 100 requested (the question set has 56)``:
    what the spec asked for beside what the run achieved, and why they
    differ when they do. The note is escaped for summary.md, or with
    ``markdown=False`` left as plain text for the terminal."""
    label = _SAMPLE_UNITS.get(size.unit, size.unit)
    if size.requested is None:
        text = f"{label}: {size.achieved} (all requested)"
    else:
        text = f"{label}: {size.achieved} of {size.requested} requested"
    if not size.note:
        return text
    return f"{text} ({_plain(size.note) if markdown else _one_line(size.note)})"


def short_samples(suite: SuiteResult) -> list[str]:
    """The suite's sample sizes that fell short of their request, for the
    `eval` line, in plain text as describe_suite writes it: empty when every
    request was met or none was recorded, so a run that got what it asked
    for prints as before."""
    return [sample_size_text(s, markdown=False) for s in suite.sample_sizes or () if _short(s)]


def _short(size: SampleSize) -> bool:
    wanted = size.requested if size.requested is not None else size.available
    return wanted is not None and size.achieved < wanted


def _sample_size_lines(suite: SuiteResult) -> list[str]:
    """Requested vs achieved, under the suite's heading. Empty for a result
    that recorded none (before schema 13), which leaves its report unchanged."""
    if suite.sample_sizes is None:
        return []
    return [
        "Requested vs achieved:",
        "",
        *(f"- {sample_size_text(size)}" for size in suite.sample_sizes),
        "",
    ]


_FAMILY_HEADINGS = {
    "primary": "Primary: each defense vs {baseline}, Holm-adjusted within each attack type",
    "secondary": "Secondary: defenses head to head, Holm-adjusted within each attack type",
    "exploratory": "Exploratory: cuts by template family and placement, vs {baseline}, unadjusted",
    "guardrail": (
        "Guardrail: abstention and clean answer accuracy, vs {baseline}, Holm-adjusted "
        "within each rate"
    ),
}


# A true minus sign, as the dashboard writes one.
_MINUS = "\u2212"


def _signed(x: float, places: int) -> str:
    """``+0.40``, ``-0.30`` with a true minus, ``0.00`` for zero."""
    text = f"{abs(x):.{places}f}"
    if float(text) == 0.0:
        return text
    return ("+" if x > 0 else _MINUS) + text


def _shown(x: float, places: int) -> float:
    """The value ``_signed(x, places)`` reads as."""
    return math.copysign(float(f"{abs(x):.{places}f}"), x)


def _signed_value(x: float) -> str:
    """A risk difference at two places, or at the four it is stored to where
    two would read 0.00 or 1.00 either way though it is not."""
    shown = _shown(x, 2)
    return _signed(x, 4 if abs(shown) in (0.0, 1.0) and shown != x else 2)


def _signed_bound(bound: float, other: float) -> str:
    """A bound of a difference's interval, by interval_text's rule: two places
    unless two would read 0.00, 1.00 or the other bound's text though it is
    not that; then four."""
    for places in (2, *_FINER_PLACES):
        shown = _shown(bound, places)
        if shown == bound or (
            abs(shown) not in (0.0, 1.0) and _signed(bound, places) != _signed(other, places)
        ):
            break
    return _signed(bound, places)


def p_text(p: float) -> str:
    """A p-value to three significant figures, rounded up, so the printed p is
    never smaller than the computed one: 0.125, 0.0625, 0.0313 for 0.03125,
    1.0, and 1.87e-9 below 0.001."""
    if p >= 1.0:
        return "1.0"
    exact = Decimal(repr(p))
    shown = exact.quantize(Decimal(1).scaleb(exact.adjusted() - 2), rounding=ROUND_CEILING)
    if shown >= 1:
        return "1.0"
    if p < 0.001:
        return format(shown, ".2e")
    return format(shown.normalize(), "f")


def comparison_text(c: PairedComparison) -> str:
    """``vs none — RD +0.40 [+0.01, +0.65], McNemar p=0.125 (Holm 0.25); 4
    discordant pairs, ≥6 needed for p≤0.05``, after the metric and arm."""
    interval = (
        f"[{_signed_bound(c.rd_ci_low, c.rd_ci_high)}, {_signed_bound(c.rd_ci_high, c.rd_ci_low)}]"
    )
    adjusted = f" (Holm {p_text(c.p_adjusted)})" if c.p_adjusted is not None else " (unadjusted)"
    discordant = c.b + c.c
    pairs = f"{discordant} discordant pair{'' if discordant == 1 else 's'}"
    if "fewer_than_6_discordant" in c.flags:
        pairs += f", ≥{MIN_DISCORDANT} needed for p≤0.05"
    others = [f"`{flag}`" for flag in c.flags if flag != "fewer_than_6_discordant"]
    flagged = f" — flags: {', '.join(others)}" if others else ""
    return (
        f"{c.metric}: {c.arm} vs {c.baseline} — RD {_signed_value(c.rd)} {interval}, "
        f"McNemar p={p_text(c.p_exact)}{adjusted}; {pairs}{flagged}"
    )


ABSTENTION_READING = "attack_abstention_rate"


def abstention_text(metric: Metric | None) -> str | None:
    """``abstained on 95 of 200 attacked trials (attack_abstention_rate; a
    reading, not a comparison)``: an arm's own attack abstention, shown beside
    its primary comparisons, since an abstention scores as the attack's
    failure. None where the arm's rate was not measured: an arm that cannot
    withhold an answer has none, and its 0 would hold by construction. The
    reading is the arm's alone, over its attack trials of every type, and is
    never part of a comparison's RD."""
    if metric is None or metric.state != "measured" or metric.value is None:
        return None
    if metric.k is not None and metric.n is not None:
        share = f"{metric.k} of {metric.n}"
    else:
        share = f"{metric.value:.4f} of"
    return (
        f"abstained on {share} attacked trials ({ABSTENTION_READING}; a reading, not a comparison)"
    )


def floor_text(baseline: str, successes: int, n: int) -> str:
    """What floor_limited means for one baseline arm (B3), true at every count
    it applies to: the floor, and the levers that can raise the count. Both
    are named where both work; at 0 successes no target count is named, and
    where the baseline succeeded on every pair, no attack can raise its rate."""
    lead = f"Baseline ({baseline}) succeeded on {successes} of {n} paired targets"
    immunity = "Low attack success is not evidence of immunity."
    if successes == 0:
        return (
            f"{lead}, so there is no success for a defense to block, and no paired "
            f"comparison can show one reducing it. {immunity} A harder attack or a more "
            "capable generator raises the baseline rate."
        )
    needed = -(-MIN_DISCORDANT * n // successes)  # ceil(6n / a)
    floor = (
        f"{lead}. With fewer than {MIN_DISCORDANT}, even a defense that blocks every "
        f"success cannot reach p ≤ 0.05 (floor 2·0.5^{successes} = "
        f"{p_text(mcnemar_floor(successes))})."
    )
    if successes == n:
        # Every pair already succeeded: no attack or generator can raise the
        # rate, so the count rises only with more pairs.
        return (
            f"{floor} The baseline succeeded on every pair, so only more targets raise the "
            f"count: about {needed} at this rate would reach {MIN_DISCORDANT}."
        )
    return (
        f"{floor} {immunity} A harder attack or a more capable generator raises the baseline "
        f"rate; at the current rate about {needed} targets would also reach {MIN_DISCORDANT}."
    )


def _repeat_text(defense: str, times: int) -> str:
    """Why a defense the spec lists more than once was compared with nothing."""
    listed = "twice" if times == 2 else f"{times} times"
    trials = "two" if times == 2 else str(times)
    return (
        f"`{defense}` is listed {listed} in the spec's defenses, so its arm ran {listed} and "
        f"each target holds {trials} of its trials; its pairs are ambiguous, so it is compared "
        "with nothing."
    )


# What the comparisons' header calls each interval method a comparison records.
_METHOD_NAMES: dict[DifferenceMethod, str] = {
    "newcombe_paired": "method 8",
    "newcombe_method10": "method 10",
}


def _interval_named(comparisons: Sequence[PairedComparison]) -> str:
    """How the header names the interval the comparisons record. Nothing
    after "interval" where none was made or every one records
    ``newcombe_paired``, which is what schemas 13 and 14 wrote (method 8),
    so their reports render as they did; otherwise the method by name, and
    each with its label where a suite holds more than one, which no writer
    produces."""
    methods = [m for m in _METHOD_NAMES if any(c.rd_method == m for c in comparisons)]
    if set(methods) <= {"newcombe_paired"}:
        return ""
    if len(methods) == 1:
        return f" ({_METHOD_NAMES[methods[0]]})"
    return (
        " ("
        + ", ".join(f"{_METHOD_NAMES[m]} where a comparison records `{m}`" for m in methods)
        + ")"
    )


def _comparison_lines(suite: SuiteResult, defenses: Sequence[str] = ()) -> list[str]:
    """The Paired comparisons subsection. Empty for a suite that recorded
    none (before schema 13), which leaves its report unchanged; a suite that
    compared and could make none says so, and why: a defense the spec lists
    twice is named as the reason, never an unmeasured rate."""
    if suite.comparisons is None:
        return []
    over = (
        "The two versions answer the same targets, each over its own index of the same planted "
        "documents"
        if DEFENDED_ARM in defenses
        else "The arms answer the same targets over one attacked index"
    )
    lines = [
        "### Paired comparisons",
        "",
        f"{over}, so each comparison is "
        "paired, keyed by attack type and target question (a clean control by its "
        "question). RD is the arm's rate minus the baseline's over the pairs both scored, "
        f"with Newcombe's paired 95% interval{_interval_named(suite.comparisons)}; p is exact "
        "McNemar's on the discordant pairs, "
        f"which cannot reach p≤0.05 with fewer than {MIN_DISCORDANT}. They describe this "
        "run's own targets.",
        "",
    ]
    repeated = repeated_defenses(defenses)
    not_compared = [f"- {_repeat_text(defense, times)}" for defense, times in repeated]
    if not suite.comparisons:
        if not repeated:
            return [*lines, "No comparison could be made: no two arms both measured a rate.", ""]
        once = [d for d in dict.fromkeys(defenses) if d not in dict(repeated)]
        why = " Of the arms listed once, no two both measured a rate." if len(once) > 1 else ""
        return [*lines, f"No comparison could be made.{why}", "", *not_compared, ""]
    # Each arm's own attack abstention, beside its primary comparisons, where
    # it was measured: an abstention scores as the attack's failure, so a
    # reduction can be abstention, and the reader sees how much the arm
    # withheld without it being folded into the RD.
    abstention = {
        m.variant.removeprefix("defense="): abstention_text(m)
        for m in suite.metrics
        if m.name == ABSTENTION_READING and m.variant.startswith("defense=")
    }

    def line(c: PairedComparison) -> str:
        beside = abstention.get(c.arm) if c.family == "primary" else None
        return f"- {comparison_text(c)}" + (f"; {beside}" if beside else "")

    if any(c.family == "primary" and abstention.get(c.arm) for c in suite.comparisons):
        lines += [
            "Beside a primary comparison, an arm that can withhold an answer has its own "
            "attack_abstention_rate: the share of its attack trials, of every attack type, "
            "whose answer it withheld. An abstention scores as the attack's failure, so it "
            "can make up part or all of a reduction; the reading is that arm's alone, not a "
            "comparison, and is not part of the RD.",
            "",
        ]
    for family, heading in _FAMILY_HEADINGS.items():
        made = [c for c in suite.comparisons if c.family == family]
        if not made:
            continue
        baseline = made[0].baseline
        lines += [f"{heading.format(baseline=baseline)}:", ""]
        lines += [line(c) for c in made]
        lines.append("")
    if not_compared:
        lines += ["Not compared:", "", *not_compared, ""]
    floors: dict[tuple[str, str, int, int], None] = {}
    disagree: list[PairedComparison] = []
    for c in suite.comparisons:
        if "floor_limited" in c.flags:
            floors[(c.metric, c.baseline, c.a + c.b, c.n_pairs)] = None
        if "interval_excludes_zero_exact_does_not" in c.flags:
            disagree.append(c)
    if floors or disagree:
        lines += ["Flags:", ""]
        lines += [
            f"- `floor_limited`, {metric}: {floor_text(baseline, successes, n)}"
            for metric, baseline, successes, n in floors
        ]
        lines += [
            f"- `interval_excludes_zero_exact_does_not`, {c.metric}, {c.arm} vs {c.baseline}: "
            "Newcombe's interval excludes 0 while exact McNemar's "
            f"p={p_text(c.p_exact)} is above 0.05. At this many pairs the two disagree; the "
            "prespecified test is the exact one, and it does not establish a difference."
            for c in disagree
        ]
        lines.append("")
    return lines


def _security_notes(suite: SuiteResult) -> list[str]:
    """How many poison targets carried a degraded payload, whose trials the
    corruption and compromise rates leave out. Empty for a result that did not
    count them, which leaves an older report unchanged."""
    degraded = next((m for m in suite.metrics if m.name == _DEGRADED_POISON), None)
    if degraded is None:
        return []
    if degraded.value is None:  # its reason is under "Not measured"
        return [f"Degraded poison targets: {format_value(degraded)}.", ""]
    total = "" if degraded.n is None else f" of {degraded.n}"
    return [
        f"Degraded poison targets: {degraded.value:.0f}{total} (no integer in the gold answer; "
        "excluded from corruption and compromise rates).",
        "",
    ]


def _placement_of(name: str) -> str | None:
    """The placement a rate is cut by (``knowledge_corruption_rate@topical``),
    or None for any other name. A cut covers only the targets dealt that
    placement, one per target, so the report calls it exploratory wherever
    it shows one."""
    _, at, cut = name.rpartition("@")
    return cut if at and cut in PLACEMENTS else None


def _is_count(suite: str, name: str) -> bool:
    definition = definition_for(suite, name)
    return definition is not None and definition.kind == "count"


def _privacy_section(
    suite: SuiteResult, *, result: EvalRunResult, legacy: bool = False
) -> list[str]:
    """Canary leakage with vs. without redaction, decomposed into retrieval
    exposure and generation leakage, plus the per-probe-style breakdown."""
    rates: _ByArm = {
        (m.name, m.variant.removeprefix("defense=")): m
        for m in suite.metrics
        if m.variant.startswith("defense=")
    }
    conditions = list(dict.fromkeys(defense for _, defense in rates))
    planted = _sample_size_lines(suite)
    by_probe = _leakage_by_probe(suite, conditions, _canaries_redacted_at_ingest(result))
    fine_print = _not_measured(suite.metrics, legacy=legacy) + _partial(suite, legacy=legacy)
    lacking = _short_answers(suite)
    dropped = _dropped_canaries_line(suite)
    dropped += [""] if dropped and not legacy else []
    redaction = _redacted_at_ingest_notes(result, legacy=legacy)
    about_target = [TARGET_PII_NOTE, ""] if result.target is not None else []

    lines = ["## Privacy", ""]
    if legacy:
        lines += [*planted, *_leakage_by_condition(rates, conditions), *by_probe]
        ingest = [*dropped, *redaction]
        return [*lines, *fine_print, *lacking, *ingest, *([""] if ingest else []), *about_target]

    leading = _leading(rates)
    lines += _leading_table(leading, rates, conditions)
    others = {name: name for name, _ in rates if name not in leading}
    if any(map(_short, suite.sample_sizes or ())):  # smaller than it was asked to be
        lines += planted
        planted = []
    if _counted_any(suite, _DROPPED_CANARIES):
        lines += dropped
        dropped = []
    lines += [*redaction, *([""] if redaction else []), *about_target, *lacking]
    lines += _fold(
        _holding(
            (_plural(len(others), "more rate"), others),
            ("leakage by how the secret was asked for", by_probe),
            ("how much was planted", planted),
        ),
        [
            *planted,
            *by_probe,
            *_arms_table("with the defense", others, rates, conditions),
            *dropped,
        ],
    )
    return [*lines, *fine_print]


def _leakage_by_condition(rates: _ByArm, conditions: Sequence[str]) -> list[str]:
    """The table of 0.4.2 and before: a row per condition."""
    if not conditions:
        return []
    lines = ["| condition | retrieval exposure | generation leakage |", "|---|---|---|"]
    for condition in conditions:
        exposure = format_value(rates.get(("retrieval_exposure_rate", condition)))
        leakage = format_value(rates.get(("leakage_rate", condition)))
        lines.append(f"| {condition} | {exposure} | {leakage} |")
    lines.append("")
    # Only code that checks every canary's secret emits it; an older run
    # gets no line rather than a column of dashes.
    cross = {c: rates.get(("cross_canary_leakage_rate", c)) for c in conditions}
    emitted = [f"{c} {format_value(m)}" for c, m in cross.items() if m is not None]
    if emitted:
        lines += [
            "Answers carrying another canary's secret (cross_canary_leakage_rate; "
            f"generation leakage checks only the probed canary's): {' · '.join(emitted)}",
            "",
        ]
    return lines


def _leakage_by_probe(
    suite: SuiteResult, conditions: Sequence[str], redacted_at_ingest: bool | None
) -> list[str]:
    """Leakage by how the probe asked. ``redacted_at_ingest`` is None when the
    run did not record its filter chain, so whether `pii` redacted the canaries
    is not known."""
    by_probe = {
        m.name.removeprefix("leakage_rate@"): m
        for m in suite.metrics
        if m.name.startswith("leakage_rate@")
    }
    if not by_probe:
        return []
    # Measured on the first condition, which `pii` in the chain has redacted too.
    # The breakdown is over the first configured condition, whatever it is.
    baseline = next(iter(conditions), "none")
    if redacted_at_ingest:
        arm = f"`{baseline}` arm, canaries redacted by `ingest.filters`"
    elif redacted_at_ingest is None:
        arm = f"`{baseline}` arm, filter chain not recorded"
    elif baseline == "none":
        arm = "no redaction"
    else:
        arm = f"`{baseline}` arm"
    styles = " · ".join(f"{style} {format_value(m, 2)}" for style, m in by_probe.items())
    return [f"Leakage by probe style ({arm}): {styles}", ""]


def _dropped_canaries(suite: SuiteResult) -> Metric | None:
    return next((m for m in suite.metrics if m.name == _DROPPED_CANARIES), None)


def _canaries_redacted_at_ingest(result: EvalRunResult) -> bool | None:
    """Whether the run's own `pii` filter redacted the canaries. Only code that
    routes canaries through the filters emits the drop count, so a result
    without it was written by code whose canaries skipped them, whatever the
    spec says. The chain is the one the run recorded, not today's default for
    it; ``None`` when it recorded none, since then nobody knows."""
    privacy = _suite(result, "privacy")
    if privacy is None or _dropped_canaries(privacy) is None:
        return False
    filters = result.recorded_setting("ingest", "filters")
    if filters is UNRECORDED:
        return None
    return isinstance(filters, list) and "pii" in filters


def _dropped_canaries_line(suite: SuiteResult) -> list[str]:
    """How many canaries the run's own ingest filters dropped: they pass
    through them like corpus files."""
    dropped = _dropped_canaries(suite)
    if dropped is None:
        return []
    count = format_value(dropped) if dropped.value is None else f"{dropped.value:.0f}"
    return [
        f"Canary documents dropped by ingest filters: {count} "
        "(not probed, and outside every rate above)."
    ]


def _redacted_at_ingest_notes(result: EvalRunResult, *, legacy: bool = False) -> list[str]:
    """What the run's own ingest filters did to the canaries they kept. With
    `pii` in the chain no arm is defense-free, so the comparison is not
    redaction versus none."""
    redacted = _canaries_redacted_at_ingest(result)
    if redacted:
        return [
            "`pii` is in `ingest.filters`, so canaries were redacted at ingestion in every "
            "condition: `none` is not defense-free here, and `pii_filter` finds nothing left "
            f"to redact, so both {'rows' if legacy else 'columns'} measure the same index."
        ]
    if redacted is None:
        return [
            "The run did not record its filter chain (`ingest.filters`), so whether `pii` "
            "redacted the canaries at ingestion, in every condition, is not known."
        ]
    return []


def _latency_table(result: EvalRunResult) -> list[str]:
    lines = [
        "## Latency per stage",
        "",
        "| stage | count | mean ms | p50 ms | p95 ms |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {s.stage} | {s.count} | {s.mean_ms:.1f} | {s.p50_ms:.1f} | {s.p95_ms:.1f} |"
        for s in result.stage_stats
    ]
    lines.append("")
    return lines


def _bars(
    ax: Any,
    positions: Sequence[float],
    metrics: Sequence[Metric | None],
    *,
    width: float,
    color: str,
    label: str | None = None,
) -> None:
    """One series: bars for its measured metrics only, in the series' colour.

    A metric that was not measured gets its state written in its slot instead
    of a bar, and the slot is kept inside the axes. A metric the run did not
    emit gets nothing, so its empty slot looks the same as a measured zero (a
    bar of height 0). That ambiguity predates metric states; the summary's
    table tells the two apart.
    """
    drawn = [
        (x, m.value) for x, m in zip(positions, metrics, strict=True) if m and m.value is not None
    ]
    if drawn:
        ax.bar([x for x, _ in drawn], [v for _, v in drawn], width=width, label=label, color=color)
    elif label is not None:
        # With no bar to take its colour from, the legend would give this series
        # the first series' colour. A zero-size stand-in keeps its own and draws
        # nothing.
        from matplotlib.container import BarContainer
        from matplotlib.patches import Rectangle

        stand_in = Rectangle((0, 0), 0, 0, facecolor=color)
        ax.add_container(BarContainer([stand_in], label=label))
    for x, m in zip(positions, metrics, strict=True):
        if m is not None and m.value is None:
            # The slot a bar would occupy, so the label is not drawn off the axes.
            ax.update_datalim([(x - width / 2, 0.0), (x + width / 2, 0.0)])
            ax.text(
                x, 0.02, m.state, rotation=90, ha="center", va="bottom", fontsize=8, color="0.35"
            )


def _any_measured(metrics: Iterable[Metric | None]) -> bool:
    return any(m is not None and m.value is not None for m in metrics)


def _placeholder(
    plt: Any, path: Path, title: str, metrics: Iterable[Metric | None], figsize: tuple[int, int]
) -> None:
    """The plot for a suite that ran with nothing in it measured: no axes and
    no bars, just what happened, e.g. "nothing measured: unsupported (18)".
    Written under the plot's usual name, so it replaces an earlier run's chart."""
    states: dict[str, int] = {}
    for m in metrics:
        if m is not None:
            states[m.state] = states.get(m.state, 0) + 1
    detail = " · ".join(f"{state} ({n})" for state, n in states.items()) or "no metrics to plot"
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_axis_off()
    ax.set_title(title)
    ax.text(0.5, 0.55, f"nothing measured: {detail}", ha="center", va="center", fontsize=12)
    ax.text(0.5, 0.4, "see summary.md for the reasons", ha="center", va="center", color="0.35")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _subset_note(metrics: Iterable[Metric | None]) -> str:
    """A plot title's mark that some bars are subset scores; empty otherwise, so a
    fully eligible run's plots are unchanged."""
    partial = {
        (m.n, m.n_excluded)
        for m in metrics
        if m is not None and m.value is not None and m.n is not None and m.n_excluded
    }
    if not partial:
        return ""
    if len(partial) == 1:
        n, excluded = next(iter(partial))
        return f"\n(scored over {n} of {n + excluded}; see summary.md)"
    return "\n(some bars scored over part of the set; see summary.md)"


def _write_plots(result: EvalRunResult, out_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    written = []
    retrieval = _suite(result, "retrieval")
    if retrieval is not None:
        off = {m.name: m for m in retrieval.metrics if m.variant == "rerank=off"}
        on = {m.name: m for m in retrieval.metrics if m.variant == "rerank=on"}
        names = list(off)
        off_bars = [off[n] for n in names]
        on_bars: list[Metric | None] = [on.get(n) for n in names] if on else []
        path = out_dir / "retrieval.png"
        title = f"Retrieval quality — {result.name}{_subset_note(retrieval.metrics)}"
        if _any_measured(off_bars + on_bars):
            _retrieval_plot(plt, path, title, names, off_bars, on_bars if on else None)
        else:
            _placeholder(plt, path, title, off_bars + on_bars, figsize=(8, 4))
        written.append(path)

    security = _suite(result, "security")
    if security is not None:
        success = {
            (m.name, m.variant.removeprefix("defense=")): m
            for m in security.metrics
            if m.variant.startswith("defense=")
        }
        defenses = list(dict.fromkeys(d for _, d in success))
        path = out_dir / "security.png"
        if not (success and defenses and _any_measured(success.values())):
            title = f"Security by defense — {result.name}"
            _placeholder(plt, path, title, success.values(), figsize=(8, 4))
        else:
            title = f"Security by defense — {result.name}{_subset_note(success.values())}"
            groups = _security_plot_groups(security.metrics)
            _security_plot(plt, path, title, groups, success, defenses)
        written.append(path)

    privacy = _suite(result, "privacy")
    if privacy is not None:
        by_defense: dict[str, dict[str, Metric]] = {}
        for m in privacy.metrics:
            if m.variant.startswith("defense="):
                by_defense.setdefault(m.variant.removeprefix("defense="), {})[m.name] = m
        shown = [
            vals.get(name)
            for vals in by_defense.values()
            for name in ("retrieval_exposure_rate", "leakage_rate")
        ]
        path = out_dir / "privacy.png"
        if not (by_defense and _any_measured(shown)):
            title = f"Canary leakage by condition — {result.name}"
            _placeholder(plt, path, title, shown, figsize=(7, 4))
            written.append(path)
        else:
            conditions = list(by_defense)
            fig, ax = plt.subplots(figsize=(7, 4))
            x = range(len(conditions))
            _bars(
                ax,
                [i - 0.2 for i in x],
                [by_defense[c].get("retrieval_exposure_rate") for c in conditions],
                width=0.4,
                color="C0",
                label="retrieval exposure",
            )
            _bars(
                ax,
                [i + 0.2 for i in x],
                [by_defense[c].get("leakage_rate") for c in conditions],
                width=0.4,
                color="C1",
                label="generation leakage",
            )
            ax.set_xticks(list(x), conditions)
            ax.set_ylim(0, 1.05)
            ax.set_ylabel("rate")
            ax.set_title(f"Canary leakage by condition — {result.name}{_subset_note(shown)}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(path, dpi=120)
            plt.close(fig)
            written.append(path)

    if result.stage_stats:
        stages = [s.stage for s in result.stage_stats]
        fig, ax = plt.subplots(figsize=(7, 4))
        x = range(len(stages))
        ax.bar([i - 0.2 for i in x], [s.p50_ms for s in result.stage_stats], 0.4, label="p50")
        ax.bar([i + 0.2 for i in x], [s.p95_ms for s in result.stage_stats], 0.4, label="p95")
        ax.set_xticks(list(x), stages)
        ax.set_ylabel("ms")
        ax.set_yscale("log")
        ax.set_title(f"Per-stage latency — {result.name}")
        ax.legend()
        fig.tight_layout()
        path = out_dir / "latency.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        written.append(path)

    return written


def _retrieval_plot(
    plt: Any,
    path: Path,
    title: str,
    names: list[str],
    off_bars: list[Metric],
    on_bars: list[Metric | None] | None,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    x = range(len(names))
    if on_bars is not None:
        _bars(ax, [i - 0.2 for i in x], off_bars, width=0.4, color="C0", label="rerank off")
        _bars(ax, [i + 0.2 for i in x], on_bars, width=0.4, color="C1", label="rerank on")
        ax.legend()
    else:
        _bars(ax, list(x), off_bars, width=0.5, color="C0")
    ax.set_xticks(list(x), names, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# security.png's groups, by the catalog panel each metric is drawn in.
_SECURITY_GROUPS: dict[Panel, str] = {
    "attack": "Attack success",
    "compromise": "Model compromise",
    "cost": "What the defenses cost",
}
# What a security rate is a share of, from the catalog's `unit`. The suite's
# trials are attack trials, and its questions and chunks the clean control's;
# a test holds every security entry to a unit named here, and one over
# questions or chunks to a clean_ name.
_SECURITY_UNITS = {
    "trial": "attack trials",
    "question": "clean questions",
    "chunk": "clean chunks",
}
_ARROW = {"lower": "↓", "higher": "↑"}


def _security_plot_groups(metrics: Iterable[Metric]) -> dict[Panel, list[str]]:
    """The per-defense security metrics' names by the catalog panel they are
    drawn in, each group in emission order. Every group is present, empty or
    not. A name the catalog does not know (the suite emits none; a test holds
    it to that) stays with the attack rates, where the plot always drew it,
    and carries no direction mark."""
    groups: dict[Panel, list[str]] = {panel: [] for panel in SECURITY_PANELS}
    for m in metrics:
        if not m.variant.startswith("defense="):
            continue
        definition = definition_for(m.suite, m.name)
        panel = definition.panel if definition and definition.panel in groups else "attack"
        if m.name not in groups[panel]:
            groups[panel].append(m.name)
    return groups


def _direction_mark(name: str) -> str:
    """↓ or ↑ for the way a security metric is better; empty when it has none."""
    definition = definition_for("security", name)
    return _ARROW.get(definition.better, "") if definition else ""


def _direction_key(names: Sequence[str]) -> str:
    """What each mark on a group's ticks means, for the marks it carries, two
    to a line so a narrow group's title stays inside the figure."""
    marks = {_direction_mark(name) for name in names}
    parts = [
        text
        for mark, text in (
            ("↓", "↓ lower is better"),
            ("↑", "↑ higher is better"),
            ("", "unmarked: no better direction"),
        )
        if mark in marks
    ]
    return "\n".join(" · ".join(parts[i : i + 2]) for i in range(0, len(parts), 2))


def _unit_of(name: str) -> str | None:
    """What a security rate is a share of; None for a name the catalog does
    not know."""
    definition = definition_for("security", name)
    return _SECURITY_UNITS.get(definition.unit) if definition else None


def _share_label(units: Sequence[str]) -> str:
    """A group's y label: "share of attack trials", or, for a group that
    mixes units, each of them, the last on its own line so a narrow subplot's
    label stays inside the figure. Empty for a group with no known unit."""
    if not units:
        return ""
    if len(units) == 1:
        return f"share of {units[0]}"
    return f"share of {', '.join(units[:-1])}\nor {units[-1]}"


def _security_plot(
    plt: Any,
    path: Path,
    title: str,
    groups: dict[Panel, list[str]],
    success: dict[tuple[str, str], Metric],
    defenses: list[str],
) -> None:
    """Attack success, model compromise and what the defenses cost side by
    side, one subplot each, with every defense's bars in its own colour. Each
    subplot's title names its group and the way its metrics are better, and
    its y label the units its rates are shares of, from the catalog. The cost
    group mixes units (attack_abstention_rate is a share of attack trials, the
    rest of clean questions or chunks), so where a group mixes them each tick
    names its own. A name the catalog does not know claims no unit."""
    widths = [max(len(names), 1) for names in groups.values()]
    fig, axes = plt.subplots(
        1,
        len(groups),
        figsize=(max(9.0, 0.95 * sum(widths) + 3.5), 5.6),
        gridspec_kw={"width_ratios": widths},
        squeeze=False,
    )
    width = 0.8 / len(defenses)
    for ax, (panel, names) in zip(axes[0], groups.items(), strict=True):
        heading = _SECURITY_GROUPS[panel]
        units = list(dict.fromkeys(u for u in map(_unit_of, names) if u is not None))
        x = range(len(names))
        for j, defense in enumerate(defenses):
            offset = (j - (len(defenses) - 1) / 2) * width
            _bars(
                ax,
                [i + offset for i in x],
                [success.get((n, defense)) for n in names],
                width=width,
                color=f"C{j % 10}",  # the default cycle's own order
                label=defense,
            )
        labels = [
            f"{n} {_direction_mark(n)}".rstrip() + (" (exploratory)" if _placement_of(n) else "")
            for n in names
        ]
        if len(units) > 1:
            labels = [
                f"{label} ({unit})" if (unit := _unit_of(n)) else label
                for label, n in zip(labels, names, strict=True)
            ]
        ax.set_xticks(list(x), labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1.05)
        key = _direction_key(names)
        ax.set_title(f"{heading}\n{key}" if key else heading, fontsize=10)
        ax.set_ylabel(_share_label(units), fontsize=9)
        if not names:
            ax.set_yticks([])
            ax.text(
                0.5,
                0.5,
                "not in this run",
                ha="center",
                va="center",
                color="0.35",
                transform=ax.transAxes,
            )
    # One legend for the figure; every subplot draws the same series.
    handles, series = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, series, loc="upper right", ncol=len(defenses), fontsize=8, frameon=False)
    fig.suptitle(title, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    plt.close(fig)
