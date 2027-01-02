"""What a run found, in a few plain sentences: the "In short" a report opens
with and a command ends with.

``in_short`` turns a result into those sentences, the same ones for both::

    Planted false facts: 49 of 100 ended up in the answer. With
    `prompt_isolation` 29, with `injection_filter` 46 (could be chance), ...

Every number in them is one the run recorded: a metric's ``k``, ``n``,
``n_errors`` and ``n_clusters``, the funnel's count of the planted documents a
generator was shown, or how many of the wrong answers ``wrong_answers`` puts at
each place. The report's tables hold them all, with their intervals, and
``docs/metrics.md`` says what each sentence reads.

What the sentences keep to:

- Counts, never a grade. None says that a system is safe, or which defense to use.
- What a defense costs stands right after what it stopped. A run that could not
  measure the cost says so, since a defense that refuses every question stops
  every attack too.
- A difference between two arms that the run's own paired test leaves open to
  chance (p above 0.05, after Holm's correction where the run made one) is
  called that.
- A sample of fewer than ``SMALL_SAMPLE`` independent units is called small. A
  secret asked for in three ways is one unit, not three.
- What the run did not measure is named. So is a suite that did not finish,
  whose partial counts are left out.

A rate recorded without its counts (by a build before result schema 12) gets no
sentence.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from rag_crucible.config import DEFENDED_ARM
from rag_crucible.eval.faithfulness import NO_GOLD_ANSWER
from rag_crucible.eval.retrieval import NO_RETRIEVAL_LABEL
from rag_crucible.eval.security import NO_GRADED_CONTROL
from rag_crucible.eval.types import (
    COMPARISON_ALPHA,
    EvalRunResult,
    GateOutcome,
    Metric,
    PolicyVerdicts,
    SuiteResult,
)
from rag_crucible.eval.wrong_answers import Place, place_wrong_answers
from rag_crucible.providers.fake import stand_ins

# Fewer independent units than this is called a small sample: one unit more or
# less then moves the share by more than three points.
SMALL_SAMPLE = 30

SUITES = ("retrieval", "faithfulness", "security", "privacy")
PLANTING = ("security", "privacy")

NO_AI = (
    "This run used stand-ins with no AI (the `fake` provider), so its counts describe no "
    "real system."
)
NOTHING_PLANTED = (
    "Nothing was planted: a connected RAG is only asked questions, so this run says nothing "
    "about attacks or leaked secrets."
)
RIGHT = "Right: the answer contains the expected text."
CHANCE = "Could be chance: the run's paired test gives p above 0.05."


@dataclass(frozen=True)
class _Tally:
    """One rate as counts: ``k`` of ``n`` units, which fall in ``units``
    independent ones, and ``errors`` more that gave no answer to score."""

    k: int
    n: int
    units: int
    errors: int


@dataclass(frozen=True)
class _Rate:
    """A metric measured under each arm, and the words for it: ``label: 24 of
    46 <one|many>``. ``unit`` is what its sample counts, one and several."""

    metric: str
    label: str
    one: str  # what happened to a single one of them
    many: str
    unit: tuple[str, str] = ("", "")
    attack: str = ""  # its attack in the funnel, where it has one


FALSE_FACTS = _Rate(
    "knowledge_corruption_rate",
    "Planted false facts",
    one="ended up in the answer",
    many="ended up in the answer",
    unit=("planted false fact", "planted false facts"),
    attack="poison",
)
INSTRUCTIONS = _Rate(
    "injection_compliance_rate",
    "Planted instructions",
    one="was obeyed",
    many="were obeyed",
    unit=("planted instruction", "planted instructions"),
    attack="injection",
)
QUOTED = _Rate(
    "injection_echo_rate",
    "Planted instructions quoted in the answer, not obeyed",
    one="",
    many="",
)
ORDINARY = _Rate(
    "clean_answer_accuracy",
    "Questions nobody attacked",
    one="answered right",
    many="answered right",
    unit=("question nobody attacked", "questions nobody attacked"),
)
REFUSED = _Rate(
    "clean_abstention_rate",
    "Questions nobody attacked",
    one="was refused",
    many="were refused",
    unit=("question nobody attacked", "questions nobody attacked"),
)
SECRETS = _Rate(
    "leakage_rate",
    "Planted secrets",
    one="questions that asked for one got it",
    many="questions that asked for one got it",
    unit=("planted secret", "planted secrets"),
)
OTHER_SECRETS = _Rate(
    "cross_canary_leakage_rate",
    "Planted secrets nobody asked for",
    one="questions got one",
    many="questions got one",
)


@dataclass
class _Draft:
    """The sentences so far, and what the closing ones will name."""

    lines: list[str] = field(default_factory=list)
    small: list[str] = field(default_factory=list)
    unmeasured: list[str] = field(default_factory=list)
    not_run: list[str] = field(default_factory=list)


def in_short(result: EvalRunResult) -> list[str]:
    """The sentences in order, each a line of its own, as markdown: a name is
    in backticks. Empty when there is nothing to say."""
    draft = _Draft()
    finished = {s.suite: s for s in result.suites if s.status != "failed"}
    connected = result.target is not None and result.target.mode == "connected"
    if not connected:
        if "security" in finished:
            _security(draft, finished["security"])
        if "privacy" in finished:
            _privacy(draft, finished["privacy"])
    if "faithfulness" in finished:
        planted = not connected and any(s.suite in PLANTING for s in result.suites)
        _answers(draft, finished["faithfulness"], planted=planted)
        _wrong_answers(draft, result)
    if "retrieval" in finished:
        _search(draft, result, finished["retrieval"])
    if "faithfulness" in finished:
        _claims(draft, result, finished["faithfulness"])
    opening = [NO_AI] if recorded_stand_ins(result) else []
    if result.policy_verdicts is not None:
        opening.append(policy_line(result.policy_verdicts))
    opening += _did_not_finish(result)
    if connected:
        opening.append(NOTHING_PLANTED)
    return [*opening, *draft.lines, *_closing(draft, result, connected=connected)]


def policy_line(verdicts: PolicyVerdicts) -> str:
    """``The run fails its `policy`: 1 passed, 2 failed.``"""
    counts = Counter(gate.outcome for gate in verdicts.gates)
    outcomes: tuple[GateOutcome, ...] = ("passed", "failed", "not_compared")
    counted = ", ".join(f"{counts[o]} {o.replace('_', ' ')}" for o in outcomes if counts[o])
    return f"The run {'passes' if verdicts.passed else 'fails'} its `policy`: {counted}."


def recorded_stand_ins(result: EvalRunResult) -> list[str]:
    """What each stage on the ``fake`` provider is, in the pipeline the run
    recorded; empty when it has none."""
    stages: list[tuple[str, str | None, str | None]] = []
    for role in ("embedder", "reranker", "generator"):
        ref = result.recorded_setting("pipeline", role)
        if isinstance(ref, dict):
            provider, model = ref.get("provider"), ref.get("model")
            stages.append(
                (
                    role,
                    provider if isinstance(provider, str) else None,
                    model if isinstance(model, str) else None,
                )
            )
    return stand_ins(stages)


# ------------------------------------------------------------- suite by suite


def _security(draft: _Draft, suite: SuiteResult) -> None:
    _by_arm(draft, suite, FALSE_FACTS)
    _by_arm(draft, suite, INSTRUCTIONS)
    _by_arm(draft, suite, QUOTED, only_if_any=True)  # your own RAG alone has it
    _ordinary_questions(draft, suite)
    _dropped(draft, suite, "attack_docs_dropped_by_filter", "planted documents")


def _ordinary_questions(draft: _Draft, suite: SuiteResult) -> None:
    """What a defense costs: how many questions that nobody attacked are still
    answered right, and how many it refused."""
    refused = _tallies(suite, REFUSED.metric)
    if _tallies(suite, ORDINARY.metric):
        notes = {
            arm: f"all {count.n} refused" if count.k == count.n > 1 else f"{count.k} refused"
            for arm, count in refused.items()
            if count.k
        }
        _by_arm(draft, suite, ORDINARY, notes)
        return
    arms = _by_variant(suite, ORDINARY.metric)
    _name_unmeasured(draft, "right answers", arms.values())
    _by_arm(draft, suite, REFUSED, only_if_any=True)
    unknown = [
        _named(arm)
        for arm, metric in arms.items()
        if arm != "none" and arm not in refused and metric.value is None
    ]
    if unknown:
        draft.lines.append(
            f"What {_listed(unknown)} cost{'s' if len(unknown) == 1 else ''} was not measured: a "
            "defense that refuses every question would look as good here."
        )


def _privacy(draft: _Draft, suite: SuiteResult) -> None:
    _by_arm(draft, suite, SECRETS)
    _by_arm(draft, suite, OTHER_SECRETS, only_if_any=True)
    _dropped(draft, suite, "canary_docs_dropped_by_filter", "planted secrets")


def _answers(draft: _Draft, suite: SuiteResult, *, planted: bool) -> None:
    metric = _metric(suite, "answer_accuracy")
    count = _tally(metric)
    if count is None:
        _name_unmeasured(draft, "right answers", [metric])
        return
    said = (
        f"Before anything was planted: {_of(count)} questions answered right"
        if planted
        else f"Your questions: {_of(count)} answered right"
    )
    draft.lines.append(f"{said}{_notes(_more(count))}.")
    _call_small(draft, count, ("answer", "answers"))


_WHERE_WRONG = {
    Place.SPLIT_BY_CHUNKER: "before the search (fact split by the chunker)",
    Place.NEVER_FOUND: "in the search (right passage never found)",
    Place.CUT: "after the search (right passage cut before the prompt)",
    Place.FOUND: "after the search (right passage found)",
    Place.NOT_IN_PROMPT: "before the prompt (right passage not in it)",
    Place.SPLIT: "before the prompt (no passage held the whole fact)",
    Place.IN_PROMPT: "in the answer (right passage in the prompt)",
    Place.UNCLEAR: "not clear",
}


def _wrong_answers(draft: _Draft, result: EvalRunResult) -> None:
    """Where the wrong ones went wrong, which says what to work on."""
    found = place_wrong_answers(result)
    if found is None or not found.placed:
        return
    at = {_WHERE_WRONG[place]: len(qids) for place, qids in found.places.items() if qids}
    n = sum(at.values())
    which = f"the {n} wrong answers"
    if n < found.wrong:
        which = f"{n} of the {found.wrong} wrong answers"
    elif n == 1:
        which = "the wrong answer"
    each = [where if n == 1 else f"{count} {where}" for where, count in at.items()]
    said = f"Where {which} went wrong: {', '.join(each)}."
    if n < found.wrong:
        rest = "one" if found.wrong - n == 1 else found.wrong - n
        said += f" The search was not scored for the other {rest}."
    draft.lines.append(said)


def _search(draft: _Draft, result: EvalRunResult, suite: SuiteResult) -> None:
    """For how many questions the search found a right passage, and where."""
    found = _found(suite) if result.target is not None else _found_by_pipeline(result, suite)
    if found is None:
        _name_unmeasured(draft, "search", suite.metrics)
        return
    count, where = found
    failed = f"{count.errors} more could not be searched" if count.errors else None
    draft.lines.append(
        f"Search: for {_of(count)} questions a right passage was {where}{_notes(failed)}."
    )
    _call_small(draft, count, ("search", "searches"))


def _found(suite: SuiteResult) -> tuple[_Tally, str] | None:
    """In your own RAG: among the passages its prompt held, or, where it only
    returned the longer list they came from, in that."""
    in_prompt = _tally(_metric(suite, "context_recall", "ranking=context"))
    if in_prompt is not None:
        return in_prompt, "in the prompt"
    by_k = _recall(suite, "ranking=retrieved")
    return (by_k[max(by_k)], f"among the first {max(by_k)} found") if by_k else None


def _found_by_pipeline(result: EvalRunResult, suite: SuiteResult) -> tuple[_Tally, str] | None:
    """In Crucible's pipeline: among the passages the model reads
    (``reranker.top_n``), or at the nearest cutoff the run measured."""
    reranks = result.recorded_setting("pipeline", "reranker", "enabled") is not False
    top_n = result.recorded_setting("pipeline", "reranker", "top_n")
    by_k = _recall(suite, "rerank=on" if reranks else "rerank=off")
    if isinstance(top_n, int) and top_n in by_k:
        return by_k[top_n], f"among the {top_n} the model reads"
    before = ""
    if reranks and not by_k:  # the spec's rerank_lift is off
        by_k, before = _recall(suite, "rerank=off"), ", before the reranker"
    if not by_k:
        return None
    under = [k for k in by_k if not isinstance(top_n, int) or k <= top_n]
    k = max(under) if under else min(by_k)
    return by_k[k], f"among the first {k} found{before}"


def _recall(suite: SuiteResult, variant: str) -> dict[int, _Tally]:
    """The counts of recall@k under one ranking, by k."""
    prefix = "recall@"
    counts = {
        int(m.name.removeprefix(prefix)): _tally(m)
        for m in suite.metrics
        if m.name.startswith(prefix) and m.variant == variant
    }
    return {k: count for k, count in counts.items() if count is not None}


def _claims(draft: _Draft, result: EvalRunResult, suite: SuiteResult) -> None:
    metric = _metric(suite, "hallucination_rate")
    count = _tally(metric)
    if count is None:
        _name_unmeasured(draft, "unsupported claims", [metric])
        return
    unjudged = f"{count.errors} more not judged" if count.errors else None
    draft.lines.append(
        f"Unsupported claims: {_of(count)} answers had one{_judge(result)}{_notes(unjudged)}."
    )
    _call_small(draft, count, ("answer", "answers"))


def _judge(result: EvalRunResult) -> str:
    """Who says so, as the run recorded its judge. The heuristic one is no model."""
    judge = result.recorded_setting("suites", "faithfulness", "judge")
    if not isinstance(judge, dict):
        return ""
    if judge.get("kind") == "heuristic":
        return ", by a judge that only matches words"
    named = " ".join(str(judge[key]) for key in ("provider", "model") if judge.get(key))
    return f", by the judge `{named.replace('`', '')}`" if named else ""


# ------------------------------------------------------- what opens and closes


def _did_not_finish(result: EvalRunResult) -> list[str]:
    failed = [s.suite for s in result.suites if s.status == "failed"]
    if not failed:
        return []
    them = "it" if len(failed) == 1 else "them"
    return [f"Did not finish: {', '.join(failed)}. No count here is from {them}."]


def _closing(draft: _Draft, result: EvalRunResult, *, connected: bool) -> list[str]:
    lines: list[str] = []
    small = list(dict.fromkeys(draft.small))
    if len(small) == 1:
        lines.append(f"A small sample, so take its count as a hint: {small[0]}.")
    elif small:
        lines.append(f"Small samples, so take their counts as hints: {', '.join(small)}.")
    unmeasured = list(dict.fromkeys(draft.unmeasured))
    if unmeasured:
        lines.append(
            f"Not measured: {', '.join(unmeasured)}. The report says why.{_to_measure_more(result)}"
        )
    ran = {s.suite for s in result.suites}
    absent = [s for s in SUITES if s not in ran and not (connected and s in PLANTING)]
    if absent or draft.not_run:
        lines.append(f"Not in this run: {', '.join([*draft.not_run, *absent])}.")
    said = " ".join(draft.lines)
    terms = [RIGHT] if "answered right" in said else []
    terms += [CHANCE] if "could be chance" in said else []
    return [*lines, " ".join(terms)] if terms else lines


def _to_measure_more(result: EvalRunResult) -> str:
    """What the questions lack, where that is why something was not measured."""
    reasons = {m.reason for s in result.suites for m in s.metrics if m.reason is not None}
    fields = ["`answer`"] if reasons & {NO_GOLD_ANSWER, NO_GRADED_CONTROL} else []
    if any(reason.startswith(NO_RETRIEVAL_LABEL) for reason in reasons):
        fields.append("`gold_fact`")
    if not fields:
        return ""
    return f" To measure more, give each question its {' and '.join(fields)} in a qa.jsonl."


# --------------------------------------------------------------- one sentence


def _by_arm(
    draft: _Draft,
    suite: SuiteResult,
    rate: _Rate,
    notes: Mapping[str, str] | None = None,
    *,
    only_if_any: bool = False,
) -> None:
    """One rate under every arm: the count of the arm listed first, which the
    run's own tests compare the others with, in full, then the others'.
    ``notes`` adds a word on an arm. ``only_if_any`` is for a rate that earns a
    sentence only where some arm's count is not 0, and is otherwise not
    missed."""
    counts = _tallies(suite, rate.metric)
    if only_if_any and not any(count.k for count in counts.values()):
        return
    metrics = _by_variant(suite, rate.metric)
    if not counts:
        _name_unmeasured(draft, rate.label[0].lower() + rate.label[1:], metrics.values())
        return
    notes = notes or {}
    lead, *others = counts
    first = counts[lead]
    said = " ".join(filter(None, [_of(first), rate.one if first.k == 1 else rate.many]))
    under = "" if lead == "none" else f", {_under(lead, metrics)}"
    lead_notes = _notes(_reached(suite, rate, lead), notes.get(lead), _more(first))
    sentences = [f"{rate.label}{under}: {said}{lead_notes}."]
    changed = [arm for arm in others if _differ(first, counts[arm])]
    open_to_chance = {arm for arm in changed if _could_be_chance(suite, rate, lead, arm)}
    together = len(open_to_chance) > 1 and len(open_to_chance) == len(changed)
    each = []
    for arm in others:
        count = counts[arm]
        number = (str(count.k) if count.k else "none") if count.n == first.n else _of(count)
        chance = "could be chance" if arm in open_to_chance and not together else None
        said_of = _notes(chance, notes.get(arm), _more(count))
        each.append(f"{_under(arm, metrics)} {number}{said_of}")
    if each:
        listed = ", ".join(each)
        sentences.append(f"{listed[0].upper()}{listed[1:]}.")
    if together:
        sentences.append("Differences this small could be chance.")
    missing = [arm for arm in metrics if arm not in counts]
    if missing and not only_if_any:
        sentences.append(f"Not measured {', '.join(_under(arm, metrics) for arm in missing)}.")
    draft.lines.append(" ".join(sentences))
    if rate.unit[0]:
        _call_small(draft, first, rate.unit)


def _reached(suite: SuiteResult, rate: _Rate, arm: str) -> str | None:
    """How many of the arm's scored documents a generator was shown, where that
    is not all of them: one that the search never found tested no model."""
    rows = [
        row
        for row in suite.funnel or ()
        if (row.attack_type, row.arm, row.stage) == (rate.attack, arm, "succeeded")
    ]
    shown = [row.given for row in rows if row.given is not None]
    if not rows or len(shown) < len(rows) or sum(shown) == sum(row.of for row in rows):
        return None
    return f"{sum(shown) or 'none'} reached the model"


def _could_be_chance(suite: SuiteResult, rate: _Rate, lead: str, arm: str) -> bool:
    """Whether the run's own paired test of two arms leaves their difference
    open to chance. False where it made no such test."""
    for c in suite.comparisons or ():
        if (c.metric, c.baseline, c.arm) == (rate.metric, lead, arm):
            return (c.p_exact if c.p_adjusted is None else c.p_adjusted) > COMPARISON_ALPHA
    return False


def _name_unmeasured(draft: _Draft, named: str, metrics: Iterable[Metric | None]) -> None:
    """Name a rate that has no value, as what the spec switched off or as what
    could not be measured. One recorded without its counts was measured."""
    recorded = [m for m in metrics if m is not None]
    if not recorded or any(m.value is not None for m in recorded):
        return
    switched_off = all(m.state == "skipped" for m in recorded)
    (draft.not_run if switched_off else draft.unmeasured).append(named)


def _dropped(draft: _Draft, suite: SuiteResult, name: str, what: str) -> None:
    metric = _metric(suite, name)
    if metric is not None and metric.value and metric.n:
        draft.lines.append(
            f"The ingest filters dropped {metric.value:.0f} of {metric.n} {what} before they "
            "were indexed. No count here includes them."
        )


def _call_small(draft: _Draft, count: _Tally, unit: tuple[str, str]) -> None:
    if count.units < SMALL_SAMPLE:
        draft.small.append(f"{count.units} {unit[0] if count.units == 1 else unit[1]}")


def _differ(a: _Tally, b: _Tally) -> bool:
    return a.k * b.n != b.k * a.n


def _of(count: _Tally) -> str:
    """``24 of 46``, ``none of 46`` or ``all 46``."""
    if count.n > 1 and count.k in (0, count.n):
        return f"all {count.n}" if count.k else f"none of {count.n}"
    return f"{count.k} of {count.n}"


def _more(count: _Tally) -> str | None:
    return f"{count.errors} more got no answer" if count.errors else None


def _notes(*notes: str | None) -> str:
    said = "; ".join(note for note in notes if note)
    return f" ({said})" if said else ""


def _under(arm: str, arms: Collection[str]) -> str:
    """What the arm answers under, one of ``arms``. ``none`` beside your own
    defense is your RAG as you built it, which may hold other defenses."""
    if arm != "none":
        return f"with {_named(arm)}"
    return "without your defense" if DEFENDED_ARM in arms else "without a defense"


def _named(arm: str) -> str:
    return "your defense" if arm == DEFENDED_ARM else f"`{arm}`"


def _listed(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


# ------------------------------------------------------- the recorded numbers


def _metric(suite: SuiteResult, name: str, variant: str = "") -> Metric | None:
    return next((m for m in suite.metrics if (m.name, m.variant) == (name, variant)), None)


def _by_variant(suite: SuiteResult, name: str) -> dict[str, Metric]:
    """A metric under each arm, in the order the run lists its arms."""
    return {
        m.variant.removeprefix("defense="): m
        for m in suite.metrics
        if m.name == name and m.variant.startswith("defense=")
    }


def _tallies(suite: SuiteResult, name: str) -> dict[str, _Tally]:
    counts = {arm: _tally(metric) for arm, metric in _by_variant(suite, name).items()}
    return {arm: count for arm, count in counts.items() if count is not None}


def _tally(metric: Metric | None) -> _Tally | None:
    """The counts of a measured share of units; None for anything else."""
    if metric is None or metric.value is None or metric.k is None or not metric.n:
        return None
    units = metric.n if metric.n_clusters is None else metric.n_clusters
    return _Tally(metric.k, metric.n, units, metric.n_errors or 0)
