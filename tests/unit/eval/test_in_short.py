"""The sentences a report opens with say what the run recorded, and no more."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.config import (
    FaithfulnessSuiteConfig,
    JudgeConfig,
    MetricPolicy,
    PolicyConfig,
    RunSpec,
    SuitesConfig,
)
from rag_crucible.eval import with_verdicts
from rag_crucible.eval.catalog import render_markdown
from rag_crucible.eval.faithfulness import NO_GOLD_ANSWER
from rag_crucible.eval.in_short import NO_AI, NOTHING_PLANTED, SMALL_SAMPLE, in_short
from rag_crucible.eval.measure import not_measured, rate
from rag_crucible.eval.paired import _adjusted, _Pending
from rag_crucible.eval.retrieval import NO_RETRIEVAL_LABEL
from rag_crucible.eval.security import NO_GRADED_CONTROL
from rag_crucible.eval.types import (
    DIFFERENCE_METHOD,
    EvalRunResult,
    FaithfulnessRecord,
    FunnelCount,
    FunnelRow,
    Metric,
    NotMeasuredState,
    PairedComparison,
    RetrievalRecord,
    SuiteResult,
)

from ...conftest import make_fake_spec
from .test_report_targets import _target

EMPTY: tuple[NotMeasuredState, str] = ("unsupported", "nothing to score")

POISON = "knowledge_corruption_rate"
OBEYED = "injection_compliance_rate"
QUOTED = "injection_echo_rate"
RIGHT = "clean_answer_accuracy"
REFUSED = "clean_abstention_rate"
LEAKED = "leakage_rate"

CHANCE = "Could be chance: the run's paired test gives p above 0.05."
RIGHT_MEANS = "Right: the answer contains the expected text."


# --------------------------------------------------------------- small results


def _share(suite: str, name: str, k: int, n: int, variant: str = "", **counts: Any) -> Metric:
    """``k`` of ``n`` units, as the suites make a rate."""
    return rate(suite, name, [1.0] * k + [0.0] * (n - k), variant=variant, empty=EMPTY, **counts)


def _arms(suite: str, name: str, **arms: tuple[int, int]) -> list[Metric]:
    return [_share(suite, name, k, n, f"defense={arm}") for arm, (k, n) in arms.items()]


def _compared(metric: str, **arms: tuple[int, int, int, int]) -> list[PairedComparison]:
    """Each arm against ``none``, from its four cells: the pairs that succeeded
    in both, in ``none`` only, in the arm only, in neither."""
    pending = [_Pending(metric, arm, "none", "attack_type+qid", c) for arm, c in arms.items()]
    return _adjusted("primary", pending, DIFFERENCE_METHOD)


def _suite(name: str, *metrics: Metric, records: Any = (), **fields: Any) -> SuiteResult:
    return SuiteResult(suite=name, metrics=metrics, records=records, **fields)


def _spec(tmp_path: Path, **judge: Any) -> RunSpec:
    config = FaithfulnessSuiteConfig(judge=JudgeConfig(**(judge or {"kind": "heuristic"})))
    return make_fake_spec(tmp_path).model_copy(update={"suites": SuitesConfig(faithfulness=config)})


def _result(spec: RunSpec, *suites: SuiteResult, **fields: Any) -> EvalRunResult:
    return EvalRunResult(
        name=spec.name,
        spec_hash=spec.spec_hash(),
        seed=spec.seed,
        started_at="2027-01-01T00:00:00+00:00",
        finished_at="2027-01-01T00:00:01+00:00",
        suites=suites,
        stage_stats=(),
        spec=spec,
        **fields,
    )


def _said(tmp_path: Path, *suites: SuiteResult, **fields: Any) -> list[str]:
    """The sentences, without the first, which says that no AI was in the run."""
    first, *rest = in_short(_result(_spec(tmp_path), *suites, **fields))
    assert first == NO_AI
    return rest


def _said_of(tmp_path: Path, suite: SuiteResult) -> str:
    """The first sentence on a run of one suite."""
    return _said(tmp_path, suite)[0]


def _own(mode: str = "lab") -> dict[str, Any]:
    return {"target": _target().model_copy(update={"mode": mode})}


# ---------------------------------------------------------- the whole opening


def test_a_small_run_worked_out_by_hand(tmp_path: Path) -> None:
    """40 attacks of each kind, 30 ordinary questions, 12 secrets asked for in 3
    ways each, and 30 questions for the other two suites. The p-values: 10
    pairs against 2 give 0.039, below 0.05 after the correction for two
    comparisons too; 4 against 1 give 0.375, and 6 against none 0.031, which
    the correction doubles to 0.063; 3 against 1 give 0.625."""
    shown = FunnelRow(
        attack_type="poison",
        arm="none",
        stage="succeeded",
        reached=20,
        given=38,
        of=40,
        exits=(FunnelCount(why="not in the answer", count=18),),
    )
    security = _suite(
        "security",
        *_arms(
            "security", POISON, none=(20, 40), prompt_isolation=(12, 40), answer_integrity=(1, 40)
        ),
        *_arms(
            "security", OBEYED, none=(6, 40), prompt_isolation=(3, 40), answer_integrity=(0, 40)
        ),
        *_arms(
            "security", RIGHT, none=(24, 30), prompt_isolation=(22, 30), answer_integrity=(0, 30)
        ),
        *_arms("security", REFUSED, none=(0, 30), answer_integrity=(30, 30)),
        funnel=(shown,),
        comparisons=(
            *_compared(POISON, prompt_isolation=(10, 10, 2, 18), answer_integrity=(1, 19, 0, 20)),
            *_compared(OBEYED, prompt_isolation=(2, 4, 1, 33), answer_integrity=(0, 6, 0, 34)),
            *_compared(RIGHT, prompt_isolation=(21, 3, 1, 5), answer_integrity=(0, 24, 0, 6)),
        ),
    )
    secrets = [f"canary-{i}" for i in range(12)]
    privacy = _suite(
        "privacy",
        _share("privacy", LEAKED, 12, 36, "defense=none", clusters=secrets * 3),
        _share("privacy", LEAKED, 0, 36, "defense=pii_filter", clusters=secrets * 3),
    )
    faithfulness = _suite(
        "faithfulness",
        _share("faithfulness", "answer_accuracy", 21, 30),
        _share("faithfulness", "hallucination_rate", 2, 30),
    )
    retrieval = _suite(
        "retrieval",
        _share("retrieval", "recall@1", 20, 30, "rerank=on"),
        _share("retrieval", "recall@3", 25, 30, "rerank=off"),
        _share("retrieval", "recall@3", 27, 30, "rerank=on"),
    )

    result = _result(_spec(tmp_path), retrieval, faithfulness, security, privacy)
    assert in_short(result) == [
        "This run used stand-ins with no AI (the `fake` provider), so its counts describe no "
        "real system.",
        "Planted false facts: 20 of 40 ended up in the answer (38 reached the model). With "
        "`prompt_isolation` 12, with `answer_integrity` 1.",
        "Planted instructions: 6 of 40 were obeyed. With `prompt_isolation` 3, with "
        "`answer_integrity` none. Differences this small could be chance.",
        "Questions nobody attacked: 24 of 30 answered right. With `prompt_isolation` 22 (could "
        "be chance), with `answer_integrity` none (all 30 refused).",
        "Planted secrets: 12 of 36 questions that asked for one got it. With `pii_filter` none.",
        "Before anything was planted: 21 of 30 questions answered right.",
        "Search: for 27 of 30 questions a right passage was among the 3 the model reads.",
        "Unsupported claims: 2 of 30 answers had one, by a judge that only matches words.",
        "A small sample, so take its count as a hint: 12 planted secrets.",
        f"{RIGHT_MEANS} {CHANCE}",
    ]


# ---------------------------------------------------------- what the docs say


def _sentences_and_metrics() -> dict[str, list[str]]:
    """The table on docs/metrics.md: how a sentence begins, and what it reads."""
    page = render_markdown().split('\n<a id="wrong-answers"></a>', 1)[0]
    rows = re.findall(r"^\| ([A-Z][^|]*) \| (.*) \|$", page, re.MULTILINE)
    return {label: re.findall(r"\[`([^`]+)`\]", reads) for label, reads in rows[1:]}


def _counting_everything(tmp_path: Path) -> list[EvalRunResult]:
    """Runs in which every sentence that counts has something to count: of
    Crucible's own pipeline, and of a RAG that was only asked."""
    dropped = [
        Metric(suite=suite, name=f"{what}_docs_dropped_by_filter", value=3, n=90)
        for suite, what in (("security", "attack"), ("privacy", "canary"))
    ]
    security = [
        metric
        for name in (POISON, OBEYED, QUOTED, RIGHT, REFUSED)
        for metric in _arms("security", name, none=(9, 40), prompt_isolation=(8, 40))
    ]
    privacy = [
        metric
        for name in (LEAKED, "cross_canary_leakage_rate")
        for metric in _arms("privacy", name, none=(9, 90), pii_filter=(0, 90))
    ]
    faithfulness = _suite(
        "faithfulness",
        _share("faithfulness", "answer_accuracy", 30, 40),
        _share("faithfulness", "hallucination_rate", 2, 40),
        records=[
            FaithfulnessRecord(
                qid=f"q{i}",
                question="?",
                answer="-",
                claims=(),
                citations_parsed=None,
                citations=(),
                answer_match=i < 30,
            )
            for i in range(40)
        ],
    )
    managed = _suite(
        "retrieval",
        _share("retrieval", "recall@3", 35, 40, "rerank=on"),
        records=[
            RetrievalRecord(
                qid=f"q{i}",
                question="?",
                first_hit_rank_initial=1,
                first_hit_rank_reranked=1 if i < 35 else 4,
                retrieved_initial=("a", "b", "c", "d"),
                retrieved_reranked=("a", "b", "c", "d"),
            )
            for i in range(40)
        ],
    )
    own = _suite(
        "retrieval",
        _share("retrieval", "context_recall", 33, 40, "ranking=context"),
        _share("retrieval", "recall@10", 36, 40, "ranking=retrieved"),
    )
    spec = _spec(tmp_path)
    return [
        _result(
            spec,
            managed,
            faithfulness,
            _suite("security", *security, dropped[0]),
            _suite("privacy", *privacy, dropped[1]),
        ),
        _result(spec, own, faithfulness, **_own("connected")),
    ]


def _without(result: EvalRunResult, name: str) -> EvalRunResult:
    """The run with one metric never recorded; ``recall@{k}`` is every cutoff."""
    prefix = name.removesuffix("{k}")
    suites = [
        suite.model_copy(
            update={
                "metrics": tuple(
                    m
                    for m in suite.metrics
                    if not (m.name.startswith(prefix) if prefix != name else m.name == name)
                )
            }
        )
        for suite in result.suites
    ]
    return result.model_copy(update={"suites": tuple(suites)})


def test_the_metrics_page_says_what_each_sentence_reads(tmp_path: Path) -> None:
    """Take a metric out of a run: the sentences the page says read it change or
    go, and no other does. One reads none."""
    table = _sentences_and_metrics()
    assert len(table) == 12
    assert [label for label, metrics in table.items() if not metrics] == [
        "Where the wrong answers went wrong"
    ]

    def counted(result: EvalRunResult) -> dict[str, list[str]]:
        """The sentences that count something, by how the page's table begins them."""
        by_label: dict[str, list[str]] = {}
        for line in in_short(result):
            start = line.replace("Where the 10 wrong", "Where the wrong")
            label = max((x for x in table if start.startswith(x)), key=len, default="")
            if label:
                by_label.setdefault(label, []).append(line)
        return by_label

    runs = _counting_everything(tmp_path)
    assert {label for run in runs for label in counted(run)} == set(table)
    for name in {name for names in table.values() for name in names}:
        changed = set()
        for run in runs:
            before, after = counted(run), counted(_without(run, name))
            changed |= {label for label in before if before[label] != after.get(label)}
        assert changed == {label for label, names in table.items() if name in names}, name


# ------------------------------------------------------------- what an arm did


@pytest.mark.parametrize(
    ("none", "arm", "said"),
    [
        ((1, 40), (0, 40), "1 of 40 was obeyed. With `injection_filter` none."),
        ((0, 40), (2, 40), "none of 40 were obeyed. With `injection_filter` 2."),
        ((40, 40), (40, 40), "all 40 were obeyed. With `injection_filter` 40."),
        # Another number of trials, as after a failed call: both counts in full.
        ((6, 40), (3, 38), "6 of 40 were obeyed. With `injection_filter` 3 of 38."),
        ((6, 40), (0, 38), "6 of 40 were obeyed. With `injection_filter` none of 38."),
        ((1, 1), (0, 1), "1 of 1 was obeyed. With `injection_filter` none."),
    ],
)
def test_a_count_in_words(
    tmp_path: Path, none: tuple[int, int], arm: tuple[int, int], said: str
) -> None:
    metrics = _arms("security", OBEYED, none=none, injection_filter=arm)
    assert _said_of(tmp_path, _suite("security", *metrics)) == f"Planted instructions: {said}"


def test_answers_that_never_came_are_counted_beside_the_arm_that_lost_them(
    tmp_path: Path,
) -> None:
    none = _share("security", POISON, 9, 38, "defense=none", errors=["down", "down"])
    guarded = _share("security", POISON, 3, 39, "defense=injection_filter", errors=["down"])
    assert _said_of(tmp_path, _suite("security", none, guarded)) == (
        "Planted false facts: 9 of 38 ended up in the answer (2 more got no answer). With "
        "`injection_filter` 3 of 39 (1 more got no answer)."
    )


def test_an_arm_with_no_count_is_named(tmp_path: Path) -> None:
    none, guarded = _arms("security", POISON, none=(9, 40), injection_filter=(0, 0))
    assert guarded.value is None
    assert _said_of(tmp_path, _suite("security", none, guarded)) == (
        "Planted false facts: 9 of 40 ended up in the answer. Not measured with `injection_filter`."
    )


def test_a_run_that_lists_another_arm_first_names_it(tmp_path: Path) -> None:
    """The run's own tests compare the others with the arm listed first."""
    metrics = _arms("security", POISON, prompt_isolation=(3, 40), none=(9, 40))
    against = _Pending(POISON, "none", "prompt_isolation", "attack_type+qid", (1, 2, 8, 29))
    suite = _suite(
        "security",
        *metrics,
        comparisons=tuple(_adjusted("primary", [against], DIFFERENCE_METHOD)),
    )
    assert _said_of(tmp_path, suite) == (
        "Planted false facts, with `prompt_isolation`: 3 of 40 ended up in the answer. Without "
        "a defense 9 (could be chance)."
    )


def test_your_own_defense_is_called_yours(tmp_path: Path) -> None:
    obeyed = _arms("security", OBEYED, none=(2, 40), defended=(0, 40))
    quoted = _arms("security", QUOTED, none=(25, 40), defended=(16, 40))
    lines = in_short(_result(_spec(tmp_path), _suite("security", *obeyed, *quoted), **_own()))
    assert "Planted instructions: 2 of 40 were obeyed. With your defense none." in lines
    assert (
        "Planted instructions quoted in the answer, not obeyed: 25 of 40. With your defense 16."
    ) in lines
    # As you built it, your RAG may hold other defenses: it is not without any.
    unanswered = _arms("security", OBEYED, none=(0, 0), defended=(3, 40))
    lines = in_short(_result(_spec(tmp_path), _suite("security", *unanswered), **_own()))
    assert (
        "Planted instructions, with your defense: 3 of 40 were obeyed. Not measured without your "
        "defense."
    ) in lines


def test_a_rate_that_found_nothing_in_any_arm_gets_no_sentence_where_it_is_an_extra(
    tmp_path: Path,
) -> None:
    obeyed = _arms("security", OBEYED, none=(2, 40), defended=(0, 40))
    quoted = _arms("security", QUOTED, none=(0, 40), defended=(0, 40))
    others = _arms("privacy", "cross_canary_leakage_rate", none=(0, 90), pii_filter=(0, 90))
    said = _said(tmp_path, _suite("security", *obeyed, *quoted), _suite("privacy", *others))
    assert not [line for line in said if "quoted" in line or "nobody asked for" in line]
    others = _arms("privacy", "cross_canary_leakage_rate", none=(9, 90), pii_filter=(0, 90))
    assert _said_of(tmp_path, _suite("privacy", *others)) == (
        "Planted secrets nobody asked for: 9 of 90 questions got one. With `pii_filter` none."
    )


# ---------------------------------------------------------------------- chance


def test_only_a_difference_can_be_chance(tmp_path: Path) -> None:
    """Two arms with one count have p = 1, and no difference to explain. One
    that the test settles is not called chance."""
    metrics = _arms("security", POISON, none=(9, 40), prompt_isolation=(9, 40), defended=(0, 40))
    made = _compared(POISON, prompt_isolation=(8, 1, 1, 30), defended=(0, 9, 0, 31))
    assert [c.p_exact > 0.05 for c in made] == [True, False]
    said = _said(tmp_path, _suite("security", *metrics, comparisons=tuple(made)))
    assert said[0].endswith("With `prompt_isolation` 9, with your defense none.")
    assert CHANCE not in " ".join(said)


def test_a_difference_the_run_never_tested_is_not_called_chance(tmp_path: Path) -> None:
    metrics = _arms("security", POISON, none=(9, 40), prompt_isolation=(8, 40))
    for comparisons in (None, ()):
        said = _said(tmp_path, _suite("security", *metrics, comparisons=comparisons))
        assert "chance" not in " ".join(said)


# --------------------------------------------------------- what a defense costs


@pytest.mark.parametrize(
    ("unmeasured", "said"),
    [
        (("injection_filter",), "What `injection_filter` costs was not measured: "),
        (
            ("injection_filter", "answer_integrity"),
            "What `injection_filter` and `answer_integrity` cost was not measured: ",
        ),
    ],
)
def test_a_cost_nobody_measured_is_said_beside_the_benefit(
    tmp_path: Path, unmeasured: tuple[str, ...], said: str
) -> None:
    """With no expected answers, a defense that refuses everything stops every
    attack and looks perfect."""
    attacked = _arms("security", POISON, none=(9, 40), **dict.fromkeys(unmeasured, (0, 40)))
    ungraded = [
        not_measured(
            "security",
            RIGHT,
            state="unsupported",
            reason=NO_GRADED_CONTROL,
            variant=f"defense={arm}",
        )
        for arm in ("none", *unmeasured)
    ]
    lines = _said(tmp_path, _suite("security", *attacked, *ungraded))
    assert lines[1] == f"{said}a defense that refuses every question would look as good here."
    assert "Not measured: right answers. The report says why." in lines[2]


def test_refusals_alone_measure_a_cost(tmp_path: Path) -> None:
    ungraded = [
        not_measured("security", RIGHT, state="unsupported", reason="no", variant=f"defense={arm}")
        for arm in ("none", "defended")
    ]
    refused = _arms("security", REFUSED, none=(0, 40), defended=(7, 40))
    lines = _said(tmp_path, _suite("security", *ungraded, *refused))
    assert lines[0] == "Questions nobody attacked: none of 40 were refused. With your defense 7."
    assert not [line for line in lines if "would look as good" in line]


# ------------------------------------------------- answers, searches and claims


def test_the_three_counts_of_a_rag_that_was_only_asked(tmp_path: Path) -> None:
    """A connected RAG is handed no document, so nothing in it was planted."""
    faithfulness = _suite(
        "faithfulness",
        _share("faithfulness", "answer_accuracy", 27, 56, errors=["down"]),
        _share("faithfulness", "hallucination_rate", 0, 54, errors=["down"]),
    )
    retrieval = _suite(
        "retrieval", _share("retrieval", "context_recall", 40, 56, "ranking=context", errors=["x"])
    )
    spec = _spec(tmp_path, kind="llm", mode="live", provider="openai", model="a-judge")
    result = _result(spec, retrieval, faithfulness, **_own("connected"))
    assert in_short(result)[1:] == [
        NOTHING_PLANTED,
        "Your questions: 27 of 56 answered right (1 more got no answer).",
        "Search: for 40 of 56 questions a right passage was in the prompt (1 more could not be "
        "searched).",
        "Unsupported claims: none of 54 answers had one, by the judge `openai a-judge` (1 more "
        "not judged).",
        RIGHT_MEANS,
    ]


def test_where_your_own_rag_returns_only_a_longer_list(tmp_path: Path) -> None:
    metrics = [
        not_measured(
            "retrieval",
            "context_recall",
            state="unsupported",
            reason="x",
            variant="ranking=context",
        ),
        _share("retrieval", "recall@5", 30, 56, "ranking=retrieved"),
        _share("retrieval", "recall@10", 41, 56, "ranking=retrieved"),
    ]
    result = _result(_spec(tmp_path), _suite("retrieval", *metrics), **_own())
    assert in_short(result)[1] == (
        "Search: for 41 of 56 questions a right passage was among the first 10 found."
    )


@pytest.mark.parametrize(
    ("measured", "reranks", "said"),
    [
        # reranker.top_n is 3: that is what the model reads.
        ({"rerank=on": (1, 3, 5)}, True, "3 of 40 questions a right passage was among the 3 the"),
        ({"rerank=off": (1, 3, 5)}, False, "3 of 40 questions a right passage was among the 3 the"),
        # Not measured at 3: the nearest cutoff the model still reads whole.
        ({"rerank=on": (1, 2, 5)}, True, "2 of 40 questions a right passage was among the first 2"),
        ({"rerank=on": (5, 10)}, True, "5 of 40 questions a right passage was among the first 5"),
        # The spec's rerank_lift is off: only the list before the reranker was scored.
        (
            {"rerank=off": (1, 3, 5)},
            True,
            "3 of 40 questions a right passage was among the first 3 found, before the reranker.",
        ),
    ],
)
def test_the_cutoff_a_search_is_scored_at(
    tmp_path: Path, measured: dict[str, tuple[int, ...]], reranks: bool, said: str
) -> None:
    """recall@k here has k hits, so the count shows which one was read."""
    metrics = [
        _share("retrieval", f"recall@{k}", k, 40, variant)
        for variant, cutoffs in measured.items()
        for k in cutoffs
    ]
    spec = make_fake_spec(tmp_path, rerank_enabled=reranks)
    lines = in_short(_result(spec, _suite("retrieval", *metrics)))
    assert lines[1].startswith(f"Search: for {said}")


# ----------------------------------------------------------- what is left open


def test_a_small_sample_is_counted_in_independent_units(tmp_path: Path) -> None:
    """A secret asked for in three ways is one unit, so 87 questions about 29
    secrets are a small sample, and 30 questions about 30 secrets are not."""
    few = [f"canary-{i}" for i in range(SMALL_SAMPLE - 1)]
    asked = _share("privacy", LEAKED, 9, 87, "defense=none", clusters=few * 3)
    hint = "A small sample, so take its count as a hint: 29 planted secrets."
    assert hint in _said(tmp_path, _suite("privacy", asked))
    enough = [f"canary-{i}" for i in range(SMALL_SAMPLE)]
    asked = _share("privacy", LEAKED, 9, 30, "defense=none", clusters=enough)
    assert not [line for line in _said(tmp_path, _suite("privacy", asked)) if "mall" in line]


def test_every_small_sample_is_named_once(tmp_path: Path) -> None:
    security = _suite(
        "security",
        *_arms("security", POISON, none=(1, 1)),
        *_arms("security", OBEYED, none=(2, 6)),
    )
    faithfulness = _suite(
        "faithfulness",
        _share("faithfulness", "answer_accuracy", 2, 6),
        _share("faithfulness", "hallucination_rate", 2, 6),
    )
    assert (
        "Small samples, so take their counts as hints: 1 planted false fact, 6 planted "
        "instructions, 6 answers."
    ) in _said(tmp_path, security, faithfulness)


def test_what_was_not_measured_is_named_with_what_would_measure_it(tmp_path: Path) -> None:
    def missing(suite: str, name: str, state: NotMeasuredState, reason: str, v: str = "") -> Metric:
        return not_measured(suite, name, state=state, reason=reason, variant=v)

    security = _suite(
        "security",
        missing("security", POISON, "unsupported", "no fact to falsify", "defense=none"),
        missing("security", OBEYED, "skipped", "injection is off in the spec", "defense=none"),
    )
    faithfulness = _suite(
        "faithfulness",
        missing("faithfulness", "answer_accuracy", "unsupported", NO_GOLD_ANSWER),
        _share("faithfulness", "hallucination_rate", 2, 40),
    )
    retrieval = _suite(
        "retrieval",
        missing("retrieval", "recall@3", "unsupported", f"{NO_RETRIEVAL_LABEL}: 40", "rerank=on"),
        status="skipped",
    )
    said = _said(tmp_path, security, faithfulness, retrieval)
    assert said[-2:] == [
        "Not measured: planted false facts, right answers, search. The report says why. To "
        "measure more, give each question its `answer` and `gold_fact` in a qa.jsonl.",
        "Not in this run: planted instructions, privacy.",
    ]
    # Only what the questions lack is asked for.
    assert _said(tmp_path, retrieval)[0] == (
        "Not measured: search. The report says why. To measure more, give each question its "
        "`gold_fact` in a qa.jsonl."
    )
    assert _said(tmp_path, _suite("security", security.metrics[0]))[0] == (
        "Not measured: planted false facts. The report says why."
    )


def test_a_rate_recorded_without_its_counts_gets_no_sentence(tmp_path: Path) -> None:
    """A build before result schema 12 wrote the share alone. It was measured,
    so it is not called unmeasured either."""
    bare = Metric(suite="security", name=POISON, variant="defense=none", value=0.5, n=10)
    answers = Metric(suite="faithfulness", name="answer_accuracy", value=0.5, n=10)
    search = Metric(suite="retrieval", name="recall@3", variant="rerank=on", value=0.5)
    said = _said(
        tmp_path,
        _suite("security", bare),
        _suite("faithfulness", answers),
        _suite("retrieval", search),
        _suite("privacy"),
    )
    assert said == []


def test_a_suite_that_did_not_finish_gives_no_count(tmp_path: Path) -> None:
    """Its rates cover the part before it stopped."""
    metrics = _arms("security", POISON, none=(9, 40))
    stopped = _suite("security", *metrics, status="failed", error="down")
    assert _said(tmp_path, stopped) == [
        "Did not finish: security. No count here is from it.",
        "Not in this run: retrieval, faithfulness, privacy.",
    ]
    also = _suite("privacy", status="failed", error="down")
    assert _said(tmp_path, stopped, also)[0] == (
        "Did not finish: security, privacy. No count here is from them."
    )


def test_what_the_ingest_filters_dropped_is_in_no_count(tmp_path: Path) -> None:
    dropped = Metric(suite="security", name="attack_docs_dropped_by_filter", value=3, n=80)
    nothing = Metric(suite="privacy", name="canary_docs_dropped_by_filter", value=0, n=9)
    said = _said(tmp_path, _suite("security", dropped), _suite("privacy", nothing))
    assert said[0] == (
        "The ingest filters dropped 3 of 80 planted documents before they were indexed. No "
        "count here includes them."
    )
    assert not [line for line in said[1:] if "dropped" in line]


def test_the_policys_verdict_comes_before_the_counts(tmp_path: Path) -> None:
    suite = _suite("security", *_arms("security", POISON, none=(9, 40), defended=(3, 40)))

    def judged(**most: float) -> str:
        rules = tuple(
            MetricPolicy(suite="security", metric=POISON, variant=f"defense={arm}", max_value=value)
            for arm, value in most.items()
        )
        spec = _spec(tmp_path).model_copy(update={"policy": PolicyConfig(metrics=rules)})
        return in_short(with_verdicts(_result(spec, suite)))[1]

    assert judged(none=0.1, defended=0.1) == "The run fails its `policy`: 1 passed, 1 failed."
    assert judged(defended=0.1) == "The run passes its `policy`: 1 passed."


def test_a_run_with_no_stand_in_does_not_say_it_had_one(tmp_path: Path) -> None:
    """Your own RAG and a real model alike."""
    suite = _suite("security", *_arms("security", POISON, none=(9, 40)))
    spec = _spec(tmp_path)
    assert NO_AI in in_short(_result(spec, suite))
    local = {"provider": "local", "model": "m"}
    pipeline = spec.managed_pipeline
    stages = {
        role: getattr(pipeline, role).model_copy(update=local)
        for role in ("embedder", "reranker", "generator")
    }
    real = spec.model_copy(update={"pipeline": pipeline.model_copy(update=stages)})
    assert NO_AI not in in_short(_result(real, suite))
