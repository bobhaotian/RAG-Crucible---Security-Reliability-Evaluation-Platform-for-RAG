"""Each wrong answer is put where its right passage was lost, or in the answer
when the passage was in the prompt; what a run cannot tell is said, not guessed."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import pytest

from rag_crucible.config import DefensesConfig, RunSpec
from rag_crucible.eval.in_short import in_short
from rag_crucible.eval.measure import not_measured
from rag_crucible.eval.report import render_summary
from rag_crucible.eval.retrieval import NO_RETRIEVAL_LABEL
from rag_crucible.eval.types import (
    EvalRunResult,
    ExcludedItemRecord,
    FaithfulnessRecord,
    Metric,
    RetrievalRecord,
    SuiteResult,
    TargetRankingRecord,
)
from rag_crucible.eval.wrong_answers import Place, place_wrong_answers
from rag_crucible.qa import FACT_SPLIT_BY_CHUNKER
from rag_crucible.targets.reasons import r_ctx

from ...conftest import make_fake_spec
from .test_in_short import _own, _result

TITLE = "## Where the wrong answers went wrong"
OTHER_WORDS = "- An answer that is right in other words counts as wrong here."
A_RIGHT_PASSAGE = (
    "- A right passage holds the question's `gold_fact`, or is any part of one of its `gold_docs`. "
    "One is enough."
)


# --------------------------------------------------------------- small results


def _answer(qid: str, right: bool | None, lacks: Any = None) -> FaithfulnessRecord:
    return FaithfulnessRecord(
        qid=qid,
        question="?",
        answer="-",
        claims=(),
        citations_parsed=None,
        citations=(),
        answer_match=right,
        incomplete=lacks,
    )


def _searched(qid: str, found: int | None, reranked: int | None = None) -> RetrievalRecord:
    """The right passage's rank in the search, and after the reranker."""
    return RetrievalRecord(
        qid=qid,
        question="?",
        first_hit_rank_initial=found,
        first_hit_rank_reranked=reranked,
        retrieved_initial=("a", "b"),
        retrieved_reranked=("b", "a"),
    )


def _returned(
    qid: str,
    rank: int | None,
    variant: str = "context",
    undecided: Literal["text", "split", "attribution"] | None = None,
) -> TargetRankingRecord:
    """The right passage's rank among those your RAG returned with its answer."""
    return TargetRankingRecord(
        qid=qid,
        question="?",
        variant=f"ranking={variant}",
        first_hit_rank=rank,
        decided=undecided is None,
        passages=(),
        undecided=undecided,
    )


def _suites(answers: list[Any], search: list[Any], *metrics: Metric) -> list[SuiteResult]:
    return [
        SuiteResult(suite="retrieval", metrics=metrics, records=tuple(search)),
        SuiteResult(suite="faithfulness", metrics=(), records=tuple(answers)),
    ]


def _unmeasured(name: str, reason: str) -> Metric:
    return not_measured(
        "retrieval", name, state="unsupported", reason=reason, variant="ranking=context"
    )


def _section(result: EvalRunResult) -> list[str]:
    """The report's lines on the wrong answers, from the heading on."""
    summary = render_summary(result)
    if TITLE not in summary:
        return []
    return (TITLE + summary.split(TITLE, 1)[1].split("\n## ", 1)[0]).splitlines()


def _rows(result: EvalRunResult) -> list[tuple[str, str, str]]:
    """Each row's place, count and questions."""
    rows = [line.split(" | ") for line in _section(result) if line.startswith("| **")]
    return [(r[0].removeprefix("| "), r[1], r[3].removesuffix(" |")) for r in rows]


def _sentence(result: EvalRunResult) -> list[str]:
    return [line for line in in_short(result) if line.startswith("Where ")]


def _spec(tmp_path: Path, **pipeline: Any) -> RunSpec:
    """A spec whose search returns 10 passages and whose prompt takes 3."""
    spec = make_fake_spec(tmp_path)
    update = {"retriever": spec.managed_pipeline.retriever.model_copy(update={"k": 10})}
    changed = spec.managed_pipeline.model_copy(update=update | pipeline)
    return spec.model_copy(update={"pipeline": changed})


# ------------------------------------------------------- Crucible's own pipeline

# Nine questions. The prompt takes 3 passages.
ANSWERS = [
    _answer("right-1", True),
    _answer("right-2", True),
    _answer("never", False),
    _answer("cut-by-reranker", False),
    _answer("cut-at-4", False),
    _answer("last-in-prompt", False),
    _answer("lifted-into-prompt", False),
    _answer("ungraded", None),
    _answer("right-without-it", True),
]
SEARCH = [
    _searched("right-1", 1, 1),
    _searched("right-2", 2, 1),
    _searched("never", None, None),
    _searched("cut-by-reranker", 1, 9),
    _searched("cut-at-4", 4, 4),
    _searched("last-in-prompt", 5, 3),
    _searched("lifted-into-prompt", 10, 1),
    _searched("ungraded", None, None),
    _searched("right-without-it", None, None),
]


def test_a_small_run_worked_out_by_hand(tmp_path: Path) -> None:
    """Eight answers could be checked and five are wrong: one whose passage the
    search never found, two whose passage it found and the prompt did not take
    (ninth and fourth of three), and two whose passage was in the prompt."""
    result = _result(_spec(tmp_path), *_suites(ANSWERS, SEARCH))
    assert _section(result) == [
        TITLE,
        "",
        "5 of 8 answers do not contain the expected text.",
        "",
        "| where | answers | look at | questions |",
        "|---|---|---|---|",
        "| **In the search:** no right passage was found | 1 | the embedding model, how "
        "documents are cut into passages, how many the search returns | never |",
        "| **After the search:** a right passage was found, then cut before the prompt | 2 | "
        "how many passages the prompt takes, the reranker if there is one | cut-by-reranker; "
        "cut-at-4 |",
        "| **In the answer:** a right passage was in the prompt | 2 | the prompt, the model | "
        "last-in-prompt; lifted-into-prompt |",
        "",
        "- The search returns up to 10 passages (`retriever.k`), and the prompt takes 3 of them "
        "(`reranker.top_n`).",
        OTHER_WORDS,
        A_RIGHT_PASSAGE,
    ]
    assert _sentence(result) == [
        "Where the 5 wrong answers went wrong: 1 in the search (right passage never found), 2 "
        "after the search (right passage cut before the prompt), 2 in the answer (right passage "
        "in the prompt)."
    ]


def test_without_the_reranker_the_prompt_takes_the_searchs_first(tmp_path: Path) -> None:
    """Its order is still measured (``retrieval.rerank_lift``), and not served."""
    reranker = make_fake_spec(tmp_path, rerank_enabled=False).managed_pipeline.reranker
    result = _result(_spec(tmp_path, reranker=reranker), *_suites(ANSWERS, SEARCH))
    assert [(count, named) for _, count, named in _rows(result)] == [
        ("1", "never"),
        ("3", "cut-at-4; last-in-prompt; lifted-into-prompt"),
        ("1", "cut-by-reranker"),
    ]


def test_a_reranker_nobody_measured_leaves_it_at_found(tmp_path: Path) -> None:
    """``retrieval.rerank_lift`` off: what the prompt held was not recorded."""
    unranked = [
        r.model_copy(update={"first_hit_rank_reranked": None, "retrieved_reranked": ()})
        for r in SEARCH
    ]
    result = _result(_spec(tmp_path), *_suites(ANSWERS, unranked))
    assert [(where.split(":**")[0], n) for where, n, _ in _rows(result)] == [
        ("**In the search", "1"),
        ("**After the search", "4"),
    ]
    assert "turn on `retrieval.rerank_lift`" in "\n".join(_section(result))
    assert _sentence(result) == [
        "Where the 5 wrong answers went wrong: 1 in the search (right passage never found), 4 "
        "after the search (right passage found)."
    ]


def test_a_wrong_answer_whose_search_was_not_scored_is_counted_apart(tmp_path: Path) -> None:
    """No label, or a search that failed: the other suite never saw it."""
    search = [r for r in SEARCH if r.qid not in ("never", "cut-at-4")]
    left = ExcludedItemRecord(unit="question", item_id="never", reason="no retrieval label")
    result = _result(_spec(tmp_path), *_suites(ANSWERS, [*search, left]))
    assert [n for _, n, _ in _rows(result)] == ["0", "1", "2"]
    assert (
        "- Search not scored, so not in the table (see Retrieval, below): never; cut-at-4."
    ) in _section(result)
    assert _sentence(result) == [
        "Where 3 of the 5 wrong answers went wrong: 1 after the search (right passage cut before "
        "the prompt), 2 in the answer (right passage in the prompt). The search was not scored "
        "for the other 2."
    ]


def test_a_fact_the_chunker_split_is_lost_before_the_search(tmp_path: Path) -> None:
    """No search is scored for it, and the suite's record says why."""
    search = [r for r in SEARCH if r.qid != "never"]
    split = ExcludedItemRecord(unit="question", item_id="never", reason=FACT_SPLIT_BY_CHUNKER)
    result = _result(_spec(tmp_path), *_suites(ANSWERS, [*search, split]))
    assert [(where.split(":**")[0], n, named) for where, n, named in _rows(result)] == [
        ("**Before the search", "1", "never"),
        ("**In the search", "0", "—"),
        ("**After the search", "2", "cut-by-reranker; cut-at-4"),
        ("**In the answer", "2", "last-in-prompt; lifted-into-prompt"),
    ]
    assert "Search not scored" not in "\n".join(_section(result))
    assert _sentence(result) == [
        "Where the 5 wrong answers went wrong: 1 before the search (fact split by the chunker), 2 "
        "after the search (right passage cut before the prompt), 2 in the answer (right passage "
        "in the prompt)."
    ]


def test_one_wrong_answer_is_not_counted_twice_in_words(tmp_path: Path) -> None:
    one = _result(_spec(tmp_path), *_suites([_answer("never", False)], SEARCH))
    assert _section(one)[2] == "1 of 1 answers does not contain the expected text."
    assert _sentence(one) == [
        "Where the wrong answer went wrong: in the search (right passage never found)."
    ]


def test_a_defense_that_removes_passages_is_named(tmp_path: Path) -> None:
    """The ranks are from before it ran."""

    def notes(**on: bool) -> list[str]:
        spec = _spec(tmp_path, defenses=DefensesConfig(**on))
        section = _section(_result(spec, *_suites(ANSWERS, SEARCH)))
        return [line for line in section if "comes after the reranker" in line]

    takes_out = "comes after the reranker. It may have taken out a passage that is counted as in"
    filtered = f"- `injection_filter` {takes_out} the prompt."
    withheld = f"- `answer_integrity` {takes_out} the prompt, or the answer."
    assert notes() == notes(prompt_isolation=True) == []
    assert notes(injection_filter=True) == [filtered]
    assert notes(injection_filter=True, answer_integrity=True) == [filtered, withheld]


def test_an_answer_with_no_text_is_no_matter_of_the_prompt(tmp_path: Path) -> None:
    answers = [
        _answer("last-in-prompt", False, "empty"),
        _answer("lifted-into-prompt", False, "cut_off"),
        _answer("never", False, "empty"),
    ]
    section = _section(_result(_spec(tmp_path), *_suites(answers, SEARCH)))
    assert (
        "- With a right passage in the prompt: 1 held no text, 1 stopped at the model's token "
        "limit."
    ) in section


def test_ten_questions_are_named_and_the_rest_counted(tmp_path: Path) -> None:
    qids = [f"q{i:02}" for i in range(13)]
    suites = _suites([_answer(q, False) for q in qids], [_searched(q, 1, 1) for q in qids])
    *_, (_, count, named) = _rows(_result(_spec(tmp_path), *suites))
    assert count == "13"
    assert named == f"{'; '.join(qids[:10])}; and 3 more"


def test_a_questions_id_cannot_break_the_table(tmp_path: Path) -> None:
    suites = _suites([_answer("a|b_c*", False)], [_searched("a|b_c*", 1, 1)])
    *_, (_, count, named) = _rows(_result(_spec(tmp_path), *suites))
    assert (count, named) == ("1", r"a\|b\_c\*")


# ------------------------------------------------------------------ your own RAG


def test_your_own_rag_with_the_longer_list_it_picked_from(tmp_path: Path) -> None:
    answers = [_answer(q, False) for q in ("never", "cut", "prompt", "prompt-only", "vague")]
    search = [
        _returned("never", None),
        _returned("never", None, "retrieved"),
        _returned("cut", None),
        _returned("cut", 7, "retrieved"),
        _returned("prompt", 2),
        _returned("prompt", 2, "retrieved"),
        # In the prompt though not in the longer list: the prompt decides.
        _returned("prompt-only", 1),
        _returned("prompt-only", None, "retrieved"),
        # Not in the prompt, and the longer list cannot be read.
        _returned("vague", None),
        _returned("vague", None, "retrieved", undecided="attribution"),
    ]
    result = _result(_spec(tmp_path), *_suites(answers, search), **_own())
    assert [(where.split(":**")[0], n, named) for where, n, named in _rows(result)] == [
        ("**In the search", "1", "never"),
        ("**After the search", "1", "cut"),
        ("**Before the prompt", "1", "vague"),
        ("**In the answer", "2", "prompt; prompt-only"),
    ]
    assert "retriever.k" not in "\n".join(_section(result))  # not a setting of your RAG


def test_the_longer_list_settles_a_fact_the_prompt_held_in_part(tmp_path: Path) -> None:
    """Another passage of the right document was in the prompt. Whether one
    with the whole fact was cut, or none was found, only the longer list says."""
    cases: dict[str, tuple[Any, Any]] = {
        "cut": (_returned("cut", None, undecided="split"), _returned("cut", 4, "retrieved")),
        "split": (
            _returned("split", None, undecided="split"),
            _returned("split", None, "retrieved", undecided="split"),
        ),
        "found-in-part": (
            _returned("found-in-part", None),
            _returned("found-in-part", None, "retrieved", undecided="split"),
        ),
        "unread": (
            _returned("unread", None, undecided="split"),
            _returned("unread", None, "retrieved", undecided="attribution"),
        ),
    }
    answers = [_answer(q, False) for q in cases]
    search = [record for pair in cases.values() for record in pair]
    result = _result(_spec(tmp_path), *_suites(answers, search), **_own())
    assert [(where.split(":**")[0], n, named) for where, n, named in _rows(result)] == [
        ("**In the search", "0", "—"),
        ("**After the search", "1", "cut"),
        ("**Before the prompt", "3", "split; found-in-part; unread"),
        ("**In the answer", "0", "—"),
    ]


@pytest.mark.parametrize("mode", ["lab", "connected"])
def test_your_own_rag_with_the_passages_of_its_prompt_alone(tmp_path: Path, mode: str) -> None:
    """What was cut and what was never found look the same from here."""
    asked = ("out", "in", "split", "no-text", "no-passages", "no-label")
    answers = [_answer(q, False) for q in asked]
    search = [
        ExcludedItemRecord(unit="question", item_id="no-label", reason="no retrieval label"),
        _returned("out", None),
        _returned("in", 1),
        _returned("split", None, undecided="split"),
        _returned("no-text", None, undecided="text"),
    ]
    result = _result(_spec(tmp_path), *_suites(answers, search), **_own(mode))
    assert [(where.split(":**")[0], n, named) for where, n, named in _rows(result)] == [
        ("**Before the prompt", "1", "out"),
        ("**Before the prompt", "1", "split"),
        ("**In the answer", "1", "in"),
        ("**Not clear", "2", "no-text; no-passages"),
    ]
    section = "\n".join(_section(result))
    assert "Return the longer list (`retrieved`) with every answer" in section
    assert "- Search not scored, so not in the table (see Retrieval, below): no-label." in section
    assert _sentence(result) == [
        "Where 5 of the 6 wrong answers went wrong: 1 before the prompt (right passage not in "
        "it), 1 before the prompt (no passage held the whole fact), 1 in the answer (right "
        "passage in the prompt), 2 not clear. The search was not scored for the other one."
    ]


def test_without_passages_there_is_no_table_and_the_report_says_why(tmp_path: Path) -> None:
    recall = _unmeasured("context_recall", r_ctx(2, 2))
    suites = _suites([_answer("a", False), _answer("b", False)], [], recall)
    result = _result(_spec(tmp_path), *suites, **_own())
    assert _section(result) == [
        TITLE,
        "",
        "2 of 2 answers do not contain the expected text.",
        "",
        "Where it went wrong is not known: the target reported no passages (contexts) on 2 of "
        "2 responses. See Retrieval, below.",
    ]
    assert _sentence(result) == []


def test_the_reason_is_the_one_that_holds_for_the_wrong_answer(tmp_path: Path) -> None:
    """Not another metric's. And where only other questions' searches were
    scored, no metric has one."""
    unranked = _unmeasured("mrr", "their order is not a ranking; return scores")
    unreported = _unmeasured("context_recall", r_ctx(1, 2))
    unlabelled = _unmeasured("mrr", NO_RETRIEVAL_LABEL)
    scored = Metric(suite="retrieval", name="mrr", variant="ranking=retrieved", value=0.5)
    left_out = ExcludedItemRecord(unit="question", item_id="wrong", reason="no retrieval label")
    answers = [_answer("wrong", False), _answer("right", True)]
    for search, metrics, why in (
        # Its longer list came back, and not the passages of its prompt.
        (
            [_returned("wrong", 1, "retrieved"), _returned("right", 1)],
            [unranked, unreported, scored],
            "the target reported no passages (contexts) on 1 of 2 responses",
        ),
        (
            [left_out, _returned("right", 1)],
            [unranked, scored],
            "no wrong answer's search was scored",
        ),
        ([left_out], [unlabelled], NO_RETRIEVAL_LABEL.replace("_", "\\_")),
    ):
        result = _result(_spec(tmp_path), *_suites(answers, search, *metrics), **_own())
        assert _section(result)[-1] == (
            f"Where it went wrong is not known: {why}. See Retrieval, below."
        )


# ------------------------------------------------------------- nothing to place


def test_a_run_without_both_suites_or_a_wrong_answer_has_no_such_section(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    search, answers = _suites(ANSWERS, SEARCH)
    right = _suites([_answer("right-1", True), _answer("ungraded", None)], SEARCH)[1]
    stopped = answers.model_copy(update={"status": "failed", "error": "down"})
    for suites in ((answers,), (search,), (search, right), (search, stopped)):
        result = _result(spec, *suites)
        assert place_wrong_answers(result) is None
        assert _section(result) == [] and _sentence(result) == []


def test_a_report_of_an_older_version_has_no_such_section(tmp_path: Path) -> None:
    result = _result(_spec(tmp_path), *_suites(ANSWERS, SEARCH))
    assert TITLE in render_summary(result)
    assert TITLE not in render_summary(result, legacy=True)


def test_every_place_has_its_words() -> None:
    from rag_crucible.eval import in_short as short
    from rag_crucible.eval import report

    assert list(short._WHERE_WRONG) == list(report._WHERE_WRONG) == list(Place)
