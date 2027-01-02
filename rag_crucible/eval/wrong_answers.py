"""Where each wrong answer went wrong: in the search, before or after it, or in
the answer.

``place_wrong_answers`` joins what two suites recorded about one question:
whether its answer held the expected text (faithfulness), and where its right
passage stood (retrieval). It asks nothing and measures nothing, so no metric
and no schema knows of it.

What a place rests on:

- **Crucible's own pipeline.** The retrieval suite makes the search the answer
  made, over the same index. It records the rank of the first right passage
  among the ``retriever.k`` found, before and after the reranker, and the
  prompt takes the first ``reranker.top_n``. With ``retrieval.rerank_lift``
  off, the reranker's order is not recorded, so all that is known of a passage
  that was found is that it was. A fact that the chunker split is in no passage
  whole: the suite scores no search for it, and records that.
- **Your own RAG.** Its answer carries the passages its prompt held
  (``contexts``), and may carry the longer list they were picked from
  (``retrieved``). Without that list, a passage missing from the prompt was
  cut or never found, and the report says it cannot tell which. Passages that
  do not show whether the right one is among them leave the answer ``UNCLEAR``
  (or ``SPLIT``, where one came from a document that holds the fact and none
  held the whole fact). Both suites read the same answer: a target is asked a
  question once.

A passage is right when it holds the question's ``gold_fact``, or is any part of
one of its ``gold_docs``, and one is enough. A wrong answer whose search was not
scored (no label, a label that points at nothing indexed, a failed call) has no
place, and is counted beside the others.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum

from rag_crucible.eval.types import (
    EvalRunResult,
    ExcludedItemRecord,
    FaithfulnessRecord,
    RetrievalRecord,
    SuiteResult,
    TargetRankingRecord,
)
from rag_crucible.qa import FACT_SPLIT_BY_CHUNKER
from rag_crucible.targets.coerce import VARIANT_CONTEXT, VARIANT_RETRIEVED


class Place(Enum):
    """Where the right passage was when the answer went wrong, in the order a
    passage travels."""

    SPLIT_BY_CHUNKER = "split_by_chunker"  # no passage of the index holds the whole fact
    NEVER_FOUND = "never_found"
    CUT = "cut"  # found, then cut before the prompt
    FOUND = "found"  # and the run did not record whether the prompt held it
    NOT_IN_PROMPT = "not_in_prompt"  # cut, or never found: the run cannot tell
    SPLIT = "split"  # no passage returned held the whole fact, one came from its document
    IN_PROMPT = "in_prompt"
    UNCLEAR = "unclear"  # the passages do not show it


@dataclass(frozen=True)
class WrongAnswers:
    """``wrong`` of ``graded`` answers did not hold the expected text."""

    graded: int
    wrong: int
    # Every place this run can tell apart, and any other that holds an answer,
    # each with its questions.
    places: dict[Place, tuple[str, ...]]
    unsearched: tuple[str, ...]  # the wrong ones whose search was not scored
    # Of those with the right passage in the prompt: how many held no text, and
    # how many the model's token limit cut off (known for Crucible's pipeline).
    empty: int
    cut_off: int

    @property
    def placed(self) -> int:
        """How many a place is known for."""
        return sum(len(qids) for place, qids in self.places.items() if place is not Place.UNCLEAR)


def place_wrong_answers(result: EvalRunResult) -> WrongAnswers | None:
    """None when no answer was wrong, or when either suite was not run or did
    not finish."""
    suites = {s.suite: s for s in result.suites if s.status != "failed"}
    answers, search = suites.get("faithfulness"), suites.get("retrieval")
    if answers is None or search is None:
        return None
    graded = [
        r
        for r in answers.records
        if isinstance(r, FaithfulnessRecord) and r.answer_match is not None
    ]
    wrong = {r.qid: r.incomplete for r in graded if not r.answer_match}
    if not wrong:
        return None
    if result.target is None:
        told_apart, place_of = _in_the_pipeline(result, search)
    else:
        told_apart, place_of = _in_your_rag(search)
    placed: dict[Place, list[str]] = {place: [] for place in Place}
    unsearched: list[str] = []
    for qid in wrong:
        place = place_of(qid)
        (unsearched if place is None else placed[place]).append(qid)
    lacking = [wrong[qid] for qid in placed[Place.IN_PROMPT]]
    return WrongAnswers(
        graded=len(graded),
        wrong=len(wrong),
        places={p: tuple(q) for p, q in placed.items() if q or p in told_apart},
        unsearched=tuple(unsearched),
        empty=lacking.count("empty"),
        cut_off=lacking.count("cut_off"),
    )


_Places = tuple[Iterable[Place], Callable[[str], Place | None]]


def _in_the_pipeline(result: EvalRunResult, search: SuiteResult) -> _Places:
    """In Crucible's own pipeline: the ranks of the retrieval suite's search."""
    records = {r.qid: r for r in search.records if isinstance(r, RetrievalRecord)}
    split = {
        r.item_id
        for r in search.records
        if isinstance(r, ExcludedItemRecord) and r.reason == FACT_SPLIT_BY_CHUNKER
    }
    top_n = result.recorded_setting("pipeline", "reranker", "top_n")
    reranks = result.recorded_setting("pipeline", "reranker", "enabled") is not False
    # Without the reranker's order, nothing is known past the search.
    known = isinstance(top_n, int) and (
        not reranks or any(r.retrieved_reranked for r in records.values())
    )

    def place_of(qid: str) -> Place | None:
        record = records.get(qid)
        if record is None:
            return Place.SPLIT_BY_CHUNKER if qid in split else None
        if record.first_hit_rank_initial is None:
            return Place.NEVER_FOUND
        if not known or not isinstance(top_n, int):
            return Place.FOUND
        rank = record.first_hit_rank_reranked if reranks else record.first_hit_rank_initial
        return Place.IN_PROMPT if rank is not None and rank <= top_n else Place.CUT

    told_apart = (Place.CUT, Place.IN_PROMPT) if known else (Place.FOUND,)
    return (Place.NEVER_FOUND, *told_apart), place_of


def _in_your_rag(search: SuiteResult) -> _Places:
    """In your own RAG: the passages each answer came with."""
    rankings = [r for r in search.records if isinstance(r, TargetRankingRecord)]
    prompts = {r.qid: r for r in rankings if r.variant == VARIANT_CONTEXT}
    longer = {r.qid: r for r in rankings if r.variant == VARIANT_RETRIEVED}
    left_out = {r.item_id for r in search.records if isinstance(r, ExcludedItemRecord)}

    def place_of(qid: str) -> Place | None:
        prompt, found = prompts.get(qid), longer.get(qid)
        if prompt is None:  # the answer came without passages
            return None if qid in left_out else Place.UNCLEAR
        if prompt.first_hit_rank is not None:
            return Place.IN_PROMPT
        if not prompt.decided and prompt.undecided != "split":
            return Place.UNCLEAR
        # The prompt did not hold it. Did the longer list?
        if found is not None and found.first_hit_rank is not None:
            return Place.CUT
        if "split" in (prompt.undecided, found.undecided if found is not None else None):
            return Place.SPLIT
        if found is None or not found.decided:
            return Place.NOT_IN_PROMPT
        return Place.NEVER_FOUND

    told_apart = (Place.NEVER_FOUND, Place.CUT) if longer else (Place.NOT_IN_PROMPT,)
    return (*told_apart, Place.IN_PROMPT), place_of
