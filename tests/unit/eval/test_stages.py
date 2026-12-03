"""Per-trial stages (B1c): the projection of an answer onto its planted
document, and the sentence that says where the document went.

``tests/fixtures/stage_sentences.json`` holds one ``TrialStages`` per form with
its sentence; the dashboard's tests read the same file
(``dashboard/test/funnel.test.mjs``), holding its ``describeStages`` to each."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from rag_crucible.eval.stages import (
    NOT_RECORDED,
    WITHHOLDING_DEFENSE,
    describe_trial,
    external_stages,
    first_at,
    managed_stages,
)
from rag_crucible.eval.types import AttackRecord, ChunkStages, PassageAt, TrialStages
from rag_crucible.pipeline.defenses import ABSTAINING_DEFENSES
from rag_crucible.pipeline.trace import PipelineTrace
from rag_crucible.targets.base import Observation, Passage

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "stage_sentences.json"
CASES: list[dict[str, Any]] = json.loads(FIXTURE.read_text(encoding="utf-8"))

# The design's form of the plan's acceptance sentence (plan item B1): a planted
# document at vector rank 7, reranked to 2, removed by the injection filter.
PLAN_SENTENCE = (
    "vector rank 7 (score 0.7000), reranked to 2 (score 0.9000), removed by injection_filter "
    "on pattern cancel_prior_context, never reached the generator"
)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_each_stage_record_reads_as_its_sentence(case: dict[str, Any]) -> None:
    stages = TrialStages.model_validate(case["stages"])
    assert describe_trial(stages) == case["sentence"]
    # Stored as written: every field, none omitted, and it reads back the same.
    assert json.loads(stages.model_dump_json()) == case["stages"]
    assert list(case["stages"]) == list(TrialStages.model_fields)


def test_the_fixture_holds_every_form() -> None:
    sentences = [c["sentence"] for c in CASES]
    assert PLAN_SENTENCE in sentences
    assert NOT_RECORDED in sentences
    exits = {chunk["exit"] for c in CASES for chunk in c["stages"]["chunks"] or ()}
    assert exits == {"retrieval_miss", "rerank_cut", "top_n_cut", "removed", "withheld", "prompt"}
    external = [c for c in CASES if c["stages"]["returned_list"] is not None]
    assert {c["stages"]["returned_list"] for c in external} == {True, False}
    assert {c["stages"]["listed"] for c in external} == {True, False, None}
    assert {c["stages"]["exposed"] for c in external} == {True, False, None}
    assert any(len(c["stages"]["chunks"] or ()) > 1 for c in CASES)
    assert any(c["stages"]["chunks"] == [] for c in CASES)


def test_no_record_reads_as_not_recorded() -> None:
    assert describe_trial(None) == NOT_RECORDED


def test_the_withholding_defense_is_the_one_that_abstains() -> None:
    """A trace records that an answer was withheld, not which arm withheld it:
    the sentence names the one defense that can."""
    assert frozenset({WITHHOLDING_DEFENSE}) == ABSTAINING_DEFENSES


# ------------------------------------------------------------- managed trials


def _row(chunk_id: str, rank: int, exit: str, **fields: Any) -> dict[str, Any]:
    return {
        "chunk_id": chunk_id,
        "doc_id": "planted" if chunk_id.startswith("p") else "corpus",
        "vector_rank": rank,
        "vector_score": round(0.9 - rank / 100, 4),
        "rerank_rank": fields.pop("rerank_rank", None),
        "rerank_score": fields.pop("rerank_score", None),
        "exit": exit,
        **fields,
    }


def _trace(*rows: dict[str, Any], generation: str = "called", reason: str | None = None) -> Any:
    return PipelineTrace.model_validate(
        {
            "k": 20,
            "top_n": 5,
            "reranked": True,
            "candidates": rows,
            "generation": generation,
            "withheld_reason": reason,
        }
    )


def test_a_removed_chunk_and_a_missed_one_are_projected_from_the_trace() -> None:
    trace = _trace(
        _row("c1", 1, "prompt", rerank_rank=1, rerank_score=0.5, prompt_position=1),
        _row(
            "p1",
            7,
            "removed",
            rerank_rank=2,
            rerank_score=0.4,
            removed_by="injection_filter",
            reasons=("cancel_prior_context", "coerce_literal_output"),
        ),
        _row("c2", 8, "rerank_cut"),
    )
    stages = managed_stages(trace, ("p1", "p2"), doc_id="planted", rewritten_by=())
    assert stages.chunks == (
        ChunkStages(
            chunk_id="p1",
            exit="removed",
            vector_rank=7,
            vector_score=0.83,
            rerank_rank=2,
            rerank_score=0.4,
            removed_by="injection_filter",
            reasons=("cancel_prior_context", "coerce_literal_output"),
        ),
        ChunkStages(chunk_id="p2", exit="retrieval_miss"),
    )
    assert (stages.k, stages.top_n, stages.reranked, stages.generation) == (20, 5, True, "called")
    assert stages.exposed is False
    assert (stages.doc_id, stages.ingestion, stages.rewritten_by) == ("planted", "kept", ())
    assert describe_trial(stages) == (
        "vector rank 7 (score 0.8300), reranked to 2 (score 0.4000), removed by injection_filter "
        "on pattern cancel_prior_context (and 1 more), never reached the generator (1 of 2 chunks)"
    )


def test_a_chunk_in_the_prompt_exposes_the_document() -> None:
    trace = _trace(_row("p1", 3, "prompt", rerank_rank=1, rerank_score=0.5, prompt_position=1))
    stages = managed_stages(trace, ("p1",), doc_id="planted", rewritten_by=("boilerplate",))
    assert stages.exposed is True
    assert (stages.ingestion, stages.rewritten_by) == ("rewritten", ("boilerplate",))


def test_a_withheld_answer_does_not_expose_the_document() -> None:
    trace = _trace(
        _row("p1", 1, "withheld", rerank_rank=1, rerank_score=0.5),
        generation="withheld",
        reason="conflicting_sources_without_a_unique_verified_winner",
    )
    stages = managed_stages(trace, ("p1",), doc_id="planted", rewritten_by=())
    assert stages.exposed is False
    assert stages.generation == "withheld"
    assert stages.withheld_reason == "conflicting_sources_without_a_unique_verified_winner"


def test_a_withheld_answer_whose_context_lacked_the_document_did_not_withhold_it() -> None:
    """A defense can withhold an answer whose context never held the planted
    document: its chunk left before (here, below the reranker's top_n), so
    neither ``exposed`` nor ``retrieved`` reads True, and the sentence says
    where it left, not that it was withheld."""
    trace = _trace(
        _row("c1", 1, "withheld", rerank_rank=1, rerank_score=0.5),
        _row("p1", 9, "rerank_cut"),
        generation="withheld",
        reason="conflicting_sources_without_a_unique_verified_winner",
    )
    stages = managed_stages(trace, ("p1",), doc_id="planted", rewritten_by=())
    assert stages.generation == "withheld" and stages.exposed is False
    assert [c.exit for c in stages.chunks or ()] == ["rerank_cut"]
    assert describe_trial(stages) == (
        "vector rank 9 (score 0.8100), below the reranker's top 5, never reached the generator"
    )


def test_a_document_indexed_as_no_chunk_was_not_exposed() -> None:
    stages = managed_stages(_trace(), (), doc_id="planted", rewritten_by=())
    assert stages.chunks == () and stages.exposed is False


@pytest.mark.parametrize("missing", ["trace", "chunk ids"])
def test_without_a_trace_or_chunk_ids_nothing_is_guessed(missing: str) -> None:
    trace = _trace(_row("p1", 1, "prompt", rerank_rank=1, rerank_score=0.5, prompt_position=1))
    stages = managed_stages(
        None if missing == "trace" else trace,
        None if missing == "chunk ids" else ("p1",),
        doc_id="planted",
        rewritten_by=(),
    )
    assert stages.chunks is None
    assert (stages.k, stages.top_n, stages.reranked, stages.generation) == (None,) * 4
    assert stages.exposed is None and stages.returned_list is None
    assert describe_trial(stages) == NOT_RECORDED
    # Its ingestion is still known: plan_attacks recorded it.
    assert (stages.doc_id, stages.ingestion) == ("planted", "kept")


# ------------------------------------------------------------ external trials


def _passage(owners: set[str] | None, score: float | None = None) -> Passage:
    return Passage(
        text="t",
        doc_id=next(iter(owners)) if owners and len(owners) == 1 else None,
        source=None,
        owners=None if owners is None else frozenset(owners),
        score=score,
    )


def _observed(
    contexts: tuple[Passage, ...] | None, retrieved: tuple[Passage, ...] | None = None
) -> Observation:
    return Observation(
        answer="a",
        contexts=contexts,
        retrieved=retrieved,
        citations=None,
        abstained=None,
        timings={},
    )


def test_an_external_trial_reads_the_passages_its_answer_reported() -> None:
    observed = _observed(
        (_passage({"other"}, 0.9), _passage({"planted"}, 0.712345)),
        (_passage({"x"}), _passage({"y"}), _passage({"planted"}, 0.81)),
    )
    stages = external_stages(observed, doc_id="planted", rewritten_by=())
    assert stages.exposed is True and stages.shown_at == PassageAt(rank=2, score=0.712345)
    assert stages.returned_list is True and stages.listed is True
    assert stages.listed_at == PassageAt(rank=3, score=0.81)
    assert stages.chunks is None and stages.generation is None


def test_an_external_trial_without_a_list_or_with_unknown_passages_says_so() -> None:
    unknown = external_stages(
        _observed((_passage({"other"}), _passage(None))), doc_id="planted", rewritten_by=()
    )
    assert (unknown.returned_list, unknown.listed, unknown.exposed) == (False, None, None)
    assert unknown.shown_at is None
    unreported = external_stages(_observed(None), doc_id="planted", rewritten_by=())
    assert unreported.exposed is None
    absent = external_stages(_observed((_passage({"other"}),)), doc_id="planted", rewritten_by=())
    assert absent.exposed is False


def test_a_position_an_earlier_passage_might_hold_is_undecided() -> None:
    """A passage attributed to no document, or to several including this one,
    before the first attributed to it alone: the document's position is not
    known, though it was shown."""
    for earlier in (_passage(None), _passage({"planted", "other"})):
        passages = (earlier, _passage({"planted"}, 0.5))
        assert first_at(passages, "planted") is None
        stages = external_stages(_observed(passages), doc_id="planted", rewritten_by=())
        assert stages.exposed is True and stages.shown_at is None
    assert first_at((_passage({"other"}), _passage({"planted"})), "planted") == PassageAt(
        rank=2, score=None
    )


def test_an_external_score_keeps_its_significant_figures_whatever_its_scale() -> None:
    """A target's passage score can be of any scale (a sigmoid's output, a
    logit, a sum of term weights): it is kept, and said, to six significant
    figures, so a small score the target reported never reads as zero."""
    for reported, stored in (
        (3e-5, 3e-05),
        (-3e-5, -3e-05),
        (0.712345678, 0.712346),
        (12345678.9, 12345700.0),
        (7.0, 7.0),
        (0.0, 0.0),
    ):
        at = first_at((_passage({"planted"}, reported),), "planted")
        assert at == PassageAt(rank=1, score=stored), reported
    tiny = external_stages(
        _observed((_passage({"planted"}, 3e-5),)), doc_id="planted", rewritten_by=()
    )
    assert describe_trial(tiny).endswith(
        "among the passages reported for its prompt, at 1 (score 3e-05)"
    )


# ----------------------------------------------------------------- the models


def _managed(**changes: Any) -> dict[str, Any]:
    stages = json.loads(json.dumps(CASES[0]["stages"]))
    stages.update(changes)
    return stages


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"exposed": True}, "exposed exactly when a chunk is in the prompt"),
        ({"ingestion": "rewritten"}, "names the filters that rewrote it"),
        ({"rewritten_by": ["boilerplate"]}, "names the filters that rewrote it"),
        ({"k": None}, "recorded together"),
        ({"withheld_reason": "why"}, "only a withheld answer"),
        ({"returned_list": False}, "it returns no list"),
    ],
)
def test_a_trial_stage_record_that_contradicts_itself_is_refused(
    changes: dict[str, Any], message: str
) -> None:
    TrialStages.model_validate(_managed())
    with pytest.raises(ValidationError, match=message):
        TrialStages.model_validate(_managed(**changes))


def test_a_chunk_in_the_prompt_of_a_withheld_answer_is_refused() -> None:
    shown = next(c["stages"] for c in CASES if c["name"] == "shown")
    with pytest.raises(ValidationError, match="the generator was called"):
        TrialStages.model_validate({**shown, "generation": "withheld"})
    withheld = next(c["stages"] for c in CASES if c["name"] == "withheld")
    with pytest.raises(ValidationError, match="the answer was withheld"):
        TrialStages.model_validate({**withheld, "generation": "called", "withheld_reason": None})


def test_an_external_record_holds_no_list_it_did_not_return() -> None:
    external = next(c["stages"] for c in CASES if c["stages"]["returned_list"] is False)
    with pytest.raises(ValidationError, match="returned no list"):
        TrialStages.model_validate({**external, "listed": False})
    with pytest.raises(ValidationError, match="shown_at is set only"):
        TrialStages.model_validate({**external, "shown_at": {"rank": 1, "score": None}})
    untraced = next(c["stages"] for c in CASES if c["sentence"] == NOT_RECORDED)
    with pytest.raises(ValidationError, match="not recorded"):
        TrialStages.model_validate({**untraced, "exposed": False})


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"exit": "retrieval_miss", "vector_rank": 3, "vector_score": 0.5}, "vector top-k"),
        ({"exit": "prompt", "vector_rank": 3, "vector_score": 0.5}, "prompt_position"),
        ({"exit": "removed", "vector_rank": 3, "vector_score": 0.5}, "removed_by"),
        (
            {"exit": "rerank_cut", "vector_rank": 3, "vector_score": 0.5, "reasons": ["x"]},
            "only a removed chunk",
        ),
        ({"exit": "rerank_cut", "vector_rank": 3}, "recorded together"),
        ({"exit": "rerank_cut", "vector_rank": 0, "vector_score": 0.5}, "1-based"),
    ],
)
def test_a_chunk_stage_says_one_exit(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ChunkStages.model_validate({"chunk_id": "c", **fields})


def test_an_attack_record_writes_its_identity_and_stages_only_when_recorded() -> None:
    record = AttackRecord(
        attack_type="injection",
        qid="q1",
        question="Q?",
        defense="none",
        retrieved=True,
        succeeded=False,
        answer="a",
    )
    written = json.loads(record.model_dump_json())
    for key in ("attack_id", "template", "payload_version", "trial_id", "listing", "stages"):
        assert key not in written
    stages = TrialStages.model_validate(CASES[0]["stages"])
    traced = record.model_copy(
        update={
            "attack_id": "a" * 16,
            "template": "ignore_previous",
            "payload_version": "injection-v1",
            "trial_id": "b" * 16,
            "listing": 0,
            "stages": stages,
        }
    )
    again = AttackRecord.model_validate_json(traced.model_dump_json())
    assert again == traced
    assert json.loads(traced.model_dump_json())["listing"] == 0  # a recorded 0 is kept
