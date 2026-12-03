"""What one ``RagPipeline.answer`` call did to each chunk it retrieved.

``RagPipeline.answer`` used to throw its intermediate values away: the vector
ranks and scores, the rerank, the cut to ``top_n``, what each defense removed
and why, and where each surviving chunk sat in the prompt. ``Answer.context``
kept only the final context, and on a withheld answer that was a context no
generator saw. So a planted document that never reached the generator read
the same whether the retriever missed it, the cut dropped it, a defense
removed it or the answer was withheld.

``PipelineTrace`` keeps those values, per candidate of the vector top-k. It is
assembled after each stage returns, from values the pipeline computed itself:
no defense, prompt or generator receives anything new
(``tests/integration/test_evaluator_identity.py``), and nothing here is
persisted directly. The managed target copies it onto ``Observation.trace``,
and the security suite projects it onto each planted document's chunks
(``rag_crucible.eval.stages``), which every attack record carries
(``AttackRecord.stages``, result schema 16).

This module takes nothing from rag_crucible but ``rag_crucible.types`` (and
pydantic), so ``pipeline.types``, ``defenses`` and ``consistency`` import it
without a cycle; a test holds that. Importing it still runs
``rag_crucible/pipeline/__init__.py``, which loads the pipeline, its
providers, the index and faiss: a record type that names ``ExitStage``
imports all of them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import model_validator

from rag_crucible.types import StrictModel

# Where a chunk left the pipeline, or "prompt" when it reached the generator.
#   retrieval_miss  not in the vector top-k (no candidate here; a record that
#                   projects the trace onto a document's chunks uses it)
#   rerank_cut      in the top-k, below the reranker's top_n
#   top_n_cut       in the top-k, past top_n with no reranker
#   removed         removed by a defense (Removal names it and why)
#   withheld        in the final context of an answer a defense withheld, so
#                   no generator was called
#   prompt          shown to the generator, as [prompt_position]
ExitStage = Literal["retrieval_miss", "rerank_cut", "top_n_cut", "removed", "withheld", "prompt"]

# The defenses that remove chunks before the prompt
# (pipeline.defenses.CHUNK_REMOVING_DEFENSES, which a test holds equal).
RemovingDefense = Literal["injection_filter", "answer_integrity"]

# A score is stored to four places: for size and display. Two BLAS builds can
# differ by about 1e-7 in a score, so a record that compares scores across
# platforms compares them within one unit of this precision.
SCORE_PLACES = 4


class Removal(StrictModel):
    """One chunk a defense removed, and why.

    ``reasons``: under ``injection_filter``, the name of every injection
    pattern the chunk's text matched, in declaration order
    (``pipeline.defenses.INJECTION_PATTERN_NAMES``); under
    ``answer_integrity``, ``numeric_conflict:<unit>`` for each unit on which
    it held a rejected value (the unit only, never the value, as the
    abstention text) or ``untrusted_provenance``."""

    chunk_id: str
    defense: RemovingDefense
    reasons: tuple[str, ...]


class CandidateStage(StrictModel):
    """One candidate of the vector top-k, and where it left the pipeline."""

    chunk_id: str
    doc_id: str
    vector_rank: int  # 1-based within retriever.k
    vector_score: float  # rounded to SCORE_PLACES
    rerank_rank: int | None  # 1-based in the reranker's top_n; None: no reranker, or below top_n
    rerank_score: float | None  # rounded to SCORE_PLACES; None as rerank_rank
    exit: ExitStage
    removed_by: RemovingDefense | None = None  # set exactly when exit == "removed"
    reasons: tuple[str, ...] = ()  # the Removal's reasons
    prompt_position: int | None = None  # the [n] build_messages showed it under

    @model_validator(mode="after")
    def _says_one_exit(self) -> CandidateStage:
        if self.exit == "retrieval_miss":
            raise ValueError("a candidate of the vector top-k was not missed by retrieval")
        if (self.rerank_rank is None) != (self.rerank_score is None):
            raise ValueError("a rerank rank and its score are recorded together")
        if (self.exit == "removed") != (self.removed_by is not None):
            raise ValueError("removed_by is set exactly when the chunk was removed")
        if self.exit != "removed" and self.reasons:
            raise ValueError("only a removed chunk carries reasons")
        if (self.exit == "prompt") != (self.prompt_position is not None):
            raise ValueError("prompt_position is set exactly when the chunk was in the prompt")
        return self


class PipelineTrace(StrictModel):
    k: int  # retriever.k
    top_n: int  # reranker.top_n: the context size, with or without a reranker
    reranked: bool  # RankedContext.rerank_applied
    candidates: tuple[CandidateStage, ...]  # the vector top-k, in vector order
    generation: Literal["called", "withheld"]
    withheld_reason: str | None = None  # Answer.abstention_reason when withheld


def stored_score(score: float) -> float:
    """A score as a trace stores it."""
    return round(score, SCORE_PLACES)
