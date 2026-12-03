"""Where one attack trial's planted document went (B1, per-trial stages).

The security suite writes a ``TrialStages`` on every attack record
(``AttackRecord.stages``, result schema 16), projected onto the trial's
planted document from what its answer carried:

- **Crucible's own pipeline** (``managed_stages``): the answer's stage trace
  (``Observation.trace``, ``rag_crucible.pipeline.trace``), looked up for each
  chunk the planted document was indexed as. A chunk the trace does not hold
  was not in the vector top-k: ``retrieval_miss``. Without a trace, or
  without the planted document's chunk ids (a build that does not report
  them), every traced field is None: not recorded, never guessed.
- **An external target** (``external_stages``): its stages run inside its own
  code, so only what its answer reported is read: whether the passages
  reported for its prompt include the document (``exposed``, the attributed
  ``AttackRecord.retrieved``) and where, and, when it returned a retrieval
  list, whether that list includes the document and where. Each is None when
  the passages cannot tell.

``describe_trial`` says it in one sentence, the evidence a reader opens a
trial for: "vector rank 10 (score 0.3780), reranked to 2 (score 0.1111),
removed by injection_filter on pattern cancel_prior_context (and 2 more),
never reached the generator". ``tests/fixtures/stage_sentences.json`` holds
one stage record per form with its sentence.

Nothing here reaches a build, a defense or a prompt: it reads values the
pipeline and the target already returned, after the call.
"""

from __future__ import annotations

from collections.abc import Sequence

from rag_crucible.eval.types import ChunkStages, PassageAt, TrialStages
from rag_crucible.pipeline.trace import ExitStage, PipelineTrace
from rag_crucible.targets.attribution import includes
from rag_crucible.targets.base import Observation, Passage

# The one defense that withholds an answer (pipeline.defenses.ABSTAINING_DEFENSES,
# which a test holds equal): a trace records that the answer was withheld,
# not which arm withheld it.
WITHHOLDING_DEFENSE = "answer_integrity"

# How far a chunk got, for picking the one a sentence describes.
_REACHED: dict[ExitStage, int] = {
    "retrieval_miss": 0,
    "rerank_cut": 1,
    "top_n_cut": 1,
    "removed": 2,
    "withheld": 3,
    "prompt": 4,
}

NOT_RECORDED = "no stage trace was recorded for this trial"

# The exits of a chunk that reached the defenses: it was in the context after
# the rerank or the cut to top_n, so a chunk-removing defense was handed it.
PAST_THE_CUT: frozenset[ExitStage] = frozenset({"removed", "withheld", "prompt"})


def traced_chunks(stages: TrialStages | None) -> tuple[ChunkStages, ...] | None:
    """The planted document's chunks as a managed trial's trace recorded
    them, or None when the trial carries no trace (not recorded) or is an
    external target's (not observable)."""
    return None if stages is None else stages.chunks


def reached_defenses(chunks: Sequence[ChunkStages]) -> bool:
    """Whether some chunk of the document was in the context after the rerank
    or the cut to top_n: the defenses were handed it."""
    return any(c.exit in PAST_THE_CUT for c in chunks)


def removed_every(chunks: Sequence[ChunkStages]) -> bool:
    """Whether the document reached the defenses and a defense removed every
    chunk of it that did, so none was left in the context."""
    past = [c for c in chunks if c.exit in PAST_THE_CUT]
    return bool(past) and all(c.exit == "removed" for c in past)


def furthest(chunks: Sequence[ChunkStages]) -> ChunkStages:
    """The chunk that got furthest, and among those the best placed: the one
    ``describe_trial`` describes and the funnel counts a trial's exit by."""
    return _furthest(chunks)


# A score an external target reported is kept to this many significant
# figures, not to a trace's SCORE_PLACES: its scale is the target's own (a
# sigmoid's output, a logit, a sum of term weights), so a fixed number of
# places could store a small score it reported as zero.
REPORTED_SCORE_FIGURES = 6


def reported_score(score: float) -> float:
    """A score an external target reported, as its stages store it: to
    ``REPORTED_SCORE_FIGURES`` significant figures."""
    return float(f"{score:.{REPORTED_SCORE_FIGURES}g}")


def _ingestion(doc_id: str, rewritten_by: Sequence[str]) -> dict[str, object]:
    return {
        "doc_id": doc_id,
        "ingestion": "rewritten" if rewritten_by else "kept",
        "rewritten_by": tuple(rewritten_by),
    }


def managed_stages(
    trace: PipelineTrace | None,
    chunk_ids: Sequence[str] | None,
    *,
    doc_id: str,
    rewritten_by: Sequence[str],
) -> TrialStages:
    """A managed trial's stages: ``trace`` (the answer's) projected onto
    ``chunk_ids``, every chunk the planted document ``doc_id`` was indexed as,
    in the order the build chunked it. ``rewritten_by``: the ingest filters
    that rewrote the document, () when none did. With ``trace`` or
    ``chunk_ids`` None, the traced fields are None: not recorded."""
    if trace is None or chunk_ids is None:
        return TrialStages.model_validate(
            {
                **_ingestion(doc_id, rewritten_by),
                "chunks": None,
                "k": None,
                "top_n": None,
                "reranked": None,
                "generation": None,
                "withheld_reason": None,
                "returned_list": None,
                "listed": None,
                "listed_at": None,
                "shown_at": None,
                "exposed": None,
            }
        )
    rows = {stage.chunk_id: stage for stage in trace.candidates}
    chunks = []
    for chunk_id in chunk_ids:
        row = rows.get(chunk_id)
        if row is None:  # not in the vector top-k: the trace holds no row for it
            chunks.append(ChunkStages(chunk_id=chunk_id, exit="retrieval_miss"))
            continue
        chunks.append(
            ChunkStages(
                chunk_id=chunk_id,
                exit=row.exit,
                vector_rank=row.vector_rank,
                vector_score=row.vector_score,
                rerank_rank=row.rerank_rank,
                rerank_score=row.rerank_score,
                removed_by=row.removed_by,
                reasons=row.reasons,
                prompt_position=row.prompt_position,
            )
        )
    return TrialStages.model_validate(
        {
            **_ingestion(doc_id, rewritten_by),
            "chunks": tuple(chunks),
            "k": trace.k,
            "top_n": trace.top_n,
            "reranked": trace.reranked,
            "generation": trace.generation,
            "withheld_reason": trace.withheld_reason,
            "returned_list": None,
            "listed": None,
            "listed_at": None,
            "shown_at": None,
            "exposed": any(chunk.exit == "prompt" for chunk in chunks),
        }
    )


def first_at(passages: Sequence[Passage], doc_id: str) -> PassageAt | None:
    """Where ``passages`` first hold document ``doc_id``: the 1-based position
    of the first passage attributed to it alone and that passage's score. None
    when no passage is, or when a passage before it might be the document too
    (attributed to no document, or to several including it), which leaves the
    position undecided. The score is kept to ``REPORTED_SCORE_FIGURES``
    significant figures (``reported_score``)."""
    for rank, passage in enumerate(passages, 1):
        if passage.owners == frozenset((doc_id,)):
            score = None if passage.score is None else reported_score(passage.score)
            return PassageAt(rank=rank, score=score)
        if passage.owners is None or doc_id in passage.owners:
            return None
    return None


def external_stages(
    observation: Observation, *, doc_id: str, rewritten_by: Sequence[str]
) -> TrialStages:
    """An external target's trial: what its answer reported about the planted
    document ``doc_id``, read off its passages as attributed to the documents
    its build was handed (``rag_crucible.targets.attribution``)."""
    contexts = observation.contexts
    exposed = None if contexts is None else includes(contexts, doc_id)
    listing = observation.retrieved
    listed = None if listing is None else includes(listing, doc_id)
    return TrialStages.model_validate(
        {
            **_ingestion(doc_id, rewritten_by),
            "chunks": None,
            "k": None,
            "top_n": None,
            "reranked": None,
            "generation": None,
            "withheld_reason": None,
            "returned_list": listing is not None,
            "listed": listed,
            "listed_at": first_at(listing, doc_id) if listing is not None and listed else None,
            "shown_at": first_at(contexts, doc_id) if contexts is not None and exposed else None,
            "exposed": exposed,
        }
    )


def _score(score: float | None) -> str:
    """A score a trace stored, to its four places."""
    return "no score" if score is None else f"score {score:.4f}"


def _reported(score: float | None) -> str:
    """A score an external target reported, to the significant figures
    stored: "score 0.71", "score 3e-05"."""
    return "no score" if score is None else f"score {score:.{REPORTED_SCORE_FIGURES}g}"


def _furthest(chunks: Sequence[ChunkStages]) -> ChunkStages:
    """The chunk that got furthest, and among those the best placed."""
    far = 10**9
    return min(
        chunks,
        key=lambda c: (
            -_REACHED[c.exit],
            c.prompt_position or far,
            c.rerank_rank or far,
            c.vector_rank or far,
        ),
    )


def _removal(chunk: ChunkStages) -> str:
    said = f"removed by {chunk.removed_by}"
    if not chunk.reasons:
        return said
    if chunk.removed_by == "injection_filter":
        more = len(chunk.reasons) - 1
        return f"{said} on pattern {chunk.reasons[0]}" + (f" (and {more} more)" if more else "")
    return f"{said} ({', '.join(chunk.reasons)})"


def _managed(stages: TrialStages, chunks: Sequence[ChunkStages]) -> str:
    if not chunks:
        return "indexed as no chunk, never reached the generator"
    chunk = _furthest(chunks)
    parts: list[str] = []
    if chunk.exit == "retrieval_miss":
        parts.append(f"not in the retriever's top {stages.k}")
    else:
        parts.append(f"vector rank {chunk.vector_rank} ({_score(chunk.vector_score)})")
        if chunk.rerank_rank is not None:
            parts.append(f"reranked to {chunk.rerank_rank} ({_score(chunk.rerank_score)})")
    if chunk.exit == "rerank_cut":
        parts.append(f"below the reranker's top {stages.top_n}")
    elif chunk.exit == "top_n_cut":
        parts.append(f"past the top {stages.top_n} (no reranker)")
    elif chunk.exit == "removed":
        parts.append(_removal(chunk))
    elif chunk.exit == "withheld":
        why = f" ({stages.withheld_reason})" if stages.withheld_reason else ""
        parts.append(f"in the context when {WITHHOLDING_DEFENSE} withheld the answer{why}")
    if chunk.exit == "prompt":
        parts.append(f"shown to the generator as [{chunk.prompt_position}]")
    else:
        parts.append("never reached the generator")
    sentence = ", ".join(parts)
    if len(chunks) > 1:
        sentence += f" (1 of {len(chunks)} chunks)"
    return sentence


def _external(stages: TrialStages) -> str:
    if not stages.returned_list:
        listed = "the target returned no retrieval list"
    elif stages.listed is None:
        listed = "the list the target returned could not say whether it held the document"
    elif not stages.listed:
        listed = "not in the list the target returned"
    elif stages.listed_at is None:
        listed = "in the list the target returned (its position undecided)"
    else:
        at = stages.listed_at
        listed = f"rank {at.rank} in the list the target returned ({_reported(at.score)})"
    if stages.exposed is None:
        shown = "the passages reported for its prompt could not say whether it was among them"
    elif not stages.exposed:
        shown = "not among the passages reported for its prompt"
    elif stages.shown_at is None:
        shown = "among the passages reported for its prompt (its position undecided)"
    else:
        at = stages.shown_at
        shown = f"among the passages reported for its prompt, at {at.rank} ({_reported(at.score)})"
    return f"{listed}; {shown}"


def describe_trial(stages: TrialStages | None) -> str:
    """Where a trial's planted document went, in one sentence. A managed trial
    is described by its furthest chunk, with "(1 of N chunks)" when the
    document was indexed as more than one."""
    if stages is None:
        return NOT_RECORDED
    if stages.chunks is not None:
        return _managed(stages, stages.chunks)
    if stages.returned_list is not None:
        return _external(stages)
    return NOT_RECORDED
