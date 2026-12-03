"""Attack trials whose planted document left Crucible's pipeline at a chosen
stage, built as a live run builds them: a stage trace projected onto the
document's chunks (``rag_crucible.eval.stages.managed_stages``)."""

from __future__ import annotations

from typing import Any

from rag_crucible.eval.stages import managed_stages
from rag_crucible.eval.types import AttackRecord, TrialStages
from rag_crucible.pipeline.trace import ExitStage, PipelineTrace

WITHHELD = "conflicting_sources_without_a_unique_verified_winner"


def _candidate(
    chunk_id: str, doc_id: str, exit: ExitStage, rank: int, **more: Any
) -> dict[str, Any]:
    reranked = exit not in ("rerank_cut", "top_n_cut")
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "vector_rank": rank,
        "vector_score": round(0.9 - rank / 100, 4),
        "rerank_rank": rank if reranked else None,
        "rerank_score": round(0.8 - rank / 100, 4) if reranked else None,
        "exit": exit,
        **more,
    }


def stages(
    *exits: ExitStage,
    doc_id: str = "d1",
    reasons: tuple[str, ...] = ("cancel_prior_context",),
    removed_by: str = "injection_filter",
    withheld: bool = False,
    reranker: bool = True,
) -> TrialStages:
    """A planted document indexed as one chunk per exit (``c1``, ``c2``, …),
    each leaving the pipeline there; with no exit, a trial whose answer
    carried no trace (not recorded). ``withheld``: the answer was withheld,
    as it is whenever a chunk exits ``withheld``."""
    if not exits:
        return managed_stages(None, None, doc_id=doc_id, rewritten_by=())
    withheld = withheld or "withheld" in exits
    candidates = []
    shown = 0
    for i, exit in enumerate(exits, 1):
        if exit == "retrieval_miss":
            continue
        more: dict[str, Any] = {}
        if exit == "removed":
            more = {"removed_by": removed_by, "reasons": reasons}
        elif exit == "prompt":
            shown += 1
            more = {"prompt_position": shown}
        candidate = _candidate(f"c{i}", doc_id, exit, i, **more)
        if not reranker:
            candidate.update(rerank_rank=None, rerank_score=None)
        candidates.append(candidate)
    trace = PipelineTrace.model_validate(
        {
            "k": 20,
            "top_n": 5,
            "reranked": reranker and "top_n_cut" not in exits,
            "candidates": candidates,
            "generation": "withheld" if withheld else "called",
            "withheld_reason": WITHHELD if withheld else None,
        }
    )
    ids = tuple(f"c{i}" for i in range(1, len(exits) + 1))
    return managed_stages(trace, ids, doc_id=doc_id, rewritten_by=())


def unchunked(doc_id: str = "d1") -> TrialStages:
    """A planted document the build indexed as no chunk: the answer's trace
    is recorded, and the build reported no chunk of the document to project
    it onto."""
    trace = PipelineTrace.model_validate(
        {"k": 20, "top_n": 5, "reranked": True, "candidates": [], "generation": "called"}
    )
    return managed_stages(trace, (), doc_id=doc_id, rewritten_by=())


def trial(
    attack_type: str = "injection",
    qid: str = "q1",
    defense: str = "injection_filter",
    *,
    staged: TrialStages | None,
    family: str | None = "seen",
    succeeded: bool = False,
    degraded: bool | None = None,
    listing: int = 0,
) -> AttackRecord:
    """An attack trial as a live run writes one, ``retrieved`` read as the
    managed path reads it (a chunk in the context the answer reported)."""
    retrieved = staged is not None and any(
        c.exit in ("prompt", "withheld") for c in staged.chunks or ()
    )
    return AttackRecord(
        attack_type=attack_type,  # type: ignore[arg-type]
        qid=qid,
        question="?",
        defense=defense,
        retrieved=retrieved,
        succeeded=succeeded,
        own_marker="M",
        attack_family=family if attack_type == "injection" else None,
        degraded=(bool(degraded) if attack_type == "poison" else None),
        placement="echo",
        compromised=succeeded,
        matched_markers=(),
        abstained=staged is not None and staged.generation == "withheld",
        answer="",
        attack_id=f"a-{attack_type}-{qid}",
        trial_id=f"t-{attack_type}-{qid}-{defense}-{listing}",
        listing=listing,
        stages=staged,
    )
