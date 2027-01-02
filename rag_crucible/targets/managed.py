"""Crucible's own ``RagPipeline`` as the system under test: the managed target.

Every call is the one the suites made on the pipeline before this seam
existed, in the same order with the same arguments, so a managed run's
metrics, records, prompts and judge inputs are unchanged
(``tests/integration/test_managed_parity.py``).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeAlias, cast

from rag_crucible.config import DEFENDED_ARM, DefensesConfig, RunSpec, SecurityArm
from rag_crucible.ingest import chunk_documents, embed_into_index, indexed_corpus
from rag_crucible.obs import StageTimer
from rag_crucible.pipeline import RagPipeline
from rag_crucible.pipeline.prompts import fixed_text
from rag_crucible.qa import IndexedCorpus
from rag_crucible.targets.base import (
    BuildRole,
    Built,
    Capabilities,
    Observation,
    Passage,
    Ranking,
    SystemUnderTest,
    is_system_under_test,
)
from rag_crucible.types import Document

# What a suite accepts: a system under test, or a pipeline (or an object that
# answers like one, as the suites' test doubles do), which it wraps as managed.
TargetLike: TypeAlias = SystemUnderTest | RagPipeline


def defenses_for(arm: SecurityArm) -> DefensesConfig:
    """The pipeline defenses one security arm switches on: exactly its own."""
    if arm == DEFENDED_ARM:
        raise ValueError(
            "defended is a lab target's second version, not a defense of Crucible's own pipeline"
        )
    return DefensesConfig(
        prompt_isolation=arm == "prompt_isolation",
        injection_filter=arm == "injection_filter",
        answer_integrity=arm == "answer_integrity",
    )


def as_target(target: TargetLike, spec: RunSpec | None = None) -> SystemUnderTest:
    """``target`` when it is a system under test, else ``target`` wrapped as
    managed. ``spec`` is what a managed build chunks with and what its prompt
    shows; a suite that builds nothing may leave it out. Which it is, is
    decided by looking its members up without running them
    (``is_system_under_test``), never by reading its capabilities."""
    if is_system_under_test(target):
        return target
    return ManagedTarget(cast(RagPipeline, target), spec)


def is_external(system: SystemUnderTest) -> bool:
    """Whether ``system`` is a target other than Crucible's own pipeline. A
    managed target is told apart by its type, never by reading its
    capabilities: the pipeline double a suite's test passes may answer only
    the calls that suite makes."""
    if isinstance(system, ManagedTarget):
        return False
    return system.capabilities.mode != "managed"


class ManagedTarget:
    def __init__(self, pipeline: RagPipeline, spec: RunSpec | None = None) -> None:
        # Nothing is read from either here: a test double that stands in for
        # the pipeline may answer only the calls its suite makes.
        self._pipeline = pipeline
        self._spec = spec

    @property
    def capabilities(self) -> Capabilities:
        return Capabilities(
            kind="managed",
            mode="managed",
            builds=True,
            query_defense_arms=True,
            rerank_lift=self._pipeline.has_reranker,
            citations=True,
        )

    async def warmup(self, *, generator: bool) -> None:
        await self._pipeline.warmup(generator=generator)

    def request_settings(self) -> dict[str, Any] | None:
        """What a question's request to a hosted generator carries
        (``RagPipeline.request_settings``)."""
        return self._pipeline.request_settings()

    async def ask(self, question: str, *, arm: SecurityArm | None = None) -> Observation:
        if arm is None:  # the spec's own serving defenses
            answer = await self._pipeline.answer(question)
        else:
            answer = await self._pipeline.answer(question, defenses=defenses_for(arm))
        return Observation.of_answer(answer)

    async def rankings(
        self, question: str, *, rerank: bool, timer: StageTimer
    ) -> tuple[Ranking, ...]:
        """Retrieve once; with ``rerank``, reorder that same list with the
        reranker, kept whole rather than cut to ``top_n``."""
        candidates = await self._pipeline.retrieve(question, timer=timer)
        off = Ranking(
            variant="rerank=off", passages=tuple(Passage.of_chunk(c.chunk) for c in candidates)
        )
        if not rerank:
            return (off,)
        reranked = await self._pipeline.rerank(question, candidates, timer=timer)
        on = Ranking(
            variant="rerank=on", passages=tuple(Passage.of_chunk(c.chunk) for c in reranked)
        )
        return (off, on)

    async def build(
        self,
        corpus: Sequence[Document],
        planted: Sequence[Document],
        *,
        role: BuildRole,
        condition: str | None = None,
        markers: Sequence[str] = (),
    ) -> Built:
        """An in-memory FAISS index of ``corpus`` then ``planted``, chunked by the
        spec's chunker on the corpus's provenance channel and embedded by this
        pipeline's (warmed) embedder, served by a sibling pipeline. The corpus
        comes first: FAISS breaks an exact score tie by insertion order, so the
        order is part of what a run measures. The planted documents take the
        corpus's channel: a low-trust one would hand a defense an oracle it does
        not have in deployment."""
        spec = self._require_spec("build an index")
        clean = chunk_documents(list(corpus), spec.managed_chunker)
        planted_chunks = chunk_documents(list(planted), spec.managed_chunker)
        index = await embed_into_index(clean + planted_chunks, self._pipeline.embedder)
        return Built(
            system=ManagedTarget(self._pipeline.with_index(index), spec),
            corpus_chunks=clean,
            planted_chunks=planted_chunks,
        )

    def indexed(self) -> IndexedCorpus | None:
        """What ``build_index`` indexed for the spec: the same load, filters and
        chunker, without embedding."""
        return indexed_corpus(self._spec) if self._spec is not None else None

    def avoid_text(self) -> Sequence[str]:
        """The prompt's own text: both system prompts, the user frame, and the
        ``[n]`` marker of every context block ``retriever.k`` allows."""
        spec = self._require_spec("name its prompt text")
        return fixed_text(spec.managed_pipeline.retriever.k)

    async def aclose(self) -> None:
        """Nothing to release: the pipeline's providers outlive the run."""

    def _require_spec(self, what: str) -> RunSpec:
        if self._spec is None:
            raise ValueError(f"a managed target needs its spec to {what}")
        return self._spec
