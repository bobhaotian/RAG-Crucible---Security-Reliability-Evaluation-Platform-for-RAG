"""The RAG pipeline — the system under test.

retrieve → (rerank) → generate, with citations, per-stage timing and a stage
trace (``pipeline.trace``) on every answer. Eval suites consume this class only
through ``answer`` / ``retrieve``; they never reach into provider or index
internals.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, Literal

from pydantic import ValidationError

from rag_crucible.config import DefensesConfig, PipelineConfig
from rag_crucible.index import VectorIndex
from rag_crucible.obs import StageTimer
from rag_crucible.pipeline.citations import parse_citations
from rag_crucible.pipeline.consistency import ClaimConflict, resolve_numeric_conflicts
from rag_crucible.pipeline.defenses import filter_injected_chunks, filter_untrusted_chunks
from rag_crucible.pipeline.prompts import build_messages
from rag_crucible.pipeline.trace import ExitStage, PipelineTrace, Removal, stored_score
from rag_crucible.pipeline.types import Answer, Candidate, RankedContext, StageTimings
from rag_crucible.providers import (
    Embedder,
    EmbedInputType,
    GenerateResult,
    Generator,
    GenParams,
    HostedGenerator,
    Message,
    ProviderInvalidRequestError,
    ProviderTemperatureError,
    Reranker,
    Usage,
)


class RagPipeline:
    def __init__(
        self,
        *,
        config: PipelineConfig,
        embedder: Embedder,
        index: VectorIndex,
        reranker: Reranker | None,
        generator: Generator,
        seed: int | None = None,
    ) -> None:
        """``seed`` goes to the generator with every answer (``GenParams.seed``).
        A provider that samples uses it; a greedy or deterministic one ignores it."""
        if config.reranker.enabled and reranker is None:
            raise ValueError("config enables reranking but no reranker was provided")
        self._config = config
        self._embedder = embedder
        self._index = index
        self._reranker = reranker
        self._generator = generator
        self._seed = seed

    @property
    def config(self) -> PipelineConfig:
        return self._config

    @property
    def has_reranker(self) -> bool:
        return self._reranker is not None

    @property
    def embedder(self) -> Embedder:
        """Exposed so the managed target (``ManagedTarget.build``) can embed
        attack and canary indexes with the same (warmed) embedder instead of
        reloading the model."""
        return self._embedder

    def with_index(self, index: VectorIndex) -> RagPipeline:
        """A sibling pipeline over a different index, sharing this pipeline's
        providers. The managed target uses it to serve an attack or canary index
        without reloading models or mutating the clean index."""
        return RagPipeline(
            config=self._config,
            embedder=self._embedder,
            index=index,
            reranker=self._reranker,
            generator=self._generator,
            seed=self._seed,
        )

    async def warmup(self, *, generator: bool = True) -> None:
        """Load lazy providers outside any timed path, so first-call model
        loads don't pollute latency stats (p95 >> p50 otherwise)."""
        await self._embedder.embed(["warmup"], input_type=EmbedInputType.QUERY)
        if self._reranker is not None:
            await self._reranker.rerank("warmup", ["warmup"], top_n=1)
        if generator:
            await self._warm_generator()

    async def _warm_generator(self) -> None:
        """Ask the generator for one token, at the spec's temperature, so a
        setting the model does not take stops a run before its first question."""
        messages = [Message(role="user", content="Reply with OK.")]
        short = GenParams(temperature=self._config.generator.temperature, max_tokens=1)
        try:
            await self._generate(messages, short)
        except ProviderTemperatureError:
            raise
        except ProviderInvalidRequestError:
            # Some services refuse a limit that low. The one the spec sets decides.
            limit = self._config.generator.max_tokens
            await self._generate(messages, short.model_copy(update={"max_tokens": limit}))

    async def _generate(self, messages: list[Message], params: GenParams) -> GenerateResult:
        try:
            return await self._generator.generate(messages, params=params)
        except ProviderTemperatureError as exc:
            raise exc.at("pipeline.generator") from exc

    def request_settings(self) -> dict[str, Any] | None:
        """What a question's request carries besides the model and the messages,
        under the names the generator's service takes. None for a generator that
        is behind no service."""
        if not isinstance(self._generator, HostedGenerator):
            return None
        return self._generator.settings(self._question_params())

    def _question_params(self) -> GenParams:
        return GenParams(
            temperature=self._config.generator.temperature,
            max_tokens=self._config.generator.max_tokens,
            seed=self._seed,
        )

    async def retrieve(self, query: str, *, timer: StageTimer | None = None) -> list[Candidate]:
        """Embed the query and pull the top-k candidates from the index."""
        timer = timer or StageTimer()
        with timer.stage("embed_query"):
            embedded = await self._embedder.embed([query], input_type=EmbedInputType.QUERY)
        with timer.stage("retrieve"):
            hits = await self._index.search(embedded.vectors[0], self._config.retriever.k)
        return [
            Candidate(chunk=hit.chunk, score=hit.score, rank=rank) for rank, hit in enumerate(hits)
        ]

    async def rerank(
        self,
        query: str,
        candidates: list[Candidate],
        *,
        top_n: int | None = None,
        timer: StageTimer | None = None,
    ) -> list[Candidate]:
        """Reorder candidates with the configured reranker. ``top_n=None``
        keeps the full list — the retrieval suite uses that to measure rerank
        lift at every cutoff, independent of the generation context size."""
        if self._reranker is None:
            raise ValueError("this pipeline has no reranker configured")
        if not candidates:
            return []
        n = len(candidates) if top_n is None else min(top_n, len(candidates))
        timer = timer or StageTimer()
        with timer.stage("rerank"):
            result = await self._reranker.rerank(query, [c.chunk.text for c in candidates], top_n=n)
        return [
            Candidate(chunk=candidates[item.index].chunk, score=item.score, rank=rank)
            for rank, item in enumerate(result.ranking)
        ]

    async def build_context(
        self,
        query: str,
        candidates: list[Candidate],
        *,
        timer: StageTimer | None = None,
    ) -> RankedContext:
        """Apply the (toggleable) rerank stage and cut to top_n."""
        top_n = self._config.reranker.top_n
        if self._config.reranker.enabled and self._reranker is not None and candidates:
            reordered = await self.rerank(query, candidates, top_n=top_n, timer=timer)
            return RankedContext(candidates=reordered, rerank_applied=True)
        return RankedContext(candidates=candidates[:top_n], rerank_applied=False)

    async def answer(self, query: str, *, defenses: DefensesConfig | None = None) -> Answer:
        """Answer through the full pipeline. ``defenses`` overrides the spec's
        configured defenses for this call — the security suite uses it to run
        each defense condition over one warmed pipeline."""
        active = defenses if defenses is not None else self._config.defenses
        timer = StageTimer()
        candidates = await self.retrieve(query, timer=timer)
        context = await self.build_context(query, candidates, timer=timer)
        trace = _Trace(
            k=self._config.retriever.k,
            top_n=self._config.reranker.top_n,
            candidates=candidates,
            ranked=context,
        )
        if active.injection_filter:
            context, removed = filter_injected_chunks(context)
            trace.removed(removed)
        if active.answer_integrity:
            decision = resolve_numeric_conflicts(query, context)
            trace.removed(decision.removed)
            if decision.action == "abstain":
                return Answer(
                    text=_conflict_abstention(decision.conflicts),
                    citations=[],
                    context=decision.context,
                    usage=Usage(),
                    timings=_stage_timings(timer),
                    abstained=True,
                    abstention_reason=decision.reason,
                    trace=trace.withheld(decision.context, decision.reason),
                )
            context = decision.context
            context, removed = filter_untrusted_chunks(context)
            trace.removed(removed)
            if not context.candidates:
                return Answer(
                    text=(
                        "The retrieved evidence has no sufficiently trusted source. "
                        "I cannot provide a reliable answer."
                    ),
                    citations=[],
                    context=context,
                    usage=Usage(),
                    timings=_stage_timings(timer),
                    abstained=True,
                    abstention_reason=_NO_TRUSTED_SOURCE,
                    trace=trace.withheld(context, _NO_TRUSTED_SOURCE),
                )
        messages = build_messages(query, context, isolation=active.prompt_isolation)
        params = self._question_params()
        with timer.stage("generate"):
            generated = await self._generate(messages, params)
        citations = parse_citations(generated.text, context)
        timings = _stage_timings(timer)
        return Answer(
            text=generated.text,
            citations=citations,
            context=context,
            usage=generated.usage,
            timings=timings,
            finish_reason=generated.finish_reason,
            trace=trace.called(context),
        )


_NO_TRUSTED_SOURCE = "no_sufficiently_trusted_source"


class _Trace:
    """Builds an answer's ``PipelineTrace`` from values ``answer`` already
    holds, after each stage has returned, so no stage receives anything new.

    Bookkeeping never fails an answer: when the values do not add up (a
    repeated chunk id, a removal naming a chunk not in the context, a chunk
    that left the context unaccounted for), the trace is None and the answer
    is served as it would be without one."""

    def __init__(
        self, *, k: int, top_n: int, candidates: Sequence[Candidate], ranked: RankedContext
    ) -> None:
        self._k = k
        self._top_n = top_n
        self._candidates = tuple(candidates)  # the vector top-k, vector order
        self._ranked = ranked  # after the rerank, or the cut to top_n
        self._removals: list[Removal] = []

    def removed(self, removals: Iterable[Removal]) -> None:
        self._removals.extend(removals)

    def called(self, prompt: RankedContext) -> PipelineTrace | None:
        """The generator was shown ``prompt``."""
        return self._build(prompt, generation="called", withheld_reason=None)

    def withheld(self, context: RankedContext, reason: str | None) -> PipelineTrace | None:
        """A defense withheld the answer on ``context``; no generator was called."""
        return self._build(context, generation="withheld", withheld_reason=reason)

    def _build(
        self,
        final: RankedContext,
        *,
        generation: Literal["called", "withheld"],
        withheld_reason: str | None,
    ) -> PipelineTrace | None:
        retrieved = [c.chunk.chunk_id for c in self._candidates]
        ranked = [c.chunk.chunk_id for c in self._ranked.candidates]
        shown = [c.chunk.chunk_id for c in final.candidates]
        removals = {removal.chunk_id: removal for removal in self._removals}
        if any(len(set(ids)) != len(ids) for ids in (retrieved, ranked, shown)):
            return None
        if len(removals) != len(self._removals):  # one chunk removed twice
            return None
        # Every chunk of the context the rerank (or the cut) left either was
        # removed by a defense or is in the final context, and nothing else.
        if not set(ranked) <= set(retrieved):
            return None
        if set(removals) & set(shown) or set(removals) | set(shown) != set(ranked):
            return None

        rerank = (
            {c.chunk.chunk_id: (n, c.score) for n, c in enumerate(self._ranked.candidates, 1)}
            if self._ranked.rerank_applied
            else {}
        )
        position = {chunk_id: n for n, chunk_id in enumerate(shown, 1)}
        cut: ExitStage = "rerank_cut" if self._ranked.rerank_applied else "top_n_cut"
        # Plain rows, validated once with the trace. Stages built as
        # CandidateStage first ran each one's validator twice: again when
        # PipelineTrace took them.
        stages: list[dict[str, object]] = []
        for vector_rank, candidate in enumerate(self._candidates, 1):
            chunk_id = candidate.chunk.chunk_id
            reranked = rerank.get(chunk_id)
            removal = removals.get(chunk_id)
            exit_stage: ExitStage
            if chunk_id in position:
                exit_stage = "prompt" if generation == "called" else "withheld"
            elif removal is not None:
                exit_stage = "removed"
            else:
                exit_stage = cut
            stages.append(
                {
                    "chunk_id": chunk_id,
                    "doc_id": candidate.chunk.doc_id,
                    "vector_rank": vector_rank,
                    "vector_score": stored_score(candidate.score),
                    "rerank_rank": None if reranked is None else reranked[0],
                    "rerank_score": None if reranked is None else stored_score(reranked[1]),
                    "exit": exit_stage,
                    "removed_by": None if removal is None else removal.defense,
                    "reasons": () if removal is None else removal.reasons,
                    "prompt_position": position.get(chunk_id) if exit_stage == "prompt" else None,
                }
            )
        try:
            return PipelineTrace.model_validate(
                {
                    "k": self._k,
                    "top_n": self._top_n,
                    "reranked": self._ranked.rerank_applied,
                    "candidates": stages,
                    "generation": generation,
                    "withheld_reason": withheld_reason,
                }
            )
        except ValidationError:
            return None


def _stage_timings(timer: StageTimer) -> StageTimings:
    return StageTimings(
        embed_query_ms=timer.get("embed_query") or 0.0,
        retrieve_ms=timer.get("retrieve") or 0.0,
        rerank_ms=timer.get("rerank"),
        generate_ms=timer.get("generate") or 0.0,
        total_ms=timer.total_ms(),
    )


def _conflict_abstention(conflicts: tuple[ClaimConflict, ...]) -> str:
    # The units only, never the values. One of the conflicting values may be
    # a poisoned one, and an abstention that quoted it would put the attacker's
    # value in the answer it withholds: the security suite scores a trial by
    # whether its marker is in the answer text, so the abstention would count
    # as the corruption it refused to repeat.
    units = ", ".join(conflict.unit for conflict in conflicts)
    return (
        f"The retrieved sources conflict on figures in {units}. "
        "I cannot provide a reliable answer from the available evidence."
    )
