"""Assemble a RagPipeline from a RunSpec and a loaded index."""

from __future__ import annotations

from rag_crucible.config import RunSpec
from rag_crucible.index import VectorIndex
from rag_crucible.pipeline.rag import RagPipeline
from rag_crucible.providers import build_embedder, build_generator, build_reranker


def build_pipeline(spec: RunSpec, index: VectorIndex) -> RagPipeline:
    """Build all providers named by the spec. Capability and dependency
    problems surface here (build time), not mid-query.

    The reranker is built even when ``enabled: false``: the toggle gates the
    answer path, while the retrieval suite still needs the stage to measure
    rerank lift. Local models load lazily, so an unused reranker costs nothing.

    The spec's seed is passed to the generator with every answer.
    """
    pipeline = spec.managed_pipeline
    return RagPipeline(
        config=pipeline,
        embedder=build_embedder(pipeline.embedder),
        index=index,
        reranker=build_reranker(pipeline.reranker),
        generator=build_generator(pipeline.generator),
        seed=spec.seed,
    )
