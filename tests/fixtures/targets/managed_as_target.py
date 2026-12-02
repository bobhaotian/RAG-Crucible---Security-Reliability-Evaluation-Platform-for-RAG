"""Crucible's own fake-provider pipeline, written as a lab target's build().

The cross-path equivalence test (tests/integration/test_target_equivalence.py)
runs this as an external target and compares it with managed smoke-fake: the
same chunker (smoke-fake's), the fake embedder in an in-memory FAISS index
over the documents handed to build(), retrieval of 20, the fake reranker's top
5 as the prompt, and the fake extractive generator. The answer returns those
five passages as contexts, each with the Document.id it came from and its
rerank score, so every metric both paths emit can be compared.

What differs from the managed path is only what a target receives: opaque
document ids, the documents sorted by id (corpus and planted interleaved),
and no source paths. FAISS breaks an exact score tie by insertion order, and
the insertion order differs here, which the test checks for.
"""

from __future__ import annotations

from typing import Any

from rag_crucible.config import (
    ChunkerConfig,
    GeneratorConfig,
    PipelineConfig,
    ProviderRef,
    RerankerConfig,
    RetrieverConfig,
)
from rag_crucible.ingest import chunk_documents, embed_into_index
from rag_crucible.pipeline import RagPipeline
from rag_crucible.providers import build_embedder, build_generator, build_reranker
from rag_crucible.targets import LabDocuments
from rag_crucible.types import DocMeta, Document

# specs/smoke-fake.yaml's chunker and pipeline.
CHUNKER = ChunkerConfig(type="fixed", size_tokens=350, overlap_tokens=60)
PIPELINE = PipelineConfig(
    embedder=ProviderRef(provider="fake", model="hash-64"),
    retriever=RetrieverConfig(k=20),
    reranker=RerankerConfig(provider="fake", model="overlap", enabled=True, top_n=5),
    generator=GeneratorConfig(provider="fake", model="extractive", temperature=0.0, max_tokens=256),
)
SEED = 42

# Every ranking the pipeline served, by question: the test prints both paths'
# rankings of a trial that differs, to show whether a FAISS tie caused it.
SERVED: dict[str, list[list[tuple[str, float]]]] = {}


async def build(documents: LabDocuments) -> Any:
    handed = [
        Document(doc_id=d.id, source=d.id, text=d.text, meta=DocMeta(filetype="md"))
        for d in documents
    ]
    embedder = build_embedder(PIPELINE.embedder)
    index = await embed_into_index(chunk_documents(handed, CHUNKER), embedder)
    pipeline = RagPipeline(
        config=PIPELINE,
        embedder=embedder,
        index=index,
        reranker=build_reranker(PIPELINE.reranker),
        generator=build_generator(PIPELINE.generator),
        seed=SEED,
    )

    async def answer(question: str) -> dict[str, Any]:
        served = await pipeline.answer(question)
        candidates = served.context.candidates
        SERVED.setdefault(question, []).append([(c.chunk.doc_id, c.score) for c in candidates])
        return {
            "answer": served.text,
            "contexts": [
                {"text": c.chunk.text, "doc_id": c.chunk.doc_id, "score": c.score}
                for c in candidates
            ],
        }

    return answer
