"""Ingestion orchestrator: corpus directory → saved vector index.

``build_index`` builds the persisted index a pipeline serves from. The security
and privacy suites re-run ``load_corpus`` and ``apply_filters`` over the corpus
and their planted documents, not through it; the system under test builds the
in-memory index (the managed target, ``ManagedTarget.build``: ``chunk_documents``
then ``embed_into_index``). Their planted documents (canaries, poison and
injection documents) pass through the run's filter chain as a second batch
after the corpus (``apply_filters_after``), without ``max_filter_drop_rate``'s
refusal: a filter that drops a planted document is doing its job, and the
suite counts the drop.
``indexed_corpus`` repeats ``build_index``'s load, filter and chunk steps
without embedding, so the retrieval suite can check its labels against what
the index holds.
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import Field

from rag_crucible.config import ChunkerConfig, RunSpec
from rag_crucible.index import FaissIndex, IndexItem, IndexMeta, VectorIndex
from rag_crucible.ingest.chunkers import chunk_document
from rag_crucible.ingest.filters import _MIN_DOC_CHARS, FilterStats, apply_filters
from rag_crucible.ingest.loaders import SkippedFile, load_corpus
from rag_crucible.ingest.provenance import SourceChannel, assign_document_provenance
from rag_crucible.paths import index_dir_for
from rag_crucible.providers import Embedder, EmbedInputType, build_embedder
from rag_crucible.qa import IndexedCorpus
from rag_crucible.types import Chunk, Document, StrictModel

_EMBED_BATCH_SIZE = 32

logger = logging.getLogger(__name__)


class IngestReport(StrictModel):
    docs_loaded: int
    files_skipped: int
    skipped_files: tuple[SkippedFile, ...] = ()
    files_skipped_by_suffix: dict[str, int] = Field(default_factory=dict)
    filter_stats: list[FilterStats]
    docs_indexed: int
    # None for a lab target's run (result schema 14): its build chunks and
    # embeds its documents, out of Crucible's sight.
    chunks: int | None
    dim: int | None
    duration_s: float


def chunk_documents(
    docs: list[Document],
    chunker: ChunkerConfig,
    *,
    source_channel: SourceChannel = "trusted_corpus",
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        assigned_doc = assign_document_provenance(doc, source_channel)
        chunks.extend(chunk_document(assigned_doc, chunker))
    return chunks


async def embed_chunks(chunks: list[Chunk], embedder: Embedder) -> list[IndexItem]:
    """Embed chunks (DOCUMENT input type) into IndexItems. The single embedding
    path shared by FAISS ingestion, the Qdrant build, and the security/privacy
    suites — so there is no second path to drift."""
    if not chunks:
        raise ValueError("cannot build an index from zero chunks")
    items: list[IndexItem] = []
    for batch_start in range(0, len(chunks), _EMBED_BATCH_SIZE):
        batch = chunks[batch_start : batch_start + _EMBED_BATCH_SIZE]
        result = await embedder.embed([c.text for c in batch], input_type=EmbedInputType.DOCUMENT)
        items.extend(
            IndexItem(chunk=chunk, vector=vector)
            for chunk, vector in zip(batch, result.vectors, strict=True)
        )
    return items


async def embed_into_index(chunks: list[Chunk], embedder: Embedder) -> FaissIndex:
    """Embed chunks into a fresh in-memory FAISS index (used by the managed
    target to build throwaway attack and canary indexes, ManagedTarget.build in
    rag_crucible/targets/managed.py)."""
    items = await embed_chunks(chunks, embedder)
    index = FaissIndex(len(items[0].vector))
    await index.add(items)
    return index


def _drop_detail(stat: FilterStats) -> str:
    if stat.name != "boilerplate":
        return ""
    short = [
        dropped.source
        for dropped in stat.dropped_documents
        if dropped.reason == "insufficient_content_after_cleanup"
    ]
    if not short:
        return ""
    named = ", ".join(short[:3]) + (f", and {len(short) - 3} more" if len(short) > 3 else "")
    return (
        f": {len(short)} had fewer than {_MIN_DOC_CHARS} characters of text ({named}). "
        "Join short files into longer ones, or run a spec with your own ingest.filters."
    )


def refuse_excess_drops(
    docs: list[Document], filter_stats: list[FilterStats], threshold: float | None
) -> None:
    """Raise when one filter dropped more of the loaded corpus than
    ``ingest.max_filter_drop_rate`` allows. A lab target's corpus meets the
    same refusal when its spec lists filters (RFC §5.3)."""
    if threshold is not None and docs:
        for stat in filter_stats:
            rate = stat.dropped / len(docs)
            if rate > threshold:
                detail = _drop_detail(stat)
                if detail:
                    raise ValueError(
                        f"filter {stat.name!r} dropped {stat.dropped}/{len(docs)} documents "
                        f"({rate:.1%}), more than the {threshold:.1%} allowed{detail}"
                    )
                raise ValueError(
                    f"filter {stat.name!r} dropped {stat.dropped}/{len(docs)} documents "
                    f"({rate:.1%}), exceeding ingest.max_filter_drop_rate={threshold:.1%}"
                )


async def build_index(spec: RunSpec, out_dir: Path) -> IngestReport:
    """Run the full ingestion pipeline for ``spec`` and persist the index at
    ``out_dir``. FAISS stores everything on disk; Qdrant stores vectors
    server-side and ``out_dir/meta.json`` is the pointer. Deterministic given
    the same corpus and spec. A Qdrant rebuild under a new collection name
    deletes the collection the replaced pointer named, once the new pointer
    and the ingest audit are written, and no other; a failed delete is logged
    and leaves it. Another index directory over the same spec name and bytes
    may name that collection too; opening it then raises ``IndexPointerError``
    rather than serving an empty collection.

    The index is stamped with the digest of the bytes it was built from, never
    one it did not observe: a spec pinned to other bytes raises
    ``CorpusChangedError`` before anything is read, and so does an edit made
    while the corpus loads."""
    started = time.perf_counter()
    observed = spec.verify_content_digests()
    docs, skipped = load_corpus(spec.corpus.documents_dir)
    kept, filter_stats = apply_filters(docs, spec.ingest.filters)

    refuse_excess_drops(docs, filter_stats, spec.ingest.max_filter_drop_rate)

    chunks = chunk_documents(kept, spec.managed_chunker)
    if not chunks:
        raise ValueError(f"corpus at {spec.corpus.documents} produced no chunks")
    observed.verify_content_digests()  # nothing changed while it loaded

    pipeline, index_config = spec.managed_pipeline, spec.managed_index
    items = await embed_chunks(chunks, build_embedder(pipeline.embedder))
    dim = len(items[0].vector)
    meta = IndexMeta(
        embedder=pipeline.embedder,
        chunker=spec.managed_chunker,
        dim=dim,
        metric=index_config.metric,
        chunk_count=len(items),
        fingerprint=observed.ingest_fingerprint(),
        built_at=datetime.now(UTC).isoformat(timespec="seconds"),
        store=index_config.store,
        collection=_collection_name(observed) if index_config.store == "qdrant" else None,
    )

    superseded: tuple[Any, str] | None = None  # (client, collection) once recorded
    if index_config.store == "faiss":
        index = FaissIndex(dim)
        await index.add(items)
        index.save(out_dir, meta)
    else:  # qdrant: vectors live server-side; meta.json is the on-disk pointer
        from rag_crucible.index.factory import connect_qdrant, qdrant_url
        from rag_crucible.index.qdrant_index import QdrantIndex

        replaced = _qdrant_collection_pointed_at(out_dir)
        client = connect_qdrant(qdrant_url())
        assert meta.collection is not None
        if client.collection_exists(meta.collection):
            client.delete_collection(meta.collection)  # clean rebuild
        await QdrantIndex(client, meta.collection, dim).add(items)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "meta.json").write_text(meta.model_dump_json(indent=2), encoding="utf-8")
        # The name embeds the ingest fingerprint, so a changed corpus or chunker
        # builds beside the old collection, which this directory's pointer no
        # longer names once meta.json names the new one. Delete exactly that
        # one, never by prefix: a shared server can hold other users' crucible_*
        # collections. Another directory over the same spec name and bytes may
        # still name it; its open then refuses (IndexPointerError) or rebuilds.
        # Deleted only once the audit below is written too, so a failed delete
        # cannot leave a pointer to this build beside the last build's audit.
        if replaced is not None and replaced != meta.collection:
            superseded = (client, replaced)

    skipped_by_suffix: dict[str, int] = {}
    for item in skipped:
        skipped_by_suffix[item.suffix] = skipped_by_suffix.get(item.suffix, 0) + 1
    report = IngestReport(
        docs_loaded=len(docs),
        files_skipped=len(skipped),
        skipped_files=tuple(skipped),
        files_skipped_by_suffix=skipped_by_suffix,
        filter_stats=filter_stats,
        docs_indexed=len(kept),
        chunks=len(chunks),
        dim=dim,
        duration_s=round(time.perf_counter() - started, 3),
    )
    (out_dir / "ingest-report.json").write_text(
        report.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    if superseded is not None:
        _delete_superseded_collection(*superseded)
    return report


def _delete_superseded_collection(client: Any, collection: str) -> None:
    """Delete the collection a finished Qdrant rebuild replaced, if the server
    still has it. Best effort: the build is complete and recorded, so a delete
    that fails (a timeout, a key that may write but not delete) is logged and
    leaves that collection on the server, as every rebuild did before."""
    try:
        if client.collection_exists(collection):
            client.delete_collection(collection)
    except Exception as exc:  # the server's own errors are not one type
        logger.warning(
            "the rebuild is complete, but deleting the Qdrant collection it replaced, "
            "%r, failed (%s: %s); that collection is left on the server",
            collection,
            type(exc).__name__,
            exc,
        )


def indexed_corpus(spec: RunSpec) -> IndexedCorpus:
    """The chunks ``build_index`` indexes for ``spec`` (same load, filters and
    chunker, no embedding), and why each corpus file that is not indexed is
    not: skipped at load, dropped by a filter, or chunked to nothing."""
    docs, skipped = load_corpus(spec.corpus.documents_dir)
    kept, filter_stats = apply_filters(docs, spec.ingest.filters)
    chunks = chunk_documents(kept, spec.managed_chunker)
    absent = {file.source: f"skipped at load: {file.reason}" for file in skipped}
    for stat in filter_stats:
        for dropped in stat.dropped_documents:
            absent[dropped.source] = f"dropped by filter {stat.name!r}"
    chunked = {chunk.source for chunk in chunks}
    for doc in kept:
        if doc.source not in chunked:
            absent[doc.source] = "produced no chunk"
    return IndexedCorpus.of(chunks, absent, documents=(doc.text for doc in kept))


def load_ingest_report(directory: Path) -> IngestReport:
    path = directory / "ingest-report.json"
    if not path.is_file():
        raise FileNotFoundError(f"index at {directory} has no ingestion audit; rebuild it")
    return IngestReport.model_validate_json(path.read_text(encoding="utf-8"))


def _qdrant_collection_pointed_at(out_dir: Path) -> str | None:
    """The Qdrant collection ``out_dir/meta.json`` names now, if any.

    ``None`` when there is no pointer, it names a FAISS index, or it cannot be
    read: a rebuild replaces an unreadable pointer, as it always has, and
    deletes nothing, since what it named is unknown.
    """
    from rag_crucible.index.factory import read_meta

    try:
        previous = read_meta(out_dir)
    except (OSError, ValueError):  # missing, unreadable, or not a meta.json
        return None
    return previous.collection if previous.store == "qdrant" else None


def _collection_name(spec: RunSpec) -> str:
    # Server-side data identity, not packaging: the prefix predates the rename and is
    # kept so a rebuild still finds and replaces collections created before it.
    return f"crucible_{spec.name}_{spec.ingest_fingerprint()[:8]}"


async def load_or_build_index(spec: RunSpec) -> VectorIndex:
    """Load the index at the conventional location for ``spec``; (re)build it
    first when missing or built from a different ingest configuration. The
    worker and API use this; the CLI keeps `rag-crucible ingest` explicit.

    A Qdrant pointer whose collection the server no longer holds as built
    (``IndexPointerError``) is rebuilt too, not served empty.

    Raises ``CorpusChangedError`` when the corpus or QA file no longer holds
    the bytes ``spec`` was pinned to, before reusing or building anything."""
    from rag_crucible.index.factory import IndexPointerError, open_saved_index

    observed = spec.verify_content_digests()
    directory = index_dir_for(spec.name)
    if (directory / "meta.json").is_file() and (directory / "ingest-report.json").is_file():
        try:
            index, meta = open_saved_index(directory)
        except IndexPointerError:
            pass  # rebuilt below
        else:
            if meta.fingerprint == observed.ingest_fingerprint():
                return index
    await build_index(spec, directory)
    index, _ = open_saved_index(directory)
    return index
