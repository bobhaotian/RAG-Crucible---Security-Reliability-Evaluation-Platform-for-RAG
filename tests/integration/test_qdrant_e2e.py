"""End-to-end on the Qdrant store: build → persist pointer → reopen → query →
evaluate, all against one in-memory Qdrant client. Proves a spec with
``store: qdrant`` runs the whole pipeline unchanged, no server needed."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient

import rag_crucible.index.factory as factory
import rag_crucible.ingest.build as build_module
from rag_crucible.index import open_saved_index
from rag_crucible.index.factory import read_meta
from rag_crucible.index.qdrant_index import QdrantIndex
from rag_crucible.ingest import build_index, load_or_build_index
from rag_crucible.pipeline import build_pipeline

from ..conftest import make_fake_spec


@pytest.fixture
def shared_qdrant(monkeypatch: pytest.MonkeyPatch) -> QdrantClient:
    """One in-memory client shared by build and reopen (the real flow uses two
    connections to the same server; in-memory state is per-client, so tests
    pin a single instance)."""
    client = QdrantClient(location=":memory:")
    monkeypatch.setattr(factory, "connect_qdrant", lambda _location: client)
    return client


def _qdrant_spec(tiny_corpus: Path):  # type: ignore[no-untyped-def]
    base = make_fake_spec(tiny_corpus, name="qdrant-e2e")
    return base.model_copy(update={"index": base.index.model_copy(update={"store": "qdrant"})})


async def test_build_persists_pointer_and_reopens(
    shared_qdrant: QdrantClient, tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    spec = _qdrant_spec(tiny_corpus)

    report = await build_index(spec, tmp_path / "idx")
    assert report.chunks >= 3
    # only the pointer is on disk; vectors live in the (in-memory) server
    meta_text = (tmp_path / "idx" / "meta.json").read_text()
    assert '"store": "qdrant"' in meta_text
    assert not (tmp_path / "idx" / "index.faiss").exists()

    index, meta = open_saved_index(tmp_path / "idx")
    assert meta.store == "qdrant" and meta.collection is not None
    assert await index.count() == report.chunks


async def test_pipeline_and_eval_run_on_qdrant(
    shared_qdrant: QdrantClient, tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    spec = _qdrant_spec(tiny_corpus)

    index = await load_or_build_index(spec)  # builds, then the pipeline queries it
    pipeline = build_pipeline(spec, index)
    answer = await pipeline.answer("What is the battery life of the Widget X1?")
    assert "72 hours" in answer.text
    assert answer.citations  # the Chunk payload round-tripped through Qdrant


def _collections(client: QdrantClient) -> list[str]:
    return sorted(c.name for c in client.get_collections().collections)


async def test_a_rebuild_under_a_new_fingerprint_deletes_the_collection_it_replaces(
    shared_qdrant: QdrantClient, tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The collection name embeds the ingest fingerprint, so one changed corpus
    byte builds under a new name. The old one was left on the server, never
    pointed at again. Only the collection the replaced pointer named goes: a
    collection this directory never pointed at is left alone."""
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    spec = _qdrant_spec(tiny_corpus)
    out = tmp_path / "idx"
    # Another index on the same server, under the same prefix, that this
    # directory's pointer never named.
    QdrantIndex(shared_qdrant, "crucible_someone-else_0123abcd", 64)

    await build_index(spec, out)
    first = read_meta(out).collection
    assert first is not None and first in _collections(shared_qdrant)

    doc = tiny_corpus / "handbook" / "returns.txt"
    doc.write_text(doc.read_text(encoding="utf-8") + "!", encoding="utf-8")
    await build_index(_qdrant_spec(tiny_corpus), out)
    second = read_meta(out).collection

    assert second is not None and second != first
    assert _collections(shared_qdrant) == sorted([second, "crucible_someone-else_0123abcd"])
    index, _ = open_saved_index(out)
    assert await index.count() == read_meta(out).chunk_count


@pytest.mark.parametrize("failing", ["embedder", "upsert"])
async def test_a_rebuild_that_fails_keeps_the_collection_the_pointer_names(
    shared_qdrant: QdrantClient,
    tiny_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing: str,
) -> None:
    """The old collection goes only after the new one is built and the pointer
    names it. A rebuild that fails part way, before touching the server (the
    embedder) or while filling the new collection (the upsert), leaves the old
    pointer, and the collection it names, as they were."""
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    out = tmp_path / "idx"
    report = await build_index(_qdrant_spec(tiny_corpus), out)
    before = read_meta(out)

    doc = tiny_corpus / "handbook" / "returns.txt"
    doc.write_text(doc.read_text(encoding="utf-8") + "!", encoding="utf-8")

    class _EmbedderDown:
        async def embed(self, texts: object, *, input_type: object) -> object:
            raise RuntimeError("rebuild failed")

    async def _upsert_down(self: QdrantIndex, items: object) -> None:
        raise RuntimeError("rebuild failed")

    if failing == "embedder":
        monkeypatch.setattr(build_module, "build_embedder", lambda _ref: _EmbedderDown())
    else:
        monkeypatch.setattr(QdrantIndex, "add", _upsert_down)
    with pytest.raises(RuntimeError, match="rebuild failed"):
        await build_index(_qdrant_spec(tiny_corpus), out)

    assert read_meta(out) == before
    assert before.collection in _collections(shared_qdrant)
    index, _ = open_saved_index(out)
    assert await index.count() == report.chunks
    hits = await index.search([1.0] * 64, 1)
    assert len(hits) == 1
