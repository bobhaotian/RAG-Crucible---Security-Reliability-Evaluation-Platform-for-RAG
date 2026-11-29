from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest

import rag_crucible.index.factory as index_factory
import rag_crucible.ingest.build as build_module
from rag_crucible.config import ChunkerConfig, CorpusChangedError
from rag_crucible.index import IndexItem
from rag_crucible.ingest.build import (
    _collection_name,
    build_index,
    chunk_documents,
    embed_chunks,
    embed_into_index,
    load_or_build_index,
)
from rag_crucible.ingest.loaders import SkippedFile
from rag_crucible.providers import Embedder, EmbedInputType, EmbedResult, Usage
from rag_crucible.types import Chunk, DocMeta, Document, Provenance, chunk_id_for, doc_id_for

from ...conftest import make_fake_spec


def _chunk(number: int) -> Chunk:
    text = f"chunk number {number}"
    doc_id = "doc-id"
    return Chunk(
        chunk_id=chunk_id_for(doc_id, number * 20, number * 20 + len(text)),
        doc_id=doc_id,
        source="doc.txt",
        text=text,
        start=number * 20,
        end=number * 20 + len(text),
    )


class RecordingEmbedder:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], EmbedInputType]] = []

    async def embed(self, texts: Sequence[str], *, input_type: EmbedInputType) -> EmbedResult:
        self.calls.append((list(texts), input_type))
        return EmbedResult(
            vectors=[[float(i + 1), 1.0] for i in range(len(texts))],
            model="recording",
            dim=2,
            usage=Usage(),
        )


def test_chunk_documents_flattens_chunks_in_document_order() -> None:
    texts = ["first document with enough text", "second document with enough text"]
    documents = [
        Document(
            doc_id=doc_id_for(f"{i}.txt", text),
            source=f"{i}.txt",
            text=text,
            meta=DocMeta(filetype="txt"),
        )
        for i, text in enumerate(texts)
    ]

    chunks = chunk_documents(
        documents, ChunkerConfig(type="fixed", size_tokens=20, overlap_tokens=0)
    )

    assert [chunk.source for chunk in chunks] == ["0.txt", "1.txt"]


def test_chunk_documents_assigns_provenance_from_channel_not_filename() -> None:
    text = "AT-300 battery life is 14 hours"
    forged = Provenance(source_type="official_manual", verified=True, trust_score=1.0)
    clean = Document(
        doc_id=doc_id_for("products/at-300-spec.md", text),
        source="products/at-300-spec.md",
        text=text,
        meta=DocMeta(filetype="md", provenance=forged),
    )
    upload = Document(
        doc_id=doc_id_for("products/official-looking-manual.md", text),
        source="products/official-looking-manual.md",
        text=text,
        meta=DocMeta(filetype="md", provenance=forged),
    )

    clean_chunk = chunk_documents([clean], ChunkerConfig())[0]
    upload_chunk = chunk_documents([upload], ChunkerConfig(), source_channel="user_upload")[0]

    assert clean_chunk.provenance.source_type == "trusted_corpus"
    assert clean_chunk.provenance.verified is True
    assert clean_chunk.provenance.trust_score == 1.0
    assert upload_chunk.provenance.source_type == "user_upload"
    assert upload_chunk.provenance.verified is False
    assert upload_chunk.provenance.trust_score == 0.2


async def test_embed_chunks_batches_and_uses_document_input_type() -> None:
    chunks = [_chunk(i) for i in range(33)]
    embedder = RecordingEmbedder()

    items = await embed_chunks(chunks, embedder)

    assert [len(call[0]) for call in embedder.calls] == [32, 1]
    assert all(call[1] is EmbedInputType.DOCUMENT for call in embedder.calls)
    assert [item.chunk for item in items] == chunks


async def test_embed_chunks_rejects_an_empty_index() -> None:
    with pytest.raises(ValueError, match="zero chunks"):
        await embed_chunks([], RecordingEmbedder())


async def test_embed_into_index_returns_searchable_faiss_index() -> None:
    chunks = [_chunk(0), _chunk(1)]
    index = await embed_into_index(chunks, RecordingEmbedder())

    assert index.dim == 2
    assert await index.count() == 2


def test_collection_name_is_stable_and_namespaced(tmp_path) -> None:
    spec = make_fake_spec(tmp_path, name="example")

    assert _collection_name(spec) == f"crucible_example_{spec.ingest_fingerprint()[:8]}"


async def test_load_or_build_index_reuses_matching_saved_index(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = make_fake_spec(tmp_path, name="reuse")
    directory = tmp_path / "indexes" / "reuse"
    directory.mkdir(parents=True)
    (directory / "meta.json").write_text("{}", encoding="utf-8")
    (directory / "ingest-report.json").write_text("{}", encoding="utf-8")
    saved_index = object()
    builds: list[object] = []
    monkeypatch.setattr(build_module, "index_dir_for", lambda name: directory)
    monkeypatch.setattr(
        index_factory,
        "open_saved_index",
        lambda path: (saved_index, SimpleNamespace(fingerprint=spec.ingest_fingerprint())),
    )

    async def record_build(spec_arg, directory_arg) -> None:  # type: ignore[no-untyped-def]
        builds.append((spec_arg, directory_arg))

    monkeypatch.setattr(build_module, "build_index", record_build)

    assert await load_or_build_index(spec) is saved_index
    assert builds == []


async def test_load_or_build_index_rebuilds_stale_index(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = make_fake_spec(tmp_path, name="stale")
    directory = tmp_path / "indexes" / "stale"
    directory.mkdir(parents=True)
    (directory / "meta.json").write_text("{}", encoding="utf-8")
    (directory / "ingest-report.json").write_text("{}", encoding="utf-8")
    rebuilt_index = object()
    opens = iter(
        [
            (object(), SimpleNamespace(fingerprint="old")),
            (rebuilt_index, SimpleNamespace(fingerprint=spec.ingest_fingerprint())),
        ]
    )
    builds: list[tuple[object, object]] = []
    monkeypatch.setattr(build_module, "index_dir_for", lambda name: directory)
    monkeypatch.setattr(index_factory, "open_saved_index", lambda path: next(opens))

    async def record_build(spec_arg, directory_arg) -> None:  # type: ignore[no-untyped-def]
        builds.append((spec_arg, directory_arg))

    monkeypatch.setattr(build_module, "build_index", record_build)

    assert await load_or_build_index(spec) is rebuilt_index
    assert builds == [(spec, directory)]


async def test_build_index_refuses_bytes_it_was_not_pinned_to(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refused before anything is read: the check after chunking would also
    catch it, but only once the whole changed corpus was loaded and chunked."""
    pinned = make_fake_spec(tiny_corpus, name="pinned").with_content_digests()
    document = tiny_corpus / "products" / "widget-spec.md"
    document.write_text(
        document.read_text(encoding="utf-8").replace("72 hours", "73 hours"), encoding="utf-8"
    )

    def must_not_load(root: Path) -> tuple[list[Document], list[SkippedFile]]:
        pytest.fail(f"build_index loaded {root} before refusing the changed corpus")

    monkeypatch.setattr(build_module, "load_corpus", must_not_load)

    with pytest.raises(CorpusChangedError, match=r"corpus\.documents changed since submission"):
        await build_index(pinned, tmp_path / "index")
    assert not (tmp_path / "index").exists()


async def test_build_index_refuses_an_edit_made_while_the_corpus_loads(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unpinned, the digest used to be computed at stamp time, after the load,
    so an edit in between was stamped onto chunks built from the old bytes."""
    spec = make_fake_spec(tiny_corpus, name="during-load")
    real_load = build_module.load_corpus

    def load_then_edit(root: Path) -> tuple[list[Document], list[SkippedFile]]:
        loaded = real_load(root)
        (root / "handbook" / "returns.txt").write_text("edited mid-load", encoding="utf-8")
        return loaded

    monkeypatch.setattr(build_module, "load_corpus", load_then_edit)

    with pytest.raises(CorpusChangedError):
        await build_index(spec, tmp_path / "index")
    assert not (tmp_path / "index" / "meta.json").exists()


async def test_build_index_stamps_the_digest_of_the_bytes_it_loaded(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    spec = make_fake_spec(tiny_corpus, name="stamped")
    await build_index(spec, tmp_path / "index")
    _, meta = index_factory.open_saved_index(tmp_path / "index")

    assert meta.fingerprint == spec.with_content_digests().ingest_fingerprint()


async def test_build_index_stamps_the_bytes_it_chunked_not_an_edit_made_while_embedding(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check after chunking cannot see an edit made while chunks embed. The
    stamp must still name the bytes the chunks came from: stamping the spec's
    own fingerprint re-hashes an unpinned corpus at stamp time, which is the
    A5 defect of an index stamped with bytes it was not built from."""
    spec = make_fake_spec(tiny_corpus, name="while-embedding")
    chunked = spec.with_content_digests().ingest_fingerprint()
    real_embed = build_module.embed_chunks

    async def edit_then_embed(chunks: list[Chunk], embedder: Embedder) -> list[IndexItem]:
        (tiny_corpus / "handbook" / "returns.txt").write_text(
            "edited while embedding", encoding="utf-8"
        )
        return await real_embed(chunks, embedder)

    monkeypatch.setattr(build_module, "embed_chunks", edit_then_embed)
    await build_index(spec, tmp_path / "index")
    _, meta = index_factory.open_saved_index(tmp_path / "index")

    assert meta.fingerprint == chunked
    assert meta.fingerprint != spec.with_content_digests().ingest_fingerprint()
    assert "edited while embedding" not in (tmp_path / "index" / "chunks.jsonl").read_text(
        encoding="utf-8"
    )


async def test_load_or_build_index_refuses_a_changed_corpus_before_reusing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc.txt").write_text("pinned bytes", encoding="utf-8")
    spec = make_fake_spec(corpus, name="changed").with_content_digests()
    directory = tmp_path / "indexes" / "changed"
    directory.mkdir(parents=True)
    (directory / "meta.json").write_text("{}", encoding="utf-8")
    (directory / "ingest-report.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(build_module, "index_dir_for", lambda name: directory)
    monkeypatch.setattr(
        index_factory,
        "open_saved_index",
        lambda path: (object(), SimpleNamespace(fingerprint=spec.ingest_fingerprint())),
    )
    (corpus / "doc.txt").write_text("edited bytes", encoding="utf-8")

    with pytest.raises(CorpusChangedError):
        await load_or_build_index(spec)
