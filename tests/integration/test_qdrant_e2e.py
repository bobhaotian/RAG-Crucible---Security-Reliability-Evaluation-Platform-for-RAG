"""End-to-end on the Qdrant store: build → persist pointer → reopen → query →
evaluate, all against one in-memory Qdrant client. Proves a spec with
``store: qdrant`` runs the whole pipeline unchanged, no server needed."""

from __future__ import annotations

import logging
import os
import socket
from pathlib import Path

import httpx
import pytest
import yaml
from typer.testing import CliRunner

pytest.importorskip("qdrant_client")

from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException

import rag_crucible.index.factory as factory
import rag_crucible.ingest.build as build_module
from rag_crucible.cli import app
from rag_crucible.config import load_spec
from rag_crucible.dataflow import NONE_LINE, Command, describe_flows, render_disclosure
from rag_crucible.eval.types import EvalRunResult
from rag_crucible.index import IndexPointerError, QdrantUnreachableError, open_saved_index
from rag_crucible.index.factory import read_meta
from rag_crucible.index.qdrant_index import QdrantIndex
from rag_crucible.ingest import build_index, load_ingest_report, load_or_build_index
from rag_crucible.paths import index_dir_for
from rag_crucible.pipeline import build_pipeline
from rag_crucible.providers.fake import fake_note, spec_stand_ins

from ..conftest import TINY_DOCS, make_fake_spec
from .test_eval_e2e import _eval_spec

runner = CliRunner()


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


def _checkout(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout of its own: a copy of the tiny corpus and its own artifacts
    directory, so ``index_dir_for`` gives it its own pointer."""
    for relpath, text in TINY_DOCS.items():
        path = root / "corpus" / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _checkout_env(root, monkeypatch)
    return root / "corpus"


async def _two_checkouts_then_a_rebuilds(
    shared: QdrantClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, str]:
    """Checkouts A and B build the same spec name over the same bytes, so both
    pointers name one collection; then A changes a byte and rebuilds, which
    deletes the collection its replaced pointer named. Leaves B's environment
    set and returns B's corpus, B's index directory and the collection B names."""
    corpus_a = _checkout(tmp_path / "a", monkeypatch)
    await load_or_build_index(_qdrant_spec(corpus_a))
    corpus_b = _checkout(tmp_path / "b", monkeypatch)
    await load_or_build_index(_qdrant_spec(corpus_b))
    dir_b = index_dir_for("qdrant-e2e")
    shared_name = read_meta(dir_b).collection
    assert shared_name is not None
    assert read_meta(tmp_path / "a" / "artifacts" / "indexes" / "qdrant-e2e").collection == (
        shared_name
    )

    doc = corpus_a / "handbook" / "returns.txt"
    doc.write_text(doc.read_text(encoding="utf-8") + "!", encoding="utf-8")
    _checkout_env(tmp_path / "a", monkeypatch)
    await load_or_build_index(_qdrant_spec(corpus_a))
    assert shared_name not in _collections(shared)  # the stated limit: A deleted it
    _checkout_env(tmp_path / "b", monkeypatch)
    return corpus_b, dir_b, shared_name


def _checkout_env(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(root / "artifacts"))


async def test_a_pointer_whose_collection_another_rebuild_deleted_is_refused_not_served_empty(
    shared_qdrant: QdrantClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B's pointer still names the collection A's rebuild deleted. Opening it
    created that collection again, empty, and an eval over it scored every
    query a miss, as measured. It is refused instead, and nothing is created."""
    _, dir_b, shared_name = await _two_checkouts_then_a_rebuilds(
        shared_qdrant, tmp_path, monkeypatch
    )

    with pytest.raises(IndexPointerError) as refused:
        open_saved_index(dir_b)

    assert str(refused.value) == (
        f"index at {dir_b} names Qdrant collection {shared_name!r}, which the server at "
        f"{factory.qdrant_url()} does not have; rebuild it: rag-crucible ingest --force"
    )
    assert shared_name not in _collections(shared_qdrant)


async def test_the_worker_path_rebuilds_a_pointer_whose_collection_is_gone(
    shared_qdrant: QdrantClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``load_or_build_index`` (the worker and the API) reused B's pointer,
    since B's bytes match it, and answered from 0 chunks: "I don't know."
    It rebuilds B's collection instead, and answers from it."""
    corpus_b, dir_b, shared_name = await _two_checkouts_then_a_rebuilds(
        shared_qdrant, tmp_path, monkeypatch
    )

    index = await load_or_build_index(_qdrant_spec(corpus_b))

    meta = read_meta(dir_b)
    assert meta.collection == shared_name
    assert await index.count() == meta.chunk_count > 0
    answer = await build_pipeline(_qdrant_spec(corpus_b), index).answer(
        "What is the battery life of the Widget X1?"
    )
    assert "72 hours" in answer.text and answer.citations


async def test_a_collection_holding_another_count_than_the_build_wrote_is_refused(
    shared_qdrant: QdrantClient, tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A collection of the pointer's name that holds other points than the
    build wrote (here none: what opening a missing one used to create) is not
    the index the pointer describes."""
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    out = tmp_path / "idx"
    report = await build_index(_qdrant_spec(tiny_corpus), out)
    name = read_meta(out).collection
    assert name is not None
    shared_qdrant.delete_collection(name)
    QdrantIndex(shared_qdrant, name, 64)  # the same name, empty

    with pytest.raises(IndexPointerError, match=r"holds 0 points .*; the build wrote \d+"):
        open_saved_index(out)
    assert report.chunks == read_meta(out).chunk_count


def test_eval_refuses_and_ingest_rebuilds_after_the_server_lost_the_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The compose note's case: the qdrant-data volume is removed, so the
    server holds nothing. `eval` opened the pointer, created the collection
    empty, and wrote recall@5 0.0 as measured; `ingest` without --force said
    the index was up to date. Now `eval` refuses, writing nothing, and
    `ingest` rebuilds, after which `eval` reads what it read before."""
    server = {"client": QdrantClient(location=":memory:")}
    monkeypatch.setattr(factory, "connect_qdrant", lambda _location: server["client"])
    monkeypatch.chdir(tmp_path)
    corpus = _checkout(tmp_path / "checkout", monkeypatch)
    base = _eval_spec(corpus, tmp_path, name="qdrant-cli")
    spec = base.model_copy(update={"index": base.index.model_copy(update={"store": "qdrant"})})
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")

    assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    first = runner.invoke(app, ["eval", str(spec_path), "--out", str(tmp_path / "first")])
    assert first.exit_code == 0, first.output
    recall = _recall_at_5(tmp_path / "first")
    assert recall is not None and recall > 0

    server["client"] = QdrantClient(location=":memory:")  # the volume removed
    refused = runner.invoke(app, ["eval", str(spec_path), "--out", str(tmp_path / "gone")])
    assert refused.exit_code == 2
    assert "rebuild it: rag-crucible ingest --force" in refused.output
    assert not (tmp_path / "gone").exists()
    assert _collections(server["client"]) == []

    rebuilt = runner.invoke(app, ["ingest", str(spec_path)])
    assert rebuilt.exit_code == 0, rebuilt.output
    assert "up to date" not in rebuilt.output
    assert "which the server at" in rebuilt.output and "rebuilding" in rebuilt.output
    again = runner.invoke(app, ["eval", str(spec_path), "--out", str(tmp_path / "again")])
    assert again.exit_code == 0, again.output
    assert _recall_at_5(tmp_path / "again") == recall


def _recall_at_5(out: Path) -> float | None:
    result = EvalRunResult.model_validate_json((out / "results.json").read_text(encoding="utf-8"))
    return result.metric("retrieval", "recall@5", "rerank=on")


async def test_a_rebuild_whose_delete_of_the_old_collection_fails_is_still_recorded(
    shared_qdrant: QdrantClient,
    tiny_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The delete ran after meta.json named the new collection and before
    ingest-report.json was rewritten, and its error escaped: the build raised,
    leaving the new pointer beside the old build's audit, which the next eval
    recorded. It now runs last, and a failure is logged and leaves the old
    collection, as every rebuild did before."""
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    out = tmp_path / "idx"
    first = await build_index(_qdrant_spec(tiny_corpus), out)
    old = read_meta(out).collection
    (tiny_corpus / "handbook" / "warranty.txt").write_text(
        "Warranty\n\nEvery product carries a two-year warranty against defects.\n",
        encoding="utf-8",
    )
    real_delete = shared_qdrant.delete_collection

    def delete_collection(collection_name: str, **kwargs: object) -> bool:
        if collection_name == old:
            raise ConnectionError(f"timed out deleting {collection_name}")
        return bool(real_delete(collection_name, **kwargs))

    monkeypatch.setattr(shared_qdrant, "delete_collection", delete_collection)

    with caplog.at_level(logging.WARNING, logger="rag_crucible.ingest.build"):
        report = await build_index(_qdrant_spec(tiny_corpus), out)

    meta = read_meta(out)
    assert meta.collection != old and meta.chunk_count == report.chunks
    assert report.docs_loaded == first.docs_loaded + 1
    assert load_ingest_report(out) == report
    assert old in _collections(shared_qdrant)
    assert f"deleting the Qdrant collection it replaced, {old!r}, failed" in caplog.text
    assert "ConnectionError: timed out deleting" in caplog.text
    index, _ = open_saved_index(out)
    assert await index.count() == report.chunks


async def test_a_rebuild_over_unchanged_content_keeps_the_collection_it_names(
    shared_qdrant: QdrantClient, tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What `ingest --force` does: the same bytes build under the same name,
    so the replaced pointer names the collection just filled, which must not
    be deleted as the one replaced."""
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    out = tmp_path / "idx"
    await build_index(_qdrant_spec(tiny_corpus), out)
    first = read_meta(out).collection

    report = await build_index(_qdrant_spec(tiny_corpus), out)

    meta = read_meta(out)
    assert meta.collection == first is not None
    assert _collections(shared_qdrant) == [first]
    assert shared_qdrant.count(collection_name=first).count == meta.chunk_count == report.chunks


async def test_a_rebuild_over_an_unreadable_pointer_builds_and_deletes_nothing(
    shared_qdrant: QdrantClient, tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A meta.json that is not a pointer names no collection to delete: the
    rebuild replaces it, as it always has, and leaves every collection on the
    server, including the one the lost pointer named."""
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    QdrantIndex(shared_qdrant, "crucible_someone-else_0123abcd", 64)
    out = tmp_path / "idx"
    await build_index(_qdrant_spec(tiny_corpus), out)
    first = read_meta(out).collection
    assert first is not None
    doc = tiny_corpus / "handbook" / "returns.txt"
    doc.write_text(doc.read_text(encoding="utf-8") + "!", encoding="utf-8")
    (out / "meta.json").write_text("{not json", encoding="utf-8")

    report = await build_index(_qdrant_spec(tiny_corpus), out)

    second = read_meta(out).collection
    assert second is not None and second != first
    assert _collections(shared_qdrant) == sorted([first, second, "crucible_someone-else_0123abcd"])
    index, _ = open_saved_index(out)
    assert await index.count() == report.chunks


def _refused(*_args: object, **_kwargs: object) -> object:
    """A request the server never answers, wrapped as the client wraps it."""
    raise ResponseHandlingException(httpx.ConnectError("[Errno 61] Connection refused"))


def _qdrant_cli_spec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    corpus = _checkout(tmp_path / "checkout", monkeypatch)
    base = _eval_spec(corpus, tmp_path, name="qdrant-down")
    spec = base.model_copy(update={"index": base.index.model_copy(update={"store": "qdrant"})})
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    return spec_path


def _default_qdrant_url_and_no_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """QDRANT_URL at its default (loopback) and no proxy variable, so the
    outbound disclosure lists the server and does not ask."""
    monkeypatch.delenv("QDRANT_URL", raising=False)
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)


@pytest.mark.parametrize("request_name", ["collection_exists", "count"])
def test_ingest_eval_and_query_say_once_that_the_server_does_not_answer(
    request_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`ingest` without --force read only meta.json and called the index up
    to date; checking the server, it ended in the client's traceback, exit 1,
    when the server did not answer, as `eval` and `query` already did. Each
    now prints one error line and exits 2, and the index is neither called up
    to date nor rebuilt, since nothing says whether the server holds it. The
    error follows the command's outbound disclosure, which comes before any
    request to the server, ingest's check of the collection included."""
    _default_qdrant_url_and_no_proxy(monkeypatch)
    server = QdrantClient(location=":memory:")
    monkeypatch.setattr(factory, "connect_qdrant", lambda _location: server)
    monkeypatch.chdir(tmp_path)
    spec_path = _qdrant_cli_spec(tmp_path, monkeypatch)
    assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    meta_before = (index_dir_for("qdrant-down") / "meta.json").read_text(encoding="utf-8")
    monkeypatch.setattr(server, request_name, _refused)

    error = (
        f"error: cannot reach the Qdrant server at {factory.qdrant_url()} "
        "([Errno 61] Connection refused); is it running?"
    )
    spec = load_spec(spec_path)
    commands: tuple[tuple[Command, list[str]], ...] = (
        ("ingest", ["ingest", str(spec_path)]),
        ("eval", ["eval", str(spec_path), "--out", str(tmp_path / "out")]),
        ("query", ["query", str(spec_path), "What is the battery life of the Widget X1?"]),
    )
    for command, args in commands:
        result = runner.invoke(app, args)
        assert result.exit_code == 2, (command, result.output)
        assert isinstance(result.exception, SystemExit), (command, result.exception)
        disclosure = render_disclosure(describe_flows(spec, command))
        assert f"  vector store: qdrant -> {factory.qdrant_url()} (loopback)" in disclosure
        assert result.stdout == "", command
        # eval says what the fake provider is under its disclosure; ingest and query do not.
        fake = [fake_note(spec_stand_ins(spec))] if command == "eval" else []
        assert result.stderr.strip().splitlines() == [*disclosure, *fake, error], command
    assert not (tmp_path / "out").exists()
    assert (index_dir_for("qdrant-down") / "meta.json").read_text(encoding="utf-8") == meta_before


def test_ingest_asks_before_it_checks_a_saved_index_on_a_remote_qdrant_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ingest's freshness check asks the server for the saved collection, which
    is a request to it. A Qdrant spec's disclosure therefore comes before the
    check, and at a remote server without --yes, ingest exits 2 with no client
    built, as it does before a build; with --yes the check runs and the index
    is up to date."""
    _default_qdrant_url_and_no_proxy(monkeypatch)
    memory = QdrantClient(location=":memory:")
    remote: list[str] = []

    def connect(location: str) -> QdrantClient:
        if location != ":memory:":
            remote.append(location)
        return memory  # the server holds what the in-process build wrote

    monkeypatch.setattr(factory, "connect_qdrant", connect)
    monkeypatch.chdir(tmp_path)
    spec_path = _qdrant_cli_spec(tmp_path, monkeypatch)
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    built = runner.invoke(app, ["ingest", str(spec_path)])
    assert built.exit_code == 0, built.output
    assert built.stderr.splitlines()[0] == NONE_LINE

    server = "https://qdrant.example.com:6333"
    monkeypatch.setenv("QDRANT_URL", server)
    refused = runner.invoke(app, ["ingest", str(spec_path)])
    assert refused.exit_code == 2, refused.output
    assert f"vector store: qdrant -> {server} (remote)" in refused.stderr
    assert "Nothing was sent." in refused.stderr
    assert refused.stdout == ""
    assert remote == []

    accepted = runner.invoke(app, ["ingest", str(spec_path), "--yes"])
    assert accepted.exit_code == 0, accepted.output
    assert f"vector store: qdrant -> {server} (remote)" in accepted.stderr
    assert "is up to date" in accepted.stdout
    assert remote == [server]  # the check, once acknowledged


def test_ingest_against_a_port_nothing_listens_on_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real client and transport, with QDRANT_URL at a closed local port:
    the error the test above stands in for. Built as ``connect_qdrant``
    builds it, but without the client's version check, a thread that warns
    whenever it gets to it. The error follows ingest's outbound disclosure."""
    _default_qdrant_url_and_no_proxy(monkeypatch)
    with monkeypatch.context() as seam:
        server = QdrantClient(location=":memory:")
        seam.setattr(factory, "connect_qdrant", lambda _location: server)
        spec_path = _qdrant_cli_spec(tmp_path, monkeypatch)
        assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setenv("QDRANT_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setattr(
        factory, "connect_qdrant", lambda url: QdrantClient(url=url, check_compatibility=False)
    )

    result = runner.invoke(app, ["ingest", str(spec_path)])

    assert result.exit_code == 2, result.output
    assert isinstance(result.exception, SystemExit), result.exception
    assert result.stdout == ""
    *disclosure, line = result.stderr.strip().splitlines()
    assert disclosure == render_disclosure(describe_flows(load_spec(spec_path), "ingest"))
    assert line.startswith(f"error: cannot reach the Qdrant server at http://127.0.0.1:{port} (")
    assert line.endswith("); is it running?")


async def test_the_worker_path_does_not_rebuild_when_the_server_does_not_answer(
    shared_qdrant: QdrantClient, tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unlike a missing collection, a server that does not answer is not a
    reason to rebuild: ``load_or_build_index`` raises, leaving the pointer."""
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    spec = _qdrant_spec(tiny_corpus)
    await load_or_build_index(spec)
    meta_before = (index_dir_for(spec.name) / "meta.json").read_text(encoding="utf-8")
    monkeypatch.setattr(shared_qdrant, "collection_exists", _refused)

    with pytest.raises(QdrantUnreachableError, match="Connection refused"):
        await load_or_build_index(spec)
    assert (index_dir_for(spec.name) / "meta.json").read_text(encoding="utf-8") == meta_before


async def test_an_error_the_server_answered_with_is_not_called_unreachable(
    shared_qdrant: QdrantClient, tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client wraps a reply it cannot parse in the same exception type as
    a refused connection; only the transport's errors mean no answer."""
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    out = tmp_path / "idx"
    await build_index(_qdrant_spec(tiny_corpus), out)
    unparsed = ResponseHandlingException(ValueError("not a collection description"))

    def answered_badly(*_args: object, **_kwargs: object) -> object:
        raise unparsed

    monkeypatch.setattr(shared_qdrant, "collection_exists", answered_badly)
    with pytest.raises(ResponseHandlingException) as raised:
        open_saved_index(out)
    assert raised.value is unparsed
