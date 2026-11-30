"""Vector-store selection: open a saved index regardless of backend.

A saved index is always a directory with a ``meta.json``; ``meta.store`` says
which backend owns the vectors. FAISS keeps everything on disk; Qdrant keeps
vectors server-side and ``meta.json`` is just the pointer (the collection
name; not the server, which ``QDRANT_URL`` names when the index is opened).
``connect_qdrant`` is the single seam tests monkeypatch to inject an in-memory
client, so the Qdrant build/open/query path is exercised without a server.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from rag_crucible.extras import install_hint
from rag_crucible.index.base import VectorIndex
from rag_crucible.index.faiss_index import FaissIndex, IndexMeta

DEFAULT_QDRANT_URL = "http://localhost:6333"


def qdrant_url(environ: Mapping[str, str] | None = None) -> str:
    """The Qdrant server a ``store: qdrant`` index lives on (``:memory:`` keeps it
    in this process). The data-flow disclosure reads it here too."""
    env = os.environ if environ is None else environ
    return env.get("QDRANT_URL", DEFAULT_QDRANT_URL)


def connect_qdrant(location: str) -> Any:
    """Open a QdrantClient. ``location`` is a URL or ``:memory:``. The one place
    a client is created, so tests can patch it to share an in-memory instance."""
    try:
        from qdrant_client import QdrantClient
    except ImportError as exc:  # pragma: no cover - exercised via the registry path
        raise RuntimeError(
            f"the qdrant store needs the qdrant extra: {install_hint('qdrant')}"
        ) from exc
    if location == ":memory:":
        return QdrantClient(location=":memory:")
    return QdrantClient(url=location)


def read_meta(directory: Path) -> IndexMeta:
    meta_path = directory / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"no index at {directory} (run `rag-crucible ingest` first)")
    return IndexMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))


class IndexPointerError(ValueError):
    """A saved Qdrant index whose ``meta.json`` names a collection the server
    does not hold as it was built: missing, or holding a different number of
    points than ``meta.chunk_count``.

    The collection name is ``crucible_<spec name>_<content fingerprint>``, so
    another index directory over the same spec name and bytes points at the
    same collection, and its rebuild deletes it; so does removing the server's
    volume, and a ``QDRANT_URL`` that names another server does not have it.
    Opened anyway, a missing collection was created empty, and an eval over it
    scored every query as a miss, as measured. ``problem`` says what is wrong
    without the remedy the message ends with.
    """

    def __init__(self, problem: str) -> None:
        self.problem = problem
        super().__init__(f"{problem}; rebuild it: rag-crucible ingest --force")


class QdrantUnreachableError(ConnectionError):
    """The Qdrant server ``QDRANT_URL`` names did not answer while a saved
    index's collection was being checked, so whether it holds that collection
    is not known. Not an ``IndexPointerError``: nothing says the index is
    gone, so it is neither called up to date nor rebuilt."""

    def __init__(self, url: str, source: BaseException) -> None:
        self.url = url
        detail = str(source) or type(source).__name__
        super().__init__(f"cannot reach the Qdrant server at {url} ({detail}); is it running?")


def open_saved_index(directory: Path) -> tuple[VectorIndex, IndexMeta]:
    """Reopen an index saved at ``directory``, choosing the backend from meta.

    A Qdrant pointer is checked against the server first, and raises
    ``IndexPointerError`` unless its collection holds the ``chunk_count``
    points the build wrote, or ``QdrantUnreachableError`` when the server
    does not answer. Opening never creates the collection."""
    meta = read_meta(directory)
    if meta.store == "qdrant":
        from rag_crucible.index.qdrant_index import QdrantIndex

        assert meta.collection is not None
        client = _client_holding_collection(meta, directory)
        return QdrantIndex(client, meta.collection, meta.dim, create=False), meta
    index, _ = FaissIndex.load(directory)
    return index, meta


def require_saved_collection(meta: IndexMeta, directory: Path) -> None:
    """For a Qdrant pointer, raise ``IndexPointerError`` unless the server
    holds the collection ``meta`` names with ``meta.chunk_count`` points, and
    ``QdrantUnreachableError`` when the server does not answer. A FAISS index
    is all on disk, and is not checked here."""
    if meta.store == "qdrant":
        _client_holding_collection(meta, directory)


def _client_holding_collection(meta: IndexMeta, directory: Path) -> Any:
    assert meta.collection is not None
    url = qdrant_url()
    client = connect_qdrant(url)
    where = f"index at {directory} names Qdrant collection {meta.collection!r}"
    with _answering(url):
        exists = client.collection_exists(meta.collection)
    if not exists:
        raise IndexPointerError(f"{where}, which the server at {url} does not have")
    with _answering(url):
        held = int(client.count(collection_name=meta.collection, exact=True).count)
    if held != meta.chunk_count:
        raise IndexPointerError(
            f"{where}, which holds {held} points on the server at {url}; "
            f"the build wrote {meta.chunk_count}"
        )
    return client


@contextmanager
def _answering(url: str) -> Iterator[None]:
    """Raise a request that never got a response from the server at ``url``
    (refused, unresolved, timed out) as ``QdrantUnreachableError``. Any other
    error, such as one the server answered with, passes as it was."""
    import httpx
    from qdrant_client.http.exceptions import ResponseHandlingException

    try:
        yield
    except ResponseHandlingException as exc:  # the client wraps its transport's errors
        if isinstance(exc.source, httpx.TransportError):
            raise QdrantUnreachableError(url, exc.source) from exc
        raise
