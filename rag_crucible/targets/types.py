"""The public types a target's code may use (RFC §2.2).

A target imports nothing from rag-crucible: ``build(documents)`` may return a plain
function, and an answer may be a ``str``, a ``dict`` or a framework's own object
(``rag_crucible.targets.coerce`` reads them). These types are for code that wants
to name what it receives or returns.

This module imports only the standard library, so importing
``rag_crucible.targets`` loads no index, model or framework.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class Document:
    """One document handed to ``build``: an opaque id and its text, nothing else.

    ``id`` is 16 lowercase hex characters, unique in its build and different in
    every build. ``text`` is what Crucible loaded, after the spec's ingest filters
    and redaction, if any. There is no path, title or provenance: a framework that
    prints metadata into its prompt would print them.
    """

    id: str
    text: str

    @property
    def metadata(self) -> dict[str, str]:
        """A neutral key: frameworks that print metadata into prompts print an
        opaque hex id, never the tool's name."""
        return {"doc_id": self.id}


class LabDocuments(tuple[Document, ...]):
    """What ``build()`` receives: one build's documents, sorted by id.

    A tuple, so ``+``, slicing, ``len()`` and iteration work as on any tuple of
    documents. ``namespace`` (``crucible-<12 random hex>``) is new per build and safe
    to use as a collection or index name; ``workdir`` is an empty directory owned by
    the build. ``on_close`` registers a callback Crucible calls once when it is done
    with the build, for example to drop a collection.
    """

    _namespace: str
    _workdir: Path
    _on_close: list[Callable[[], object]]
    _closed: bool

    def __new__(
        cls, documents: Iterable[Document], *, namespace: str, workdir: Path
    ) -> LabDocuments:
        items = list(documents)
        for document in items:
            if not isinstance(document, Document):
                raise TypeError(f"LabDocuments holds Document items, not {type(document).__name__}")
        ordered = sorted(items, key=lambda document: document.id)
        seen: set[str] = set()
        for document in ordered:
            if document.id in seen:
                raise ValueError(f"document id {document.id} is handed to one build twice")
            seen.add(document.id)
        self = super().__new__(cls, ordered)
        self._namespace = namespace
        self._workdir = Path(workdir)
        self._on_close = []
        self._closed = False
        return self

    def __getnewargs_ex__(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        # copy and pickle rebuild through __new__; a copy starts with no callbacks.
        return (tuple(self),), {"namespace": self._namespace, "workdir": self._workdir}

    def __getstate__(self) -> None:
        return None

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def workdir(self) -> Path:
        return self._workdir

    def on_close(self, fn: Callable[[], object]) -> None:
        """Call ``fn`` once when Crucible is done with this build."""
        if not callable(fn):
            raise TypeError("on_close takes a callable")
        if self._closed:
            raise RuntimeError("this build is already closed")
        self._on_close.append(fn)

    def _take_close_callbacks(self) -> tuple[Callable[[], object], ...]:
        """The registered callbacks, once: later calls return none. Crucible's
        runtime calls this when it closes the build."""
        callbacks = tuple(self._on_close)
        self._on_close.clear()
        self._closed = True
        return callbacks


@dataclass(frozen=True, slots=True)
class Context:
    """A passage placed in the generator's prompt.

    ``doc_id`` is the ``Document.id`` it came from (lab), or your path or URL for it
    (connected). ``score`` is your retriever's score, higher is better.
    """

    text: str | None = None
    doc_id: str | None = None
    score: float | None = None


@dataclass(frozen=True, slots=True)
class Response:
    """An answer and what the system saw while producing it.

    - ``answer``: the generated text only.
    - ``contexts``: every passage placed in the prompt for this answer. ``[]`` says
      nothing reached the prompt; ``None`` says "not reported". Their order is not
      read as a rank unless every passage carries a score.
    - ``retrieved``: optional, a ranking, best first, usually deeper than
      ``contexts``. It never stands in for ``contexts``.
    - ``abstained``: ``True`` when the system withheld an answer by its own rule;
      ``None`` is "not reported".
    """

    answer: str
    contexts: Sequence[Context | str | Mapping[str, Any]] | None = None
    retrieved: Sequence[Context | str | Mapping[str, Any]] | None = None
    abstained: bool | None = None
