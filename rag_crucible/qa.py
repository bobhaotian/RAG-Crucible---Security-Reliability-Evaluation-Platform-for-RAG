"""Labeled QA datasets and gold-relevance judgments.

Two gold-label kinds, one schema (``qa.jsonl``, one object per line):

- fact-substring (the seeded corpus): ``gold_fact`` is a sentence appearing
  verbatim in one document; a chunk is relevant iff it contains the fact.
  This makes labels independent of the chunking configuration.
- document ids (BEIR-style qrels, e.g. SciFact): ``gold_docs`` lists corpus
  sources; a chunk is relevant iff it comes from one of them.

A label that no indexed chunk satisfies (a path one directory too deep, a fact
with a typo, a document an ingest filter dropped) would score as a miss the
retriever never made. ``unresolved_reason`` finds those against what the index
holds (``IndexedCorpus``), so the retrieval suite can leave them out by name.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import model_validator

from rag_crucible.types import Chunk, StrictModel

# Where an item's labels came from: ``none`` (a question with no label),
# ``legacy`` (labelled before this field existed, or by a script that does not
# set it) and ``confirmed`` (a person wrote the question against the passage
# it labels; ``rag-crucible label`` writes only these). A closed set, so a
# misspelling fails at load.
LabelSource = Literal["none", "legacy", "confirmed"]


class QAOrigin(StrictModel):
    """The passage a person wrote the question against (``rag-crucible label``):
    its document (``source``, and ``doc_id``, which changes with the document's
    text), and the chunk and character span they were shown."""

    source: str
    doc_id: str
    chunk_id: str
    start: int
    end: int
    section: str | None = None


class QAItem(StrictModel):
    qid: str
    question: str
    answer: str | None = None
    gold_doc: str | None = None  # informational; relevance uses gold_fact
    gold_fact: str | None = None
    gold_docs: tuple[str, ...] = ()
    label_source: LabelSource
    origin: QAOrigin | None = None

    @model_validator(mode="before")
    @classmethod
    def _default_label_source(cls, value: object) -> object:
        if isinstance(value, dict) and "label_source" not in value:
            value = dict(value)
            has_label = value.get("gold_fact") is not None or bool(value.get("gold_docs"))
            value["label_source"] = "legacy" if has_label or value.get("answer") else "none"
        return value

    @property
    def scores_retrieval(self) -> bool:
        return self.gold_fact is not None or bool(self.gold_docs)

    @property
    def scores_answers(self) -> bool:
        return self.answer is not None


class QADatasetError(Exception):
    pass


def load_qa(path: Path) -> list[QAItem]:
    """Load ``qa.jsonl``. Every qid must be unique: sampling ranks items by qid,
    so two rows sharing one would be picked by file order."""
    if not path.is_file():
        raise QADatasetError(f"QA file not found: {path}")
    items: list[QAItem] = []
    first_line: dict[str, int] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = QAItem.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValueError) as exc:
            raise QADatasetError(f"{path}:{line_number}: {exc}") from exc
        if item.qid in first_line:
            raise QADatasetError(
                f"{path}:{line_number}: duplicate qid {item.qid!r} "
                f"(first on line {first_line[item.qid]})"
            )
        first_line[item.qid] = line_number
        items.append(item)
    if not items:
        raise QADatasetError(f"QA file is empty: {path}")
    return items


_WS_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    return _WS_RE.sub(" ", text).strip().lower()


def is_relevant(chunk: Chunk, item: QAItem) -> bool:
    if not item.scores_retrieval:
        raise ValueError(f"QA item {item.qid} has no retrieval label")
    if item.gold_fact is not None:
        return _normalize(item.gold_fact) in _normalize(chunk.text)
    return chunk.source in item.gold_docs


@dataclass(frozen=True)
class IndexedCorpus:
    """What an index holds, as far as a retrieval label can point at it.

    ``sources`` and ``texts`` (normalised) cover every indexed chunk.
    ``absent`` maps a corpus file that is not indexed to why: skipped at load,
    or dropped by a named ingest filter. ``documents`` (normalised) are the
    indexed documents' texts, which tell a fact the chunker split from a typo.
    """

    sources: frozenset[str]
    texts: tuple[str, ...]
    absent: Mapping[str, str] = field(default_factory=dict)
    documents: tuple[str, ...] = ()

    @classmethod
    def of(
        cls,
        chunks: Iterable[Chunk],
        absent: Mapping[str, str] | None = None,
        documents: Iterable[str] = (),
    ) -> IndexedCorpus:
        listed = list(chunks)
        return cls(
            sources=frozenset(c.source for c in listed),
            texts=tuple(_normalize(c.text) for c in listed),
            absent=dict(absent or {}),
            documents=tuple(_normalize(text) for text in documents),
        )


_MAX_FACT_CHARS = 80


def unresolved_reason(item: QAItem, indexed: IndexedCorpus) -> str | None:
    """Why no indexed chunk satisfies ``item``'s retrieval label, or None when
    one does. The test is ``is_relevant``'s, run over every indexed chunk."""
    if not item.scores_retrieval:
        raise ValueError(f"QA item {item.qid} has no retrieval label")
    if item.gold_fact is not None:
        fact = _normalize(item.gold_fact)
        if any(fact in text for text in indexed.texts):
            return None
        shown = item.gold_fact.strip()
        if len(shown) > _MAX_FACT_CHARS:
            shown = shown[: _MAX_FACT_CHARS - 1] + "…"
        if any(fact in text for text in indexed.documents):
            return f"gold_fact is split across chunks by the chunker: {shown!r}"
        return f"gold_fact is in no indexed chunk: {shown!r}"
    if any(doc in indexed.sources for doc in item.gold_docs):
        return None
    missing = ", ".join(
        f"{doc} ({indexed.absent.get(doc, 'no such file in the corpus')})" for doc in item.gold_docs
    )
    return f"gold_docs name no indexed document: {missing}"


def answer_matches(answer_text: str, item: QAItem) -> bool | None:
    """Cheap deterministic answer check: the gold answer string appears in the
    generated answer (whitespace/case-insensitive, digit grouping ignored)."""
    if item.answer is None:
        return None
    return _normalize(item.answer).replace(",", "") in _normalize(answer_text).replace(",", "")
