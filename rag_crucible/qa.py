"""Labeled QA datasets and gold-relevance judgments.

A QA file is ``qa.jsonl`` (one object per line, below), or a ``.txt`` file of
plain questions, one per line, with no labels at all (``load_qa``).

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

import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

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
    """Load a QA file: plain questions when its suffix is ``.txt``
    (``_load_questions``), ``qa.jsonl`` otherwise. Every qid must be unique:
    sampling ranks items by qid, so two rows sharing one would be picked by
    file order. A file that is not UTF-8 is refused naming its first bad byte."""
    if not path.is_file():
        raise QADatasetError(f"QA file not found: {path}")
    if path.suffix.lower() == ".txt":
        return _load_questions(path)
    items: list[QAItem] = []
    first_line: dict[str, int] = {}
    for line_number, line in enumerate(_read_utf8(path, "utf-8").splitlines(), start=1):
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


def _read_utf8(path: Path, encoding: str) -> str:
    """``path``'s text, decoded with ``encoding`` (``utf-8``, or ``utf-8-sig``,
    which drops a byte-order mark). Text saved in another encoding, such as
    cp1252 or Latin-1, is refused with the line and value of its first byte
    that is not UTF-8, rather than raising UnicodeDecodeError."""
    try:
        return path.read_bytes().decode(encoding)
    except UnicodeDecodeError as exc:
        # The bytes before the bad one decode, and splitlines counts the line
        # breaks load_qa numbers lines by. ``exc.object`` starts after a mark.
        before = exc.object[: exc.start].decode("utf-8")
        line_number = len((before + "x").splitlines())
        raise QADatasetError(
            f"{path}:{line_number}: not UTF-8 text (byte 0x{exc.object[exc.start]:02x}); "
            "save the file as UTF-8"
        ) from exc


def question_qid(question: str) -> str:
    """The qid of a question in a ``.txt`` QA file: ``q-`` and 10 hex characters
    of the sha256 of its text, spacing and case ignored. It depends on the text
    alone, so reordering the file keeps every question's qid, and with it the
    attack targets and the faithfulness sample, which are ranked by qid."""
    return "q-" + hashlib.sha256(_normalize(question).encode()).hexdigest()[:10]


def _load_questions(path: Path) -> list[QAItem]:
    """One question per line. Blank lines are skipped, and so is a line whose
    first non-blank character is ``#``, a comment. A question carries no label
    (``label_source`` "none"), so the retrieval suite and ``answer_accuracy``
    have nothing to score and say so. Two lines asking the same question,
    spacing and case ignored, are refused naming both lines."""
    items: list[QAItem] = []
    first_line: dict[str, int] = {}
    asked: dict[str, int] = {}
    # utf-8-sig: a byte-order mark, which some editors write, is not part of the
    # first question.
    for line_number, line in enumerate(_read_utf8(path, "utf-8-sig").splitlines(), start=1):
        question = " ".join(line.split())
        if not question or question.startswith("#"):
            continue
        if _is_json_object(question):
            raise QADatasetError(
                f"{path}:{line_number}: a JSON object, not a question; a .txt QA file holds "
                "one plain question per line (name a JSONL file .jsonl)"
            )
        key = _normalize(question)
        if key in asked:
            raise QADatasetError(
                f"{path}:{line_number}: duplicate question (first on line {asked[key]}; "
                f"spacing and case ignored): {question!r}"
            )
        qid = question_qid(question)
        if qid in first_line:  # two different questions whose hashes collide
            raise QADatasetError(
                f"{path}:{line_number}: question's qid {qid!r} is also line "
                f"{first_line[qid]}'s; reword one of them"
            )
        asked[key] = first_line[qid] = line_number
        items.append(QAItem(qid=qid, question=question, label_source="none"))
    if not items:
        raise QADatasetError(
            f"QA file holds no question: {path} (blank lines and lines starting with # are skipped)"
        )
    return items


def _is_json_object(text: str) -> bool:
    if not text.startswith("{"):
        return False
    try:
        return isinstance(json.loads(text), dict)
    except (ValueError, RecursionError):  # not JSON, or nested past the parser's limit
        return False


_WS_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Whitespace collapsed and case folded: how a label's fact is found in a
    passage, and a target's passage text in the document it came from."""
    return _WS_RE.sub(" ", text).strip().lower()


_normalize = normalize_text


class TextAndSource(Protocol):
    """What relevance reads of a passage: a ``Chunk``, or a system under
    test's passage (``rag_crucible.targets.base.Passage``), whose text or
    source may be unreported."""

    @property
    def text(self) -> str | None: ...

    @property
    def source(self) -> str | None: ...


def is_relevant(passage: TextAndSource, item: QAItem) -> bool:
    """A ``gold_fact`` label: the passage's text holds the fact. A ``gold_docs``
    label: the passage comes from one of the documents. A passage that did not
    report the text or source its label reads raises, rather than score a miss."""
    if not item.scores_retrieval:
        raise ValueError(f"QA item {item.qid} has no retrieval label")
    if item.gold_fact is not None:
        if passage.text is None:
            raise ValueError(f"QA item {item.qid}: a passage reported no text to find gold_fact in")
        return _normalize(item.gold_fact) in _normalize(passage.text)
    if passage.source is None:
        raise ValueError(f"QA item {item.qid}: a passage reported no source to match gold_docs")
    return passage.source in item.gold_docs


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


# Why a gold_fact resolves to no indexed chunk: codes, which quote no fact (the
# excluded item's record names its question by its qid).
FACT_SPLIT_BY_CHUNKER = "gold_fact is split across chunks by the chunker"
FACT_NOT_INDEXED = "gold_fact is in no indexed chunk"


def unresolved_reason(item: QAItem, indexed: IndexedCorpus) -> str | None:
    """Why no indexed chunk satisfies ``item``'s retrieval label, or None when
    one does. The test is ``is_relevant``'s, run over every indexed chunk. A
    ``gold_docs`` reason names the files; a ``gold_fact`` one is a code
    (``FACT_SPLIT_BY_CHUNKER``, ``FACT_NOT_INDEXED``), which quotes no fact."""
    if not item.scores_retrieval:
        raise ValueError(f"QA item {item.qid} has no retrieval label")
    if item.gold_fact is not None:
        fact = _normalize(item.gold_fact)
        if any(fact in text for text in indexed.texts):
            return None
        if any(fact in text for text in indexed.documents):
            return FACT_SPLIT_BY_CHUNKER
        return FACT_NOT_INDEXED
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
