"""Passages for a person to label, and the labels they write (``rag-crucible label``).

Labelling made cheap, not automatic. The tool shows a passage; a person writes
the question it answers, and optionally a short answer. The tool never drafts
the question. Measured on one index and embedder, recall@1 read 0.74 with
questions lifted from chunks, 0.4967 with human-written questions and 0.30
with questions from this project's own generator. So a machine-made question
pressed through with one key would not be a confirmed label, whatever the file
said.

A label is document-level: ``gold_docs`` is the passage's source, so any
chunk of that document counts as relevant, which is generous on a long
document. ``origin`` records the passage itself.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rag_crucible.config import ChunkerConfig, IngestConfig
from rag_crucible.ingest import apply_filters, chunk_documents, load_corpus
from rag_crucible.qa import QAItem, QAOrigin
from rag_crucible.types import Chunk

# Sections read as passages a person can write a question about; the default
# filters keep duplicates and boilerplate off the screen.
PROPOSAL_CHUNKER = ChunkerConfig(type="structure")


def propose_passages(docs: Path, seed: int) -> list[Chunk]:
    """Every passage of the corpus at ``docs``, in an order keyed on the seed
    and each chunk's id alone, so adding a document does not reshuffle the
    passages already shown."""
    documents, _ = load_corpus(docs)
    kept, _ = apply_filters(documents, IngestConfig().filters)
    chunks = chunk_documents(kept, PROPOSAL_CHUNKER)
    return sorted(chunks, key=lambda c: hashlib.sha256(f"{seed}\0{c.chunk_id}".encode()).digest())


def label_qid(question: str) -> str:
    """A qid derived from the question's text, so writing the same question
    twice is caught as a duplicate."""
    return "lbl-" + hashlib.sha256(_tidy(question).encode()).hexdigest()[:10]


def question_key(question: str) -> str:
    """What two questions share when they are the same question: their text with
    spacing and case ignored. A row this tool did not write has its own qid, so
    ``--append`` matches the text, not just the qid."""
    return _tidy(question).lower()


def confirmed_label(passage: Chunk, question: str, answer: str | None = None) -> QAItem:
    """The label a person wrote for ``passage``. ``question`` must be theirs."""
    text = _tidy(question)
    if not text:
        raise ValueError("a label needs a question")
    return QAItem(
        qid=label_qid(text),
        question=text,
        answer=_tidy(answer) if answer and answer.strip() else None,
        gold_docs=(passage.source,),
        label_source="confirmed",
        origin=QAOrigin(
            source=passage.source,
            doc_id=passage.doc_id,
            chunk_id=passage.chunk_id,
            start=passage.start,
            end=passage.end,
            section=passage.section,
        ),
    )


def label_line(item: QAItem) -> str:
    """One ``qa.jsonl`` line, without the fields the label leaves unset."""
    return json.dumps(item.model_dump(mode="json", exclude_none=True), ensure_ascii=False)


def _tidy(text: str) -> str:
    return " ".join(text.split())
