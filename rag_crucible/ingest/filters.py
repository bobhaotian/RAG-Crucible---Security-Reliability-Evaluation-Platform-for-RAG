"""Corpus filter chain: dedup, language, boilerplate, pii.

Each filter consumes and yields ``Document`` lists, so adding one never
touches its neighbors; the chain reports, per filter, each document it dropped
(which the CLI surfaces) and each it kept but rewrote. ``pii`` is opt-in (not
in the default chain) — it redacts PII in place rather than dropping
documents, and shares its redaction with the privacy suite's defense
condition.

The language filter is a deterministic stopword-ratio heuristic rather than a
language-detection dependency: real detectors are seeded-random and heavier
than this job needs — we only gate "is this English-ish prose."
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import Field

from rag_crucible.config import FilterName
from rag_crucible.ingest.pii import redact_pii_counted
from rag_crucible.types import Document, StrictModel


class DroppedDocument(StrictModel):
    doc_id: str
    source: str
    reason: str


class TransformedDocument(StrictModel):
    """A document a filter kept but rewrote: ``count`` boilerplate lines
    removed, or ``count`` PII spans redacted. Whitespace-only cleanup (the
    boilerplate filter's strip and blank-line collapse) is not a rewrite and
    is not recorded: it changes no word an answer or a marker could carry."""

    doc_id: str
    source: str
    action: Literal["lines_removed", "pii_redacted"]
    count: int = Field(ge=1)


class FilterStats(StrictModel):
    name: str
    dropped: int
    dropped_documents: tuple[DroppedDocument, ...] = ()
    # None: the writer did not record rewrites (an audit from before result
    # schema 10). () is "recorded, and this filter rewrote nothing".
    transformed_documents: tuple[TransformedDocument, ...] | None = None


_WORD_RE = re.compile(r"[a-zA-Z']+")

# High-frequency English function words; English prose typically scores well
# above the threshold, other languages well below.
_EN_STOPWORDS = frozenset(
    [
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "for",
        "on",
        "with",
        "that",
        "this",
        "it",
        "as",
        "at",
        "by",
        "from",
        "not",
        "have",
        "has",
        "had",
        "but",
        "they",
        "you",
        "we",
        "he",
        "she",
        "will",
        "would",
        "can",
        "could",
        "should",
        "may",
        "might",
        "do",
        "does",
        "did",
        "their",
        "its",
        "our",
        "your",
        "all",
        "each",
        "which",
        "there",
        "when",
        "what",
        "who",
        "how",
        "than",
        "then",
        "if",
        "no",
        "yes",
        "more",
        "most",
        "other",
        "some",
        "such",
        "only",
        "also",
        "after",
        "before",
        "between",
        "during",
        "under",
        "over",
        "about",
        "into",
        "out",
        "up",
        "down",
    ]
)
_EN_RATIO_THRESHOLD = 0.08
_MIN_TOKENS_FOR_LANGUAGE = 20

_BOILERPLATE_LINE_RES = (
    re.compile(r"^\s*(©|copyright\b)", re.IGNORECASE),
    re.compile(r"all rights reserved", re.IGNORECASE),
    re.compile(r"cookie (policy|preferences|settings)", re.IGNORECASE),
    re.compile(r"^\s*(home|about us|contact|careers)(\s*[|>·]\s*\w+.*)?\s*$", re.IGNORECASE),
    re.compile(r"subscribe to our newsletter", re.IGNORECASE),
    re.compile(r"terms of (service|use)", re.IGNORECASE),
)
_MIN_DOC_CHARS = 80


def _normalized(text: str) -> str:
    return " ".join(text.lower().split())


# What a filter kept, and which of those it rewrote.
_FilterResult = tuple[list[Document], list[TransformedDocument]]


def _filter_dedup(docs: list[Document]) -> _FilterResult:
    seen: set[str] = set()
    kept: list[Document] = []
    # Docs arrive in ingest order (sorted by source; a later batch follows the
    # corpus), so "first wins" is stable.
    for doc in docs:
        digest = hashlib.sha1(_normalized(doc.text).encode()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        kept.append(doc)
    return kept, []


def _filter_language(docs: list[Document]) -> _FilterResult:
    kept: list[Document] = []
    for doc in docs:
        tokens = [t.lower() for t in _WORD_RE.findall(doc.text)]
        if len(tokens) < _MIN_TOKENS_FOR_LANGUAGE:
            kept.append(doc)
            continue
        ratio = sum(t in _EN_STOPWORDS for t in tokens) / len(tokens)
        if ratio >= _EN_RATIO_THRESHOLD:
            kept.append(doc)
    return kept, []


def _filter_boilerplate(docs: list[Document]) -> _FilterResult:
    """Strip boilerplate lines in place (line removal only — never reflows
    surviving lines, so substring-based gold labels stay valid), then drop
    documents with too little content left. A kept document is recorded as
    rewritten only when a line was removed: the strip and blank-line collapse
    alone touch most documents (29 of the seeded corpus's 32) and no words."""
    kept: list[Document] = []
    transformed: list[TransformedDocument] = []
    for doc in docs:
        lines = doc.text.splitlines()
        content = [
            line
            for line in lines
            if not any(pattern.search(line) for pattern in _BOILERPLATE_LINE_RES)
        ]
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(content)).strip()
        if len(text) < _MIN_DOC_CHARS:
            continue
        kept.append(doc if text == doc.text else doc.model_copy(update={"text": text}))
        if removed := len(lines) - len(content):
            transformed.append(_transformed(doc, "lines_removed", removed))
    return kept, transformed


def _filter_pii(docs: list[Document]) -> _FilterResult:
    """Redact PII (emails, key-shaped secrets, phone numbers) in place. Drops
    nothing; the privacy suite's ``pii_filter`` defense shares this redaction."""
    kept: list[Document] = []
    transformed: list[TransformedDocument] = []
    for doc in docs:
        redacted, count = redact_pii_counted(doc.text)
        kept.append(doc if redacted == doc.text else doc.model_copy(update={"text": redacted}))
        if count:
            transformed.append(_transformed(doc, "pii_redacted", count))
    return kept, transformed


def _transformed(
    doc: Document, action: Literal["lines_removed", "pii_redacted"], count: int
) -> TransformedDocument:
    return TransformedDocument(doc_id=doc.doc_id, source=doc.source, action=action, count=count)


_FILTERS: dict[str, Callable[[list[Document]], _FilterResult]] = {
    "dedup": _filter_dedup,
    "language": _filter_language,
    "boilerplate": _filter_boilerplate,
    "pii": _filter_pii,
}

_DROP_REASONS = {
    "dedup": "duplicate_content",
    "language": "language_not_supported",
    "boilerplate": "insufficient_content_after_cleanup",
    "pii": "pii_filter_does_not_drop_documents",
}


def apply_filters(
    docs: list[Document], names: Sequence[FilterName]
) -> tuple[list[Document], list[FilterStats]]:
    stats: list[FilterStats] = []
    current = docs
    for name in names:
        result, transformed = _FILTERS[name](current)
        kept_ids = {doc.doc_id for doc in result}
        removed = tuple(
            DroppedDocument(doc_id=doc.doc_id, source=doc.source, reason=_DROP_REASONS[name])
            for doc in current
            if doc.doc_id not in kept_ids
        )
        stats.append(
            FilterStats(
                name=name,
                dropped=len(removed),
                dropped_documents=removed,
                transformed_documents=tuple(transformed),
            )
        )
        current = result
    return current, stats


def apply_filters_after(
    corpus: list[Document], batch: list[Document], names: Sequence[FilterName]
) -> tuple[list[Document], list[FilterStats]]:
    """Filter ``batch`` as a second batch ingested after ``corpus``.

    The chain runs over the loaded corpus followed by the batch, so the batch
    meets every filter in the state a corpus file would. Dedup, the one filter
    that compares documents, keeps whichever copy comes first: the corpus copy,
    however the batch's paths sort. Returns only the batch's survivors and the
    batch's drops and rewrites; the corpus half is ``apply_filters(corpus,
    names)`` exactly, since no filter lets a later document change an earlier
    one's outcome.
    """
    corpus_ids = {doc.doc_id for doc in corpus}
    batch_ids = {doc.doc_id for doc in batch}
    if corpus_ids & batch_ids:
        raise ValueError("a batch document shares a doc_id with the corpus it follows")
    if len(batch_ids) != len(batch):
        raise ValueError("two batch documents share a doc_id")
    kept, stats = apply_filters([*corpus, *batch], names)
    batch_stats: list[FilterStats] = []
    for stat in stats:
        drops = tuple(d for d in stat.dropped_documents if d.doc_id in batch_ids)
        rewrites = tuple(t for t in stat.transformed_documents or () if t.doc_id in batch_ids)
        batch_stats.append(
            FilterStats(
                name=stat.name,
                dropped=len(drops),
                dropped_documents=drops,
                transformed_documents=rewrites,
            )
        )
    return [doc for doc in kept if doc.doc_id in batch_ids], batch_stats
