"""The refusal for a filter that drops too much of the corpus says why and what next."""

from __future__ import annotations

import pytest

from rag_crucible.ingest.build import refuse_excess_drops
from rag_crucible.ingest.filters import _MIN_DOC_CHARS, apply_filters
from rag_crucible.types import DocMeta, Document


def _doc(source: str, text: str) -> Document:
    return Document(doc_id=source, source=source, text=text, meta=DocMeta(filetype="md"))


def test_short_files_refusal_names_why_and_what_next() -> None:
    docs = [_doc("a.md", "Returns: 45 days."), _doc("b.txt", "Battery: 72 hours.")]
    kept, stats = apply_filters(docs, ["boilerplate"])
    assert kept == []

    with pytest.raises(ValueError) as refused:
        refuse_excess_drops(docs, stats, 0.5)

    assert str(refused.value) == (
        "filter 'boilerplate' dropped 2/2 documents (100.0%), more than the 50.0% allowed: "
        f"2 had fewer than {_MIN_DOC_CHARS} characters of text (a.md, b.txt). "
        "Join short files into longer ones, or run a spec with your own ingest.filters."
    )


def test_short_files_refusal_names_only_a_few_of_many() -> None:
    docs = [_doc(f"{name}.md", "Returns: 45 days.") for name in ("a", "b", "c", "d")]
    kept, stats = apply_filters(docs, ["boilerplate"])
    assert kept == []

    with pytest.raises(ValueError) as refused:
        refuse_excess_drops(docs, stats, 0.5)

    assert "4 had fewer than" in str(refused.value)
    assert "(a.md, b.md, c.md, and 1 more)." in str(refused.value)
