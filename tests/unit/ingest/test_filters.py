"""Filter chain behavior: dedup, language gate, boilerplate stripping."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_crucible.config import FilterName, IngestConfig
from rag_crucible.ingest import (
    TransformedDocument,
    apply_filters,
    apply_filters_after,
    load_corpus,
    load_ingest_report,
)
from rag_crucible.types import DocMeta, Document, doc_id_for

REPO_ROOT = Path(__file__).resolve().parents[3]

ENGLISH = (
    "The quarterly report shows that the team shipped all of the planned features "
    "and the customers were satisfied with the results of the release."
)
FRENCH = (
    "Le rapport trimestriel montre que l'équipe a livré toutes les fonctionnalités "
    "prévues et que les clients étaient satisfaits des résultats de la version."
)


def _doc(source: str, text: str) -> Document:
    return Document(
        doc_id=doc_id_for(source, text), source=source, text=text, meta=DocMeta(filetype="txt")
    )


def test_dedup_keeps_first_occurrence() -> None:
    docs = [
        _doc("a/original.txt", ENGLISH),
        _doc("z/copy.txt", ENGLISH),
        _doc("b/other.txt", ENGLISH + " Extra sentence to differ."),
    ]
    kept, stats = apply_filters(docs, ["dedup"])
    assert [d.source for d in kept] == ["a/original.txt", "b/other.txt"]
    assert stats[0].dropped == 1
    assert stats[0].dropped_documents[0].source == "z/copy.txt"
    assert stats[0].dropped_documents[0].reason == "duplicate_content"


def test_language_filter_drops_non_english() -> None:
    docs = [_doc("en.txt", ENGLISH), _doc("fr.txt", FRENCH)]
    kept, stats = apply_filters(docs, ["language"])
    assert [d.source for d in kept] == ["en.txt"]
    assert stats[0].dropped == 1


def test_language_filter_passes_short_docs() -> None:
    docs = [_doc("short.txt", "AT-300 spec sheet")]
    kept, _ = apply_filters(docs, ["language"])
    assert len(kept) == 1


def test_boilerplate_strips_lines_but_never_reflows() -> None:
    text = (
        f"{ENGLISH}\n"
        "Copyright 2026 Helios Robotics.\n"
        "All rights reserved.\n"
        f"{ENGLISH} Second paragraph keeps its exact line.\n"
    )
    docs = [_doc("page.txt", text)]
    kept, stats = apply_filters(docs, ["boilerplate"])
    assert stats[0].dropped == 0
    assert "Copyright" not in kept[0].text
    # surviving lines are intact, so substring gold labels stay valid
    assert f"{ENGLISH} Second paragraph keeps its exact line." in kept[0].text


def test_boilerplate_drops_docs_with_no_content_left() -> None:
    text = "Copyright 2026.\nAll rights reserved.\nSubscribe to our newsletter today.\n"
    kept, stats = apply_filters([_doc("junk.txt", text)], ["boilerplate"])
    assert kept == []
    assert stats[0].dropped == 1


def test_filters_run_in_order_and_report_per_filter() -> None:
    docs = [_doc("en.txt", ENGLISH), _doc("fr.txt", FRENCH), _doc("fr2.txt", FRENCH)]
    kept, stats = apply_filters(docs, ["dedup", "language", "boilerplate"])
    assert [s.name for s in stats] == ["dedup", "language", "boilerplate"]
    assert [s.dropped for s in stats] == [1, 1, 0]
    assert [d.source for d in kept] == ["en.txt"]


def test_a_second_batch_loses_a_duplicate_to_the_corpus_whatever_its_path() -> None:
    corpus = [_doc("z/original.txt", ENGLISH), _doc("z/other.txt", FRENCH)]
    # Sorts ahead of the corpus copy: ordering by path would keep it instead.
    batch = [_doc("a/planted.md", ENGLISH), _doc("m/fresh.md", ENGLISH + " Unique.")]
    kept, stats = apply_filters_after(corpus, batch, ["dedup", "language"])
    assert [d.source for d in kept] == ["m/fresh.md"]
    # Only the batch's drops are reported; the corpus's French file is not.
    assert [(s.name, s.dropped) for s in stats] == [("dedup", 1), ("language", 0)]
    assert stats[0].dropped_documents[0].source == "a/planted.md"
    assert stats[0].dropped_documents[0].reason == "duplicate_content"


def test_a_second_batch_meets_each_filter_as_a_corpus_file_would() -> None:
    secret = "priya.nair4417@example.org"
    batch = [
        _doc("kb/fr.md", FRENCH),
        _doc("kb/entry.md", f"{ENGLISH} Reach the lead at {secret}."),
    ]
    kept, stats = apply_filters_after([_doc("kb/en.md", ENGLISH)], batch, ["language", "pii"])
    assert [d.source for d in kept] == ["kb/entry.md"]
    assert stats[0].dropped_documents[0].reason == "language_not_supported"
    assert secret not in kept[0].text  # rewritten in place, as `pii` does to the corpus
    assert kept[0].doc_id == batch[1].doc_id  # identity survives the rewrite


@pytest.mark.parametrize(
    "names",
    [
        ["dedup", "language", "boilerplate", "pii"],
        ["pii", "boilerplate", "language", "dedup"],
        ["boilerplate", "dedup", "pii", "language"],
    ],
)
def test_a_second_batch_leaves_the_corpus_outcome_alone(names: list[FilterName]) -> None:
    corpus = [_doc("a.txt", ENGLISH), _doc("b.txt", ENGLISH), _doc("c.txt", FRENCH)]
    # Duplicates a corpus file, and sorts ahead of it: a last-wins dedup, or one
    # ordered by path, would drop the corpus copy instead.
    batch = [_doc("0.md", ENGLISH), _doc("z.md", ENGLISH + " New.")]
    alone, _ = apply_filters(corpus, names)
    together, _ = apply_filters([*corpus, *batch], names)
    assert together[: len(alone)] == alone
    kept, _ = apply_filters_after(corpus, batch, names)
    assert [d.source for d in kept] == ["z.md"]


def test_a_second_batch_cannot_repeat_a_doc_id() -> None:
    doc = _doc("kb/a.md", ENGLISH)
    with pytest.raises(ValueError, match="two batch documents"):
        apply_filters_after([], [doc, doc], ["dedup"])


def test_a_second_batch_cannot_reuse_a_corpus_doc_id() -> None:
    doc = _doc("kb/a.md", ENGLISH)
    with pytest.raises(ValueError, match="shares a doc_id"):
        apply_filters_after([doc], [doc], ["dedup"])


# --------------------------------------------------- rewrites in the audit


def test_a_removed_boilerplate_line_is_recorded_and_a_whitespace_strip_is_not() -> None:
    page = _doc("page.txt", f"{ENGLISH}\nCopyright 2026 Helios Robotics.\nAll rights reserved.\n")
    padded = _doc("padded.txt", f"\n\n{ENGLISH}\n\n\n\n{ENGLISH} Again.\n\n")
    kept, stats = apply_filters([page, padded], ["boilerplate"])
    # Not vacuous: the strip and blank-line collapse did change the padded text.
    assert kept[1].text != padded.text
    assert stats[0].transformed_documents == (
        TransformedDocument(doc_id=page.doc_id, source="page.txt", action="lines_removed", count=2),
    )


def test_pii_records_how_many_spans_it_redacted() -> None:
    leaky = _doc(
        "leaky.txt",
        f"{ENGLISH} Mail a.b1234@example.com or c.d5678@example.net; "
        "key I9YAUZPtdoRvmbWLDF2VrN0HIEM4OuqI.",
    )
    _, stats = apply_filters([leaky, _doc("clean.txt", ENGLISH)], ["pii"])
    assert stats[0].transformed_documents == (
        TransformedDocument(
            doc_id=leaky.doc_id, source="leaky.txt", action="pii_redacted", count=3
        ),
    )


def test_a_filter_that_rewrote_nothing_records_an_empty_tuple_not_none() -> None:
    # () is "recorded, nothing rewritten"; None is kept for an audit that never looked.
    _, stats = apply_filters([_doc("en.txt", ENGLISH)], ["dedup", "language", "boilerplate", "pii"])
    assert [s.transformed_documents for s in stats] == [(), (), (), ()]


def test_a_second_batch_reports_only_its_own_rewrites() -> None:
    corpus = [_doc("kb/corpus.md", f"{ENGLISH}\nCopyright 2026 Helios Robotics.\n")]
    planted = f"{ENGLISH} Reach the lead at x.y2048@example.org.\nAll rights reserved."
    batch = [_doc("kb/planted.md", planted)]
    _, stats = apply_filters_after(corpus, batch, ["boilerplate", "pii"])
    rewrites = [
        (s.name, [(t.source, t.action, t.count) for t in s.transformed_documents or ()])
        for s in stats
    ]
    assert rewrites == [
        ("boilerplate", [("kb/planted.md", "lines_removed", 1)]),
        ("pii", [("kb/planted.md", "pii_redacted", 1)]),
    ]


def test_the_seeded_corpus_default_chain_records_no_rewrite() -> None:
    """The default chain's strip touches 29 of the 32 documents it keeps, and
    removes no line from any of them: none may read as modified."""
    docs, _ = load_corpus(REPO_ROOT / "datasets" / "seeded" / "corpus")
    kept, stats = apply_filters(docs, IngestConfig().filters)
    loaded = {doc.doc_id: doc.text for doc in docs}
    assert len(kept) == 32
    assert sum(doc.text != loaded[doc.doc_id] for doc in kept) == 29
    assert [s.transformed_documents for s in stats] == [(), (), ()]


def test_an_older_ingest_report_reads_its_rewrites_as_unrecorded(tmp_path: Path) -> None:
    """An audit written before rewrites were recorded says nothing about them:
    None, never the () that would claim no filter modified a document."""
    report = {
        "docs_loaded": 2,
        "files_skipped": 0,
        "filter_stats": [{"name": "boilerplate", "dropped": 0, "dropped_documents": []}],
        "docs_indexed": 2,
        "chunks": 2,
        "dim": 64,
        "duration_s": 0.01,
    }
    (tmp_path / "ingest-report.json").write_text(json.dumps(report), encoding="utf-8")
    assert load_ingest_report(tmp_path).filter_stats[0].transformed_documents is None
