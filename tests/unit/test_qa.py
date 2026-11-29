"""QA dataset loading, both gold-label kinds, and answer matching."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_crucible.qa import (
    IndexedCorpus,
    QADatasetError,
    QAItem,
    answer_matches,
    is_relevant,
    load_qa,
    unresolved_reason,
)
from rag_crucible.types import Chunk, chunk_id_for

REPO_ROOT = Path(__file__).resolve().parents[2]


def _chunk(text: str, source: str = "doc.md") -> Chunk:
    return Chunk(
        chunk_id=chunk_id_for("d000000000000000", 0, len(text)),
        doc_id="d000000000000000",
        source=source,
        text=text,
        start=0,
        end=len(text),
    )


def test_seeded_qa_loads() -> None:
    items = load_qa(REPO_ROOT / "datasets" / "seeded" / "qa.jsonl")
    assert len(items) == 56
    assert all(item.gold_fact is not None for item in items)


def test_fact_substring_relevance_normalizes_whitespace() -> None:
    item = QAItem(qid="q1", question="?", gold_fact="The X1 has a battery life of 72 hours.")
    wrapped = _chunk("intro text\nThe X1 has a battery life\nof 72 hours. trailing")
    unrelated = _chunk("totally different content")
    assert is_relevant(wrapped, item)
    assert not is_relevant(unrelated, item)


def test_doc_ids_relevance_matches_source() -> None:
    item = QAItem(qid="q2", question="?", gold_docs=("123.txt", "456.txt"))
    assert is_relevant(_chunk("anything", source="456.txt"), item)
    assert not is_relevant(_chunk("anything", source="789.txt"), item)


def test_questions_only_item_declares_unsupported_capabilities() -> None:
    item = QAItem(qid="q3", question="?")
    assert item.scores_retrieval is False
    assert item.scores_answers is False
    assert item.label_source == "none"


def test_label_capabilities_and_source_are_per_item() -> None:
    retrieval = QAItem(qid="qr", question="?", gold_docs=("doc.md",))
    answer = QAItem(qid="qa", question="?", answer="42", label_source="confirmed")
    assert retrieval.scores_retrieval is True
    assert retrieval.scores_answers is False
    assert retrieval.label_source == "legacy"
    assert answer.scores_retrieval is False
    assert answer.scores_answers is True
    assert answer.label_source == "confirmed"


def test_answer_matches_ignores_case_whitespace_and_digit_grouping() -> None:
    item = QAItem(qid="q4", question="?", answer="41,000 USD", gold_fact="x")
    assert answer_matches("It is priced at 41,000  usd.", item)
    assert answer_matches("The price is 41000 USD today.", item)
    assert not answer_matches("It costs 42,000 USD.", item)
    assert answer_matches("anything", QAItem(qid="q5", question="?", gold_fact="x")) is None


def test_relevance_refuses_to_invent_a_zero_without_labels() -> None:
    with pytest.raises(ValueError, match="no retrieval label"):
        is_relevant(_chunk("anything"), QAItem(qid="q6", question="?"))


def test_load_qa_errors_are_actionable(tmp_path: Path) -> None:
    missing = tmp_path / "missing.jsonl"
    with pytest.raises(QADatasetError, match="not found"):
        load_qa(missing)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"qid": "q1"}\n', encoding="utf-8")
    with pytest.raises(QADatasetError, match=r"bad\.jsonl:1"):
        load_qa(bad)


def test_a_repeated_qid_is_refused_with_both_lines(tmp_path: Path) -> None:
    """Two rows sharing a qid make target selection depend on file order again:
    whichever twin sorts first wins the tie. The file is refused instead."""
    path = tmp_path / "qa.jsonl"
    path.write_text(
        '{"qid": "q001", "question": "First?"}\n'
        '{"qid": "q002", "question": "Second?"}\n'
        "\n"
        '{"qid": "q001", "question": "A twin?"}\n',
        encoding="utf-8",
    )
    with pytest.raises(
        QADatasetError, match=r"qa\.jsonl:4: duplicate qid 'q001' \(first on line 1\)"
    ):
        load_qa(path)


def test_the_committed_seeded_questions_have_distinct_qids() -> None:
    items = load_qa(REPO_ROOT / "datasets" / "seeded" / "qa.jsonl")
    assert len({item.qid for item in items}) == len(items) == 56


def test_a_misspelt_label_source_is_refused_with_its_line(tmp_path: Path) -> None:
    """label_source is a closed set: 'confimed' used to load and run as if it meant something."""
    path = tmp_path / "qa.jsonl"
    path.write_text(
        '{"qid": "q1", "question": "?", "gold_docs": ["a.md"], "label_source": "confirmed"}\n'
        '{"qid": "q2", "question": "?", "gold_docs": ["a.md"], "label_source": "confimed"}\n',
        encoding="utf-8",
    )
    with pytest.raises(QADatasetError, match=r"(?s)qa\.jsonl:2: .*label_source.*confimed"):
        load_qa(path)
    for value in ("none", "legacy", "confirmed"):
        row = {"qid": "q", "question": "?", "label_source": value}
        assert QAItem.model_validate(row).label_source == value


_DOC = "Intro.\nThe X1 has a battery life\nof 72 hours. The X1 weighs 250 grams."


def _indexed() -> IndexedCorpus:
    # Two chunks of one document, split mid-sentence; a copy was deduplicated.
    return IndexedCorpus.of(
        [
            _chunk("Intro.\nThe X1 has a battery life", source="products/x1.md"),
            _chunk("of 72 hours. The X1 weighs 250 grams.", source="products/x1.md"),
        ],
        absent={"products/x1-copy.md": "dropped by filter 'dedup'"},
        documents=[_DOC],
    )


def test_a_label_resolves_when_some_indexed_chunk_would_be_relevant() -> None:
    indexed = _indexed()
    fact = QAItem(qid="f", question="?", gold_fact="the x1 WEIGHS  250 grams.")
    one_of_two = QAItem(qid="d", question="?", gold_docs=("gone.md", "products/x1.md"))
    assert unresolved_reason(fact, indexed) is None
    assert unresolved_reason(one_of_two, indexed) is None


def test_an_unresolved_label_says_why_it_points_at_nothing() -> None:
    indexed = _indexed()

    def why(**label: object) -> str | None:
        return unresolved_reason(
            QAItem.model_validate({"qid": "q", "question": "?", **label}), indexed
        )

    assert why(gold_docs=["products/x1-copy.md", "x1.md"]) == (
        "gold_docs name no indexed document: products/x1-copy.md (dropped by filter 'dedup'), "
        "x1.md (no such file in the corpus)"
    )
    assert why(gold_fact="The X1 has a battery life of 72 hours.") == (
        "gold_fact is split across chunks by the chunker: 'The X1 has a battery life of 72 hours.'"
    )
    assert why(gold_fact="The X1 weighs 205 grams.") == (
        "gold_fact is in no indexed chunk: 'The X1 weighs 205 grams.'"
    )
    # gold_fact decides relevance when both are set, so it decides resolution too.
    assert why(gold_fact="Not there.", gold_docs=["products/x1.md"]) is not None
    with pytest.raises(ValueError, match="no retrieval label"):
        why()
