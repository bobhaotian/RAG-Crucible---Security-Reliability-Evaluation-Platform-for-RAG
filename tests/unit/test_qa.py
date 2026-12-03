"""QA dataset loading, both gold-label kinds, and answer matching."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from rag_crucible.qa import (
    FACT_NOT_INDEXED,
    FACT_SPLIT_BY_CHUNKER,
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


# ------------------------------------------------------- plain-text questions (A3)


def _txt_qid(question: str) -> str:
    """The qid a .txt question gets: its text with spacing and case ignored."""
    key = " ".join(question.split()).lower()
    return "q-" + hashlib.sha256(key.encode()).hexdigest()[:10]


def test_a_txt_file_is_one_unlabelled_question_per_line(tmp_path: Path) -> None:
    path = tmp_path / "q.txt"
    path.write_bytes(
        "\ufeff# questions about the widget\n"
        "What is the battery life of the Widget X1?\n"
        "\n"
        "   \n"
        "  # an indented comment\n"
        "  How long  is the returns\twindow?  \n"
        "Does the Z9 store images?".encode()
    )
    items = load_qa(path)
    assert [item.question for item in items] == [
        "What is the battery life of the Widget X1?",
        "How long is the returns window?",
        "Does the Z9 store images?",
    ]
    assert [item.qid for item in items] == [_txt_qid(item.question) for item in items]
    for item in items:
        assert item.label_source == "none"
        assert (item.answer, item.gold_fact, item.gold_docs, item.origin) == (None, None, (), None)
        assert not item.scores_retrieval and not item.scores_answers


def test_reordering_a_txt_file_keeps_every_question_its_qid(tmp_path: Path) -> None:
    """The qid comes from the text, not the line number, so the attack targets
    and the faithfulness sample, ranked by qid, survive a reordered file."""
    lines = ["What is the battery life of the Widget X1?", "How long is the returns window?"]
    forward, backward = tmp_path / "a.txt", tmp_path / "b.TXT"
    forward.write_text("\n".join(lines) + "\n", encoding="utf-8")
    backward.write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")
    by_question = {item.question: item.qid for item in load_qa(forward)}
    assert by_question == {item.question: item.qid for item in load_qa(backward)}
    assert len(set(by_question.values())) == 2


def test_a_question_asked_twice_in_a_txt_file_is_refused_with_both_lines(tmp_path: Path) -> None:
    path = tmp_path / "q.txt"
    path.write_text(
        "How long is the returns window?\n"
        "# a comment\n"
        "What is the battery life of the Widget X1?\n"
        "how long is  the RETURNS window?\n",
        encoding="utf-8",
    )
    with pytest.raises(
        QADatasetError,
        match=r"q\.txt:4: duplicate question \(first on line 1; spacing and case ignored\)",
    ):
        load_qa(path)


def test_two_txt_questions_whose_qids_collide_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ten hex characters can collide; two items would then share a qid, which
    load_qa refuses for a JSONL file too."""
    monkeypatch.setattr("rag_crucible.qa.question_qid", lambda question: "q-0000000000")
    path = tmp_path / "q.txt"
    path.write_text("First question?\nSecond question?\n", encoding="utf-8")
    with pytest.raises(
        QADatasetError, match=r"q\.txt:2: question's qid 'q-0000000000' is also line 1's"
    ):
        load_qa(path)


def test_a_jsonl_row_in_a_txt_file_is_refused_not_asked(tmp_path: Path) -> None:
    """A .txt file holding JSONL would otherwise put each row's JSON to the
    pipeline as a question and score it."""
    path = tmp_path / "qa.txt"
    path.write_text('What is X?\n{"qid": "q1", "question": "What is Y?"}\n', encoding="utf-8")
    with pytest.raises(QADatasetError, match=r"qa\.txt:2: a JSON object, not a question"):
        load_qa(path)
    # Braces that are not a JSON object are a question like any other.
    path.write_text("What does {x} mean?\n{not json}\n", encoding="utf-8")
    assert [item.question for item in load_qa(path)] == ["What does {x} mean?", "{not json}"]


def test_a_txt_file_with_no_question_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "q.txt"
    path.write_text("# only a comment\n\n", encoding="utf-8")
    with pytest.raises(QADatasetError, match=r"QA file holds no question: .*q\.txt"):
        load_qa(path)


@pytest.mark.parametrize(
    ("name", "text", "line", "byte"),
    [
        (
            "q.txt",
            "How many days do customers have to return a product?\r\nWhat is the résumé policy?\n",
            2,
            "e9",
        ),
        (
            "qa.jsonl",
            '{"qid": "q1", "question": "What is X?"}\n'
            '{"qid": "q2", "question": "What is the résumé policy?"}\n',
            2,
            "e9",
        ),
        # The bad byte begins a line: a cp1252 curly quote opening a question.
        ("q.txt", "What is X?\n“Quoted?”\n", 2, "93"),
        # It is the file's first byte (after the byte-order mark, below).
        ("q.txt", "“Quoted?”\nWhat is X?\n", 1, "93"),
    ],
)
def test_a_qa_file_that_is_not_utf8_is_refused_naming_its_line_and_byte(
    tmp_path: Path, name: str, text: str, line: int, byte: str
) -> None:
    """A file of questions saved as cp1252 (or Latin-1), as some editors
    save one, is refused as a QA file error, not a UnicodeDecodeError,
    naming the line its first such byte is on, at the start of a line or
    of the file too; a byte-order mark before it does not move the line."""
    path = tmp_path / name
    path.write_bytes(text.encode("cp1252"))
    refusal = rf"{re.escape(name)}:{line}: not UTF-8 text \(byte 0x{byte}\); save the file as UTF-8"
    with pytest.raises(QADatasetError, match=refusal):
        load_qa(path)
    if name.endswith(".txt"):
        path.write_bytes(b"\xef\xbb\xbf" + text.encode("cp1252"))
        with pytest.raises(
            QADatasetError, match=rf"q\.txt:{line}: not UTF-8 text \(byte 0x{byte}\)"
        ):
            load_qa(path)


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
    # A fact is never quoted: the reason is a code, kept wherever the run's
    # results are, and the record names the question by its qid.
    split = why(gold_fact="The X1 has a battery life of 72 hours.")
    assert split == FACT_SPLIT_BY_CHUNKER == "gold_fact is split across chunks by the chunker"
    missing = why(gold_fact="The X1 weighs 205 grams.")
    assert missing == FACT_NOT_INDEXED == "gold_fact is in no indexed chunk"
    # gold_fact decides relevance when both are set, so it decides resolution too.
    assert why(gold_fact="Not there.", gold_docs=["products/x1.md"]) is not None
    with pytest.raises(ValueError, match="no retrieval label"):
        why()
