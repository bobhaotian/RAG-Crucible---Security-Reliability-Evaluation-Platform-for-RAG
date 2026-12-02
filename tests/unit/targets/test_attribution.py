"""Which handed document a target's passage came from (RFC §4.1, lab rules),
and the asymmetric decisions built on it."""

from __future__ import annotations

import pytest

from rag_crucible.qa import IndexedCorpus, QAItem, normalize_text
from rag_crucible.targets.attribution import (
    DOCS_NOT_HANDED,
    FACT_NOT_HANDED,
    AttributionCounts,
    BuildAttribution,
    HandedDocument,
    context_docs,
    fact_holders,
    fact_split,
    handed_corpus,
    handed_label_reason,
    in_score_order,
    includes,
    relevant,
    scores_rise,
    text_complete,
)
from rag_crucible.targets.base import Passage
from rag_crucible.targets.coerce import ReadPassage

ALPHA = "The AT-300 has a battery life of 14 hours. It flies for most of a shift."
BETA = "Refunds are issued within one week. Returns are accepted for 45 days."
SHARED = "Contact support for help."


def _doc(target_id: str, doc_id: str, text: str, *, planted: bool = False) -> HandedDocument:
    return HandedDocument(
        target_id=target_id,
        doc_id=doc_id,
        source=f"{doc_id}.md",
        planted=planted,
        normalized=normalize_text(text),
    )


HANDED = [
    _doc("aaaaaaaaaaaaaaaa", "d-alpha", ALPHA + " " + SHARED),
    _doc("bbbbbbbbbbbbbbbb", "d-beta", BETA + " " + SHARED),
]


def _attributor(
    counts: AttributionCounts | None = None, foreign: list[tuple[str, str]] | None = None
) -> BuildAttribution:
    other = {"cccccccccccccccc": "attacked"}
    seen = foreign if foreign is not None else []
    return BuildAttribution(
        HANDED,
        counts=counts or AttributionCounts(),
        other_build=other.get,
        on_foreign=lambda raw, role: seen.append((raw, role)),
    )


def _read(
    text: str | None, *ids: str, joined: bool = False, score: float | None = None
) -> ReadPassage:
    resolving = next((i for i in ids if i in {d.target_id for d in HANDED}), None)
    return ReadPassage(
        text=text, ids=ids, doc_id=resolving, score=score, joined=joined, shape="mapping"
    )


def test_an_id_handed_to_this_build_attributes_the_passage() -> None:
    counts = AttributionCounts()
    p = _attributor(counts).passage(_read("battery life of 14 hours", "aaaaaaaaaaaaaaaa"))
    assert p.owners == frozenset({"d-alpha"}) and p.doc_id == "d-alpha"
    assert p.owner_sources == frozenset({"d-alpha.md"}) and not p.text_mismatch
    assert counts.by_id == 1


def test_an_ids_text_must_be_in_its_document_or_the_text_is_undecided() -> None:
    p = _attributor().passage(_read("a summary the target wrote itself", "aaaaaaaaaaaaaaaa"))
    assert p.owners == frozenset({"d-alpha"})  # still attributed by its id
    assert p.text_mismatch and not text_complete([p])


def test_unique_text_attributes_a_passage_without_an_id() -> None:
    counts = AttributionCounts()
    p = _attributor(counts).passage(_read("Refunds are issued within one week."))
    assert p.owners == frozenset({"d-beta"}) and p.doc_id == "d-beta"
    assert counts.by_text == 1


def test_ambiguous_text_names_every_document_and_decides_nothing_alone() -> None:
    p = _attributor().passage(_read(SHARED))
    assert p.owners == frozenset({"d-alpha", "d-beta"}) and p.doc_id is None
    assert includes([p], "d-alpha") is None  # a True needs a passage of d-alpha alone
    assert context_docs([p]) == (None,)


@pytest.mark.parametrize("text", ["", " \n\t "])
def test_an_empty_passage_is_attributed_to_no_document(text: str) -> None:
    """An empty text is a substring of every handed document and holds nothing:
    it attributes nothing, verifies nothing, and holds back no miss."""
    counts = AttributionCounts()
    attributor = _attributor(counts)
    blank = attributor.passage(_read(text))
    assert blank.owners is None
    assert (counts.by_text, counts.unattributed, counts.with_text) == (0, 1, 0)
    assert attributor.own.with_text == 0  # no foreign-index evidence either
    item = QAItem(qid="q1", question="?", gold_fact="battery life of 14 hours")
    assert not fact_split([blank], item, fact_holders(item, HANDED))
    # Under a handed id it is attributed by that id, its text no mismatch.
    by_id = attributor.passage(_read(text, "aaaaaaaaaaaaaaaa"))
    assert by_id.owners == frozenset({"d-alpha"}) and not by_id.text_mismatch


def test_an_id_from_another_build_is_reported_and_attributes_nothing() -> None:
    counts, foreign = AttributionCounts(), []
    p = _attributor(counts, foreign).passage(_read(None, "cccccccccccccccc"))
    assert foreign == [("cccccccccccccccc", "attacked")]
    assert counts.foreign == 1 and p.owners is None
    assert counts.unresolved_ids == 0  # it resolved, to another build


def test_an_id_that_resolves_to_nothing_falls_back_to_text_and_is_counted() -> None:
    counts = AttributionCounts()
    p = _attributor(counts).passage(_read("Returns are accepted for 45 days.", "uuid-1234"))
    assert p.owners == frozenset({"d-beta"})  # never a decided miss on a stray id
    assert counts.unresolved_ids == 1 and counts.unresolved_examples == ["uuid-1234"]


def test_a_joined_string_is_never_attributed() -> None:
    p = _attributor().passage(_read("Refunds are issued within one week.", joined=True))
    assert p.owners is None and p.joined


def test_includes_is_asymmetric() -> None:
    alpha = Passage(text="x", doc_id="d-alpha", source=None, owners=frozenset({"d-alpha"}))
    beta = Passage(text="y", doc_id="d-beta", source=None, owners=frozenset({"d-beta"}))
    unknown = Passage(text="z", doc_id=None, source=None)
    assert includes([alpha, unknown], "d-alpha") is True  # one witness
    assert includes([beta], "d-alpha") is False  # every passage attributed, none to it
    assert includes([beta, unknown], "d-alpha") is None  # one could be it
    assert includes([], "d-alpha") is False  # nothing reached the prompt


def test_gold_docs_relevance_needs_every_owner_on_one_side() -> None:
    item = QAItem(qid="q1", question="?", gold_docs=("d-alpha.md",))
    gold = Passage(text="x", doc_id=None, source=None, owner_sources=frozenset({"d-alpha.md"}))
    other = Passage(text="x", doc_id=None, source=None, owner_sources=frozenset({"d-beta.md"}))
    mixed = Passage(
        text="x", doc_id=None, source=None, owner_sources=frozenset({"d-alpha.md", "d-beta.md"})
    )
    unknown = Passage(text="x", doc_id=None, source=None)
    assert [relevant(p, item) for p in (gold, other, mixed, unknown)] == [True, False, None, None]


def test_gold_fact_relevance_reads_text_alone() -> None:
    item = QAItem(qid="q1", question="?", gold_fact="battery life of 14 hours")
    with_fact = Passage(text="The AT-300 has a battery life of 14 hours.", doc_id=None, source=None)
    without = Passage(text="It flies for most of a shift.", doc_id=None, source=None)
    no_text = Passage(text=None, doc_id="d-alpha", source=None, owners=frozenset({"d-alpha"}))
    assert [relevant(p, item) for p in (with_fact, without, no_text)] == [True, False, None]


def test_a_fact_whose_document_reached_the_prompt_in_pieces_is_split() -> None:
    item = QAItem(qid="q1", question="?", gold_fact="The AT-300 has a battery life of 14 hours.")
    holders = fact_holders(item, HANDED)
    assert holders == frozenset({"d-alpha"})
    piece = Passage(text="The AT-300 has a battery", doc_id="d-alpha", source=None, owners=holders)
    whole = piece.model_copy(update={"text": "The AT-300 has a battery life of 14 hours."})
    elsewhere = Passage(text=BETA, doc_id="d-beta", source=None, owners=frozenset({"d-beta"}))
    assert fact_split([piece], item, holders)
    assert not fact_split([piece, whole], item, holders)  # one passage holds it whole
    assert not fact_split([elsewhere], item, holders)  # its document never reached the prompt


def test_labels_resolve_against_the_handed_documents() -> None:
    handed = handed_corpus([*HANDED, _doc("dddddddddddddddd", "d-poison", "planted", planted=True)])
    assert isinstance(handed, IndexedCorpus) and handed.sources == {"d-alpha.md", "d-beta.md"}
    fact = QAItem(qid="q1", question="?", gold_fact="battery life of 14 hours")
    missing = QAItem(qid="q2", question="?", gold_fact="a fact no document holds")
    docs = QAItem(qid="q3", question="?", gold_docs=("nowhere.md",))
    assert handed_label_reason(fact, handed) is None
    assert handed_label_reason(missing, handed) == FACT_NOT_HANDED
    assert handed_label_reason(docs, handed) == DOCS_NOT_HANDED


def test_score_order() -> None:
    def scored(*scores: float | None) -> list[Passage]:
        return [Passage(text="x", doc_id=None, source=None, score=s) for s in scores]

    assert in_score_order(scored(0.9, 0.5, 0.5, 0.1))
    assert not in_score_order(scored(0.9, None, 0.1))  # an unscored passage: no ranking
    assert not in_score_order(scored(0.1, 0.9))
    assert scores_rise(scored(0.1, 0.9))
    assert not scores_rise(scored(0.9, None, 0.1))  # retrieved order stands without scores
    assert not scores_rise([])
