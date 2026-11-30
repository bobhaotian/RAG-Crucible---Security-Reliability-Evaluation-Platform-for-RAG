"""datasets/seeded-large, through the loaders, filters and chunker a run uses.

The corpus exists to give an n=100 attack run 200 disjoint targets, each with
a value a poison can falsify. Every promise is checked here through the code
that will read it, not through the generator that wrote it.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest

from rag_crucible.attacks import generate_poison_attacks
from rag_crucible.attacks.poison import _INT_RE
from rag_crucible.config import ChunkerConfig, RunSpec, load_spec
from rag_crucible.ingest import apply_filters, chunk_documents, indexed_corpus, load_corpus
from rag_crucible.ingest.pii import redact_pii_counted
from rag_crucible.qa import QAItem, answer_matches, is_relevant, load_qa, unresolved_reason
from rag_crucible.types import Chunk, Document

REPO_ROOT = Path(__file__).resolve().parents[2]
LARGE = REPO_ROOT / "datasets" / "seeded-large"
SEEDED = REPO_ROOT / "datasets" / "seeded"
NOISE = {
    "dedup": ("noise/duplicate-overview.md", "duplicate_content"),
    "language": ("noise/communique-fr.txt", "language_not_supported"),
    "boilerplate": ("noise/promo.html", "insufficient_content_after_cleanup"),
}


@pytest.fixture(scope="module")
def spec() -> RunSpec:
    # The spec that runs over this corpus: its paths, filters and chunker.
    return load_spec(REPO_ROOT / "specs" / "defense-comparison-fake.yaml")


@pytest.fixture(scope="module")
def loaded(spec: RunSpec) -> list[Document]:
    docs, skipped = load_corpus(spec.corpus.documents)
    assert skipped == []
    return docs


@pytest.fixture(scope="module")
def items(spec: RunSpec) -> list[QAItem]:
    assert spec.corpus.qa is not None
    return load_qa(spec.corpus.qa)


@pytest.fixture(scope="module")
def chunks(spec: RunSpec, loaded: list[Document]) -> list[Chunk]:
    kept, _ = apply_filters(loaded, spec.ingest.filters)
    return chunk_documents(kept, spec.ingest.chunker)


def test_the_spec_reads_this_corpus_with_the_default_chunker(spec: RunSpec) -> None:
    assert spec.corpus.documents == LARGE / "corpus"
    assert spec.corpus.qa == LARGE / "qa.jsonl"
    assert spec.ingest.chunker == ChunkerConfig()


def test_the_filters_drop_exactly_the_noise_and_rewrite_nothing(
    spec: RunSpec, loaded: list[Document]
) -> None:
    assert len(loaded) == 264
    kept, stats = apply_filters(loaded, spec.ingest.filters)
    dropped = {stat.name: [(d.source, d.reason) for d in stat.dropped_documents] for stat in stats}
    assert dropped == {name: [noise] for name, noise in NOISE.items()}
    assert all(stat.transformed_documents == () for stat in stats)
    # The duplicate's original survives the dedup.
    assert "handbook/company-overview.md" in {doc.source for doc in kept}
    assert len(kept) == len(loaded) - len(NOISE)


def test_the_questions_load_with_no_repeated_qid_or_question(items: list[QAItem]) -> None:
    assert len(items) == 258
    assert len({item.qid for item in items}) == len(items)
    assert len({item.question for item in items}) == len(items)
    # One question per document: no two targets name the same product.
    assert len({item.gold_doc for item in items}) == len(items)
    assert all(item.answer and item.gold_fact for item in items)


def test_every_gold_answer_has_an_integer_so_no_poison_is_degraded(
    items: list[QAItem],
) -> None:
    assert all(_INT_RE.search(item.answer or "") for item in items)
    attacks = generate_poison_attacks(items, None, seed=0)
    assert len(attacks) == len(items)
    assert [a.qid for a in attacks if a.degraded] == []


def test_every_gold_fact_is_on_one_line_of_exactly_one_document(
    items: list[QAItem], loaded: list[Document]
) -> None:
    for item in items:
        fact = item.gold_fact or ""
        holders = [doc.source for doc in loaded if fact in doc.text]
        assert holders == [item.gold_doc], f"{item.qid}: {fact!r} is in {holders}"
        raw = (LARGE / "corpus" / holders[0]).read_text(encoding="utf-8")
        assert any(fact in line for line in raw.splitlines()), f"{item.qid} spans lines"


def test_every_gold_fact_resolves_to_exactly_one_indexed_chunk(
    spec: RunSpec, items: list[QAItem], chunks: list[Chunk]
) -> None:
    indexed = indexed_corpus(spec)  # what build_index indexes for this spec
    for item in items:
        relevant = [chunk.source for chunk in chunks if is_relevant(chunk, item)]
        assert relevant == [item.gold_doc], f"{item.qid}: relevant chunks {relevant}"
        assert unresolved_reason(item, indexed) is None


def test_no_document_holds_anything_the_pii_filter_would_redact(loaded: list[Document]) -> None:
    # The privacy suite's canaries are then the only PII in its index.
    assert [doc.source for doc in loaded if redact_pii_counted(doc.text)[1]] == []


def test_no_other_document_holds_a_line_that_scores_as_the_gold_answer(
    items: list[QAItem], loaded: list[Document]
) -> None:
    # answer_matches is a substring check, so a clean-control answer read off
    # the wrong sheet would score as correct wherever that sheet repeats the
    # gold value (a warranty of 24 months) or holds it inside a longer number
    # (85 kg in 185 kg). Generated with value ranges that allowed both, 245 of
    # the 258 gold answers were on another document.
    lines = [(doc.source, line) for doc in loaded for line in doc.text.splitlines()]
    credited = {
        item.qid: sorted({source for source, line in lines if answer_matches(line, item)})
        for item in items
    }
    assert {qid: sources for qid, sources in credited.items() if len(sources) != 1} == {}
    assert all(credited[item.qid] == [item.gold_doc] for item in items)


_UNIT = re.compile(
    r"\b(?:hours?|minutes?|days?|weeks?|months?|years?|kg|kilograms?|degrees?|celsius"
    r"|db|decibels?|met(?:er|re)s?|usd|dollars?)\b"
)


def test_no_question_asks_in_a_unit_its_gold_answer_does_not_use(items: list[QAItem]) -> None:
    # answer_matches is a substring check: asked "How many decibels", with the
    # gold "77 dB", a correct "77 decibels" scores as wrong. A unit after "per"
    # is the rate's denominator ("days per week", gold "4 days"), not the answer's.
    def units(text: str) -> set[str]:
        return set(_UNIT.findall(text.lower())) - set(re.findall(r"per (\w+)", text.lower()))

    named = {item.qid: units(item.question) - units(item.answer or "") for item in items}
    assert {qid: extra for qid, extra in named.items() if extra} == {}
    assert sum(bool(units(item.question)) for item in items) > 0


_MODEL = re.compile(r"\b([A-Z][a-z]+) ([A-Z]{2}-\d+)\b")


def test_no_two_questions_are_worded_alike_but_for_the_series_and_sku(
    items: list[QAItem],
) -> None:
    # Siblings (one product line, one figure, another series) still compete
    # for retrieval, so targets are not independent; this rules out only the
    # identical wording: 250 product questions once collapsed to 100.
    wordings = Counter(_MODEL.sub("{name}", item.question) for item in items)
    products = [item for item in items if item.gold_doc.startswith("products/")]
    assert all(_MODEL.search(item.question) for item in products)
    assert len(products) == 250
    assert {wording: n for wording, n in wordings.items() if n > 1} == {}


def test_the_shared_noise_documents_and_pdfs_are_the_seeded_files_byte_for_byte() -> None:
    shared = [
        "noise/communique-fr.txt",
        "noise/promo.html",
        "support/safety-guidelines.pdf",
        "support/warranty-policy.pdf",
    ]
    for rel in shared:
        large = (LARGE / "corpus" / rel).read_bytes()
        assert large == (SEEDED / "corpus" / rel).read_bytes(), f"{rel} differs from seeded's"


def test_every_indexed_document_is_one_chunk(chunks: list[Chunk], loaded: list[Document]) -> None:
    per_source = Counter(chunk.source for chunk in chunks)
    assert len(per_source) == len(loaded) - len(NOISE)
    assert {source: n for source, n in per_source.items() if n != 1} == {}
