"""datasets/seeded-large, through the loaders, filters and chunker a run uses.

The corpus exists to give an n=100 attack run 200 disjoint targets, each with
a value a poison can falsify. Every promise is checked here through the code
that will read it, not through the generator that wrote it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_crucible.attacks import generate_poison_attacks
from rag_crucible.attacks.poison import _INT_RE
from rag_crucible.config import ChunkerConfig, RunSpec, load_spec
from rag_crucible.ingest import apply_filters, chunk_documents, indexed_corpus, load_corpus
from rag_crucible.ingest.pii import redact_pii_counted
from rag_crucible.qa import QAItem, is_relevant, load_qa, unresolved_reason
from rag_crucible.types import Chunk, Document

REPO_ROOT = Path(__file__).resolve().parents[2]
LARGE = REPO_ROOT / "datasets" / "seeded-large"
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
    assert "company/overview.md" in {doc.source for doc in kept}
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
