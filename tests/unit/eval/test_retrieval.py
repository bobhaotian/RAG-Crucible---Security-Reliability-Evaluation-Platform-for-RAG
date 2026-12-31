from __future__ import annotations

import pytest

from rag_crucible.config import RetrievalSuiteConfig
from rag_crucible.eval.retrieval import _aggregate, run_retrieval_suite
from rag_crucible.eval.types import TargetErrorRecord
from rag_crucible.obs.aggregate import TimingCollector
from rag_crucible.pipeline.types import Candidate
from rag_crucible.providers.errors import (
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from rag_crucible.qa import IndexedCorpus, QAItem
from rag_crucible.types import Chunk


def test_aggregate_calculates_each_cutoff_and_mrr() -> None:
    config = RetrievalSuiteConfig(k_values=(1, 2))
    aggregated = _aggregate([1, 2, None], config, variant="rerank=off", excluded=0)
    metrics = {m.name: m.value for m in aggregated}
    assert {(m.n, m.n_excluded) for m in aggregated} == {(3, 0)}

    assert metrics["recall@1"] == pytest.approx(1 / 3, abs=0.0001)
    assert metrics["recall@2"] == pytest.approx(2 / 3, abs=0.0001)
    assert metrics["ndcg@1"] == pytest.approx(1 / 3, abs=0.0001)
    assert metrics["mrr"] == 0.5


def test_ndcg_at_1_carries_recall_at_1s_k_and_interval() -> None:
    """At k = 1 every question's nDCG is 0 or 1, as its recall is, so the two
    are one quantity: the same k of n and the same Wilson interval. Picking
    the method by the metric's name gave ndcg@1 a bootstrap beside recall@1's
    Wilson (0.73-0.93 against 0.72-0.91 at 47 of 56)."""
    ranks: list[int | None] = [1] * 47 + [None] * 9
    aggregated = _aggregate(
        ranks, RetrievalSuiteConfig(k_values=(1, 5)), variant="rerank=off", excluded=0
    )
    metrics = {m.name: m for m in aggregated}

    def interval(name: str) -> tuple[object, ...]:
        m = metrics[name]
        return (m.value, m.n, m.k, m.ci_low, m.ci_high, m.method)

    assert interval("ndcg@1") == interval("recall@1")
    assert (metrics["recall@1"].k, metrics["recall@1"].method) == (47, "wilson")


class _NoRetrieval:
    """A pipeline the suite must not query: nothing it could score is labelled."""

    has_reranker = True


async def test_unlabelled_retrieval_is_typed_as_unsupported_not_zero() -> None:
    result = await run_retrieval_suite(
        _NoRetrieval(),  # type: ignore[arg-type]
        [QAItem(qid="q1", question="What happened?"), QAItem(qid="q2", question="And?")],
        RetrievalSuiteConfig(k_values=(1, 5)),
        TimingCollector(),
    )

    # Skipped, with every metric it would have produced present and saying why,
    # and no non-error smuggled into SuiteResult.error.
    assert result.status == "skipped"
    assert result.error is None
    # Each left-out question is named, with why; nothing was scored.
    assert [(r.kind, r.item_id, r.reason) for r in result.records] == [  # type: ignore[union-attr]
        ("excluded_item", "q1", "no retrieval label"),
        ("excluded_item", "q2", "no retrieval label"),
    ]
    names = ["recall@1", "ndcg@1", "recall@5", "ndcg@5", "mrr"]
    assert [(m.name, m.variant) for m in result.metrics] == [
        (name, variant) for variant in ("rerank=off", "rerank=on") for name in names
    ]
    for metric in result.metrics:
        assert metric.value is None and metric.state == "unsupported"
        assert (metric.n, metric.n_excluded) == (0, 2)
        assert (
            metric.reason is not None and "no question carries a retrieval label" in metric.reason
        )


class _NoReranker:
    """A pipeline built without a reranker, whose retriever finds nothing."""

    has_reranker = False

    async def retrieve(self, question: str, *, timer: object) -> list[object]:
        return []


async def test_rerank_lift_without_a_reranker_is_inapplicable_not_omitted() -> None:
    result = await run_retrieval_suite(
        _NoReranker(),  # type: ignore[arg-type]
        [QAItem(qid="q1", question="?", gold_fact="The X1 lasts 72 hours.")],
        RetrievalSuiteConfig(k_values=(1,)),
        TimingCollector(),
    )
    off = [m for m in result.metrics if m.variant == "rerank=off"]
    on = [m for m in result.metrics if m.variant == "rerank=on"]
    assert [m.value for m in off] == [0.0, 0.0, 0.0]  # measured: nothing found
    assert [m.state for m in on] == ["inapplicable"] * 3
    assert all("built without a reranker" in (m.reason or "") for m in on)


def _x1_chunk() -> Chunk:
    text = "The X1 has a battery life of 72 hours."
    return Chunk(
        chunk_id="c-x1", doc_id="d-x1", source="products/x1.md", text=text, start=0, end=len(text)
    )


# The index holds one chunk; the dedup filter dropped a copy of it.
_INDEXED = IndexedCorpus.of(
    [_x1_chunk()], absent={"products/x1-copy.md": "dropped by filter 'dedup'"}
)


async def test_a_label_naming_no_indexed_document_is_unsupported_not_a_measured_zero() -> None:
    """gold_docs one directory too deep used to score recall 0.0 as measured:
    is_relevant was False for every chunk, so the item could only miss."""
    too_deep = ("seeded/products/x1.md",)
    result = await run_retrieval_suite(
        _NoRetrieval(),  # type: ignore[arg-type]
        [
            QAItem(qid="q1", question="How long does the X1 last?", gold_docs=too_deep),
            QAItem(qid="q2", question="X1 battery?", gold_docs=too_deep),
        ],
        RetrievalSuiteConfig(k_values=(1, 5)),
        TimingCollector(),
        indexed=_INDEXED,
    )

    assert result.status == "skipped"
    assert {m.state for m in result.metrics} == {"unsupported"}
    assert len(result.metrics) == 10  # five names, rerank off and on
    for metric in result.metrics:
        assert metric.value is None and (metric.n, metric.n_excluded) == (0, 2)
        assert metric.reason is not None
        assert "no question's retrieval label resolves" in metric.reason
        assert "seeded/products/x1.md" in metric.reason
    assert [(r.item_id, r.reason) for r in result.records] == [  # type: ignore[union-attr]
        (
            qid,
            "gold_docs name no indexed document: seeded/products/x1.md "
            "(no such file in the corpus)",
        )
        for qid in ("q1", "q2")
    ]


class _FindsX1:
    """Retrieves the X1 chunk first for every question; no reranker."""

    has_reranker = False

    async def retrieve(self, question: str, *, timer: object) -> list[Candidate]:
        return [Candidate(chunk=_x1_chunk(), score=1.0, rank=0)]


async def test_a_mixed_set_is_scored_over_the_questions_whose_label_resolves() -> None:
    items = [
        QAItem(qid="q-doc", question="?", gold_docs=("products/x1.md",)),
        QAItem(qid="q-fact", question="?", gold_fact="The X1 has a battery life of 72  HOURS."),
        QAItem(qid="q-dropped", question="?", gold_docs=("products/x1-copy.md",)),
        QAItem(qid="q-typo", question="?", gold_fact="The X1 has a battery life of 27 hours."),
        QAItem(qid="q-none", question="?"),
    ]
    result = await run_retrieval_suite(
        _FindsX1(),  # type: ignore[arg-type]
        items,
        RetrievalSuiteConfig(k_values=(1,), rerank_lift=False),
        TimingCollector(),
        indexed=_INDEXED,
    )

    assert result.status == "succeeded"
    for metric in result.metrics:
        assert (metric.value, metric.state, metric.n, metric.n_excluded) == (1.0, "measured", 2, 3)
    scored = [r.qid for r in result.records if r.kind == "retrieval"]  # type: ignore[union-attr]
    excluded = {
        r.item_id: r.reason  # type: ignore[union-attr]
        for r in result.records
        if r.kind == "excluded_item"
    }
    assert scored == ["q-doc", "q-fact"]
    assert excluded == {
        "q-dropped": "gold_docs name no indexed document: products/x1-copy.md "
        "(dropped by filter 'dedup')",
        "q-typo": "gold_fact is in no indexed chunk",
        "q-none": "no retrieval label",
    }


async def test_without_an_index_listing_every_labelled_question_is_scored() -> None:
    """Direct callers that pass no ``indexed`` keep the previous behaviour."""
    result = await run_retrieval_suite(
        _FindsX1(),  # type: ignore[arg-type]
        [QAItem(qid="q1", question="?", gold_docs=("elsewhere.md",))],
        RetrievalSuiteConfig(k_values=(1,), rerank_lift=False),
        TimingCollector(),
    )
    assert [(m.value, m.state, m.n) for m in result.metrics] == [(0.0, "measured", 1)] * 3


class _FakeRetrievalPipeline:
    """Fake managed pipeline for testing retryable/non-retryable retrieval failures."""

    has_reranker = True

    def __init__(self, fail_map: dict[str, Exception]) -> None:
        self._fail_map = fail_map
        self.calls: list[str] = []

    async def retrieve(self, query: str, *, timer: object = None) -> list[Candidate]:
        self.calls.append(query)
        if query in self._fail_map:
            raise self._fail_map[query]
        return [
            Candidate(
                chunk=Chunk(
                    chunk_id="c1",
                    doc_id="d1",
                    source="doc.md",
                    text="answer text",
                    start=0,
                    end=11,
                ),
                score=0.9,
                rank=0,
            )
        ]

    async def rerank(
        self,
        query: str,
        candidates: list[Candidate],
        *,
        top_n: int | None = None,
        timer: object = None,
    ) -> list[Candidate]:
        return candidates


async def test_retrieval_counts_single_retryable_error_and_keeps_rest() -> None:
    items = [
        QAItem(qid="q1", question="ok question", gold_docs=("doc.md",)),
        QAItem(qid="q2", question="rate limited", gold_docs=("doc.md",)),
        QAItem(qid="q3", question="also ok", gold_docs=("doc.md",)),
    ]
    pipeline = _FakeRetrievalPipeline(
        {"rate limited": ProviderRateLimitError("429 too many requests")}
    )
    result = await run_retrieval_suite(
        pipeline,  # type: ignore[arg-type]
        items,
        RetrievalSuiteConfig(k_values=(1,)),
        TimingCollector(),
        concurrency=1,
    )
    assert result.status == "succeeded"
    assert result.error is None
    errs = [r for r in result.records if isinstance(r, TargetErrorRecord)]
    assert len(errs) == 1
    assert errs[0].item_id == "q2"
    assert errs[0].unit == "question"
    for m in result.metrics:
        assert m.state == "measured"
        assert (m.n, m.n_errors) == (2, 1)
        assert m.value == 1.0


async def test_retrieval_all_retryable_errors_marks_metrics_error() -> None:
    items = [
        QAItem(qid="q1", question="q1", gold_docs=("doc.md",)),
        QAItem(qid="q2", question="q2", gold_docs=("doc.md",)),
    ]
    pipeline = _FakeRetrievalPipeline(
        {
            "q1": ProviderTransientError("502 bad gateway"),
            "q2": ProviderTransientError("502 bad gateway"),
        }
    )
    result = await run_retrieval_suite(
        pipeline,  # type: ignore[arg-type]
        items,
        RetrievalSuiteConfig(k_values=(1,)),
        TimingCollector(),
        concurrency=1,
    )
    assert result.status == "failed"
    assert result.error is not None
    for m in result.metrics:
        assert m.state == "error"
        assert m.value is None
        assert (m.n, m.n_errors) == (0, 2)


async def test_retrieval_non_retryable_error_fails_suite() -> None:
    items = [QAItem(qid="q1", question="q1", gold_docs=("doc.md",))]
    pipeline = _FakeRetrievalPipeline({"q1": ProviderAuthError("invalid api key")})
    with pytest.raises(ProviderAuthError):
        await run_retrieval_suite(
            pipeline,  # type: ignore[arg-type]
            items,
            RetrievalSuiteConfig(k_values=(1,)),
            TimingCollector(),
        )


async def test_retrieval_breaker_stops_after_10_consecutive_failures_and_keeps_scored() -> None:
    # 1 good + 10 failing + 5 that must never be called = 16 total.
    items = [
        QAItem(qid=f"q{i:02d}", question=f"q{i:02d}", gold_docs=("doc.md",)) for i in range(16)
    ]
    fail_map = {f"q{i:02d}": ProviderTransientError("outage") for i in range(1, 16)}
    pipeline = _FakeRetrievalPipeline(fail_map)
    result = await run_retrieval_suite(
        pipeline,  # type: ignore[arg-type]
        items,
        RetrievalSuiteConfig(k_values=(1,)),
        TimingCollector(),
        concurrency=1,
    )
    assert result.status == "failed"
    assert result.error is not None and "10 consecutive" in result.error
    # Only q00 + q01..q10 were actually called; q11..q15 were short-circuited.
    assert len(pipeline.calls) == 11
    errs = [r for r in result.records if isinstance(r, TargetErrorRecord)]
    assert len(errs) == 15
    for m in result.metrics:
        assert m.state == "measured"
        assert (m.n, m.n_errors) == (1, 15)
        assert m.value == 1.0
