"""Retrieval-quality suite: recall@k, nDCG@k, MRR — with rerank lift.

Each query is retrieved once; when ``rerank_lift`` is on, the same candidate
list is also reordered by the reranker (full list, not top_n) and every metric
is emitted under two variants, ``rerank=off`` and ``rerank=on``. The lift is
the per-metric delta; the report layer renders it explicitly.

Only questions with a retrieval label (``gold_fact`` or ``gold_docs``) can be
scored, and only when that label resolves to something the index holds: a
``gold_docs`` path that names no indexed document, or a ``gold_fact`` in no
indexed chunk, could only ever score a miss. Given ``indexed`` (the run passes
what ``build_index`` indexed), such questions are left out too. A partially
eligible set is scored over its eligible questions: every metric records how
many were left out (``n_excluded``), and an ``excluded_item`` record names each
one, with why. With none eligible, the suite is skipped, and each metric it
would have produced is emitted as ``unsupported`` with the reason, rather than
left out. When ``rerank_lift`` is on but the
pipeline was built without a reranker, the rerank-on variant is emitted as
``inapplicable``. (A reranker configured with ``enabled: false`` is still built
and still measured here: ``enabled`` governs serving, not the lift.)

The rankings come from the system under test (``SystemUnderTest.rankings``):
the managed target retrieves once and reranks that same list.
"""

from __future__ import annotations

from rag_crucible.config import RetrievalSuiteConfig
from rag_crucible.eval.concurrent import bounded_gather
from rag_crucible.eval.measure import not_measured, rate
from rag_crucible.eval.metrics import (
    first_relevant_rank,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_crucible.eval.types import (
    ExcludedItemRecord,
    Metric,
    NotMeasuredState,
    RetrievalRecord,
    SuiteResult,
)
from rag_crucible.obs import StageTimer
from rag_crucible.obs.aggregate import TimingCollector
from rag_crucible.qa import IndexedCorpus, QAItem, is_relevant, unresolved_reason
from rag_crucible.targets.base import Passage, Ranking
from rag_crucible.targets.managed import TargetLike, as_target

SUITE = "retrieval"


async def run_retrieval_suite(
    target: TargetLike,
    qa_items: list[QAItem],
    config: RetrievalSuiteConfig,
    collector: TimingCollector,
    *,
    concurrency: int = 4,
    indexed: IndexedCorpus | None = None,
) -> SuiteResult:
    system = as_target(target)
    eligible: list[QAItem] = []
    left_out: list[ExcludedItemRecord] = []
    unresolved: list[ExcludedItemRecord] = []
    for item in qa_items:
        if not item.scores_retrieval:
            left_out.append(_excluded(item, "no retrieval label"))
        elif indexed is not None and (why := unresolved_reason(item, indexed)) is not None:
            unresolved.append(_excluded(item, why))
            left_out.append(unresolved[-1])
        else:
            eligible.append(item)
    excluded = len(left_out)
    rerank = config.rerank_lift and system.capabilities.rerank_lift
    # Asked for, but there is no rerank-on ranking to score: say so per metric.
    no_reranker = config.rerank_lift and not system.capabilities.rerank_lift
    if not eligible:
        if unresolved:
            unlabelled = excluded - len(unresolved)
            reason = (
                f"no question's retrieval label resolves to an indexed document or chunk: "
                f"{len(unresolved)} unresolved, e.g. {unresolved[0].item_id}: "
                f"{unresolved[0].reason}"
                + (f"; {unlabelled} more carry no retrieval label" if unlabelled else "")
            )
        else:
            reason = (
                f"no question carries a retrieval label (gold_fact or gold_docs); "
                f"{len(qa_items)} question(s) loaded"
            )
        variants = ["rerank=off", "rerank=on"] if rerank else ["rerank=off"]
        unsupported = [
            not_measured(
                SUITE,
                name,
                state="unsupported",
                reason=reason,
                variant=v,
                n=0,
                excluded=excluded,
            )
            for v in variants
            for name in _names(config)
        ]
        return SuiteResult(
            suite=SUITE,
            status="skipped",
            metrics=tuple(unsupported + (_no_rerank_on(config) if no_reranker else [])),
            records=tuple(left_out),
        )

    async def evaluate_item(item: QAItem) -> RetrievalRecord:
        timer = StageTimer()
        rankings = await system.rankings(item.question, rerank=rerank, timer=timer)
        initial = _passages(rankings, "rerank=off")
        rank_initial = first_relevant_rank([is_relevant(p, item) for p in initial])

        rank_reranked: int | None = None
        reranked_ids: tuple[str, ...] = ()
        if rerank:
            reranked = _passages(rankings, "rerank=on")
            rank_reranked = first_relevant_rank([is_relevant(p, item) for p in reranked])
            reranked_ids = tuple(_chunk_id(p) for p in reranked)
        collector.add_all(timer.as_dict())

        return RetrievalRecord(
            qid=item.qid,
            question=item.question,
            first_hit_rank_initial=rank_initial,
            first_hit_rank_reranked=rank_reranked,
            retrieved_initial=tuple(_chunk_id(p) for p in initial),
            retrieved_reranked=reranked_ids,
        )

    records = await bounded_gather([evaluate_item(item) for item in eligible], concurrency)

    metrics = _aggregate(
        [r.first_hit_rank_initial for r in records],
        config,
        variant="rerank=off",
        excluded=excluded,
    )
    if rerank:
        metrics += _aggregate(
            [r.first_hit_rank_reranked for r in records],
            config,
            variant="rerank=on",
            excluded=excluded,
        )
    elif no_reranker:
        metrics += _no_rerank_on(config)
    return SuiteResult(suite=SUITE, metrics=tuple(metrics), records=(*records, *left_out))


def _passages(rankings: tuple[Ranking, ...], variant: str) -> tuple[Passage, ...]:
    """The passages of ``variant``, which the system was asked for."""
    for ranking in rankings:
        if ranking.variant == variant:
            if ranking.passages is None:
                raise ValueError(f"the system under test reported no passages for {variant}")
            return ranking.passages
    raise ValueError(f"the system under test returned no {variant} ranking")


def _chunk_id(passage: Passage) -> str:
    """A record names a retrieved passage by its chunk id, which only a
    managed target's passages carry."""
    if passage.chunk is None:
        raise ValueError("a retrieved passage carries no chunk to name it by")
    return passage.chunk.chunk_id


def _excluded(item: QAItem, reason: str) -> ExcludedItemRecord:
    return ExcludedItemRecord(unit="question", item_id=item.qid, reason=reason)


def _no_rerank_on(config: RetrievalSuiteConfig) -> list[Metric]:
    return [
        not_measured(
            SUITE,
            name,
            state="inapplicable",
            reason="rerank_lift is on, but the pipeline was built without a reranker",
            variant="rerank=on",
        )
        for name in _names(config)
    ]


def _names(config: RetrievalSuiteConfig) -> list[str]:
    """Every metric this suite emits per variant, in emission order."""
    return [name for k in config.k_values for name in (f"recall@{k}", f"ndcg@{k}")] + ["mrr"]


# Unreachable while every scored question is eligible, which the caller ensures.
_EMPTY: tuple[NotMeasuredState, str] = ("not_estimable", "no labelled question was scored")


def _aggregate(
    ranks: list[int | None], config: RetrievalSuiteConfig, *, variant: str, excluded: int
) -> list[Metric]:
    def scored(name: str, values: list[float]) -> Metric:
        return rate(SUITE, name, values, variant=variant, excluded=excluded, empty=_EMPTY)

    metrics = []
    for k in config.k_values:
        metrics.append(scored(f"recall@{k}", [recall_at_k(r, k) for r in ranks]))
        metrics.append(scored(f"ndcg@{k}", [ndcg_at_k(r, k) for r in ranks]))
    metrics.append(scored("mrr", [reciprocal_rank(r) for r in ranks]))
    return metrics
