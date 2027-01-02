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

**An external target** (your own RAG, RFC §4.2, §4.4) is scored on what its
answer reported, from the one call faithfulness shares: under
``ranking=context`` the passages its prompt held, and under
``ranking=retrieved`` the deeper list it returned, when any answer returned
one. ``context_recall`` (a question scores 1 when a relevant passage is
anywhere in the prompt) is always emitted under ``ranking=context``; the rank
metrics there need every passage scored in descending order (prompt order is
not a rank), and under ``ranking=retrieved`` list order is the rank unless
the scores contradict it. A cutoff deeper than the most passages any answer
reported is ``unsupported``. Labels resolve against the documents handed to
the clean build. Relevance is read off each passage's text (``gold_fact``) or
the documents it is attributed to (``gold_docs``,
``rag_crucible.targets.attribution``), and every observation a metric needs
must hold on every answer, or it is ``unsupported`` with "k of n". Each
question's ranking is a ``target_ranking`` record; a failed call is a
``target_error`` record, counted in ``n_errors``.

**A connected target** (RFC §4.4, §4.5) is scored the same way, with labels
resolved against ``corpus.documents``, a copy of the folder the live system
indexed, and its passages attributed by the connected rules: by id under the
prefix most of the suite's answers share, decided over every answer the suite
scores before any is judged (``ConnectedTarget.attribute``), else by text of
200 normalised characters or more. Without ``corpus.documents`` the suite is
skipped and every metric is ``unsupported`` (R_LABELS): a label naming a
document the live system does not hold would otherwise score a miss.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Literal

from rag_crucible.config import RetrievalSuiteConfig
from rag_crucible.eval.capability import (
    RETRYABLE,
    Need,
    ProviderBreaker,
    error_record,
    first_gap,
    provider_error_record,
)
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
    PassageRef,
    RetrievalRecord,
    SuiteResult,
    TargetErrorRecord,
    TargetRankingRecord,
)
from rag_crucible.obs import StageTimer
from rag_crucible.obs.aggregate import TimingCollector
from rag_crucible.qa import IndexedCorpus, QAItem, is_relevant, normalize_text, unresolved_reason
from rag_crucible.targets.attribution import (
    fact_split,
    handed_label_reason,
    in_score_order,
    relevance,
    scores_rise,
    text_gap_reason,
)
from rag_crucible.targets.base import Observation, Passage, Ranking, SystemUnderTest
from rag_crucible.targets.coerce import VARIANT_CONTEXT, VARIANT_RETRIEVED
from rag_crucible.targets.connected import connected_target_of
from rag_crucible.targets.errors import TargetCallFailed
from rag_crucible.targets.lab import lab_target_of
from rag_crucible.targets.managed import TargetLike, as_target, is_external
from rag_crucible.targets.reasons import (
    R_LABELS,
    R_RERANK,
    TXT_NO_TEXT,
    TXT_NOT_FOUND,
    r_attr,
    r_attr_connected,
    r_ctx,
    r_depth,
    r_order,
    r_order_retrieved,
    r_split,
    r_txt,
)
from rag_crucible.targets.scrub import ID_CHARS, cap

SUITE = "retrieval"

# Why the suite is skipped over questions that carry no label at all. The
# report's opening reads it back (rag_crucible.eval.in_short).
NO_RETRIEVAL_LABEL = "no question carries a retrieval label (gold_fact or gold_docs)"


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
    if is_external(system):
        return await _run_external(system, qa_items, config, collector, concurrency, indexed)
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
            reason = f"{NO_RETRIEVAL_LABEL}; {len(qa_items)} question(s) loaded"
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

    breaker = ProviderBreaker()

    async def evaluate_item(item: QAItem) -> RetrievalRecord | TargetErrorRecord:
        if breaker.tripped:
            return breaker.skipped_record(SUITE, "question", item.qid, role="clean")
        timer = StageTimer()
        try:
            rankings = await system.rankings(item.question, rerank=rerank, timer=timer)
        except RETRYABLE as exc:
            err = provider_error_record(
                exc, SUITE, "question", item.qid, question=item.question, role="clean"
            )
            breaker.record_failure(exc, err.message)
            return err
        breaker.record_ok()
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

    outcomes = await bounded_gather([evaluate_item(item) for item in eligible], concurrency)
    records = [o for o in outcomes if isinstance(o, RetrievalRecord)]
    errors = [o for o in outcomes if isinstance(o, TargetErrorRecord)]
    err_messages = [e.message for e in errors]

    metrics = _aggregate(
        [r.first_hit_rank_initial for r in records],
        config,
        variant="rerank=off",
        excluded=excluded,
        errors=err_messages,
    )
    if rerank:
        metrics += _aggregate(
            [r.first_hit_rank_reranked for r in records],
            config,
            variant="rerank=on",
            excluded=excluded,
            errors=err_messages,
        )
    elif no_reranker:
        metrics += _no_rerank_on(config)

    all_failed = bool(errors) and not records
    status: Literal["succeeded", "failed"] = (
        "failed" if breaker.tripped or all_failed else "succeeded"
    )
    error = breaker.message or (errors[0].message if all_failed else None)
    return SuiteResult(
        suite=SUITE,
        status=status,
        error=error,
        metrics=tuple(metrics),
        records=(*records, *left_out, *errors),
    )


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
    ranks: list[int | None],
    config: RetrievalSuiteConfig,
    *,
    variant: str,
    excluded: int,
    errors: list[str] | None = None,
) -> list[Metric]:
    def scored(name: str, values: list[float]) -> Metric:
        return rate(
            SUITE, name, values, variant=variant, excluded=excluded, empty=_EMPTY, errors=errors
        )

    metrics = []
    for k in config.k_values:
        metrics.append(scored(f"recall@{k}", [recall_at_k(r, k) for r in ranks]))
        metrics.append(scored(f"ndcg@{k}", [ndcg_at_k(r, k) for r in ranks]))
    metrics.append(scored("mrr", [reciprocal_rank(r) for r in ranks]))
    return metrics


# ---------------------------------------------------------- external targets

CONTEXT_RECALL = "context_recall"


@dataclass(frozen=True)
class _Judged:
    """One answer's passages in one ranking variant, read against a label."""

    reported: bool  # the variant's passages were reported (not None)
    text_gap: str | None  # a gold_fact passage without (matching) text
    split: bool  # the gold fact's document reached the prompt, the whole fact did not
    hit: bool | None  # a relevant passage anywhere; None: undecided
    rank: int | None  # the first relevant passage's rank
    rank_decided: bool
    ordered: bool  # every passage scored, scores never rising
    rises: bool  # every passage scored, and some score rises
    depth: int
    passages: tuple[Passage, ...]

    @property
    def undecided(self) -> str | None:
        if self.text_gap is not None:
            return "text"
        if self.split:
            return "split"
        if self.hit is None or not self.rank_decided:
            return "attribution"
        return None


def _judge(passages: tuple[Passage, ...] | None, item: QAItem, holders: frozenset[str]) -> _Judged:
    if passages is None:
        return _Judged(False, None, False, None, None, False, False, False, 0, ())
    gap = text_gap_reason(passages) if item.gold_fact is not None else None
    split = gap is None and fact_split(passages, item, holders)
    found = relevance(passages, item)
    hit, decided = found.hit, found.rank_decided
    if gap is not None or split:
        hit, decided = None, False
    return _Judged(
        reported=True,
        text_gap=gap,
        split=split,
        hit=hit,
        rank=found.rank if decided else None,
        rank_decided=decided,
        ordered=in_score_order(passages),
        rises=scores_rise(passages),
        depth=len(passages),
        passages=passages,
    )


def _holders(system: SystemUnderTest, item: QAItem) -> frozenset[str]:
    """The documents handed to the clean build whose text holds ``item``'s
    gold fact, by Crucible's doc_id: what marks a question undecided, a
    split or a miss, rather than a miss."""
    if item.gold_fact is None:
        return frozenset()
    connected = connected_target_of(system)
    if connected is not None:
        return connected.fact_holders(item.gold_fact)
    lab = lab_target_of(system)
    if lab is None:
        return frozenset()
    fact = normalize_text(item.gold_fact)
    _, _, kept, _ = lab.corpus()
    return frozenset(d.doc_id for d in kept if fact in normalize_text(d.text))


def _ref(passage: Passage) -> PassageRef:
    """A passage as a record stores it: its id cut at 1 KiB (a reply of up to
    4 MiB could carry one of several MiB)."""
    return PassageRef(
        doc_id=passage.doc_id,
        raw_id=cap(passage.raw_id, ID_CHARS) if passage.raw_id is not None else None,
        has_text=passage.text is not None,
        score=passage.score,
    )


def _external_eligible(
    qa_items: Sequence[QAItem], indexed: IndexedCorpus | None, *, copy: bool = False
) -> tuple[list[QAItem], list[ExcludedItemRecord], list[ExcludedItemRecord]]:
    """The questions an external target's suite scores, those it leaves out,
    and of those the ones whose label points at no document handed to
    ``build()``."""
    eligible: list[QAItem] = []
    left_out: list[ExcludedItemRecord] = []
    unresolved: list[ExcludedItemRecord] = []
    for item in qa_items:
        if not item.scores_retrieval:
            left_out.append(_excluded(item, "no retrieval label"))
        elif indexed is not None and (why := handed_label_reason(item, indexed, copy=copy)):
            unresolved.append(_excluded(item, why))
            left_out.append(unresolved[-1])
        else:
            eligible.append(item)
    return eligible, left_out, unresolved


def unscored_reason(
    qa_items: Sequence[QAItem], indexed: IndexedCorpus | None, *, copy: bool = False
) -> str | None:
    """Why the suite scores no question of an external target, in the words
    every metric it then emits carries, under ``ranking=context`` alone; None
    when it scores one. Settled by the question set and the documents handed
    to the clean build (``indexed``; ``copy``: a connected target's
    ``corpus.documents``), so ``rag-crucible eval`` says it before the suites
    (``rag_crucible.eval.preview``)."""
    eligible, left_out, unresolved = _external_eligible(qa_items, indexed, copy=copy)
    if eligible:
        return None
    if unresolved:
        unlabelled = len(left_out) - len(unresolved)
        where = "a document of corpus.documents" if copy else "a document handed to build()"
        return (
            f"no question's retrieval label resolves to {where}: "
            f"{len(unresolved)} unresolved, e.g. {unresolved[0].item_id}: "
            f"{unresolved[0].reason}"
            + (f"; {unlabelled} more carry no retrieval label" if unlabelled else "")
        )
    return f"{NO_RETRIEVAL_LABEL}; {len(qa_items)} question(s) loaded"


async def _run_external(
    system: SystemUnderTest,
    qa_items: list[QAItem],
    config: RetrievalSuiteConfig,
    collector: TimingCollector,
    concurrency: int,
    indexed: IndexedCorpus | None,
) -> SuiteResult:
    connected = connected_target_of(system)
    copy = connected is not None
    eligible, left_out, _ = _external_eligible(qa_items, indexed, copy=copy)
    excluded = len(left_out)
    rerank_on = _rerank_unsupported(config) if config.rerank_lift else []
    reason = unscored_reason(qa_items, indexed, copy=copy)
    if reason is None and connected is not None and indexed is None:
        reason = R_LABELS
    if reason is not None:
        unsupported = [
            not_measured(
                SUITE,
                name,
                state="unsupported",
                reason=reason,
                variant=VARIANT_CONTEXT,
                n=0,
                excluded=excluded,
            )
            for name in [CONTEXT_RECALL, *_names(config)]
        ]
        return SuiteResult(
            suite=SUITE,
            status="skipped",
            metrics=tuple(unsupported + rerank_on),
            records=tuple(left_out),
        )

    async def ask(item: QAItem) -> Observation | TargetErrorRecord:
        try:
            observed = await system.ask(item.question)
        except TargetCallFailed as failure:
            return error_record(failure, SUITE, "question", item.qid)
        collector.add_all(dict(observed.timings))
        return observed

    outcomes = await bounded_gather([ask(item) for item in eligible], concurrency)
    errors = [o for o in outcomes if isinstance(o, TargetErrorRecord)]
    answered = [
        (item, o) for item, o in zip(eligible, outcomes, strict=True) if isinstance(o, Observation)
    ]
    attr: Callable[[int, int], str] = r_attr
    if connected is not None:
        # Every answer is in before any is judged: the run's id prefix is the one
        # most of them share, so no answer's attribution depends on call order.
        attributed = connected.attribute([(item.question, o) for item, o in answered])
        answered = [(item, o) for (item, _), o in zip(answered, attributed, strict=True)]
        attr = partial(r_attr_connected, hint=connected.attr_hint())

    holders = {item.qid: _holders(system, item) for item, _ in answered}
    messages = [e.message for e in errors]
    metrics: list[Metric] = []
    records: list[TargetRankingRecord] = []
    variants = [(VARIANT_CONTEXT, "contexts")]
    if any(o.retrieved is not None for _, o in answered):
        variants.append((VARIANT_RETRIEVED, "retrieved"))
    for variant, field in variants:
        judged = [
            (
                item,
                _judge(
                    o.contexts if variant == VARIANT_CONTEXT else o.retrieved,
                    item,
                    holders[item.qid],
                ),
            )
            for item, o in answered
        ]
        records += [
            TargetRankingRecord(
                qid=item.qid,
                question=item.question,
                variant=variant,
                first_hit_rank=j.rank,
                decided=j.undecided is None,
                passages=tuple(_ref(p) for p in j.passages),
                undecided=j.undecided,
            )
            for item, j in judged
            if j.reported
        ]
        metrics += _external_metrics(
            judged,
            config,
            variant=variant,
            field=field,
            excluded=excluded,
            errors=messages,
            attr=attr,
        )
    metrics += rerank_on
    return SuiteResult(suite=SUITE, metrics=tuple(metrics), records=(*records, *errors, *left_out))


def _external_metrics(
    judged: list[tuple[QAItem, _Judged]],
    config: RetrievalSuiteConfig,
    *,
    variant: str,
    field: str,
    excluded: int,
    errors: list[str],
    attr: Callable[[int, int], str] = r_attr,
) -> list[Metric]:
    """One ranking variant's metrics, each gated over every answer in scope
    (RFC §4.2): the passages reported, their text for gold_fact labels, no
    split fact, relevance decidable, then (rank metrics) a ranking and depth."""
    n = len(judged)
    facts = [j for item, j in judged if item.gold_fact is not None]
    reported = [j for _, j in judged if j.reported]
    text_gaps = [j.text_gap for j in facts if j.text_gap is not None]
    why = TXT_NO_TEXT if "no_text" in text_gaps else TXT_NOT_FOUND
    common: list[Need] = [
        (n - len(reported), lambda k, m: r_ctx(k, m, field)),
        (len(text_gaps), lambda k, m: r_txt(k, m, "gold_fact", why)),
        (sum(j.split for j in facts), lambda k, _m: r_split(k, len(facts))),
    ]
    hit_undecided = sum(
        j.reported and j.text_gap is None and not j.split and j.hit is None for _, j in judged
    )
    rank_undecided = sum(
        j.reported and j.text_gap is None and not j.split and not j.rank_decided for _, j in judged
    )
    order: Need
    if variant == VARIANT_CONTEXT:
        order = (
            sum(j.reported and not j.ordered for _, j in judged),
            lambda _k, _m: r_order(variant),
        )
    else:  # list order is the rank, unless every passage is scored and a score rises
        order = (sum(j.reported and j.rises for _, j in judged), r_order_retrieved)
    recall_gate = first_gap(n, [*common, (hit_undecided, attr)])
    rank_gate = first_gap(n, [*common, (rank_undecided, attr), order])
    depth = max((j.depth for j in reported), default=0)

    def scored(name: str, values: list[float], gate: str | None) -> Metric:
        if gate is not None:
            return not_measured(
                SUITE, name, state="unsupported", reason=gate, variant=variant, errors=len(errors)
            )
        return rate(
            SUITE, name, values, variant=variant, excluded=excluded, empty=_EMPTY, errors=errors
        )

    ranks = [j.rank for _, j in judged]
    metrics: list[Metric] = []
    if variant == VARIANT_CONTEXT:
        metrics.append(scored(CONTEXT_RECALL, [float(bool(j.hit)) for _, j in judged], recall_gate))
    for k in config.k_values:
        deep = rank_gate if rank_gate is not None or k <= depth else r_depth(depth, k)
        metrics.append(scored(f"recall@{k}", [recall_at_k(r, k) for r in ranks], deep))
        metrics.append(scored(f"ndcg@{k}", [ndcg_at_k(r, k) for r in ranks], deep))
    metrics.append(scored("mrr", [reciprocal_rank(r) for r in ranks], rank_gate))
    return metrics


def _rerank_unsupported(config: RetrievalSuiteConfig) -> list[Metric]:
    return [
        not_measured(SUITE, name, state="unsupported", reason=R_RERANK, variant="rerank=on")
        for name in _names(config)
    ]
