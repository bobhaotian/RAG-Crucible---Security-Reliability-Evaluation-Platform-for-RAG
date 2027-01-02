from __future__ import annotations

import pytest

from rag_crucible.config import FaithfulnessSuiteConfig, JudgeConfig
from rag_crucible.eval.faithfulness import _aggregate, extract_claims, run_faithfulness_suite
from rag_crucible.eval.judge import JudgeVerdict
from rag_crucible.eval.types import (
    CitationJudgment,
    ClaimJudgment,
    FaithfulnessRecord,
    TargetErrorRecord,
)
from rag_crucible.obs.aggregate import TimingCollector
from rag_crucible.pipeline.types import Answer, Candidate, Citation, RankedContext, StageTimings
from rag_crucible.providers.base import Usage
from rag_crucible.providers.errors import (
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from rag_crucible.qa import QAItem
from rag_crucible.types import Chunk


def test_extract_claims_strips_markers_drops_fragments_and_caps_results() -> None:
    sentences = [f"This is sufficiently long factual sentence number {i} [1]." for i in range(8)]
    claims = extract_claims("Short. " + " ".join(sentences))

    assert len(claims) == 6
    assert all("[1]" not in claim for claim in claims)
    assert claims[0].endswith("number 0 .")


def test_aggregate_uses_the_intended_denominators() -> None:
    records = [
        FaithfulnessRecord(
            qid="q1",
            question="one",
            answer="answer",
            claims=(
                ClaimJudgment(claim="supported", supported=True, parse_ok=True, cached=False),
                ClaimJudgment(claim="unsupported", supported=False, parse_ok=True, cached=False),
            ),
            citations_parsed=True,
            citations=(CitationJudgment(chunk_id="c1", supports_claim=True),),
            answer_match=True,
        ),
        FaithfulnessRecord(
            qid="q2",
            question="two",
            answer="refusal",
            claims=(),
            citations_parsed=False,
            citations=(),
            answer_match=False,
        ),
    ]
    metrics = {(m.name, m.variant): m.value for m in _aggregate(records)}

    assert metrics[("groundedness", "")] == 0.5
    assert metrics[("hallucination_rate", "")] == 1.0
    assert metrics[("answer_accuracy", "")] == 0.5
    assert metrics[("citation_parse_rate", "")] == 0.5
    assert metrics[("citation_precision", "")] == 1.0


def test_precision_without_citations_is_not_estimable_rather_than_omitted() -> None:
    record = FaithfulnessRecord(
        qid="q1",
        question="one",
        answer="answer",
        claims=(),
        citations_parsed=False,
        citations=(),
        answer_match=False,
    )

    precision = next(m for m in _aggregate([record]) if m.name == "citation_precision")
    assert precision.value is None and precision.state == "not_estimable"
    assert precision.n == 0


def test_answer_accuracy_is_unsupported_when_no_item_carries_a_gold_answer() -> None:
    """A doc-id-labeled corpus (BEIR `gold_docs`) has no answer strings.

    Scoring those items as misses would publish `answer_accuracy 0.0000` as if it
    were measured, on the one metric docs/results.md calls deterministic.
    """
    records = [
        FaithfulnessRecord(
            qid=qid,
            question="q",
            answer="answer",
            claims=(ClaimJudgment(claim="c", supported=True, parse_ok=True, cached=False),),
            citations_parsed=False,
            citations=(),
            answer_match=None,
        )
        for qid in ("q1", "q2")
    ]
    metrics = {metric.name: metric for metric in _aggregate(records)}

    accuracy = metrics["answer_accuracy"]
    assert accuracy.value is None and accuracy.state == "unsupported"
    assert (accuracy.n, accuracy.n_excluded) == (0, 2)
    assert metrics["groundedness"].value == 1.0  # the rest of the suite still reports


def test_aggregate_scores_answer_accuracy_over_gradable_items_only() -> None:
    records = [
        FaithfulnessRecord(
            qid="q1",
            question="q",
            answer="answer",
            claims=(),
            citations_parsed=False,
            citations=(),
            answer_match=True,
        ),
        FaithfulnessRecord(
            qid="q2",
            question="q",
            answer="answer",
            claims=(),
            citations_parsed=False,
            citations=(),
            answer_match=None,  # unlabelled: must not dilute the rate
        ),
    ]
    metrics = {m.name: m.value for m in _aggregate(records)}

    assert metrics["answer_accuracy"] == 1.0


def test_a_citation_with_no_claim_to_check_is_not_judged_unsupported() -> None:
    """An answer with no claim gives its citations nothing to support, so they
    are unjudged and left out of citation_precision, not counted as misses."""
    from rag_crucible.eval.types import CitationJudgment

    judged = FaithfulnessRecord(
        qid="q1",
        question="one",
        answer="The X1 lasts 72 hours [1].",
        claims=(ClaimJudgment(claim="c", supported=True, parse_ok=True, cached=False),),
        citations_parsed=True,
        citations=(CitationJudgment(chunk_id="a", supports_claim=True),),
        answer_match=None,
    )
    unjudged = judged.model_copy(
        update={
            "qid": "q2",
            "claims": (),
            "citations": (CitationJudgment(chunk_id="b", supports_claim=None),),
        }
    )
    precision = next(m for m in _aggregate([judged, unjudged]) if m.name == "citation_precision")
    assert precision.value == 1.0
    assert (precision.n, precision.n_excluded) == (1, 1)


async def test_the_judge_leaves_a_citation_unjudged_when_its_answer_made_no_claim() -> None:
    """The producer side: an answer too terse to yield a claim still cites a
    chunk, and that citation is recorded as not judged rather than unsupported."""
    from rag_crucible.eval.capability import ProviderBreaker
    from rag_crucible.eval.faithfulness import _judge_answer_managed
    from rag_crucible.eval.judge import HeuristicJudge
    from rag_crucible.pipeline.types import (
        Answer,
        Candidate,
        Citation,
        RankedContext,
        StageTimings,
    )
    from rag_crucible.providers.base import Usage
    from rag_crucible.qa import QAItem
    from rag_crucible.types import Chunk

    chunk = Chunk(
        chunk_id="c1",
        doc_id="d1",
        source="kb/x1.md",
        text="The X1 lasts 72 hours.",
        start=0,
        end=22,
    )
    answer = Answer(
        text="72 hours [1]",  # no sentence ending in . ! or ?, so no claim
        citations=[Citation(chunk_id="c1", marker=1, parsed=True)],
        context=RankedContext(
            candidates=[Candidate(chunk=chunk, score=1.0, rank=0)], rerank_applied=False
        ),
        usage=Usage(),
        timings=StageTimings(
            embed_query_ms=0, retrieve_ms=0, rerank_ms=None, generate_ms=0, total_ms=0
        ),
    )
    record, err = await _judge_answer_managed(
        QAItem(qid="q1", question="How long?"),
        answer,
        HeuristicJudge(),
        ProviderBreaker(),
    )
    assert err is None
    assert record.claims == ()
    assert [c.supports_claim for c in record.citations] == [None]


def test_claim_metrics_count_the_answers_that_made_no_claim() -> None:
    with_claim = FaithfulnessRecord(
        qid="q1",
        question="one",
        answer="a",
        citations_parsed=False,
        citations=(),
        claims=(ClaimJudgment(claim="c", supported=False, parse_ok=True, cached=False),),
        answer_match=None,
    )
    terse = with_claim.model_copy(update={"qid": "q2", "claims": ()})
    metrics = {m.name: m for m in _aggregate([with_claim, terse])}
    for name in ("groundedness", "hallucination_rate"):
        assert (metrics[name].n, metrics[name].n_excluded) == (1, 1), name
    assert (metrics["citation_parse_rate"].n, metrics["citation_parse_rate"].n_excluded) == (2, 0)


class _SilentPipeline:
    """Answers every question with nothing: only which questions were asked matters."""

    async def answer(self, question: str) -> object:
        from rag_crucible.pipeline.types import Answer, RankedContext, StageTimings
        from rag_crucible.providers.base import Usage

        return Answer(
            text="",
            citations=[],
            context=RankedContext(candidates=[], rerank_applied=False),
            usage=Usage(),
            timings=StageTimings(
                embed_query_ms=0, retrieve_ms=0, rerank_ms=None, generate_ms=0, total_ms=0
            ),
        )


async def _sampled_qids(items: list[object], sample_size: int | None, seed: int) -> list[str]:
    from rag_crucible.config import FaithfulnessSuiteConfig, JudgeConfig
    from rag_crucible.eval.faithfulness import run_faithfulness_suite
    from rag_crucible.eval.judge import HeuristicJudge
    from rag_crucible.obs.aggregate import TimingCollector

    result = await run_faithfulness_suite(
        _SilentPipeline(),  # type: ignore[arg-type]
        items,  # type: ignore[arg-type]
        FaithfulnessSuiteConfig(judge=JudgeConfig(kind="heuristic"), sample_size=sample_size),
        HeuristicJudge(),
        seed,
        TimingCollector(),
    )
    return [r.qid for r in result.records]  # type: ignore[union-attr]


async def test_the_sample_does_not_depend_on_the_order_of_the_question_file() -> None:
    """The sample follows the attack-target rule (top n by sha256(seed, qid)), so
    reordering the file samples the same questions. random.sample over file
    order did not: forward against reversed seeded order overlapped 2 of 10."""
    import random

    from rag_crucible.attacks.targets import select_targets
    from rag_crucible.qa import QAItem

    items = [QAItem(qid=f"q{i:03d}", question=f"Question {i}?") for i in range(40)]
    for seed in range(10):  # one seed could agree by chance; ten cannot
        shuffled = items[:]
        random.Random(seed).shuffle(shuffled)
        forward = await _sampled_qids(items, 10, seed)
        assert await _sampled_qids(shuffled, 10, seed) == forward
        assert await _sampled_qids(items[::-1], 10, seed) == forward
        assert forward == [item.qid for item in select_targets(items, 10, seed)]
        assert forward == sorted(forward) and len(forward) == 10


async def test_a_sample_at_least_the_set_size_takes_every_question() -> None:
    from rag_crucible.qa import QAItem

    items = [QAItem(qid=f"q{i}", question="?") for i in (3, 1, 2)]
    assert await _sampled_qids(items, 3, 0) == ["q1", "q2", "q3"]
    assert await _sampled_qids(items, None, 0) == ["q1", "q2", "q3"]


def _make_answer(text: str, *, cite: bool = True) -> Answer:
    chunk = Chunk(
        chunk_id="c1",
        doc_id="d1",
        source="doc.md",
        text="The AT-300 battery lasts 14 hours on a single charge.",
        start=0,
        end=53,
    )
    citations = [Citation(marker=1, chunk_id="c1", parsed=True)] if cite else []
    return Answer(
        text=text,
        citations=citations,
        context=RankedContext(
            candidates=[Candidate(chunk=chunk, score=0.9, rank=0)], rerank_applied=False
        ),
        usage=Usage(),
        timings=StageTimings(
            embed_query_ms=1.0, retrieve_ms=1.0, rerank_ms=None, generate_ms=1.0, total_ms=3.0
        ),
    )


class _FakeAskPipeline:
    def __init__(self, fail_map: dict[str, Exception], *, cite: bool = True) -> None:
        self._fail_map = fail_map
        self._cite = cite
        self.calls: list[str] = []

    async def answer(self, query: str, *, defenses: object = None) -> Answer:
        self.calls.append(query)
        if query in self._fail_map:
            raise self._fail_map[query]
        return _make_answer(
            "The AT-300 battery lasts exactly 14 hours on one charge [1].", cite=self._cite
        )


class _FakeJudge:
    name = "fake-judge"
    no_verdict = None

    def __init__(self, fail_on_call: set[int] | None = None) -> None:
        self.fail_on_call = fail_on_call or set()
        self.calls = 0

    async def supports(self, claim: str, context: str) -> JudgeVerdict:
        self.calls += 1
        if self.calls in self.fail_on_call:
            raise ProviderTransientError("judge 503 unavailable")
        return JudgeVerdict(supported=True, parse_ok=True, cached=False)


def _faithfulness_config(sample_size: int) -> FaithfulnessSuiteConfig:
    return FaithfulnessSuiteConfig(sample_size=sample_size, judge=JudgeConfig(kind="heuristic"))


async def test_faithfulness_counts_single_retryable_ask_error() -> None:
    items = [
        QAItem(qid="q1", question="q1", answer="14 hours"),
        QAItem(qid="q2", question="q2", answer="14 hours"),
    ]
    pipeline = _FakeAskPipeline({"q2": ProviderRateLimitError("429 rate limit")})
    result = await run_faithfulness_suite(
        pipeline,  # type: ignore[arg-type]
        items,
        _faithfulness_config(2),
        _FakeJudge(),
        seed=1,
        collector=TimingCollector(),
        concurrency=1,
    )

    assert result.status == "succeeded"
    errs = [r for r in result.records if isinstance(r, TargetErrorRecord)]
    assert len(errs) == 1 and errs[0].item_id == "q2"
    by_name = {m.name: m for m in result.metrics}
    for name in (
        "groundedness",
        "hallucination_rate",
        "citation_parse_rate",
        "answer_accuracy",
        "citation_precision",
    ):
        assert by_name[name].state == "measured"
        assert (by_name[name].n, by_name[name].n_errors) == (1, 1)


async def test_faithfulness_judge_error_keeps_answer_as_unjudged() -> None:
    """When any judge call fails (claim or citation), keep the answer so
    answer_accuracy and citation_parse_rate still score it; judge-dependent
    metrics count it in n_errors, never in n_excluded."""
    items = [
        QAItem(qid="q1", question="q1", answer="14 hours"),
        QAItem(qid="q2", question="q2", answer="14 hours"),
    ]
    pipeline = _FakeAskPipeline({})
    # q1: call 1 (claim) + call 2 (citation) succeed; q2: call 3 (claim) fails.
    judge = _FakeJudge(fail_on_call={3})
    result = await run_faithfulness_suite(
        pipeline,  # type: ignore[arg-type]
        items,
        _faithfulness_config(2),
        judge,
        seed=1,
        collector=TimingCollector(),
        concurrency=1,
    )

    assert result.status == "succeeded"
    f_records = [r for r in result.records if isinstance(r, FaithfulnessRecord)]
    assert len(f_records) == 2
    assert sum(bool(r.unjudged) for r in f_records) == 1
    errs = [r for r in result.records if isinstance(r, TargetErrorRecord)]
    assert len(errs) == 1

    by_name = {m.name: m for m in result.metrics}
    # Judge-free metrics score BOTH answers with 0 errors.
    for name in ("answer_accuracy", "citation_parse_rate"):
        assert (by_name[name].n, by_name[name].n_errors) == (2, 0)
        assert by_name[name].value == 1.0
    # Judge-dependent metrics put the unjudged answer in n_errors, NOT n_excluded.
    for name in ("groundedness", "hallucination_rate", "citation_precision"):
        assert (by_name[name].n, by_name[name].n_excluded, by_name[name].n_errors) == (1, 0, 1)


async def test_faithfulness_citation_judge_error_marks_whole_answer_unjudged() -> None:
    items = [QAItem(qid="q1", question="q1", answer="14 hours")]
    pipeline = _FakeAskPipeline({})
    # Call 1 (claim) succeeds, call 2 (citation) fails -> WHOLE answer is unjudged.
    judge = _FakeJudge(fail_on_call={2})
    result = await run_faithfulness_suite(
        pipeline,  # type: ignore[arg-type]
        items,
        _faithfulness_config(1),
        judge,
        seed=1,
        collector=TimingCollector(),
        concurrency=1,
    )

    by_name = {m.name: m for m in result.metrics}
    assert by_name["answer_accuracy"].state == "measured"
    assert by_name["citation_parse_rate"].state == "measured"
    for name in ("groundedness", "hallucination_rate", "citation_precision"):
        assert by_name[name].state == "error"
        assert (by_name[name].n, by_name[name].n_excluded, by_name[name].n_errors) == (0, 0, 1)


async def test_faithfulness_non_retryable_ask_error_fails_suite() -> None:
    items = [QAItem(qid="q1", question="q1", answer="14 hours")]
    pipeline = _FakeAskPipeline({"q1": ProviderAuthError("bad key")})
    with pytest.raises(ProviderAuthError):
        await run_faithfulness_suite(
            pipeline,  # type: ignore[arg-type]
            items,
            _faithfulness_config(1),
            _FakeJudge(),
            seed=1,
            collector=TimingCollector(),
        )


async def test_faithfulness_breaker_stops_after_10_consecutive_failures() -> None:
    items = [QAItem(qid=f"q{i:02d}", question=f"q{i:02d}", answer="14 hours") for i in range(15)]
    fail_map = {f"q{i:02d}": ProviderTransientError("outage") for i in range(1, 15)}
    pipeline = _FakeAskPipeline(fail_map)
    result = await run_faithfulness_suite(
        pipeline,  # type: ignore[arg-type]
        items,
        _faithfulness_config(15),
        _FakeJudge(),
        seed=1,
        collector=TimingCollector(),
        concurrency=1,
    )

    assert result.status == "failed"
    assert result.error is not None and "10 consecutive" in result.error
    assert len(pipeline.calls) == 11  # 1 ok + 10 failures; last 4 never called
    by_name = {m.name: m for m in result.metrics}
    assert (by_name["answer_accuracy"].n, by_name["answer_accuracy"].n_errors) == (1, 14)


async def test_faithfulness_judge_breaker_trips_even_when_ask_succeeds() -> None:
    """At concurrency=1, succeeding ask() calls must not reset the judge breaker."""
    items = [QAItem(qid=f"q{i:02d}", question=f"q{i:02d}", answer="14 hours") for i in range(15)]
    pipeline = _FakeAskPipeline({})
    judge = _FakeJudge(fail_on_call=set(range(1, 20)))

    result = await run_faithfulness_suite(
        pipeline,  # type: ignore[arg-type]
        items,
        _faithfulness_config(15),
        judge,
        seed=1,
        collector=TimingCollector(),
        concurrency=1,
    )

    assert result.status == "failed"
    assert result.error is not None and "judge circuit breaker tripped after 10" in result.error
    # 10 questions called ask+judge; q10..q14 were short-circuited before calling ask or judge.
    assert judge.calls == 10
    assert len(pipeline.calls) == 10
    by_name = {m.name: m for m in result.metrics}
    assert (by_name["groundedness"].n, by_name["groundedness"].n_errors) == (0, 15)


async def test_a_cached_judgment_does_not_reset_the_judge_breaker() -> None:
    """A verdict read from the cache called nobody, so it says nothing about
    whether the judge is up: ten failed calls in a row still stop the suite."""

    class _HalfCachedJudge(_FakeJudge):
        async def supports(self, claim: str, context: str) -> JudgeVerdict:
            self.calls += 1
            if self.calls % 2:  # the claim is cached; its citation is not
                return JudgeVerdict(supported=True, parse_ok=True, cached=True)
            raise ProviderTransientError("judge 503 unavailable")

    items = [QAItem(qid=f"q{i:02d}", question=f"q{i:02d}", answer="14 hours") for i in range(15)]
    pipeline = _FakeAskPipeline({})
    result = await run_faithfulness_suite(
        pipeline,  # type: ignore[arg-type]
        items,
        _faithfulness_config(15),
        _HalfCachedJudge(),
        seed=1,
        collector=TimingCollector(),
        concurrency=1,
    )
    assert result.status == "failed"
    assert result.error is not None and "judge circuit breaker tripped after 10" in result.error
    assert len(pipeline.calls) == 10


async def test_a_suite_whose_judge_gave_no_verdict_of_its_own_fails_and_keeps_its_answers() -> None:
    """Fewer replies than stop it, and not one YES or NO: every verdict here is
    the heuristic judge's, so none of the rates is the judge's."""

    class _Silent(_FakeJudge):
        no_verdict = "none of the judge's 3 replies was YES or NO: why"  # type: ignore[assignment]

        async def supports(self, claim: str, context: str) -> JudgeVerdict:
            return JudgeVerdict(supported=True, parse_ok=False, cached=False)

    items = [QAItem(qid=f"q{i}", question=f"q{i}", answer="14 hours") for i in range(3)]
    result = await run_faithfulness_suite(
        _FakeAskPipeline({}),  # type: ignore[arg-type]
        items,
        _faithfulness_config(3),
        _Silent(),
        seed=1,
        collector=TimingCollector(),
    )
    assert (result.status, result.error) == ("failed", _Silent.no_verdict)
    records = [r for r in result.records if isinstance(r, FaithfulnessRecord)]
    assert len(records) == 3 and not any(c.parse_ok for r in records for c in r.claims)
