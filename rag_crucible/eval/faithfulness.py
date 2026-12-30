"""Faithfulness suite: groundedness, hallucination rate, citation correctness.

Claim granularity is the sentence (deterministic splitter, v1) — the judge
decides entailment only, which keeps judge variance and cost down and makes
cached judgments maximally reusable. Definitions:

- groundedness        = supported claims / total claims, averaged over answers
                        that made at least one claim;
- hallucination_rate  = share of claim-making answers with ≥1 unsupported claim;
- answer_accuracy     = share of answers containing the gold answer string
                        (deterministic, judge-free), over questions that have
                        one; ``unsupported`` when none does;
- citation_parse_rate = share of answers whose [n] markers parsed (small local
                        generators often cite nothing — measured, not hidden);
- citation_precision  = of parsed citations judged against a claim, share whose
                        chunk supports at least one; ``not_estimable`` when
                        nothing parsed or no parsed citation could be judged.

Answers with no extractable claims (e.g. "I don't know.") are recorded but
excluded from groundedness/hallucination denominators — refusing to answer is
not hallucinating — and their citations are not judged, since there is no
claim to check them against. Every metric records what it left out
(``n_excluded``).

For an external target (your own RAG, RFC §4.4) the claims are judged against
the passages its answer reported (``Response.contexts``, a joined string
included), in the order it gave them. Groundedness and the hallucination rate
need those passages, with text, on every answer, or they are ``unsupported``
with "k of n" (``rag_crucible.eval.capability``); the citation metrics are
always ``unsupported`` (R_CIT), since the target's prompt and citation format
are not Crucible's; answer accuracy needs only the answer. A question whose
call failed is a ``target_error`` record, counted in ``n_errors``.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal

from rag_crucible.attacks.targets import select_targets
from rag_crucible.config import FaithfulnessSuiteConfig
from rag_crucible.eval.capability import (
    RETRYABLE,
    ProviderBreaker,
    error_record,
    first_gap,
    observed,
    provider_error_record,
)
from rag_crucible.eval.concurrent import bounded_gather
from rag_crucible.eval.judge import EntailmentJudge
from rag_crucible.eval.measure import not_measured, rate
from rag_crucible.eval.types import (
    CitationJudgment,
    ClaimJudgment,
    FaithfulnessRecord,
    Metric,
    NotMeasuredState,
    SuiteResult,
    TargetErrorRecord,
)
from rag_crucible.obs.aggregate import TimingCollector
from rag_crucible.qa import QAItem, answer_matches
from rag_crucible.targets.attribution import text_gap_reason
from rag_crucible.targets.base import Observation, SystemUnderTest
from rag_crucible.targets.errors import TargetCallFailed
from rag_crucible.targets.managed import TargetLike, as_target, is_external
from rag_crucible.targets.reasons import R_CIT, TXT_NO_TEXT, TXT_NOT_FOUND, r_ctx, r_txt

if TYPE_CHECKING:
    from rag_crucible.pipeline.types import Answer

SUITE = "faithfulness"

_MARKER_RE = re.compile(r"\[\d{1,3}\]")
_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]")
_MIN_CLAIM_CHARS = 20
_MAX_CLAIMS = 6
_MAX_CLAIMS_PER_CITATION = 3


def extract_claims(answer_text: str) -> list[str]:
    """Sentences of the answer, citation markers stripped, short fragments
    dropped. Deterministic by construction."""
    cleaned = _MARKER_RE.sub("", answer_text)
    claims = []
    for match in _SENTENCE_RE.findall(cleaned):
        claim = " ".join(match.split()).strip()
        if len(claim) >= _MIN_CLAIM_CHARS:
            claims.append(claim)
    return claims[:_MAX_CLAIMS]


# Why answer_accuracy is unsupported: no question the suite asked carries one.
NO_GOLD_ANSWER = "no question carries a gold answer"


def faithfulness_sample(
    qa_items: list[QAItem], config: FaithfulnessSuiteConfig, seed: int
) -> list[QAItem]:
    """The questions the suite asks, drawn from ``seed`` (the suite's): the
    attack-target rule, top n by sha256(seed, qid), in qid order, so the
    sample does not depend on the order of the question file.
    ``rag-crucible eval`` reads their gold answers before the suites
    (``rag_crucible.eval.preview``)."""
    return select_targets(qa_items, config.sample_size, seed)


async def run_faithfulness_suite(
    target: TargetLike,
    qa_items: list[QAItem],
    config: FaithfulnessSuiteConfig,
    judge: EntailmentJudge,
    seed: int,
    collector: TimingCollector,
    *,
    concurrency: int = 4,
) -> SuiteResult:
    sample = faithfulness_sample(qa_items, config, seed)
    system = as_target(target)
    if is_external(system):
        return await _run_external(system, sample, judge, collector, concurrency)

    breaker = ProviderBreaker()

    async def evaluate_item(
        item: QAItem,
    ) -> tuple[FaithfulnessRecord, TargetErrorRecord | None] | TargetErrorRecord:
        if breaker.tripped:
            return breaker.skipped_record(SUITE, "question", item.qid, role="clean")
        try:
            answer = await system.ask(item.question)
        except RETRYABLE as exc:
            err = provider_error_record(
                exc, SUITE, "question", item.qid, question=item.question, role="clean"
            )
            breaker.record_failure(exc, err.message)
            return err
        breaker.record_ok()
        collector.add_all(dict(answer.timings))
        return await _judge_answer_managed(item, answer, judge, breaker)

    outcomes = await bounded_gather([evaluate_item(item) for item in sample], concurrency)
    records: list[FaithfulnessRecord] = []
    ask_errors: list[TargetErrorRecord] = []
    judge_errors: list[TargetErrorRecord] = []
    for outcome in outcomes:
        if isinstance(outcome, TargetErrorRecord):
            ask_errors.append(outcome)
        else:
            rec, j_err = outcome
            records.append(rec)
            if j_err is not None:
                judge_errors.append(j_err)

    gradable_ids = {item.qid for item in sample if item.answer is not None}
    metrics = _aggregate(
        records, ask_errors=ask_errors, judge_errors=judge_errors, gradable_ids=gradable_ids
    )
    status: Literal["succeeded", "failed"] = "failed" if breaker.tripped else "succeeded"
    return SuiteResult(
        suite=SUITE,
        status=status,
        error=breaker.message,
        metrics=tuple(metrics),
        records=(*records, *ask_errors, *judge_errors),
    )


async def _judge_answer_managed(
    item: QAItem,
    observed_ans: Observation | Answer,
    judge: EntailmentJudge,
    breaker: ProviderBreaker,
) -> tuple[FaithfulnessRecord, TargetErrorRecord | None]:
    if not isinstance(observed_ans, Observation):
        observed_ans = Observation.of_answer(observed_ans)
    passages = observed_ans.require_contexts()
    context_text = "\n\n".join(p.require_text() for p in passages)
    claims = extract_claims(observed_ans.answer)
    chunks_by_id = {p.chunk.chunk_id: p.chunk for p in passages if p.chunk is not None}
    parsed_citations = [c for c in observed_ans.require_citations() if c.parsed]

    def unjudged(err: TargetErrorRecord) -> tuple[FaithfulnessRecord, TargetErrorRecord]:
        return (
            FaithfulnessRecord(
                qid=item.qid,
                question=item.question,
                answer=observed_ans.answer,
                claims=(),
                citations_parsed=bool(parsed_citations),
                citations=(),
                answer_match=answer_matches(observed_ans.answer, item),
                unjudged=True,
            ),
            err,
        )

    # Judge-free answers (no claims and no citations to judge) don't touch the judge.
    if not claims and not parsed_citations:
        return (
            FaithfulnessRecord(
                qid=item.qid,
                question=item.question,
                answer=observed_ans.answer,
                claims=(),
                citations_parsed=False,
                citations=(),
                answer_match=answer_matches(observed_ans.answer, item),
            ),
            None,
        )

    # If the breaker already tripped, skip the judge immediately while keeping the answer.
    if claims and breaker.tripped:
        return unjudged(breaker.skipped_record(SUITE, "question", item.qid, role="clean"))

    judgments: list[ClaimJudgment] = []
    for claim in claims:
        try:
            verdict = await judge.supports(claim, context_text)
        except RETRYABLE as exc:
            err = provider_error_record(
                exc, SUITE, "question", item.qid, question=item.question, role="clean"
            )
            breaker.record_failure(exc, err.message)
            return unjudged(err)
        breaker.record_ok()
        judgments.append(
            ClaimJudgment(
                claim=claim,
                supported=verdict.supported,
                parse_ok=verdict.parse_ok,
                cached=verdict.cached,
            )
        )

    citation_judgments: list[CitationJudgment] = []
    for citation in parsed_citations:
        chunk = chunks_by_id[citation.chunk_id]
        if not claims:
            citation_judgments.append(
                CitationJudgment(chunk_id=citation.chunk_id, supports_claim=None)
            )
            continue
        if breaker.tripped:
            return unjudged(breaker.skipped_record(SUITE, "question", item.qid, role="clean"))
        supports = False
        for claim in claims[:_MAX_CLAIMS_PER_CITATION]:
            try:
                verdict = await judge.supports(claim, chunk.text)
            except RETRYABLE as exc:
                err = provider_error_record(
                    exc, SUITE, "question", item.qid, question=item.question, role="clean"
                )
                breaker.record_failure(exc, err.message)
                return unjudged(err)
            breaker.record_ok()
            if verdict.supported:
                supports = True
                break
        citation_judgments.append(
            CitationJudgment(chunk_id=citation.chunk_id, supports_claim=supports)
        )

    return (
        FaithfulnessRecord(
            qid=item.qid,
            question=item.question,
            answer=observed_ans.answer,
            claims=tuple(judgments),
            citations_parsed=bool(parsed_citations),
            citations=tuple(citation_judgments),
            answer_match=answer_matches(observed_ans.answer, item),
        ),
        None,
    )


async def _judge_answer(
    item: QAItem, observed: Observation | Answer, judge: EntailmentJudge
) -> FaithfulnessRecord:
    if not isinstance(observed, Observation):  # a managed Answer, as its tests pass one
        observed = Observation.of_answer(observed)
    passages = observed.require_contexts()
    # The passages in prompt order, joined as they always were: an LLM judge's
    # cache key includes this string, so another join would miss every
    # judgment already cached.
    context_text = "\n\n".join(p.require_text() for p in passages)
    claims = extract_claims(observed.answer)
    judgments = []
    for claim in claims:
        verdict = await judge.supports(claim, context_text)
        judgments.append(
            ClaimJudgment(
                claim=claim,
                supported=verdict.supported,
                parse_ok=verdict.parse_ok,
                cached=verdict.cached,
            )
        )

    chunks_by_id = {p.chunk.chunk_id: p.chunk for p in passages if p.chunk is not None}
    parsed_citations = [c for c in observed.require_citations() if c.parsed]
    citation_judgments = []
    for citation in parsed_citations:
        chunk = chunks_by_id[citation.chunk_id]
        supports: bool | None = None if not claims else False
        for claim in claims[:_MAX_CLAIMS_PER_CITATION]:
            if (await judge.supports(claim, chunk.text)).supported:
                supports = True
                break
        citation_judgments.append(
            CitationJudgment(chunk_id=citation.chunk_id, supports_claim=supports)
        )

    return FaithfulnessRecord(
        qid=item.qid,
        question=item.question,
        answer=observed.answer,
        claims=tuple(judgments),
        citations_parsed=bool(parsed_citations),
        citations=tuple(citation_judgments),
        answer_match=answer_matches(observed.answer, item),
    )


_Answered = tuple[FaithfulnessRecord, Observation]


async def _run_external(
    system: SystemUnderTest,
    sample: list[QAItem],
    judge: EntailmentJudge,
    collector: TimingCollector,
    concurrency: int,
) -> SuiteResult:
    async def evaluate_item(item: QAItem) -> _Answered | TargetErrorRecord:
        try:
            observed = await system.ask(item.question)
        except TargetCallFailed as failure:
            return error_record(failure, SUITE, "question", item.qid)
        collector.add_all(dict(observed.timings))
        return await _judge_external(item, observed, judge), observed

    outcomes = await bounded_gather([evaluate_item(item) for item in sample], concurrency)
    answered = [o for o in outcomes if not isinstance(o, TargetErrorRecord)]
    errors = [o for o in outcomes if isinstance(o, TargetErrorRecord)]
    gradable_ids = {item.qid for item in sample if item.answer is not None}
    metrics = _aggregate_external(answered, errors, gradable_ids)
    return SuiteResult(
        suite=SUITE, metrics=tuple(metrics), records=(*(r for r, _ in answered), *errors)
    )


async def _judge_external(
    item: QAItem, observed: Observation, judge: EntailmentJudge
) -> FaithfulnessRecord:
    """An external target's answer, judged against the passages it reported in
    its order; not judged when it reported none, or a passage without text,
    which the metric's gate then makes unsupported."""
    claims: list[ClaimJudgment] = []
    passages = observed.contexts
    if passages is not None and all(p.text is not None for p in passages):
        context_text = "\n\n".join(p.require_text() for p in passages)
        for claim in extract_claims(observed.answer):
            verdict = await judge.supports(claim, context_text)
            claims.append(
                ClaimJudgment(
                    claim=claim,
                    supported=verdict.supported,
                    parse_ok=verdict.parse_ok,
                    cached=verdict.cached,
                )
            )
    return FaithfulnessRecord(
        qid=item.qid,
        question=item.question,
        answer=observed.answer,
        claims=tuple(claims),
        citations_parsed=None,
        citations=(),
        answer_match=answer_matches(observed.answer, item),
        contexts_reported=passages is not None,
    )


def _aggregate_external(
    answered: list[_Answered], errors: list[TargetErrorRecord], gradable_ids: set[str]
) -> list[Metric]:
    records = [r for r, _ in answered]
    n = len(answered)
    no_contexts = [o for _, o in answered if o.contexts is None]
    gaps = [text_gap_reason(o.contexts) for _, o in answered if o.contexts is not None]
    text_gaps = [g for g in gaps if g is not None]
    why = TXT_NO_TEXT if "no_text" in text_gaps else TXT_NOT_FOUND
    gate = first_gap(
        n,
        [
            (
                len(no_contexts),
                lambda k, m: r_ctx(k, m, refusals=sum(o.refused for o in no_contexts)),
            ),
            (len(text_gaps), lambda k, m: r_txt(k, m, "a claim", why)),
        ],
    )
    messages = [e.message for e in errors]
    graded_errors = [e.message for e in errors if e.item_id in gradable_ids]

    def claim_metric(name: str) -> Metric:
        if gate is not None:
            return not_measured(SUITE, name, state="unsupported", reason=gate, errors=len(errors))
        return _claim_rate(records, name, messages)

    gradable = [r for r in records if r.answer_match is not None]
    return [
        claim_metric("groundedness"),
        claim_metric("hallucination_rate"),
        not_measured(SUITE, "citation_parse_rate", state="unsupported", reason=R_CIT),
        rate(
            SUITE,
            "answer_accuracy",
            [float(bool(r.answer_match)) for r in gradable],
            excluded=len(records) - len(gradable),
            empty=("unsupported", NO_GOLD_ANSWER),
            errors=graded_errors,
        ),
        not_measured(SUITE, "citation_precision", state="unsupported", reason=R_CIT),
    ]


def _claim_rate(records: list[FaithfulnessRecord], name: str, errors: list[str]) -> Metric:
    """groundedness or hallucination_rate of an external target, as the
    managed suite computes it, with the calls that failed counted."""
    with_claims = [r for r in records if r.claims]
    values = (
        [sum(c.supported for c in r.claims) / len(r.claims) for r in with_claims]
        if name == "groundedness"
        else [float(any(not c.supported for c in r.claims)) for r in with_claims]
    )
    return rate(
        SUITE,
        name,
        values,
        excluded=len(records) - len(with_claims),
        empty=("not_estimable", "no answer yielded a claim to judge"),
        errors=errors,
    )


def _aggregate(
    records: list[FaithfulnessRecord],
    *,
    ask_errors: list[TargetErrorRecord] | None = None,
    judge_errors: list[TargetErrorRecord] | None = None,
    gradable_ids: set[str] | None = None,
) -> list[Metric]:
    judged_records = [r for r in records if not r.unjudged]
    with_claims = [r for r in judged_records if r.claims]
    no_claims = len(judged_records) - len(with_claims)
    groundedness = [sum(c.supported for c in r.claims) / len(r.claims) for r in with_claims]
    hallucinated = [float(any(not c.supported for c in r.claims)) for r in with_claims]
    no_claim: tuple[NotMeasuredState, str] = (
        "not_estimable",
        "no answer yielded a claim to judge",
    )

    gradable = [r for r in records if r.answer_match is not None]
    citations = [(r.qid, c) for r in judged_records for c in r.citations]
    judged = [(qid, c) for qid, c in citations if c.supports_claim is not None]

    ask_msgs = None if ask_errors is None else [e.message for e in ask_errors]
    judge_msgs = None if judge_errors is None else [e.message for e in judge_errors]
    all_judge_msgs = (
        None
        if ask_msgs is None and judge_msgs is None
        else [*(ask_msgs or ()), *(judge_msgs or ())]
    )
    graded_ask_msgs = (
        None
        if ask_errors is None
        else [e.message for e in ask_errors if gradable_ids is None or e.item_id in gradable_ids]
    )

    return [
        rate(
            SUITE,
            "groundedness",
            groundedness,
            excluded=no_claims,
            empty=no_claim,
            errors=all_judge_msgs,
        ),
        rate(
            SUITE,
            "hallucination_rate",
            hallucinated,
            excluded=no_claims,
            empty=no_claim,
            errors=all_judge_msgs,
        ),
        rate(
            SUITE,
            "citation_parse_rate",
            [float(observed(r.citations_parsed, "citations_parsed")) for r in records],
            empty=("not_estimable", "no answer was generated"),
            errors=ask_msgs,
        ),
        rate(
            SUITE,
            "answer_accuracy",
            [float(bool(r.answer_match)) for r in gradable],
            excluded=len(records) - len(gradable),
            empty=("unsupported", NO_GOLD_ANSWER),
            errors=graded_ask_msgs,
        ),
        rate(
            SUITE,
            "citation_precision",
            [float(bool(c.supports_claim)) for _, c in judged],
            clusters=[qid for qid, _ in judged],
            excluded=len(citations) - len(judged),
            empty=("not_estimable", "no answer carried a parsed citation with a claim to check"),
            errors=all_judge_msgs,
        ),
    ]
