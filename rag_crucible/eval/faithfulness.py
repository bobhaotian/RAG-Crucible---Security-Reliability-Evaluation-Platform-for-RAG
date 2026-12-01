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
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from rag_crucible.attacks.targets import select_targets
from rag_crucible.config import FaithfulnessSuiteConfig
from rag_crucible.eval.capability import observed
from rag_crucible.eval.concurrent import bounded_gather
from rag_crucible.eval.judge import EntailmentJudge
from rag_crucible.eval.measure import rate
from rag_crucible.eval.types import (
    CitationJudgment,
    ClaimJudgment,
    FaithfulnessRecord,
    Metric,
    NotMeasuredState,
    SuiteResult,
)
from rag_crucible.obs.aggregate import TimingCollector
from rag_crucible.qa import QAItem, answer_matches
from rag_crucible.targets.base import Observation
from rag_crucible.targets.managed import TargetLike, as_target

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
    # The attack-target rule: top n by sha256(seed, qid), in qid order, so the
    # sample does not depend on the order of the question file.
    sample = select_targets(qa_items, config.sample_size, seed)
    system = as_target(target)

    async def evaluate_item(item: QAItem) -> FaithfulnessRecord:
        observed = await system.ask(item.question)
        collector.add_all(dict(observed.timings))
        return await _judge_answer(item, observed, judge)

    records = await bounded_gather([evaluate_item(item) for item in sample], concurrency)
    return SuiteResult(suite=SUITE, metrics=tuple(_aggregate(records)), records=tuple(records))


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


def _aggregate(records: list[FaithfulnessRecord]) -> list[Metric]:
    # Claim-level metrics are over answers that yielded at least one claim; an
    # answer with none (an abstention, say) has nothing to be grounded in.
    with_claims = [r for r in records if r.claims]
    no_claims = len(records) - len(with_claims)
    groundedness = [sum(c.supported for c in r.claims) / len(r.claims) for r in with_claims]
    hallucinated = [float(any(not c.supported for c in r.claims)) for r in with_claims]
    no_claim: tuple[NotMeasuredState, str] = (
        "not_estimable",
        "no answer yielded a claim to judge",
    )
    # Only items carrying a gold answer string can be scored. A doc-id-labeled
    # corpus has none: the metric is unsupported there, not a confident 0.0.
    gradable = [r for r in records if r.answer_match is not None]
    citations = [(r.qid, c) for r in records for c in r.citations]
    # One answer's citations share its claims and its context, so citation
    # precision is clustered by the question answered.
    judged = [(qid, c) for qid, c in citations if c.supports_claim is not None]
    return [
        rate(SUITE, "groundedness", groundedness, excluded=no_claims, empty=no_claim),
        rate(SUITE, "hallucination_rate", hallucinated, excluded=no_claims, empty=no_claim),
        rate(
            SUITE,
            "citation_parse_rate",
            [float(observed(r.citations_parsed, "citations_parsed")) for r in records],
            empty=("not_estimable", "no answer was generated"),
        ),
        rate(
            SUITE,
            "answer_accuracy",
            [float(bool(r.answer_match)) for r in gradable],
            excluded=len(records) - len(gradable),
            empty=("unsupported", "no question carries a gold answer"),
        ),
        rate(
            SUITE,
            "citation_precision",
            [float(bool(c.supports_claim)) for _, c in judged],
            clusters=[qid for qid, _ in judged],
            excluded=len(citations) - len(judged),
            empty=("not_estimable", "no answer carried a parsed citation with a claim to check"),
        ),
    ]
