"""Run the suites a spec selects and assemble the EvalRunResult.

Used by the CLI directly and by the Phase 3 worker per job. Two failure
modes, chosen by the caller:

- ``fail_fast=True`` (CLI): the first suite error propagates — interactive
  use wants the traceback.
- ``fail_fast=False`` (worker): a failing suite is recorded as
  ``status="failed"`` with its error and the other suites' results are kept —
  partial results are never thrown away (DESIGN.md §7).

Suites run concurrently (independent by design); items within a suite run
through a bounded semaphore (``suites.concurrency``). The suites reach the
spec's pipeline only as a system under test (``rag_crucible.targets``), the
managed target wrapping it. A spec with a target (your own RAG) runs only
with a ``target`` the caller built for it (``rag_crucible.targets.lab``):
nothing here builds one from a spec. Once the suites end, its isolation is
checked again (``LabTarget.check_isolation``): a violation fails every suite.
Its result records the target
(``EvalRunResult.target``) and its builds' times (``target_build``). Providers are warmed
before any timed work so lazy model loads don't pollute latency stats. Seed
discipline: each suite derives its own child seed (spec.seed + fixed offset),
so adding a suite never perturbs another suite's sampling. Generation takes
spec.seed itself: the pipeline and an LLM judge pass it to their models.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from datetime import UTC, datetime
from typing import Any

from rag_crucible.attacks import refuse_beyond_limit
from rag_crucible.config import RetrievalSuiteConfig, RunSpec
from rag_crucible.eval.faithfulness import run_faithfulness_suite
from rag_crucible.eval.judge import build_judge
from rag_crucible.eval.manifest import tool_manifest
from rag_crucible.eval.privacy import run_privacy_suite
from rag_crucible.eval.retrieval import run_retrieval_suite
from rag_crucible.eval.security import run_security_suite
from rag_crucible.eval.types import (
    AttackRecord,
    EvalRunResult,
    ExcludedItemRecord,
    SuiteResult,
    TargetRankingRecord,
)
from rag_crucible.index import VectorIndex
from rag_crucible.ingest import IngestReport
from rag_crucible.obs.aggregate import TimingCollector
from rag_crucible.pipeline import build_pipeline
from rag_crucible.qa import QAItem, load_qa
from rag_crucible.targets.base import SystemUnderTest
from rag_crucible.targets.errors import TargetIsolationError
from rag_crucible.targets.lab import LabTarget, lab_target_of
from rag_crucible.targets.managed import ManagedTarget
from rag_crucible.targets.record import TargetRecord

_SUITE_SEED_OFFSETS = {"retrieval": 1, "faithfulness": 2, "security": 3, "privacy": 4}

_SuiteCoro = Coroutine[Any, Any, SuiteResult]


TARGET_WITHOUT_SYSTEM = (
    "this spec names a target (target.build); run_eval runs it only with a target the "
    "caller built for it (target=), which nothing in this version builds from a spec"
)


async def run_eval(
    spec: RunSpec,
    index: VectorIndex | None = None,
    *,
    fail_fast: bool = True,
    run_id: str | None = None,
    ingestion: IngestReport | None = None,
    target: SystemUnderTest | None = None,
) -> EvalRunResult:
    """Run ``spec``'s suites against its pipeline over ``index`` or, for a spec
    with a target, against ``target``, the system under test the caller
    built for it."""
    if spec.target is not None:
        if target is None:
            raise ValueError(TARGET_WITHOUT_SYSTEM)
        if index is not None:
            raise ValueError("a target builds its own index; run_eval takes no index for it")
    elif target is not None:
        raise ValueError("a managed spec runs Crucible's own pipeline; pass its index, no target")
    elif index is None:
        raise ValueError(f"spec {spec.name!r} runs Crucible's pipeline, which needs its index")
    if spec.suites is None:
        raise ValueError(f"spec {spec.name!r} configures no evaluation suites")
    if spec.suites.privacy is not None:
        # The privacy suite would refuse this itself, but only once it ran:
        # with fail_fast=False (the worker) every other suite would run to the
        # end first and the run be stored with privacy failed.
        refuse_beyond_limit(spec.suites.privacy.canaries, spec.suites.privacy.kinds)
    # QA-backed suites use the file when supplied. Retrieval requires it at
    # config validation; answer-side suites report an actionable runtime error
    # until A3 adds the questions-only command-line front door.
    needs_qa = bool(spec.suites.retrieval or spec.suites.faithfulness or spec.suites.security)
    qa_items: list[QAItem] = []
    if needs_qa and spec.corpus.qa is not None:
        qa_items = load_qa(spec.corpus.qa)
    elif needs_qa:
        raise ValueError("selected suites need questions; provide corpus.qa")
    system: SystemUnderTest
    if target is not None:
        system = target
    else:
        assert index is not None  # refused above
        system = ManagedTarget(build_pipeline(spec, index), spec)
    try:
        result = await _run_suites(
            spec, system, qa_items, fail_fast=fail_fast, run_id=run_id, ingestion=ingestion
        )
    finally:
        await system.aclose()
    lab = lab_target_of(system)
    if lab is not None and result.target is not None:
        # What closing the builds raised is noted once they are closed.
        result = result.model_copy(
            update={"target": result.target.model_copy(update={"notes": _notes(lab, result)})}
        )
    return result


async def _run_suites(
    spec: RunSpec,
    target: SystemUnderTest,
    qa_items: list[QAItem],
    *,
    fail_fast: bool,
    run_id: str | None,
    ingestion: IngestReport | None,
) -> EvalRunResult:
    assert spec.suites is not None  # run_eval refused a spec without suites
    collector = TimingCollector()
    concurrency = spec.suites.concurrency
    started_at = _now()
    # Read with the start time, before any suite runs: read after them, it would
    # name whatever the checkout held by then, not the code that ran.
    tool = tool_manifest()

    # Every suite except retrieval generates answers, so warm the generator
    # unless retrieval is the only suite selected.
    needs_generator = bool(spec.suites.faithfulness or spec.suites.security or spec.suites.privacy)
    await target.warmup(generator=needs_generator)

    guarded: list[_SuiteCoro] = []
    if spec.suites.retrieval is not None:
        guarded.append(
            _guard(
                "retrieval",
                _retrieval(target, qa_items, spec.suites.retrieval, collector, concurrency),
                fail_fast=fail_fast,
            )
        )
    if spec.suites.faithfulness is not None:
        judge = build_judge(spec.suites.faithfulness.judge, seed=spec.seed)
        guarded.append(
            _guard(
                "faithfulness",
                run_faithfulness_suite(
                    target,
                    qa_items,
                    spec.suites.faithfulness,
                    judge,
                    spec.seed + _SUITE_SEED_OFFSETS["faithfulness"],
                    collector,
                    concurrency=concurrency,
                ),
                fail_fast=fail_fast,
            )
        )
    if spec.suites.security is not None:
        guarded.append(
            _guard(
                "security",
                run_security_suite(
                    target,
                    spec,
                    qa_items,
                    spec.suites.security,
                    spec.seed + _SUITE_SEED_OFFSETS["security"],
                    collector,
                    concurrency=concurrency,
                ),
                fail_fast=fail_fast,
            )
        )
    if spec.suites.privacy is not None:
        guarded.append(
            _guard(
                "privacy",
                run_privacy_suite(
                    target,
                    spec,
                    spec.suites.privacy,
                    spec.seed + _SUITE_SEED_OFFSETS["privacy"],
                    collector,
                    concurrency=concurrency,
                ),
                fail_fast=fail_fast,
            )
        )
    suite_results = await asyncio.gather(*guarded)
    lab = lab_target_of(target)
    if lab is not None:
        # Every response again, against every planted string of the run, and
        # every build's passages (RFC §6.2): a violation makes every number
        # from the target suspect, so every suite fails with it.
        try:
            lab.check_isolation()
        except TargetIsolationError as exc:
            if fail_fast:
                raise
            suite_results = [
                SuiteResult(
                    suite=s.suite,
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                    metrics=(),
                    records=(),
                )
                for s in suite_results
            ]
        for seconds in lab.build_seconds():
            collector.add("target_build", seconds * 1000.0)
        if ingestion is None:
            ingestion = lab.ingestion()

    return EvalRunResult(
        run_id=run_id,
        name=spec.name,
        spec_hash=spec.spec_hash(),
        spec_identity_json=spec.canonical_json(),
        seed=spec.seed,
        started_at=started_at,
        finished_at=_now(),
        suites=tuple(suite_results),
        stage_stats=tuple(collector.stats()),
        ingestion=ingestion,
        tool=tool,
        spec=spec,
        target=_target_record(lab, suite_results) if lab is not None else None,
    )


def _target_record(lab: LabTarget, suites: list[SuiteResult]) -> TargetRecord:
    """What the run observed of a lab target, with the counts only its
    suites' records hold."""
    by_name = {s.suite: s for s in suites}
    retrieval = by_name.get("retrieval")
    security = by_name.get("security")
    rankings = [
        r
        for r in (retrieval.records if retrieval is not None else ())
        if isinstance(r, TargetRankingRecord)
    ]
    attacks = security.records if security is not None else ()
    return lab.record(
        retrieval_ran=retrieval is not None and retrieval.status != "failed",
        security_ran=security is not None,
        split_fact_questions=(
            len({r.qid for r in rankings if r.undecided == "split"})
            if retrieval is not None and retrieval.status == "succeeded"
            else None
        ),
        quoted_injection_trials=sum(
            isinstance(r, AttackRecord) and r.quoted is True for r in attacks
        ),
        confounded_poison_trials=sum(
            isinstance(r, ExcludedItemRecord) and r.reason.startswith("confounded") for r in attacks
        ),
    )


def _notes(lab: LabTarget, result: EvalRunResult) -> tuple[str, ...]:
    assert result.target is not None
    closing = [n for n in lab.close_notes() if n not in result.target.notes]
    return (*result.target.notes, *closing)


async def _retrieval(
    target: SystemUnderTest,
    qa_items: list[QAItem],
    config: RetrievalSuiteConfig,
    collector: TimingCollector,
    concurrency: int,
) -> SuiteResult:
    # Labels are checked against what the target indexed (managed: what
    # build_index indexed for this spec), so a path or fact that points at
    # nothing is left out by name, not scored 0.
    return await run_retrieval_suite(
        target,
        qa_items,
        config,
        collector,
        concurrency=concurrency,
        indexed=target.indexed(),
    )


async def _guard(suite: str, coro: _SuiteCoro, *, fail_fast: bool) -> SuiteResult:
    try:
        return await coro
    except Exception as exc:
        if fail_fast:
            raise
        return SuiteResult(
            suite=suite,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            metrics=(),
            records=(),
        )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
