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
managed target wrapping it. A spec with a target (your own RAG) runs with a
``target`` built for it: ``open_target`` builds one from the spec in the
order RFC §6.7 sets (the code notice and the disclosure, the import, the SDK
scan and the store gate, the isolation probe, the scan again, then the clean
build and the first question, and what the run will not measure and its
plan), and ``run_eval`` checks its isolation again
once the suites end. Its result records the target
(``EvalRunResult.target``) and its builds' times (``target_build``). Providers are warmed
before any timed work so lazy model loads don't pollute latency stats. Seed
discipline: each suite derives its own child seed (spec.seed + fixed offset),
so adding a suite never perturbs another suite's sampling. Generation takes
spec.seed itself: the pipeline and an LLM judge pass it to their models.
"""

from __future__ import annotations

import asyncio
import os
import secrets
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_crucible.attacks import refuse_beyond_limit
from rag_crucible.config import DEFENDED_ARM, RetrievalSuiteConfig, RunSpec
from rag_crucible.dataflow import (
    ACKNOWLEDGE_HINT,
    TARGET_NOT_KNOWN,
    Command,
    Flow,
    asking_destinations,
    code_notice,
    describe_flows,
    needs_acknowledgement,
    render_disclosure,
    shown_ref,
)
from rag_crucible.eval.faithfulness import run_faithfulness_suite
from rag_crucible.eval.judge import EntailmentJudge, LlmJudge, build_judge
from rag_crucible.eval.manifest import tool_manifest
from rag_crucible.eval.preview import (
    CONNECTED_FIRST,
    answers_only,
    clean_needed,
    connected_unmeasurable,
    contexts_not_reported,
    first_answer_limits,
    passages_needed,
    plan_lines,
    plan_run,
    unmeasurable,
    unmeasurable_lines,
)
from rag_crucible.eval.privacy import run_privacy_suite
from rag_crucible.eval.retrieval import run_retrieval_suite
from rag_crucible.eval.security import run_security_suite
from rag_crucible.eval.types import (
    AttackRecord,
    EvalRunResult,
    ExcludedItemRecord,
    FaithfulnessRecord,
    HostedRole,
    SuiteResult,
    TargetRankingRecord,
    kept_text,
)
from rag_crucible.index import VectorIndex
from rag_crucible.ingest import IngestReport
from rag_crucible.obs.aggregate import TimingCollector
from rag_crucible.pipeline import build_pipeline
from rag_crucible.qa import QAItem, load_qa
from rag_crucible.targets.attribution import in_score_order
from rag_crucible.targets.base import Observation, SystemUnderTest
from rag_crucible.targets.coerce import Reading, ReadPassage
from rag_crucible.targets.connected import (
    ConnectedTarget,
    connected_target_of,
    http_runtime,
    python_answerer,
    python_runtime,
    repeats,
)
from rag_crucible.targets.errors import (
    TargetCallFailed,
    TargetIsolationError,
    TargetLoadError,
    TargetNotAcknowledged,
    TargetPreflightError,
    stored_error_text,
)
from rag_crucible.targets.importer import (
    CodeFiles,
    code_files,
    code_sha256,
    import_target,
    target_git_state,
)
from rag_crucible.targets.isolation import probe_handed, run_probe
from rag_crucible.targets.lab import LabTarget, lab_target_of
from rag_crucible.targets.managed import ManagedTarget
from rag_crucible.targets.reasons import empty_answer
from rag_crucible.targets.record import TargetRecord
from rag_crucible.targets.refs import LocatedRef, check_location, locate, mode_of, parse_ref
from rag_crucible.targets.scrub import SUITE_ERROR_CHARS, EchoScrubber, Scrubber, cap
from rag_crucible.targets.sdkscan import (
    SdkScan,
    scan_modules,
    snapshot,
    store_gate_message,
    unacknowledged_stores,
)

# What a defense costs on questions nobody attacked: the good answers it loses and
# the answers it withholds. With neither measured, its benefit stands alone.
COST_METRICS = ("clean_answer_accuracy", "clean_abstention_rate")

_SUITE_SEED_OFFSETS = {"retrieval": 1, "faithfulness": 2, "security": 3, "privacy": 4}

_SuiteCoro = Coroutine[Any, Any, SuiteResult]


TARGET_WITHOUT_SYSTEM = (
    "this spec names a target (target.build); run_eval runs it only with a target built "
    "for it (target=): open_target(spec, acks) builds one from the spec"
)
NOTHING_HANDED = "nothing was handed to build()"
# A connected target has no build(): it is sent questions.
NOTHING_SENT = "nothing was sent"


def outbound_refused(handed: str = NOTHING_HANDED) -> str:
    """Why the run stops when run content leaving was not acknowledged, and what
    build() had been handed by then (``OUTBOUND_NOT_ACKNOWLEDGED`` before
    anything was)."""
    return (
        "run content would go to a remote or unknown destination listed above; "
        f"{ACKNOWLEDGE_HINT} to send it. {handed[:1].upper()}{handed[1:]}"
    )


OUTBOUND_NOT_ACKNOWLEDGED = outbound_refused()


LAB_WITHOUT_DOCS = (
    "{ref} takes the documents to index, so it builds a lab, and this scan names no folder of "
    "documents to hand it; pass the folder (rag-crucible scan DOCS --questions Q --target {ref}), "
    "or name a function that answers questions (a connected target)"
)
CONNECTED_STORES = (
    "{ref} takes a question, so it answers questions (a connected target), which is handed no "
    "document; --allow-store acknowledges a store build() may write to, so drop it"
)
CONNECTED_LINE = (
    "mode: {ref} takes a question, so it is a connected target: it is asked questions only, "
    "handed no document, and the security and privacy suites are skipped for it"
)
LAB_LINE = (
    "mode: {ref} takes the documents to index, so it is a lab target: it is handed the "
    "documents, and the suites selected plant theirs in builds of their own"
)


CONNECTED_DEFENDED = (
    "{ref} takes a question, so it answers questions (a connected target), which is handed no "
    "document to be attacked with; --defended names a second build function, so --target must "
    "be one too"
)
DEFENDED_NOT_A_BUILD = (
    "{ref} takes a question; --defended names a function like --target's, one that takes the "
    "documents to index and returns what answers questions"
)


RULES_LINE = (
    "  Each call must build a NEW index from the documents it is given, never a store you "
    "serve from (docs/targets.md#rules)"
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
            raise ValueError(
                "a target builds its own index; run_eval takes no index for it"
                if spec.target.mode == "lab"
                else "a connected target is a system you already run, which Crucible only asks "
                "questions; run_eval takes no index for it"
            )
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
    # A connected target's security suite is skipped, asking nothing.
    connected = spec.target is not None and spec.target.mode == "connected"
    needs_qa = bool(
        spec.suites.retrieval
        or spec.suites.faithfulness
        or (spec.suites.security and not connected)
    )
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
    opened = lab_target_of(system) or connected_target_of(system)
    if opened is not None and result.target is not None:
        # What closing the builds raised is noted once they are closed.
        result = result.model_copy(
            update={"target": result.target.model_copy(update={"notes": _notes(opened, result)})}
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
    # A failed suite's error names each question of the run it quotes by its
    # qid: a provider's error text can echo the prompt it was sent.
    labels: dict[str, str] = {}
    for item in qa_items:
        labels.setdefault(item.question, f"[question {item.qid}]")
    echoes = EchoScrubber(labels)

    guarded: list[_SuiteCoro] = []
    judge: EntailmentJudge | None = None
    if spec.suites.retrieval is not None:
        guarded.append(
            _guard(
                "retrieval",
                _retrieval(target, qa_items, spec.suites.retrieval, collector, concurrency),
                fail_fast=fail_fast,
                echoes=echoes,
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
                echoes=echoes,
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
                echoes=echoes,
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
                echoes=echoes,
            )
        )
    suite_results = await asyncio.gather(*guarded)
    lab = lab_target_of(target)
    connected = connected_target_of(target)
    opened = lab or connected
    if opened is not None and opened.preflight_ms is not None:
        # The first question's one call: the preflight made it, and every
        # suite after reused its answer from the memo, which adds no sample.
        collector.add("target", opened.preflight_ms)
        if isinstance(opened, LabTarget) and opened.defended_preflight_ms is not None:
            collector.add("target", opened.defended_preflight_ms)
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
                    error=_suite_error(exc, echoes),
                    metrics=(),
                    records=(),
                )
                for s in suite_results
            ]
        for seconds in lab.build_seconds():
            collector.add("target_build", seconds * 1000.0)
        if ingestion is None:
            ingestion = lab.ingestion()
    record: TargetRecord | None = None
    if lab is not None:
        record = _target_record(lab, suite_results)
    elif connected is not None:
        suite_results = _connected_stored(connected, suite_results)
        record = _connected_record(connected, suite_results)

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
        target=record,
        request_settings=_request_settings(target if needs_generator else None, judge),
    )


def _request_settings(
    target: SystemUnderTest | None, judge: EntailmentJudge | None
) -> dict[HostedRole, dict[str, Any]] | None:
    """What the run asked of each hosted model (result schema 24). ``target`` is
    the system whose generator answered, None when none did. A target of your own
    calls its model itself."""
    asked: dict[HostedRole, dict[str, Any] | None] = {
        "generator": target.request_settings() if isinstance(target, ManagedTarget) else None,
        "judge": judge.request_settings() if isinstance(judge, LlmJudge) else None,
    }
    return {role: carried for role, carried in asked.items() if carried is not None} or None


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
        cost_measured=security is None
        or security.status != "succeeded"
        or any(
            m.name in COST_METRICS
            and m.variant == f"defense={DEFENDED_ARM}"
            and m.value is not None
            for m in security.metrics
        ),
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


def _connected_stored(target: ConnectedTarget, suites: list[SuiteResult]) -> list[SuiteResult]:
    """The suites as a connected target's records are stored (RFC §6.5): each
    answer as ``ConnectedTarget.stored_answer`` keeps it, and the claims read
    from it as ``stored_claims`` does. Every metric was computed on the whole
    answer and claims first. It runs on the result ``run_eval`` builds, before
    any copy is made, so every text is still there (``kept_text``)."""
    stored: list[SuiteResult] = []
    for suite in suites:
        records = []
        for record in suite.records:
            if isinstance(record, FaithfulnessRecord):
                whole_answer = kept_text(record.answer, f"{record.qid}'s answer")
                answer = target.stored_answer(whole_answer)
                whole = [kept_text(c.claim, f"{record.qid}'s claim") for c in record.claims]
                kept = target.stored_claims(whole)
                target.count_cut(
                    int(answer != whole_answer),
                    sum(a != b for a, b in zip(kept, whole, strict=True)),
                )
                claims = tuple(
                    c.model_copy(update={"claim": text})
                    for c, text in zip(record.claims, kept, strict=True)
                )
                record = record.model_copy(update={"answer": answer, "claims": claims})
            records.append(record)
        stored.append(suite.model_copy(update={"records": tuple(records)}))
    return stored


def _connected_record(target: ConnectedTarget, suites: list[SuiteResult]) -> TargetRecord:
    """What the run observed of a connected target."""
    retrieval = next((s for s in suites if s.suite == "retrieval"), None)
    measured = retrieval is not None and retrieval.status == "succeeded"
    records = retrieval.records if retrieval is not None and measured else ()
    rankings = [r for r in records if isinstance(r, TargetRankingRecord)]
    return target.record(
        retrieval_ran=measured,
        split_fact_questions=(
            len({r.qid for r in rankings if r.undecided == "split"}) if measured else None
        ),
    )


def _notes(opened: LabTarget | ConnectedTarget, result: EvalRunResult) -> tuple[str, ...]:
    assert result.target is not None
    closing = [n for n in opened.close_notes() if n not in result.target.notes]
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


async def _guard(
    suite: str, coro: _SuiteCoro, *, fail_fast: bool, echoes: EchoScrubber
) -> SuiteResult:
    try:
        return await coro
    except Exception as exc:
        if fail_fast:
            raise
        return SuiteResult(
            suite=suite,
            status="failed",
            error=_suite_error(exc, echoes),
            metrics=(),
            records=(),
        )


def _suite_error(exc: BaseException, echoes: EchoScrubber) -> str:
    """A failed suite's error as it is stored: the exception's type and text,
    each question of the run it quotes replaced by its qid's label (``echoes``:
    ``[question q005]``), then the secret-named environment values scrubbed as
    B1f's record of a failed call scrubs them (``targets.scrub``), cut to
    ``SUITE_ERROR_CHARS``. Crucible's own messages name a question and never
    quote one, but a provider's or a target's error text can echo what it was
    sent, the key included. A provider's body excerpt is cut after the
    replacement too (``stored_error_text``). Under ``fail_fast`` the exception
    is raised whole instead: the terminal is the user's own screen, not a
    stored copy."""
    return cap(stored_error_text(exc, echoes, Scrubber.from_environment()), SUITE_ERROR_CHARS)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ------------------------------------------------------------- opening a target


def _refuse(_: Sequence[Flow]) -> bool:
    return False


def _silent(_: str) -> None:
    return None


@dataclass(frozen=True)
class TargetAcknowledgements:
    """What the caller of ``open_target`` acknowledged, and how it is asked and
    told (RFC §6.7, as amended by A2).

    ``outbound`` is asked, with the flows, when run content may leave the process
    (B3): ``--yes``, ``RAG_CRUCIBLE_ASSUME_YES=1`` or a yes at a terminal; False
    stops the run. It is asked again when a later scan finds a destination it
    was not answered for. ``allow_store`` names the vector-store SDKs ``--allow-store``
    acknowledged (the spec's ``target.stores`` count too); nothing else answers
    for one. ``say`` prints one line. There is no code acknowledgement: naming a
    target in your own spec or command is consent to run it."""

    outbound: Callable[[Sequence[Flow]], bool] = _refuse
    allow_store: frozenset[str] = field(default_factory=frozenset)
    say: Callable[[str], None] = _silent
    command: Command = "eval"


async def open_target(
    spec: RunSpec,
    acks: TargetAcknowledgements,
    *,
    spec_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
    mode_from_signature: bool = False,
    run_id: str | None = None,
) -> LabTarget | ConnectedTarget:
    """Open the target a spec names, in the order RFC §6.7 sets, every step
    before the next. For a lab target (``build:``):

    1. locate the ref's file without importing it, and refuse one outside the
       spec's folder, ``target.app_dir`` and the current directory, or inside the
       corpus folder;
    2. print the code notice (which files run, by sha256) and the outbound
       disclosure; ask when a tracing variable already sends run content out;
    3. import the code (``target.load`` too), and read what it imports
       (``sdkscan``): a vector-store SDK no acknowledgement names stops the run
       (exit 2), and a model API, HTTP client or exporter makes the flow
       ``unknown`` and asks;
    4. run the isolation probe (two tiny builds), then scan again: a store a
       framework imported lazily stops the run before the corpus is handed over;
    5. build the clean corpus and ask the first question (preflight); then
       say what the run will not measure, read from that answer and the
       spec, and the plan: the documents each build will be handed and
       about how many calls it makes (``rag_crucible.eval.preview``, RFC
       §3.7).

    A connected Python target (``answer:``) takes steps 1 to 3 (no store gate:
    it is handed no document, and a store it imports is a destination the
    questions may reach), then its first question twice (preflight: a shape
    check, and whether answers repeat), what the run will not measure, and the
    plan. An HTTP target (``url:``) runs no code here: its disclosure (its URL,
    classified as every flow is: a remote or unknown one asks, a loopback one
    does not), then the same preflight. ``run_id`` is the run's id, which an
    HTTP target's ``{call_id}`` is derived from (a fresh one when None).

    ``mode_from_signature``: the ref was typed on the command line
    (``scan --target``), with no spec key to name its mode, so right after the
    import its signature names it (``mode_of``, A3): one that takes a question
    is a connected target, and the spec is switched to ``answer:`` (the target's
    ``run_spec`` holds it); one that cannot be told stops the run (exit 2)
    before anything is built, and so does a lab target in a scan with no
    folder of documents.

    Returns the ``LabTarget`` (its clean build made) or the ``ConnectedTarget``,
    for ``run_eval``. Raises ``TargetLoadError`` (and ``TargetNotAcknowledged``)
    for exit 2, ``TargetIsolationError``, ``TargetBuildError`` or
    ``TargetPreflightError`` for exit 1; nothing planted is handed over before
    any of them."""
    config = spec.target
    if config is None:
        raise ValueError(f"spec {spec.name!r} names no target")
    env = os.environ if environ is None else environ
    if config.url is not None:
        return await _open_http(spec, acks, env, run_id=run_id)
    base = (spec_dir if spec_dir is not None else Path.cwd()).resolve()
    app_dir = (config.app_dir if config.app_dir is not None else base).resolve()
    roots = tuple(dict.fromkeys((base, app_dir, Path.cwd().resolve())))
    docs_dir = spec.corpus.documents
    key = "target.build" if config.build is not None else "target.answer"
    located = _located(config.ref, key, base, app_dir, roots, docs_dir)
    load = (
        _located(config.load, "target.load", base, app_dir, roots, docs_dir)
        if config.load is not None
        else None
    )
    guarded = (
        _located(config.defended, "target.defended", base, app_dir, roots, docs_dir)
        if config.defended is not None
        else None
    )
    digest = code_sha256(located.file)
    files = [(located.file, digest)]
    if guarded is not None and guarded.file != located.file:
        files.append((guarded.file, code_sha256(guarded.file)))
    if load is not None:
        files.append((load.file, code_sha256(load.file)))
    acks.say(code_notice(files))
    if config.code_sha256 is not None and config.code_sha256 != digest:
        acks.say(
            f"note: {located.file.name} has changed since this spec recorded its sha256 "
            f"({config.code_sha256[:12]}); this run runs the file as it is now ({digest[:12]})"
        )
    # A ref typed with DOCS is a lab or a connected target by its signature,
    # read after the import: until then, its flow promises neither.
    pending = mode_from_signature and config.mode == "lab"
    flows = describe_flows(spec, acks.command, environ=env, signature_pending=pending)
    for line in render_disclosure(flows):
        acks.say(line)
    # What the user answered yes for, destination by destination: one the scan
    # finds later is disclosed and asked about again (B3).
    answered: frozenset[str] = frozenset()
    if needs_acknowledgement(flows):
        if not acks.outbound(flows):
            # Before the import nothing was sent or handed, in either mode; a
            # ref whose mode is still pending may have no build() at all.
            named_build = config.mode == "lab" and not pending
            raise TargetNotAcknowledged(
                OUTBOUND_NOT_ACKNOWLEDGED if named_build else outbound_refused(NOTHING_SENT)
            )
        answered = asking_destinations(flows)

    before = snapshot()
    builder = import_target(located, app_dir=app_dir)
    if mode_from_signature:
        shown = shown_ref(config.ref)
        mode = mode_of(builder, shown)
        if mode == "lab" and config.mode == "connected":
            raise TargetLoadError(LAB_WITHOUT_DOCS.format(ref=shown))
        if mode == "connected" and config.defended is not None:
            raise TargetLoadError(CONNECTED_DEFENDED.format(ref=shown))
        if mode == "connected" and config.mode == "lab":
            if config.stores:
                raise TargetLoadError(CONNECTED_STORES.format(ref=shown))
            spec = as_connected(spec)
            config = spec.target
            assert config is not None
            acks.say(CONNECTED_LINE.format(ref=shown))
        elif pending:
            acks.say(LAB_LINE.format(ref=shown))
        if pending:
            # What it receives now that its mode is known.
            for line in render_disclosure(describe_flows(spec, acks.command, environ=env)):
                acks.say(line)
    user_roots = tuple(
        dict.fromkeys(
            [
                located.file.parent,
                app_dir,
                *(ref.file.parent for ref in (guarded, load) if ref is not None),
            ]
        )
    )
    if config.mode == "connected":
        return await _open_python_connected(
            spec,
            acks,
            builder,
            located=located,
            digest=digest,
            env=env,
            before=before,
            answered=answered,
            user_roots=user_roots,
        )
    if not callable(builder):
        raise TargetLoadError(
            f"{config.build} is a {type(builder).__name__}, not a function: target.build names "
            "a function that takes the documents to index and returns what answers questions"
        )
    defended = import_target(guarded, app_dir=app_dir) if guarded is not None else None
    if guarded is not None:
        assert config.defended is not None
        if not callable(defended):
            raise TargetLoadError(
                f"{config.defended} is a {type(defended).__name__}, not a function: "
                "target.defended names a function like target.build, with your defense in it"
            )
        second = shown_ref(config.defended)
        if mode_from_signature and mode_of(defended, second) == "connected":
            raise TargetLoadError(DEFENDED_NOT_A_BUILD.format(ref=second))
    extra_loader = import_target(load, app_dir=app_dir) if load is not None else None
    if load is not None and not callable(extra_loader):
        raise TargetLoadError(f"{config.load} is not a function: target.load takes a path")
    own = (
        located.module_name,
        *(ref.module_name for ref in (guarded, load) if ref is not None),
    )
    scan = scan_modules(before, user_roots=user_roots, own=own, environ=env)
    answered = _acknowledge_scan(
        spec, acks, scan, env, answered, after="the import", handed=NOTHING_HANDED
    )

    lab = LabTarget(
        spec,
        builder,
        ref=config.ref,
        extra_loader=extra_loader,
        code_sha256=digest,
        user_roots=user_roots,
        defended=defended,
    )
    lab.scan = scan
    lab.stores_acknowledged = tuple(sorted({*acks.allow_store, *config.stores}))
    try:
        qa_items = load_qa(spec.corpus.qa) if spec.corpus.qa is not None else []
        acks.say(_builds_line(spec))
        acks.say(RULES_LINE)
        probe = await run_probe(lab, qa_items, stores=scan.stores)
        acks.say(f"probe: {probe.summary}")
        if defended is not None:
            probe = await run_probe(lab, qa_items, stores=scan.stores, defended=True)
            acks.say(f"probe of target.defended: {probe.summary}")
        later = scan_modules(before, user_roots=user_roots, own=own, environ=env)
        if later.added_since(scan) != SdkScan():
            scan = scan.merged(later)
            lab.scan = scan
            _acknowledge_scan(
                spec,
                acks,
                scan,
                env,
                answered,
                after="the probe's builds",
                handed=probe_handed(probe),
            )
        found = code_files(user_roots)
        commit, dirty = target_git_state(located.file, _paths(found, user_roots))
        lab.identify(code_sha256=digest, code_files=found, commit=commit, dirty=dirty)
        first = await _preflight(spec, lab, qa_items)
        guarded_first = (
            await _preflight(spec, lab, qa_items, defended=True) if defended is not None else None
        )
        plan = await plan_run(
            spec,
            lab,
            qa_items,
            faithfulness_seed=spec.seed + _SUITE_SEED_OFFSETS["faithfulness"],
            security_seed=spec.seed + _SUITE_SEED_OFFSETS["security"],
            privacy_seed=spec.seed + _SUITE_SEED_OFFSETS["privacy"],
        )
        observation = first.observation if first is not None else None
        unmeasured = unmeasurable(spec, lab, observation, qa_items, plan)
        if first is not None:
            for line in first.lines(passages_needed(unmeasured)):
                acks.say(line)
        if guarded_first is not None:
            for line in guarded_first.lines(0, of="preflight of target.defended"):
                acks.say(line)
        limits = first_answer_limits(spec, lab, observation, qa_items, plan)
        for line in unmeasurable_lines(unmeasured, asked=first is not None, limits=limits):
            acks.say(line)
        for line in plan_lines(spec, plan):
            acks.say(line)
    except BaseException:
        await lab.aclose()
        used = namespaces_line(lab)
        if used is not None:
            acks.say(used)
        raise
    return lab


def as_connected(spec: RunSpec) -> RunSpec:
    """``spec`` with its typed ref read as a connected target's (``answer:``),
    at a connected target's defaults: nothing is handed over, so nothing is
    filtered."""
    assert spec.target is not None and spec.target.build is not None
    raw = spec.model_dump(mode="json")
    target = raw["target"]
    target["answer"] = target.pop("build")
    for key in ("load", "build_timeout_s", "stores"):
        target.pop(key, None)
    raw["ingest"] = {**raw["ingest"], "filters": [], "max_filter_drop_rate": None}
    return RunSpec.model_validate(raw)


def namespaces_line(lab: LabTarget | ConnectedTarget) -> str | None:
    """Every namespace a run's builds used, by build, as a run that stopped
    prints it (nothing is written to record them then); None before any build,
    and for a connected target, which builds nothing."""
    if not isinstance(lab, LabTarget):
        return None
    used = lab.namespaces()
    if not used:
        return None
    return "namespaces used: " + ", ".join(f"{ns} ({build})" for ns, build in used)


async def _open_python_connected(
    spec: RunSpec,
    acks: TargetAcknowledgements,
    obj: Any,
    *,
    located: LocatedRef,
    digest: str,
    env: Mapping[str, str],
    before: frozenset[str],
    answered: frozenset[str],
    user_roots: Sequence[Path],
) -> ConnectedTarget:
    """A connected Python target, its code imported: what it imports (no store
    gate), then the preflight."""
    config = spec.target
    assert config is not None
    scan = scan_modules(before, user_roots=user_roots, own=(located.module_name,), environ=env)
    _acknowledge_scan(spec, acks, scan, env, answered, after="the import", handed=NOTHING_SENT)
    answerer = python_answerer(
        obj, ref=shown_ref(config.ref), concurrency=config.concurrency, input_key=config.input_key
    )
    target = ConnectedTarget(
        spec,
        answerer,
        runtime=python_runtime(spec, user_roots=user_roots),
        ref=config.ref,
        kind="python",
    )
    target.scan = scan
    found = code_files(user_roots)
    target.code_sha256 = digest
    target.code_files = found
    target.commit, target.dirty = target_git_state(located.file, _paths(found, user_roots))
    return await _connected_preflight(spec, acks, target)


async def _open_http(
    spec: RunSpec, acks: TargetAcknowledgements, env: Mapping[str, str], *, run_id: str | None
) -> ConnectedTarget:
    """An HTTP target: its disclosure (and B3's question for a remote or unknown
    URL), its client, then the preflight. No code of the target's runs here."""
    from rag_crucible.targets.http import HttpAnswerer

    config = spec.target
    assert config is not None
    flows = describe_flows(spec, acks.command, environ=env)
    for line in render_disclosure(flows):
        acks.say(line)
    if needs_acknowledgement(flows) and not acks.outbound(flows):
        raise TargetNotAcknowledged(outbound_refused(NOTHING_SENT))
    http = config.http_target()
    runtime = http_runtime(spec)
    client = HttpAnswerer(
        http,
        # {call_id} is derived from it; a library caller's run has its own.
        run_id=run_id if run_id is not None else secrets.token_hex(16),
        scrubber=runtime.scrubber,
        environ=env,
    )
    target = ConnectedTarget(
        spec, client.answerer(), runtime=runtime, ref=http.target_url.shown, kind="http", cut=True
    )
    return await _connected_preflight(spec, acks, target)


async def _connected_preflight(
    spec: RunSpec, acks: TargetAcknowledgements, target: ConnectedTarget
) -> ConnectedTarget:
    """A connected target's first question, asked twice (RFC §6.2: a shape check,
    and whether answers repeat; the first answer is the suites'), what the run
    will not measure, and the plan. The run stops (exit 1) when the first call
    fails."""
    try:
        await target.start()
        qa_items = load_qa(spec.corpus.qa) if spec.corpus.qa is not None else []
        asks = _connected_asks(spec)
        first: _FirstAnswer | None = None
        if asks and qa_items:
            question = qa_items[0].question
            try:
                observation = await target.ask(question)
            except TargetCallFailed as failure:
                reading = target.reading(question)
                read = f"; read: {reading.read_from}" if reading is not None else ""
                raise TargetPreflightError(
                    f"preflight: the first question failed ({failure.kind}, {qa_items[0].qid}): "
                    f"{failure.message}{read}; nothing else was sent"
                ) from None
            target.preflight_ms = observation.timings.get("target")
            reading = target.reading(question)
            assert reading is not None
            first = _FirstAnswer(observation, reading)
            try:
                again = await target.ask_again(question)
            except TargetCallFailed as failure:
                target.preflight_note = (
                    "whether answers repeat is unknown: the preflight's second call for the "
                    f"first question failed ({failure.kind})"
                )
            else:
                target.repeatable = repeats(observation, again)
        unmeasured = connected_unmeasurable(spec, target, qa_items)
        if first is not None:
            lines = first.lines(0)
            repeat = {True: "yes", False: "no", None: "unknown"}[target.repeatable]
            lines[0] += f" · answers repeat: {repeat}"
            for line in lines:
                acks.say(line)
        for line in unmeasurable_lines(
            unmeasured, asked=first is not None, limits=(CONNECTED_FIRST,)
        ):
            acks.say(line)
        calls = len({item.question for item in qa_items}) + 1 if asks and qa_items else 0
        assert spec.target is not None
        acks.say(
            f"plan: no builds (a connected target is handed no document) · about {calls} target "
            f"calls at concurrency {spec.target.concurrency}"
        )
    except BaseException:
        await target.aclose()
        raise
    return target


def _connected_asks(spec: RunSpec) -> bool:
    """Whether a suite selected asks a connected target questions."""
    suites = spec.suites
    return suites is not None and bool(suites.retrieval or suites.faithfulness)


def _located(
    ref_text: str,
    key: str,
    base: Path,
    app_dir: Path,
    roots: Sequence[Path],
    docs_dir: Path | None,
) -> LocatedRef:
    """The file a target ref names, found without importing anything, and
    refused outside ``roots`` or inside the corpus folder."""
    ref = parse_ref(ref_text)
    if ref.kind not in ("file", "module"):
        raise TargetLoadError(
            f"{key}: {ref_text} is not a Python ref: name a function as path/to/file.py:attr "
            "or package.module:attr (an HTTP endpoint is target.url)"
        )
    located = locate(ref, base_dir=base, app_dir=app_dir)
    check_location(located, roots=roots, docs_dir=docs_dir)
    return located


def _acknowledge_scan(
    spec: RunSpec,
    acks: TargetAcknowledgements,
    scan: SdkScan,
    env: Mapping[str, str],
    answered: frozenset[str],
    *,
    after: str,
    handed: str,
) -> frozenset[str]:
    """Print what the target's code imports; stop for a vector store no
    acknowledgement names, and print the disclosure again and ask when run
    content may now reach a destination the user has not answered yes for
    (``answered``). ``handed`` says what build() was handed before (a
    connected target's: ``NOTHING_SENT``). Returns the destinations answered
    for."""
    assert spec.target is not None
    flows = describe_flows(spec, acks.command, environ=env, scan=scan)
    target = next(flow for flow in flows if flow.role == "target")
    imports = target.detail[0].removeprefix(f"{TARGET_NOT_KNOWN}; ")
    acks.say(f"after {after}, {shown_ref(spec.target.ref)}: {imports}")
    missing = unacknowledged_stores(scan, {*acks.allow_store, *spec.target.stores})
    if missing and spec.target.mode == "lab":
        raise TargetNotAcknowledged(
            store_gate_message(missing, env, receives=_build_receives(spec), handed=handed)
        )
    leaving = asking_destinations(flows)
    if leaving - answered:
        for line in render_disclosure(flows):
            acks.say(line)
        if not acks.outbound(flows):
            raise TargetNotAcknowledged(outbound_refused(handed))
        return answered | leaving
    return answered


def _build_receives(spec: RunSpec) -> str:
    """What build() is called with under the suites selected."""
    suites = spec.suites
    received = ["your corpus documents"]
    if suites is not None and suites.security is not None:
        received.append("planted attack documents")
    if suites is not None and suites.privacy is not None:
        received.append("synthetic canaries")
    if len(received) == 1:
        return received[0]
    return f"{', '.join(received[:-1])} and {received[-1]}"


def _paths(found: CodeFiles, roots: Sequence[Path]) -> list[Path]:
    """The files a code-files snapshot names, under the first root that holds each."""
    paths: list[Path] = []
    for relative, _ in found.files:
        for root in roots:
            candidate = Path(root) / relative
            if candidate.is_file():
                paths.append(candidate)
                break
    return paths


def _builds_line(spec: RunSpec) -> str:
    suites = spec.suites
    count = 2 + int(clean_needed(spec))
    if suites is not None and suites.security is not None:
        count += 1
    if suites is not None and suites.privacy is not None:
        count += len(suites.privacy.defenses)
    line = (
        f"build() will be called {count} times: 2 small isolation probes, then the documents of "
        "each run condition."
    )
    if spec.target is None or spec.target.defended is None:
        return line
    # Two probes, the clean corpus and the attacked one.
    return f"{line} target.defended will be called 4 times: 2 probes, clean and attacked."


@dataclass(frozen=True)
class _FirstAnswer:
    """The preflight's answer: the clean build's first question, as read."""

    observation: Observation
    reading: Reading

    def lines(self, passages_needed: int, *, of: str = "preflight") -> list[str]:
        """``preflight: …``: how long the answer took, what was called, where the
        answer and the passages were read from and what the passages carried,
        ``contexts`` and then ``retrieved``; in place of the contexts, when
        there were none, how many metrics need them, said as "answers only"
        only when ``retrieved`` carried no passages either (RFC §3.7). Then the
        reading table's hints, and one for an answer with no text."""
        reading = self.reading
        seconds = self.observation.timings.get("target")
        parts = [
            f"{of}: first answer" + (f" {seconds / 1000.0:.2f} s" if seconds is not None else ""),
            reading.read_from.get("method", "called"),
            f"answer from {reading.read_from.get('answer', 'the response')}",
        ]
        contexts, retrieved = reading.contexts, reading.retrieved
        if contexts is not None:
            parts.append(
                self._passages("contexts", contexts)
                + (", in score order" if contexts and in_score_order(contexts) else "")
            )
        elif retrieved is not None:
            parts.append(contexts_not_reported(passages_needed))
        else:
            parts.append(
                answers_only(passages_needed) if passages_needed else "contexts: not reported"
            )
        if retrieved is not None:
            parts.append(self._passages("retrieved", retrieved))
        hints = list(reading.hints)
        if self.observation.says_nothing:
            hints.append(empty_answer(None, external=True))
        return [" · ".join(parts), *(f"hint: {hint}" for hint in hints)]

    def _passages(self, field: str, passages: Sequence[ReadPassage]) -> str:
        """Where ``field`` was read from and what its passages carried."""
        return (
            f"{field} from {self.reading.read_from.get(field, 'the response')}: "
            f"{len(passages)} passages, text on {sum(p.text is not None for p in passages)}, "
            f"ids on {sum(bool(p.ids) for p in passages)} "
            f"({sum(p.doc_id is not None for p in passages)} resolve), scores on "
            f"{sum(p.score is not None for p in passages)}"
        )


async def _preflight(
    spec: RunSpec, lab: LabTarget, qa_items: Sequence[QAItem], *, defended: bool = False
) -> _FirstAnswer | None:
    """The clean build (``defended``: the second version's), and its first
    question: the run stops here, before any suite, when that call fails. None
    when no suite asks the clean build."""
    if not clean_needed(spec) or not qa_items:
        return None
    clean = await lab.clean(defended=defended)
    first = qa_items[0]
    question = first.question
    try:
        observation = await clean.ask(question)
    except TargetCallFailed as failure:
        reading = clean.reading(question)
        read = f"; read: {reading.read_from}" if reading is not None else ""
        raise TargetPreflightError(
            f"preflight: the first question on the {clean.label} build failed ({failure.kind}, "
            f"{first.qid}): {failure.message}{read}; no attack document or canary was handed "
            "over"
        ) from None
    if defended:
        lab.defended_preflight_ms = observation.timings.get("target")
    else:
        lab.preflight_ms = observation.timings.get("target")
    reading = clean.reading(question)
    assert reading is not None  # a response was read
    return _FirstAnswer(observation, reading)
