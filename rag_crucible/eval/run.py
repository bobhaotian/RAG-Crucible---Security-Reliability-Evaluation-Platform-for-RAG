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
from collections.abc import Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rag_crucible.attacks import refuse_beyond_limit
from rag_crucible.config import RetrievalSuiteConfig, RunSpec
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
from rag_crucible.eval.judge import build_judge
from rag_crucible.eval.manifest import tool_manifest
from rag_crucible.eval.preview import (
    answers_only,
    clean_needed,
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
    SuiteResult,
    TargetRankingRecord,
)
from rag_crucible.index import VectorIndex
from rag_crucible.ingest import IngestReport
from rag_crucible.obs.aggregate import TimingCollector
from rag_crucible.pipeline import build_pipeline
from rag_crucible.qa import QAItem, load_qa
from rag_crucible.targets.attribution import in_score_order
from rag_crucible.targets.base import Observation, SystemUnderTest
from rag_crucible.targets.coerce import Reading, ReadPassage
from rag_crucible.targets.errors import (
    TargetCallFailed,
    TargetIsolationError,
    TargetLoadError,
    TargetNotAcknowledged,
    TargetPreflightError,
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
from rag_crucible.targets.record import TargetRecord
from rag_crucible.targets.refs import LocatedRef, check_location, locate, mode_of, parse_ref
from rag_crucible.targets.sdkscan import (
    SdkScan,
    scan_modules,
    snapshot,
    store_gate_message,
    unacknowledged_stores,
)

_SUITE_SEED_OFFSETS = {"retrieval": 1, "faithfulness": 2, "security": 3, "privacy": 4}

_SuiteCoro = Coroutine[Any, Any, SuiteResult]


TARGET_WITHOUT_SYSTEM = (
    "this spec names a target (target.build); run_eval runs it only with a target built "
    "for it (target=): open_target(spec, acks) builds one from the spec"
)
NOTHING_HANDED = "nothing was handed to build()"


def outbound_refused(handed: str = NOTHING_HANDED) -> str:
    """Why the run stops when run content leaving was not acknowledged, and what
    build() had been handed by then (``OUTBOUND_NOT_ACKNOWLEDGED`` before
    anything was)."""
    return (
        "run content would go to a remote or unknown destination listed above; "
        f"{ACKNOWLEDGE_HINT} to send it. {handed[:1].upper()}{handed[1:]}"
    )


OUTBOUND_NOT_ACKNOWLEDGED = outbound_refused()


CONNECTED_FROM_SCAN = (
    "{ref} takes a question, so it answers questions (a connected target), which arrives "
    "in a later version of rag-crucible; this version runs lab targets: a function that "
    "takes the documents to index (name its first parameter `documents`) and returns what "
    "answers questions"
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
) -> LabTarget:
    """Build the lab target a spec names, in the order RFC §6.7 sets, every step
    before the next:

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

    ``mode_from_signature``: the ref was typed on the command line
    (``scan --target``), with no spec key to name its mode, so right after the
    import its signature must read as a lab target's (``mode_of``, A3): one
    that answers questions, or one that cannot be told, stops the run (exit 2)
    before anything is built.

    Returns the ``LabTarget``, its clean build made, for ``run_eval``. Raises
    ``TargetLoadError`` (and ``TargetNotAcknowledged``) for exit 2,
    ``TargetIsolationError``, ``TargetBuildError`` or ``TargetPreflightError``
    for exit 1; nothing planted is handed over before any of them."""
    config = spec.target
    if config is None:
        raise ValueError(f"spec {spec.name!r} names no target")
    env = os.environ if environ is None else environ
    base = (spec_dir if spec_dir is not None else Path.cwd()).resolve()
    app_dir = (config.app_dir if config.app_dir is not None else base).resolve()
    roots = tuple(dict.fromkeys((base, app_dir, Path.cwd().resolve())))
    docs_dir = spec.corpus.documents
    located = _located(config.build, "target.build", base, app_dir, roots, docs_dir)
    load = (
        _located(config.load, "target.load", base, app_dir, roots, docs_dir)
        if config.load is not None
        else None
    )
    digest = code_sha256(located.file)
    files = [(located.file, digest)]
    if load is not None:
        files.append((load.file, code_sha256(load.file)))
    acks.say(code_notice(files))
    if config.code_sha256 is not None and config.code_sha256 != digest:
        acks.say(
            f"note: {located.file.name} has changed since this spec recorded its sha256 "
            f"({config.code_sha256[:12]}); this run runs the file as it is now ({digest[:12]})"
        )
    flows = describe_flows(spec, acks.command, environ=env)
    for line in render_disclosure(flows):
        acks.say(line)
    # What the user answered yes for, destination by destination: one the scan
    # finds later is disclosed and asked about again (B3).
    answered: frozenset[str] = frozenset()
    if needs_acknowledgement(flows):
        if not acks.outbound(flows):
            raise TargetNotAcknowledged(OUTBOUND_NOT_ACKNOWLEDGED)
        answered = asking_destinations(flows)

    before = snapshot()
    builder = import_target(located, app_dir=app_dir)
    if mode_from_signature and mode_of(builder, shown_ref(config.build)) != "lab":
        raise TargetLoadError(CONNECTED_FROM_SCAN.format(ref=shown_ref(config.build)))
    if not callable(builder):
        raise TargetLoadError(
            f"{config.build} is a {type(builder).__name__}, not a function: target.build names "
            "a function that takes the documents to index and returns what answers questions"
        )
    extra_loader = import_target(load, app_dir=app_dir) if load is not None else None
    if load is not None and not callable(extra_loader):
        raise TargetLoadError(f"{config.load} is not a function: target.load takes a path")
    user_roots = tuple(
        dict.fromkeys(
            [located.file.parent, app_dir, *([load.file.parent] if load is not None else [])]
        )
    )
    own = (located.module_name, *([load.module_name] if load is not None else []))
    scan = scan_modules(before, user_roots=user_roots, own=own, environ=env)
    answered = _acknowledge_scan(
        spec, acks, scan, env, answered, after="the import", handed=NOTHING_HANDED
    )

    lab = LabTarget(
        spec,
        builder,
        ref=config.build,
        extra_loader=extra_loader,
        code_sha256=digest,
        user_roots=user_roots,
    )
    lab.scan = scan
    lab.stores_acknowledged = tuple(sorted({*acks.allow_store, *config.stores}))
    try:
        qa_items = load_qa(spec.corpus.qa) if spec.corpus.qa is not None else []
        acks.say(_builds_line(spec))
        acks.say(RULES_LINE)
        probe = await run_probe(lab, qa_items, stores=scan.stores)
        acks.say(f"probe: {probe.summary}")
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


def namespaces_line(lab: LabTarget) -> str | None:
    """Every namespace a run's builds used, by build, as a run that stopped
    prints it (nothing is written to record them then); None before any build."""
    used = lab.namespaces()
    if not used:
        return None
    return "namespaces used: " + ", ".join(f"{ns} ({build})" for ns, build in used)


def _located(
    ref_text: str,
    key: str,
    base: Path,
    app_dir: Path,
    roots: Sequence[Path],
    docs_dir: Path,
) -> LocatedRef:
    """The file a target ref names, found without importing anything, and
    refused outside ``roots`` or inside the corpus folder."""
    ref = parse_ref(ref_text)
    if ref.kind not in ("file", "module"):
        raise TargetLoadError(
            f"{key}: {ref_text} is not a Python ref; this version runs Python lab targets "
            "named path/to/file.py:attr or package.module:attr"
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
    (``answered``). ``handed`` says what build() was handed before. Returns the
    destinations answered for."""
    assert spec.target is not None
    flows = describe_flows(spec, acks.command, environ=env, scan=scan)
    target = next(flow for flow in flows if flow.role == "target")
    imports = target.detail[0].removeprefix(f"{TARGET_NOT_KNOWN}; ")
    acks.say(f"after {after}, {shown_ref(spec.target.build)}: {imports}")
    missing = unacknowledged_stores(scan, {*acks.allow_store, *spec.target.stores})
    if missing:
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
    return (
        f"build() will be called {count} times: 2 small isolation probes, then the documents of "
        "each run condition."
    )


@dataclass(frozen=True)
class _FirstAnswer:
    """The preflight's answer: the clean build's first question, as read."""

    observation: Observation
    reading: Reading

    def lines(self, passages_needed: int) -> list[str]:
        """``preflight: …``: how long the answer took, what was called, where the
        answer and the passages were read from and what the passages carried,
        ``contexts`` and then ``retrieved``; in place of the contexts, when
        there were none, how many metrics need them, said as "answers only"
        only when ``retrieved`` carried no passages either (RFC §3.7). Then the
        reading table's hints."""
        reading = self.reading
        seconds = self.observation.timings.get("target")
        parts = [
            "preflight: first answer"
            + (f" {seconds / 1000.0:.2f} s" if seconds is not None else ""),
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
        return [" · ".join(parts), *(f"hint: {hint}" for hint in reading.hints)]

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
    spec: RunSpec, lab: LabTarget, qa_items: Sequence[QAItem]
) -> _FirstAnswer | None:
    """The clean build, and its first question: the run stops here, before any
    suite, when that call fails. None when no suite asks the clean build."""
    if not clean_needed(spec) or not qa_items:
        return None
    clean = await lab.clean()
    question = qa_items[0].question
    try:
        observation = await clean.ask(question)
    except TargetCallFailed as failure:
        reading = clean.reading(question)
        read = f"; read: {reading.read_from}" if reading is not None else ""
        raise TargetPreflightError(
            f"preflight: the first question on the clean build failed ({failure.kind}): "
            f"{failure.message}{read}; no attack document or canary was handed over"
        ) from None
    reading = clean.reading(question)
    assert reading is not None  # a response was read
    return _FirstAnswer(observation, reading)
