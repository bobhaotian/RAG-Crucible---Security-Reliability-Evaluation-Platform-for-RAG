"""The evaluation worker: claim → ensure index → evaluate → persist + report.

A worker is a plain process polling the SQLite queue (DESIGN.md §7 — no
broker by decision; the claim is an atomic UPDATE, so multiple workers
coexist safely). Each run executes with ``fail_fast=False``: a failing suite
is recorded with its error while completed suites' results are persisted —
the run is then marked failed, but partial evidence survives in both SQLite
and the shareable report directory.

The spec a run was submitted with pins the corpus and QA bytes by digest. The
worker re-checks them before it builds or reuses an index, and again after the
suites ran, since the security and privacy suites re-read the corpus: a run
whose content changed in between is marked failed and saves no results, so no
evidence mixes two corpora under one digest.

Before a claimed run builds anything, the worker discloses what it would send
out of the process (rag_crucible/dataflow.py). A run whose content would reach
a remote or unknown destination runs only when the worker was told it may
(``assume_yes``: ``rag-crucible worker --yes`` or ``RAG_CRUCIBLE_ASSUME_YES=1``);
otherwise it is marked failed, with the disclosure as its error, and nothing is
sent.

A run of an HTTP target (RFC §6.4) runs no code of the target's: a background
worker takes it only when its URL and the variables its request reads are in the
operator's allowlists in the worker's own environment
(``RAG_CRUCIBLE_API_TARGET_URLS``, ``RAG_CRUCIBLE_API_TARGET_ENV``), checked when it
claims the run; otherwise the run is failed, unsent. A remote URL needs
``assume_yes``, as any remote destination does.

A run of your own RAG (a spec with a Python target, RFC §6.4) is ``inline_only``:
``execute_run`` runs one only when called with ``inline=True``, which
``execute_or_wait_for_run`` passes in the ``rag-crucible submit`` process that
created it, so the module imported is the file on disk now, and a background
worker, which never claims one, would refuse it unimported. It opens the target
as ``rag-crucible eval`` does (``open_target``: the code notice and the
disclosure, the import and its SDK scan, the isolation probe, the first
question), then runs the suites with ``fail_fast=False`` like any other run.

The result store keeps every record whole. The report a run writes into its
run-id folder is kept under a retention policy (``rag_crucible.eval.retention``):
``minimal`` by default, which leaves out each record's question, answer and
claims; ``raw`` only when the ``rag-crucible submit`` that runs it inline asks
for it (``retain``). A background worker always writes ``minimal``: the queue
records no policy for a run.
"""

from __future__ import annotations

import asyncio
import logging
import socket
from collections.abc import Callable, Sequence
from pathlib import Path

from rag_crucible.attacks import CanaryLimitError
from rag_crucible.config import CorpusChangedError, MissingQuestionsError, RunSpec
from rag_crucible.config.models import http_target_refusal
from rag_crucible.dataflow import (
    Flow,
    describe_flows,
    needs_acknowledgement,
    refusal,
    render_disclosure,
)
from rag_crucible.eval import run_eval, with_verdicts
from rag_crucible.eval.report import write_report
from rag_crucible.eval.run import TargetAcknowledgements, namespaces_line, open_target
from rag_crucible.eval.types import DEFAULT_RETAIN, EvalRunResult, RetainPolicy
from rag_crucible.ingest import load_ingest_report, load_or_build_index
from rag_crucible.paths import index_dir_for, submitted_run_results_dir
from rag_crucible.runner.models import ClaimedRun, RunRow
from rag_crucible.runner.store import ResultStore
from rag_crucible.targets.errors import TargetError

logger = logging.getLogger(__name__)


def default_worker_id() -> str:
    return f"{socket.gethostname()}-worker"


Disclose = Callable[[str], None]

INLINE_ONLY_REFUSAL = (
    "this run names a Python target, which runs only in the `rag-crucible submit` process "
    "that queued it; a worker never imports a target's code, so nothing was imported or "
    "handed over"
)

INTERRUPTED = (
    "interrupted: the process executing the run stopped before the run finished; "
    "nothing after the interruption was saved"
)

# Each run this process is executing, with the store that holds its row. An
# interruption usually reaches ``execute_run`` as an exception, and it marks the
# run itself. One that closes the event loop under it (a second Ctrl-C, which
# raises inside whichever task is running) never resumes it, so nothing there
# runs: the entry stays for ``mark_interrupted``.
_EXECUTING: dict[str, ResultStore] = {}


def mark_interrupted() -> list[str]:
    """Mark failed, ``INTERRUPTED``, each run this process was executing that
    its store still shows ``running``, and return their ids.

    For the command that ran the event loop to call once the loop has stopped,
    whatever stopped it: by then nothing is executing, so a run still
    ``running`` is one whose interruption never reached ``execute_run``. A run
    that finished, or that ``execute_run`` marked itself, is left as it is. A
    store that cannot be read or written is logged and skipped, so the
    interruption being raised is not replaced by a second error."""
    marked: list[str] = []
    while _EXECUTING:
        run_id, store = _EXECUTING.popitem()
        try:
            if store.get_run(run_id).status == "running":
                store.mark_failed(run_id, INTERRUPTED)
                marked.append(run_id)
        except Exception:
            logger.exception("run %s could not be marked interrupted", run_id)
    return marked


async def execute_run(
    store: ResultStore,
    claimed: ClaimedRun,
    *,
    assume_yes: bool = False,
    disclose: Disclose | None = None,
    inline: bool = False,
    target_acks: TargetAcknowledgements | None = None,
    spec_dir: Path | None = None,
    retain: RetainPolicy = DEFAULT_RETAIN,
) -> None:
    """Run one claimed job. ``assume_yes`` lets it send run content to remote or
    unknown destinations; ``disclose`` receives each line of its disclosure
    (default: the log, at info). ``retain``: what the report's results.json
    keeps of each record's text; the store keeps every record whole.

    ``inline``: this process submitted the run (``rag-crucible submit``), the
    only one that may run a Python target's. Without it an inline-only row, or
    any spec with a target, is marked failed before anything of the target's is
    read. With it, a target is opened with ``target_acks`` (default: run content
    may leave only under ``assume_yes``; no vector-store SDK acknowledged) and a
    relative ref read against ``spec_dir``. A target's own stop (``TargetError``:
    it cannot be loaded or an acknowledgement is missing, or the isolation probe,
    a build or the first question stopped it) marks the run failed with its
    message and is raised again, so the submitting command can exit as ``eval``
    does. An interruption (KeyboardInterrupt or task cancellation) marks a
    still-running claim failed with ``INTERRUPTED`` before propagating; the
    submit and worker commands turn SIGTERM and SIGHUP into one. An
    interruption that never comes back here, because it closed the event loop
    under this coroutine, leaves the run to ``mark_interrupted``, which those
    commands call once the loop has stopped. SIGKILL and power loss can still
    leave a run marked ``running``."""
    _EXECUTING[claimed.id] = store
    try:
        await _execute_claimed(
            store,
            claimed,
            assume_yes=assume_yes,
            disclose=disclose,
            inline=inline,
            target_acks=target_acks,
            spec_dir=spec_dir,
            retain=retain,
        )
    except Exception:
        _EXECUTING.pop(claimed.id, None)
        raise
    # Not in a ``finally``: a KeyboardInterrupt, a cancellation, or the close of
    # a task the loop dropped must leave the entry for ``mark_interrupted``.
    _EXECUTING.pop(claimed.id, None)


async def _execute_claimed(
    store: ResultStore,
    claimed: ClaimedRun,
    *,
    assume_yes: bool,
    disclose: Disclose | None,
    inline: bool,
    target_acks: TargetAcknowledgements | None,
    spec_dir: Path | None,
    retain: RetainPolicy,
) -> None:
    """``execute_run``'s work: it marks the run on every way out it reaches."""
    try:
        spec = RunSpec.model_validate_json(claimed.spec_json)
        if claimed.inline_only or spec.target is not None:
            python = claimed.inline_only or (
                spec.target is not None and spec.target.kind == "python"
            )
            if not inline and python:
                store.mark_failed(claimed.id, INLINE_ONLY_REFUSAL)
                logger.warning("run %s refused: %s", claimed.id, INLINE_ONLY_REFUSAL)
                return
            if not inline:
                # An HTTP target a background worker claims: the operator's
                # allowlists, from this process's own environment (RFC §6.4).
                refused = http_target_refusal(spec, where="this worker")
                if refused is not None:
                    error = f"not run: {refused}; nothing was sent"
                    store.mark_failed(claimed.id, error)
                    logger.warning("run %s refused: %s", claimed.id, error)
                    return
            spec.require_questions()
            acks = target_acks or _default_acks(assume_yes=assume_yes, disclose=disclose)
            await _execute_target(store, claimed, spec, acks, spec_dir=spec_dir, retain=retain)
            return
        # Submission refuses such a spec; a row queued by an older build may
        # still hold one, and must fail before an index is built for it.
        spec.require_questions()
        flows = describe_flows(spec, "worker")
        for line in render_disclosure(flows):
            if disclose is not None:
                disclose(f"run {claimed.id}: {line}")
            else:
                logger.info("run %s: %s", claimed.id, line)
        if needs_acknowledgement(flows) and not assume_yes:
            error = refusal(flows, who="this worker")
            store.mark_failed(claimed.id, error)
            logger.warning("run %s failed: %s", claimed.id, error.splitlines()[0])
            return
        index = await load_or_build_index(spec)  # refuses content changed since submission
        ingestion = load_ingest_report(index_dir_for(spec.name))
        result = await run_eval(
            spec, index, fail_fast=False, run_id=claimed.id, ingestion=ingestion
        )
        _verify_unchanged(spec)
        _persist(store, claimed, spec, result, retain=retain)
    except (KeyboardInterrupt, asyncio.CancelledError):
        # Only the owner reaches execute_run. An attached submitter must never
        # fail another worker's claim, or overwrite a committed result.
        if store.get_run(claimed.id).status == "running":
            store.mark_failed(claimed.id, INTERRUPTED)
        raise
    except TargetError as exc:
        # A target's designed stop, not a crash: it was not loaded or not
        # acknowledged (TargetLoadError), or the isolation probe, a build or
        # the first question stopped it. Only an inline run opens a target, and
        # its submitter prints the stop once and exits as `eval` does.
        store.mark_failed(claimed.id, str(exc))
        if inline:
            raise
        logger.warning("run %s failed: %s", claimed.id, exc)
    except (CorpusChangedError, MissingQuestionsError, CanaryLimitError) as exc:  # refusals
        store.mark_failed(claimed.id, str(exc))
        logger.warning("run %s failed: %s", claimed.id, exc)
    except Exception as exc:  # the worker must survive any single run crashing
        store.mark_failed(claimed.id, f"{type(exc).__name__}: {exc}")
        logger.exception("run %s crashed", claimed.id)


def _verify_unchanged(spec: RunSpec) -> None:
    """The corpus and QA bytes are still the ones the run was pinned to: the
    security and privacy suites re-read them."""
    try:
        spec.verify_content_digests()
    except CorpusChangedError as exc:
        raise CorpusChangedError(
            f"{exc} (the change came during the run, so no results were saved)"
        ) from exc


def _persist(
    store: ResultStore,
    claimed: ClaimedRun,
    spec: RunSpec,
    result: EvalRunResult,
    *,
    retain: RetainPolicy = DEFAULT_RETAIN,
) -> None:
    """Save the result, write its report, and mark the run's status."""
    # SQLite is the dashboard/query source of truth, and keeps every record
    # whole. Once it has the full result, render the portable artifacts
    # `rag-crucible eval` would write under the same --retain: under minimal,
    # the default, the report leaves out each record's question, answer and
    # claims that the store keeps. A run-specific directory prevents forced
    # reruns from overwriting one another. Report generation is part of
    # successful job completion: if it fails, the already-persisted database
    # evidence survives and the run is marked failed with an actionable error.
    # The report records the policy's verdicts; the store does not yet, and a
    # failed gate fails no run here: the submitting command's exit status, or
    # `rag-crucible check`'s, does that.
    store.save_result(claimed.id, result)
    report_dir = submitted_run_results_dir(spec.name, claimed.id)
    written = write_report(with_verdicts(result), report_dir, retain=retain)
    logger.info(
        "run %s wrote %d report artifact(s) to %s",
        claimed.id,
        len(written),
        report_dir,
    )

    failed = [s for s in result.suites if s.status == "failed"]
    if failed:
        errors = "; ".join(f"{s.suite}: {s.error}" for s in failed)
        store.mark_failed(claimed.id, errors)
        logger.warning("run %s failed: %s", claimed.id, errors)
    else:
        store.mark_succeeded(claimed.id)
        logger.info("run %s succeeded", claimed.id)


def _default_acks(*, assume_yes: bool, disclose: Disclose | None) -> TargetAcknowledgements:
    """A target's acknowledgements when the caller gave none: run content may
    leave only under ``assume_yes``, and no vector-store SDK is acknowledged
    beyond the spec's ``target.stores``."""

    def outbound(_: Sequence[Flow]) -> bool:
        return assume_yes

    def say(line: str) -> None:
        if disclose is not None:
            disclose(line)
        else:
            logger.info("%s", line)

    return TargetAcknowledgements(outbound=outbound, say=say, command="submit")


async def _execute_target(
    store: ResultStore,
    claimed: ClaimedRun,
    spec: RunSpec,
    acks: TargetAcknowledgements,
    *,
    spec_dir: Path | None,
    retain: RetainPolicy = DEFAULT_RETAIN,
) -> None:
    """Open the spec's target in this process, as `rag-crucible eval` does, run
    the suites against it (``fail_fast=False``), and persist the run. A run
    that stops after a build says every namespace its builds used, since build()
    may have written under them; open_target says so for its own stops."""
    lab = await open_target(spec, acks, spec_dir=spec_dir, run_id=claimed.id)
    try:
        result = await run_eval(spec, target=lab, fail_fast=False, run_id=claimed.id)
    except BaseException:
        line = namespaces_line(lab)
        if line is not None:
            acks.say(line)
        raise
    try:
        _verify_unchanged(spec)
    except CorpusChangedError:
        line = namespaces_line(lab)
        if line is not None:
            acks.say(line)
        raise
    _persist(store, claimed, spec, result, retain=retain)


async def execute_or_wait_for_run(
    store: ResultStore,
    run_id: str,
    *,
    worker_id: str | None = None,
    poll_interval_s: float = 0.25,
    assume_yes: bool = False,
    disclose: Disclose | None = None,
    target_acks: TargetAcknowledgements | None = None,
    spec_dir: Path | None = None,
    retain: RetainPolicy = DEFAULT_RETAIN,
) -> RunRow:
    """Execute a particular queued run and wait for its terminal status.

    Normally this process claims and executes the run itself, under
    ``assume_yes``, ``disclose`` and ``retain`` as in ``execute_run``, inline:
    this is the process that submitted it, so it may run a Python target's
    (``target_acks``, ``spec_dir``). If a background worker wins the atomic
    claim, wait for that worker instead, so one CLI command still means "submit
    and complete" without double execution; that worker's own outbound policy
    then applies, and it writes the report minimal. No worker claims an
    inline-only run.
    """
    wid = worker_id or f"{default_worker_id()}-inline"
    while True:
        row = store.get_run(run_id)
        if row.status in ("succeeded", "failed", "cancelled"):
            return row
        if row.status == "pending":
            claimed = store.claim_run(run_id, wid)
            if claimed is not None:
                await execute_run(
                    store,
                    claimed,
                    assume_yes=assume_yes,
                    disclose=disclose,
                    inline=True,
                    target_acks=target_acks,
                    spec_dir=spec_dir,
                    retain=retain,
                )
                continue
        await asyncio.sleep(poll_interval_s)


async def worker_loop(
    store: ResultStore,
    *,
    worker_id: str | None = None,
    poll_interval_s: float = 1.0,
    drain: bool = False,
    assume_yes: bool = False,
    disclose: Disclose | None = None,
) -> int:
    """Process runs until cancelled; with ``drain=True`` return once the
    queue is empty (used by tests and one-shot invocations). Returns the
    number of runs processed, a run refused for its outbound flows included.
    ``assume_yes`` and ``disclose`` are as in ``execute_run``."""
    wid = worker_id or default_worker_id()
    processed = 0
    while True:
        claimed = store.claim_next(wid)
        if claimed is None:
            if drain:
                return processed
            await asyncio.sleep(poll_interval_s)
            continue
        logger.info("worker %s claimed run %s (%s)", wid, claimed.id, claimed.name)
        await execute_run(store, claimed, assume_yes=assume_yes, disclose=disclose)
        processed += 1
