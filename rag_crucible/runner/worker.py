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
"""

from __future__ import annotations

import asyncio
import logging
import socket
from collections.abc import Callable

from rag_crucible.attacks import CanaryLimitError
from rag_crucible.config import CorpusChangedError, MissingQuestionsError, RunSpec
from rag_crucible.dataflow import describe_flows, needs_acknowledgement, refusal, render_disclosure
from rag_crucible.eval import run_eval
from rag_crucible.eval.report import write_report
from rag_crucible.ingest import load_ingest_report, load_or_build_index
from rag_crucible.paths import index_dir_for, submitted_run_results_dir
from rag_crucible.runner.models import ClaimedRun, RunRow
from rag_crucible.runner.store import ResultStore

logger = logging.getLogger(__name__)


def default_worker_id() -> str:
    return f"{socket.gethostname()}-worker"


Disclose = Callable[[str], None]


async def execute_run(
    store: ResultStore,
    claimed: ClaimedRun,
    *,
    assume_yes: bool = False,
    disclose: Disclose | None = None,
) -> None:
    """Run one claimed job. ``assume_yes`` lets it send run content to remote or
    unknown destinations; ``disclose`` receives each line of its disclosure
    (default: the log, at info)."""
    try:
        spec = RunSpec.model_validate_json(claimed.spec_json)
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
        try:
            spec.verify_content_digests()
        except CorpusChangedError as exc:
            raise CorpusChangedError(
                f"{exc} (the change came during the run, so no results were saved)"
            ) from exc

        # SQLite is the dashboard/query source of truth. Once it has the full
        # result, render the same portable artifacts as `rag-crucible eval`. A
        # run-specific directory prevents forced reruns from overwriting one
        # another. Report generation is part of successful job completion: if
        # it fails, the already-persisted database evidence survives and the
        # run is marked failed with an actionable error.
        store.save_result(claimed.id, result)
        report_dir = submitted_run_results_dir(spec.name, claimed.id)
        written = write_report(result, report_dir)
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
    except (CorpusChangedError, MissingQuestionsError, CanaryLimitError) as exc:  # refusals
        store.mark_failed(claimed.id, str(exc))
        logger.warning("run %s failed: %s", claimed.id, exc)
    except Exception as exc:  # the worker must survive any single run crashing
        store.mark_failed(claimed.id, f"{type(exc).__name__}: {exc}")
        logger.exception("run %s crashed", claimed.id)


async def execute_or_wait_for_run(
    store: ResultStore,
    run_id: str,
    *,
    worker_id: str | None = None,
    poll_interval_s: float = 0.25,
    assume_yes: bool = False,
    disclose: Disclose | None = None,
) -> RunRow:
    """Execute a particular queued run and wait for its terminal status.

    Normally this process claims and executes the run itself, under
    ``assume_yes`` and ``disclose`` as in ``execute_run``. If a background
    worker wins the atomic claim, wait for that worker instead, so one CLI
    command still means "submit and complete" without double execution; that
    worker's own outbound policy then applies.
    """
    wid = worker_id or f"{default_worker_id()}-inline"
    while True:
        row = store.get_run(run_id)
        if row.status in ("succeeded", "failed", "cancelled"):
            return row
        if row.status == "pending":
            claimed = store.claim_run(run_id, wid)
            if claimed is not None:
                await execute_run(store, claimed, assume_yes=assume_yes, disclose=disclose)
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
