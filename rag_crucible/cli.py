"""rag-crucible CLI: run the core spine end-to-end from a spec file.

    rag-crucible scan   ./docs --questions q.txt # no spec: one folder, one file of questions
    rag-crucible scan   ./docs --questions q.txt --target crucible_target.py:build  # your RAG
    rag-crucible scan   --questions q.jsonl --target http://127.0.0.1:8000/ask  # your service
    rag-crucible init   ex                       # copy the example specs + seeded dataset
    rag-crucible init   --target                 # write ./crucible_target.py, your RAG's template
    rag-crucible ingest specs/demo.yaml          # corpus → filters → chunks → index
    rag-crucible query  specs/demo.yaml "..."    # retrieve → rerank → generate
    rag-crucible submit specs/demo.yaml          # queue → evaluate → DB + portable report
    rag-crucible check  results.json --policy gates.yaml  # gate a run that is already done
    rag-crucible label  ./docs --out qa.jsonl    # you write questions for passages it shows

The API and runner (Phase 3) front the same core library; the CLI exists so
the spine works and is demoable before any service does.

Every command that builds providers prints what it will send out of the
process first (rag_crucible/dataflow.py), on stderr. When run content would
reach a remote or unknown destination, ingest, query, eval, submit and scan
ask, at a terminal, and otherwise need ``--yes`` or ``RAG_CRUCIBLE_ASSUME_YES=1``:
without them they exit 2 having sent nothing. scan's two presets send no run
content out of the process, so a scan does not ask. The worker does not ask:
without either it fails such a run, unsent. serve does not ask: it prints its
/query spec's disclosure when it starts.

``eval`` also runs a spec with a target, your own RAG (RFC T2c): it prints a
one-line code notice naming the files that run and their sha256 (information:
naming the target in your own spec is consent to run it), the disclosure, then
imports the code, reads which SDKs it imports, runs the isolation probe, and
only then hands it the corpus and the planted documents
(``rag_crucible.eval.run.open_target``). A vector-store SDK in that code needs
``--allow-store`` (or ``target.stores``), which ``--yes`` does not answer.
``scan --target`` does the same for a function named on the command line, with
no spec to write, and ``scan --check`` stops after the first answer, writing
nothing. ``submit`` runs a Python target's spec inline, in its own process, and
stores it like any run; ``--queue-only`` is refused for one, since no background
worker imports a target's code, and ``cancel`` cancels a run left pending.
ingest, query and serve refuse a spec with a target (exit 2).

A connected target (RFC T4), a system you already run, is only asked questions:
``scan [DOCS] --target http://…`` (an HTTP endpoint) or ``--target
module:answer`` (a function that takes a question). DOCS, the folder it
indexed, is optional for one: it only checks retrieval labels. Security and
privacy are skipped for it. An HTTP target's URL is disclosed and classified as
any destination is: a remote one needs ``--yes`` (or a yes at a terminal), a
loopback one does not. ``submit`` queues an HTTP target's spec as any other.

What a written ``results.json`` keeps of each record's text is ``--retain``
(``rag_crucible.eval.retention``): ``minimal``, the default, leaves out every
answer, question and claim after every number was computed from them; ``raw``
keeps them. ``eval``, ``scan`` and ``submit`` print a ``text:`` line saying
which (``submit`` reads it back from the report it wrote, and names the result
store, which keeps every record whole), and a ``note:`` when a raw report, the
index or the result store sits in a git checkout that does not ignore it.
``submit --retain raw`` runs only in this process: it is refused with
``--queue-only`` and when the spec matches a run already queued.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Collection, Coroutine, Iterator, Sequence
from pathlib import Path
from types import FrameType
from typing import Annotated, Any, Literal, NoReturn, TypeVar

import typer
import yaml

from rag_crucible import __version__
from rag_crucible.check import CheckedRun, read_checked_run
from rag_crucible.config import (
    BudgetDirectionError,
    CorpusChangedError,
    InvalidPolicySelectorError,
    MetricPolicy,
    MetricRegression,
    MissingQuestionsError,
    RunSpec,
    SpecError,
    load_policy,
    load_spec,
)
from rag_crucible.config.loader import resolve_target_paths
from rag_crucible.config.models import TARGET_SPEC_QUEUE_ONLY_REFUSAL
from rag_crucible.dataflow import (
    ACKNOWLEDGE_HINT,
    Command,
    Flow,
    assume_yes_from_env,
    describe_flows,
    needs_acknowledgement,
    render_disclosure,
    target_refusal,
)
from rag_crucible.eval import (
    UNRECORDED,
    GateVerdict,
    JudgeCacheMissError,
    PolicyVerdicts,
    QADatasetError,
    judge_policy,
    run_eval,
    with_verdicts,
)
from rag_crucible.eval.policy import UnreadableResultError
from rag_crucible.eval.report import (
    describe_suite,
    failed_suite_detail,
    read_in_short,
    read_plots_note,
    read_retention,
    short_samples,
    target_line,
    write_report,
)
from rag_crucible.eval.retention import Retain
from rag_crucible.eval.run import TargetAcknowledgements, namespaces_line, open_target
from rag_crucible.eval.types import EvalRunResult
from rag_crucible.extras import install_hint
from rag_crucible.index import (
    IndexMeta,
    IndexPointerError,
    QdrantUnreachableError,
    VectorIndex,
    open_saved_index,
)
from rag_crucible.index.factory import read_meta, require_saved_collection
from rag_crucible.ingest import IngestReport, LoaderError, build_index, load_ingest_report
from rag_crucible.ingest.loaders import corpus_files, supported_suffixes
from rag_crucible.label import (
    confirmed_label,
    label_line,
    label_qid,
    propose_passages,
    question_key,
)
from rag_crucible.paths import (
    default_db_path,
    index_dir_for,
    results_dir,
    submitted_run_results_dir,
)
from rag_crucible.pipeline import Answer, build_pipeline
from rag_crucible.providers import ProviderError
from rag_crucible.providers.fake import STAND_INS, fake_note, spec_stand_ins
from rag_crucible.qa import QAItem, load_qa
from rag_crucible.runner import (
    DuplicateRunError,
    ResultStore,
    RunNotFoundError,
    RunRow,
    StoreSchemaError,
    execute_or_wait_for_run,
    mark_interrupted,
    new_run_id,
    worker_loop,
)
from rag_crucible.runner.worker import INTERRUPTED
from rag_crucible.scaffold import TARGET_TEMPLATE_NAME, ExamplesError, copy_examples, write_template
from rag_crucible.scan import (
    ScanPreset,
    parse_suites,
    scan_spec,
    target_scan_name,
    target_scan_spec,
)
from rag_crucible.targets.connected import ANSWER_CHARS, ConnectedTarget
from rag_crucible.targets.errors import TargetError, TargetLoadError
from rag_crucible.targets.importer import code_sha256
from rag_crucible.targets.lab import LabTarget
from rag_crucible.targets.refs import TargetRef, locate, parse_ref
from rag_crucible.targets.urlpolicy import UrlPolicyError, check_target_url
from rag_crucible.types import Chunk

app = typer.Typer(
    name="rag-crucible",
    help="Security, faithfulness, and privacy evaluation for RAG pipelines.",
    no_args_is_help=True,
    add_completion=False,
    # A traceback never prints local variables: they hold whatever the command
    # was reading (a corpus chunk, a baseline file's text, a provider's reply),
    # and CI logs stderr. Typer printed them by default before 0.23.
    pretty_exceptions_show_locals=False,
)

SpecPathArg = Annotated[Path, typer.Argument(help="Path to a RunSpec YAML file")]
DbOption = Annotated[
    Path | None, typer.Option("--db", help="Result-store path (default: $RAG_CRUCIBLE_DB)")
]
YesOption = Annotated[
    bool,
    typer.Option(
        "--yes",
        help=(
            "Send run content to the remote or unknown destinations the outbound "
            "disclosure lists without asking (or set RAG_CRUCIBLE_ASSUME_YES=1)"
        ),
    ),
]


def _store(db: Path | None) -> ResultStore:
    try:
        return ResultStore(_db_path(db))
    except StoreSchemaError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


def _db_path(db: Path | None) -> Path:
    """The result store ``_store(db)`` opens: ``--db``, else ``default_db_path()``."""
    return db if db is not None else default_db_path()


_RETAIN_HELP = (
    "What results.json keeps of each record's text. minimal (the default) leaves out "
    "answers, questions and claims after every number is computed from them; raw keeps them. "
    "The numbers are the same either way."
)
RetainOption = Annotated[Retain, typer.Option("--retain", help=_RETAIN_HELP)]
SubmitRetainOption = Annotated[
    Retain,
    typer.Option(
        "--retain",
        help=_RETAIN_HELP
        + " raw applies only to a run this command executes: not with --queue-only, nor to a "
        "run already queued that it would attach to. The result store keeps every record "
        "whole either way.",
    ),
]

# What eval and scan print after "wrote:", by the policy results.json was
# written under.
_TEXT_LINES = {
    Retain.minimal: (
        "text: left out of results.json: answers, questions and claims (retain: minimal); "
        "every number was computed from them first. --retain raw keeps them"
    ),
    Retain.raw: (
        "text: results.json keeps every answer, question and claim as its records store them "
        "(retain: raw), so it holds text from your documents"
    ),
}

_GIT_TIMEOUT_S = 10.0


def _git_exposure(path: Path) -> Path | None:
    """The git checkout ``path`` sits in when git would not ignore it there,
    so ``git add`` would take it in; None when it is in no checkout, is
    ignored there, or git cannot say (no git, an error, a hang). ``path`` need
    not exist yet. Read-only: as ``rag_crucible.eval.manifest`` runs git, with
    ``GIT_OPTIONAL_LOCKS=0`` and a timeout."""
    absolute = _absolute(path)
    probe = absolute
    while not probe.is_dir():
        if probe.parent == probe:
            return None
        probe = probe.parent

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(probe), *args],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
            check=False,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )

    try:
        top = git("rev-parse", "--show-toplevel")
        if top.returncode != 0 or not top.stdout.strip():
            return None
        # check-ignore exits 0 when the path is ignored, 1 when it is not, and
        # 128 on an error (a path outside the checkout, say): only 1 is noted.
        ignored = git("check-ignore", "-q", "--", str(absolute))
    except (OSError, subprocess.SubprocessError):
        return None
    return Path(top.stdout.strip()) if ignored.returncode == 1 else None


def _note_exposure(path: Path, holds: str) -> None:
    """``note:`` on stderr when ``path`` sits in a git checkout that does not
    ignore it; ``holds`` says what it holds."""
    checkout = _git_exposure(path)
    if checkout is not None:
        typer.echo(
            f"note: {_absolute(path)} {holds} and is inside the git checkout {checkout}, not "
            "ignored there, so `git add` would commit it",
            err=True,
        )


def _say_index_exposure(spec: RunSpec) -> None:
    """The managed run's FAISS index folder holds every chunk's text, under
    either policy. A target builds no index of Crucible's, and a Qdrant
    index's chunks sit in its server, not the folder."""
    if spec.target is None and spec.managed_index.store == "faiss":
        _note_exposure(index_dir_for(spec.name), "is the index, which holds every chunk's text,")


def _say_retention(result: EvalRunResult, retain: Retain, out_dir: Path) -> None:
    """The ``text:`` line ``eval`` and ``scan`` print after ``wrote:``, and,
    for a raw report in a checkout that would commit it, a ``note:``."""
    line = _TEXT_LINES[retain]
    if retain is Retain.raw and result.target is not None and result.target.kind == "http":
        line += f"; an HTTP target's answers are kept up to {ANSWER_CHARS} characters"
    typer.echo(line)
    if retain is Retain.raw:
        _note_exposure(out_dir, "holds every answer, question and claim (retain: raw)")


AllowStoreOption = Annotated[
    list[str] | None,
    typer.Option(
        "--allow-store",
        metavar="SDK[,SDK]",
        help=(
            "A lab target (build:): acknowledge a vector-store SDK its code imports "
            "(pinecone, qdrant_client, chromadb, ...), whose build() must write only to a "
            "new in-memory or namespaced index; --yes does not answer this. A connected "
            "target (answer:, url:) is handed no document and refuses it"
        ),
    ),
]


def _load_spec_or_exit(spec_path: Path, command: Command) -> RunSpec:
    """The spec at ``spec_path``; exit 2 when it does not load, or when it names
    a target and ``command`` does not run one (eval and submit do): nothing of
    the target's is read or imported to say so."""
    try:
        spec = load_spec(spec_path)
    except SpecError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if spec.target is not None and command not in ("eval", "submit"):
        typer.echo(f"error: {spec_path}: {_target_refusal(spec, command)}", err=True)
        raise typer.Exit(code=2)
    return spec


def _target_refusal(spec: RunSpec, command: str) -> str:
    """Why ``command`` does not run ``spec``, a spec with a target."""
    assert spec.target is not None
    own = target_refusal(spec.target, f"`rag-crucible {command}`")
    return f"{own}; run the spec with `rag-crucible eval`"


def _refuse_allow_store_for_http(allow_store: Collection[str] | None) -> None:
    if allow_store:
        typer.echo(
            "error: --allow-store acknowledges a vector-store SDK in a Python target's code; "
            "an HTTP target runs no code here",
            err=True,
        )
        raise typer.Exit(code=2)


def _refuse_allow_store_for_connected(spec: RunSpec, allow_store: Collection[str] | None) -> None:
    """--allow-store answers the store gate of a lab target's build(), which a
    connected spec (answer: or url:) has none of: exit 2 before its code is
    read or imported, anything is sent, or a run is stored."""
    assert spec.target is not None
    if not allow_store or spec.target.mode != "connected":
        return
    if spec.target.kind == "http":
        _refuse_allow_store_for_http(allow_store)
    typer.echo(
        "error: --allow-store acknowledges a store build() may write planted documents to; "
        f"spec {spec.name!r} names a connected target (answer:), which is handed no document, "
        "so drop it",
        err=True,
    )
    raise typer.Exit(code=2)


def _refuse_allow_store_without_target(spec: RunSpec, allow_store: list[str] | None) -> None:
    if allow_store:
        typer.echo(
            f"error: --allow-store acknowledges a vector-store SDK in a target's code, and "
            f"spec {spec.name!r} names no target",
            err=True,
        )
        raise typer.Exit(code=2)


def _can_confirm() -> bool:
    """Whether someone can answer the outbound question: stdin and stderr, where
    the disclosure and the question are written, are both a terminal."""
    return sys.stdin.isatty() and sys.stderr.isatty()


def _disclose_or_exit(spec: RunSpec, command: Command, *, yes: bool) -> None:
    """Print what ``command`` will send out of the process, before any provider
    is built. When run content would reach a remote or unknown destination,
    go on only with --yes, RAG_CRUCIBLE_ASSUME_YES=1 or a yes typed at a
    terminal; otherwise exit 2 with nothing sent."""
    flows = describe_flows(spec, command)
    for line in render_disclosure(flows):
        typer.echo(line, err=True)
    if command in ("eval", "scan", "submit"):
        _say_fake(spec)
    if not needs_acknowledgement(flows) or yes or assume_yes_from_env():
        return
    if _can_confirm():
        if typer.confirm(
            "Send run content to the remote or unknown destinations above?",
            default=False,
            err=True,
        ):
            return
        typer.echo("nothing was sent", err=True)
        raise typer.Exit(code=2)
    typer.echo(
        "error: run content would go to a remote or unknown destination listed above; "
        f"{ACKNOWLEDGE_HINT} to send it. Nothing was sent.",
        err=True,
    )
    raise typer.Exit(code=2)


def _say_fake(spec: RunSpec) -> None:
    """Under the disclosure of a run on the fake provider, one line on what
    its stand-ins are and what its numbers are for: "fake" read as "the whole
    tool is fake" is the misreading it answers."""
    parts = spec_stand_ins(spec)
    if parts:
        typer.echo(fake_note(parts), err=True)


def _require_runnable_suites_or_exit(spec: RunSpec) -> None:
    if spec.suites is None:
        typer.echo(f"error: spec {spec.name!r} configures no `suites:`", err=True)
        raise typer.Exit(code=2)
    try:
        spec.require_questions()
        spec.require_policy_selectors()
        spec.require_budget_directions()
    except (MissingQuestionsError, InvalidPolicySelectorError, BudgetDirectionError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


def _refuse_baseline_in_output(spec: RunSpec, out_dir: Path) -> None:
    """Exit 2, before anything runs, when ``policy.baseline.result`` is the
    ``results.json`` this run writes: the report is written before the policy
    is checked, so the run would overwrite its baseline and then fail the
    comparison (other bytes than the spec pinned), with the baseline lost."""
    baseline = spec.policy.baseline if spec.policy is not None else None
    if baseline is None:
        return
    written = out_dir / "results.json"
    same = baseline.result.resolve() == written.resolve()
    if not same and written.exists():
        with contextlib.suppress(OSError):
            same = baseline.result.samefile(written)  # a hard link to it
    if same:
        typer.echo(
            f"error: policy.baseline.result is the file this run writes, {written}: the run "
            "would overwrite its baseline before comparing with it. Copy the baseline out of "
            f"{out_dir}, or give this run another --out; nothing was run",
            err=True,
        )
        raise typer.Exit(code=2)


def _load_index_or_exit(spec: RunSpec) -> tuple[VectorIndex, IndexMeta]:
    directory = index_dir_for(spec.name)
    try:
        index, meta = open_saved_index(directory)
    except (FileNotFoundError, ValueError, QdrantUnreachableError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if meta.fingerprint != spec.ingest_fingerprint():
        typer.echo(f"error: {_stale_index(directory)}", err=True)
        raise typer.Exit(code=2)
    return index, meta


def _stale_index(directory: Path) -> str:
    """Why ``eval`` and ``validate`` refuse a saved index another ingest
    configuration built."""
    return (
        f"index at {directory} was built from a different ingest "
        "configuration; re-run `rag-crucible ingest` for this spec"
    )


@app.command()
def ingest(
    spec_path: SpecPathArg,
    force: Annotated[bool, typer.Option("--force", help="Rebuild even if up to date")] = False,
    yes: YesOption = False,
) -> None:
    """Build (or rebuild) the vector index for a spec."""
    spec = _load_spec_or_exit(spec_path, "ingest")
    out_dir = index_dir_for(spec.name)
    try:
        spec.require_questions()
    except MissingQuestionsError as exc:
        # Still build: `query` serves from the index without any questions.
        typer.echo(f"note: eval will fail: {exc}", err=True)

    # Checking a saved Qdrant index asks its server for the collection, so a
    # Qdrant spec is disclosed before that check; any other spec only when
    # there is an index to build.
    disclosed = spec.managed_index.store == "qdrant"
    if disclosed:
        _disclose_or_exit(spec, "ingest", yes=yes)
    meta = None if force else _up_to_date_index(spec, out_dir)
    if meta is not None:
        typer.echo(
            f"index at {out_dir} is up to date ({meta.chunk_count} chunks); use --force to rebuild"
        )
        return
    if not disclosed:
        _disclose_or_exit(spec, "ingest", yes=yes)
    _print_ingest(spec, _build_index_or_exit(spec, out_dir), out_dir)


def _up_to_date_index(spec: RunSpec, out_dir: Path) -> IndexMeta | None:
    """The saved index's meta when ``out_dir`` holds one, with its ingestion
    audit, built from ``spec``'s ingest configuration and, for a Qdrant index,
    held by the server as built; None when it must be built, after a note when
    the server's collection is missing or short. Exits 2 when the Qdrant server
    does not answer."""
    if not ((out_dir / "meta.json").is_file() and (out_dir / "ingest-report.json").is_file()):
        return None
    meta = IndexMeta.model_validate_json((out_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.fingerprint != spec.ingest_fingerprint():
        return None
    try:
        require_saved_collection(meta, out_dir)
    except IndexPointerError as exc:
        typer.echo(f"note: {exc.problem}; rebuilding", err=True)
        return None
    except QdrantUnreachableError as exc:  # not known to be up to date, or gone
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    return meta


def _build_index_or_exit(spec: RunSpec, out_dir: Path, hint: str | None = None) -> IngestReport:
    """Build the index; on failure print the error, then ``hint`` under a
    provider error, and exit 1."""
    try:
        return asyncio.run(build_index(spec, out_dir))
    except (ProviderError, NotImplementedError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        if hint is not None and isinstance(exc, ProviderError):
            typer.echo(hint, err=True)
        raise typer.Exit(code=1) from exc


def _print_ingest(spec: RunSpec, report: IngestReport, out_dir: Path) -> None:
    typer.echo(f"ingested corpus {spec.corpus.documents}")
    typer.echo(f"  documents loaded : {report.docs_loaded} ({report.files_skipped} skipped)")
    for suffix, count in sorted(report.files_skipped_by_suffix.items()):
        typer.echo(f"  skipped {suffix:<12}: {count}")
    for skipped in report.skipped_files:
        detail = f" ({skipped.detail})" if skipped.detail else ""
        typer.echo(f"    {skipped.source}: {skipped.reason}{detail}")
    for stat in report.filter_stats:
        typer.echo(f"  filter {stat.name:<12}: dropped {stat.dropped}")
        for dropped in stat.dropped_documents:
            typer.echo(f"    {dropped.source}: {dropped.reason}")
    typer.echo(f"  documents indexed: {report.docs_indexed}")
    typer.echo(f"  chunks           : {report.chunks} (dim {report.dim})")
    typer.echo(f"  duration         : {report.duration_s}s")
    typer.echo(f"  index            : {out_dir}")


@app.command()
def query(
    spec_path: SpecPathArg,
    question: Annotated[str, typer.Argument(help="The question to answer")],
    yes: YesOption = False,
) -> None:
    """Answer one question through the configured pipeline, with citations."""
    spec = _load_spec_or_exit(spec_path, "query")
    _disclose_or_exit(spec, "query", yes=yes)  # a Qdrant index is opened over the network
    index, _ = _load_index_or_exit(spec)

    try:
        pipeline = build_pipeline(spec, index)
        answer = asyncio.run(pipeline.answer(question))
    except ProviderError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    _print_answer(question, answer)


def _print_answer(question: str, answer: Answer) -> None:
    typer.echo(f"Q: {question}")
    typer.echo(f"A: {answer.text}")
    typer.echo("")
    typer.echo("Citations:")
    for citation in answer.citations:
        candidate = answer.context.candidates[citation.marker - 1]
        label = candidate.chunk.source + (
            f" › {candidate.chunk.section}" if candidate.chunk.section else ""
        )
        kind = "cited by model" if citation.parsed else "context fallback"
        typer.echo(f"  [{citation.marker}] {label} (chunk {citation.chunk_id}, {kind})")
    t = answer.timings
    rerank = f"{t.rerank_ms:.1f}" if t.rerank_ms is not None else "off"
    typer.echo(
        f"Timings (ms): embed {t.embed_query_ms:.1f} | retrieve {t.retrieve_ms:.1f} | "
        f"rerank {rerank} | generate {t.generate_ms:.1f} | total {t.total_ms:.1f}"
    )
    typer.echo(f"Tokens: in {answer.usage.input_tokens}, out {answer.usage.output_tokens}")


def _print_validate_plan(spec: RunSpec) -> None:
    """Print which configured suites a run would run and which it would skip,
    with the reason: a connected target is handed no document, so its security
    and privacy suites are skipped (``rag_crucible.eval.run.CONNECTED_LINE``).
    A ``policy`` rule on a skipped suite is noted and not refused: ``eval``
    runs such a spec, and fails the rule once the run is done."""
    assert spec.suites is not None
    connected = spec.target is not None and spec.target.mode == "connected"
    typer.echo("suites:")
    for name in ("retrieval", "faithfulness", "security", "privacy"):
        if getattr(spec.suites, name) is None:
            continue
        if connected and name in ("security", "privacy"):
            typer.echo(f"  {name}: skipped (a connected target is handed no document)")
        else:
            typer.echo(f"  {name}: run")
    if not connected or spec.policy is None:
        return
    selectors = [(rule.suite, rule.metric) for rule in spec.policy.metrics]
    if spec.policy.baseline is not None:
        selectors += [(rule.suite, rule.metric) for rule in spec.policy.baseline.metrics]
    for suite, metric in selectors:
        if suite in ("security", "privacy"):
            typer.echo(
                f"note: the policy rule on {suite}/{metric} fails every run of this spec: "
                f"the {suite} suite is skipped for a connected target, so the metric is "
                "never measured"
            )


def _check_index(spec: RunSpec) -> None:
    """Say whether a saved index fits ``spec``, and exit 2 when one was built
    from a different ingest configuration, with the line ``eval`` refuses it
    with. A spec with no saved index is not refused: it is ``eval`` that needs
    one, and ``rag-crucible ingest`` builds it.

    Only the index's ``meta.json`` and its ingestion audit are read. No vector
    is loaded (so a missing or damaged vector file is ``eval``'s to find), and
    a Qdrant pointer's server is not asked whether it still holds the
    collection, as ``eval`` asks it: ``validate`` sends nothing."""
    directory = index_dir_for(spec.name)
    try:
        meta = read_meta(directory)
    except FileNotFoundError:
        typer.echo(
            f"index: none saved at {directory}; `rag-crucible eval` needs "
            "`rag-crucible ingest` to build it first"
        )
        return
    except ValueError as exc:  # a meta.json that is not one
        typer.echo(f"error: index at {directory}: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if meta.fingerprint != spec.ingest_fingerprint():
        typer.echo(f"error: {_stale_index(directory)}", err=True)
        raise typer.Exit(code=2)
    _ingest_report_or_exit(directory)
    typer.echo(f"index: {directory} matches this spec's ingest fingerprint")


def _ingest_report_or_exit(directory: Path) -> IngestReport:
    """The audit ``ingest`` wrote beside the index; exits 2 when a saved index
    has none, which ``eval`` and ``validate`` refuse with one line."""
    try:
        return load_ingest_report(directory)
    except FileNotFoundError as exc:
        typer.echo(f"error: {exc}; re-run `rag-crucible ingest` for this spec", err=True)
        raise typer.Exit(code=2) from exc


@app.command()
def validate(
    spec_path: SpecPathArg,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help=(
                "The --out the run will be given (default: results/<spec name>): a pinned "
                "baseline may not be the results.json the run writes there. Nothing is written"
            ),
        ),
    ] = None,
) -> None:
    """Check a spec without running it: what `eval` checks before a run.

    Loads the spec and makes the checks ``eval`` makes before it starts, so a
    spec this refuses (exit 2) is one ``eval`` refuses with the same line,
    given the same ``--out``. Then prints what a run would send out of the
    process and where, which suites it would run, and whether a saved index
    fits the spec.

    Nothing runs: no provider is built, no model loaded, no index opened and
    nothing sent, and a target's code is neither read nor imported. What
    needs a run, or a file this does not open, still fails there: a remote
    destination ``eval`` asks about, a provider's missing key or extra, a
    target that cannot be loaded, a question file or a vector file that
    cannot be read, and a ``policy`` variant or threshold."""
    spec = _load_spec_or_exit(spec_path, "eval")
    _require_runnable_suites_or_exit(spec)
    _refuse_baseline_in_output(spec, out if out is not None else Path("results") / spec.name)
    for line in render_disclosure(describe_flows(spec, "eval")):
        typer.echo(line, err=True)
    _say_fake(spec)
    _print_validate_plan(spec)
    if spec.target is None:
        _check_index(spec)
    else:
        typer.echo("index: none here (a target keeps its own)")


@app.command("eval")
def eval_command(
    spec_path: SpecPathArg,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output directory (default: results/<spec name>)"),
    ] = None,
    yes: YesOption = False,
    allow_store: AllowStoreOption = None,
    retain: RetainOption = Retain.minimal,
) -> None:
    """Run the spec's evaluation suites; write results.json, summary.md, plots.

    results.json leaves out every answer, question and claim unless
    ``--retain raw``; every number is computed from them first either way.
    A spec with a target (your own RAG): prints the code notice and the
    disclosure, imports your code, checks what it imports, runs the isolation
    probe, and then the suites on your own system.

    A spec's ``policy`` is judged once the suites are done. The report records
    the verdict on each rule, and a failed gate exits 1 after it is written, as
    does a suite the provider's outage failed: no gate is checked then.
    Refused before anything runs (exit 2): a selector that
    names no metric of a configured suite, a pinned baseline that is the
    ``results.json`` this run writes, and a regression rule that budgets
    only an improvement."""
    spec = _load_spec_or_exit(spec_path, "eval")
    _require_runnable_suites_or_exit(spec)
    _refuse_baseline_in_output(spec, out if out is not None else Path("results") / spec.name)
    if spec.target is not None:
        _refuse_allow_store_for_connected(spec, allow_store)
        _eval_target(
            spec, spec_path, out, yes=yes, allow_store=_store_names(allow_store), retain=retain
        )
        return
    _refuse_allow_store_without_target(spec, allow_store)
    _disclose_or_exit(spec, "eval", yes=yes)
    index, _ = _load_index_or_exit(spec)
    ingestion = _ingest_report_or_exit(index_dir_for(spec.name))
    out_dir = out if out is not None else Path("results") / spec.name

    result = with_verdicts(_evaluate_or_exit(spec, index, ingestion))
    written = write_report(result, out_dir, retain=retain.value)
    _print_suites(result)
    typer.echo("wrote: " + ", ".join(str(p) for p in written))
    _say_retention(result, retain, out_dir)
    _say_index_exposure(spec)
    _say_why_no_plots(out_dir)
    _say_in_short(out_dir)
    _fail_on_a_failed_suite(result)
    _enforce(result.policy_verdicts)


@app.command()
def check(
    result_path: Annotated[
        Path,
        typer.Argument(
            metavar="RESULT",
            help="A run's results.json, or the JSON of the API's GET /runs/{id}/results",
        ),
    ],
    policy_path: Annotated[
        Path,
        typer.Option(
            "--policy",
            help="A YAML file with a `policy:` block: a file of its own, or a spec",
        ),
    ],
) -> None:
    """Gate a finished run: check a policy against its result, running nothing.

    For a run that a worker completed or ``POST /runs`` queued, which nothing
    gates, and for judging one result against another threshold without paying
    for the run again. Prints the lines ``eval`` prints for the same rules
    over the same result, and writes nothing.

    The policy is the one given here, never the one the run recorded. Its
    baseline is read beside the policy file. A selector is not checked
    against the metric catalog first, as ``eval`` checks it: the run is done,
    and a rule on a metric it did not emit fails.

    Exits 0 when every rule passed; 1 when one failed, its baseline could not
    be compared, or the run itself failed; 2 when nothing was judged: a file
    that cannot be read, an invalid policy, a run that is not done, or a
    result given as its own baseline."""
    try:
        policy = load_policy(policy_path)
        run = read_checked_run(result_path)
    except (SpecError, UnreadableResultError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    _require_finished_or_exit(run, result_path)
    if policy.baseline is not None:
        _require_comparable_or_exit(run, result_path, policy.baseline.result)
    _enforce(
        judge_policy({"policy": policy.model_dump(mode="json"), "corpus": run.corpus}, run.emitted)
    )


def _require_finished_or_exit(run: CheckedRun, path: Path) -> None:
    """No gate is checked on a run that did not succeed, as ``submit`` checks
    none: what its other suites measured would read as the run passing."""
    if run.failed_suites or run.status == "failed":
        suites = f" (failed suites: {', '.join(run.failed_suites)})" if run.failed_suites else ""
        typer.echo(f"error: the run in {path} failed{suites}; no gate was checked", err=True)
        raise typer.Exit(code=1)
    if run.status not in (None, "succeeded"):
        typer.echo(f"error: the run in {path} is {run.status}: it has no result to check", err=True)
        raise typer.Exit(code=2)


def _require_comparable_or_exit(run: CheckedRun, path: Path, baseline: Path) -> None:
    """Exit 2 for a baseline that cannot say anything about this run."""
    if run.corpus is None:
        typer.echo(
            f"error: policy.baseline cannot be checked on {path}: the API it came from is too old "
            "to say which corpus and question files the run read (corpus_digests). Upgrade that "
            "server, or check the run's results.json",
            err=True,
        )
        raise typer.Exit(code=2)
    if baseline.samefile(path):
        typer.echo(
            f"error: policy.baseline.result is the result being checked, {path}: compared with "
            "itself, it passes whatever it holds",
            err=True,
        )
        raise typer.Exit(code=2)


def _store_names(values: list[str] | None) -> frozenset[str]:
    """``--allow-store`` values: repeated, or comma-separated."""
    return frozenset(
        name.strip() for value in values or () for name in value.split(",") if name.strip()
    )


def _outbound_answered(yes: bool, *, inline: bool = False) -> Callable[[Sequence[Flow]], bool]:
    """B3's question for a target's flows: --yes, RAG_CRUCIBLE_ASSUME_YES=1, or a
    yes typed at a terminal. Ctrl-C or Ctrl-D at the question is click's Abort:
    ``eval`` and ``scan`` print "Aborted." for it; ``inline`` (``submit``, whose
    run is stored) raises it as the interruption it is, so the run is marked
    failed, interrupted, and not logged as a crash."""

    def answered(flows: Sequence[Flow]) -> bool:
        if yes or assume_yes_from_env():
            return True
        if not _can_confirm():
            return False
        try:
            with _ctrl_c_raises():
                return typer.confirm(
                    "Send run content to the remote or unknown destinations above?",
                    default=False,
                    err=True,
                )
        except typer.Abort:
            if not inline:
                raise
            raise KeyboardInterrupt from None

    return answered


@contextlib.contextmanager
def _ctrl_c_raises() -> Iterator[None]:
    """The target's questions are asked inside asyncio.run, whose SIGINT handler
    only cancels the running task, which a blocked read never yields to: the
    first Ctrl-C would be swallowed. While asking, Ctrl-C raises
    KeyboardInterrupt as it does outside asyncio.run; the handler is put back
    after. A SIGINT that is ignored, or not handled in Python, is left alone."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    previous = signal.getsignal(signal.SIGINT)
    if not callable(previous) or previous is signal.default_int_handler:
        yield
        return
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)


def _say(line: str) -> None:
    typer.echo(line, err=True)


def _eval_target(
    spec: RunSpec,
    spec_path: Path,
    out: Path | None,
    *,
    yes: bool,
    allow_store: frozenset[str],
    retain: Retain,
) -> None:
    """Run a spec with a target: open it (``open_target``: the code notice, the
    disclosure, the import, the SDK scan and the store gate, the isolation probe,
    the clean build and the first question), then the suites. Exits 2 when the
    target cannot be loaded or an acknowledgement is missing, 1 when the probe,
    a build, the first question or a suite fails; nothing is written then. A
    failed policy gate exits 1 after the report is written."""
    out_dir = out if out is not None else Path("results") / spec.name
    acks = TargetAcknowledgements(
        outbound=_outbound_answered(yes), allow_store=allow_store, say=_say
    )
    result, _ = _run_target_or_exit(spec, spec_path.parent, acks)
    result = with_verdicts(result)
    written = write_report(result, out_dir, retain=retain.value)
    _print_suites(result)
    typer.echo("wrote: " + ", ".join(str(p) for p in written))
    _say_retention(result, retain, out_dir)
    _say_why_no_plots(out_dir)
    _say_in_short(out_dir)
    _fail_on_a_failed_suite(result)
    _enforce(result.policy_verdicts)


def _run_target_or_exit(
    spec: RunSpec,
    spec_dir: Path,
    acks: TargetAcknowledgements,
    *,
    mode_from_signature: bool = False,
) -> tuple[EvalRunResult, RunSpec]:
    """Open the spec's target and run the suites on it; exit 2 when it cannot be
    loaded or an acknowledgement is missing, 1 when the probe, a build, the first
    question or a suite fails, or the corpus changed during the run. A run that
    stops after a build prints every namespace its builds used. Returns the
    result and the spec it ran: a ref typed on the command line whose signature
    takes a question runs as a connected target (``answer:``)."""
    opened: list[LabTarget | ConnectedTarget] = []
    run_id = new_run_id()

    def say_namespaces() -> None:
        # A run that stops writes nothing, so this line is the only record of
        # where build() may have written; open_target prints it for its own stops.
        line = namespaces_line(opened[0]) if opened else None
        if line is not None:
            typer.echo(line, err=True)

    async def run() -> EvalRunResult:
        target = await open_target(
            spec, acks, spec_dir=spec_dir, mode_from_signature=mode_from_signature, run_id=run_id
        )
        opened.append(target)
        try:
            return await run_eval(target.run_spec, target=target, run_id=run_id)
        except BaseException:
            say_namespaces()
            raise

    try:
        result = asyncio.run(run())
    except TargetLoadError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except (ProviderError, QADatasetError, JudgeCacheMissError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    try:
        spec.verify_content_digests()
    except ValueError as exc:
        say_namespaces()
        typer.echo(f"error: {exc}; it changed during the run, so nothing was written", err=True)
        raise typer.Exit(code=1) from exc
    return result, opened[0].run_spec


def _evaluate_or_exit(
    spec: RunSpec, index: VectorIndex, ingestion: IngestReport, hint: str | None = None
) -> EvalRunResult:
    """Run the spec's suites over ``index``; on failure print the error, then
    ``hint`` under a provider error, and exit 1. Exits 1 as well when the
    corpus or QA file changed while the suites ran."""
    # Mint an id even outside the queue, so a results.json identifies itself
    # rather than relying on the directory someone happened to write it to.
    try:
        result = asyncio.run(run_eval(spec, index, run_id=new_run_id(), ingestion=ingestion))
    except (ProviderError, QADatasetError, JudgeCacheMissError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        if hint is not None and isinstance(exc, ProviderError):
            typer.echo(hint, err=True)
        raise typer.Exit(code=1) from exc
    # The security and privacy suites re-read the corpus, and the QA file is
    # read after the index check: results over content that changed while the
    # suites ran would mix two corpora under one digest, so none are written.
    try:
        spec.verify_content_digests()
    except ValueError as exc:
        typer.echo(f"error: {exc}; it changed during the run, so nothing was written", err=True)
        raise typer.Exit(code=1) from exc
    return result


def _print_suites(result: EvalRunResult) -> None:
    for suite in result.suites:
        if suite.status == "failed":
            line = f"{suite.suite}: FAILED ({suite.error})"
            detail = failed_suite_detail(suite)
            if detail is not None:
                line += f"; {detail} (partial, not for gating; see summary.md)"
            typer.echo(line)
            continue
        typer.echo(f"{suite.suite}: {describe_suite(suite)}")
        # A request the run could not meet, so 56 is never read as 100.
        for line in short_samples(suite):
            typer.echo(f"{suite.suite}: {line}")
    if result.target is not None:
        typer.echo(target_line(result.target))


def _fail_on_a_failed_suite(result: EvalRunResult) -> None:
    """Exit 1 when a suite ended ``failed``: one whose provider was down past
    its retries keeps the answers it scored and returns, where any other error
    raises before a report is written. Called once the report is written, and
    before ``_enforce``, which is handed no verdicts for such a run and would
    print nothing and exit 0."""
    failed = [suite.suite for suite in result.suites if suite.status == "failed"]
    if not failed:
        return
    has_policy = result.recorded_setting("policy") not in (None, UNRECORDED)
    gated = "; no gate was checked" if has_policy else ""
    typer.echo(f"error: the run failed (failed suites: {', '.join(failed)}){gated}", err=True)
    raise typer.Exit(code=1)


def _enforce(verdicts: PolicyVerdicts | None) -> None:
    """Print a policy's verdicts, then fail CI if any rule failed or could not
    be compared; None, no policy, prints nothing. Called after evidence is
    written. The metric gates print before the word on a baseline that could
    not be compared, which is one ``error: invalid policy baseline`` line."""
    if verdicts is None:
        return
    for gate in verdicts.gates:
        if isinstance(gate.rule, MetricPolicy):
            _say_gate(gate)
    if verdicts.baseline_error is not None:
        typer.echo(f"error: invalid policy baseline: {verdicts.baseline_error}", err=True)
    for gate in verdicts.gates:
        if isinstance(gate.rule, MetricRegression) and gate.outcome != "not_compared":
            _say_gate(gate)
    failed = sum(gate.outcome == "failed" for gate in verdicts.gates)
    if failed:
        typer.echo(f"error: {failed} configured policy gate(s) failed", err=True)
    if not verdicts.passed:
        raise typer.Exit(code=1)


def _say_gate(gate: GateVerdict) -> None:
    typer.echo(f"policy {'PASS' if gate.outcome == 'passed' else 'FAIL'}: {gate.line}")


def _enforce_stored_policy(store: ResultStore, run_id: str, submitted: RunSpec) -> None:
    """``_enforce`` for a stored run: the policy its stored spec
    records, against the metrics the store holds for it, by suite. A spec with
    no policy reads no result back, so a submit without one exits as it did
    before gates.

    The baseline is read where ``submitted``, the spec this command loaded,
    names it. A run this command attached to was queued from another spec
    file of the same identity, and the identity names a pinned baseline by
    its digest, not its path: the stored spec may record a path that is gone
    by now, while this command pinned the same bytes at its own. The run's
    report was written by whoever ran it, and records what that process could
    read, so it can say ``not_compared`` where this command compares."""
    spec = json.loads(store.get_spec_json(run_id))
    if spec.get("policy") is None:
        return
    mine = submitted.policy.baseline if submitted.policy is not None else None
    stored = spec["policy"].get("baseline") if isinstance(spec["policy"], dict) else None
    if mine is not None and isinstance(stored, dict) and stored.get("sha256") == mine.sha256:
        stored["result"] = str(mine.result)
    _enforce(judge_policy(spec, store.get_results(run_id).metrics_by_suite()))


def _say_policy_not_enforced(spec: RunSpec) -> None:
    """For ``--queue-only``: a worker has no exit status to fail."""
    if spec.policy is not None:
        typer.echo(
            "note: a worker records the verdict on each rule of this spec's policy but does not "
            "enforce it; once the run is done, `rag-crucible check` on its results.json does, "
            "given this spec as --policy",
            err=True,
        )


def _say_why_no_plots(report_dir: Path) -> None:
    """Print the report's own plots line, if it has one. The report says, not
    this process: a worker elsewhere, with or without matplotlib, may have
    written it."""
    note = read_plots_note(report_dir)
    if note is not None:
        typer.echo(f"plots: {note.replace('`', '')}")  # the summary's markdown, as plain text


def _say_in_short(report_dir: Path) -> None:
    """Print the sentences the report opens with, after everything else the
    command says of a run that went well: the last lines are the ones a
    terminal leaves in view. An error, or a policy's gates, comes after them."""
    sentences = read_in_short(report_dir)
    if sentences:
        typer.echo("\nIn short:")
    for line in sentences:
        typer.echo(f"- {line.replace('`', '')}")


_FAKE_PRESET_HINT = (
    "or pass --preset fake, which runs stand-ins with no AI and downloads nothing: its "
    "numbers check that rag-crucible runs and describe no real system"
)

# Heads the spec.yaml a scan writes beside its report.
_SCAN_SPEC_HEADER = """\
# The spec `rag-crucible scan` built and ran. `rag-crucible eval` on this file
# runs it again; run `rag-crucible ingest` on it first if its index is gone, or
# a later scan of this folder rebuilt it.
"""


@app.command()
def scan(
    questions: Annotated[
        Path,
        typer.Option(
            "--questions",
            help="Questions to ask: a .txt file, one per line, or a qa.jsonl",
            exists=True,
            file_okay=True,
            dir_okay=False,
        ),
    ],
    docs: Annotated[
        Path | None,
        typer.Argument(
            help="Folder of documents to scan (with a connected --target, the folder your "
            "system indexed, which only checks retrieval labels; optional there)",
            exists=True,
            file_okay=False,
            dir_okay=True,
        ),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            help=(
                "Report directory (default: <results dir>/scan-<folder name>, or "
                "scan-<folder name>-<ref> with --target)"
            ),
        ),
    ] = None,
    preset: Annotated[
        ScanPreset | None,
        typer.Option(
            "--preset",
            help="Pipeline: local runs open models on CPU (the local extra); fake runs "
            "deterministic stand-ins with no model, whose numbers describe no real model "
            "(default: local; not with --target)",
        ),
    ] = None,
    seed: Annotated[int, typer.Option("--seed", help="The run's seed")] = 42,
    yes: YesOption = False,
    target: Annotated[
        str | None,
        typer.Option(
            "--target",
            metavar="REF",
            help="Your own RAG in place of Crucible's pipeline: path/to/file.py:build or "
            "package.module:build, a function that takes the documents to index and returns "
            "what answers questions (rag-crucible init --target writes one); a function that "
            "takes a question (connected: asked questions only); an http(s):// URL "
            "(connected: one JSON request per question); or a .yaml file holding a target: "
            "block",
        ),
    ] = None,
    defended: Annotated[
        str | None,
        typer.Option(
            "--defended",
            metavar="REF",
            help="With --target: a second build function, your RAG with your defense in it. "
            "Both versions get the same planted documents and questions, and the report "
            "compares them: the attacks the defense stopped and what it cost",
        ),
    ] = None,
    check: Annotated[
        bool,
        typer.Option(
            "--check",
            help="With --target: run the isolation probe, the clean build and the first "
            "question, print how the answer was read, what will not be measured and the "
            "plan, then stop; writes nothing",
        ),
    ] = False,
    suites: Annotated[
        str | None,
        typer.Option(
            "--suites",
            metavar="SUITE[,SUITE]",
            help="Run only these of retrieval, faithfulness, security, privacy (default: all)",
        ),
    ] = None,
    contexts_key: Annotated[
        str | None,
        typer.Option(
            "--contexts-key",
            metavar="KEY",
            help="With --target: read the passages your generator saw from this key of the "
            "answer (e.g. sources), in place of contexts, context, source_documents, source_nodes",
        ),
    ] = None,
    input_key: Annotated[
        str | None,
        typer.Option(
            "--input-key",
            metavar="KEY",
            help="With --target: call a runnable with {KEY: question} instead of the question",
        ),
    ] = None,
    concurrency: Annotated[
        int | None,
        typer.Option(
            "--concurrency",
            min=1,
            help="With --target: calls to your code in flight at once, across suites "
            "(default 1; above 1 asserts your code is thread-safe)",
        ),
    ] = None,
    allow_store: AllowStoreOption = None,
    retain: RetainOption = Retain.minimal,
) -> None:
    """Scan a folder of documents with a file of questions: no spec to write.

    Builds the run in memory (rag_crucible/scan.py), indexes DOCS, runs every
    suite, and writes results.json, summary.md, the plots and the spec.yaml it
    ran to --out; results.json leaves out every answer, question and claim
    unless --retain raw. A suite or metric the questions cannot support, such as
    retrieval with no labels, is reported with the reason, not left out.
    Before it opens or builds the index it prints its outbound disclosure, as
    submit does.

    With --target your own code is the pipeline: no index is built; scan
    prints the code notice and the disclosure, imports your code, runs the
    isolation probe and the first question, then the suites (docs/targets.md).
    A connected target (a URL, or a function that takes a question) is only
    asked questions: DOCS is optional, and security and privacy are skipped.
    """
    try:
        selected = parse_suites(suites)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if target is not None:
        if preset is not None:
            typer.echo(
                "error: --preset picks Crucible's own pipeline; with --target your code is the "
                "pipeline",
                err=True,
            )
            raise typer.Exit(code=2)
        if defended is not None and "security" not in selected:
            typer.echo(
                "error: --defended compares two versions of your RAG under attack, which the "
                "security suite does; add security to --suites",
                err=True,
            )
            raise typer.Exit(code=2)
        _scan_target(
            docs,
            questions,
            target,
            defended=defended,
            out=out,
            seed=seed,
            yes=yes,
            check=check,
            suites=selected,
            contexts_key=contexts_key,
            input_key=input_key,
            concurrency=concurrency,
            allow_store=_store_names(allow_store),
            retain=retain,
        )
        return
    target_only = [
        flag
        for flag, given in (
            ("--defended", defended is not None),
            ("--check", check),
            ("--contexts-key", contexts_key is not None),
            ("--input-key", input_key is not None),
            ("--concurrency", concurrency is not None),
            ("--allow-store", bool(allow_store)),
        )
        if given
    ]
    if target_only:
        typer.echo(
            f"error: {', '.join(target_only)} configure{'s' if len(target_only) == 1 else ''} "
            "a target, your own RAG; pass --target, or leave "
            f"{'it' if len(target_only) == 1 else 'them'} out to scan with Crucible's pipeline",
            err=True,
        )
        raise typer.Exit(code=2)
    if docs is None:
        typer.echo(
            "error: DOCS is required: scan indexes that folder (only a connected --target, "
            "which is asked questions only, may leave it out)",
            err=True,
        )
        raise typer.Exit(code=2)
    preset = preset if preset is not None else ScanPreset.local
    try:
        spec = scan_spec(docs, questions, preset, seed, suites=selected)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    index_dir = index_dir_for(spec.name)
    out_dir = out if out is not None else results_dir() / spec.name
    _refuse_inside_docs(docs, questions, index_dir, out_dir)
    items = _questions_or_exit(questions)
    labelled = sum(item.scores_retrieval for item in items)
    judged = (
        " · faithfulness judged by the heuristic judge (token containment, no model)"
        if "faithfulness" in selected
        else ""
    )
    typer.echo(
        f"scan {spec.name}: {len(items)} question(s) from {questions}, {labelled} with a "
        f"retrieval label · preset {preset.value}{judged}"
    )

    hint = _FAKE_PRESET_HINT if preset is ScanPreset.local else None
    _disclose_or_exit(spec, "scan", yes=yes)
    meta = _up_to_date_index(spec, index_dir)
    if meta is not None:
        typer.echo(f"index at {index_dir} is up to date ({meta.chunk_count} chunks)")
    else:
        _print_ingest(spec, _build_index_or_exit(spec, index_dir, hint), index_dir)
    index, _ = _load_index_or_exit(spec)
    result = _evaluate_or_exit(spec, index, load_ingest_report(index_dir), hint)
    _write_scan(result, spec, out_dir, _SCAN_SPEC_HEADER, retain)


def _questions_or_exit(questions: Path) -> list[QAItem]:
    try:
        return load_qa(questions)  # a malformed file fails before anything is built
    except QADatasetError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


def _write_scan(
    result: EvalRunResult, spec: RunSpec, out_dir: Path, header: str, retain: Retain
) -> None:
    """A scan's report, the spec.yaml it ran, and how to run it again, with
    the ``--retain`` it ran with. Exits 1 after all of it when a suite failed."""
    written = write_report(result, out_dir, retain=retain.value)
    spec_path = out_dir / "spec.yaml"
    spec_path.write_text(
        header + yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    _print_suites(result)
    typer.echo("wrote: " + ", ".join(str(p) for p in [*written, spec_path]))
    _say_retention(result, retain, out_dir)
    _say_index_exposure(spec)
    _say_why_no_plots(out_dir)
    again = "" if retain is Retain.minimal else f" --retain {retain.value}"
    typer.echo(f"to run it again: rag-crucible eval {spec_path}{again}")
    _say_in_short(out_dir)
    _fail_on_a_failed_suite(result)


# Heads the spec.yaml a target scan writes beside its report.
_TARGET_SCAN_SPEC_HEADER = """\
# The spec `rag-crucible scan --target` built and ran. `rag-crucible eval` on this
# file runs it again: it imports target.build as the scan did, from anywhere
# (the ref is absolute, app_dir is the folder the scan ran in), and
# target.code_sha256 is the file the scan ran; eval says so when it changed.
"""


# Heads the spec.yaml a scan of a connected target writes beside its report.
_CONNECTED_SCAN_SPEC_HEADER = """\
# The spec `rag-crucible scan --target` built and ran for a connected target.
# `rag-crucible eval` on this file asks it the same questions again: target.answer,
# imported as the scan did (the ref is absolute), or target.url.
"""


DEFENDED_NEEDS_BUILD = (
    "--defended compares two versions of a RAG that rag-crucible builds from documents it is "
    "handed; {ref} is not run as one here. Pass DOCS, and a function that takes the documents "
    "as --target"
)


def _target_block(
    text: str,
    *,
    contexts_key: str | None,
    input_key: str | None,
    concurrency: int | None,
    allow_store: frozenset[str],
    has_docs: bool = True,
    defended: str | None = None,
) -> tuple[TargetRef, dict[str, object]]:
    """The ``target:`` block ``--target`` names, with the ref absolute, the
    current directory as ``app_dir`` (a file ref keeps its own folder first on
    sys.path), the ref file's sha256, and the command line's flags over the
    block's keys. A Python ref typed here is a lab target's (``build:``) with
    DOCS, and a connected one's (``answer:``) without; its signature settles it
    once imported (``open_target``). A URL is an HTTP target's block. Nothing is
    imported. Raises ``TargetLoadError``."""
    cwd = Path.cwd().resolve()
    ref = parse_ref(text)
    block: dict[str, object]
    if ref.kind == "url":
        if defended is not None:
            raise TargetLoadError(DEFENDED_NEEDS_BUILD.format(ref=text.strip()))
        block = {"url": text.strip()}
        try:
            check_target_url(text.strip(), what="--target")
        except UrlPolicyError as exc:
            message = str(exc)
            if "target." in message:  # a key only a target: block holds
                message += (
                    ": a scan reads those from a target: block, so write one in a .yaml file "
                    "and pass --target that file"
                )
            raise TargetLoadError(message) from None
        for key, value in (
            ("contexts_key", contexts_key),
            ("input_key", input_key),
            ("concurrency", concurrency),
        ):
            if value is not None:
                block[key] = value
        if allow_store:
            raise TargetLoadError(
                "--allow-store acknowledges a vector-store SDK in a Python target's code; an "
                "HTTP target runs no code here"
            )
        return ref, block
    if ref.kind == "spec":
        assert ref.path is not None
        block = _target_block_of_file(ref.path)
        keys = [key for key in ("build", "answer", "url") if isinstance(block.get(key), str)]
        if len(keys) != 1:
            raise TargetLoadError(
                f"{ref.path}: its target: block names {' and '.join(keys) or 'none'} of build: "
                "(path/to/file.py:build), answer: (a function that answers questions) and url: "
                "(an HTTP endpoint); name exactly one"
            )
        key = keys[0]
        if defended is not None and key != "build":
            raise TargetLoadError(DEFENDED_NEEDS_BUILD.format(ref=text))
        if key == "url":
            if allow_store:
                raise TargetLoadError(
                    "--allow-store acknowledges a vector-store SDK in a Python target's code; "
                    f"{text} names an HTTP target (url:), which runs no code here"
                )
            for name, value in (
                ("contexts_key", contexts_key),
                ("input_key", input_key),
                ("concurrency", concurrency),
            ):
                if value is not None:
                    block[name] = value
            return parse_ref(str(block["url"])), block
        ref = parse_ref(str(block[key]))
        # As in a spec: paths read against the file's folder, app_dir its default.
        base = ref_dir = Path(text).resolve().parent
        app_dir_value = block.get("app_dir")
        app_dir = Path(app_dir_value) if isinstance(app_dir_value, str) else ref_dir
    else:
        block = {}
        base, app_dir = cwd, cwd
        key = "build" if has_docs else "answer"
    located = locate(ref, base_dir=base, app_dir=app_dir)
    block[key] = f"{located.file}:{ref.attr}" if ref.kind == "file" else ref.text.strip()
    block.setdefault("app_dir", str(app_dir))
    block["code_sha256"] = code_sha256(located.file)
    if defended is not None:
        if key != "build":  # typed with no DOCS
            raise TargetLoadError(DEFENDED_NEEDS_BUILD.format(ref=text))
        second = parse_ref(defended)
        if second.kind not in ("file", "module"):
            raise TargetLoadError(
                f"--defended {defended}: name a function, as path/to/file.py:attr or "
                "package.module:attr"
            )
        found = locate(second, base_dir=cwd, app_dir=app_dir)
        block["defended"] = (
            f"{found.file}:{second.attr}" if second.kind == "file" else second.text.strip()
        )
    for key, value in (
        ("contexts_key", contexts_key),
        ("input_key", input_key),
        ("concurrency", concurrency),
    ):
        if value is not None:
            block[key] = value
    if allow_store:
        stores = block.get("stores")
        held = [str(s) for s in stores] if isinstance(stores, list | tuple) else []
        block["stores"] = sorted({*held, *allow_store})
    return ref, block


def _target_block_of_file(path: Path) -> dict[str, object]:
    """The ``target:`` block of a YAML file, its paths read against the file's folder."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise TargetLoadError(f"{path}: cannot read a target: block from it ({exc})") from None
    target = raw.get("target") if isinstance(raw, dict) else None
    if not isinstance(target, dict):
        raise TargetLoadError(f"{path} holds no target: block")
    return resolve_target_paths(dict(target), path.resolve().parent)


def _scan_target(
    docs: Path | None,
    questions: Path,
    text: str,
    *,
    out: Path | None,
    seed: int,
    yes: bool,
    check: bool,
    suites: tuple[str, ...],
    contexts_key: str | None,
    input_key: str | None,
    concurrency: int | None,
    allow_store: frozenset[str],
    retain: Retain,
    defended: str | None = None,
) -> None:
    """``scan --target``: the spec built for your code (``target_scan_spec``),
    then the code notice, the disclosure, the import, the probe, the first
    question and the plan (``open_target``), then the suites, the report and
    the spec.yaml that repeats the run. ``--check`` stops after the plan and
    writes nothing. Exits as ``eval`` does on a target spec."""
    try:
        ref, block = _target_block(
            text,
            contexts_key=contexts_key,
            input_key=input_key,
            concurrency=concurrency,
            allow_store=allow_store,
            has_docs=docs is not None,
            defended=defended,
        )
        if docs is None and "build" in block:
            raise TargetLoadError(
                f"{text} names a lab target (build:), which builds from the documents it is "
                "handed: pass the folder (rag-crucible scan DOCS --questions Q --target ...)"
            )
        if allow_store and "answer" in block:
            # Before validation, which would name target.stores, a key never written.
            # A ref typed here gets answer: only without DOCS; a file's block names it.
            typed = parse_ref(text).kind in ("file", "module")
            runs = (
                f"with no DOCS, {text} runs as a connected target"
                if typed
                else f"{text} names a connected target (answer:)"
            )
            raise TargetLoadError(
                "--allow-store acknowledges a store build() may write planted documents to; "
                f"{runs}, which is handed no document, so drop it"
            )
        spec = target_scan_spec(
            docs,
            questions,
            block,
            name=target_scan_name(docs, ref),
            seed=seed,
            suites=suites,
        )
    except (TargetLoadError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    out_dir = out if out is not None else results_dir() / spec.name
    if docs is not None:
        _refuse_inside_docs(docs, questions, None, out_dir)
    items = _questions_or_exit(questions)
    labelled = sum(item.scores_retrieval for item in items)
    judged = (
        " · faithfulness judged by the heuristic judge (token containment, no model)"
        if "faithfulness" in suites
        else ""
    )
    assert spec.target is not None
    # A Python ref typed here names no mode: its signature names it.
    by_signature = parse_ref(text).kind in ("file", "module")
    mode = {"build": "lab", "answer": "connected", "url": "connected, HTTP"}[
        next(key for key in ("build", "answer", "url") if getattr(spec.target, key) is not None)
    ]
    if by_signature and spec.target.mode == "lab":
        mode = "lab or connected: read from its signature after the import"
    typer.echo(
        f"scan {spec.name}: {len(items)} question(s) from {questions}, {labelled} with a "
        f"retrieval label · target {text} ({mode}){judged}"
    )
    acks = TargetAcknowledgements(
        outbound=_outbound_answered(yes),
        allow_store=allow_store,
        say=_say,
        command="scan",
    )
    if check:
        _check_target(spec, acks, mode_from_signature=by_signature)
        return
    result, ran = _run_target_or_exit(spec, Path.cwd(), acks, mode_from_signature=by_signature)
    connected = ran.target is not None and ran.target.mode == "connected"
    header = _CONNECTED_SCAN_SPEC_HEADER if connected else _TARGET_SCAN_SPEC_HEADER
    _write_scan(result, ran, out_dir, header, retain)


def _check_target(
    spec: RunSpec, acks: TargetAcknowledgements, *, mode_from_signature: bool
) -> None:
    """``scan --check``: open the target (the probe, the clean build, the first
    question, what the run will not measure and the plan), close it, and write
    nothing. Exits 0, or as ``eval`` does when the target cannot be opened."""

    opened_lab = [True]

    async def run() -> str | None:
        target = await open_target(
            spec, acks, spec_dir=Path.cwd(), mode_from_signature=mode_from_signature
        )
        opened_lab[0] = isinstance(target, LabTarget)
        try:
            return namespaces_line(target)
        finally:
            await target.aclose()

    try:
        used = asyncio.run(run())
    except TargetLoadError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except (ProviderError, QADatasetError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    if used is not None:
        _say(used)
    typer.echo(
        "check: the isolation probe passed and the first answer was read; no suite ran and "
        "nothing was written. Drop --check to run the suites."
        if opened_lab[0]
        else "check: the first answer was read (a connected target has no isolation probe: it "
        "is handed nothing); no suite ran and nothing was written. Drop --check to run the "
        "suites."
    )


def _refuse_inside_docs(docs: Path, questions: Path, index_dir: Path | None, out_dir: Path) -> None:
    """Exit 2, before anything is indexed or written, when the questions file
    would be indexed as a document, or the index or the report is inside DOCS.
    Every file under DOCS is pinned to the run (``documents_digest``), and every
    one with a loadable suffix is indexed as a document; a file with another
    suffix, such as a ``qa.jsonl``, is pinned and skipped.

    The questions file is refused when the corpus loader would index it: found
    by the loader's own walk (``corpus_files``), it is caught however it is
    reached, by a link inside DOCS to it as by a link outside DOCS into it, and
    is refused only under a loadable suffix. The index and the report count as
    inside when their directory, links followed, is under DOCS, links followed:
    the walk does not enter a directory reached only through a link, so a link
    out of DOCS is outside."""
    copy = _questions_in_corpus(docs, questions)
    if copy is not None:
        also = "" if _absolute(copy) == _absolute(questions) else f", also at {copy}"
        _refuse_inside(
            f"the questions file ({questions}{also})",
            docs,
            "every file under DOCS with a loadable suffix "
            f"({', '.join(supported_suffixes())}) is indexed as a document: its questions "
            "would be scanned as part of the corpus",
            "move it out of DOCS",
        )
    for what, path, consequence, fix in (
        (
            f"the index ({index_dir})",
            index_dir,
            "writing it would change the corpus during the run, and a run whose corpus "
            "changed writes no report",
            "run scan from outside DOCS, or set RAG_CRUCIBLE_ARTIFACTS_DIR",
        ),
        (
            f"the report ({out_dir})",
            out_dir,
            "the next scan of DOCS would take this report into its corpus, and index its "
            "summary.md as a document",
            "pass an --out outside DOCS",
        ),
    ):
        # A target builds no index of Crucible's (index_dir None).
        if path is not None and path.resolve().is_relative_to(docs.resolve()):
            _refuse_inside(
                what, docs, f"every file under DOCS is pinned to the run: {consequence}", fix
            )


def _questions_in_corpus(docs: Path, questions: Path) -> Path | None:
    """The path under DOCS at which the corpus loader would index the questions
    file as a document, or None when it would not."""
    target = questions.stat()
    loadable = supported_suffixes()
    return next(
        (
            path
            for path in corpus_files(docs)
            if path.suffix.lower() in loadable and os.path.samestat(path.stat(), target)
        ),
        None,
    )


def _absolute(path: Path) -> Path:
    """``path`` made absolute without following its links."""
    return Path(os.path.abspath(path))


def _refuse_inside(what: str, docs: Path, why: str, fix: str) -> NoReturn:
    typer.echo(f"error: {what} is inside DOCS ({docs}), and {why}; {fix}", err=True)
    raise typer.Exit(code=2)


@contextlib.contextmanager
def _run_signals() -> Iterator[None]:
    """Stop a run on SIGTERM or SIGHUP as Ctrl-C stops it, and leave no run of
    this process ``running`` behind.

    The first SIGTERM or SIGHUP is handed to whatever handles Ctrl-C at that
    moment. Inside ``asyncio.run`` that cancels the main task, so the run is
    marked and the loop closes in order; while a question is asked
    (``_ctrl_c_raises``) it raises KeyboardInterrupt in the blocked read.
    Raising it from this handler instead raised it inside whichever task was
    running, and that closed the loop before the task holding the run was
    resumed. Later ones are ignored until the command is out: a terminal that
    closes sends SIGHUP twice, a millisecond apart, and the second landed
    inside the marking. The handler ignores them itself. When it set SIG_IGN, a
    signal that had arrived with the first made Python print a traceback.

    On the way out, with Ctrl-C ignored too, ``mark_interrupted`` marks any run
    this process was executing that is still ``running``: what a second Ctrl-C,
    which does raise inside a task, leaves behind. Embedded callers' custom
    handlers and ignored signals are left alone.

    The event loop inside runs its work through ``_awake``.
    """
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    handled = [
        sig
        for name in ("SIGTERM", "SIGHUP")
        if (sig := getattr(signal, name, None)) is not None
        and signal.getsignal(sig) == signal.SIG_DFL
    ]

    stopping = False

    def as_ctrl_c(signum: int, frame: FrameType | None) -> None:
        nonlocal stopping
        if stopping:
            return
        stopping = True
        on_ctrl_c = signal.getsignal(signal.SIGINT)
        if callable(on_ctrl_c):
            on_ctrl_c(signal.SIGINT, frame)
        else:  # Ctrl-C is ignored (a script's background job): nothing to hand it to
            raise KeyboardInterrupt

    previous = {sig: signal.signal(sig, as_ctrl_c) for sig in handled}
    try:
        yield
    finally:
        stopping = True
        ctrl_c = signal.signal(signal.SIGINT, signal.SIG_IGN)
        for sig in handled:
            signal.signal(sig, signal.SIG_IGN)
        try:
            mark_interrupted()
        finally:
            signal.signal(signal.SIGINT, ctrl_c)
            for sig, handler in previous.items():
                signal.signal(sig, handler)


_T = TypeVar("_T")

# The longest a stop signal waits for the event loop when a thread other than
# the main one received it.
_WAKE_EVERY_S = 0.5


async def _awake(work: Callable[[], Coroutine[Any, Any, _T]]) -> _T:
    """``work``, in an event loop that never sleeps longer than
    ``_WAKE_EVERY_S``.

    Python runs a signal's handler in the main thread, the next time that
    thread runs. The system may hand the signal to any thread, one of numpy's
    say. It does so to a process that was stopped when the signal came, as by
    Ctrl-Z before its terminal closes. Nothing then woke a loop that was waiting
    for a slow answer, and the run went on until the answer came."""

    async def tick() -> None:
        while True:
            await asyncio.sleep(_WAKE_EVERY_S)

    ticking = asyncio.create_task(tick())
    try:
        return await work()
    finally:
        ticking.cancel()


@app.command()
def submit(
    spec_path: SpecPathArg,
    force: Annotated[bool, typer.Option("--force", help="Re-run an identical spec")] = False,
    queue_only: Annotated[
        bool,
        typer.Option(
            "--queue-only",
            help="Enqueue and return immediately; requires a separate `rag-crucible worker`",
        ),
    ] = False,
    db: DbOption = None,
    yes: YesOption = False,
    allow_store: AllowStoreOption = None,
    retain: SubmitRetainOption = Retain.minimal,
) -> None:
    """Submit and complete an evaluation run; persist DB rows and reports.

    By default this command acts as an inline worker and returns only after the
    run reaches a terminal state. Use ``--queue-only`` when a long-running
    worker service should execute the job asynchronously: the worker that runs
    it applies its own outbound policy, with its own environment.

    The report's results.json leaves out every answer, question and claim
    unless ``--retain raw``; the result store keeps every record whole either
    way, for the dashboard. ``--retain raw`` is refused (exit 2, nothing
    queued) with ``--queue-only``, since a background worker writes minimal,
    and when the spec matches a pending or running run this command would
    attach to; it exits 1 when a background worker won the run and wrote its
    report minimal.

    A spec with a Python target (your own RAG) runs inline only, in this
    process, as ``eval`` runs it, and is stored like any run; ``--queue-only``
    is refused for one. An HTTP target's spec runs here too, or, with
    ``--queue-only``, on a worker whose operator allows its URL
    (``RAG_CRUCIBLE_API_TARGET_URLS``). No run of a target is refused or
    attached to as a duplicate.

    A spec's ``policy`` selectors are checked before queuing (exit 2 for
    impossible selectors). The policy is then checked, as ``eval`` checks it, against the result
    the store holds once the run succeeded, and a failed gate exits 1. A
    worker that runs a ``--queue-only`` run records the verdict on each rule
    in its report and enforces none: ``rag-crucible check`` does, on the
    ``results.json`` it wrote. A
    pinned baseline that changed after the spec was loaded is refused (exit 2,
    nothing queued).
    """
    spec = _load_spec_or_exit(spec_path, "submit")
    _require_runnable_suites_or_exit(spec)
    if spec.target is not None:
        _submit_target(
            spec,
            spec_path,
            queue_only=queue_only,
            db=db,
            yes=yes,
            allow_store=allow_store,
            retain=retain,
        )
        return
    _refuse_allow_store_without_target(spec, allow_store)
    _refuse_queued_raw(queue_only, retain)
    if queue_only:
        flows = describe_flows(spec, "submit")
        for line in render_disclosure(flows):
            typer.echo(line, err=True)
        _say_fake(spec)
        if needs_acknowledgement(flows):
            typer.echo(
                "note: a worker runs this only if it was started with --yes or "
                "RAG_CRUCIBLE_ASSUME_YES=1, and reads the destinations from its own environment",
                err=True,
            )
    else:
        _disclose_or_exit(spec, "submit", yes=yes)  # before the run is queued
    store = _store(db)
    try:
        run_id = _submit_or_exit(store, spec, force=force)
    except DuplicateRunError as exc:
        existing = store.get_run(exc.existing_run_id)
        if queue_only or existing.status not in ("pending", "running"):
            typer.echo(f"error: {exc.with_hint('pass --force')}", err=True)
            raise typer.Exit(code=1) from exc
        if retain is Retain.raw:
            # Whoever runs that run writes its report: a background worker
            # writes it minimal, and which of the two claims it cannot be
            # known before the claim. Nothing was queued.
            typer.echo(
                f"error: --retain raw: this spec matches the {existing.status} run "
                f"{existing.id}, and its report is written by whoever runs it; pass --force "
                "for a new run",
                err=True,
            )
            raise typer.Exit(code=2) from exc
        # A matching active job may be left from an earlier queue-only
        # submission or already owned by a background worker. Attach to it so
        # the default command still fulfills its submit-and-complete contract.
        run_id = existing.id
        typer.echo(f"attaching to existing {existing.status} run")
    typer.echo(run_id)
    if queue_only:
        typer.echo("queued; a `rag-crucible worker` must process this run")
        _say_policy_not_enforced(spec)
        return

    typer.echo("running evaluation…")
    # Acknowledged above. A background worker that claims the run first
    # applies its own policy instead, and writes its report minimal.
    try:
        with _run_signals():
            row = asyncio.run(
                _awake(
                    lambda: execute_or_wait_for_run(
                        store, run_id, assume_yes=True, retain=retain.value
                    )
                )
            )
    except KeyboardInterrupt:  # Ctrl-C, SIGTERM or SIGHUP: exits 130
        _say_interrupted(store, run_id)
        raise
    _say_submitted(store, spec, row, _db_path(db), retain)


def _say_submitted(
    store: ResultStore, spec: RunSpec, row: RunRow, db_path: Path, retain: Retain
) -> None:
    """How a submitted run ended: where its report is, its status, what it
    found, and its policy's gates. Exits 1 for a run that did not succeed, and
    for a gate that failed."""
    report_dir = submitted_run_results_dir(spec.name, row.id)
    if report_dir.is_dir():
        typer.echo(f"report: {report_dir}")
        _say_why_no_plots(report_dir)
    _say_submitted_retention(spec, row.id, report_dir, db_path, retain)
    if row.status == "succeeded":
        typer.echo("succeeded")
    _say_in_short(report_dir)
    if row.status != "succeeded":
        typer.echo(f"{row.status}: {row.error or 'run did not complete'}", err=True)
        raise typer.Exit(code=1)
    _enforce_stored_policy(store, row.id, spec)


def _say_interrupted(store: ResultStore, run_id: str) -> None:
    """Say that this process's interrupted run is stored as failed. Silent when
    the run is another worker's, which the interruption leaves alone."""
    stopped = store.get_run(run_id)
    if stopped.status == "failed" and stopped.error == INTERRUPTED:
        typer.echo("", err=True)  # after the ^C or ^D the terminal echoed
        typer.echo(f"run {run_id} is stored as failed, interrupted", err=True)


def _submit_or_exit(store: ResultStore, spec: RunSpec, *, force: bool = False) -> str:
    """``store.submit_run``; exits 2, with nothing queued, when the pinned
    baseline no longer holds the bytes the spec pinned when it was loaded (it
    changed since, during the disclosure, say)."""
    try:
        return store.submit_run(spec, force=force)
    except CorpusChangedError as exc:
        typer.echo(f"error: {exc}; nothing was queued", err=True)
        raise typer.Exit(code=2) from exc


def _submit_target(
    spec: RunSpec,
    spec_path: Path,
    *,
    queue_only: bool,
    db: Path | None,
    yes: bool,
    allow_store: list[str] | None,
    retain: Retain,
) -> None:
    """Queue a target spec and run it here (RFC §6.4): the code notice, the
    disclosure, the import, the probe and the suites, as ``eval`` does, with the
    result and the report stored as a worker stores them. A Python target's is
    queued inline-only, so only this process runs it; an HTTP target's is queued
    as any spec is. Exits 2 for ``--queue-only`` with a Python target, or
    ``--allow-store`` with a connected one, or a pinned baseline that changed
    after the spec was loaded (nothing queued or stored), or when
    the target cannot be loaded or an acknowledgement is
    missing (the run is kept, failed, with why); 1 when the isolation probe, a
    build or the first question stopped it (kept the same way), or the run did
    not succeed, or it succeeded and a policy gate failed (after the report).
    ``--queue-only`` with an HTTP target queues it for a worker,
    and with ``--retain raw`` is refused (exit 2): a background worker writes
    minimal."""
    assert spec.target is not None
    python = spec.target.kind == "python"
    if queue_only and python:
        typer.echo(f"error: {spec_path}: {TARGET_SPEC_QUEUE_ONLY_REFUSAL}", err=True)
        raise typer.Exit(code=2)
    _refuse_allow_store_for_connected(spec, allow_store)
    _refuse_queued_raw(queue_only, retain)
    store = _store(db)
    if queue_only:
        for line in render_disclosure(describe_flows(spec, "submit")):
            typer.echo(line, err=True)
        typer.echo(
            "note: a worker runs this only if its operator lists the URL in "
            "RAG_CRUCIBLE_API_TARGET_URLS (and any ${NAME} the request reads in "
            "RAG_CRUCIBLE_API_TARGET_ENV), and, for a remote URL, it was started with --yes "
            "or RAG_CRUCIBLE_ASSUME_YES=1",
            err=True,
        )
        run_id = _submit_or_exit(store, spec)  # a target run is never a duplicate (RFC §7.6)
        typer.echo(run_id)
        typer.echo("queued; a `rag-crucible worker` must process this run")
        _say_policy_not_enforced(spec)
        return
    run_id = _submit_or_exit(store, spec)  # a target run is never a duplicate (RFC §7.6)
    typer.echo(run_id)
    typer.echo(
        "running evaluation inline (a Python target runs only in this process)…"
        if python
        else "running evaluation…"
    )
    acks = TargetAcknowledgements(
        outbound=_outbound_answered(yes, inline=True),
        allow_store=_store_names(allow_store),
        say=_say,
        command="submit",
    )
    try:
        with _run_signals():
            row = asyncio.run(
                _awake(
                    lambda: execute_or_wait_for_run(
                        store,
                        run_id,
                        assume_yes=yes or assume_yes_from_env(),
                        target_acks=acks,
                        spec_dir=spec_path.parent,
                        retain=retain.value,
                    )
                )
            )
    except TargetError as exc:  # not loaded or acknowledged (2); probe, build, first answer (1)
        typer.echo(f"error: {exc}", err=True)
        typer.echo(f"run {run_id} is stored as failed, with this reason", err=True)
        raise typer.Exit(code=2 if isinstance(exc, TargetLoadError) else 1) from exc
    except KeyboardInterrupt:  # Ctrl-C, SIGTERM or SIGHUP, or Ctrl-D at a question: exits 130
        _say_interrupted(store, run_id)
        raise
    _say_submitted(store, spec, row, _db_path(db), retain)


QUEUED_RAW_REFUSAL = (
    "--retain raw: a background worker writes the report minimal until the store records a "
    "run's policy; run it inline (without --queue-only)"
)


def _refuse_queued_raw(queue_only: bool, retain: Retain) -> None:
    """Exit 2, before anything is queued, for ``--queue-only --retain raw``."""
    if queue_only and retain is Retain.raw:
        typer.echo(f"error: {QUEUED_RAW_REFUSAL}", err=True)
        raise typer.Exit(code=2)


def _say_submitted_retention(
    spec: RunSpec, run_id: str, report_dir: Path, db_path: Path, retain: Retain
) -> None:
    """After ``report:``, the ``text:`` line for the policy the report records
    (``read_retention``), which a background worker that won the run decided,
    not the one asked for, and the result store, which keeps every record
    whole; then a ``note:`` for each of the report (when raw), the index and
    the store that a git checkout would commit. Exits 1 when ``--retain raw``
    was asked and the report was written minimal. Nothing when no report was
    written."""
    if not (report_dir / "summary.md").is_file():
        return
    store = _absolute(db_path)
    written = read_retention(report_dir)
    if written == "minimal":
        typer.echo(
            "text: the report leaves out answers, questions and claims (retain: minimal); "
            f"the result store at {store} keeps them in full, for the dashboard"
        )
    elif written == "raw":
        typer.echo(
            "text: the report keeps every answer, question and claim (retain: raw), as does "
            f"the result store at {store}"
        )
    else:
        typer.echo(
            "text: the report records no retention (written before result schema 19); its "
            "records hold their text"
        )
    if written == "raw":
        _note_exposure(report_dir, "holds every answer, question and claim (retain: raw)")
    _say_index_exposure(spec)
    _note_exposure(db_path, "is the result store, which holds every answer and question in full,")
    if retain is Retain.raw and written == "minimal":
        typer.echo(
            f"error: run {run_id} was claimed by a background worker, which wrote its report "
            "minimal; --retain raw applies only to a run this command executes",
            err=True,
        )
        raise typer.Exit(code=1)


@app.command()
def worker(
    db: DbOption = None,
    once: Annotated[
        bool, typer.Option("--once", help="Drain the queue and exit instead of polling")
    ] = False,
    yes: Annotated[
        bool,
        typer.Option(
            "--yes",
            help=(
                "Run claimed specs that send run content to a remote or unknown "
                "destination (or set RAG_CRUCIBLE_ASSUME_YES=1); without it such a "
                "run is marked failed with its disclosure and nothing is sent"
            ),
        ),
    ] = False,
) -> None:
    """Run the evaluation worker (claims queued runs and executes them).

    Before each run it prints what the run sends out of the process."""
    store = _store(db)
    typer.echo("worker started; polling for runs (ctrl-c to stop)" if not once else "draining…")
    with _run_signals():
        processed = asyncio.run(
            _awake(
                lambda: worker_loop(
                    store,
                    drain=once,
                    assume_yes=yes or assume_yes_from_env(),
                    disclose=lambda line: typer.echo(line, err=True),
                )
            )
        )
    if once:
        typer.echo(f"processed {processed} run(s)")


@app.command()
def runs(db: DbOption = None) -> None:
    """List recent runs. A Python target's run is marked inline: only the
    `submit` that queued it runs it, so one still pending was left by a
    submitter that stopped, and `rag-crucible cancel` cancels it."""
    for row in _store(db).list_runs(limit=20):
        typer.echo(f"{row.id}  {row.status:<9}  {row.name}  ({row.created_at}){_inline_mark(row)}")


def _inline_mark(row: RunRow) -> str:
    if not row.inline_only:
        return ""
    if row.status == "pending":
        return f"  inline; no worker will run it: rag-crucible cancel {row.id}"
    return "  inline"


@app.command()
def cancel(
    run_id: Annotated[str, typer.Argument(metavar="RUN_ID", help="The run to cancel")],
    db: DbOption = None,
) -> None:
    """Cancel a pending run, such as an inline one whose `submit` stopped
    before running it (the API's DELETE /runs/{id} does the same)."""
    store = _store(db)
    try:
        cancelled = store.cancel_run(run_id)
    except RunNotFoundError as exc:
        typer.echo(f"error: no run {run_id}", err=True)
        raise typer.Exit(code=2) from exc
    if not cancelled:
        status = store.get_run(run_id).status
        typer.echo(f"error: run {run_id} is {status}; only a pending run cancels", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"cancelled {run_id}")


SERVE_INSTALL_HINT = "pip install 'rag-crucible[serve]'"
# The serve extra's distributions, and starlette, which fastapi brings with it.
_SERVE_MODULES = frozenset({"fastapi", "starlette", "uvicorn"})


@app.command()
def serve(
    spec_path: Annotated[Path | None, typer.Option("--spec", help="Spec served by /query")] = None,
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8000,
    db: DbOption = None,
) -> None:
    """Start the API server (submit/poll/fetch runs + live /query), and the
    dashboard at / when this install carries its build.

    Needs the optional ``serve`` extra (fastapi, uvicorn)."""
    try:
        import uvicorn

        from rag_crucible.api.main import create_app, dashboard_index, serve_spec_path_for
    except ImportError as exc:
        if (exc.name or "").split(".")[0] not in _SERVE_MODULES:
            raise  # not a missing extra: a real import error, shown as one
        typer.echo(
            f"error: `rag-crucible serve` needs the serve extra, and {exc.name} is not "
            f"installed: {SERVE_INSTALL_HINT}",
            err=True,
        )
        raise typer.Exit(code=2) from exc

    # Open (and if needed upgrade) the store here first, so one this build
    # cannot open is reported the way every other command reports it, not as
    # a server traceback.
    _store(db)
    served = serve_spec_path_for(spec_path)
    _refuse_served_target(served)
    _disclose_serving(served)
    _announce_dashboard(dashboard_index(), host, port)
    uvicorn.run(create_app(db_path=db, serve_spec_path=spec_path), host=host, port=port)


def _announce_dashboard(index: Path | None, host: str, port: int) -> None:
    """Say where the dashboard is, or, when this install has no build of it, how
    to get one."""
    if index is None:
        typer.echo(
            "dashboard: not in this install; in a checkout, `make dashboard-build`, then "
            "start serve again with `uv run`, or build and install the wheel again; "
            "`docker compose up` serves it on :8080",
            err=True,
        )
        return
    shown = f"[{host}]" if ":" in host else host
    typer.echo(f"dashboard: http://{shown}:{port}/", err=True)


def _refuse_served_target(spec_path: Path) -> None:
    """Exit 2 when the spec /query would serve names a target. A spec that
    does not load is left to the disclosure, which says so, as before."""
    try:
        spec = load_spec(spec_path)
    except (SpecError, ValueError, OSError):
        return
    if spec.target is not None:
        typer.echo(f"error: {spec_path}: {_target_refusal(spec, 'serve')}", err=True)
        raise typer.Exit(code=2)


def _disclose_serving(spec_path: Path) -> None:
    """Print what /query sends out of the process for the spec it serves. It is
    not asked: the operator who starts the server chose that spec. Runs
    submitted to the API are disclosed, and refused or not, by the worker."""
    try:
        spec = load_spec(spec_path)
    except (SpecError, ValueError, OSError) as exc:
        typer.echo(
            f"outbound: not known; the /query spec {spec_path} did not load: {exc}", err=True
        )
        return
    typer.echo(f"/query serves {spec_path}", err=True)
    for line in render_disclosure(describe_flows(spec, "serve")):
        typer.echo(line, err=True)


def _interactive() -> bool:
    """Whether stdin and stdout are both a terminal. ``label`` writes nothing
    otherwise, so piped stdin cannot accept passages without anyone reading
    them. A program driving a pseudo-terminal (``expect``, ``script``) passes
    this check: it is not detected."""
    return sys.stdin.isatty() and sys.stdout.isatty()


_PASSAGE_CHARS = 1200


@app.command()
def label(
    docs: Annotated[
        Path, typer.Argument(help="Corpus directory to label: the spec's corpus.documents")
    ],
    out: Annotated[Path, typer.Option("--out", help="qa.jsonl to write the labels to")],
    n: Annotated[int, typer.Option("--n", min=1, help="Stop after this many labels")] = 20,
    seed: Annotated[int, typer.Option("--seed", help="Seeds the order passages appear in")] = 42,
    append: Annotated[
        bool, typer.Option("--append", help="Add to an existing qa.jsonl instead of refusing")
    ] = False,
) -> None:
    """Write retrieval labels by hand: it shows a passage, you write the question.

    The tool never drafts a question, and nothing is written unless stdin and
    stdout are both a terminal. A program driving a pseudo-terminal (expect,
    script) is not detected: its input is written like typed input. Each label
    is the question entered at the prompt, written with label_source
    "confirmed", gold_docs naming the passage's document, and the passage as
    its origin.
    """
    if out.suffix.lower() == ".txt":
        # load_qa reads a .txt file as plain questions, so the JSONL this writes
        # there would be refused at --append and by every run that reads it.
        typer.echo(
            f"error: label writes JSONL, and a .txt QA file is read as plain questions; "
            f"name --out .jsonl, not {out.name}",
            err=True,
        )
        raise typer.Exit(code=2)
    if not _interactive():
        typer.echo("error: label needs an interactive terminal; nothing written", err=True)
        raise typer.Exit(code=2)
    # The qids already in the file, and each question's text (see question_key)
    # with the qid that holds it: a row this tool did not write has its own qid.
    taken: set[str] = set()
    asked_before: dict[str, str] = {}
    if out.exists():
        if not append:
            typer.echo(f"error: {out} exists; pass --append to add to it", err=True)
            raise typer.Exit(code=2)
        if out.read_text(encoding="utf-8").strip():
            try:
                existing = load_qa(out)
            except QADatasetError as exc:
                typer.echo(f"error: {exc}", err=True)
                raise typer.Exit(code=2) from exc
            taken = {item.qid for item in existing}
            for item in existing:
                asked_before.setdefault(question_key(item.question), item.qid)
    try:
        passages = propose_passages(docs, seed)
    except LoaderError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if not passages:
        typer.echo(f"error: no passage to label under {docs}", err=True)
        raise typer.Exit(code=2)

    typer.echo(
        f"{len(passages)} passages under {docs}. For each, write a question it answers, in "
        "your own words, and optionally a short answer. Enter skips a passage; q stops. "
        f"Each label is added to {out} as soon as you write it."
    )
    written = 0
    try:
        for number, passage in enumerate(passages, start=1):
            if written >= n:
                break
            _show_passage(passage, number, len(passages), written, n)
            asked = _ask_label(passage, taken, asked_before, out)
            if asked == "quit":
                break
            if asked == "skip":
                continue
            _append_label(out, asked)
            taken.add(asked.qid)
            asked_before.setdefault(question_key(asked.question), asked.qid)
            written += 1
            typer.echo(f"added {asked.qid}")
    except typer.Abort:
        typer.echo("", err=True)
        typer.echo(
            f"input ended: {written} label(s) added to {out}; no partial label written", err=True
        )
        raise typer.Exit(code=1) from None

    if not written:
        typer.echo("no label written")
        return
    typer.echo(f"added {written} label(s) to {out}")
    typer.echo(
        f"To score them, point a spec's corpus.qa at {out} and its corpus.documents at {docs}, "
        "then re-run `rag-crucible ingest` (the QA file is part of the index identity) "
        "and `rag-crucible eval`."
    )


def _show_passage(passage: Chunk, number: int, total: int, written: int, n: int) -> None:
    typer.echo("")
    typer.echo(f"── passage {number} of {total} · {written} of {n} labelled ──")
    typer.echo(passage.source + (f" › {passage.section}" if passage.section else ""))
    typer.echo("")
    text = passage.text.strip()
    if len(text) > _PASSAGE_CHARS:
        text = f"{text[:_PASSAGE_CHARS].rstrip()} … ({len(text) - _PASSAGE_CHARS} more characters)"
    typer.echo(text)
    typer.echo("")


def _ask_label(
    passage: Chunk, taken: set[str], asked_before: dict[str, str], out: Path
) -> QAItem | Literal["skip", "quit"]:
    # The prompt's default is empty and never shown: pressing enter skips, so
    # no label can be written by accepting text the tool put there.
    while True:
        question = typer.prompt(
            "Question for this passage (enter = skip, q = quit)", default="", show_default=False
        ).strip()
        if not question:
            return "skip"
        if question.lower() == "q":
            return "quit"
        holder = asked_before.get(question_key(question))
        if holder is None and label_qid(question) in taken:
            holder = label_qid(question)
        if holder is not None:
            typer.echo(
                f"{out} already has this question ({holder}); "
                "write a different one, or press enter to skip"
            )
            continue
        answer = typer.prompt(
            "Short answer a correct reply would contain word for word (optional, enter = none)",
            default="",
            show_default=False,
        )
        return confirmed_label(passage, question, answer)


def _append_label(out: Path, item: QAItem) -> None:
    """Add one complete line, starting a new line if the file does not end in one."""
    out.parent.mkdir(parents=True, exist_ok=True)
    starts_mid_line = False
    if out.is_file() and out.stat().st_size:
        with out.open("rb") as fh:
            fh.seek(-1, 2)
            starts_mid_line = fh.read(1) != b"\n"
    with out.open("a", encoding="utf-8") as fh:
        fh.write(("\n" if starts_mid_line else "") + label_line(item) + "\n")


@app.command()
def init(
    directory: Annotated[
        Path | None,
        typer.Argument(
            metavar="DIR",
            help="Where to put the examples (default: rag-crucible-examples), or with "
            "--target the template (default: the current directory); created if missing",
        ),
    ] = None,
    target: Annotated[
        bool,
        typer.Option(
            "--target",
            help="Write DIR/crucible_target.py, the template your own RAG plugs into, and "
            "DIR/http_service.py, which serves it over HTTP, instead of copying the examples",
        ),
    ] = False,
) -> None:
    """Copy the example specs and the seeded dataset into DIR.

    With --target, write DIR/crucible_target.py instead: a build() that runs as
    shipped, with no dependencies, for you to replace with your own indexing
    code (docs/targets.md); and DIR/http_service.py beside it, which serves the
    same logic over HTTP, to try a connected target. Refuses to overwrite: if
    any of the files it would write already exists, or a file stands where it
    needs a folder, it writes nothing."""
    if target:
        _init_target(directory if directory is not None else Path("."))
        return
    directory = directory if directory is not None else Path("rag-crucible-examples")
    try:
        written = copy_examples(directory)
    except ExamplesError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except OSError as exc:
        typer.echo(
            f"error: could not copy the examples into {directory}: {exc}; anything copied "
            f"before the error is left in {directory}",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    typer.echo(f"copied the examples into {directory}:")
    for path in written:
        typer.echo(f"  {path}")
    spec = directory / "specs" / "smoke-fake.yaml"
    typer.echo("try the fake provider (no downloads, no keys):")
    typer.echo(f"  rag-crucible ingest {spec}")
    typer.echo(f"  rag-crucible eval {spec}")
    typer.echo(fake_note(list(STAND_INS.values())))  # smoke-fake.yaml's three
    typer.echo(f"demo.yaml and injection-families.yaml run local models: {install_hint('local')}")


_SAMPLE_DIR = "crucible-sample"


def _init_target(directory: Path) -> None:
    """Write the target template into ``directory`` and say how to run it."""
    try:
        written, service = write_template(directory)
    except ExamplesError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    except OSError as exc:
        typer.echo(
            f"error: could not write {directory / TARGET_TEMPLATE_NAME}: {exc}; anything written "
            f"before the error is left in {directory}",
            err=True,
        )
        raise typer.Exit(code=1) from exc
    here = directory.resolve() == Path.cwd().resolve()
    cd = "" if here else f"cd {shlex.quote(str(directory))} && "  # pasted into a shell
    ref = f"{TARGET_TEMPLATE_NAME}:build"
    sample = f"{_SAMPLE_DIR}/datasets/seeded"
    typer.echo(f"wrote {written}: your RAG as rag-crucible calls it")
    typer.echo(
        "  it runs as written (loudly not a real RAG); replace the body of build() with your "
        "own indexing code (docs/targets.md)"
    )
    typer.echo(
        f"wrote {service}: the same logic served over HTTP, to try a connected target "
        "(docs/targets.md#connected)"
    )
    typer.echo("scan your own documents with it:")
    typer.echo(f"  {cd}rag-crucible scan ./docs --questions questions.txt --target {ref}")
    typer.echo("or try it now on the bundled sample (no downloads, no keys):")
    typer.echo(
        f"  {cd}rag-crucible init {_SAMPLE_DIR} && rag-crucible scan {sample}/corpus "
        f"--questions {sample}/qa.jsonl --target {ref}"
    )


@app.command()
def version() -> None:
    """Print the rag-crucible version."""
    typer.echo(__version__)


if __name__ == "__main__":
    app()
