"""rag-crucible CLI: run the core spine end-to-end from a spec file.

    rag-crucible scan   ./docs --questions q.txt # no spec: one folder, one file of questions
    rag-crucible init   ex                       # copy the example specs + seeded dataset
    rag-crucible ingest specs/demo.yaml          # corpus → filters → chunks → index
    rag-crucible query  specs/demo.yaml "..."    # retrieve → rerank → generate
    rag-crucible submit specs/demo.yaml          # queue → evaluate → DB + portable report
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
ingest, query, serve and submit refuse a spec with a target (exit 2).
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Annotated, Literal, NoReturn

import typer
import yaml

from rag_crucible import __version__
from rag_crucible.config import MissingQuestionsError, RunSpec, SpecError, load_spec
from rag_crucible.config.models import TARGET_SPEC_SUBMIT_REFUSAL
from rag_crucible.dataflow import (
    ACKNOWLEDGE_HINT,
    TARGET_OWN_INDEX,
    Command,
    Flow,
    assume_yes_from_env,
    describe_flows,
    needs_acknowledgement,
    render_disclosure,
)
from rag_crucible.eval import JudgeCacheMissError, QADatasetError, run_eval
from rag_crucible.eval.report import (
    describe_suite,
    read_plots_note,
    short_samples,
    target_line,
    write_report,
)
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
from rag_crucible.index.factory import require_saved_collection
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
from rag_crucible.qa import QAItem, load_qa
from rag_crucible.runner import (
    DuplicateRunError,
    ResultStore,
    StoreSchemaError,
    execute_or_wait_for_run,
    new_run_id,
    worker_loop,
)
from rag_crucible.scaffold import ExamplesError, copy_examples
from rag_crucible.scan import ScanPreset, scan_spec
from rag_crucible.targets.errors import TargetLoadError
from rag_crucible.targets.lab import LabTarget
from rag_crucible.types import Chunk

app = typer.Typer(
    name="rag-crucible",
    help="Security, faithfulness, and privacy evaluation for RAG pipelines.",
    no_args_is_help=True,
    add_completion=False,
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
        return ResultStore(db if db is not None else default_db_path())
    except StoreSchemaError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


AllowStoreOption = Annotated[
    list[str] | None,
    typer.Option(
        "--allow-store",
        metavar="SDK[,SDK]",
        help=(
            "A spec with a target: acknowledge a vector-store SDK its code imports "
            "(pinecone, qdrant_client, chromadb, ...), whose build() must write only to a "
            "new in-memory or namespaced index; --yes does not answer this"
        ),
    ),
]


def _load_spec_or_exit(spec_path: Path, command: Command) -> RunSpec:
    """The spec at ``spec_path``; exit 2 when it does not load, or when it names
    a target and ``command`` does not run one (only eval does): nothing of the
    target's is read or imported to say so."""
    try:
        spec = load_spec(spec_path)
    except SpecError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if spec.target is not None and command != "eval":
        typer.echo(f"error: {spec_path}: {_target_refusal(command)}", err=True)
        raise typer.Exit(code=2)
    return spec


def _target_refusal(command: str) -> str:
    """Why ``command`` does not run a spec with a target."""
    if command == "submit":
        return TARGET_SPEC_SUBMIT_REFUSAL
    own = TARGET_OWN_INDEX.format(command=f"`rag-crucible {command}`")
    return f"{own}; run the spec with `rag-crucible eval`"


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


def _require_runnable_suites_or_exit(spec: RunSpec) -> None:
    if spec.suites is None:
        typer.echo(f"error: spec {spec.name!r} configures no `suites:`", err=True)
        raise typer.Exit(code=2)
    try:
        spec.require_questions()
    except MissingQuestionsError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc


def _load_index_or_exit(spec: RunSpec) -> tuple[VectorIndex, IndexMeta]:
    directory = index_dir_for(spec.name)
    try:
        index, meta = open_saved_index(directory)
    except (FileNotFoundError, ValueError, QdrantUnreachableError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    if meta.fingerprint != spec.ingest_fingerprint():
        typer.echo(
            f"error: index at {directory} was built from a different ingest "
            "configuration; re-run `rag-crucible ingest` for this spec",
            err=True,
        )
        raise typer.Exit(code=2)
    return index, meta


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


@app.command("eval")
def eval_command(
    spec_path: SpecPathArg,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Output directory (default: results/<spec name>)"),
    ] = None,
    yes: YesOption = False,
    allow_store: AllowStoreOption = None,
) -> None:
    """Run the spec's evaluation suites; write results.json, summary.md, plots.

    A spec with a target (your own RAG): prints the code notice and the
    disclosure, imports your code, checks what it imports, runs the isolation
    probe, and then the suites on your own system."""
    spec = _load_spec_or_exit(spec_path, "eval")
    _require_runnable_suites_or_exit(spec)
    if spec.target is not None:
        _eval_target(spec, spec_path, out, yes=yes, allow_store=_store_names(allow_store))
        return
    if allow_store:
        typer.echo(
            f"error: --allow-store acknowledges a vector-store SDK in a target's code, and "
            f"spec {spec.name!r} names no target",
            err=True,
        )
        raise typer.Exit(code=2)
    _disclose_or_exit(spec, "eval", yes=yes)
    index, _ = _load_index_or_exit(spec)
    try:
        ingestion = load_ingest_report(index_dir_for(spec.name))
    except FileNotFoundError as exc:
        typer.echo(f"error: {exc}; re-run `rag-crucible ingest` for this spec", err=True)
        raise typer.Exit(code=2) from exc
    out_dir = out if out is not None else Path("results") / spec.name

    result = _evaluate_or_exit(spec, index, ingestion)
    written = write_report(result, out_dir)
    _print_suites(result)
    typer.echo("wrote: " + ", ".join(str(p) for p in written))
    _say_why_no_plots(out_dir)


def _store_names(values: list[str] | None) -> frozenset[str]:
    """``--allow-store`` values: repeated, or comma-separated."""
    return frozenset(
        name.strip() for value in values or () for name in value.split(",") if name.strip()
    )


def _outbound_answered(yes: bool) -> Callable[[Sequence[Flow]], bool]:
    """B3's question for a target's flows: --yes, RAG_CRUCIBLE_ASSUME_YES=1, or a
    yes typed at a terminal."""

    def answered(flows: Sequence[Flow]) -> bool:
        if yes or assume_yes_from_env():
            return True
        if _can_confirm():
            return typer.confirm(
                "Send run content to the remote or unknown destinations above?",
                default=False,
                err=True,
            )
        return False

    return answered


def _eval_target(
    spec: RunSpec, spec_path: Path, out: Path | None, *, yes: bool, allow_store: frozenset[str]
) -> None:
    """Run a spec with a target: open it (``open_target``: the code notice, the
    disclosure, the import, the SDK scan and the store gate, the isolation probe,
    the clean build and the first question), then the suites. Exits 2 when the
    target cannot be loaded or an acknowledgement is missing, 1 when the probe,
    a build, the first question or a suite fails; nothing is written then."""
    out_dir = out if out is not None else Path("results") / spec.name
    acks = TargetAcknowledgements(
        outbound=_outbound_answered(yes),
        allow_store=allow_store,
        say=lambda line: typer.echo(line, err=True),
    )

    opened: list[LabTarget] = []

    def say_namespaces() -> None:
        # A run that stops writes nothing, so this line is the only record of
        # where build() may have written; open_target prints it for its own stops.
        line = namespaces_line(opened[0]) if opened else None
        if line is not None:
            typer.echo(line, err=True)

    async def run() -> EvalRunResult:
        lab = await open_target(spec, acks, spec_dir=spec_path.parent)
        opened.append(lab)
        try:
            return await run_eval(spec, target=lab, run_id=new_run_id())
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
    written = write_report(result, out_dir)
    _print_suites(result)
    typer.echo("wrote: " + ", ".join(str(p) for p in written))
    _say_why_no_plots(out_dir)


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
            typer.echo(f"{suite.suite}: FAILED ({suite.error})")
            continue
        typer.echo(f"{suite.suite}: {describe_suite(suite)}")
        # A request the run could not meet, so 56 is never read as 100.
        for line in short_samples(suite):
            typer.echo(f"{suite.suite}: {line}")
    if result.target is not None:
        typer.echo(target_line(result.target))


def _say_why_no_plots(report_dir: Path) -> None:
    """Print the report's own plots line, if it has one. The report says, not
    this process: a worker elsewhere, with or without matplotlib, may have
    written it."""
    note = read_plots_note(report_dir)
    if note is not None:
        typer.echo(f"plots: {note.replace('`', '')}")  # the summary's markdown, as plain text


_FAKE_PRESET_HINT = "or pass --preset fake, which runs with no model and no download"

# Heads the spec.yaml a scan writes beside its report.
_SCAN_SPEC_HEADER = """\
# The spec `rag-crucible scan` built and ran. `rag-crucible eval` on this file
# runs it again; run `rag-crucible ingest` on it first if its index is gone, or
# a later scan of this folder rebuilt it.
"""


@app.command()
def scan(
    docs: Annotated[
        Path,
        typer.Argument(
            help="Folder of documents to scan", exists=True, file_okay=False, dir_okay=True
        ),
    ],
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
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Report directory (default: <results dir>/scan-<folder name>)"),
    ] = None,
    preset: Annotated[
        ScanPreset,
        typer.Option(
            "--preset",
            help="Pipeline: local runs open models on CPU (the local extra); fake runs "
            "deterministic stand-ins with no model, whose numbers describe no real model",
        ),
    ] = ScanPreset.local,
    seed: Annotated[int, typer.Option("--seed", help="The run's seed")] = 42,
    yes: YesOption = False,
) -> None:
    """Scan a folder of documents with a file of questions: no spec to write.

    Builds the run in memory (rag_crucible/scan.py), indexes DOCS, runs every
    suite, and writes results.json, summary.md, the plots and the spec.yaml it
    ran to --out. A suite or metric the questions cannot support, such as
    retrieval with no labels, is reported with the reason, not left out.
    Before it opens or builds the index it prints its outbound disclosure, as
    submit does.
    """
    try:
        spec = scan_spec(docs, questions, preset, seed)
    except ValueError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    index_dir = index_dir_for(spec.name)
    out_dir = out if out is not None else results_dir() / spec.name
    _refuse_inside_docs(docs, questions, index_dir, out_dir)
    try:
        items = load_qa(questions)  # a malformed file fails before the index is built
    except QADatasetError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    labelled = sum(item.scores_retrieval for item in items)
    typer.echo(
        f"scan {spec.name}: {len(items)} question(s) from {questions}, {labelled} with a "
        f"retrieval label · preset {preset.value} · faithfulness judged by the heuristic "
        "judge (token containment, no model)"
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

    written = write_report(result, out_dir)
    spec_path = out_dir / "spec.yaml"
    spec_path.write_text(
        _SCAN_SPEC_HEADER + yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    _print_suites(result)
    typer.echo("wrote: " + ", ".join(str(p) for p in [*written, spec_path]))
    _say_why_no_plots(out_dir)
    typer.echo(f"to run it again: rag-crucible eval {spec_path}")


def _refuse_inside_docs(docs: Path, questions: Path, index_dir: Path, out_dir: Path) -> None:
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
        if path.resolve().is_relative_to(docs.resolve()):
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
) -> None:
    """Submit and complete an evaluation run; persist DB rows and reports.

    By default this command acts as an inline worker and returns only after the
    run reaches a terminal state. Use ``--queue-only`` when a long-running
    worker service should execute the job asynchronously: the worker that runs
    it applies its own outbound policy, with its own environment.
    """
    spec = _load_spec_or_exit(spec_path, "submit")
    _require_runnable_suites_or_exit(spec)
    if queue_only:
        flows = describe_flows(spec, "submit")
        for line in render_disclosure(flows):
            typer.echo(line, err=True)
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
        run_id = store.submit_run(spec, force=force)
    except DuplicateRunError as exc:
        existing = store.get_run(exc.existing_run_id)
        if queue_only or existing.status not in ("pending", "running"):
            typer.echo(f"error: {exc.with_hint('pass --force')}", err=True)
            raise typer.Exit(code=1) from exc
        # A matching active job may be left from an earlier queue-only
        # submission or already owned by a background worker. Attach to it so
        # the default command still fulfills its submit-and-complete contract.
        run_id = existing.id
        typer.echo(f"attaching to existing {existing.status} run")
    typer.echo(run_id)
    if queue_only:
        typer.echo("queued; a `rag-crucible worker` must process this run")
        return

    typer.echo("running evaluation…")
    # Acknowledged above. A background worker that claims the run first
    # applies its own policy instead.
    row = asyncio.run(execute_or_wait_for_run(store, run_id, assume_yes=True))
    report_dir = submitted_run_results_dir(spec.name, run_id)
    if report_dir.is_dir():
        typer.echo(f"report: {report_dir}")
        _say_why_no_plots(report_dir)
    if row.status != "succeeded":
        typer.echo(f"{row.status}: {row.error or 'run did not complete'}", err=True)
        raise typer.Exit(code=1)
    typer.echo("succeeded")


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
    processed = asyncio.run(
        worker_loop(
            store,
            drain=once,
            assume_yes=yes or assume_yes_from_env(),
            disclose=lambda line: typer.echo(line, err=True),
        )
    )
    if once:
        typer.echo(f"processed {processed} run(s)")


@app.command()
def runs(db: DbOption = None) -> None:
    """List recent runs."""
    for row in _store(db).list_runs(limit=20):
        typer.echo(f"{row.id}  {row.status:<9}  {row.name}  ({row.created_at})")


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
    """Start the API server (submit/poll/fetch runs + live /query).

    Needs the optional ``serve`` extra (fastapi, uvicorn)."""
    try:
        import uvicorn

        from rag_crucible.api.main import create_app, serve_spec_path_for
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
    uvicorn.run(create_app(db_path=db, serve_spec_path=spec_path), host=host, port=port)


def _refuse_served_target(spec_path: Path) -> None:
    """Exit 2 when the spec /query would serve names a target. A spec that
    does not load is left to the disclosure, which says so, as before."""
    try:
        spec = load_spec(spec_path)
    except (SpecError, ValueError, OSError):
        return
    if spec.target is not None:
        typer.echo(f"error: {spec_path}: {_target_refusal('serve')}", err=True)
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
        Path,
        typer.Argument(metavar="DIR", help="Where to put the examples (created if missing)"),
    ] = Path("rag-crucible-examples"),
) -> None:
    """Copy the example specs and the seeded dataset into DIR.

    Refuses to overwrite: if any of the files it would write already exists,
    or a file stands where it needs a folder, it writes nothing."""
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
    typer.echo(f"demo.yaml and injection-families.yaml run local models: {install_hint('local')}")


@app.command()
def version() -> None:
    """Print the rag-crucible version."""
    typer.echo(__version__)


if __name__ == "__main__":
    app()
