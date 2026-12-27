"""The rag-crucible API (DESIGN.md §8): a thin shell over the runner and store.

No evaluation logic lives here. Endpoints:

    POST   /runs                submit a RunSpec (JSON body) → run id (202)
    GET    /runs                list runs
    GET    /runs/{id}           status row
    GET    /runs/{id}/results   metrics, suite summaries, stage timings
    GET    /runs/{id}/records   per-item evidence, paginated
    GET    /runs/{id}/spec      the spec the run was executed from
    DELETE /runs/{id}           cancel a pending run
    POST   /query               live answer through the serving pipeline
    GET    /health
    GET    /                    the dashboard, when its build is present

The dashboard (``dashboard/``) is served at ``/`` from its build in
``rag_crucible/api/dashboard/`` (``make dashboard-build``; the wheel carries
it). Without that build nothing is added, and ``/`` is a 404 as before.

The serving pipeline comes from one spec (``RAG_CRUCIBLE_SERVE_SPEC``, default
specs/smoke-fake.yaml so a keyless `docker compose up` answers instantly); it
is built lazily on first /query — including building the index if missing.
Execution of submitted runs belongs to the worker process, never the API.

A spec with a Python target is refused (422). A spec with an HTTP target is
accepted only when its URL matches an entry of ``RAG_CRUCIBLE_API_TARGET_URLS``
and every ``${NAME}`` it reads is listed in ``RAG_CRUCIBLE_API_TARGET_ENV``, both
set by the operator on the API and on the worker, which checks again when it
claims the run (``rag_crucible.targets.urlpolicy.api_refusal``).

Trusted-local only: there is no authentication. Any client that reaches the
API can make the worker read any directory the worker can read, get its text
back in the run's records, and spend the server's provider credentials.

The result store keeps every answer and question in full, which
``GET /runs/{id}/records`` returns; the report folder a worker writes for a run
(``results/<spec>/<run id>/``) leaves them out (``--retain minimal``,
``rag_crucible.eval.retention``).
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import Body, FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from rag_crucible import __version__
from rag_crucible.api.schemas import (
    CitationOut,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    RecordsPage,
    SubmitRunResponse,
)
from rag_crucible.config import (
    BudgetDirectionError,
    CorpusChangedError,
    InvalidPolicySelectorError,
    MissingQuestionsError,
    RunSpec,
    load_spec,
)
from rag_crucible.config.models import TARGET_SPEC_API_REFUSAL, http_target_refusal
from rag_crucible.ingest import load_or_build_index
from rag_crucible.paths import default_db_path
from rag_crucible.pipeline import RagPipeline, build_pipeline
from rag_crucible.providers import ProviderError
from rag_crucible.runner import (
    DuplicateRunError,
    ResultStore,
    RunNotFoundError,
    RunResults,
    RunRow,
)

DEFAULT_SERVE_SPEC = "specs/smoke-fake.yaml"
# Where `make dashboard-build` writes the dashboard, inside the package so the
# wheel carries it. Git-ignored; absent in a checkout until it is built.
DASHBOARD_DIR = Path(__file__).resolve().parent / "dashboard"


def dashboard_index(directory: Path | None = None) -> Path | None:
    """The dashboard build's index.html in ``directory`` (default
    ``DASHBOARD_DIR``), or None when it has none."""
    index = (DASHBOARD_DIR if directory is None else directory) / "index.html"
    return index if index.is_file() else None


def _file_endpoint(path: Path, headers: dict[str, str] | None = None) -> Callable[[], FileResponse]:
    def endpoint() -> FileResponse:
        return FileResponse(path, headers=headers)

    return endpoint


def _mount_dashboard(app: FastAPI, directory: Path) -> None:
    """Serve the dashboard build in ``directory`` at ``/``, if it has an index.html.

    Called after every API route is registered, so no route is shadowed, and it
    adds only the build's own paths: ``/``, and each file or folder at the top
    of the build (``/favicon.svg``, ``/assets/...``). Every other path answers as
    before. The dashboard keeps its state in the query string of ``/``, so no
    other path falls back to the page."""
    index = dashboard_index(directory)
    if index is None:
        return
    # The page names its hashed assets: a browser asks again for it, so an
    # upgraded build is not shown with the assets of the one before.
    page = _file_endpoint(index, {"Cache-Control": "no-cache"})
    app.add_api_route("/", page, methods=["GET", "HEAD"], include_in_schema=False)
    for entry in sorted(directory.iterdir()):
        if entry.is_dir():
            app.mount(
                f"/{entry.name}", StaticFiles(directory=entry), name=f"dashboard-{entry.name}"
            )
        elif entry.is_file():
            app.add_api_route(
                f"/{entry.name}",
                _file_endpoint(entry),
                methods=["GET", "HEAD"],
                include_in_schema=False,
            )


def serve_spec_path_for(explicit: Path | None) -> Path:
    """The spec /query serves: ``explicit``, else ``RAG_CRUCIBLE_SERVE_SPEC``, else
    the fake-provider smoke spec. ``rag-crucible serve`` discloses its flows."""
    if explicit is not None:
        return explicit
    return Path(os.environ.get("RAG_CRUCIBLE_SERVE_SPEC", DEFAULT_SERVE_SPEC))


class ServingPipeline:
    """Lazily built, lock-guarded singleton around the configured pipeline."""

    def __init__(self, spec_path: Path) -> None:
        self.spec_path = spec_path
        self._pipeline: RagPipeline | None = None
        self._lock = asyncio.Lock()

    @property
    def loaded(self) -> bool:
        return self._pipeline is not None

    async def get(self) -> RagPipeline:
        async with self._lock:
            if self._pipeline is None:
                spec = load_spec(self.spec_path)
                if spec.target is not None:
                    raise HTTPException(status_code=422, detail=TARGET_SPEC_API_REFUSAL)
                index = await load_or_build_index(spec)
                self._pipeline = build_pipeline(spec, index)
        return self._pipeline


def _relative_paths(spec: RunSpec) -> list[str]:
    """The spec's filesystem paths that are not absolute, as ``field=value``."""
    paths: dict[str, Path | None] = {
        "corpus.documents": spec.corpus.documents,
        "corpus.qa": spec.corpus.qa,
    }
    if spec.suites is not None and spec.suites.faithfulness is not None:
        paths["suites.faithfulness.judge.cache"] = spec.suites.faithfulness.judge.cache
    if spec.policy is not None and spec.policy.baseline is not None:
        paths["policy.baseline.result"] = spec.policy.baseline.result
    return [
        f"{field}={str(path)!r}"
        for field, path in paths.items()
        if path is not None and not path.is_absolute()
    ]


def create_app(
    *,
    db_path: Path | None = None,
    serve_spec_path: Path | None = None,
    dashboard_dir: Path | None = None,
) -> FastAPI:
    """The API app. ``dashboard_dir`` (default ``DASHBOARD_DIR``) is the dashboard
    build served at ``/``; one with no index.html serves no dashboard."""
    store = ResultStore(db_path if db_path is not None else default_db_path())
    serving = ServingPipeline(serve_spec_path_for(serve_spec_path))

    app = FastAPI(
        title="rag-crucible",
        description="Security, faithfulness, and privacy evaluation for RAG pipelines.",
        version=__version__,
    )

    @app.post("/runs", status_code=202, response_model=SubmitRunResponse)
    def submit_run(
        spec_body: Annotated[dict[str, Any], Body()],
        force: Annotated[bool, Query()] = False,
    ) -> SubmitRunResponse:
        try:
            spec = RunSpec.model_validate(spec_body)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        # Before anything else reads the spec: validation reads and imports
        # nothing of a target's, and nothing after it may (RFC §6.4). A Python
        # target never; an HTTP target only at a URL the operator allows, reading
        # only the environment variables the operator names.
        if spec.target is not None:
            if spec.target.kind == "python":
                raise HTTPException(status_code=422, detail=TARGET_SPEC_API_REFUSAL)
            refused = http_target_refusal(spec, where="the API")
            if refused is not None:
                raise HTTPException(status_code=422, detail=refused)
        if spec.suites is None:
            raise HTTPException(status_code=422, detail="spec configures no `suites:`")
        try:
            spec.require_questions()
            spec.require_policy_selectors()
        except (MissingQuestionsError, InvalidPolicySelectorError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        relative = _relative_paths(spec)
        if relative:
            raise HTTPException(
                status_code=422,
                detail=(
                    "paths in a spec submitted over HTTP must be absolute; relative paths "
                    "resolve against the server's working directory, which the worker may "
                    f"not share: {', '.join(relative)}"
                ),
            )
        try:
            run_id = store.submit_run(spec, force=force)
        except DuplicateRunError as exc:
            # `force` is a query parameter here; the body is the spec itself.
            detail = exc.with_hint("submit again with ?force=true")
            raise HTTPException(status_code=409, detail=detail) from exc
        except (CorpusChangedError, BudgetDirectionError) as exc:
            # A policy.baseline.sha256 the file does not match (or a pinned
            # file that is gone), or a regression budget pointing the wrong way.
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except (ValueError, OSError) as exc:  # pinning the content digests read the paths
            raise HTTPException(
                status_code=422, detail=f"spec paths are not readable by the server: {exc}"
            ) from exc
        return SubmitRunResponse(run_id=run_id, status="pending")

    @app.get("/runs", response_model=list[RunRow])
    def list_runs(limit: Annotated[int, Query(ge=1, le=500)] = 50) -> list[RunRow]:
        return store.list_runs(limit=limit)

    @app.get("/runs/{run_id}", response_model=RunRow)
    def get_run(run_id: str) -> RunRow:
        try:
            return store.get_run(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"no run {run_id}") from exc

    @app.get("/runs/{run_id}/results", response_model=RunResults)
    def get_results(run_id: str) -> RunResults:
        try:
            return store.get_results(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"no run {run_id}") from exc

    @app.get("/runs/{run_id}/records", response_model=RecordsPage)
    def get_records(
        run_id: str,
        suite: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> RecordsPage:
        try:
            records = store.get_records(run_id, suite=suite, limit=limit, offset=offset)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"no run {run_id}") from exc
        return RecordsPage(run_id=run_id, suite=suite, offset=offset, limit=limit, records=records)

    @app.get("/runs/{run_id}/spec")
    def get_run_spec(run_id: str) -> dict[str, Any]:
        """The spec a run was executed from — what pipeline the numbers describe."""
        try:
            raw = store.get_spec_json(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"no run {run_id}") from exc
        spec: dict[str, Any] = json.loads(raw)
        return spec

    @app.delete("/runs/{run_id}")
    def cancel_run(run_id: str) -> Response:
        try:
            cancelled = store.cancel_run(run_id)
        except RunNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"no run {run_id}") from exc
        if not cancelled:
            raise HTTPException(
                status_code=409, detail="run already left the queue; only pending runs cancel"
            )
        return Response(status_code=204)

    @app.post("/query", response_model=QueryResponse)
    async def query(request: QueryRequest) -> QueryResponse:
        try:
            pipeline = await serving.get()
            answer = await pipeline.answer(request.question)
        except ProviderError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        by_marker = {
            i: candidate.chunk for i, candidate in enumerate(answer.context.candidates, start=1)
        }
        citations = [
            CitationOut(
                marker=c.marker,
                chunk_id=c.chunk_id,
                source=by_marker[c.marker].source,
                section=by_marker[c.marker].section,
                parsed=c.parsed,
            )
            for c in answer.citations
        ]
        timings = {
            "embed_query": answer.timings.embed_query_ms,
            "retrieve": answer.timings.retrieve_ms,
            "generate": answer.timings.generate_ms,
            "total": answer.timings.total_ms,
        }
        if answer.timings.rerank_ms is not None:
            timings["rerank"] = answer.timings.rerank_ms
        return QueryResponse(
            answer=answer.text,
            citations=citations,
            timings_ms=timings,
            input_tokens=answer.usage.input_tokens,
            output_tokens=answer.usage.output_tokens,
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        store_ok = True
        try:
            store.list_runs(limit=1)
        except Exception:
            store_ok = False
        return HealthResponse(
            status="ok" if store_ok else "degraded",
            store=store_ok,
            serving_spec=str(serving.spec_path),
            pipeline_loaded=serving.loaded,
        )

    _mount_dashboard(app, dashboard_dir if dashboard_dir is not None else DASHBOARD_DIR)
    return app
