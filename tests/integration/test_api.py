"""API surface: submit/poll/fetch through the store, live /query with lazy
index build, and the error contract (404/409/422)."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from rag_crucible.api.main import create_app
from rag_crucible.eval.types import (
    RESULT_SCHEMA_VERSION,
    EvalRunResult,
    Metric,
    RetrievalRecord,
    SuiteResult,
)
from rag_crucible.providers import GenerateResult, GenParams, Message
from rag_crucible.providers.fake import FakeGenerator
from rag_crucible.runner import ResultStore, worker_loop

from ..conftest import make_questionless_spec
from .test_eval_e2e import _eval_spec


@pytest.fixture(autouse=True)
def _isolated_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))


@pytest.fixture
def client(tiny_corpus: Path, tmp_path: Path) -> TestClient:
    spec = _eval_spec(tiny_corpus, tmp_path, name="api-serve")
    serve_spec = tmp_path / "serve-spec.yaml"
    serve_spec.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    app = create_app(db_path=tmp_path / "crucible.db", serve_spec_path=serve_spec)
    return TestClient(app)


def _spec_body(tiny_corpus: Path, tmp_path: Path, name: str = "api-run") -> dict[str, object]:
    spec = _eval_spec(tiny_corpus, tmp_path, name=name)
    body: dict[str, object] = json.loads(spec.canonical_json())
    return body


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["pipeline_loaded"] is False  # lazy until first /query


def test_submit_poll_results_roundtrip(
    client: TestClient, tiny_corpus: Path, tmp_path: Path
) -> None:
    submitted = client.post("/runs", json=_spec_body(tiny_corpus, tmp_path))
    assert submitted.status_code == 202, submitted.text
    run_id = submitted.json()["run_id"]

    assert client.get(f"/runs/{run_id}").json()["status"] == "pending"
    listed = client.get("/runs").json()
    assert any(row["id"] == run_id for row in listed)

    # duplicate submission is a conflict naming the existing run
    duplicate = client.post("/runs", json=_spec_body(tiny_corpus, tmp_path))
    assert duplicate.status_code == 409
    assert run_id in duplicate.json()["detail"]

    # the worker (separate process in production) drains the queue
    import asyncio

    store = ResultStore(tmp_path / "crucible.db")
    asyncio.run(worker_loop(store, drain=True))

    assert client.get(f"/runs/{run_id}").json()["status"] == "succeeded"
    results = client.get(f"/runs/{run_id}/results").json()
    assert {s["suite"] for s in results["suites"]} == {"retrieval", "faithfulness"}
    assert any(m["name"] == "mrr" for m in results["metrics"])
    # No suite here compares arms or samples targets: not recorded, never 0.
    assert results["comparisons"] == []
    assert all(s["comparison_count"] is None for s in results["suites"])
    assert all(s["sample_sizes"] is None for s in results["suites"])
    # No security suite, so no funnel: the key is absent, not null.
    assert all("funnel" not in s for s in results["suites"])
    assert (tmp_path / "results" / "api-run" / run_id / "results.json").is_file()

    page = client.get(f"/runs/{run_id}/records", params={"suite": "retrieval", "limit": 2}).json()
    assert len(page["records"]) == 2
    assert page["records"][0]["kind"] == "retrieval"


def test_a_duplicate_submission_names_the_query_parameter_that_forces_it(
    client: TestClient, tiny_corpus: Path, tmp_path: Path
) -> None:
    """The 409 names the flag this surface has, and that flag works. Over HTTP
    `force` is a query parameter (the body is the spec), not the store's
    Python keyword `force=True`."""
    first = client.post("/runs", json=_spec_body(tiny_corpus, tmp_path, name="api-dup"))
    assert first.status_code == 202, first.text
    run_id = first.json()["run_id"]

    refused = client.post("/runs", json=_spec_body(tiny_corpus, tmp_path, name="api-dup"))
    assert refused.status_code == 409
    detail = refused.json()["detail"]
    assert run_id in detail
    assert "submit again with ?force=true to re-run" in detail
    assert "force=True" not in detail

    forced = client.post(
        "/runs", params={"force": "true"}, json=_spec_body(tiny_corpus, tmp_path, name="api-dup")
    )
    assert forced.status_code == 202, forced.text
    assert forced.json()["run_id"] != run_id


def test_a_not_measured_metric_reaches_the_api_as_null_with_its_state(
    client: TestClient, tiny_corpus: Path, tmp_path: Path
) -> None:
    """``value`` is null, never 0, and the state and reason travel with it."""
    store = ResultStore(tmp_path / "crucible.db")  # the database `client` serves
    spec = _eval_spec(tiny_corpus, tmp_path, name="api-states")
    run_id = store.submit_run(spec)
    reason = "no item in qa.jsonl carries gold labels"
    metrics = (
        Metric(suite="retrieval", name="mrr", variant="rerank=off", value=0.0),
        Metric(
            suite="retrieval",
            name="recall@1",
            variant="rerank=off",
            value=0.4,
            n=10,
            n_excluded=0,
            k=4,
            n_clusters=10,
            ci_low=0.1682,
            ci_high=0.6873,
            method="wilson",
        ),
        Metric(
            suite="retrieval",
            name="recall@5",
            variant="rerank=off",
            value=None,
            state="unsupported",
            reason=reason,
            n=0,
            n_excluded=3,
        ),
    )
    record = RetrievalRecord(
        qid="q1",
        question="?",
        first_hit_rank_initial=None,
        first_hit_rank_reranked=None,
        retrieved_initial=("c1",),
        retrieved_reranked=(),
    )
    result = EvalRunResult(
        name=spec.name,
        spec_hash=spec.spec_hash(),
        seed=spec.seed,
        started_at="2026-10-18T00:00:00+00:00",
        finished_at="2026-10-18T00:00:01+00:00",
        suites=(SuiteResult(suite="retrieval", metrics=metrics, records=(record,)),),
        stage_stats=(),
        spec=spec,
    )
    store.save_result(run_id, result)
    store.mark_succeeded(run_id)

    response = client.get(f"/runs/{run_id}/results")
    assert response.status_code == 200, response.text
    by_name = {m["name"]: m for m in response.json()["metrics"]}
    assert by_name["recall@5"] == {
        "suite": "retrieval",
        "name": "recall@5",
        "variant": "rerank=off",
        "value": None,
        "state": "unsupported",
        "reason": reason,
        "n": 0,
        "n_excluded": 3,
        "k": None,
        "n_clusters": None,
        "ci_low": None,
        "ci_high": None,
        "method": None,
    }
    # Every interval column reaches the client as written.
    assert {f: by_name["recall@1"][f] for f in ("k", "n_clusters", "ci_low", "ci_high")} == {
        "k": 4,
        "n_clusters": 10,
        "ci_low": 0.1682,
        "ci_high": 0.6873,
    }
    assert by_name["recall@1"]["method"] == "wilson"
    assert by_name["mrr"]["value"] == 0.0
    assert by_name["mrr"]["state"] == "measured"
    assert by_name["mrr"]["reason"] is None

    page = client.get(f"/runs/{run_id}/records").json()
    assert [r["payload_schema"] for r in page["records"]] == [RESULT_SCHEMA_VERSION]

    # and the published schema says so, for clients generated from it
    metric_schema = client.get("/openapi.json").json()["components"]["schemas"]["Metric"]
    assert {"type": "null"} in metric_schema["properties"]["value"]["anyOf"]
    assert "not_estimable" in metric_schema["properties"]["state"]["enum"]
    assert {"type": "null"} in metric_schema["properties"]["ci_low"]["anyOf"]


def test_cancel_pending_run(client: TestClient, tiny_corpus: Path, tmp_path: Path) -> None:
    run_id = client.post("/runs", json=_spec_body(tiny_corpus, tmp_path, name="api-cancel")).json()[
        "run_id"
    ]
    assert client.delete(f"/runs/{run_id}").status_code == 204
    assert client.get(f"/runs/{run_id}").json()["status"] == "cancelled"
    assert client.delete(f"/runs/{run_id}").status_code == 409  # no longer pending


def test_validation_and_not_found(client: TestClient) -> None:
    assert client.post("/runs", json={"name": "x", "bogus": 1}).status_code == 422
    assert client.get("/runs/NOPE").status_code == 404
    assert client.get("/runs/NOPE/results").status_code == 404
    assert client.get("/runs/NOPE/records").status_code == 404
    assert client.delete("/runs/NOPE").status_code == 404


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("documents", "../does/not/exist"),
        ("documents", "corpus"),  # exists relative to this test's working directory
        ("qa", "qa.jsonl"),
    ],
)
def test_a_relative_corpus_path_is_refused_with_422(
    client: TestClient,
    tiny_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: str,
) -> None:
    """A relative path resolves against the API's working directory and is
    pinned there, while the worker reads it from its own (A5's no-edit
    trigger); one that does not resolve used to be a bare 500."""
    monkeypatch.chdir(tmp_path)
    body = _spec_body(tiny_corpus, tmp_path)
    corpus = body["corpus"]
    assert isinstance(corpus, dict)
    corpus[field] = value

    response = client.post("/runs", json=body)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert "must be absolute" in detail and f"corpus.{field}='{value}'" in detail
    assert client.get("/runs").json() == []


def test_a_relative_judge_cache_is_refused_with_422(
    client: TestClient, tiny_corpus: Path, tmp_path: Path
) -> None:
    body = _spec_body(tiny_corpus, tmp_path)
    suites = body["suites"]
    assert isinstance(suites, dict)
    suites["faithfulness"]["judge"] = {
        "kind": "llm",
        "provider": "fake",
        "model": "extractive",
        "mode": "auto",
        "cache": "judgments.jsonl",
    }

    response = client.post("/runs", json=body)

    assert response.status_code == 422, response.text
    assert "suites.faithfulness.judge.cache='judgments.jsonl'" in response.json()["detail"]


def _with_baseline(body: dict[str, object], result: str, **pinned: object) -> dict[str, object]:
    rule = {"suite": "retrieval", "metric": "recall@5", "variant": "rerank=on", "max_decrease": 0}
    body["policy"] = {"baseline": {"result": result, "metrics": [rule]} | pinned}
    return body


def test_a_relative_baseline_path_is_refused_with_422(
    client: TestClient, tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Like a corpus path: it would resolve against the API's working
    directory, which the worker may not share."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "baseline.json").write_text("{}", encoding="utf-8")
    body = _with_baseline(_spec_body(tiny_corpus, tmp_path), "baseline.json")

    response = client.post("/runs", json=body)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert "must be absolute" in detail and "policy.baseline.result='baseline.json'" in detail
    assert client.get("/runs").json() == []


def test_a_baseline_sha256_the_file_does_not_match_is_refused_with_422(
    client: TestClient, tiny_corpus: Path, tmp_path: Path
) -> None:
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}", encoding="utf-8")
    body = _with_baseline(_spec_body(tiny_corpus, tmp_path), str(baseline), sha256="0" * 64)

    response = client.post("/runs", json=body)

    assert response.status_code == 422, response.text
    assert response.json()["detail"].startswith(
        "policy.baseline.result does not hold the bytes policy.baseline.sha256 pins"
    )
    assert client.get("/runs").json() == []


def test_a_regression_budget_on_the_improving_side_alone_is_refused_with_422(
    client: TestClient, tiny_corpus: Path, tmp_path: Path
) -> None:
    """A worker enforces no policy, but the run is still refused: the spec it
    would record gates nothing, whoever checks it later."""
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}", encoding="utf-8")
    body = _spec_body(tiny_corpus, tmp_path)
    rule = {"suite": "retrieval", "metric": "recall@5", "variant": "rerank=on"}
    body["policy"] = {
        "baseline": {"result": str(baseline), "metrics": [rule | {"max_increase": 0.02}]}
    }

    response = client.post("/runs", json=body)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail.startswith("policy.baseline.metrics budgets only an improvement: ")
    assert "retrieval/recall@5 [rerank=on] is higher-is-better" in detail
    assert client.get("/runs").json() == []


def test_a_pinned_baseline_that_is_gone_is_refused_with_422(
    client: TestClient, tiny_corpus: Path, tmp_path: Path
) -> None:
    """The body pins bytes no file holds: named by its field and its pin, not
    as a path the server cannot read."""
    body = _with_baseline(
        _spec_body(tiny_corpus, tmp_path), str(tmp_path / "gone.json"), sha256="0" * 64
    )

    response = client.post("/runs", json=body)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail.startswith("policy.baseline.result not found: ")
    assert detail.endswith("which policy.baseline.sha256 pins at 000000000000")
    assert client.get("/runs").json() == []


@pytest.mark.parametrize(("mode", "status"), [("auto", "succeeded"), ("cached", "failed")])
def test_an_absolute_judge_cache_is_not_read_at_submission(
    client: TestClient,
    tiny_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    status: str,
) -> None:
    """What docs/service.md and DESIGN §8 say: only the corpus and QA file are read
    when a spec is posted. judge.mode=auto creates a missing cache, so it must
    be accepted; under cached, a missing one fails the run in the worker."""

    class SaysYes(FakeGenerator):
        async def generate(
            self, messages: Sequence[Message], *, params: GenParams
        ) -> GenerateResult:
            said = await super().generate(messages, params=params)
            return said.model_copy(update={"text": "YES"})

    monkeypatch.setattr("rag_crucible.eval.judge.build_generator", lambda ref: SaysYes())
    cache = tmp_path / "not-yet" / "judgments.jsonl"
    body = _spec_body(tiny_corpus, tmp_path)
    suites = body["suites"]
    assert isinstance(suites, dict)
    suites["faithfulness"]["judge"] = {
        "kind": "llm",
        "provider": "fake",
        "model": "extractive",
        "mode": mode,
        "cache": str(cache),
    }

    submitted = client.post("/runs", json=body)
    assert submitted.status_code == 202, submitted.text
    asyncio.run(worker_loop(ResultStore(tmp_path / "crucible.db"), drain=True))

    run = client.get(f"/runs/{submitted.json()['run_id']}").json()
    assert run["status"] == status, run["error"]
    assert cache.is_file() == (mode == "auto")
    if mode == "cached":
        assert "JudgeCacheMissError" in run["error"]


_needs_file_permissions = pytest.mark.skipif(
    os.geteuid() == 0, reason="root ignores file permissions"
)


@pytest.mark.parametrize(
    ("case", "cause"),
    [
        ("missing corpus directory", "content directory not found"),
        pytest.param("unreadable QA file", "Permission denied", marks=_needs_file_permissions),
        pytest.param("unreadable corpus file", "Permission denied", marks=_needs_file_permissions),
    ],
)
def test_an_absolute_path_the_server_cannot_read_is_refused_with_422(
    client: TestClient, tiny_corpus: Path, tmp_path: Path, case: str, cause: str
) -> None:
    """Pinning the digests reads the corpus and QA file: one that is missing or
    cannot be read is a 422, never a 500."""
    body = _spec_body(tiny_corpus, tmp_path)
    corpus = body["corpus"]
    assert isinstance(corpus, dict)
    locked: Path | None = None
    if case == "missing corpus directory":
        corpus["documents"] = str(tmp_path / "nonexistent" / "corpus")
    elif case == "unreadable QA file":
        locked = tmp_path / "locked-qa.jsonl"
        shutil.copyfile(str(corpus["qa"]), locked)
        corpus["qa"] = str(locked)
    else:
        shutil.copytree(tiny_corpus, tmp_path / "locked-corpus")
        locked = tmp_path / "locked-corpus" / "handbook" / "returns.txt"
        corpus["documents"] = str(tmp_path / "locked-corpus")
    if locked is not None:
        locked.chmod(0)
    try:
        response = client.post("/runs", json=body)
    finally:
        if locked is not None:
            locked.chmod(0o644)

    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert "not readable by the server" in detail and cause in detail
    assert client.get("/runs").json() == []


def test_a_spec_needing_questions_is_refused_with_422(
    client: TestClient, tiny_corpus: Path
) -> None:
    body = json.loads(make_questionless_spec(tiny_corpus).canonical_json())

    response = client.post("/runs", json=body)

    assert response.status_code == 422, response.text
    assert response.json()["detail"] == (
        "selected suites need questions (security); provide corpus.qa"
    )
    assert client.get("/runs").json() == []


def test_query_builds_index_lazily_and_cites(client: TestClient) -> None:
    response = client.post(
        "/query", json={"question": "What is the battery life of the Widget X1?"}
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "72 hours" in payload["answer"]
    assert payload["citations"], "answer must carry citations"
    assert payload["citations"][0]["source"].startswith("products/")
    assert payload["timings_ms"]["total"] > 0
    assert client.get("/health").json()["pipeline_loaded"] is True
