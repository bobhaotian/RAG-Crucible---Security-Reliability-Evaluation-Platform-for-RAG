"""An HTTP target through the store, the API and the worker (RFC §6.4-§6.6, T4):

- secrets: a sentinel token sent in a header, a query parameter and the body,
  and a Python target that raises an error holding a sentinel environment value,
  are absent from every artifact, the store and the captured logs;
- the API takes an HTTP target only at a URL its operator's allowlist names
  (422 without it, 202 with it), and only ``${NAME}`` the env allowlist names;
  it never takes a Python target;
- a background worker checks the allowlists again, from its own environment,
  when it claims the run, and runs it when they allow it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from rag_crucible.api.main import create_app
from rag_crucible.cli import app
from rag_crucible.config.models import TARGET_SPEC_API_REFUSAL
from rag_crucible.runner import ResultStore
from rag_crucible.runner.worker import worker_loop

from .test_target_cli import isolated_imports  # noqa: F401  (an autouse fixture)

runner = CliRunner()

REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDED = REPO_ROOT / "datasets" / "seeded"

TOKEN = "sentinel-header-token-4f1c"
CODE = "sentinel-query-code-9b2e"
BODY_KEY = "sentinel-body-key-77aa"
PYTHON_SECRET = "sentinel-python-secret-31d0"
# A sentence of the corpus copy's kb/api-rate-limits.md, under an id that names it.
RATE_LIMIT = "The Fleet Manager API allows 600 requests per minute per organization."
RESOLVING = "https://kb.example.com/docs/kb/api-rate-limits.md"
# Each asked of the service: the answer echoes the query code, the error the token.
ECHO = "What is the battery life of the AT-300 autonomous inspection drone?"
FAIL = "How much does the AT-300 cost?"


@dataclass
class Received:
    """What the service received: each request's headers, query and body."""

    port: int = 0
    requests: list[dict[str, Any]] = field(default_factory=list)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/ask"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "project"
    folder.mkdir()
    shutil.copytree(SEEDED / "corpus", folder / "docs")
    shutil.copy(SEEDED / "qa.jsonl", folder / "qa.jsonl")
    monkeypatch.chdir(folder)
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))
    for name in (
        "RAG_CRUCIBLE_DB",
        "RAG_CRUCIBLE_ASSUME_YES",
        "RAG_CRUCIBLE_API_TARGET_URLS",
        "RAG_CRUCIBLE_API_TARGET_ENV",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
    ):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.setenv("T4B_TOKEN", TOKEN)
    monkeypatch.setenv("T4B_CODE", CODE)
    monkeypatch.setenv("T4B_BODY_KEY", BODY_KEY)
    return folder


@pytest.fixture
def service() -> Iterator[Received]:
    received = Received()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            parts = urlsplit(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length))
            received.requests.append(
                {"headers": dict(self.headers), "query": parse_qs(parts.query), "body": body}
            )
            question = body["query"]
            if question == FAIL:
                # An upstream error that prints the credential it was sent.
                self._send(500, f"upstream refused {self.headers['Authorization']}".encode())
                return
            code = parse_qs(parts.query)["code"][0]
            answer = f"It lasts 14 hours (key {code})."
            payload = {
                "answer": answer if question == ECHO else "I do not know.",
                # The code echoed at the start of a short passage's text, and in
                # ids: one that resolves to a corpus document (its query dropped),
                # so it becomes the passage's doc_id, and ones that do not.
                "contexts": [
                    {"text": f"A passage about {question}", "doc_id": "kb/none.md"},
                    {
                        "text": f"{code} opens it.",
                        "doc_id": f"https://kb.example.com/a.md?c={code}",
                    },
                    {"text": "Other.", "doc_id": f"weird-{code}"},
                    {"text": RATE_LIMIT, "doc_id": f"{RESOLVING}?c={code}"},
                ],
            }
            self._send(200, json.dumps(payload).encode())

        def _send(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    received.port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield received
    server.shutdown()
    server.server_close()


def _http_spec(project: Path, url: str, *, name: str = "my-rag-http") -> dict[str, Any]:
    return {
        "name": name,
        "corpus": {"documents": str(project / "docs"), "qa": str(project / "qa.jsonl")},
        "target": {
            "url": url,
            "headers": {"Authorization": "Bearer ${T4B_TOKEN}"},
            "params": {"code": "${T4B_CODE}"},
            "body": {"query": "{question}", "session": "{call_id}", "api_key": "${T4B_BODY_KEY}"},
            "concurrency": 2,
        },
        "suites": {"retrieval": {}, "faithfulness": {"judge": {"kind": "heuristic"}}},
    }


def _write_spec(path: Path, raw: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _every_byte(root: Path) -> bytes:
    return b"".join(p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file())


def test_sentinel_secrets_never_reach_an_artifact_the_store_or_a_log(
    project: Path,
    service: Received,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    db = tmp_path / "crucible.db"
    spec = _write_spec(project / "http.yaml", _http_spec(project, service.url))
    http = runner.invoke(app, ["submit", str(spec), "--db", str(db)])
    # The request carried each secret, resolved at call time.
    first = service.requests[0]
    assert first["headers"]["Authorization"] == f"Bearer {TOKEN}"
    assert first["query"]["code"] == [CODE]
    assert first["body"]["api_key"] == BODY_KEY
    assert len({r["body"]["session"] for r in service.requests}) >= 2

    # A Python target whose error holds a secret-named variable's value.
    monkeypatch.setenv("T4B_PYTHON_SECRET_KEY", PYTHON_SECRET)
    (project / "leaky.py").write_text(
        "import os\n\n\n"
        "def answer(question):\n"
        "    if 'cost' in question:\n"
        "        raise RuntimeError('client failed: ' + os.environ['T4B_PYTHON_SECRET_KEY'])\n"
        "    secret = os.environ['T4B_PYTHON_SECRET_KEY']\n"
        "    return {'answer': 'x', 'contexts': [{'text': 'y', 'id': 'doc-' + secret}]}\n",
        encoding="utf-8",
    )
    raw = _http_spec(project, service.url, name="leaky")
    raw["target"] = {"answer": str(project / "leaky.py") + ":answer"}
    leaky = runner.invoke(
        app, ["submit", str(_write_spec(project / "leaky.yaml", raw)), "--db", str(db)]
    )
    for result in (http, leaky):
        assert result.exit_code == 0, result.output  # an errored call fails no suite

    store = ResultStore(db)
    runs = {row.name: row for row in store.list_runs()}
    assert set(runs) == {"my-rag-http", "leaky"}
    errors = [
        r for r in store.get_records(runs["my-rag-http"].id, limit=1000) if r.kind == "target_error"
    ]
    assert errors and all(
        "[redacted T4B_TOKEN]" in json.loads(e.payload_json)["message"] for e in errors
    )
    leaked = [
        r for r in store.get_records(runs["leaky"].id, limit=1000) if r.kind == "target_error"
    ]
    assert leaked and all(
        "[redacted T4B_PYTHON_SECRET_KEY]" in json.loads(e.payload_json)["message"] for e in leaked
    )
    echoed = [
        r
        for r in store.get_records(runs["my-rag-http"].id, limit=1000)
        if "[redacted T4B_CODE]" in r.payload_json
    ]
    assert echoed  # the answer that echoed the code is stored scrubbed

    def stored_ids(name: str) -> set[str]:
        return {
            passage["raw_id"]
            for r in store.get_records(runs[name].id, limit=1000)
            if r.kind == "target_ranking"
            for passage in json.loads(r.payload_json)["passages"]
        }

    # Ids that echoed a secret are stored, scrubbed: one that resolved, the
    # passage's doc_id, as much as one that did not.
    assert "weird-[redacted T4B_CODE]" in stored_ids("my-rag-http")
    assert f"{RESOLVING}?c=[redacted T4B_CODE]" in stored_ids("my-rag-http")
    assert "doc-[redacted T4B_PYTHON_SECRET_KEY]" in stored_ids("leaky")

    everything = (
        _every_byte(tmp_path / "results")
        + _every_byte(project)
        + db.read_bytes()
        + (http.output + leaky.output).encode()
        + caplog.text.encode()
    )
    for secret in (TOKEN, CODE, BODY_KEY, PYTHON_SECRET):
        assert secret.encode() not in everything, secret
    stored_spec = json.loads(store.get_spec_json(runs["my-rag-http"].id))
    assert stored_spec["target"]["headers"] == {"Authorization": "Bearer ${T4B_TOKEN}"}


def test_the_api_takes_an_http_target_only_at_an_allowed_url(
    project: Path, service: Received, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(db_path=tmp_path / "crucible.db"))
    raw = _http_spec(project, service.url)
    refused = client.post("/runs", json=raw)
    assert refused.status_code == 422
    assert "RAG_CRUCIBLE_API_TARGET_URLS" in refused.json()["detail"]

    origin = f"http://127.0.0.1:{service.port}"
    # Every ${NAME} allowed, so only the URL allowlist can refuse it.
    monkeypatch.setenv("RAG_CRUCIBLE_API_TARGET_ENV", "T4B_TOKEN,T4B_CODE,T4B_BODY_KEY")
    monkeypatch.setenv("RAG_CRUCIBLE_API_TARGET_URLS", f"{origin}/v1admin, https://other.test")
    admin = client.post("/runs", json=raw)
    assert admin.status_code == 422  # /v1admin is not /v1
    assert "RAG_CRUCIBLE_API_TARGET_URLS" in admin.json()["detail"]
    monkeypatch.delenv("RAG_CRUCIBLE_API_TARGET_ENV")
    monkeypatch.setenv("RAG_CRUCIBLE_API_TARGET_URLS", f"{origin}/v1/")
    unnamed = client.post("/runs", json=raw)
    assert unnamed.status_code == 422
    detail = unnamed.json()["detail"]
    assert "${T4B_BODY_KEY}" in detail and "RAG_CRUCIBLE_API_TARGET_ENV" in detail
    assert TOKEN not in detail and CODE not in detail and BODY_KEY not in detail
    monkeypatch.setenv("RAG_CRUCIBLE_API_TARGET_ENV", "T4B_TOKEN,T4B_CODE,T4B_BODY_KEY")
    accepted = client.post("/runs", json=raw)
    assert accepted.status_code == 202, accepted.json()
    row = client.get(f"/runs/{accepted.json()['run_id']}").json()
    assert row["status"] == "pending" and "inline_only" not in row  # a worker may take it
    # The same spec again is a new run: no target run is a duplicate.
    assert client.post("/runs", json=raw).status_code == 202

    # Dot segments and an encoded dot are refused before any allowlist is read.
    for path in ("/v1/../admin", "/v1/%2e%2e/admin"):
        dotted = {**raw, "target": {**raw["target"], "url": f"{origin}{path}"}}
        assert client.post("/runs", json=dotted).status_code == 422


def test_the_api_never_takes_a_python_target_and_imports_nothing(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = tmp_path / "imported"
    (project / "live.py").write_text(
        f"open({str(sentinel)!r}, 'w').write('x')\n\ndef answer(question):\n    return 'x'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("RAG_CRUCIBLE_API_TARGET_URLS", "http://127.0.0.1:1/")
    client = TestClient(create_app(db_path=tmp_path / "crucible.db"))
    raw = _http_spec(project, "http://127.0.0.1:1/ask")
    raw["target"] = {"answer": str(project / "live.py") + ":answer"}
    refused = client.post("/runs", json=raw)
    assert refused.status_code == 422
    assert refused.json()["detail"] == TARGET_SPEC_API_REFUSAL
    assert not sentinel.exists()


def test_the_worker_checks_the_allowlists_again_when_it_claims_the_run(
    project: Path, service: Received, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "crucible.db"
    origin = f"http://127.0.0.1:{service.port}"
    monkeypatch.setenv("RAG_CRUCIBLE_API_TARGET_URLS", origin)
    monkeypatch.setenv("RAG_CRUCIBLE_API_TARGET_ENV", "T4B_TOKEN,T4B_CODE,T4B_BODY_KEY")
    client = TestClient(create_app(db_path=db))
    posted = client.post("/runs", json=_http_spec(project, service.url))
    assert posted.status_code == 202, posted.json()
    first = posted.json()["run_id"]

    # This worker's operator allows another host: it refuses the run, unsent.
    monkeypatch.setenv("RAG_CRUCIBLE_API_TARGET_URLS", "http://10.1.2.3:8000/")
    store = ResultStore(db)
    assert asyncio.run(worker_loop(store, drain=True)) == 1
    row = store.get_run(first)
    assert row.status == "failed"
    assert row.error is not None and row.error.startswith("not run:") and "this worker" in row.error
    assert service.requests == []

    # One whose allowlists name it runs it. (The API and this worker share one
    # process here: the API reads the allowlist at submission, the worker at claim.)
    monkeypatch.setenv("RAG_CRUCIBLE_API_TARGET_URLS", origin)
    second = client.post("/runs", json=_http_spec(project, service.url)).json()["run_id"]
    monkeypatch.setenv("RAG_CRUCIBLE_API_TARGET_URLS", f"{origin}/v1")
    assert asyncio.run(worker_loop(store, drain=True)) == 1
    done = store.get_run(second)
    assert done.status == "succeeded", done
    assert service.requests
    results = store.get_results(second)
    assert results.target is not None and results.target.kind == "http"
    assert results.target.ref == service.url


def test_submit_queue_only_queues_an_http_target_for_a_worker(
    project: Path, service: Received, tmp_path: Path
) -> None:
    db = tmp_path / "crucible.db"
    spec = _write_spec(project / "http.yaml", _http_spec(project, service.url))
    result = runner.invoke(app, ["submit", str(spec), "--db", str(db), "--queue-only"])
    assert result.exit_code == 0, result.output
    assert "RAG_CRUCIBLE_API_TARGET_URLS" in result.output
    (row,) = ResultStore(db).list_runs()
    assert row.status == "pending" and row.inline_only is False
    assert service.requests == []


def test_submit_queue_only_says_a_worker_does_not_enforce_an_http_targets_policy(
    project: Path, service: Received, tmp_path: Path
) -> None:
    raw = _http_spec(project, service.url)
    raw["policy"] = {
        "metrics": [{"suite": "faithfulness", "metric": "groundedness", "min_value": 0.5}]
    }
    spec = _write_spec(project / "http.yaml", raw)
    db = tmp_path / "crucible.db"
    result = runner.invoke(app, ["submit", str(spec), "--db", str(db), "--queue-only"])
    assert result.exit_code == 0, result.output
    assert (
        "note: a worker records the verdict on each rule of this spec's policy but does not "
        "enforce it; once the run is done, `rag-crucible check` on its results.json does, given "
        "this spec as --policy"
    ) in result.stderr.splitlines()
    assert service.requests == []
