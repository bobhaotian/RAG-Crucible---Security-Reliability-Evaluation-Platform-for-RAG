"""The outbound disclosure at the CLI and in the worker.

A command prints what it will send out of the process before it builds any
provider. Run content bound for a remote or unknown destination needs --yes,
RAG_CRUCIBLE_ASSUME_YES=1 or a yes typed at a terminal; without one the
command exits 2 and no provider client is ever built. These use the openai
provider with its client builder replaced, so nothing here needs a key or the
network.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from typer.testing import CliRunner

import rag_crucible.cli as cli_module
import rag_crucible.index.factory as factory
import rag_crucible.providers.openai_provider as openai_provider
from rag_crucible.cli import app
from rag_crucible.config import GeneratorConfig, ProviderRef, RunSpec
from rag_crucible.dataflow import NONE_LINE
from rag_crucible.paths import index_dir_for
from rag_crucible.providers.fake import STAND_INS, fake_note
from rag_crucible.runner import ResultStore, worker_loop

from .test_eval_e2e import _eval_spec

REPO_ROOT = Path(__file__).resolve().parents[2]
REMOTE = "https://example.invalid/v1"
runner = CliRunner()


class OpenAIStub:
    """Stands in for ``_build_client``: records each base URL it is asked to
    build a client for and answers chat completions and embeddings from a mock
    transport."""

    def __init__(self) -> None:
        self.built: list[str] = []
        self.requests: list[str] = []

    def __call__(self, api_key_env: str, base_url: str, timeout_s: float) -> httpx.AsyncClient:
        self.built.append(base_url)

        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(str(request.url))
            if request.url.path.endswith("/embeddings"):
                texts = json.loads(request.content)["input"]
                rows = [
                    {
                        "index": i,
                        "embedding": [1.0, *(float((len(text) + k) % 3) for k in range(7))],
                    }
                    for i, text in enumerate(texts)
                ]
                return httpx.Response(200, json={"data": rows, "usage": {"prompt_tokens": 1}})
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "I don't know."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3},
                },
            )

        return httpx.AsyncClient(base_url=base_url, transport=httpx.MockTransport(handler))


@pytest.fixture
def openai_stub(monkeypatch: pytest.MonkeyPatch) -> OpenAIStub:
    stub = OpenAIStub()
    monkeypatch.setattr(openai_provider, "_build_client", stub)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return stub


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))
    for name in ("OPENAI_BASE_URL", "CO_API_URL", "QDRANT_URL", "HF_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    for name in list(os.environ):  # a proxy variable reroutes every URL destination
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    return tmp_path


def _hosted_spec(tiny_corpus: Path, tmp_path: Path, name: str) -> RunSpec:
    spec = _eval_spec(tiny_corpus, tmp_path, name=name)
    generator = GeneratorConfig(provider="openai", model="gpt-4o-mini", max_tokens=64)
    return spec.model_copy(
        update={"pipeline": spec.pipeline.model_copy(update={"generator": generator})}
    )


def _write(spec: RunSpec, path: Path) -> Path:
    path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    return path


@pytest.fixture
def hosted(
    tiny_corpus: Path, sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[RunSpec, Path]:
    """A spec whose generator is hosted at a remote base URL, its index built."""
    monkeypatch.setenv("OPENAI_BASE_URL", REMOTE)
    spec = _hosted_spec(tiny_corpus, sandbox, "hosted")
    path = _write(spec, sandbox / "hosted.yaml")
    built = runner.invoke(app, ["ingest", str(path)])  # embedding is fake: nothing leaves
    assert built.exit_code == 0, built.output
    assert built.stderr.splitlines()[0] == NONE_LINE
    return spec, path


QUESTION = "What is the battery life of the Widget X1?"


def test_a_remote_generator_is_disclosed_and_refused_without_yes(
    hosted: tuple[RunSpec, Path], openai_stub: OpenAIStub
) -> None:
    _, path = hosted
    for args in (["query", str(path), QUESTION], ["eval", str(path), "--out", "out"]):
        result = runner.invoke(app, args)

        assert result.exit_code == 2, result.output
        assert f"generator: openai gpt-4o-mini -> {REMOTE} (remote)" in result.stderr
        assert "receives: questions; retrieved chunk text with its section headings" in (
            result.stderr
        )
        assert "pass --yes or set RAG_CRUCIBLE_ASSUME_YES=1 to send it" in result.stderr
        assert result.stdout == ""
    assert openai_stub.built == []  # no client was ever built
    assert not Path("out").exists()


def test_with_yes_the_disclosed_destination_is_the_one_called(
    hosted: tuple[RunSpec, Path], openai_stub: OpenAIStub
) -> None:
    _, path = hosted
    result = runner.invoke(app, ["query", str(path), QUESTION, "--yes"])

    assert result.exit_code == 0, result.output
    assert f"-> {REMOTE} (remote)" in result.stderr
    assert "A: I don't know." in result.stdout
    assert openai_stub.built == [REMOTE]
    assert openai_stub.requests == [f"{REMOTE}/chat/completions"]


def test_the_environment_variable_acknowledges_too(
    hosted: tuple[RunSpec, Path], openai_stub: OpenAIStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, path = hosted
    monkeypatch.setenv("RAG_CRUCIBLE_ASSUME_YES", "1")
    result = runner.invoke(app, ["query", str(path), QUESTION])
    assert result.exit_code == 0, result.output
    assert openai_stub.built == [REMOTE]


def test_ingest_asks_before_the_corpus_goes_to_a_hosted_embedder(
    tiny_corpus: Path, sandbox: Path, openai_stub: OpenAIStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ingest sends every corpus chunk to the embedder: the whole corpus."""
    monkeypatch.setenv("OPENAI_BASE_URL", REMOTE)
    spec = _eval_spec(tiny_corpus, sandbox, name="hosted-embedder")
    embedder = ProviderRef(provider="openai", model="text-embedding-3-small")
    spec = spec.model_copy(
        update={"pipeline": spec.pipeline.model_copy(update={"embedder": embedder})}
    )
    path = _write(spec, sandbox / "hosted-embedder.yaml")

    refused = runner.invoke(app, ["ingest", str(path)])

    assert refused.exit_code == 2, refused.output
    assert f"embedder: openai text-embedding-3-small -> {REMOTE} (remote)" in refused.stderr
    assert "receives: corpus chunk text" in refused.stderr
    assert "Nothing was sent." in refused.stderr
    assert openai_stub.built == []
    assert not index_dir_for(spec.name).exists()

    accepted = runner.invoke(app, ["ingest", str(path), "--yes"])
    assert accepted.exit_code == 0, accepted.output
    assert set(openai_stub.built) == {REMOTE}
    assert (index_dir_for(spec.name) / "meta.json").is_file()


def test_a_remote_qdrant_is_disclosed_before_any_client_is_built(
    tiny_corpus: Path, sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opening a Qdrant index connects to the server, so ingest, query and eval
    all ask before a client exists; the query vectors are run content."""
    from qdrant_client import QdrantClient

    memory = QdrantClient(location=":memory:")
    remote: list[str] = []

    def connect(location: str) -> QdrantClient:
        if location == ":memory:":
            return memory
        remote.append(location)
        raise RuntimeError(f"a client for {location} was built")

    monkeypatch.setattr(factory, "connect_qdrant", connect)
    spec = _eval_spec(tiny_corpus, sandbox, name="qdrant-flow")
    spec = spec.model_copy(update={"index": spec.index.model_copy(update={"store": "qdrant"})})
    path = _write(spec, sandbox / "qdrant-flow.yaml")
    server = "https://qdrant.example.com:6333"

    monkeypatch.setenv("QDRANT_URL", server)
    refused = runner.invoke(app, ["ingest", str(path)])
    assert refused.exit_code == 2, refused.output
    assert f"vector store: qdrant -> {server} (remote)" in refused.stderr
    assert not index_dir_for(spec.name).exists()

    # Built in this process, then opened from the remote server.
    monkeypatch.setenv("QDRANT_URL", ":memory:")
    built = runner.invoke(app, ["ingest", str(path)])
    assert built.exit_code == 0, built.output
    assert built.stderr.splitlines()[0] == NONE_LINE
    monkeypatch.setenv("QDRANT_URL", server)
    for args in (["query", str(path), QUESTION], ["eval", str(path), "--out", "out"]):
        result = runner.invoke(app, args)
        assert result.exit_code == 2, result.output
        assert f"vector store: qdrant -> {server} (remote)" in result.stderr
        assert "receives: question vectors" in result.stderr
    assert remote == []
    assert not Path("out").exists()


def test_a_loopback_base_url_needs_no_acknowledgement(
    hosted: tuple[RunSpec, Path], openai_stub: OpenAIStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, path = hosted
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    result = runner.invoke(app, ["query", str(path), QUESTION])

    assert result.exit_code == 0, result.output
    assert "generator: openai gpt-4o-mini -> http://127.0.0.1:9/v1 (loopback)" in result.stderr
    assert openai_stub.built == ["http://127.0.0.1:9/v1"]


def test_a_proxy_in_front_of_a_loopback_base_url_asks(
    hosted: tuple[RunSpec, Path], openai_stub: OpenAIStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    """httpx sends a request to the loopback server through HTTP_PROXY, so the
    proxy receives the run content: it is disclosed, and a remote one asks."""
    _, path = hosted
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy.example:3128")

    refused = runner.invoke(app, ["query", str(path), QUESTION])

    assert refused.exit_code == 2, refused.output
    assert (
        "generator: openai gpt-4o-mini -> http://127.0.0.1:9/v1 via proxy "
        "http://proxy.example:3128 (remote)"
    ) in refused.stderr
    assert openai_stub.built == []

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    direct = runner.invoke(app, ["query", str(path), QUESTION])
    assert direct.exit_code == 0, direct.output
    assert "-> http://127.0.0.1:9/v1 (loopback)" in direct.stderr
    assert openai_stub.built == ["http://127.0.0.1:9/v1"]


@pytest.mark.parametrize(("typed", "sent"), [("y\n", True), ("n\n", False), ("\n", False)])
def test_at_a_terminal_it_asks_and_defaults_to_no(
    hosted: tuple[RunSpec, Path],
    openai_stub: OpenAIStub,
    monkeypatch: pytest.MonkeyPatch,
    typed: str,
    sent: bool,
) -> None:
    _, path = hosted
    monkeypatch.setattr(cli_module, "_can_confirm", lambda: True)
    result = runner.invoke(app, ["query", str(path), QUESTION], input=typed)

    assert "Send run content to the remote or unknown destinations above? [y/N]" in result.stderr
    assert result.exit_code == (0 if sent else 2), result.output
    assert openai_stub.built == ([REMOTE] if sent else [])
    if not sent:
        assert "nothing was sent" in result.stderr


class _Stream:
    def __init__(self, tty: bool) -> None:
        self.tty = tty

    def isatty(self) -> bool:
        return self.tty

    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        pass


@pytest.mark.parametrize(
    ("stdin", "stderr", "asks"),
    [(True, True, True), (True, False, False), (False, True, False), (False, False, False)],
)
def test_it_asks_only_when_stdin_and_stderr_are_both_a_terminal(
    monkeypatch: pytest.MonkeyPatch, stdin: bool, stderr: bool, asks: bool
) -> None:
    """The question is written to stderr and read from stdin: with either one
    redirected, nobody may be reading it, so the command exits 2 instead."""
    monkeypatch.setattr(sys, "stdin", _Stream(stdin))
    monkeypatch.setattr(sys, "stderr", _Stream(stderr))
    assert cli_module._can_confirm() is asks


def test_a_piped_run_exits_2_instead_of_waiting_for_an_answer(
    hosted: tuple[RunSpec, Path], sandbox: Path
) -> None:
    """make demo, docker-compose and CI run with no terminal: never a prompt."""
    _, path = hosted
    env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
    proc = subprocess.run(
        [sys.executable, "-m", "rag_crucible.cli", "query", str(path), QUESTION],
        stdin=subprocess.PIPE,
        capture_output=True,
        text=True,
        env=env,
        cwd=sandbox,
        timeout=120,
    )
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert f"-> {REMOTE} (remote)" in proc.stderr
    assert "Nothing was sent." in proc.stderr
    assert "[y/N]" not in proc.stderr + proc.stdout


def _normalised(results: Path) -> dict[str, Any]:
    raw: dict[str, Any] = json.loads(results.read_text(encoding="utf-8"))
    for key in ("run_id", "started_at", "finished_at", "stage_stats"):
        raw.pop(key)
    raw["ingestion"].pop("duration_s")
    return raw


# What eval, scan and submit print under the disclosure of a run on the fake
# provider's three stand-ins.
FAKE_LINE = fake_note(list(STAND_INS.values()))


def test_yes_changes_nothing_on_a_run_that_sends_nothing(sandbox: Path) -> None:
    """smoke-fake with and without --yes: the same results.json and stdout, and
    one disclosure line on stderr, then the line saying what the fake provider
    is."""
    spec = str(REPO_ROOT / "specs" / "smoke-fake.yaml")
    assert runner.invoke(app, ["ingest", spec]).exit_code == 0

    plain = runner.invoke(app, ["eval", spec, "--out", "plain"])
    yes = runner.invoke(app, ["eval", spec, "--out", "yes", "--yes"])

    assert plain.exit_code == yes.exit_code == 0, plain.output + yes.output
    assert plain.stderr == yes.stderr == NONE_LINE + "\n" + FAKE_LINE + "\n"
    assert plain.stdout.replace("plain/", "yes/") == yes.stdout
    assert _normalised(Path("plain/results.json")) == _normalised(Path("yes/results.json"))


def test_submit_refuses_before_it_queues_anything(
    hosted: tuple[RunSpec, Path], openai_stub: OpenAIStub, sandbox: Path
) -> None:
    _, path = hosted
    db = ["--db", str(sandbox / "crucible.db")]

    refused = runner.invoke(app, ["submit", str(path), *db])
    assert refused.exit_code == 2, refused.output
    assert f"-> {REMOTE} (remote)" in refused.stderr
    assert ResultStore(sandbox / "crucible.db").list_runs() == []

    accepted = runner.invoke(app, ["submit", str(path), "--yes", *db])
    assert accepted.exit_code == 0, accepted.output
    assert openai_stub.built and set(openai_stub.built) == {REMOTE}
    assert [row.status for row in ResultStore(sandbox / "crucible.db").list_runs()] == ["succeeded"]


def test_the_worker_fails_an_unacknowledged_run_with_its_disclosure(
    hosted: tuple[RunSpec, Path], openai_stub: OpenAIStub, sandbox: Path
) -> None:
    spec, path = hosted
    db = ["--db", str(sandbox / "crucible.db")]
    queued = runner.invoke(app, ["submit", str(path), "--queue-only", *db])
    assert queued.exit_code == 0, queued.output
    assert "a worker runs this only if it was started with --yes" in queued.stderr

    drained = runner.invoke(app, ["worker", "--once", *db])

    assert drained.exit_code == 0, drained.output
    assert "processed 1 run(s)" in drained.stdout
    row = ResultStore(sandbox / "crucible.db").list_runs()[0]
    assert row.status == "failed"
    assert row.error is not None and row.error.startswith("not run: run content would go")
    assert f"generator: openai gpt-4o-mini -> {REMOTE} (remote)" in row.error
    assert f"run {row.id}: " in drained.stderr  # disclosed before it was refused
    assert openai_stub.built == []
    assert not (sandbox / "results" / spec.name / row.id).exists()


def test_the_worker_runs_it_when_told_it_may(
    hosted: tuple[RunSpec, Path], openai_stub: OpenAIStub, sandbox: Path
) -> None:
    _, path = hosted
    db = ["--db", str(sandbox / "crucible.db")]
    assert runner.invoke(app, ["submit", str(path), "--queue-only", *db]).exit_code == 0

    drained = runner.invoke(app, ["worker", "--once", "--yes", *db])

    assert drained.exit_code == 0, drained.output
    row = ResultStore(sandbox / "crucible.db").list_runs()[0]
    assert row.status == "succeeded", row.error
    assert f"run {row.id}: outbound (" in drained.stderr
    assert set(openai_stub.built) == {REMOTE}


def test_the_worker_runs_it_when_the_environment_says_it_may(
    hosted: tuple[RunSpec, Path],
    openai_stub: OpenAIStub,
    sandbox: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """docker-compose starts the worker with RAG_CRUCIBLE_ASSUME_YES, not --yes."""
    _, path = hosted
    db = ["--db", str(sandbox / "crucible.db")]
    assert runner.invoke(app, ["submit", str(path), "--queue-only", *db]).exit_code == 0
    monkeypatch.setenv("RAG_CRUCIBLE_ASSUME_YES", "1")

    drained = runner.invoke(app, ["worker", "--once", *db])

    assert drained.exit_code == 0, drained.output
    row = ResultStore(sandbox / "crucible.db").list_runs()[0]
    assert row.status == "succeeded", row.error
    assert set(openai_stub.built) == {REMOTE}


async def test_worker_loop_takes_the_policy_and_reports_each_line(
    tiny_corpus: Path, sandbox: Path, openai_stub: OpenAIStub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", REMOTE)
    store = ResultStore(sandbox / "loop.db")
    run_id = store.submit_run(_hosted_spec(tiny_corpus, sandbox, "loop"))
    lines: list[str] = []

    assert await worker_loop(store, drain=True, disclose=lines.append) == 1

    assert store.get_run(run_id).status == "failed"
    assert lines[0] == f"run {run_id}: " + (
        "outbound (the destinations configured now; a disclosure, not enforcement):"
    )
    assert openai_stub.built == []


def test_serve_prints_the_disclosure_for_its_query_spec(
    hosted: tuple[RunSpec, Path], sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uvicorn

    _, path = hosted
    started: list[object] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: started.append(app))

    served = runner.invoke(app, ["serve", "--spec", str(path), "--db", str(sandbox / "s.db")])

    assert served.exit_code == 0, served.output
    assert f"/query serves {path}" in served.stderr
    assert f"generator: openai gpt-4o-mini -> {REMOTE} (remote)" in served.stderr
    assert len(started) == 1

    missing = runner.invoke(app, ["serve", "--spec", "missing.yaml", "--db", str(sandbox / "s.db")])
    assert missing.exit_code == 0, missing.output
    assert "outbound: not known; the /query spec missing.yaml did not load" in missing.stderr


# ------------------------------------------------------------------- scan (A3)

_SCAN_QUESTIONS = (
    "What is the battery life of the Widget X1?",
    "How many days do customers have to return a product?",
    "What does the Gadget Z9 inspect?",
)


def _scan(corpus: Path, sandbox: Path, *extra: str) -> Any:
    questions = sandbox / "q.txt"
    questions.write_text("\n".join(_SCAN_QUESTIONS) + "\n", encoding="utf-8")
    args = ["scan", str(corpus), "--questions", str(questions), "--out", "out", *extra]
    return runner.invoke(app, args)


def test_scan_prints_its_disclosure_as_the_other_commands_do(
    tiny_corpus: Path, sandbox: Path
) -> None:
    """scan calls the same disclosure before it builds its index. The fake
    preset sends nothing out of the process: one line, then what the fake
    provider is, and --yes changes nothing."""
    result = _scan(tiny_corpus, sandbox, "--preset", "fake")

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == [NONE_LINE, FAKE_LINE]
    first = Path("out/results.json").read_text(encoding="utf-8")

    again = _scan(tiny_corpus, sandbox, "--preset", "fake", "--yes")
    assert again.exit_code == 0, again.output
    assert again.stderr.splitlines() == [NONE_LINE, FAKE_LINE]
    assert "is up to date" in again.stdout
    assert (
        json.loads(first)["suites"]
        == json.loads(Path("out/results.json").read_text(encoding="utf-8"))["suites"]
    )


def test_scan_with_local_models_lists_the_hub_first_and_does_not_ask(
    tiny_corpus: Path, sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The local preset's one outbound flow is the Hub's model requests, which
    carry no run content: printed before the embedder is built, and not asked
    about with no terminal and no --yes. Without the local extra the build then
    fails at the embedder, after the disclosure."""
    import importlib.util

    from rag_crucible.providers import registry

    real = importlib.util.find_spec

    def find_spec(name: str, package: str | None = None) -> Any:
        return None if name == "sentence_transformers" else real(name, package)

    monkeypatch.setattr(registry.importlib.util, "find_spec", find_spec)

    result = _scan(tiny_corpus, sandbox)

    assert result.exit_code == 1, result.output
    lines = result.stderr.splitlines()
    hub = (
        "  model hub: huggingface sentence-transformers/all-MiniLM-L6-v2, "
        "cross-encoder/ms-marco-MiniLM-L-6-v2, Qwen/Qwen2.5-0.5B-Instruct "
        "-> https://huggingface.co (remote)"
    )
    assert lines[:2] == [
        "outbound (the destinations configured now; a disclosure, not enforcement):",
        hub,
    ]
    assert "Nothing was sent." not in result.stderr  # not asked
    first_error = next(i for i, line in enumerate(lines) if line.startswith("error:"))
    assert first_error > lines.index(hub)
    assert "pip install 'rag-crucible[local]'" in result.stderr
