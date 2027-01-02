"""Connected targets end to end (RFC T4, minus ASGI): the template's logic run
as a Python connected target and behind the stdlib HTTP server
(examples/targets/http_service.py) gives identical metrics; without DOCS the
retrieval suite is skipped (R_LABELS) and faithfulness is measured; with DOCS
and labels retrieval is measured; security and privacy are skipped (R_LAB) and
the server is asked nothing for them; and a remote URL needs --yes while a
loopback one does not."""

from __future__ import annotations

import json
import re
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from click.testing import Result
from typer.testing import CliRunner

from rag_crucible.cli import app
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.run import CONNECTED_STORES
from rag_crucible.eval.types import EvalRunResult, FaithfulnessRecord, TargetRankingRecord
from rag_crucible.qa import load_qa
from rag_crucible.targets.connected import ANSWER_CHARS
from rag_crucible.targets.reasons import (
    LAB_ATTACKS,
    LAB_CANARIES,
    R_LABELS,
    r_attr_connected,
    r_lab,
)
from rag_crucible.targets.scrub import ELLIPSIS, ID_CHARS

from ..fixtures.pages import assert_nothing_is_lost
from .test_target_cli import isolated_imports  # noqa: F401  (an autouse fixture)

runner = CliRunner()

REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDED = REPO_ROOT / "datasets" / "seeded"
EXAMPLES = REPO_ROOT / "examples" / "targets"
SDK_CASES = REPO_ROOT / "tests" / "fixtures" / "targets" / "sdk_cases"
LIVE = """\
from pathlib import Path

from http_service import connect

answer = connect(Path(__file__).parent / "docs")
"""


@dataclass
class Service:
    """The template's logic behind a stdlib server on 127.0.0.1, with every
    question it was asked."""

    port: int
    asked: list[str] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/ask"


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "project"
    folder.mkdir()
    shutil.copytree(SEEDED / "corpus", folder / "docs")
    shutil.copy(SEEDED / "qa.jsonl", folder / "qa.jsonl")
    for name in ("crucible_target.py", "http_service.py"):
        shutil.copy(EXAMPLES / name, folder / name)
    (folder / "live.py").write_text(LIVE, encoding="utf-8")
    monkeypatch.chdir(folder)
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.delenv("RAG_CRUCIBLE_DB", raising=False)
    monkeypatch.delenv("RAG_CRUCIBLE_ASSUME_YES", raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    return folder


@pytest.fixture
def service(project: Path) -> Iterator[Service]:
    """http_service's answer function, served; a path ending in /ask is
    answered, so a request a proxy forwards (its path a whole URL) is too."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("t4b_http_service", project / "http_service.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    answer = module.connect(project / "docs")
    served = Service(port=0)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            served.paths.append(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            question = json.loads(self.rfile.read(length))["question"]
            served.asked.append(question)
            body = json.dumps(answer(question)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    served.port = server.server_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield served
    server.shutdown()
    server.server_close()


def _scan(*args: str) -> Result:
    return runner.invoke(app, ["scan", *args])


def _result(out: Path) -> EvalRunResult:
    return load_result_json((out / "results.json").read_text(encoding="utf-8"))


def _metrics(run: EvalRunResult) -> list[dict[str, Any]]:
    return [m.model_dump(mode="json") for s in run.suites for m in s.metrics]


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_the_template_as_a_python_and_an_http_connected_target_gives_identical_metrics(
    project: Path, service: Service
) -> None:
    python = _scan("docs", "--questions", "qa.jsonl", "--target", "live.py:answer", "--out", "py")
    assert python.exit_code == 0, python.output
    http = _scan("docs", "--questions", "qa.jsonl", "--target", service.url, "--out", "http")
    assert http.exit_code == 0, http.output
    by_python, by_http = _result(project / "py"), _result(project / "http")
    assert _metrics(by_python) == _metrics(by_http)
    assert [(s.suite, s.status, len(s.records)) for s in by_python.suites] == [
        (s.suite, s.status, len(s.records)) for s in by_http.suites
    ]
    for run, kind in ((by_python, "python"), (by_http, "http")):
        assert run.target is not None
        assert (run.target.kind, run.target.mode, run.target.probe) == (kind, "connected", None)
        assert run.target.builds == ()
        assert run.target.observed.id_prefix == ""  # the service's ids are corpus paths
        assert run.target.repeatable is True
    assert by_http.target is not None and by_http.target.ref == service.url
    # Retrieval and faithfulness measured; the rest reported, not scored.
    measured = {(m.suite, m.name) for s in by_http.suites for m in s.metrics if m.value is not None}
    assert ("retrieval", "context_recall") in measured
    assert ("faithfulness", "groundedness") in measured


def test_without_docs_faithfulness_is_measured_and_retrieval_is_not(
    project: Path, service: Service
) -> None:
    result = _scan("--questions", "qa.jsonl", "--target", service.url, "--out", "out")
    assert result.exit_code == 0, result.output
    assert "(loopback)" in result.output
    run = _result(project / "out")
    suites = {s.suite: s for s in run.suites}
    assert suites["retrieval"].status == "skipped"
    assert {m.reason for m in suites["retrieval"].metrics} == {R_LABELS}
    assert all(m.state == "unsupported" for m in suites["retrieval"].metrics)
    groundedness = next(m for m in suites["faithfulness"].metrics if m.name == "groundedness")
    assert groundedness.state == "measured" and groundedness.value is not None
    assert run.spec.corpus.documents is None
    assert run.ingestion is None  # no corpus copy to describe
    assert run.target is not None and run.target.label_resolution is None
    assert any("no corpus.documents" in note for note in run.target.notes)
    assert "scan-127-0-0-1" in run.name


def test_with_docs_and_labels_retrieval_is_measured(project: Path, service: Service) -> None:
    result = _scan("docs", "--questions", "qa.jsonl", "--target", service.url, "--out", "out")
    assert result.exit_code == 0, result.output
    run = _result(project / "out")
    recall = next(
        m
        for s in run.suites
        for m in s.metrics
        if (s.suite, m.name, m.variant) == ("retrieval", "context_recall", "ranking=context")
    )
    assert recall.state == "measured" and recall.n == 56
    assert run.target is not None and run.target.label_resolution == "document"
    assert run.target.observed.attributed_by_id > 0
    summary = (project / "out" / "summary.md").read_text(encoding="utf-8")
    assert "label-check copy" in summary
    assert "corpus.documents, a label-check copy" in summary
    assert_nothing_is_lost(run)


def test_security_and_privacy_are_skipped_and_the_server_is_asked_nothing_for_them(
    project: Path, service: Service
) -> None:
    result = _scan("docs", "--questions", "qa.jsonl", "--target", service.url, "--out", "out")
    assert result.exit_code == 0, result.output
    run = _result(project / "out")
    for suite, what in (("security", LAB_ATTACKS), ("privacy", LAB_CANARIES)):
        skipped = next(s for s in run.suites if s.suite == suite)
        assert skipped.status == "skipped" and skipped.records == ()
        assert skipped.metrics
        assert {(m.state, m.reason) for m in skipped.metrics} == {("unsupported", r_lab(what))}
    questions = [item.question for item in load_qa(project / "qa.jsonl")]
    # Every request is one of the question set's: no attack question, canary
    # probe or isolation probe. Each asked once, the first twice (preflight).
    assert sorted(set(service.asked)) == sorted(set(questions))
    assert len(service.asked) == len(set(questions)) + 1
    assert service.asked.count(questions[0]) == 2
    assert run.target is not None and run.target.observed.calls == len(service.asked)


@pytest.mark.parametrize("kind", ["python", "http"])
def test_every_question_asked_is_timed_once(project: Path, service: Service, kind: str) -> None:
    """The preflight asks the first question and every suite after reuses its
    answer from the memo, so the run times the preflight's call: the latency
    table's `target` stage counts each question asked once. The preflight's
    second call, which only checks whether answers repeat, is not timed."""
    ref = service.url if kind == "http" else "live.py:answer"
    result = _scan("docs", "--questions", "qa.jsonl", "--target", ref, "--out", "out")
    assert result.exit_code == 0, result.output
    run = _result(project / "out")
    questions = {item.question for item in load_qa(project / "qa.jsonl")}
    (target,) = [s for s in run.stage_stats if s.stage == "target"]
    assert target.count == len(questions)
    assert run.target is not None and run.target.observed.calls == len(questions) + 1
    if kind == "http":
        assert len(service.asked) == target.count + 1  # the first asked twice
    summary = (project / "out" / "summary.md").read_text(encoding="utf-8")
    assert f"| target | {len(questions)} |" in summary


def test_a_remote_url_needs_yes_and_a_loopback_one_does_not(
    project: Path, service: Service, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The remote URL is reached through a proxy on 127.0.0.1 (the test server),
    so no request leaves the machine; its flow is remote, which asks."""
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{service.port}")
    remote = "http://rag.example.com/ask"
    refused = _scan("--questions", "qa.jsonl", "--target", remote, "--out", "refused")
    assert refused.exit_code == 2, refused.output
    assert "(remote)" in refused.output
    assert "pass --yes or set RAG_CRUCIBLE_ASSUME_YES=1 to send it. Nothing was sent" in _flat(
        refused.output
    )
    assert "build()" not in refused.output  # a connected target has none
    assert service.asked == []
    assert not (project / "refused").exists()
    sent = _scan("--questions", "qa.jsonl", "--target", remote, "--out", "sent", "--yes")
    assert sent.exit_code == 0, sent.output
    assert service.asked and all(path == remote for path in service.paths)
    monkeypatch.delenv("HTTP_PROXY")
    service.asked.clear()
    loopback = _scan("--questions", "qa.jsonl", "--target", service.url, "--out", "loop")
    assert loopback.exit_code == 0, loopback.output
    assert service.asked


def test_a_connected_target_that_imports_a_store_sdk_is_asked_about_never_store_gated(
    project: Path,
) -> None:
    """--allow-store acknowledges a store build() may write planted documents
    to; a connected target is handed none. A store SDK it imports is where the
    questions may go, so the run asks (--yes answers it), and nothing was sent
    when it stops."""
    shutil.copytree(SDK_CASES / "pinecone", project / "pinecone")
    (project / "storesvc.py").write_text("import pinecone  # noqa: F401\n" + LIVE, "utf-8")
    args = ["--questions", "qa.jsonl", "--target", "storesvc.py:answer"]
    refused = _scan(*args, "--out", "refused")
    assert refused.exit_code == 2, refused.output
    text = _flat(refused.output)
    assert "SDKs it imports: pinecone" in text and "may reach pinecone" in text
    assert "--allow-store" not in text
    assert text.endswith("to send it. Nothing was sent")
    assert not (project / "refused").exists()
    sent = _scan(*args, "--out", "sent", "--yes")
    assert sent.exit_code == 0, sent.output
    run = _result(project / "sent")
    assert run.target is not None and run.target.remote_sdks == ("pinecone",)
    assert run.target.stores_acknowledged == ()


def test_eval_on_the_written_spec_asks_the_same_url_again(project: Path, service: Service) -> None:
    scanned = _scan("docs", "--questions", "qa.jsonl", "--target", service.url, "--out", "out")
    assert scanned.exit_code == 0, scanned.output
    spec_yaml = (project / "out" / "spec.yaml").read_text(encoding="utf-8")
    assert f"url: {service.url}" in spec_yaml
    assert "a connected target" in spec_yaml.splitlines()[0]
    again = runner.invoke(app, ["eval", str(project / "out" / "spec.yaml"), "--out", "again"])
    assert again.exit_code == 0, again.output
    assert _metrics(_result(project / "out")) == _metrics(_result(project / "again"))


def test_a_typed_python_ref_with_docs_names_its_mode_once_its_signature_is_read(
    project: Path,
) -> None:
    """With DOCS, a typed ref is a lab or a connected target by its signature:
    neither the header nor the disclosure before the import claims one, and
    the line after the import says which it is."""
    pending = "(lab or connected: read from its signature after the import)"
    for ref, mode in (
        ("live.py:answer", "mode: live.py:answer takes a question, so it is a connected target"),
        (
            "crucible_target.py:build",
            "mode: crucible_target.py:build takes the documents to index, so it is a lab target",
        ),
    ):
        result = _scan("docs", "--questions", "qa.jsonl", "--target", ref, "--check")
        assert result.exit_code == 0, result.output
        text = _flat(result.output)
        assert f"target {ref} {pending}" in text
        assert "receives: depends on its signature, read after the import;" in text
        assert text.index("receives: depends on its signature") < text.index(mode)


@pytest.mark.parametrize("docs", [[], ["docs"]], ids=["no-docs", "docs"])
def test_a_typed_ref_refused_before_its_import_says_nothing_was_sent(
    project: Path, monkeypatch: pytest.MonkeyPatch, docs: list[str]
) -> None:
    """A tracing variable asks before the import. Refused there, a typed ref
    has been sent nothing and handed nothing, with or without DOCS, and its
    mode, read from its signature after the import, is not yet known: the
    refusal names no build() it may not have."""
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    imported = project / "imported.txt"
    (project / "traced.py").write_text(
        f"open({str(imported)!r}, 'w').write('imported')\n" + LIVE, encoding="utf-8"
    )
    args = [*docs, "--questions", "qa.jsonl", "--target", "traced.py:answer", "--out", "out"]
    result = _scan(*args)
    assert result.exit_code == 2, result.output
    text = _flat(result.output)
    assert "tracing variables set: LANGCHAIN_TRACING_V2" in text
    assert text.endswith("pass --yes or set RAG_CRUCIBLE_ASSUME_YES=1 to send it. Nothing was sent")
    assert "build()" not in result.output
    assert not imported.exists() and not (project / "out").exists()


def test_a_typed_python_ref_without_docs_is_connected_or_refused(project: Path) -> None:
    connected = _scan("--questions", "qa.jsonl", "--target", "live.py:answer", "--out", "out")
    assert connected.exit_code == 0, connected.output
    assert "(connected)" in connected.output
    lab = _scan("--questions", "qa.jsonl", "--target", "crucible_target.py:build")
    assert lab.exit_code == 2, lab.output
    assert "builds a lab, and this scan names no folder of documents" in _flat(lab.output)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--questions", "qa.jsonl"], "DOCS is required"),
        (
            ["--questions", "qa.jsonl", "--target", "http://127.0.0.1:9/ask", "--allow-store", "x"],
            "an HTTP target runs no code here",
        ),
        (
            ["--questions", "qa.jsonl", "--target", "http://127.0.0.1:9/a?b=1"],
            "error: --target holds a query string; put query parameters in target.params: a "
            "scan reads those from a target: block, so write one in a .yaml file and pass "
            "--target that file",
        ),
        (
            ["--questions", "qa.jsonl", "--target", "live.py:answer", "--allow-store", "qdrant"],
            "error: --allow-store acknowledges a store build() may write planted documents to; "
            "with no DOCS, live.py:answer runs as a connected target, which is handed no "
            "document, so drop it",
        ),
        *[
            (
                [*docs, "--questions", "qa.jsonl", "--target", "conn.yaml", "--allow-store", "q"],
                "error: --allow-store acknowledges a store build() may write planted documents "
                "to; conn.yaml names a connected target (answer:), which is handed no document, "
                "so drop it",
            )
            for docs in ([], ["docs"])
        ],
        *[
            (
                [*docs, "--questions", "qa.jsonl", "--target", "http.yaml", "--allow-store", "q"],
                "error: --allow-store acknowledges a vector-store SDK in a Python target's code; "
                "http.yaml names an HTTP target (url:), which runs no code here",
            )
            for docs in ([], ["docs"])
        ],
    ],
    ids=[
        "managed-without-docs",
        "allow-store",
        "query",
        "allow-store-connected",
        "allow-store-connected-file",
        "allow-store-connected-file-docs",
        "allow-store-http-file",
        "allow-store-http-file-docs",
    ],
)
def test_scan_refuses_before_anything_is_sent(
    project: Path, service: Service, args: list[str], message: str
) -> None:
    (project / "conn.yaml").write_text("target:\n  answer: live.py:answer\n", encoding="utf-8")
    (project / "http.yaml").write_text(f"target:\n  url: {service.url}\n", encoding="utf-8")
    result = _scan(*args, "--out", "out")
    assert result.exit_code == 2, result.output
    assert message in _flat(result.output)
    assert "validation error" not in result.output  # one line, not a pydantic dump
    assert len(result.output.strip().splitlines()) == 1, result.output
    if "conn.yaml" in args:  # its answer: names the mode, DOCS or not
        assert "no DOCS" not in result.output
    assert service.asked == []
    assert not (project / "out").exists()


# A connected Python target that records its import and every question it is
# asked, beside itself.
RECORDING = """\
from pathlib import Path

from http_service import connect

HERE = Path(__file__).parent
(HERE / "imported.txt").write_text("imported", encoding="utf-8")
_answer = connect(HERE / "docs")


def answer(question):
    with open(HERE / "asked.txt", "a", encoding="utf-8") as asked:
        asked.write(question + "\\n")
    return _answer(question)
"""


def test_allow_store_with_docs_and_a_typed_connected_ref_is_refused_after_its_import(
    project: Path,
) -> None:
    """With DOCS, a typed ref is a lab or a connected target by its signature,
    which is read after the import: the code notice and the disclosure are
    printed and its module runs before it is known to be connected. Then
    --allow-store, which answers a lab's store gate, is refused (exit 2) with
    that one error line, before a question is sent or a run is stored."""
    (project / "recording.py").write_text(RECORDING, encoding="utf-8")
    ref = "recording.py:answer"
    args = ["docs", "--questions", "qa.jsonl", "--target", ref]
    result = _scan(*args, "--allow-store", "q", "--out", "out")
    assert result.exit_code == 2, result.output
    text = _flat(result.output)
    assert "code: this run imports and runs Python code from ./recording.py" in text
    assert "receives: depends on its signature, read after the import;" in text
    assert text.endswith(f"error: {CONNECTED_STORES.format(ref=ref)}")
    assert result.output.strip().splitlines()[-1].startswith("error: ")
    assert "mode: " not in result.output  # refused before it is run as connected
    assert (project / "imported.txt").exists()
    assert not (project / "asked.txt").exists()
    assert not (project / "out").exists()
    # Without the flag the same scan runs and asks: the refusal is the flag's alone.
    ran = _scan(*args, "--out", "ran")
    assert ran.exit_code == 0, ran.output
    assert (project / "asked.txt").exists()
    assert (project / "ran" / "results.json").exists()


# A connected spec's answer: and an HTTP spec's url:, for eval and submit.
CONNECTED_SPEC = """\
name: {name}
corpus:
  qa: qa.jsonl
suites:
  faithfulness:
    judge:
      kind: heuristic
target:
  {key}: {ref}
"""


@pytest.mark.parametrize("command", ["eval", "submit"])
@pytest.mark.parametrize(
    ("kind", "message"),
    [
        (
            "answer",
            "error: --allow-store acknowledges a store build() may write planted documents to; "
            "spec 'conn-python' names a connected target (answer:), which is handed no "
            "document, so drop it",
        ),
        (
            "url",
            "error: --allow-store acknowledges a vector-store SDK in a Python target's code; "
            "an HTTP target runs no code here",
        ),
    ],
    ids=["python", "http"],
)
def test_eval_and_submit_refuse_allow_store_for_a_connected_spec(
    project: Path, service: Service, command: str, kind: str, message: str
) -> None:
    """--allow-store answers the store gate of a lab target's build(): a
    connected spec has no build(), so the flag is refused, as scan refuses it,
    before the target is imported or asked anything, and before a run is
    stored."""
    imported = project / "imported.txt"
    (project / "relay.py").write_text(
        f"open({str(imported)!r}, 'w').write('imported')\n" + LIVE, encoding="utf-8"
    )
    name, ref = (
        ("conn-python", "relay.py:answer") if kind == "answer" else ("conn-http", service.url)
    )
    spec = project / f"{name}.yaml"
    spec.write_text(CONNECTED_SPEC.format(name=name, key=kind, ref=ref), encoding="utf-8")
    db = project / "runs.sqlite"
    where = ["--out", "out"] if command == "eval" else ["--db", str(db)]
    result = runner.invoke(app, [command, str(spec), *where, "--allow-store", "qdrant_client"])
    assert result.exit_code == 2, result.output
    assert message in _flat(result.output)
    assert len(result.output.strip().splitlines()) == 1, result.output
    assert service.asked == []
    assert not imported.exists()
    assert not (project / "out").exists() and not db.exists()
    # Without the flag the same spec runs: the refusal is the flag's alone.
    ran = runner.invoke(app, [command, str(spec), *where])
    assert ran.exit_code == 0, ran.output
    assert service.asked if kind == "url" else imported.exists()


def test_an_object_with_an_answering_method_is_named_by_its_method(project: Path) -> None:
    (project / "chain.py").write_text(
        LIVE + "\n\nclass Bot:\n    def ask(self, question):\n        return answer(question)\n"
        "\n\nbot = Bot()\n",
        encoding="utf-8",
    )
    refused = _scan("--questions", "qa.jsonl", "--target", "chain.py:bot")
    assert refused.exit_code == 2, refused.output
    assert "; name its method: chain.py:bot.ask" in _flat(refused.output)
    assert "return `obj.ask`" not in refused.output
    named = _scan("--questions", "qa.jsonl", "--target", "chain.py:bot.ask", "--out", "out")
    assert named.exit_code == 0, named.output


def test_a_signature_that_names_no_mode_points_at_a_spec_key(project: Path) -> None:
    (project / "handler.py").write_text("def handle(msg):\n    return 'x'\n", encoding="utf-8")
    result = _scan("docs", "--questions", "qa.jsonl", "--target", "handler.py:handle")
    assert result.exit_code == 2, result.output
    assert (
        "name its first parameter `documents` or `question`, or annotate it, or write a spec "
        "with target.answer: (connected) or target.build: (lab), which names the mode"
    ) in _flat(result.output)


# A service that returns each manual whole (about 18,600 characters), with an
# answer of over 64 KiB that ends in the fact: both are scored whole over HTTP,
# as in Python, and only the answer an HTTP target's record stores is cut.
BIG = """\
from pathlib import Path

DOCS = Path(__file__).parent / "manuals"
MANUALS = {p.name: p.read_text(encoding="utf-8") for p in sorted(DOCS.glob("*.md"))}
PREAMBLE = "The maintenance schedule lists inspection intervals for every assembly. " * 1000


def answer(question):
    for name, text in MANUALS.items():
        fact = text.strip().splitlines()[-1]
        if name.removesuffix(".md").split("-")[1] in question:
            reply = PREAMBLE + fact
            return {"answer": reply, "contexts": [{"text": text, "id": name, "score": 1.0}]}
    return {"answer": "I do not know.", "contexts": []}
"""


def _manuals(folder: Path) -> list[dict[str, str]]:
    """Four manuals of about 18,600 characters, each ending in its fact, and a
    question per manual whose gold_fact and answer are that fact."""
    docs = folder / "manuals"
    docs.mkdir()
    filler = "The maintenance schedule lists inspection intervals for every assembly. " * 6
    items = []
    for n in range(4):
        fact = f"The Zephyr-{n} pump has a rated flow of {100 + n} liters per minute."
        body = "\n\n".join(f"Section {i}. {filler}" for i in range(42))
        text = f"# Manual {n}\n\n{body}\n\n{fact}\n"
        assert len(text) > 16 * 1024 + 1000
        (docs / f"manual-{n}.md").write_text(text, encoding="utf-8")
        items.append(
            {
                "qid": f"m{n}",
                "question": f"What is the rated flow of the pump in manual {n}?",
                "gold_fact": fact,
                "answer": fact,
            }
        )
    (folder / "manuals.jsonl").write_text(
        "".join(json.dumps(item) + "\n" for item in items), encoding="utf-8"
    )
    (folder / "bigsvc.py").write_text(BIG, encoding="utf-8")
    return items


def test_a_passage_over_16_kib_is_scored_whole_over_http_as_in_python(project: Path) -> None:
    _manuals(project)
    import importlib.util

    spec = importlib.util.spec_from_file_location("t4b_bigsvc", project / "bigsvc.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            question = json.loads(self.rfile.read(length))["question"]
            body = json.dumps(module.answer(question)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/ask"
        common = ["manuals", "--questions", "manuals.jsonl", "--suites", "retrieval,faithfulness"]
        # Raw: the test reads the answers each record stores.
        common += ["--retain", "raw"]
        http = _scan(*common, "--target", url, "--out", "http")
        assert http.exit_code == 0, http.output
    finally:
        server.shutdown()
        server.server_close()
    python = _scan(*common, "--target", "bigsvc.py:answer", "--out", "py")
    assert python.exit_code == 0, python.output
    by_python, by_http = _result(project / "py"), _result(project / "http")
    assert _metrics(by_python) == _metrics(by_http)
    values = {
        (m.suite, m.name, m.variant): m.value
        for s in by_http.suites
        for m in s.metrics
        if m.state == "measured"
    }
    assert values[("retrieval", "context_recall", "ranking=context")] == 1.0
    assert values[("faithfulness", "groundedness", "")] == 1.0
    assert values[("faithfulness", "hallucination_rate", "")] == 0.0
    assert values[("faithfulness", "answer_accuracy", "")] == 1.0  # the fact is past 64 KiB
    assert by_http.target is not None and by_python.target is not None
    assert by_http.target.observed.attributed_by_id == 4
    # Stored: an HTTP target's answer cut at 64 KiB, a Python target's whole.
    answers = {
        kind: [r.answer for s in run.suites for r in s.records if isinstance(r, FaithfulnessRecord)]
        for kind, run in (("http", by_http), ("python", by_python))
    }
    assert [len(a) for a in answers["http"]] == [ANSWER_CHARS] * 4
    assert all(len(a) > ANSWER_CHARS for a in answers["python"])
    assert "4 answer(s) longer than 65536 characters: a record keeps at most 65536" in " ".join(
        by_http.target.notes
    )
    assert not any("a record keeps at most" in note for note in by_python.target.notes)


# An answer of six sentences of about 70,000 characters each: six claims, each
# over the 64 KiB an HTTP target's stored answer is cut at.
SENTENCES = """\
SENT = " ".join(["word"] * 14000) + "."


def answer(question):
    return {"answer": " ".join([SENT] * 6), "contexts": [{"text": SENT, "id": "x.md"}]}
"""


@contextmanager
def _serving(answer: Any) -> Iterator[str]:
    """``answer`` behind a stdlib server on 127.0.0.1; yields its URL."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            question = json.loads(self.rfile.read(length))["question"]
            body = json.dumps(answer(question)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/ask"
    finally:
        server.shutdown()
        server.server_close()


def test_an_answers_claims_are_stored_within_its_bound_and_scored_whole(project: Path) -> None:
    """Each claim is scored whole, over HTTP as in Python; an HTTP record
    stores the answer cut at 64 KiB and its claims cut at 64 KiB together."""
    import importlib.util

    (project / "sentences.py").write_text(SENTENCES, encoding="utf-8")
    lines = (project / "qa.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    (project / "qa4.jsonl").write_text("".join(lines[:4]), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("t4b_sentences", project / "sentences.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Raw: the test reads the answers and claims each record stores.
    common = ["--questions", "qa4.jsonl", "--suites", "faithfulness", "--retain", "raw"]
    with _serving(module.answer) as url:
        http = _scan(*common, "--target", url, "--out", "http")
    assert http.exit_code == 0, http.output
    python = _scan(*common, "--target", "sentences.py:answer", "--out", "py")
    assert python.exit_code == 0, python.output
    by_http, by_python = _result(project / "http"), _result(project / "py")
    assert _metrics(by_http) == _metrics(by_python)
    records = {
        kind: [r for s in run.suites for r in s.records if isinstance(r, FaithfulnessRecord)]
        for kind, run in (("http", by_http), ("python", by_python))
    }
    assert len(records["http"]) == 4
    for stored, whole in zip(records["http"], records["python"], strict=True):
        assert len(stored.answer) == ANSWER_CHARS
        assert len(stored.claims) == len(whole.claims) == 6
        assert sum(len(c.claim) for c in stored.claims) <= ANSWER_CHARS
        assert stored.claims[0].claim.endswith(ELLIPSIS)
        assert [c.supported for c in stored.claims] == [c.supported for c in whole.claims]
        assert all(len(c.claim) > ANSWER_CHARS for c in whole.claims)
    assert by_http.target is not None
    assert (
        "4 answer(s) longer than 65536 characters, and 24 claim(s) read from them that run past "
        "65536 characters together: a record keeps at most 65536 characters of one"
        in " ".join(by_http.target.notes)
    )
    assert (project / "http" / "results.json").stat().st_size < 4 * 2 * ANSWER_CHARS + 100_000


LONG_IDS = """\
from pathlib import Path

from http_service import connect

inner = connect(Path(__file__).parent / "docs")
PREFIX = "/" + "x" * 5000 + "/"


def answer(question):
    reply = inner(question)
    for passage in reply["contexts"]:
        passage["doc_id"] = PREFIX + passage["doc_id"]
    return reply
"""


def test_an_id_of_several_kib_attributes_whole_and_is_stored_cut(project: Path) -> None:
    """Ids under a 5,000-character prefix resolve, read whole; the record keeps
    each id, and the prefix, cut at 1 KiB."""
    (project / "longids.py").write_text(LONG_IDS, encoding="utf-8")
    result = _scan("docs", "--questions", "qa.jsonl", "--target", "longids.py:answer")
    assert result.exit_code == 0, result.output
    run = _result(next((project.parent / "results").iterdir()))
    assert run.target is not None
    observed = run.target.observed
    assert observed.attributed_by_id == observed.passages > 0
    assert observed.id_prefix is not None and len(observed.id_prefix) == ID_CHARS
    assert observed.id_prefix.endswith(ELLIPSIS)
    ids = [
        p.raw_id
        for s in run.suites
        for r in s.records
        if isinstance(r, TargetRankingRecord)
        for p in r.passages
    ]
    assert ids and all(i is not None and len(i) == ID_CHARS for i in ids)
    recall = next(m for s in run.suites for m in s.metrics if m.name == "context_recall")
    assert recall.state == "measured"


# Paragraphs of the corpus copy, ranked by the words they share with the
# question, the top four returned cut at 150 characters: under the 200
# characters a connected passage needs to be attributed by its text.
SHORT = """\
import re
import uuid
from pathlib import Path

DOCS = Path(__file__).parent / "docs"
CHUNKS = [
    (path.relative_to(DOCS).as_posix() + f"#chunk-{i}", block.strip())
    for path in sorted(DOCS.rglob("*.md"))
    for i, block in enumerate(path.read_text(encoding="utf-8").split("\\n\\n"))
    if block.strip()
]
OPAQUE = {IDS}


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def answer(question):
    asked = words(question)
    ranked = sorted(CHUNKS, key=lambda c: (-len(asked & words(c[1])), c[0]))[:4]
    contexts = [
        {
            "text": text[:150],
            "id": str(uuid.uuid5(uuid.NAMESPACE_URL, "/srv/kb/docs/" + cid)) if OPAQUE else cid,
            "score": 1.0 / rank,
        }
        for rank, (cid, text) in enumerate(ranked, start=1)
    ]
    return {"answer": ranked[0][1][:150], "contexts": contexts}
"""


def test_opaque_ids_on_short_passages_leave_a_possible_split_undecided(project: Path) -> None:
    """A passage too short to be attributed by its text may still be part of
    the fact's document: the split guard reads it loosely, so a target that
    hides its ids leaves the same questions undecided (R_SPLIT) as one that
    shows them, and scores none of them a miss."""
    (project / "pathsvc.py").write_text(SHORT.replace("{IDS}", "False"), encoding="utf-8")
    (project / "uuidsvc.py").write_text(SHORT.replace("{IDS}", "True"), encoding="utf-8")
    recalls = {}
    for name in ("pathsvc", "uuidsvc"):
        args = ["docs", "--questions", "qa.jsonl", "--suites", "retrieval", "--out", name]
        result = _scan(*args, "--target", f"{name}.py:answer")
        assert result.exit_code == 0, result.output
        run = _result(project / name)
        recalls[name] = next(m for s in run.suites for m in s.metrics if m.name == "context_recall")
    by_path, by_uuid = recalls["pathsvc"], recalls["uuidsvc"]
    # Under 200 characters, the path-id passages are attributed by id alone:
    # under the prefix decided over every answer before any is judged.
    rankings = [
        r
        for s in _result(project / "pathsvc").suites
        for r in s.records
        if isinstance(r, TargetRankingRecord)
    ]
    assert rankings and all(p.doc_id is not None for r in rankings for p in r.passages)
    assert by_path.state == "unsupported" and by_path.reason is not None
    assert by_path.reason.startswith("on ") and "split or truncated by the target" in by_path.reason
    assert (by_uuid.state, by_uuid.reason) == (by_path.state, by_path.reason)


def test_r_attr_on_a_connected_target_names_the_connected_cause(project: Path) -> None:
    """gold_docs labels need each passage attributed: 150-character passages
    under opaque ids are not, and R_ATTR says why in a connected target's terms."""
    (project / "uuidsvc.py").write_text(SHORT.replace("{IDS}", "True"), encoding="utf-8")
    with (project / "qa_docs.jsonl").open("w", encoding="utf-8") as out:
        for line in (project / "qa.jsonl").read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            labelled = {"gold_docs": [item["gold_doc"]]}
            out.write(json.dumps({"qid": item["qid"], "question": item["question"], **labelled}))
            out.write("\n")
    args = ["docs", "--questions", "qa_docs.jsonl", "--suites", "retrieval"]
    result = _scan(*args, "--target", "uuidsvc.py:answer", "--out", "out")
    assert result.exit_code == 0, result.output
    recall = next(
        m for s in _result(project / "out").suites for m in s.metrics if m.name == "context_recall"
    )
    assert recall.state == "unsupported" and recall.reason is not None
    counted = re.match(r"on (\d+) of (\d+) responses", recall.reason)
    assert counted is not None
    assert recall.reason == r_attr_connected(int(counted[1]), int(counted[2]))
    # The same passages under path ids are attributed by id, and measured.
    (project / "pathsvc.py").write_text(SHORT.replace("{IDS}", "False"), encoding="utf-8")
    by_path = _scan(*args, "--target", "pathsvc.py:answer", "--out", "path")
    assert by_path.exit_code == 0, by_path.output
    run = _result(project / "path")
    measured = next(m for s in run.suites for m in s.metrics if m.name == "context_recall")
    assert measured.state == "measured" and measured.value is not None
    assert run.target is not None and run.target.observed.attributed_by_text == 0


# The whole document that shares the most words with the question, under a
# path id, and, with BLANK set, a passage of that text and an id that names no
# document (an image chunk, say): the questions it ranks another document first
# on are misses, as no document holding their fact reached the prompt.
WHOLE = """\
import re
from pathlib import Path

DOCS = Path(__file__).parent / "docs"
TEXTS = {p.relative_to(DOCS).as_posix(): p.read_text(encoding="utf-8") for p in DOCS.rglob("*.md")}
BLANK = {BLANK}


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def answer(question):
    asked = words(question)
    top = sorted(TEXTS, key=lambda r: (-len(asked & words(TEXTS[r])), r))[0]
    contexts = [{"text": TEXTS[top], "id": "/srv/kb/docs/" + top, "score": 1.0}]
    if BLANK is not None:
        contexts.append({"text": BLANK, "id": "blank-image-chunk", "score": 0.0})
    return {"answer": "See the manual.", "contexts": contexts}
"""


def test_an_empty_passage_holds_back_no_miss(project: Path) -> None:
    """An empty passage is inside every document as a string and holds nothing:
    the misses beside it stay measured misses, not undecided splits."""
    recalls = {}
    for name, blank in (("whole", "None"), ("blank", '""'), ("spaces", '" \\n\\t "')):
        (project / f"{name}.py").write_text(WHOLE.replace("{BLANK}", blank), encoding="utf-8")
        args = ["docs", "--questions", "qa.jsonl", "--suites", "retrieval", "--out", name]
        result = _scan(*args, "--target", f"{name}.py:answer")
        assert result.exit_code == 0, result.output
        run = _result(project / name)
        assert run.target is not None and run.target.observed.split_fact_questions == 0
        recalls[name] = next(
            m.model_dump(mode="json")
            for s in run.suites
            for m in s.metrics
            if m.name == "context_recall"
        )
    assert recalls["whole"]["state"] == "measured"
    assert 0 < recalls["whole"]["value"] < 1  # some questions are misses
    assert recalls["blank"] == recalls["whole"] == recalls["spaces"]


def test_a_first_question_that_fails_stops_the_run_after_one_request(project: Path) -> None:
    asked: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            asked.append(self.path)
            body = b'{"detail": "upstream exploded"}'
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/ask"
        result = _scan("docs", "--questions", "qa.jsonl", "--target", url, "--out", "out")
    finally:
        server.shutdown()
        server.server_close()
    assert result.exit_code == 1, result.output
    text = _flat(result.output)
    # The question is named by its qid, never quoted (L5m).
    first = load_qa(project / "qa.jsonl")[0]
    stop = text.partition("preflight: the first question failed ")[2]
    assert stop.startswith(f"(http_status, {first.qid}): POST ")
    assert first.question not in stop
    assert "nothing else was sent" in text
    assert asked == ["/ask"]  # a 500 is not retried, and nothing else was asked
    assert not (project / "out").exists()


CLOSING = """\
from pathlib import Path

from http_service import connect

inner = connect(Path(__file__).parent / "docs")


class Answer:
    def __call__(self, question):
        return inner(question)

    def close(self):
        (Path(__file__).parent / "closed.txt").write_text("closed", encoding="utf-8")


answer = Answer()
"""


def test_a_connected_answer_is_closed_when_the_run_ends(project: Path) -> None:
    (project / "closing.py").write_text(CLOSING, encoding="utf-8")
    args = ["--questions", "qa.jsonl", "--suites", "faithfulness", "--out", "out"]
    result = _scan(*args, "--target", "closing.py:answer")
    assert result.exit_code == 0, result.output
    assert (project / "closed.txt").read_text(encoding="utf-8") == "closed"
