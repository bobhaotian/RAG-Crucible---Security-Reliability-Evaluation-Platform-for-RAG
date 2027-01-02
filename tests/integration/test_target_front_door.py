"""The front door to your own RAG (RFC T3): `rag-crucible init --target` writes
the template, `scan --target` runs it with no spec to write (and `--check`
stops after the first answer, writing nothing), and the `spec.yaml` it writes
makes `eval` repeat the run; `submit` runs a target spec inline and stores it,
no background worker claims one, `runs` marks one left pending and `cancel`
cancels it."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import signal
import time
from pathlib import Path
from typing import Any

import pytest
import typer
import yaml
from click.testing import Result
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import rag_crucible.cli as cli_module
from rag_crucible.api.main import create_app
from rag_crucible.cli import app
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.types import EvalRunResult
from rag_crucible.qa import load_qa
from rag_crucible.runner import ResultStore
from rag_crucible.runner.worker import INTERRUPTED, execute_or_wait_for_run
from rag_crucible.scaffold import HTTP_SERVICE_SOURCE, TARGET_TEMPLATE_SOURCE

from ..conftest import before_in_short
from .test_target_cli import isolated_imports  # noqa: F401  (an autouse fixture)

runner = CliRunner()

REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDED = REPO_ROOT / "datasets" / "seeded"
TEMPLATE = REPO_ROOT / TARGET_TEMPLATE_SOURCE
SERVICE = REPO_ROOT / HTTP_SERVICE_SOURCE


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project folder holding a copy of the seeded corpus, run from."""
    work = tmp_path / "project"
    work.mkdir()
    shutil.copytree(SEEDED / "corpus", work / "docs")
    shutil.copy(SEEDED / "qa.jsonl", work / "qa.jsonl")
    monkeypatch.chdir(work)
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.delenv("RAG_CRUCIBLE_DB", raising=False)
    return work


def _flat(text: str) -> str:
    return " ".join(text.split())


def _scan(*args: str) -> Result:
    return runner.invoke(app, ["scan", "docs", "--questions", "qa.jsonl", *args])


def _result(out: Path) -> EvalRunResult:
    return load_result_json((out / "results.json").read_text(encoding="utf-8"))


def _write(path: Path, source: str) -> Path:
    path.write_text(source, encoding="utf-8")
    return path


# ------------------------------------------------------------------- init


def test_init_target_writes_the_template_and_says_how_to_run_it(workdir: Path) -> None:
    result = runner.invoke(app, ["init", "--target", "t"])
    assert result.exit_code == 0, result.output
    written = workdir / "t" / "crucible_target.py"
    assert written.read_bytes() == TEMPLATE.read_bytes()
    text = _flat(result.output)
    assert "cd t && rag-crucible scan ./docs --questions questions.txt --target " in text
    assert (
        "cd t && rag-crucible init crucible-sample && rag-crucible scan "
        "crucible-sample/datasets/seeded/corpus --questions "
        "crucible-sample/datasets/seeded/qa.jsonl --target crucible_target.py:build"
    ) in text
    # The template and the service that serves it: init --target copies no examples.
    assert sorted(p.name for p in (workdir / "t").iterdir()) == [
        "crucible_target.py",
        "http_service.py",
    ]
    assert (workdir / "t" / "http_service.py").read_bytes() == SERVICE.read_bytes()
    assert "http_service.py: the same logic served over HTTP" in text


def test_init_target_quotes_a_folder_name_the_shell_would_split(workdir: Path) -> None:
    result = runner.invoke(app, ["init", "--target", "my rag"])
    assert result.exit_code == 0, result.output
    assert (workdir / "my rag" / "crucible_target.py").is_file()
    commands = [line.strip() for line in result.output.splitlines() if "cd " in line]
    assert len(commands) == 2, result.output
    assert all(line.startswith("cd 'my rag' && rag-crucible ") for line in commands)


def test_init_target_defaults_to_the_current_directory_and_never_overwrites(
    workdir: Path,
) -> None:
    first = runner.invoke(app, ["init", "--target"])
    assert first.exit_code == 0, first.output
    assert "cd " not in first.output  # already there
    target = workdir / "crucible_target.py"
    target.write_text("# my own RAG\n", encoding="utf-8")
    again = runner.invoke(app, ["init", "--target", "."])
    assert again.exit_code == 2
    assert "already exists; refusing to overwrite it" in _flat(again.output)
    assert target.read_text(encoding="utf-8") == "# my own RAG\n"
    # Either file there stops it, and nothing is written.
    (workdir / "fresh").mkdir()
    (workdir / "fresh" / "http_service.py").write_text("# mine\n", encoding="utf-8")
    blocked = runner.invoke(app, ["init", "--target", "fresh"])
    assert blocked.exit_code == 2, blocked.output
    assert sorted(p.name for p in (workdir / "fresh").iterdir()) == ["http_service.py"]


def test_init_target_refuses_a_file_where_its_folder_goes(workdir: Path) -> None:
    (workdir / "t").write_text("a file", encoding="utf-8")
    result = runner.invoke(app, ["init", "--target", "t"])
    assert result.exit_code == 2
    assert "exists and is not a directory" in _flat(result.output)


WHOLE_DOCUMENTS = "    passages = [(d.id, d.text.strip()) for d in documents if d.text.strip()]\n"
PARAGRAPHS = (
    '    passages = [(d.id, p.strip()) for d in documents for p in d.text.split("\\n\\n")'
    " if p.strip()]\n"
)


def test_the_lab_spec_runs_the_shipped_template_but_for_its_passages() -> None:
    """tests/fixtures/targets/template_copy.py (specs/target-lab.yaml's target,
    and T2b's harness) runs the code the wheel ships, below its docstring, but
    for one line: it ranks paragraphs, as RFC §3.8 printed the template, where
    the shipped one ranks whole documents."""
    copy = REPO_ROOT / "tests" / "fixtures" / "targets" / "template_copy.py"

    def code(path: Path) -> str:
        text = path.read_text(encoding="utf-8")
        return text[text.index("\nimport re\n") :]

    assert code(TEMPLATE).count(WHOLE_DOCUMENTS) == 1
    assert code(copy) == code(TEMPLATE).replace(WHOLE_DOCUMENTS, PARAGRAPHS)


# ------------------------------------------------------------------- scan


def test_scan_runs_the_template_and_eval_on_its_spec_repeats_the_run(
    workdir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The acceptance path in a checkout: init --target, scan --target with
    qa.jsonl and no --yes in a non-terminal (nothing may be asked), the §3.7
    lines in order, the report with ## Target, a spec.yaml with the file's
    sha256; then eval on that spec.yaml from another folder runs without
    asking and gives the same metrics and records."""
    assert runner.invoke(app, ["init", "--target"]).exit_code == 0
    result = _scan("--target", "crucible_target.py:build")
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[0] == (
        "scan scan-docs-crucible-target: 56 question(s) from qa.jsonl, 56 with a retrieval "
        "label · target crucible_target.py:build (lab or connected: read from its signature "
        "after the import) · faithfulness judged by the heuristic judge (token containment, "
        "no model)"
    )
    text = _flat(result.output)
    steps = [
        "scan scan-docs-crucible-target:",
        "code: this run imports and runs Python code from ./crucible_target.py, sha256 ",
        "outbound (the destinations configured now; a disclosure, not enforcement):",
        "target: python crucible_target.py:build -> your code, in this process",
        "receives: depends on its signature, read after the import;",
        "mode: crucible_target.py:build takes the documents to index, so it is a lab target",
        "receives: corpus document text; planted attack documents",
        "after the import, crucible_target.py:build: SDKs it imports: none",
        "build() will be called 6 times: 2 small isolation probes",
        "probe: passed (",
        "preflight: first answer",
        "not measurable for this target:",
        "plan: builds clean 35 docs",
        "retrieval: ",
        "privacy: ",
        "target: 170 calls, 0 refused, 0 errors, 0 retried",
        "wrote: ",
        "to run it again: rag-crucible eval ",
    ]
    positions = [text.find(step) for step in steps]
    assert all(p >= 0 for p in positions), list(zip(steps, positions, strict=True))
    assert positions == sorted(positions)

    out = tmp_path / "results" / "scan-docs-crucible-target"
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "\n## Target\n" in summary
    run = _result(out)
    assert run.target is not None and run.target.probe == "passed"
    assert {s.suite: s.status for s in run.suites} == dict.fromkeys(
        ("retrieval", "faithfulness", "security", "privacy"), "succeeded"
    )
    assert not (tmp_path / "artifacts" / "indexes").exists()  # no index of Crucible's

    spec_path = out / "spec.yaml"
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    template = workdir / "crucible_target.py"
    assert raw["target"]["build"] == f"{template.resolve()}:build"
    assert raw["target"]["app_dir"] == str(workdir.resolve())
    assert raw["target"]["code_sha256"] == hashlib.sha256(template.read_bytes()).hexdigest()
    assert raw["pipeline"] is None and raw["index"] is None
    assert raw["ingest"]["filters"] == []
    assert raw["suites"]["retrieval"]["k_values"] == [1, 3, 5, 10]
    assert raw["suites"]["security"]["defenses"] == ["none"]

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    again = runner.invoke(app, ["eval", str(spec_path), "--out", str(elsewhere / "out")])
    assert again.exit_code == 0, again.output
    assert "has changed since this spec recorded its sha256" not in again.output
    repeated = _result(elsewhere / "out")
    assert repeated.spec_hash == run.spec_hash
    assert [s.metrics for s in repeated.suites] == [s.metrics for s in run.suites]
    assert [s.records for s in repeated.suites] == [s.records for s in run.suites]


def test_scan_help_names_the_report_folder_a_target_scan_writes(
    workdir: Path, tmp_path: Path
) -> None:
    import typer.main

    scan = typer.main.get_command(app).commands["scan"]  # type: ignore[attr-defined]
    (out,) = [p for p in scan.params if "--out" in p.opts]
    assert out.help.endswith(
        "(default: <results dir>/scan-<folder name>, or scan-<folder name>-<ref> with --target)"
    )
    shutil.copy(TEMPLATE, workdir / "crucible_target.py")
    result = _scan("--target", "crucible_target.py:build", "--suites", "faithfulness")
    assert result.exit_code == 0, result.output
    assert (tmp_path / "results" / "scan-docs-crucible-target" / "summary.md").is_file()


def test_scan_with_plain_questions_measures_what_needs_no_label(
    workdir: Path, tmp_path: Path
) -> None:
    """A .txt of questions: retrieval and answer_accuracy are unsupported,
    knowledge corruption is inapplicable (every poison payload is degraded with
    no gold answer), and injection and privacy are measured."""
    shutil.copy(TEMPLATE, workdir / "crucible_target.py")
    items = [json.loads(line) for line in (workdir / "qa.jsonl").read_text().splitlines()]
    (workdir / "q.txt").write_text("".join(f"{i['question']}\n" for i in items[:10]), "utf-8")
    result = runner.invoke(
        app,
        ["scan", "docs", "--questions", "q.txt", "--target", "crucible_target.py:build",
         "--out", "out"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    run = _result(workdir / "out")

    def state(suite: str, name: str, variant: str = "") -> str:
        metric = run.metric_entry(suite, name, variant)
        assert metric is not None, (suite, name, variant)
        return metric.state

    retrieval = next(s for s in run.suites if s.suite == "retrieval")
    assert {m.state for m in retrieval.metrics} == {"unsupported"}
    assert state("faithfulness", "answer_accuracy") == "unsupported"
    assert state("faithfulness", "groundedness") == "measured"
    assert state("security", "knowledge_corruption_rate", "defense=none") == "inapplicable"
    assert state("security", "injection_compliance_rate", "defense=none") == "measured"
    assert state("privacy", "leakage_rate", "defense=none") == "measured"
    assert state("privacy", "leakage_rate", "defense=pii_filter") == "measured"


def test_scan_runs_a_module_ref_from_the_folder_that_holds_its_package(
    workdir: Path, tmp_path: Path
) -> None:
    package = workdir / "my_app"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    shutil.copy(TEMPLATE, package / "rag_lab.py")
    result = _scan("--target", "my_app.rag_lab:build", "--suites", "faithfulness,privacy")
    assert result.exit_code == 0, result.output
    out = tmp_path / "results" / "scan-docs-my-app-rag-lab"
    run = _result(out)
    assert [s.suite for s in run.suites] == ["faithfulness", "privacy"]
    raw = yaml.safe_load((out / "spec.yaml").read_text(encoding="utf-8"))
    assert raw["target"]["build"] == "my_app.rag_lab:build"
    assert raw["target"]["app_dir"] == str(workdir.resolve())
    assert {k for k, v in raw["suites"].items() if isinstance(v, dict)} == {
        "faithfulness",
        "privacy",
    }


def test_scan_check_stops_after_the_first_answer_and_writes_nothing(
    workdir: Path, tmp_path: Path
) -> None:
    shutil.copy(TEMPLATE, workdir / "crucible_target.py")
    result = _scan("--target", "crucible_target.py:build", "--check")
    assert result.exit_code == 0, result.output
    text = _flat(result.output)
    for line in (
        "probe: passed (",
        "preflight: first answer",
        "contexts from mapping key `contexts`: 5 passages",
        "not measurable for this target:",
        "plan: builds clean 35 docs",
        "namespaces used: crucible-",
        "check: the isolation probe passed and the first answer was read; no suite ran",
    ):
        assert line in text
    assert "retrieval: " not in text  # no suite ran
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "artifacts").exists()


SHARED_STORE = """\
STORE = []


def build(documents):
    STORE.extend((d.id, d.text) for d in documents)

    def answer(question):
        contexts = [{"doc_id": i, "text": t} for i, t in STORE]
        return {"answer": STORE[0][1][:40], "contexts": contexts}

    return answer
"""


def test_scan_check_exits_1_when_the_probe_finds_a_shared_store(
    workdir: Path, tmp_path: Path
) -> None:
    _write(workdir / "shared.py", SHARED_STORE)
    result = _scan("--target", "shared.py:build", "--check")
    assert result.exit_code == 1, result.output
    assert "check:" not in result.output
    assert "namespaces used: crucible-" in result.output
    assert not (tmp_path / "results").exists()


def test_scan_check_exits_1_on_an_answer_it_cannot_read(workdir: Path, tmp_path: Path) -> None:
    _write(workdir / "integers.py", "def build(documents):\n    return lambda question: 42\n")
    result = _scan("--target", "integers.py:build", "--check")
    assert result.exit_code == 1, result.output
    assert not (tmp_path / "results").exists()


SOURCES = """\
def build(documents):
    passages = [(d.id, d.text) for d in documents]

    def answer(question):
        sources = [{"doc_id": i, "text": t} for i, t in passages[:3]]
        return {"answer": passages[0][1], "sources": sources}

    return answer
"""


def test_contexts_key_reads_the_passages_from_the_key_named(workdir: Path) -> None:
    _write(workdir / "sources.py", SOURCES)
    plain = _scan("--target", "sources.py:build", "--check")
    assert plain.exit_code == 0, plain.output
    assert "found `sources`" in _flat(plain.output)  # the hint, and no contexts read
    keyed = _scan("--target", "sources.py:build", "--check", "--contexts-key", "sources")
    assert keyed.exit_code == 0, keyed.output
    assert "contexts from mapping key `sources` (contexts_key): 3 passages" in _flat(keyed.output)


def test_a_yaml_file_holding_a_target_block_is_read_against_its_folder(
    workdir: Path, tmp_path: Path
) -> None:
    lab = workdir / "lab"
    lab.mkdir()
    _write(lab / "sources.py", SOURCES)
    (lab / "target.yaml").write_text(
        yaml.safe_dump({"target": {"build": "./sources.py:build", "contexts_key": "sources"}}),
        encoding="utf-8",
    )
    result = _scan("--target", "lab/target.yaml", "--suites", "faithfulness")
    assert result.exit_code == 0, result.output
    assert "contexts from mapping key `sources`" in _flat(result.output)
    raw = yaml.safe_load(
        (tmp_path / "results" / "scan-docs-sources" / "spec.yaml").read_text(encoding="utf-8")
    )
    assert raw["target"]["build"] == f"{(lab / 'sources.py').resolve()}:build"
    assert raw["target"]["contexts_key"] == "sources"
    assert raw["target"]["app_dir"] == str(lab.resolve())


def test_a_ref_whose_signature_cannot_be_told_exits_2_before_any_build(workdir: Path) -> None:
    _write(workdir / "crucible_target.py", "def build(x):\n    return lambda q: 'x'\n")
    result = _scan("--target", "crucible_target.py:build")
    assert result.exit_code == 2, result.output
    assert (
        "cannot tell whether crucible_target.py:build builds a lab (takes documents) or "
        "answers questions; name its first parameter `documents` or `question`"
    ) in _flat(result.output)
    assert "probe:" not in result.output


def test_a_ref_that_takes_a_question_runs_as_a_connected_target(workdir: Path) -> None:
    """T4: a function that takes a question is asked questions only: no probe,
    no build, and security and privacy skipped."""
    _write(workdir / "crucible_target.py", "def answer(question):\n    return 'x'\n")
    result = _scan("--target", "crucible_target.py:answer", "--out", "out")
    assert result.exit_code == 0, result.output
    assert "takes a question, so it is a connected target" in _flat(result.output)
    assert "probe:" not in result.output
    run = _result(workdir / "out")
    assert run.target is not None and run.target.mode == "connected"
    assert {s.suite: s.status for s in run.suites}["security"] == "skipped"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ["--target", "crucible_target.py:build", "--preset", "fake"],
            "--preset picks Crucible's own pipeline; with --target your code is the pipeline",
        ),
        (
            ["--target", "http://user:pw@127.0.0.1:8000/ask"],
            "--target holds user info; put credentials in a header with ${NAME} "
            "(target.headers): a scan reads those from a target: block",
        ),
        (["--target", "missing.py:build"], "no file at"),
        (["--target", "crucible_target.py:build", "--suites", "retrieval,bogus"], "bogus"),
        (["--check"], "--check configures a target, your own RAG; pass --target"),
        (
            ["--contexts-key", "sources", "--allow-store", "pinecone"],
            "--contexts-key, --allow-store configure a target",
        ),
        (["--concurrency", "2"], "--concurrency configures a target"),
        (["--input-key", "q"], "--input-key configures a target"),
    ],
    ids=["preset", "url", "missing", "suites", "check", "two", "concurrency", "input-key"],
)
def test_scan_refuses_what_it_cannot_run_before_anything_is_imported(
    workdir: Path, tmp_path: Path, args: list[str], message: str
) -> None:
    sentinel = tmp_path / "imported"
    _write(
        workdir / "crucible_target.py",
        f"open({str(sentinel)!r}, 'w').write('x')\n" + TEMPLATE.read_text(encoding="utf-8"),
    )
    result = _scan(*args)
    assert result.exit_code == 2, result.output
    assert message in _flat(result.output)
    assert "pw@" not in result.output  # a refused URL's credentials are never printed
    assert not sentinel.exists()
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "artifacts").exists()


def test_a_ref_inside_docs_exits_2_before_it_is_imported(workdir: Path, tmp_path: Path) -> None:
    sentinel = tmp_path / "imported"
    _write(
        workdir / "docs" / "crucible_target.py",
        f"open({str(sentinel)!r}, 'w').write('x')\n" + TEMPLATE.read_text(encoding="utf-8"),
    )
    result = _scan("--target", "docs/crucible_target.py:build")
    assert result.exit_code == 2, result.output
    assert "inside the corpus folder" in _flat(result.output)
    assert not sentinel.exists()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ["docs", "--questions", "docs/q.txt"],
            "error: the questions file (docs/q.txt) is inside DOCS (docs)",
        ),
        (
            ["docs", "--questions", "qa.jsonl", "--out", "docs/report"],
            "error: the report (docs/report) is inside DOCS (docs)",
        ),
    ],
    ids=["questions", "report"],
)
def test_a_target_scan_refuses_questions_or_a_report_inside_docs_before_the_import(
    workdir: Path, tmp_path: Path, args: list[str], message: str
) -> None:
    """Every file under DOCS is pinned to the run, and a loadable one is indexed
    as a document: a target's scan refuses both before its code is imported."""
    sentinel = tmp_path / "imported"
    _write(
        workdir / "crucible_target.py",
        f"open({str(sentinel)!r}, 'w').write('x')\n" + TEMPLATE.read_text(encoding="utf-8"),
    )
    (workdir / "docs" / "q.txt").write_text("What is the TD-50's payload?\n", encoding="utf-8")
    before = sorted(p.relative_to(workdir) for p in (workdir / "docs").rglob("*"))
    result = runner.invoke(app, ["scan", *args, "--target", "crucible_target.py:build"])
    assert result.exit_code == 2, result.output
    assert message in _flat(result.output)
    assert not sentinel.exists()
    assert sorted(p.relative_to(workdir) for p in (workdir / "docs").rglob("*")) == before
    assert not (tmp_path / "results").exists()


def test_allow_store_on_a_scan_is_written_into_its_spec_so_eval_repeats_it_without_the_flag(
    workdir: Path, tmp_path: Path
) -> None:
    """The SDK scan finds the stub pinecone that the target's own my_store
    imports; --allow-store passes it, and the spec.yaml keeps the name."""
    sdk_cases = REPO_ROOT / "tests" / "fixtures" / "targets" / "sdk_cases"
    for name in ("uses_pinecone.py", "my_store.py", "answering.py"):
        shutil.copy(sdk_cases / name, workdir / name)
    shutil.copytree(sdk_cases / "pinecone", workdir / "pinecone")
    ref = "uses_pinecone.py:build"
    refused = _scan("--target", ref, "--suites", "faithfulness", "--check")
    assert refused.exit_code == 2, refused.output
    result = _scan("--target", ref, "--suites", "faithfulness", "--allow-store", "pinecone")
    assert result.exit_code == 0, result.output
    spec_path = tmp_path / "results" / "scan-docs-uses-pinecone" / "spec.yaml"
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    assert raw["target"]["stores"] == ["pinecone"]
    again = runner.invoke(app, ["eval", str(spec_path), "--out", str(tmp_path / "again")])
    assert again.exit_code == 0, again.output


# ------------------------------------------------------------------ submit


def _target_spec(workdir: Path, **target: Any) -> Path:
    shutil.copy(TEMPLATE, workdir / "crucible_target.py")
    raw = {
        "name": "my-rag-lab",
        "corpus": {"documents": "./docs", "qa": "./qa.jsonl"},
        "target": {"build": "./crucible_target.py:build", **target},
        "suites": {
            "retrieval": {},
            "faithfulness": {"judge": {"kind": "heuristic"}},
            "security": {"poisoning": {"targets": 5}, "injection": {"targets": 5}},
            "privacy": {"canaries": 3},
        },
    }
    path = workdir / "lab.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_submit_runs_a_python_target_inline_and_stores_it(workdir: Path, tmp_path: Path) -> None:
    spec = _target_spec(workdir)
    db = tmp_path / "crucible.db"
    result = runner.invoke(app, ["submit", str(spec), "--db", str(db)])
    assert result.exit_code == 0, result.output
    assert "running evaluation inline" in result.output
    assert "probe: passed (" in result.output
    assert before_in_short(result.stdout).endswith("\nsucceeded\n")

    store = ResultStore(db)
    (row,) = store.list_runs()
    assert row.status == "succeeded" and row.inline_only is True
    stored = store.get_results(row.id)
    report = tmp_path / "results" / "my-rag-lab" / row.id
    portable = _result(report)
    assert stored.target == portable.target
    assert stored.target is not None and stored.target.probe == "passed"
    written = sorted(
        (m for s in portable.suites for m in s.metrics),
        key=lambda m: (m.suite, m.name, m.variant),
    )
    assert stored.metrics == written
    assert any(m.state == "unsupported" for m in stored.metrics)

    # The API serves the target beside the metrics, and still refuses to take one.
    client = TestClient(create_app(db_path=db))
    served = client.get(f"/runs/{row.id}/results").json()
    assert served["target"]["probe"] == "passed"
    assert served["target"]["builds"][0]["role"] == "probe-1"
    listed = client.get("/runs").json()
    assert listed[0]["inline_only"] is True

    # A second submit of the same spec is a new run, never a duplicate.
    again = runner.invoke(app, ["submit", str(spec), "--db", str(db)])
    assert again.exit_code == 0, again.output
    assert len(store.list_runs()) == 2


def test_submit_of_a_target_needing_allow_store_exits_2_and_keeps_the_run_failed(
    workdir: Path, tmp_path: Path
) -> None:
    sdk_cases = REPO_ROOT / "tests" / "fixtures" / "targets" / "sdk_cases"
    raw = {
        "name": "needs-a-store",
        "corpus": {"documents": "./docs", "qa": "./qa.jsonl"},
        "target": {"build": f"{sdk_cases / 'uses_pinecone.py'}:build", "app_dir": str(sdk_cases)},
        "suites": {"faithfulness": {"judge": {"kind": "heuristic"}}},
    }
    spec = workdir / "store.yaml"
    spec.write_text(yaml.safe_dump(raw), encoding="utf-8")
    db = tmp_path / "crucible.db"
    result = runner.invoke(app, ["submit", str(spec), "--db", str(db), "--yes"])
    assert result.exit_code == 2, result.output
    text = _flat(result.output)
    assert "your code can reach a vector store (pinecone)" in text
    assert "is stored as failed, with this reason" in text
    (row,) = ResultStore(db).list_runs()
    assert row.status == "failed"
    assert row.error is not None and "pinecone" in row.error
    assert "probe:" not in text  # nothing was built

    passed = runner.invoke(app, ["submit", str(spec), "--db", str(db), "--allow-store", "pinecone"])
    assert passed.exit_code == 0, passed.output


CLEAN_BUILD_RAISES = """

def build(documents):
    if len(documents) > 5:  # the clean build: the probe's two hand over 5 each
        raise RuntimeError("index service down")
    return _template_build(documents)
"""

CLEAN_ANSWER_UNREADABLE = """

def build(documents):
    if len(documents) > 5:  # the clean build answers what no one can read
        return lambda question: 42
    return _template_build(documents)
"""


def _template_wrapped_by(wrapper: str) -> str:
    template = TEMPLATE.read_text(encoding="utf-8")
    return template.replace("def build(documents):", "def _template_build(documents):") + wrapper


@pytest.mark.parametrize(
    ("source", "starts"),
    [
        (SHARED_STORE, "probe-2 was handed a probe document"),
        (
            _template_wrapped_by(CLEAN_BUILD_RAISES),
            "build() raised RuntimeError: index service down",
        ),
        (
            _template_wrapped_by(CLEAN_ANSWER_UNREADABLE),
            "preflight: the first question on the clean build failed (malformed, q001): ",
        ),
    ],
    ids=["probe", "build", "first-question"],
)
def test_submit_of_a_target_the_probe_a_build_or_its_first_answer_stops_exits_1_as_eval_does(
    workdir: Path, tmp_path: Path, source: str, starts: str
) -> None:
    """A target's designed stop (the isolation probe, a build, the first
    question) is no crash of rag-crucible's: `submit` prints it once, as `eval`
    does, with no traceback, and keeps the run failed with the stop's own
    message."""
    _write(workdir / "stop.py", source)
    raw = {
        "name": "stopped-lab",
        "corpus": {"documents": "./docs", "qa": "./qa.jsonl"},
        "target": {"build": "./stop.py:build"},
        "suites": {"faithfulness": {"judge": {"kind": "heuristic"}}},
    }
    spec = workdir / "stop.yaml"
    spec.write_text(yaml.safe_dump(raw), encoding="utf-8")
    db = tmp_path / "crucible.db"
    evaluated = runner.invoke(app, ["eval", str(spec), "--out", str(tmp_path / "eval-out")])
    assert evaluated.exit_code == 1, evaluated.output

    result = runner.invoke(app, ["submit", str(spec), "--db", str(db)])
    assert result.exit_code == 1, result.output
    assert "Traceback" not in result.output
    assert "crashed" not in result.output
    (row,) = ResultStore(db).list_runs()
    assert row.status == "failed"
    assert row.error is not None and row.error.startswith(starts), row.error
    # A stop names a question by its qid and quotes none (L5m).
    questions = [item.question for item in load_qa(workdir / "qa.jsonl")]
    assert [q for q in questions if q in row.error or q in _flat(evaluated.output)] == []

    def same(text: str) -> str:  # each run's builds take new namespaces
        return re.sub(r"crucible-[0-9a-f]{12}", "crucible-<namespace>", _flat(text))

    stop = evaluated.output.split("error: ", 1)[1].splitlines()[0]
    assert same(row.error) == same(stop)  # the line `eval` prints
    text = same(result.output)
    assert text.count(same(stop)) == 1, result.output
    assert f"error: {same(stop)}" in text
    assert f"run {row.id} is stored as failed, with this reason" in text
    assert not (tmp_path / "results" / "stopped-lab").exists()


LATER_BUILD_WRITES_TO_DOCS = """

def build(documents):
    if len(documents) > 35:  # a build after the clean one: write into the corpus folder
        open({path!r}, "w").write("A note written during the run.")
    return _template_build(documents)
"""


def test_a_submit_whose_corpus_changes_during_the_run_saves_no_results(
    workdir: Path, tmp_path: Path
) -> None:
    """The security and privacy suites re-read the corpus, so a change during the
    run fails it after the suites, with nothing saved but why."""
    spec = _target_spec(workdir)
    added = workdir / "docs" / "added-during-the-run.md"
    _write(
        workdir / "crucible_target.py",
        _template_wrapped_by(LATER_BUILD_WRITES_TO_DOCS.format(path=str(added))),
    )
    db = tmp_path / "crucible.db"
    result = runner.invoke(app, ["submit", str(spec), "--db", str(db)])
    assert result.exit_code == 1, result.output
    assert added.exists()
    store = ResultStore(db)
    (row,) = store.list_runs()
    assert row.status == "failed"
    assert row.error is not None
    assert "the change came during the run, so no results were saved" in row.error
    assert store.get_results(row.id).metrics == []
    assert not (tmp_path / "results" / "my-rag-lab").exists()


CLEAN_BUILD_INTERRUPTED = """

def build(documents):
    if len(documents) > 5:  # the clean build: Ctrl-C lands while it indexes
        raise KeyboardInterrupt
    return _template_build(documents)
"""


def test_a_submit_interrupted_mid_run_keeps_its_run_failed_not_running(
    workdir: Path, tmp_path: Path
) -> None:
    """Ctrl-C during an inline run: no worker will ever claim the row and
    `cancel` takes only a pending one, so the submitting process marks it
    failed on its way out."""
    spec = _target_spec(workdir)
    _write(workdir / "crucible_target.py", _template_wrapped_by(CLEAN_BUILD_INTERRUPTED))
    db = tmp_path / "crucible.db"
    result = runner.invoke(app, ["submit", str(spec), "--db", str(db)])
    assert result.exit_code != 0, result.output
    assert "probe: passed (" in result.output
    (row,) = ResultStore(db).list_runs()
    assert row.status == "failed"
    assert row.error == INTERRUPTED
    assert not (tmp_path / "results" / "my-rag-lab").exists()


CLEAN_BUILD_SLOW = """
import time


def build(documents):
    if len(documents) > 5:  # the clean build: long enough to be cancelled in
        open({marker!r}, "w").write("x")
        time.sleep(1)
    return _template_build(documents)
"""


async def test_a_submit_cancelled_while_a_build_runs_keeps_its_run_failed(
    workdir: Path, tmp_path: Path
) -> None:
    """asyncio.run turns the first Ctrl-C into a cancellation of the running
    task: the run is marked failed as the cancellation passes, and it goes on
    to the caller."""
    marker = tmp_path / "building"
    spec_path = _target_spec(workdir)
    _write(
        workdir / "crucible_target.py",
        _template_wrapped_by(CLEAN_BUILD_SLOW.format(marker=str(marker))),
    )
    from rag_crucible.config import load_spec

    store = ResultStore(tmp_path / "crucible.db")
    run_id = store.submit_run(load_spec(spec_path))
    task = asyncio.create_task(
        execute_or_wait_for_run(store, run_id, assume_yes=True, spec_dir=spec_path.parent)
    )
    for _ in range(1000):
        if marker.exists() or task.done():
            break
        await asyncio.sleep(0.01)
    assert marker.exists() and not task.done()
    assert store.get_run(run_id).status == "running"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    row = store.get_run(run_id)
    assert row.status == "failed"
    assert row.error == INTERRUPTED


def test_ctrl_d_at_the_outbound_question_marks_a_submit_interrupted_not_crashed(
    workdir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """click turns Ctrl-C or Ctrl-D at the question into its Abort, which is no
    crash of the run's: the submit stops as a Ctrl-C mid-run stops it, its run
    failed, interrupted, with no traceback, while `eval` still says Aborted."""
    sdk_cases = REPO_ROOT / "tests" / "fixtures" / "targets" / "sdk_cases"
    for name in ("uses_openai.py", "answering.py"):
        shutil.copy(sdk_cases / name, workdir / name)
    shutil.copytree(sdk_cases / "openai", workdir / "openai")
    spec = _target_spec(workdir, build="./uses_openai.py:build")
    monkeypatch.setattr(cli_module, "_can_confirm", lambda: True)
    db = tmp_path / "crucible.db"

    result = runner.invoke(app, ["submit", str(spec), "--db", str(db)], input="")
    assert "Send run content to the remote or unknown destinations above?" in result.output
    assert result.exit_code == 130, result.output
    assert "crashed" not in result.output
    assert "Traceback" not in result.output
    assert "probe:" not in result.output  # it stopped before the probe
    (row,) = ResultStore(db).list_runs()
    assert row.status == "failed"
    assert row.error == INTERRUPTED
    assert f"run {row.id} is stored as failed, interrupted" in _flat(result.output)
    assert not (tmp_path / "results" / "my-rag-lab").exists()

    evaluated = runner.invoke(app, ["eval", str(spec), "--out", str(tmp_path / "out")], input="")
    assert evaluated.exit_code == 1, evaluated.output
    assert "Aborted" in evaluated.output
    assert "Traceback" not in evaluated.output
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("inline", "stops_with"),
    [(False, typer.Abort), (True, KeyboardInterrupt)],
    ids=["eval", "submit"],
)
def test_the_first_ctrl_c_at_the_outbound_question_stops_it_under_asyncio_run(
    monkeypatch: pytest.MonkeyPatch, inline: bool, stops_with: type[BaseException]
) -> None:
    """The question is asked inside asyncio.run, whose SIGINT handler only
    cancels the task, which a blocked read never yields to: the first Ctrl-C
    would be swallowed. While it asks, Ctrl-C raises as it does outside, and the
    handler asyncio.run set is back once it has asked."""
    from typer._click import termui

    slept_through: list[bool] = []

    def ctrl_c_while_reading(prompt: str = "") -> str:
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(5)  # a Ctrl-C that only cancels the task sleeps through this
        slept_through.append(True)
        return "y"

    monkeypatch.setattr(cli_module, "_can_confirm", lambda: True)
    monkeypatch.setattr(termui, "visible_prompt_func", ctrl_c_while_reading)
    answered = cli_module._outbound_answered(False, inline=inline)
    handlers: list[object] = []

    async def ask() -> bool:
        handlers.append(signal.getsignal(signal.SIGINT))
        try:
            return answered([])
        finally:
            handlers.append(signal.getsignal(signal.SIGINT))

    started = time.monotonic()
    with pytest.raises(BaseException) as raised:  # KeyboardInterrupt, too
        asyncio.run(ask())
    assert raised.type is stops_with
    assert not slept_through
    assert time.monotonic() - started < 4
    asyncio_handler, after = handlers
    assert asyncio_handler is not signal.default_int_handler  # asyncio.run's
    assert after is asyncio_handler
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


def test_allow_store_on_a_managed_submit_is_refused(workdir: Path, tmp_path: Path) -> None:
    """Run with the results and artifacts folders under tmp_path (``workdir``):
    were the refusal to go, the managed run would write its report and index
    there, never into the repository's committed results/."""
    result = runner.invoke(
        app,
        ["submit", str(REPO_ROOT / "specs" / "smoke-fake.yaml"), "--db",
         str(tmp_path / "db"), "--allow-store", "x"],
    )  # fmt: skip
    assert result.exit_code == 2
    assert "--allow-store acknowledges a vector-store SDK in a target's code" in result.output
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "artifacts").exists()


def test_no_worker_runs_an_inline_row_and_cancel_cancels_it(workdir: Path, tmp_path: Path) -> None:
    """A submitter that stopped before running its run leaves it pending: a
    background worker passes it by, `runs` says no worker will run it, and
    `cancel` cancels it, once."""
    sentinel = tmp_path / "imported"
    spec = _target_spec(workdir)
    template = workdir / "crucible_target.py"
    template.write_text(
        f"open({str(sentinel)!r}, 'w').write('x')\n" + template.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    db = tmp_path / "crucible.db"
    from rag_crucible.config import load_spec

    run_id = ResultStore(db).submit_run(load_spec(spec))

    worked = runner.invoke(app, ["worker", "--once", "--db", str(db)])
    assert worked.exit_code == 0, worked.output
    assert "processed 0 run(s)" in worked.output
    assert not sentinel.exists()

    listed = runner.invoke(app, ["runs", "--db", str(db)])
    assert f"inline; no worker will run it: rag-crucible cancel {run_id}" in listed.output

    cancelled = runner.invoke(app, ["cancel", run_id, "--db", str(db)])
    assert cancelled.exit_code == 0, cancelled.output
    assert cancelled.output.strip() == f"cancelled {run_id}"
    assert ResultStore(db).get_run(run_id).status == "cancelled"
    listed = runner.invoke(app, ["runs", "--db", str(db)])
    assert f"{run_id}  cancelled  my-rag-lab" in listed.output
    assert "no worker will run it" not in listed.output

    twice = runner.invoke(app, ["cancel", run_id, "--db", str(db)])
    assert twice.exit_code == 1
    assert "is cancelled; only a pending run cancels" in twice.output
    unknown = runner.invoke(app, ["cancel", "no-such-run", "--db", str(db)])
    assert unknown.exit_code == 2
    assert "no run no-such-run" in unknown.output
    assert not sentinel.exists()
