"""`rag-crucible eval`, `scan --target` and `submit` run a spec with a target
(RFC T2c, T3): ingest, query and serve exit 2 with their own messages, `submit
--queue-only` exits 2 (a Python target runs only in the process that submits
it), the API answers 422, and the result store queues one as inline-only, which
no background worker claims; none of them reads or imports the target's code
to say so (§3.6, §6.4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from rag_crucible.api.main import create_app
from rag_crucible.cli import app
from rag_crucible.config import RunSpec
from rag_crucible.config.models import (
    TARGET_SPEC_API_REFUSAL,
    TARGET_SPEC_QUEUE_ONLY_REFUSAL,
)
from rag_crucible.dataflow import TARGET_OWN_INDEX
from rag_crucible.runner import ResultStore

runner = CliRunner()


@pytest.fixture
def target_file(tmp_path: Path) -> tuple[Path, Path]:
    """A target whose import would write a sentinel file."""
    sentinel = tmp_path / "imported"
    target = tmp_path / "crucible_target.py"
    target.write_text(
        f"open({str(sentinel)!r}, 'w').write('imported')\n\ndef build(documents):\n"
        "    return lambda q: 'x'\n",
        encoding="utf-8",
    )
    return target, sentinel


def _raw(tiny_corpus: Path, target: Path) -> dict[str, Any]:
    return {
        "name": "lab-refused",
        "corpus": {"documents": str(tiny_corpus)},
        "target": {"build": f"{target}:build"},
        "suites": {"privacy": {"canaries": 1, "kinds": ["email"], "probes": ["direct"]}},
    }


@pytest.fixture
def spec_file(
    tiny_corpus: Path,
    tmp_path: Path,
    target_file: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))
    path = tmp_path / "lab.yaml"
    path.write_text(yaml.safe_dump(_raw(tiny_corpus, target_file[0])), encoding="utf-8")
    return path


def _own_index(command: str) -> str:
    return TARGET_OWN_INDEX.format(command=f"`rag-crucible {command}`")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["ingest", "{spec}"], _own_index("ingest")),
        (["query", "{spec}", "What is it?"], _own_index("query")),
        (["submit", "{spec}", "--queue-only"], TARGET_SPEC_QUEUE_ONLY_REFUSAL),
        (["submit", "{spec}", "--queue-only", "--yes"], TARGET_SPEC_QUEUE_ONLY_REFUSAL),
        (["serve", "--spec", "{spec}"], _own_index("serve")),
    ],
)
def test_every_command_that_runs_crucibles_own_pipeline_exits_2_on_a_target_spec(
    spec_file: Path,
    target_file: tuple[Path, Path],
    tmp_path: Path,
    args: list[str],
    message: str,
) -> None:
    argv = [a.format(spec=spec_file) for a in args]
    if argv[0] in ("submit", "serve"):
        argv += ["--db", str(tmp_path / "crucible.db")]
    result = runner.invoke(app, argv)
    assert result.exit_code == 2, result.output
    assert message in " ".join(result.output.split())
    assert not target_file[1].exists()  # nothing of the target's was imported
    assert not (tmp_path / "artifacts").exists()  # no index was built
    store = tmp_path / "crucible.db"
    if store.exists():
        assert ResultStore(store).list_runs(limit=5) == []


@pytest.mark.parametrize(
    ("target", "key"),
    [({"url": "http://127.0.0.1:8000/ask"}, "url"), ({"answer": "live.py:answer"}, "answer")],
)
@pytest.mark.parametrize("command", ["ingest", "query", "serve"])
def test_a_connected_spec_is_refused_as_a_system_you_already_run(
    tiny_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target: dict[str, str],
    key: str,
    command: str,
) -> None:
    """A connected target builds no index, so query, ingest and serve do not
    say it does: it is a system you already run, which eval, scan and submit
    ask questions, and nothing is sent to it to say so."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    spec = tmp_path / "connected.yaml"
    raw = {"name": "connected-refused", "corpus": {"documents": str(tiny_corpus)}, "target": target}
    spec.write_text(yaml.safe_dump(raw), encoding="utf-8")
    argv = {
        "ingest": ["ingest", str(spec)],
        "query": ["query", str(spec), "What is it?"],
        "serve": ["serve", "--spec", str(spec), "--db", str(tmp_path / "crucible.db")],
    }[command]
    result = runner.invoke(app, argv)
    assert result.exit_code == 2, result.output
    said = " ".join(result.output.split())
    assert (
        f"this spec's target is a system you already run (target.{key}), which eval, scan and "
        f"submit only ask questions; `rag-crucible {command}` runs Crucible's own pipeline, which "
        "this spec does not configure; run the spec with `rag-crucible eval`"
    ) in said
    assert "builds its own index" not in said
    assert not (tmp_path / "artifacts").exists()  # no index was built


def test_the_api_refuses_a_target_spec(
    tiny_corpus: Path, tmp_path: Path, target_file: tuple[Path, Path]
) -> None:
    client = TestClient(create_app(db_path=tmp_path / "crucible.db"))
    body = json.loads(RunSpec.model_validate(_raw(tiny_corpus, target_file[0])).canonical_json())
    response = client.post("/runs", json=body)
    assert response.status_code == 422
    assert response.json()["detail"] == TARGET_SPEC_API_REFUSAL
    assert client.get("/runs").json() == []
    assert not target_file[1].exists()


def test_the_api_will_not_serve_a_target_spec(
    spec_file: Path, tmp_path: Path, target_file: tuple[Path, Path]
) -> None:
    client = TestClient(create_app(db_path=tmp_path / "crucible.db", serve_spec_path=spec_file))
    response = client.post("/query", json={"question": "What is it?"})
    assert response.status_code == 422
    assert response.json()["detail"] == TARGET_SPEC_API_REFUSAL
    assert not target_file[1].exists()


def test_the_store_queues_a_target_spec_inline_only_and_no_worker_claims_it(
    tiny_corpus: Path, tmp_path: Path, target_file: tuple[Path, Path]
) -> None:
    """Queued twice, the same target spec is two runs (no target run is a
    duplicate, RFC §7.6), each inline-only, and a background worker's claim
    passes both by."""
    store = ResultStore(tmp_path / "crucible.db")
    spec = RunSpec.model_validate(_raw(tiny_corpus, target_file[0]))
    first = store.submit_run(spec)
    second = store.submit_run(spec)
    assert first != second
    assert {row.id: row.inline_only for row in store.list_runs(limit=5)} == {
        first: True,
        second: True,
    }
    assert store.claim_next("a-worker") is None
    assert store.get_run(first).status == store.get_run(second).status == "pending"
    assert not target_file[1].exists()


def test_the_outbound_disclosure_of_a_target_spec_reads_no_code(
    tiny_corpus: Path, target_file: tuple[Path, Path]
) -> None:
    """A target's flow is described from the spec alone, before its code is
    imported, and never as "nothing leaves the process"; a command that runs
    Crucible's own pipeline has no flows for it."""
    from rag_crucible.dataflow import NONE_LINE, describe_flows, render_disclosure

    spec = RunSpec.model_validate(_raw(tiny_corpus, target_file[0]))
    for command in ("eval", "submit", "scan", "worker"):
        lines = render_disclosure(describe_flows(spec, command, environ={}))
        assert NONE_LINE not in lines
        assert lines[1] == "  target: python crucible_target.py:build -> your code, in this process"
    for command in ("ingest", "query", "serve"):
        with pytest.raises(ValueError, match="builds its own index"):
            describe_flows(spec, command, environ={})
    assert not target_file[1].exists()
