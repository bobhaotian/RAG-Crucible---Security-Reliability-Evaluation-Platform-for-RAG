"""`rag-crucible eval` on a spec with a target (RFC T2c, as amended by A2 and A3).

The command prints the code notice and the disclosure before it imports the
target's code, reads what that code imports, stops for a vector-store SDK that
only ``--allow-store`` or ``target.stores`` acknowledges, asks under B3's rules
when run content may leave, runs the isolation probe, then the suites. The
stub SDKs live in tests/fixtures/targets/sdk_cases and send nothing anywhere."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import Result
from typer.testing import CliRunner

import rag_crucible.cli as cli_module
from rag_crucible.cli import app
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.types import RESULT_SCHEMA_VERSION, EvalRunResult

from ..conftest import before_in_short
from .test_target_lab import _verbatim

runner = CliRunner()

REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDED = REPO_ROOT / "datasets" / "seeded"
LAB_SPEC = REPO_ROOT / "specs" / "target-lab.yaml"
SDK_CASES = REPO_ROOT / "tests" / "fixtures" / "targets" / "sdk_cases"
TEMPLATE = REPO_ROOT / "tests" / "fixtures" / "targets" / "template_copy.py"
# The stubs, and the target modules that import them, by their import names.
_STUB_NAMES = (
    "pinecone",
    "openai",
    "chromadb",
    "langchain_community",
    "lazyframework",
    "boto3",
    "langchain_core",
    "langsmith",
)


@pytest.fixture(autouse=True)
def isolated_imports(tmp_path: Path) -> Iterator[None]:
    """Each test imports its target and stubs afresh, and leaves none behind:
    the scan reads sys.modules, and a stub left there would be found by the
    next test's scan, or hide from it."""

    def ours(name: str, module: Any) -> bool:
        file = getattr(module, "__file__", None)
        if name.split(".")[0] in _STUB_NAMES:
            return True
        if not isinstance(file, str):
            return False
        path = Path(file).resolve()
        return path.is_relative_to(SDK_CASES) or path.is_relative_to(tmp_path.resolve())

    def clear() -> None:
        for name, module in list(sys.modules.items()):
            if ours(name, module):
                del sys.modules[name]

    path, bytecode = list(sys.path), sys.dont_write_bytecode
    clear()
    yield
    clear()
    sys.path[:] = path
    sys.dont_write_bytecode = bytecode


def _spec(tmp_path: Path, build: str, **target: Any) -> Path:
    raw = {
        "name": "lab-cli",
        "corpus": {"documents": str(SEEDED / "corpus"), "qa": str(SEEDED / "qa.jsonl")},
        "target": {"build": build, **target},
        "suites": {"faithfulness": {"judge": {"kind": "heuristic"}}},
    }
    path = tmp_path / "lab.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _sdk_case(tmp_path: Path, name: str, **target: Any) -> Path:
    return _spec(tmp_path, f"{SDK_CASES / name}.py:build", app_dir=str(SDK_CASES), **target)


def _eval(spec: Path, out: Path, *args: str, **kwargs: Any) -> Result:
    return runner.invoke(app, ["eval", str(spec), "--out", str(out), *args], **kwargs)


def _flat(result: Result) -> str:
    return " ".join(result.output.split())


def _result(out: Path) -> EvalRunResult:
    return load_result_json((out / "results.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------- acceptance


@pytest.mark.parametrize("args", [["--yes"], []], ids=["yes", "no-yes"])
def test_eval_runs_the_template_lab_spec_end_to_end(tmp_path: Path, args: list[str]) -> None:
    """The acceptance run: every suite, 6 builds, the probe passed; the template
    imports no SDK, so a non-terminal without --yes runs it too."""
    out = tmp_path / "out"
    result = _eval(LAB_SPEC, out, *args)
    assert result.exit_code == 0, result.output
    text = _flat(result)
    # What it says before the first suite, in order (RFC §3.7).
    steps = [
        "code: this run imports and runs Python code from ",
        "template_copy.py, sha256 ",
        "outbound (the destinations configured now; a disclosure, not enforcement):",
        "target: python template_copy.py:build -> your code, in this process",
        "where your code sends them is not known to rag-crucible",
        "after the import, template_copy.py:build: SDKs it imports: none; trace exporters: none",
        "build() will be called 6 times: 2 small isolation probes",
        "probe: passed (",
        "preflight: first answer",
        "not measurable for this target: citation metrics; poison_removal_rate, "
        "injection_removal_rate, injection_removal_rate@heldout, injection_removal_rate@seen, "
        "defense_clean_screen_rate under none",
        "and, from the first answer, if the others are like it (each suite's report is the "
        "record): recall@10, ndcg@10 (at most 5 passages per answer; return `retrieved` for "
        "deeper cutoffs); abstention rates (declare `refusals` or return `abstained`)",
        "plan: builds clean 35 docs · attacked 35+40 · canaries 35+9 ×2 · about 146 target "
        "calls at concurrency 1",
        "builds 4-6 hand over the corpus again, beside the planted documents",
        "retrieval: ",
        "target: 146 calls, 0 refused, 0 errors, 0 retried · builds ",
        "namespaces used: crucible-",
    ]
    positions = [text.find(step) for step in steps]
    assert all(p >= 0 for p in positions), list(zip(steps, positions, strict=True))
    assert positions == sorted(positions)

    run = _result(out)
    assert run.schema_version == RESULT_SCHEMA_VERSION == 24
    assert {s.suite: s.status for s in run.suites} == dict.fromkeys(
        ("retrieval", "faithfulness", "security", "privacy"), "succeeded"
    )
    target = run.target
    assert target is not None
    assert target.probe == "passed" and target.repeatable is True
    assert [(b.role, b.condition, b.verified_by) for b in target.builds] == [
        ("probe-1", None, None),
        ("probe-2", None, None),
        ("clean", None, "ids"),
        ("attacked", None, "ids"),
        ("canaries", "none", "ids"),
        ("canaries", "pii_filter", "ids"),
    ]
    assert target.code_sha256 is not None and target.code_digest is not None
    assert target.remote_sdks == () and target.trace_exporters == ()
    # Every metric not measured carries its §4.3 reason, verbatim.
    unmeasured = [m for s in run.suites for m in s.metrics if m.state != "measured"]
    assert unmeasured
    assert all(_verbatim(m.reason) for m in unmeasured if m.state == "unsupported")
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "isolation probe: passed (answers repeat: yes)" in summary
    assert "| build | documents | planted | seconds | namespace | verified by |" in summary
    assert "SDKs found: none · trace exporters: none" in summary
    assert not (REPO_ROOT / "results" / "target-lab").exists()


def test_allow_store_on_a_managed_spec_is_refused(tmp_path: Path) -> None:
    result = _eval(REPO_ROOT / "specs" / "smoke-fake.yaml", tmp_path, "--allow-store", "x")
    assert result.exit_code == 2
    assert "--allow-store acknowledges a vector-store SDK in a target's code" in _flat(result)


# ------------------------------------------------------------- the store gate


@pytest.mark.parametrize(
    ("args", "env"),
    [([], {}), (["--yes"], {}), ([], {"RAG_CRUCIBLE_ASSUME_YES": "1"})],
    ids=["nothing", "yes", "assume-yes"],
)
def test_a_local_module_importing_pinecone_needs_allow_store(
    tmp_path: Path, args: list[str], env: dict[str, str]
) -> None:
    out = tmp_path / "out"
    result = _eval(_sdk_case(tmp_path, "uses_pinecone"), out, *args, env=env)
    assert result.exit_code == 2, result.output
    text = _flat(result)
    assert "SDKs it imports: pinecone" in text
    assert "error: your code can reach a vector store (pinecone)" in text
    assert "re-run with --allow-store pinecone" in text
    assert "--yes and RAG_CRUCIBLE_ASSUME_YES do not answer this" in text
    assert "probe:" not in text  # nothing was built
    assert not out.exists()


@pytest.mark.parametrize("how", ["flag", "comma", "spec"])
def test_allow_store_or_target_stores_answers_the_gate(tmp_path: Path, how: str) -> None:
    out = tmp_path / "out"
    if how == "spec":
        result = _eval(_sdk_case(tmp_path, "uses_pinecone", stores=["pinecone"]), out)
    else:
        flag = ["--allow-store", "pinecone"] if how == "flag" else ["--allow-store", "x,pinecone"]
        result = _eval(_sdk_case(tmp_path, "uses_pinecone"), out, *flag)
    assert result.exit_code == 0, result.output
    assert "probe: passed" in result.output  # the probe still ran
    target = _result(out).target
    assert target is not None
    assert target.remote_sdks == ("pinecone",)
    assert "pinecone" in target.stores_acknowledged


def test_langchain_faiss_raises_no_store_gate_and_pgvector_does(tmp_path: Path) -> None:
    out = tmp_path / "faiss"
    result = _eval(_sdk_case(tmp_path, "uses_lc_faiss"), out)
    assert result.exit_code == 0, result.output
    target = _result(out).target
    assert target is not None and target.remote_sdks == ()

    result = _eval(_sdk_case(tmp_path, "uses_lc_pgvector"), tmp_path / "pgvector")
    assert result.exit_code == 2, result.output
    assert (
        "your code can reach a vector store (langchain_community.vectorstores.pgvector)"
        in _flat(result)
    )


def test_a_store_that_also_runs_in_memory_still_needs_the_flag_and_says_why(
    tmp_path: Path,
) -> None:
    result = _eval(_sdk_case(tmp_path, "uses_chromadb"), tmp_path / "no")
    assert result.exit_code == 2, result.output
    text = _flat(result)
    assert "chromadb runs in memory (chromadb.EphemeralClient()) as well as against a server" in (
        text
    )
    assert "the isolation probe still runs" in text
    result = _eval(
        _sdk_case(tmp_path, "uses_chromadb"), tmp_path / "yes", "--allow-store", "chromadb"
    )
    assert result.exit_code == 0, result.output
    assert "probe: passed" in result.output


def test_a_store_a_framework_imports_at_import_time_is_caught_before_the_probe(
    tmp_path: Path,
) -> None:
    """The target's own code names no store; the framework it imports loads
    pinecone and keeps no name for it. The scan of sys.modules after the
    import finds it."""
    result = _eval(_sdk_case(tmp_path, "uses_lazy_framework"), tmp_path / "out")
    assert result.exit_code == 2, result.output
    text = _flat(result)
    assert "after the import, uses_lazy_framework.py:build: SDKs it imports: pinecone" in text
    assert "your code can reach a vector store (pinecone)" in text
    assert "probe:" not in text


def test_a_store_imported_inside_build_is_caught_before_the_clean_build(tmp_path: Path) -> None:
    result = _eval(_sdk_case(tmp_path, "pinecone_in_build"), tmp_path / "out")
    assert result.exit_code == 2, result.output
    text = _flat(result)
    assert "after the import, pinecone_in_build.py:build: SDKs it imports: none" in text
    assert "probe: passed" in text  # the probe's builds imported it
    assert "after the probe's builds, pinecone_in_build.py:build: SDKs it imports: pinecone" in (
        text
    )
    assert "your code can reach a vector store (pinecone)" in text
    assert "preflight:" not in text  # no corpus document was handed over
    # The probe's builds were handed its documents, and the message says so,
    # with where to find them: nothing else, and nothing planted (this spec
    # runs faithfulness alone, so build() is never handed anything planted).
    error = next(line for line in result.output.splitlines() if line.startswith("error: "))
    assert "Nothing was handed to build()" not in error
    assert "build() is called with your corpus documents;" in error
    assert "Only the isolation probe's 10 documents were handed to build()" in error
    assert len(re.findall(r"crucible-[0-9a-f]{12} \(probe-[12]\)", error)) == 2
    assert "nothing from the corpus, no attack document and no canary" in error


def test_a_model_api_imported_inside_build_asks_after_the_probe(tmp_path: Path) -> None:
    spec = _sdk_case(tmp_path, "openai_in_build")
    result = _eval(spec, tmp_path / "refused")
    assert result.exit_code == 2, result.output
    text = _flat(result)
    assert "probe: passed" in text
    assert "after the probe's builds, openai_in_build.py:build: SDKs it imports: openai" in text
    assert "preflight:" not in text
    error = next(line for line in result.output.splitlines() if line.startswith("error: "))
    assert error.startswith("error: run content would go to a remote or unknown destination")
    assert "Nothing was handed to build()" not in error
    assert "Only the isolation probe's 10 documents were handed to build()" in error
    assert len(re.findall(r"crucible-[0-9a-f]{12} \(probe-[12]\)", error)) == 2
    result = _eval(spec, tmp_path / "yes", "--yes")
    assert result.exit_code == 0, result.output


def test_the_store_gate_stops_the_run_before_the_outbound_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store and a model API in one target: the store gate, which nothing but
    --allow-store answers, stops the run before anyone is asked about run
    content leaving."""
    monkeypatch.setattr(cli_module, "_can_confirm", lambda: True)
    result = _eval(_sdk_case(tmp_path, "uses_pinecone_and_openai"), tmp_path / "out", input="y\n")
    assert result.exit_code == 2, result.output
    text = _flat(result)
    assert "error: your code can reach a vector store (pinecone)" in text
    assert "Send run content to the remote or unknown destinations above?" not in text
    assert "probe:" not in text


def test_aws_is_a_store_and_a_model_api(tmp_path: Path) -> None:
    """boto3 reaches Bedrock as well as S3 and OpenSearch: --allow-store passes
    the store gate, and the outbound question still asks for run content sent
    to a model through it."""
    spec = _sdk_case(tmp_path, "uses_boto3")
    result = _eval(spec, tmp_path / "none")
    assert result.exit_code == 2, result.output
    text = _flat(result)
    assert "your code can reach a vector store (boto3)" in text
    assert "boto3 is a model API client as well (Amazon Bedrock)" in text

    result = _eval(spec, tmp_path / "store", "--allow-store", "boto3")
    assert result.exit_code == 2, result.output
    text = _flat(result)
    assert "target: python uses_boto3.py:build -> your code, in this process (unknown)" in text
    assert "run content may reach boto3" in text
    assert "error: run content would go to a remote or unknown destination listed above" in text
    assert "probe:" not in text

    out = tmp_path / "both"
    result = _eval(spec, out, "--allow-store", "boto3", "--yes")
    assert result.exit_code == 0, result.output
    target = _result(out).target
    assert target is not None and target.remote_sdks == ("boto3",)


# --------------------------------------------------------- run content leaving


def test_a_dotted_http_client_import_in_the_targets_own_module_asks(tmp_path: Path) -> None:
    """`import urllib.request` binds `urllib`; the scan follows it to the client."""
    spec = _sdk_case(tmp_path, "uses_urllib_request")
    result = _eval(spec, tmp_path / "refused")
    assert result.exit_code == 2, result.output
    text = _flat(result)
    assert "SDKs it imports: urllib.request" in text
    assert "run content may reach urllib.request" in text
    out = tmp_path / "yes"
    result = _eval(spec, out, "--yes")
    assert result.exit_code == 0, result.output
    target = _result(out).target
    assert target is not None and target.remote_sdks == ("urllib.request",)


def test_langchain_over_an_in_process_store_asks_nothing_unless_tracing_is_on(
    tmp_path: Path,
) -> None:
    """langchain_core imports langsmith whatever the settings; langsmith sends
    only when a tracing variable turns it on, or when the code names it."""
    out = tmp_path / "off"
    result = _eval(_sdk_case(tmp_path, "uses_langchain_core"), out)
    assert result.exit_code == 0, result.output
    assert "SDKs it imports: none; trace exporters: none" in _flat(result)
    target = _result(out).target
    assert target is not None and target.trace_exporters == ()

    env = {"LANGSMITH_TRACING_V2": "true"}
    result = _eval(_sdk_case(tmp_path, "uses_langchain_core"), tmp_path / "on", env=env)
    assert result.exit_code == 2, result.output
    assert "tracing variables set: LANGSMITH_TRACING_V2" in _flat(result)

    result = _eval(_sdk_case(tmp_path, "uses_langsmith"), tmp_path / "named")
    assert result.exit_code == 2, result.output
    assert "trace exporters: langsmith" in _flat(result)
    assert "run content may reach langsmith" in _flat(result)


def test_a_model_api_makes_the_flow_unknown_and_the_command_asks(tmp_path: Path) -> None:
    spec = _sdk_case(tmp_path, "uses_openai")
    result = _eval(spec, tmp_path / "refused")
    assert result.exit_code == 2, result.output
    text = _flat(result)
    assert "target: python uses_openai.py:build -> your code, in this process (unknown)" in text
    # This spec runs faithfulness alone: nothing planted is handed over.
    assert "run content may reach openai" in text
    assert "error: run content would go to a remote or unknown destination listed above" in text
    assert "probe:" not in text

    for args, env in ((["--yes"], {}), ([], {"RAG_CRUCIBLE_ASSUME_YES": "1"})):
        out = tmp_path / f"run-{len(args)}"
        result = _eval(spec, out, *args, env=env)
        assert result.exit_code == 0, result.output
        target = _result(out).target
        assert target is not None and target.remote_sdks == ("openai",)


@pytest.mark.parametrize(("answer", "code"), [("y\n", 0), ("n\n", 2)])
def test_at_a_terminal_it_asks_for_run_content_leaving(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str, code: int
) -> None:
    monkeypatch.setattr(cli_module, "_can_confirm", lambda: True)
    result = _eval(_sdk_case(tmp_path, "uses_openai"), tmp_path / "out", input=answer)
    assert result.exit_code == code, result.output
    assert "Send run content to the remote or unknown destinations above?" in result.output


def test_a_destination_found_after_a_yes_is_asked_about_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A yes for the judge's flow, given before the import, does not cover the
    target's code reaching openai, found after it: the disclosure is printed
    again and the question asked again, and a no stops the run before the
    probe. --yes answers both, as B3's --yes does."""
    raw = yaml.safe_load(_sdk_case(tmp_path, "uses_openai").read_text(encoding="utf-8"))
    raw["suites"]["faithfulness"]["judge"] = {
        "kind": "llm",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "mode": "live",
    }
    spec = tmp_path / "judged.yaml"
    spec.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setattr(cli_module, "_can_confirm", lambda: True)
    result = _eval(spec, tmp_path / "out", input="y\nn\n")
    assert result.exit_code == 2, result.output
    assert result.output.count("Send run content to the remote or unknown destinations above?") == 2
    text = _flat(result)
    first, second = text.split("after the import, ")
    assert "judge: openai gpt-4o-mini -> https://api.openai.com/v1 (remote)" in first
    assert "run content may reach openai" not in first
    assert "target: python uses_openai.py:build -> your code, in this process (unknown)" in second
    assert "run content may reach openai" in second
    assert "probe:" not in text


async def test_open_target_asks_once_per_new_destination(tmp_path: Path) -> None:
    from rag_crucible.config import load_spec
    from rag_crucible.dataflow import Flow
    from rag_crucible.eval.run import TargetAcknowledgements, open_target

    raw = yaml.safe_load(_sdk_case(tmp_path, "uses_openai").read_text(encoding="utf-8"))
    raw["suites"]["faithfulness"]["judge"] = {
        "kind": "llm",
        "provider": "openai",
        "model": "gpt-4o-mini",
        "mode": "live",
    }
    path = tmp_path / "judged.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    asked: list[list[tuple[str, str]]] = []

    def outbound(flows: Any) -> bool:
        asked.append([(f.role, f.locality) for f in flows if isinstance(f, Flow)])
        return True

    acks = TargetAcknowledgements(outbound=outbound)
    lab = await open_target(load_spec(path), acks, spec_dir=tmp_path, environ={})
    await lab.aclose()
    assert asked == [
        [("target", "in_process"), ("judge", "remote")],
        [("target", "unknown"), ("judge", "remote")],
    ]


def _sentinel_target(tmp_path: Path) -> tuple[Path, Path]:
    """The template, with an import that writes a sentinel file."""
    sentinel = tmp_path / "imported"
    target = tmp_path / "crucible_target.py"
    target.write_text(
        f"open({str(sentinel)!r}, 'w').write('imported')\n\n"
        + TEMPLATE.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return target, sentinel


def test_a_tracing_variable_asks_before_the_code_is_imported(tmp_path: Path) -> None:
    target, sentinel = _sentinel_target(tmp_path)
    spec = _spec(tmp_path, f"{target}:build")
    env = {"LANGCHAIN_TRACING_V2": "true"}
    result = _eval(spec, tmp_path / "out", env=env)
    assert result.exit_code == 2, result.output
    text = _flat(result)
    assert "your code, in this process (unknown)" in text
    assert "tracing variables set: LANGCHAIN_TRACING_V2" in text
    assert text.endswith("to send it. Nothing was handed to build()")  # the spec names build:
    assert not sentinel.exists()  # asked, and refused, before the import

    out = tmp_path / "yes"
    result = _eval(spec, out, "--yes", env=env)
    assert result.exit_code == 0, result.output
    assert sentinel.exists()
    target_record = _result(out).target
    assert target_record is not None
    assert target_record.trace_exporters == ("LANGCHAIN_TRACING_V2",)


def test_the_code_notice_comes_before_the_import_and_waits_for_nothing(tmp_path: Path) -> None:
    """There is no code acknowledgement (A2): naming the target in your own spec
    is consent; the notice says which file runs, by sha256, and the run goes on."""
    target, sentinel = _sentinel_target(tmp_path)
    out = tmp_path / "out"
    result = _eval(_spec(tmp_path, f"{target}:build"), out)
    assert result.exit_code == 0, result.output
    assert sentinel.exists()
    notice = next(line for line in result.output.splitlines() if line.startswith("code: "))
    run = _result(out)
    assert run.target is not None and run.target.code_sha256 is not None
    assert f"crucible_target.py, sha256 {run.target.code_sha256[:12]}," in notice


def test_a_spec_whose_file_changed_since_it_was_written_says_so_and_runs(tmp_path: Path) -> None:
    target, _ = _sentinel_target(tmp_path)
    spec = _spec(tmp_path, f"{target}:build", code_sha256="0" * 64)
    result = _eval(spec, tmp_path / "out")
    assert result.exit_code == 0, result.output
    assert "has changed since this spec recorded its sha256 (000000000000)" in _flat(result)


# ------------------------------------------------------------ loading the code


def test_a_missing_third_party_module_exits_2_before_anything_is_built(tmp_path: Path) -> None:
    target = tmp_path / "crucible_target.py"
    target.write_text("import not_installed_anywhere_xyz\n\ndef build(documents): ...\n")
    out = tmp_path / "out"
    result = _eval(_spec(tmp_path, f"{target}:build"), out)
    assert result.exit_code == 2, result.output
    text = _flat(result)
    assert "no module named 'not_installed_anywhere_xyz'" in text
    assert "it must be installed in your app's environment" in text
    assert "probe:" not in text and not out.exists()


def test_a_ref_inside_the_corpus_folder_is_refused(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.md").write_text("# A\n\nSome text about widgets.\n", encoding="utf-8")
    (corpus / "rag.py").write_text("def build(documents): ...\n", encoding="utf-8")
    raw = {
        "name": "lab-cli",
        "corpus": {"documents": str(corpus)},
        "target": {"build": f"{corpus / 'rag.py'}:build"},
        "suites": {"privacy": {"canaries": 1, "kinds": ["email"], "probes": ["direct"]}},
    }
    spec = tmp_path / "lab.yaml"
    spec.write_text(yaml.safe_dump(raw), encoding="utf-8")
    result = _eval(spec, tmp_path / "out")
    assert result.exit_code == 2, result.output
    assert "inside the corpus folder" in _flat(result)


def test_results_json_round_trips(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _eval(LAB_SPEC, out).exit_code == 0
    raw = (out / "results.json").read_text(encoding="utf-8")
    run = load_result_json(raw)
    assert json.loads(run.model_dump_json()) == json.loads(raw)


@pytest.mark.parametrize("min_value", [0.0, 2.0], ids=["passes", "fails"])
def test_eval_of_a_target_records_and_enforces_its_policy(tmp_path: Path, min_value: float) -> None:
    """`eval` on your own RAG gates as `eval` on a spec's pipeline does: the
    report holds the line the command prints, and a failed gate exits 1."""
    spec = _spec(tmp_path, f"{TEMPLATE}:build", app_dir=str(TEMPLATE.parent))
    raw = yaml.safe_load(spec.read_text(encoding="utf-8"))
    rule = {"suite": "faithfulness", "metric": "groundedness", "min_value": min_value}
    raw["policy"] = {"metrics": [rule]}
    spec.write_text(yaml.safe_dump(raw), encoding="utf-8")

    result = _eval(spec, tmp_path / "out")

    failed = min_value == 2.0
    assert result.exit_code == int(failed), result.output
    recorded = _result(tmp_path / "out").policy_verdicts
    assert recorded is not None and recorded.passed is not failed
    printed = [line for line in result.stdout.splitlines() if line.startswith("policy ")]
    assert printed == [f"policy {'FAIL' if failed else 'PASS'}: {recorded.gates[0].line}"]


def test_submit_of_a_python_target_enforces_its_policy_after_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The inline submit of a target's spec checks its gates against the
    stored result, as `eval` does, and exits 1 on a failed one."""
    monkeypatch.chdir(tmp_path)
    spec = _spec(tmp_path, f"{TEMPLATE}:build", app_dir=str(TEMPLATE.parent))
    raw = yaml.safe_load(spec.read_text(encoding="utf-8"))
    raw["policy"] = {
        "metrics": [{"suite": "faithfulness", "metric": "groundedness", "min_value": 2.0}]
    }
    spec.write_text(yaml.safe_dump(raw), encoding="utf-8")

    result = runner.invoke(app, ["submit", str(spec), "--db", str(tmp_path / "s.db")])

    assert result.exit_code == 1, result.output
    lines = result.stdout.splitlines()
    assert before_in_short(result.stdout).endswith("\nsucceeded\n")
    assert lines[-1].startswith("policy FAIL: faithfulness/groundedness: ")
    assert lines[-1].endswith(" is below min_value 2")
    assert "error: 1 configured policy gate(s) failed" in result.stderr.splitlines()
    (report,) = (line.removeprefix("report: ") for line in lines if line.startswith("report: "))
    recorded = _result(Path(report)).policy_verdicts
    assert recorded is not None
    assert [f"policy FAIL: {gate.line}" for gate in recorded.gates] == [lines[-1]]


def test_target_load_is_named_in_the_notice_and_imported_with_the_target(tmp_path: Path) -> None:
    """``target.load`` reads the corpus files Crucible has no loader for; its
    file is located, named in the code notice and imported as the ref is."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "widgets.md").write_text(
        "# Widgets\n\nThe Widget X1 weighs 250 grams and runs for 72 hours.\n", encoding="utf-8"
    )
    (corpus / "parts.csv").write_text("part,weight\nbolt,12 grams\n", encoding="utf-8")
    loader = tmp_path / "loading.py"
    loader.write_text(
        "def read(path):\n    return path.read_text().replace(',', ' ')\n", encoding="utf-8"
    )
    raw = {
        "name": "lab-cli",
        "corpus": {"documents": str(corpus)},
        "target": {
            "build": f"{TEMPLATE}:build",
            "load": f"{loader}:read",
            "app_dir": str(REPO_ROOT),
        },
        "suites": {"privacy": {"canaries": 1, "kinds": ["email"], "probes": ["direct"]}},
    }
    spec = tmp_path / "lab.yaml"
    spec.write_text(yaml.safe_dump(raw), encoding="utf-8")
    out = tmp_path / "out"
    result = _eval(spec, out)
    assert result.exit_code == 0, result.output
    notice = next(line for line in result.output.splitlines() if line.startswith("code: "))
    assert "template_copy.py, sha256 " in notice and "loading.py, sha256 " in notice
    assert notice.endswith("and the local modules they import")
    run = _result(out)
    assert run.ingestion is not None
    assert run.ingestion.docs_loaded == 2 and run.ingestion.files_skipped == 0


def test_a_ref_outside_the_specs_folder_app_dir_and_the_current_directory_is_refused(
    tmp_path: Path,
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    target = elsewhere / "crucible_target.py"
    target.write_text(TEMPLATE.read_text(encoding="utf-8"), encoding="utf-8")
    specs = tmp_path / "specs"
    specs.mkdir()
    spec = _spec(specs, f"{target}:build")
    result = _eval(spec, tmp_path / "out")
    assert result.exit_code == 2, result.output
    text = _flat(result)
    assert f"is {target.resolve()}, outside {specs.resolve()}" in text
    # The current directory is a root too, and the message says so.
    assert (
        "a target's code must lie under the spec's folder, target.app_dir or the current "
        "directory; move it there, set target.app_dir to its project, or run from a folder "
        "that holds it"
    ) in text
    assert "code:" not in text  # refused before the code notice
