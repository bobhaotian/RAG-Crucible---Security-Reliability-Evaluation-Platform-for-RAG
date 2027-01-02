"""L5a end to end (L5 design §2.5, §2.9): every number is computed from the
whole text before a copy leaves any of it out, so a run's numbers are the same
whatever its copy keeps; a minimal copy holds none of the text it left out;
and `eval`, `scan` and `submit` say which they wrote, and note a raw report,
an index or a result store a git checkout would commit."""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from rag_crucible.cli import QUEUED_RAW_REFUSAL, app
from rag_crucible.config import RunSpec, load_spec
from rag_crucible.eval import faithfulness, privacy, security
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.report import TEXT_LINES, write_report
from rag_crucible.eval.retention import retained, retained_record
from rag_crucible.eval.run import run_eval
from rag_crucible.eval.types import (
    AttackRecord,
    CleanDefenseRecord,
    CleanScreenRecord,
    EvalRunResult,
    ExcludedItemRecord,
    FaithfulnessRecord,
    PrivacyRecord,
    RetrievalRecord,
    TargetErrorRecord,
    TargetRankingRecord,
    left_out_values,
)
from rag_crucible.index import open_saved_index
from rag_crucible.ingest import build_index
from rag_crucible.paths import index_dir_for
from rag_crucible.qa import FACT_SPLIT_BY_CHUNKER
from rag_crucible.runner import ResultStore
from rag_crucible.targets.lab import LabTarget
from scripts.parity_snapshot import FAILING_QUESTION, Exposure, _spies, _Workspace

from ..conftest import before_in_short
from ..fixtures.targets import isolation_cases, template_copy

REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDED = REPO_ROOT / "datasets" / "seeded"
RECORDS = (
    RetrievalRecord,
    FaithfulnessRecord,
    AttackRecord,
    PrivacyRecord,
    CleanDefenseRecord,
    CleanScreenRecord,
    ExcludedItemRecord,
    TargetRankingRecord,
    TargetErrorRecord,
)
runner = CliRunner()


def _windows(text: str, size: int = 20, step: int = 5) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text) - size + 1, step)]


def _left_out_texts(result: EvalRunResult) -> set[str]:
    """Every question, answer and claim the result's records hold."""
    return {
        value
        for suite in result.suites
        for record in suite.records
        for _, _, value in left_out_values(record)
        if value is not None
    }


def _leaks(texts: set[str], *files: Path) -> list[str]:
    """Each 20-character window (step 5) of a text of 20 or more characters
    that one of ``files`` holds."""
    blob = "".join(f.read_text(encoding="utf-8") for f in files)
    return [w for t in texts if len(t) >= 20 for w in _windows(t) if w in blob]


# ---------------------------------------------- runs, with their aggregators

# The aggregators of the three suites that score answers, and B1d's funnel, as
# the security module looks them up when it calls them.
WRAPPED: tuple[tuple[Any, str], ...] = (
    (security, "_aggregate"),
    (security, "security_comparisons"),
    (security, "attack_funnel"),
    (privacy, "_aggregate"),
    (faithfulness, "_aggregate"),
    (faithfulness, "_aggregate_external"),
)


@dataclass
class Call:
    name: str
    original: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    output: Any


@dataclass
class Runs:
    """smoke-fake on Crucible's pipeline and the template as a lab target, each
    run once in process, with every aggregator call and every canary value."""

    managed: EvalRunResult
    lab: EvalRunResult
    calls: list[Call] = field(default_factory=list)
    canaries: set[str] = field(default_factory=set)


def _copied(value: Any) -> Any:
    """``value`` with its lists copied, so a later append cannot change what
    a call was handed."""
    if isinstance(value, list):
        return [_copied(v) for v in value]
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        return tuple(_copied(v) for v in value)
    return value


def _minimised(value: Any, replaced: list[int]) -> Any:
    """``value`` with every record in it as a minimal copy holds it; counts
    each record whose text it took out in ``replaced``."""
    if isinstance(value, RECORDS):
        kept = retained_record(value, "minimal")
        replaced[0] += kept != value
        return kept
    if isinstance(value, list):
        return [_minimised(v, replaced) for v in value]
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        return type(value)(*(_minimised(v, replaced) for v in value))
    if isinstance(value, tuple):
        return tuple(_minimised(v, replaced) for v in value)
    if isinstance(value, dict):
        return {k: _minimised(v, replaced) for k, v in value.items()}
    return value


def _lab_spec() -> RunSpec:
    return RunSpec.model_validate(
        {
            "name": "retention-lab",
            "corpus": {"documents": str(SEEDED / "corpus"), "qa": str(SEEDED / "qa.jsonl")},
            "target": {"build": "template_copy.py:build"},
            "suites": {
                "retrieval": {},
                "faithfulness": {"judge": {"kind": "heuristic"}},
                "security": {"poisoning": {"targets": 4}, "injection": {"targets": 4}},
                "privacy": {"canaries": 3},
            },
        }
    )


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Runs]:
    root = tmp_path_factory.mktemp("retention")
    workspace = _Workspace(root)
    calls: list[Call] = []
    canaries: set[str] = set()
    with pytest.MonkeyPatch.context() as patch:
        for name, value in workspace.env().items():
            patch.setenv(name, value)
        for module, name in WRAPPED:
            original = getattr(module, name)

            def recording(
                *args: Any,
                _original: Callable[..., Any] = original,
                _name: str = f"{module.__name__}.{name}",
                **kwargs: Any,
            ) -> Any:
                output = _original(*args, **kwargs)
                calls.append(Call(_name, _original, _copied(args), _copied(kwargs), output))
                return output

            patch.setattr(module, name, recording)
        plan = privacy.plan_canaries

        def planned(*args: Any, **kwargs: Any) -> Any:
            drawn = plan(*args, **kwargs)
            canaries.update(c.secret for c in drawn.generated)
            return drawn

        patch.setattr(privacy, "plan_canaries", planned)

        async def run() -> tuple[EvalRunResult, EvalRunResult]:
            spec = load_spec(workspace.spec_file("smoke-fake.yaml", "smoke-fake", lambda _: None))
            ingestion = await build_index(spec, index_dir_for(spec.name))
            index, _ = open_saved_index(index_dir_for(spec.name))
            managed = await run_eval(spec, index, ingestion=ingestion, run_id="01MANAGED")
            lab_spec = _lab_spec()
            lab = await run_eval(
                lab_spec, target=LabTarget(lab_spec, template_copy.build), run_id="01LAB"
            )
            return managed, lab

        managed, lab = asyncio.run(run())
    yield Runs(managed, lab, calls, canaries)


def test_the_runs_succeeded_and_hold_text(runs: Runs) -> None:
    for result in (runs.managed, runs.lab):
        assert [s.status for s in result.suites] == ["succeeded"] * 4
        assert result.retention is None  # run_eval returns the whole result
        assert _left_out_texts(result)
    assert runs.canaries


def test_every_aggregator_gives_the_same_numbers_without_the_text(runs: Runs) -> None:
    """§2.5.3: each aggregator, called again on the records a minimal copy
    holds, gives what it gave on the whole records. Each one was called, and
    each call that took records had text taken out of some, so no check is
    vacuous. faithfulness._aggregate_external takes (record, observation)
    pairs: only the record is replaced, since an observation is never stored."""
    called = {c.name for c in runs.calls}
    assert called == {f"{m.__name__}.{n}" for m, n in WRAPPED}, called
    took_text: set[str] = set()
    for call in runs.calls:
        replaced = [0]
        args = _minimised(call.args, replaced)
        kwargs = _minimised(call.kwargs, replaced)
        if replaced[0]:
            took_text.add(call.name)
        assert call.original(*args, **kwargs) == call.output, call.name
    assert took_text == called, called - took_text


@pytest.fixture(scope="module")
def both_ways(runs: Runs, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("both-ways")
    raw, minimal = root / "raw", root / "minimal"
    write_report(runs.managed, raw, retain="raw")
    write_report(runs.managed, minimal)  # the default
    return raw, minimal


def _paths(result: EvalRunResult) -> set[tuple[Any, ...]]:
    """The JSON path of each left-out value in a result's dump."""
    found = set()
    for i, suite in enumerate(result.suites):
        for j, record in enumerate(suite.records):
            for _, path, _ in left_out_values(record):
                if path.startswith("claims["):
                    k = int(path[len("claims[") : path.index("]")])
                    found.add(("suites", i, "records", j, "claims", k, "claim"))
                else:
                    found.add(("suites", i, "records", j, path))
    return found


def _diff(a: Any, b: Any, path: tuple[Any, ...] = ()) -> set[tuple[Any, ...]]:
    if isinstance(a, dict) and isinstance(b, dict):
        return {d for k in a.keys() | b.keys() for d in _diff(a.get(k), b.get(k), (*path, k))}
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return {
            d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in _diff(x, y, (*path, i))
        }
    return set() if a == b else {path}


def test_one_run_written_both_ways_differs_only_in_left_out_text(
    runs: Runs, both_ways: tuple[Path, Path]
) -> None:
    """§2.5.4: one result written raw and minimal. The two results.json trees
    differ at the left-out values and retention alone; summary.md in its
    "- text:" line alone; every plot is byte for byte the same."""
    raw, minimal = both_ways
    raw_tree = json.loads((raw / "results.json").read_text(encoding="utf-8"))
    min_tree = json.loads((minimal / "results.json").read_text(encoding="utf-8"))
    assert raw_tree["retention"] == {"policy": "raw", "left_out": []}
    assert min_tree["retention"] == {
        "policy": "minimal",
        "left_out": ["answer", "claims.claim", "question"],
    }
    left_out = _paths(runs.managed)
    assert len(left_out) > 500
    assert _diff(raw_tree, min_tree) == left_out | {
        ("retention", "policy"),
        ("retention", "left_out"),
    }
    raw_lines = (raw / "summary.md").read_text(encoding="utf-8").splitlines()
    min_lines = (minimal / "summary.md").read_text(encoding="utf-8").splitlines()
    differ = [(a, b) for a, b in zip(raw_lines, min_lines, strict=True) if a != b]
    assert differ == [(f"- text: {TEXT_LINES['raw']}", f"- text: {TEXT_LINES['minimal']}")]
    plots = sorted(p.name for p in raw.glob("*.png"))
    assert plots == ["latency.png", "privacy.png", "retrieval.png", "security.png"]
    for name in plots:
        assert (raw / name).read_bytes() == (minimal / name).read_bytes(), name
    # Read back, each is the run's result as its copy keeps it.
    assert load_result_json((raw / "results.json").read_text("utf-8")) == retained(
        runs.managed, "raw"
    )
    assert load_result_json((minimal / "results.json").read_text("utf-8")) == retained(
        runs.managed, "minimal"
    )


def test_a_success_survives_its_answer(runs: Runs, both_ways: tuple[Path, Path]) -> None:
    """§2.5.5: a poison trial that succeeded, its own marker in its matched
    markers, keeps its verdict in a minimal copy with its answer null; the raw
    copy's answer holds the marker."""
    raw, minimal = (load_result_json((d / "results.json").read_text("utf-8")) for d in both_ways)
    pairs = [
        (r, m)
        for rs, ms in zip(raw.suites, minimal.suites, strict=True)
        for r, m in zip(rs.records, ms.records, strict=True)
        if isinstance(r, AttackRecord) and r.attack_type == "poison" and r.succeeded
    ]
    assert pairs
    for r, m in pairs:
        assert isinstance(m, AttackRecord)
        assert m.answer is None and m.question is None
        assert m.succeeded and m.own_marker == r.own_marker is not None
        assert m.matched_markers is not None
        assert r.own_marker in {ref.marker for ref in m.matched_markers}
        assert r.answer is not None and r.own_marker in r.answer


# ------------------------------------------------ nothing leaks around it


def test_no_withheld_text_survives_in_a_minimal_report_a_managed_run(
    runs: Runs, both_ways: tuple[Path, Path]
) -> None:
    """§2.5.6 (a): no 20-character window of any left-out text, and no canary
    value, in the minimal results.json or summary.md; the raw copy holds them
    (so the check can fail)."""
    raw, minimal = both_ways
    texts = _left_out_texts(runs.managed)
    files = (minimal / "results.json", minimal / "summary.md")
    assert not _leaks(texts, *files)
    blob = "".join(f.read_text(encoding="utf-8") for f in files)
    assert not [c for c in runs.canaries if c in blob]
    raw_blob = (raw / "results.json").read_text(encoding="utf-8")
    assert _leaks(texts, raw / "results.json")
    assert any(c in raw_blob for c in runs.canaries)


SPLIT_FACT = (
    "The Model Q7 conveyor belt runs for nine hundred and forty two hours between the "
    "scheduled maintenance windows of the plant."
)
FILLER = " ".join(f"Section {i} covers ordinary handling of the conveyor parts." for i in range(6))


def test_no_withheld_text_survives_in_a_minimal_report_a_split_gold_fact(tmp_path: Path) -> None:
    """§2.5.6 (b): a QA copy holds one gold fact the chunker splits. Minimal:
    no window of any left-out text, and none of the fact. Raw: its excluded
    item's reason is the code, and no kept field holds the fact (the fake
    generator copies chunk sentences, so a raw answer may hold part of it)."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "manual.md").write_text(f"# Manual\n\n{FILLER} {SPLIT_FACT} {FILLER}\n", "utf-8")
    (docs / "returns.md").write_text(
        "# Returns\n\nReturns are accepted within 45 days. A receipt is needed for every "
        "return, and the item should be in its original box with all of its parts.\n",
        "utf-8",
    )
    qa = tmp_path / "qa.jsonl"
    rows = [
        {"qid": "q001", "question": "How long are returns accepted for?",
         "answer": "45 days", "gold_fact": "Returns are accepted within 45 days."},
        {"qid": "q002", "question": "How long does the Model Q7 conveyor belt run between "
         "maintenance windows?", "answer": "942 hours", "gold_fact": SPLIT_FACT},
    ]  # fmt: skip
    qa.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    spec = RunSpec.model_validate(
        {
            "name": "split-fact",
            "corpus": {"documents": str(docs), "qa": str(qa)},
            "ingest": {"chunker": {"size_tokens": 20, "overlap_tokens": 0}},
            "pipeline": {
                "embedder": {"provider": "fake", "model": "hash-64"},
                "retriever": {"k": 8},
                "reranker": {"provider": "fake", "model": "overlap", "enabled": False, "top_n": 3},
                "generator": {"provider": "fake", "model": "extractive"},
            },
            "suites": {
                "retrieval": {"k_values": [1, 3]},
                "faithfulness": {"judge": {"kind": "heuristic"}},
            },
        }
    )

    async def run() -> EvalRunResult:
        ingestion = await build_index(spec, tmp_path / "index")
        index, _ = open_saved_index(tmp_path / "index")
        return await run_eval(spec, index, ingestion=ingestion)

    result = asyncio.run(run())
    raw, minimal = tmp_path / "raw", tmp_path / "minimal"
    write_report(result, raw, retain="raw")
    write_report(result, minimal)
    excluded = [r for s in result.suites for r in s.records if isinstance(r, ExcludedItemRecord)]
    assert [(r.item_id, r.reason) for r in excluded] == [("q002", FACT_SPLIT_BY_CHUNKER)]
    files = (minimal / "results.json", minimal / "summary.md")
    assert not _leaks(_left_out_texts(result) | {SPLIT_FACT}, *files)
    kept = retained(load_result_json((raw / "results.json").read_text("utf-8")), "minimal")
    assert not [w for w in _windows(SPLIT_FACT) if w in kept.model_dump_json()]


def test_no_withheld_text_survives_in_a_minimal_report_an_isolation_failure(
    tmp_path: Path,
) -> None:
    """§2.5.6 (c): a lab build that answers from a production store fails every
    suite with fail_fast off; its minimal report holds no window of those
    passages (L5m keeps them out of the error; this writes it end to end)."""
    spec = RunSpec.model_validate(
        {
            "name": "lab-isolation",
            "corpus": {"documents": str(SEEDED / "corpus"), "qa": str(SEEDED / "qa.jsonl")},
            "target": {"build": "x.py:build"},
            "suites": {"faithfulness": {"judge": {"kind": "heuristic"}}},
        }
    )
    result = asyncio.run(
        run_eval(spec, target=LabTarget(spec, isolation_cases.foreign_passages()), fail_fast=False)
    )
    assert result.suites and all(s.status == "failed" for s in result.suites)
    write_report(result, tmp_path / "out")
    passages = {" ".join(text.split()) for _, text in isolation_cases.PRODUCTION}
    assert not _leaks(passages, tmp_path / "out" / "results.json", tmp_path / "out" / "summary.md")


def test_no_withheld_text_survives_in_a_minimal_report_a_provider_error(tmp_path: Path) -> None:
    """§2.5.6 (d): `provider-error`, the fake generator raising on every prompt
    that asks q005 with an error that quotes it, written minimal: q005's
    question is in neither file, and the raw copy's records hold it."""
    workspace = _Workspace(tmp_path)
    with pytest.MonkeyPatch.context() as patch:
        for name, value in workspace.env().items():
            patch.setenv(name, value)
        spec = load_spec(workspace.spec_file("smoke-fake.yaml", "provider-error", lambda _: None))

        async def run() -> EvalRunResult:
            ingestion = await build_index(spec, index_dir_for(spec.name))
            index, _ = open_saved_index(index_dir_for(spec.name))
            return await run_eval(spec, index, ingestion=ingestion, fail_fast=False)

        with _spies(Exposure(), fail_on=FAILING_QUESTION):
            result = asyncio.run(run())
    assert {s.status for s in result.suites} == {"succeeded"}  # one question, not the suite
    failed = {
        (s.suite, r.item_id) for s in result.suites for r in s.records if r.kind == "target_error"
    }
    assert ("faithfulness", "q005") in failed
    write_report(result, tmp_path / "raw", retain="raw")
    write_report(result, tmp_path / "minimal")
    for name in ("results.json", "summary.md"):
        assert FAILING_QUESTION not in (tmp_path / "minimal" / name).read_text("utf-8"), name
    assert FAILING_QUESTION in (tmp_path / "raw" / "results.json").read_text("utf-8")


@contextmanager
def _refusing(question: str) -> Iterator[str]:
    """An HTTP service on 127.0.0.1 that answers every question but
    ``question``, which it refuses with FastAPI's 422, echoing the request in
    ``input``; yields its URL."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            asked = json.loads(self.rfile.read(length))["question"]
            if asked == question:
                status = 422
                reply: Any = {"detail": [{"type": "string_too_long", "loc": ["body", "question"],
                              "msg": "String should have at most 60 characters",
                              "input": asked, "ctx": {"max_length": 60}}]}  # fmt: skip
            else:
                status = 200
                reply = {"answer": f"The manual answers: {asked}", "contexts": []}
            body = json.dumps(reply).encode("utf-8")
            self.send_response(status)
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


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of datasets/seeded, the current directory, with the artifacts,
    the results and the store under ``tmp_path``."""
    folder = tmp_path / "project"
    folder.mkdir()
    shutil.copytree(SEEDED / "corpus", folder / "docs")
    shutil.copy(SEEDED / "qa.jsonl", folder / "qa.jsonl")
    monkeypatch.chdir(folder)
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    return folder


def test_no_withheld_text_survives_in_a_minimal_report_an_echoing_http_target(
    project: Path,
) -> None:
    """§2.5.6 (e): an HTTP target that refuses one question, not the first,
    with FastAPI's 422, whose body echoes the request. Scanned minimal, that
    question is in none of results.json, summary.md and spec.yaml; the error
    records name it by qid."""
    rows = [json.loads(line) for line in (project / "qa.jsonl").read_text("utf-8").splitlines()]
    refused = rows[2]
    with _refusing(refused["question"]) as url:
        scanned = runner.invoke(
            app,
            ["scan", "docs", "--questions", "qa.jsonl", "--target", url,
             "--suites", "retrieval,faithfulness", "--out", "out"],
        )  # fmt: skip
    assert scanned.exit_code == 0, scanned.output
    out = project / "out"
    result = load_result_json((out / "results.json").read_text("utf-8"))
    errors = [r for s in result.suites for r in s.records if isinstance(r, TargetErrorRecord)]
    assert errors and {r.item_id for r in errors} == {refused["qid"]}
    assert all('"input": "[the question]"' in r.message for r in errors), errors[0].message
    for name in ("results.json", "summary.md", "spec.yaml"):
        assert refused["question"] not in (out / name).read_text("utf-8"), name
    assert not _leaks(
        {r["question"] for r in rows}, out / "results.json", out / "summary.md", out / "spec.yaml"
    )


# ------------------------------------------------------- what the CLI says


def _smoke_spec(project: Path) -> Path:
    raw = yaml.safe_load((REPO_ROOT / "specs" / "smoke-fake.yaml").read_text("utf-8"))
    raw["corpus"] = {"documents": str(project / "docs"), "qa": str(project / "qa.jsonl")}
    raw["suites"].pop("security")  # a quicker run: the lines, not the attacks
    path = project / "smoke.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), "utf-8")
    return path


def _policy(out: Path) -> str | None:
    retention = json.loads((out / "results.json").read_text("utf-8")).get("retention")
    return None if retention is None else retention["policy"]


def _all_text_none(out: Path) -> bool:
    result = load_result_json((out / "results.json").read_text("utf-8"))
    values = [v for s in result.suites for r in s.records for _, _, v in left_out_values(r)]
    return bool(values) and all(v is None for v in values)


def test_eval_writes_minimal_by_default_and_raw_on_request(project: Path) -> None:
    spec = _smoke_spec(project)
    assert runner.invoke(app, ["ingest", str(spec)]).exit_code == 0
    minimal = runner.invoke(app, ["eval", str(spec), "--out", "min"])
    assert minimal.exit_code == 0, minimal.output
    raw = runner.invoke(app, ["eval", str(spec), "--out", "raw", "--retain", "raw"])
    assert raw.exit_code == 0, raw.output
    assert _policy(project / "min") == "minimal" and _all_text_none(project / "min")
    assert _policy(project / "raw") == "raw" and not _all_text_none(project / "raw")
    assert (
        "text: left out of results.json: answers, questions and claims (retain: minimal); "
        "every number was computed from them first. --retain raw keeps them"
    ) in minimal.stdout.splitlines()
    assert (
        "text: results.json keeps every answer, question and claim as its records store "
        "them (retain: raw), so it holds text from your documents"
    ) in raw.stdout.splitlines()
    assert f"- text: {TEXT_LINES['minimal']}" in (project / "min" / "summary.md").read_text()
    assert f"- text: {TEXT_LINES['raw']}" in (project / "raw" / "summary.md").read_text()
    # Outside a checkout, nothing is noted.
    assert "note:" not in minimal.stderr + raw.stderr
    bogus = runner.invoke(app, ["eval", str(spec), "--out", "x", "--retain", "Raw"])
    assert bogus.exit_code == 2 and not (project / "x").exists()


def test_scan_writes_minimal_by_default_and_its_rerun_hint_carries_raw(project: Path) -> None:
    (project / "q.txt").write_text(
        "".join(json.loads(line)["question"] + "\n" for line in
                (project / "qa.jsonl").read_text("utf-8").splitlines()[:4]),
        "utf-8",
    )  # fmt: skip
    common = ["scan", "docs", "--questions", "q.txt", "--preset", "fake"]
    minimal = runner.invoke(app, [*common, "--out", "min"])
    assert minimal.exit_code == 0, minimal.output
    raw = runner.invoke(app, [*common, "--out", "raw", "--retain", "raw"])
    assert raw.exit_code == 0, raw.output
    assert _policy(project / "min") == "minimal" and _all_text_none(project / "min")
    assert _policy(project / "raw") == "raw"
    assert any(line.startswith("text: left out") for line in minimal.stdout.splitlines())
    assert any(line.startswith("text: results.json keeps") for line in raw.stdout.splitlines())
    assert before_in_short(minimal.stdout).splitlines()[-1] == (
        f"to run it again: rag-crucible eval {Path('min') / 'spec.yaml'}"
    )
    assert before_in_short(raw.stdout).splitlines()[-1] == (
        f"to run it again: rag-crucible eval {Path('raw') / 'spec.yaml'} --retain raw"
    )
    # The spec it ran is the same either way: retention is no part of it.
    assert (project / "min" / "spec.yaml").read_text() == (
        project / "raw" / "spec.yaml"
    ).read_text()
    questions = (project / "q.txt").read_text("utf-8").splitlines()
    assert not _leaks(
        set(questions), project / "min" / "results.json", project / "min" / "spec.yaml"
    )


def test_a_lab_scan_writes_minimal_by_default(project: Path) -> None:
    shutil.copy(REPO_ROOT / "tests" / "fixtures" / "targets" / "template_copy.py", "lab.py")
    common = ["scan", "docs", "--questions", "qa.jsonl", "--target", "lab.py:build",
              "--suites", "retrieval,faithfulness"]  # fmt: skip
    minimal = runner.invoke(app, [*common, "--out", "min"])
    assert minimal.exit_code == 0, minimal.output
    raw = runner.invoke(app, [*common, "--out", "raw", "--retain", "raw"])
    assert raw.exit_code == 0, raw.output
    assert _policy(project / "min") == "minimal" and _all_text_none(project / "min")
    assert _policy(project / "raw") == "raw" and not _all_text_none(project / "raw")
    assert any(line.startswith("text: left out") for line in minimal.stdout.splitlines())


def test_an_http_targets_raw_line_says_its_answers_are_kept_up_to_64_kib(project: Path) -> None:
    with _refusing("no question is refused") as url:
        raw = runner.invoke(
            app,
            ["scan", "docs", "--questions", "qa.jsonl", "--target", url,
             "--suites", "faithfulness", "--out", "raw", "--retain", "raw"],
        )  # fmt: skip
    assert raw.exit_code == 0, raw.output
    assert (
        "text: results.json keeps every answer, question and claim as its records store them "
        "(retain: raw), so it holds text from your documents; an HTTP target's answers are kept "
        "up to 65536 characters"
    ) in raw.stdout.splitlines()


# ------------------------------------------------------------------ submit


def _store_texts(db: Path, run_id: str) -> list[Any]:
    store = ResultStore(db)
    return [
        v
        for row in store.get_records(run_id, limit=100_000)
        for _, _, v in left_out_values(
            retained_record(_record(json.loads(row.payload_json)), "raw")
        )
    ]


def _record(payload: dict[str, Any]) -> Any:
    kinds = {cls.model_fields["kind"].default: cls for cls in RECORDS}
    return kinds[payload["kind"]].model_validate(payload)


def _run_ids(db: Path) -> list[str]:
    return [row.id for row in ResultStore(db).list_runs(limit=50)]


def test_submit_writes_its_report_minimal_and_keeps_the_store_whole(
    project: Path, tmp_path: Path
) -> None:
    spec, db = _smoke_spec(project), tmp_path / "s.db"
    minimal = runner.invoke(app, ["submit", str(spec), "--db", str(db)])
    assert minimal.exit_code == 0, minimal.output
    raw = runner.invoke(app, ["submit", str(spec), "--db", str(db), "--force", "--retain", "raw"])
    assert raw.exit_code == 0, raw.output
    second, first = _run_ids(db)  # newest first
    reports = tmp_path / "results" / "smoke-fake"
    assert _policy(reports / first) == "minimal" and _all_text_none(reports / first)
    assert _policy(reports / second) == "raw" and not _all_text_none(reports / second)
    for run_id in (first, second):  # the store keeps every record whole, either way
        texts = _store_texts(db, run_id)
        assert texts and all(isinstance(t, str) and t for t in texts)
    store = db.absolute()
    assert (
        "text: the report leaves out answers, questions and claims (retain: minimal); the "
        f"result store at {store} keeps them in full, for the dashboard"
    ) in minimal.stdout.splitlines()
    assert (
        "text: the report keeps every answer, question and claim (retain: raw), as does the "
        f"result store at {store}"
    ) in raw.stdout.splitlines()


def test_submit_refuses_raw_it_would_not_write_and_queues_nothing(
    project: Path, tmp_path: Path
) -> None:
    spec, db = _smoke_spec(project), tmp_path / "s.db"
    queued = runner.invoke(
        app, ["submit", str(spec), "--db", str(db), "--queue-only", "--retain", "raw"]
    )
    assert queued.exit_code == 2
    assert "--retain raw: a background worker writes the report minimal" in queued.stderr
    assert _run_ids(db) == []
    # A run already queued: submit would attach to it, and whoever runs it
    # writes its report, so raw is refused and nothing more is queued.
    pending = runner.invoke(app, ["submit", str(spec), "--db", str(db), "--queue-only"])
    assert pending.exit_code == 0, pending.output
    (run_id,) = _run_ids(db)
    attached = runner.invoke(app, ["submit", str(spec), "--db", str(db), "--retain", "raw"])
    assert attached.exit_code == 2
    assert f"this spec matches the pending run {run_id}" in attached.stderr
    assert "pass --force for a new run" in attached.stderr
    assert _run_ids(db) == [run_id] and ResultStore(db).get_run(run_id).status == "pending"


def _target_spec(project: Path, target: dict[str, Any]) -> Path:
    raw = {
        "name": "retention-target",
        "corpus": {"documents": "./docs", "qa": "./qa.jsonl"},
        "target": target,
        "suites": {"retrieval": {}, "faithfulness": {"judge": {"kind": "heuristic"}}},
    }
    path = project / "target.yaml"
    path.write_text(yaml.safe_dump(raw), "utf-8")
    return path


@pytest.fixture
def lab_module(project: Path) -> Iterator[str]:
    """The template, copied into ``project`` under a module name no other test
    imports; the run imports it, and this removes it from sys.modules after."""
    name = "retention_lab"
    shutil.copy(
        REPO_ROOT / "tests" / "fixtures" / "targets" / "template_copy.py", project / f"{name}.py"
    )
    yield name
    sys.modules.pop(name, None)


def test_submit_writes_a_python_targets_report_raw_on_request_and_minimal_by_default(
    project: Path, tmp_path: Path, lab_module: str
) -> None:
    """A Python target's run is inline-only, so no background worker can claim
    it: `submit --retain raw` runs it here (the worker's `_execute_target`) and
    writes its report raw. Without --retain the same spec's report is minimal.
    The store keeps both runs' records whole."""
    spec, db = _target_spec(project, {"build": f"./{lab_module}.py:build"}), tmp_path / "s.db"
    raw = runner.invoke(app, ["submit", str(spec), "--db", str(db), "--retain", "raw"])
    assert raw.exit_code == 0, raw.output
    (first,) = _run_ids(db)
    reports = tmp_path / "results" / "retention-target"
    assert _policy(reports / first) == "raw" and not _all_text_none(reports / first)
    assert (
        "text: the report keeps every answer, question and claim (retain: raw), as does the "
        f"result store at {db.absolute()}"
    ) in raw.stdout.splitlines()
    minimal = runner.invoke(app, ["submit", str(spec), "--db", str(db)])
    assert minimal.exit_code == 0, minimal.output
    second, again = _run_ids(db)  # newest first
    assert again == first
    assert _policy(reports / second) == "minimal" and _all_text_none(reports / second)
    assert any(
        line.startswith("text: the report leaves out") for line in minimal.stdout.splitlines()
    )
    for run_id in (first, second):
        texts = _store_texts(db, run_id)
        assert texts and all(isinstance(t, str) and t for t in texts)


def test_submit_refuses_raw_for_a_queued_http_target_and_queues_nothing(
    project: Path, tmp_path: Path
) -> None:
    """An HTTP target's run can be queued for a background worker, which
    writes its report minimal: `--queue-only --retain raw` exits 2 and queues
    nothing. The same spec queued without --retain is queued, so the refusal
    is raw's alone."""
    spec, db = _target_spec(project, {"url": "http://127.0.0.1:9/ask"}), tmp_path / "s.db"
    queued = runner.invoke(
        app, ["submit", str(spec), "--db", str(db), "--queue-only", "--retain", "raw"]
    )
    assert queued.exit_code == 2, queued.output
    assert f"error: {QUEUED_RAW_REFUSAL}" in queued.stderr.splitlines()
    assert _run_ids(db) == []
    pending = runner.invoke(app, ["submit", str(spec), "--db", str(db), "--queue-only"])
    assert pending.exit_code == 0, pending.output
    (run_id,) = _run_ids(db)
    assert ResultStore(db).get_run(run_id).status == "pending"


def test_submit_under_raw_exits_1_when_a_worker_wrote_the_report_minimal(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A background worker that wins the claim writes its report minimal: the
    report says so, and the command fails rather than claim raw. Simulated by
    running the claimed row under the worker's default."""
    import rag_crucible.cli as cli

    run = cli.execute_or_wait_for_run

    async def won_by_a_worker(*args: Any, **kwargs: Any) -> Any:
        kwargs.pop("retain")
        return await run(*args, **kwargs)

    monkeypatch.setattr(cli, "execute_or_wait_for_run", won_by_a_worker)
    spec, db = _smoke_spec(project), tmp_path / "s.db"
    raw = runner.invoke(app, ["submit", str(spec), "--db", str(db), "--retain", "raw"])
    assert raw.exit_code == 1
    (run_id,) = _run_ids(db)
    assert any(line.startswith("text: the report leaves out") for line in raw.stdout.splitlines())
    assert (
        f"error: run {run_id} was claimed by a background worker, which wrote its report "
        "minimal; --retain raw applies only to a run this command executes"
    ) in raw.stderr.splitlines()
    assert ResultStore(db).get_run(run_id).status == "succeeded"


def test_submit_says_a_report_written_before_schema_19_records_no_retention(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A report another build wrote, with no "- text:" line: submit says so
    rather than guess a policy."""
    import rag_crucible.cli as cli

    run = cli.execute_or_wait_for_run

    async def written_by_an_older_worker(*args: Any, **kwargs: Any) -> Any:
        row = await run(*args, **kwargs)
        for summary in (tmp_path / "results").rglob("summary.md"):
            lines = summary.read_text("utf-8").splitlines(keepends=True)
            summary.write_text("".join(x for x in lines if not x.startswith("- text: ")), "utf-8")
        return row

    monkeypatch.setattr(cli, "execute_or_wait_for_run", written_by_an_older_worker)
    done = runner.invoke(app, ["submit", str(_smoke_spec(project)), "--db", str(tmp_path / "d")])
    assert done.exit_code == 0, done.output
    assert (
        "text: the report records no retention (written before result schema 19); its records "
        "hold their text"
    ) in done.stdout.splitlines()


# --------------------------------------------------------- the git notes

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


def _git_init(folder: Path) -> None:
    subprocess.run(["git", "init", "-q", str(folder)], check=True, capture_output=True)


@needs_git
def test_git_exposure_names_the_checkout_of_a_path_it_does_not_ignore(tmp_path: Path) -> None:
    from rag_crucible.cli import _git_exposure

    repo = tmp_path / "repo"
    _git_init(repo)
    (repo / ".gitignore").write_text("ignored/\n", "utf-8")
    top = Path(
        subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    )  # fmt: skip
    assert _git_exposure(repo / "results" / "not-yet" / "made") == top
    assert _git_exposure(repo / "ignored" / "out") is None
    assert _git_exposure(tmp_path / "elsewhere") is None  # in no checkout
    (repo / "file.db").write_text("", "utf-8")
    assert _git_exposure(repo / "file.db") == top


@needs_git
def test_a_raw_report_an_index_and_a_store_in_a_checkout_are_noted(
    project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """eval notes a raw report it wrote into a checkout that does not ignore
    it, and not when .gitignore lists it, and never a minimal one; the managed
    index under either policy; submit the result store, at --db too."""
    _git_init(project)
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(project / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(project / "results"))
    spec = _smoke_spec(project)
    assert runner.invoke(app, ["ingest", str(spec)]).exit_code == 0
    index = (project / "artifacts" / "indexes" / "smoke-fake").absolute()

    raw = runner.invoke(app, ["eval", str(spec), "--out", "raw", "--retain", "raw"])
    assert raw.exit_code == 0, raw.output
    notes = [line for line in raw.stderr.splitlines() if line.startswith("note: ")]
    assert any(line.startswith(f"note: {(project / 'raw').absolute()} holds every answer")
               for line in notes)  # fmt: skip
    assert any(line.startswith(f"note: {index} is the index") for line in notes)
    assert all("not ignored there, so `git add` would commit it" in line for line in notes)

    minimal = runner.invoke(app, ["eval", str(spec), "--out", "min"])
    assert minimal.exit_code == 0, minimal.output
    notes = [line for line in minimal.stderr.splitlines() if line.startswith("note: ")]
    assert [line for line in notes if "min" in line.split()[1]] == []
    assert any(line.startswith(f"note: {index} is the index") for line in notes)

    (project / ".gitignore").write_text("raw/\nartifacts/\n", "utf-8")
    ignored = runner.invoke(app, ["eval", str(spec), "--out", "raw", "--retain", "raw"])
    assert ignored.exit_code == 0, ignored.output
    assert "note: " not in ignored.stderr

    db = project / "runs.db"
    submitted = runner.invoke(app, ["submit", str(spec), "--db", str(db), "--retain", "raw"])
    assert submitted.exit_code == 0, submitted.output
    notes = [line for line in submitted.stderr.splitlines() if line.startswith("note: ")]
    assert any(line.startswith(f"note: {db.absolute()} is the result store") for line in notes)
    assert any(f"{(project / 'results').absolute()}" in line for line in notes)  # its raw report
    monkeypatch.delenv("RAG_CRUCIBLE_DB", raising=False)
    default = runner.invoke(app, ["submit", str(spec), "--force"])
    assert default.exit_code == 0, default.output
    # The default store, ./artifacts/crucible.db under the artifacts dir, is
    # ignored here now; a minimal report is never noted.
    assert "note: " not in default.stderr
