"""CLI smoke tests: ingest + query through Typer, exit codes and output."""

from __future__ import annotations

import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

import rag_crucible.cli as cli_module
from rag_crucible.cli import app
from rag_crucible.config import (
    BaselinePolicy,
    ChunkerConfig,
    MetricPolicy,
    MetricRegression,
    PolicyConfig,
    RetrievalSuiteConfig,
    RunSpec,
    SuitesConfig,
    load_spec,
)
from rag_crucible.eval.types import AttackRecord, EvalRunResult, Metric, SuiteResult
from rag_crucible.label import label_qid, propose_passages
from rag_crucible.pipeline import RagPipeline
from rag_crucible.providers.errors import ProviderTransientError
from rag_crucible.qa import load_qa
from rag_crucible.runner import STORE_SCHEMA_VERSION, ResultStore

from ..conftest import TINY_DOCS, make_fake_spec, make_questionless_spec
from .test_eval_e2e import _eval_spec

runner = CliRunner()


@pytest.fixture
def spec_file(tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)  # artifacts/ lands in the test sandbox
    spec = make_fake_spec(tiny_corpus, name="cli-smoke")
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    return path


def test_ingest_then_query(spec_file: Path) -> None:
    result = runner.invoke(app, ["ingest", str(spec_file)])
    assert result.exit_code == 0, result.output
    assert "chunks" in result.output
    assert "filter dedup" in result.output
    assert (Path("artifacts/indexes/cli-smoke") / "ingest-report.json").is_file()

    again = runner.invoke(app, ["ingest", str(spec_file)])
    assert again.exit_code == 0
    assert "up to date" in again.output

    query = runner.invoke(
        app, ["query", str(spec_file), "What is the battery life of the Widget X1?"]
    )
    assert query.exit_code == 0, query.output
    assert "A:" in query.output
    assert "Citations:" in query.output
    assert "Timings (ms):" in query.output


def test_ingest_rebuilds_when_document_content_changes(spec_file: Path) -> None:
    first = runner.invoke(app, ["ingest", str(spec_file)])
    assert first.exit_code == 0, first.output
    spec = load_spec(spec_file)
    before = spec.ingest_fingerprint()
    document = spec.corpus.documents / "products" / "widget-spec.md"
    document.write_text(document.read_text(encoding="utf-8") + "\nUpdated.\n", encoding="utf-8")

    second = runner.invoke(app, ["ingest", str(spec_file)])

    assert second.exit_code == 0, second.output
    assert "up to date" not in second.output
    assert load_spec(spec_file).ingest_fingerprint() != before


def test_ingest_refuses_destructive_filter_share(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    duplicate = tiny_corpus / "products" / "widget-copy.md"
    duplicate.write_text(
        (tiny_corpus / "products" / "widget-spec.md").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    spec = make_fake_spec(tiny_corpus, name="drop-threshold")
    raw = spec.model_dump(mode="json")
    raw["ingest"]["max_filter_drop_rate"] = 0.2
    path = tmp_path / "threshold.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    result = runner.invoke(app, ["ingest", str(path)])

    assert result.exit_code == 1
    assert "1/4 documents" in result.output
    assert "exceeding ingest.max_filter_drop_rate=20.0%" in result.output


def test_query_without_index_is_actionable(spec_file: Path) -> None:
    result = runner.invoke(app, ["query", str(spec_file), "anything"])
    assert result.exit_code == 2
    assert "rag-crucible ingest" in result.output


def _spec_yaml(spec: RunSpec, path: Path) -> Path:
    path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    return path


def _errors(output: str) -> list[str]:
    return [line for line in output.splitlines() if line.startswith("error:")]


def test_validate_refuses_what_eval_refuses_with_the_same_line(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    unknown_key = tmp_path / "unknown-key.yaml"
    unknown_key.write_text("name: x\nbogus_key: 1\n", encoding="utf-8")
    refused = [
        unknown_key,  # the schema
        _spec_yaml(make_fake_spec(tiny_corpus, name="no-suites"), tmp_path / "no-suites.yaml"),
        _spec_yaml(make_questionless_spec(tiny_corpus), tmp_path / "no-questions.yaml"),
        _spec_yaml(  # a policy rule on a metric name the catalog does not hold
            _eval_spec(tiny_corpus, tmp_path, name="bad-selector").model_copy(
                update={
                    "policy": PolicyConfig(
                        metrics=(MetricPolicy(suite="retrieval", metric="recal@5", min_n=1),)
                    )
                }
            ),
            tmp_path / "bad-selector.yaml",
        ),
    ]
    for path in refused:
        validated = runner.invoke(app, ["validate", str(path)])
        evaluated = runner.invoke(app, ["eval", str(path), "--out", str(tmp_path / "out")])
        assert validated.exit_code == 2, validated.output
        assert evaluated.exit_code == 2, evaluated.output
        assert validated.output == evaluated.output
        assert _errors(validated.output), path.name
    assert not (tmp_path / "artifacts").exists()
    assert not (tmp_path / "out").exists()


def test_validate_passes_a_spec_eval_runs_and_builds_no_provider(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    spec_path = _spec_yaml(
        _eval_spec(tiny_corpus, tmp_path, name="cli-validate"), tmp_path / "s.yaml"
    )

    # No index yet: said, and not refused, since `ingest` is what builds one.
    before = runner.invoke(app, ["validate", str(spec_path)])
    assert before.exit_code == 0, before.output
    assert "retrieval: run" in before.output
    assert "faithfulness: run" in before.output
    assert "security" not in before.output  # not configured, so not listed
    assert "index: none saved at" in before.output
    assert not (tmp_path / "artifacts").exists()

    assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    assert runner.invoke(app, ["eval", str(spec_path), "--out", "out"]).exit_code == 0

    # With every provider's constructor failing, `eval` cannot run and
    # `validate` still passes: it builds none.
    from rag_crucible.providers import fake

    def built(*args: object, **kwargs: object) -> None:
        raise AssertionError("a provider was built")

    for provider in (fake.FakeEmbedder, fake.FakeReranker, fake.FakeGenerator):
        monkeypatch.setattr(provider, "__init__", built)
    assert runner.invoke(app, ["eval", str(spec_path), "--out", "out2"]).exit_code != 0
    after = runner.invoke(app, ["validate", str(spec_path)])
    assert after.exit_code == 0, after.output
    assert "matches this spec's ingest fingerprint" in after.output


def test_validate_refuses_a_stale_index_with_evals_line(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    built = _eval_spec(tiny_corpus, tmp_path, name="cli-stale")
    assert (
        runner.invoke(app, ["ingest", str(_spec_yaml(built, tmp_path / "a.yaml"))]).exit_code == 0
    )
    rechunked = built.model_copy(
        update={
            "ingest": built.ingest.model_copy(
                update={"chunker": ChunkerConfig(size_tokens=40, overlap_tokens=10)}
            )
        }
    )
    path = _spec_yaml(rechunked, tmp_path / "b.yaml")
    validated = runner.invoke(app, ["validate", str(path)])
    evaluated = runner.invoke(app, ["eval", str(path), "--out", "out"])
    assert validated.exit_code == 2, validated.output
    assert evaluated.exit_code == 2, evaluated.output
    assert "built from a different ingest configuration" in validated.output
    assert _errors(validated.output) == _errors(evaluated.output)


def test_validate_takes_evals_out_for_a_baseline_the_default_folder_holds(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The committed result as the baseline, and CI writing its run elsewhere:
    whether the baseline is the file the run writes depends on ``--out``, so
    ``validate`` takes the one ``eval`` will be given."""
    monkeypatch.chdir(tmp_path)
    plain = _eval_spec(tiny_corpus, tmp_path, name="cli-validate-out")
    spec_path = _spec_yaml(plain, tmp_path / "plain.yaml")
    assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    assert runner.invoke(app, ["eval", str(spec_path)]).exit_code == 0
    committed = tmp_path / "results" / plain.name / "results.json"
    gated = _spec_yaml(
        plain.model_copy(
            update={
                "policy": PolicyConfig(
                    baseline=BaselinePolicy(
                        result=committed,
                        metrics=(
                            MetricRegression(
                                suite="retrieval",
                                metric="mrr",
                                variant="rerank=on",
                                max_decrease=0.5,
                            ),
                        ),
                    )
                )
            }
        ),
        tmp_path / "gated.yaml",
    )

    # The default folder is the baseline's own: refused, as a bare `eval` refuses it.
    validated = runner.invoke(app, ["validate", str(gated)])
    evaluated = runner.invoke(app, ["eval", str(gated)])
    assert validated.exit_code == 2, validated.output
    assert evaluated.exit_code == 2, evaluated.output
    assert "is the file this run writes" in validated.output
    assert _errors(validated.output) == _errors(evaluated.output)

    # Another --out: `eval` runs the spec, so `validate` passes it, and writes nothing there.
    validated = runner.invoke(app, ["validate", str(gated), "--out", "ci-out"])
    assert validated.exit_code == 0, validated.output
    assert not (tmp_path / "ci-out").exists()
    evaluated = runner.invoke(app, ["eval", str(gated), "--out", "ci-out"])
    assert evaluated.exit_code == 0, evaluated.output
    assert "policy PASS" in evaluated.output


def test_validate_refuses_an_index_without_its_audit_with_evals_line(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-validate-audit")
    path = _spec_yaml(spec, tmp_path / "s.yaml")
    assert runner.invoke(app, ["ingest", str(path)]).exit_code == 0
    (report,) = (tmp_path / "artifacts").rglob("ingest-report.json")
    report.unlink()

    validated = runner.invoke(app, ["validate", str(path)])
    evaluated = runner.invoke(app, ["eval", str(path), "--out", "out"])

    assert validated.exit_code == 2, validated.output
    assert evaluated.exit_code == 2, evaluated.output
    assert "has no ingestion audit" in validated.output
    assert _errors(validated.output) == _errors(evaluated.output)


@pytest.mark.parametrize(
    "broken",
    [
        {"corpus": {"documents": 5}},
        {"corpus": {"documents": ["a", "b"]}},
        {"corpus": {"qa": 5}},
        {"suites": {"faithfulness": {"judge": {"cache": 7}}}},
        {"policy": {"baseline": {"result": 5, "metrics": []}}},
    ],
    ids=["documents-number", "documents-list", "qa-number", "judge-cache", "baseline-result"],
)
def test_a_path_that_is_not_a_string_is_an_invalid_spec_and_no_traceback(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: dict[str, Any]
) -> None:
    monkeypatch.chdir(tmp_path)
    raw: dict[str, Any] = {
        "name": "cli-not-a-path",
        "corpus": {"documents": str(tiny_corpus)},
        "suites": {"retrieval": {"k_values": [1]}},
    }
    for key, value in broken.items():
        raw[key] = {**raw.get(key, {}), **value}
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    for command in (["validate", str(path)], ["eval", str(path), "--out", "out"]):
        result = runner.invoke(app, command)
        assert result.exit_code == 2, result.output
        assert not isinstance(result.exception, TypeError)
        assert _errors(result.output)[0].startswith("error: invalid spec"), result.output


def test_a_spec_that_is_not_utf8_text_is_refused_and_no_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "latin1.yaml"
    path.write_bytes("name: caf\u00e9\n".encode("latin-1"))

    for command in (["validate", str(path)], ["eval", str(path), "--out", "out"]):
        result = runner.invoke(app, command)
        assert result.exit_code == 2, result.output
        assert "is not UTF-8 text" in result.output


def test_validate_notes_a_policy_rule_on_a_suite_a_connected_target_skips(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``eval`` runs such a spec and fails the rule when the run is done, so
    ``validate`` does not refuse it; it says the rule cannot pass."""
    monkeypatch.chdir(tmp_path)
    qa = _eval_spec(tiny_corpus, tmp_path).corpus.qa
    raw: dict[str, Any] = {
        "name": "cli-validate-skipped-rule",
        "seed": 1,
        "corpus": {"documents": str(tiny_corpus), "qa": str(qa)},
        "target": {"answer": "not_written.py:entry"},
        "suites": {"retrieval": {"k_values": [1, 3]}, "security": {}},
        "policy": {
            "metrics": [
                {"suite": "security", "metric": "poison_compromise_rate", "max_value": 0.1},
                {"suite": "retrieval", "metric": "mrr", "min_value": 0.1},
            ]
        },
    }
    path = tmp_path / "connected.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    connected = runner.invoke(app, ["validate", str(path)])
    assert connected.exit_code == 0, connected.output
    notes = [line for line in connected.output.splitlines() if line.startswith("note:")]
    assert len(notes) == 1
    assert "security/poison_compromise_rate fails every run" in notes[0]

    raw["target"] = {"build": "not_written.py:entry"}  # a lab target runs the suite
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    lab = runner.invoke(app, ["validate", str(path)])
    assert lab.exit_code == 0, lab.output
    assert "note:" not in lab.output


@pytest.mark.parametrize(
    ("kind", "skipped"), [("build", False), ("answer", True)], ids=["lab", "connected"]
)
def test_validate_neither_reads_nor_imports_a_target(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, skipped: bool
) -> None:
    monkeypatch.chdir(tmp_path)
    qa = _eval_spec(tiny_corpus, tmp_path).corpus.qa
    spec_path = tmp_path / "target.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "name": "cli-validate-target",
                "seed": 1,
                "corpus": {"documents": str(tiny_corpus), "qa": str(qa)},
                # A file that does not exist: reading or importing it would fail.
                "target": {kind: "not_written.py:entry"},
                "suites": {"retrieval": {"k_values": [1, 3]}, "security": {}},
            }
        ),
        encoding="utf-8",
    )
    result = runner.invoke(app, ["validate", str(spec_path)])
    assert result.exit_code == 0, result.output
    assert "retrieval: run" in result.output
    security = "security: skipped (a connected target" if skipped else "security: run"
    assert security in result.output
    assert "index: none here (a target keeps its own)" in result.output
    assert not (tmp_path / "artifacts").exists()


def test_every_shipped_spec_whose_corpus_is_committed_validates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No saved index of the developer's is read: a stale one would be refused.
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.chdir(tmp_path)
    specs_dir = Path(__file__).resolve().parents[2] / "specs"
    validated = []
    for spec_path in sorted(specs_dir.glob("*.yaml")):
        corpus = (yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}).get("corpus", {})
        paths = [spec_path.parent / corpus[key] for key in ("documents", "qa") if key in corpus]
        if not all(path.exists() for path in paths):
            continue  # a dataset that is downloaded, not committed (SciFact)
        result = runner.invoke(app, ["validate", str(spec_path)])
        assert result.exit_code == 0, f"{spec_path.name}:\n{result.output}"
        assert "suites:" in result.output
        validated.append(spec_path.stem)
    assert {"smoke-fake", "demo", "hosted-openai", "target-lab"} <= set(validated)
    assert not (tmp_path / "artifacts").exists()
    assert not (tmp_path / "results").exists()


def test_invalid_spec_fails_with_field_name(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nbogus_key: 1\n", encoding="utf-8")
    result = runner.invoke(app, ["ingest", str(bad)])
    assert result.exit_code == 2
    assert "bogus_key" in result.output


def test_submit_completes_run_and_writes_db_and_report(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-submit")
    spec_path = tmp_path / "submit.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    db_path = tmp_path / "crucible.db"

    def unread(self: ResultStore, run_id: str) -> None:
        raise AssertionError("a spec with no policy reads no result back")

    # A worker of another version may have stored rows this one cannot read.
    monkeypatch.setattr(ResultStore, "get_results", unread)
    submitted = runner.invoke(app, ["submit", str(spec_path), "--db", str(db_path)])
    assert submitted.exit_code == 0, submitted.output
    assert "running evaluation" in submitted.output
    assert "succeeded" in submitted.output

    rows = ResultStore(db_path).list_runs()
    assert len(rows) == 1 and rows[0].status == "succeeded"
    report_dir = tmp_path / "results" / spec.name / rows[0].id
    assert (report_dir / "results.json").is_file()
    assert (report_dir / "summary.md").is_file()


def test_submit_queue_only_returns_with_pending_run(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-queued")
    spec_path = tmp_path / "queued.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    db_path = tmp_path / "queued.db"

    submitted = runner.invoke(
        app,
        ["submit", str(spec_path), "--queue-only", "--db", str(db_path)],
    )
    assert submitted.exit_code == 0, submitted.output
    assert "a `rag-crucible worker` must process this run" in submitted.output
    assert "does not enforce it" not in submitted.output  # no policy, no note
    rows = ResultStore(db_path).list_runs()
    assert len(rows) == 1 and rows[0].status == "pending"
    assert not (tmp_path / "results" / spec.name / rows[0].id).exists()


def _policy_spec_file(tiny_corpus: Path, tmp_path: Path, name: str) -> Path:
    """A spec whose one gate no run can pass: recall@5 is at most 1."""
    spec = _eval_spec(tiny_corpus, tmp_path, name=name)
    raw = spec.model_dump(mode="json")
    raw["policy"] = {
        "metrics": [
            {"suite": "retrieval", "metric": "recall@5", "variant": "rerank=on", "min_value": 2.0}
        ]
    }
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def _verdicts(report: Path) -> dict[str, Any]:
    """The policy's verdicts a report's results.json holds."""
    raw = json.loads((report / "results.json").read_text(encoding="utf-8"))
    recorded: dict[str, Any] = raw["policy_verdicts"]
    return recorded


def test_submit_enforces_the_policy_on_the_stored_result_after_the_report(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run succeeds and is stored with its report; the gate then fails
    the command, as `eval`'s does, with the stderr line that tells it from a
    failed run."""
    monkeypatch.chdir(tmp_path)
    spec_path = _policy_spec_file(tiny_corpus, tmp_path, "cli-submit-policy")
    db_path = tmp_path / "policy.db"

    submitted = runner.invoke(app, ["submit", str(spec_path), "--db", str(db_path)])

    assert submitted.exit_code == 1, submitted.output
    lines = submitted.stdout.splitlines()
    fail = next(i for i, line in enumerate(lines) if line.startswith("policy FAIL: "))
    assert lines.index("succeeded") < fail
    assert any(line.startswith("report: ") for line in lines[:fail])
    assert lines[fail].startswith("policy FAIL: retrieval/recall@5 [rerank=on]: 1.0000 (")
    assert lines[fail].endswith("; value 1 is below min_value 2")
    assert "error: 1 configured policy gate(s) failed" in submitted.stderr.splitlines()
    (row,) = ResultStore(db_path).list_runs()
    assert row.status == "succeeded"
    # The report holds the line printed from the store's copy of the metrics.
    (gate,) = _verdicts(tmp_path / "results" / "cli-submit-policy" / row.id)["gates"]
    assert (gate["outcome"], f"policy FAIL: {gate['line']}") == ("failed", lines[fail])


def test_submit_compares_the_stored_result_with_a_pinned_baseline(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An inline submit runs the baseline's regressions too, over the metrics
    the store holds and the corpus digests its stored spec records; a
    baseline it cannot read fails the command after the run is stored."""
    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-submit-baseline")
    plain = tmp_path / "plain.yaml"
    plain.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    assert runner.invoke(app, ["ingest", str(plain)]).exit_code == 0
    assert runner.invoke(app, ["eval", str(plain), "--out", "baseline"]).exit_code == 0
    raw = spec.model_dump(mode="json")
    rule = {"suite": "retrieval", "metric": "recall@5", "variant": "rerank=on", "max_decrease": 0}
    raw["policy"] = {"baseline": {"result": "baseline/results.json", "metrics": [rule]}}
    gated = tmp_path / "gated.yaml"
    gated.write_text(yaml.safe_dump(raw), encoding="utf-8")
    db = str(tmp_path / "baseline.db")

    compared = runner.invoke(app, ["submit", str(gated), "--db", db])

    assert compared.exit_code == 0, compared.output
    assert re.search(
        r"^policy PASS: retrieval/recall@5 \[rerank=on\]: candidate 1\.0000 \(3/3, .+\), "
        r"baseline 1\.0000 \(3/3, .+\), delta \+0\.0000$",
        compared.stdout,
        re.MULTILINE,
    ), compared.stdout

    (tmp_path / "baseline" / "results.json").write_text("not json", encoding="utf-8")
    unread = runner.invoke(app, ["submit", str(gated), "--db", db])

    assert unread.exit_code == 1, unread.output
    assert "succeeded" in unread.stdout.splitlines()
    (line,) = [line for line in unread.stderr.splitlines() if "policy baseline" in line]
    assert line.startswith("error: invalid policy baseline: ")
    assert line.endswith("is not a result this build reads: it is not JSON")


def test_submit_attached_to_a_queued_run_reads_its_own_copy_of_the_baseline(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned baseline is named by its digest in the run identity, so a spec
    copied to another folder with its baseline is a duplicate of the queued
    one, and `submit` attaches to that run. The stored spec records the first
    folder's path; with that folder gone, the policy read it there and exited
    1 with `cannot read`, though this command had pinned the same bytes."""
    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-attach-baseline")
    plain = tmp_path / "plain.yaml"
    plain.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    assert runner.invoke(app, ["ingest", str(plain)]).exit_code == 0
    assert runner.invoke(app, ["eval", str(plain), "--out", "first-run"]).exit_code == 0
    raw = spec.model_dump(mode="json")
    rule = {"suite": "retrieval", "metric": "recall@5", "variant": "rerank=on", "max_decrease": 0}
    raw["policy"] = {"baseline": {"result": "base.json", "metrics": [rule]}}
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "base.json").write_bytes(
            (tmp_path / "first-run" / "results.json").read_bytes()
        )
        (tmp_path / folder / "spec.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    db = str(tmp_path / "attach.db")
    queued = runner.invoke(app, ["submit", "a/spec.yaml", "--queue-only", "--db", db])
    assert queued.exit_code == 0, queued.output
    (tmp_path / "a" / "base.json").unlink()

    attached = runner.invoke(app, ["submit", "b/spec.yaml", "--db", db])

    assert attached.exit_code == 0, attached.output
    assert "attaching to existing pending run" in attached.output
    assert len(ResultStore(Path(db)).list_runs()) == 1
    (line,) = [line for line in attached.stdout.splitlines() if line.startswith("policy ")]
    assert line.startswith("policy PASS: retrieval/recall@5 [rerank=on]: candidate ")
    assert "invalid policy baseline" not in attached.stderr
    # The report is the queued run's, judged by the spec that queued it, whose
    # copy is gone: it says so, and not that the rule passed.
    (row,) = ResultStore(Path(db)).list_runs()
    recorded = _verdicts(tmp_path / "results" / "cli-attach-baseline" / row.id)
    assert [gate["outcome"] for gate in recorded["gates"]] == ["not_compared"]
    assert "cannot read " in recorded["baseline_error"]


def test_submit_queue_only_says_a_worker_does_not_enforce_the_policy(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    spec_path = _policy_spec_file(tiny_corpus, tmp_path, "cli-queued-policy")
    db_path = tmp_path / "queued.db"

    queued = runner.invoke(app, ["submit", str(spec_path), "--queue-only", "--db", str(db_path)])

    assert queued.exit_code == 0, queued.output
    assert (
        "note: a worker records the verdict on each rule of this spec's policy but does not "
        "enforce it; once the run is done, `rag-crucible check` on its results.json does, given "
        "this spec as --policy"
    ) in queued.stderr.splitlines()
    assert "policy " not in queued.stdout


def test_a_worker_records_a_failed_gate_in_the_report_of_a_run_that_succeeds(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gate says how good the run's numbers are, not whether it ran: the
    row is succeeded, the worker exits 0 and its report holds the verdict
    `check` prints over it."""
    monkeypatch.chdir(tmp_path)
    spec_path = _policy_spec_file(tiny_corpus, tmp_path, "cli-worker-verdict")
    db = str(tmp_path / "worker.db")
    queued = runner.invoke(app, ["submit", str(spec_path), "--queue-only", "--db", db])
    assert queued.exit_code == 0, queued.output

    worked = runner.invoke(app, ["worker", "--once", "--db", db])

    assert worked.exit_code == 0, worked.output
    (row,) = ResultStore(Path(db)).list_runs()
    assert row.status == "succeeded"
    report = tmp_path / "results" / "cli-worker-verdict" / row.id
    (gate,) = _verdicts(report)["gates"]
    assert gate["outcome"] == "failed"
    assert "The run fails its `policy`: 1 failed." in (report / "summary.md").read_text(
        encoding="utf-8"
    )
    checked = runner.invoke(
        app, ["check", str(report / "results.json"), "--policy", str(spec_path)]
    )
    assert checked.exit_code == 1
    assert checked.stdout.splitlines() == [f"policy FAIL: {gate['line']}"]


def test_submit_refuses_a_baseline_that_changed_after_the_spec_was_loaded(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading the spec pinned the baseline's bytes; an edit before the run
    is queued (during the disclosure, say) is refused with one error line,
    and nothing is queued."""
    monkeypatch.chdir(tmp_path)
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}", encoding="utf-8")
    raw = _eval_spec(tiny_corpus, tmp_path, name="cli-edited-baseline").model_dump(mode="json")
    rule = {"suite": "retrieval", "metric": "recall@5", "variant": "rerank=on", "max_decrease": 0}
    raw["policy"] = {"baseline": {"result": "baseline.json", "metrics": [rule]}}
    spec_path = tmp_path / "edited.yaml"
    spec_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    db_path = tmp_path / "edited.db"
    queue = ResultStore.submit_run

    def edit_then_queue(self: ResultStore, spec: RunSpec, *, force: bool = False) -> str:
        baseline.write_text("edited", encoding="utf-8")
        return queue(self, spec, force=force)

    monkeypatch.setattr(ResultStore, "submit_run", edit_then_queue)
    queued = runner.invoke(app, ["submit", str(spec_path), "--queue-only", "--db", str(db_path)])

    assert queued.exit_code == 2, queued.output
    assert queued.exception is None or isinstance(queued.exception, SystemExit)
    (line,) = [line for line in queued.stderr.splitlines() if line.startswith("error: ")]
    assert line.startswith(
        "error: policy.baseline.result does not hold the bytes policy.baseline.sha256 pins: "
    )
    assert line.endswith("; nothing was queued")
    assert ResultStore(db_path).list_runs() == []


def test_submit_refuses_a_baseline_removed_after_the_spec_was_loaded(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As an edited one is: one error line and nothing queued. It ended in a
    traceback, since only other bytes raised the error `submit` catches."""
    monkeypatch.chdir(tmp_path)
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}", encoding="utf-8")
    raw = _eval_spec(tiny_corpus, tmp_path, name="cli-removed-baseline").model_dump(mode="json")
    rule = {"suite": "retrieval", "metric": "recall@5", "variant": "rerank=on", "max_decrease": 0}
    raw["policy"] = {"baseline": {"result": "baseline.json", "metrics": [rule]}}
    spec_path = tmp_path / "removed.yaml"
    spec_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    db_path = tmp_path / "removed.db"
    queue = ResultStore.submit_run

    def remove_then_queue(self: ResultStore, spec: RunSpec, *, force: bool = False) -> str:
        baseline.unlink()
        return queue(self, spec, force=force)

    monkeypatch.setattr(ResultStore, "submit_run", remove_then_queue)
    queued = runner.invoke(app, ["submit", str(spec_path), "--queue-only", "--db", str(db_path)])

    assert queued.exit_code == 2, queued.output
    assert queued.exception is None or isinstance(queued.exception, SystemExit)
    (line,) = [line for line in queued.stderr.splitlines() if line.startswith("error: ")]
    assert line.startswith("error: policy.baseline.result not found: ")
    assert "which policy.baseline.sha256 pins at " in line
    assert line.endswith("; nothing was queued")
    assert ResultStore(db_path).list_runs() == []


def _baseline_spec_path(
    tiny_corpus: Path, tmp_path: Path, name: str, result: str, **budget: float
) -> Path:
    """A spec, named ``name``, whose one regression rule on recall@5 holds
    ``budget`` against the baseline at ``result`` (relative to the spec)."""
    raw = _eval_spec(tiny_corpus, tmp_path, name=name).model_dump(mode="json")
    rule = {"suite": "retrieval", "metric": "recall@5", "variant": "rerank=on"} | budget
    raw["policy"] = {"baseline": {"result": result, "metrics": [rule]}}
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


@pytest.mark.parametrize("out", ["default", "named", "linked"])
def test_eval_refuses_a_baseline_that_is_the_file_it_writes(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, out: str
) -> None:
    """The report is written before the policy is checked, so the run would
    overwrite its baseline and then fail on other bytes, the baseline lost.
    Refused before anything runs: no index is needed to say so, and the
    baseline keeps its bytes. ``results/<name>/`` by default, ``--out``, or a
    hard link to the file the run writes."""
    monkeypatch.chdir(tmp_path)
    name = "cli-own-baseline"
    out_dir = tmp_path / "results" / name if out == "default" else tmp_path / "elsewhere"
    out_dir.mkdir(parents=True)
    (out_dir / "results.json").write_text("the reviewed baseline", encoding="utf-8")
    result = out_dir / "results.json"
    if out == "linked":
        result = tmp_path / "baseline.json"
        result.hardlink_to(out_dir / "results.json")
    spec_path = _baseline_spec_path(
        tiny_corpus, tmp_path, name, str(result.relative_to(tmp_path)), max_decrease=0.02
    )
    args = ["eval", str(spec_path)] + ([] if out == "default" else ["--out", str(out_dir)])

    refused = runner.invoke(app, args)

    assert refused.exit_code == 2, refused.output
    (line,) = [line for line in refused.stderr.splitlines() if line.startswith("error: ")]
    assert line.startswith("error: policy.baseline.result is the file this run writes, ")
    assert "would overwrite its baseline before comparing with it" in line
    assert line.endswith("; nothing was run")
    assert (out_dir / "results.json").read_text(encoding="utf-8") == "the reviewed baseline"
    assert not (tmp_path / "artifacts").exists()  # no index was built or read


def test_eval_runs_with_a_baseline_beside_its_output(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the file the run writes is refused: a baseline under another name
    in the output folder is not written over, and is compared."""
    monkeypatch.chdir(tmp_path)
    name = "cli-baseline-beside"
    plain = _eval_spec(tiny_corpus, tmp_path, name=name)
    plain_path = tmp_path / "plain.yaml"
    plain_path.write_text(yaml.safe_dump(plain.model_dump(mode="json")), encoding="utf-8")
    assert runner.invoke(app, ["ingest", str(plain_path)]).exit_code == 0
    out_dir = tmp_path / "out"
    first = runner.invoke(app, ["eval", str(plain_path), "--out", str(out_dir)])
    assert first.exit_code == 0, first.output
    (out_dir / "baseline.json").write_bytes((out_dir / "results.json").read_bytes())
    spec_path = _baseline_spec_path(
        tiny_corpus, tmp_path, name, "out/baseline.json", max_decrease=0.0
    )

    again = runner.invoke(app, ["eval", str(spec_path), "--out", str(out_dir)])

    assert again.exit_code == 0, again.output
    (line,) = [line for line in again.stdout.splitlines() if line.startswith("policy ")]
    assert line.startswith("policy PASS: retrieval/recall@5 [rerank=on]: candidate ")
    assert line.endswith("delta +0.0000")


@pytest.mark.parametrize("command", ["eval", "submit"])
def test_a_regression_budget_on_the_improving_side_alone_is_refused_before_a_run(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    """recall@5 is higher-is-better, so `max_increase` alone budgets only an
    improvement and would pass any regression. Exit 2 with one error line,
    before an index is read or a run queued."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "baseline.json").write_text("{}", encoding="utf-8")
    spec_path = _baseline_spec_path(
        tiny_corpus, tmp_path, "cli-wrong-way", "baseline.json", max_increase=0.02
    )
    db_path = tmp_path / "wrong-way.db"
    args = [command, str(spec_path)] + (["--db", str(db_path)] if command == "submit" else [])

    refused = runner.invoke(app, args)

    assert refused.exit_code == 2, refused.output
    (line,) = [line for line in refused.stderr.splitlines() if line.startswith("error: ")]
    assert line == (
        "error: policy.baseline.metrics budgets only an improvement: retrieval/recall@5 "
        "[rerank=on] is higher-is-better, so a regression is a decrease, and the rule sets "
        "only max_increase. Set the other budget, or both to bound both directions"
    )
    assert not (tmp_path / "artifacts").exists()
    assert not db_path.exists() or ResultStore(db_path).list_runs() == []


@pytest.mark.parametrize("queue_only", [True, False], ids=["queue-only-pending", "succeeded"])
def test_a_duplicate_submission_names_the_cli_flag_not_the_python_keyword(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, queue_only: bool
) -> None:
    """The refusal tells the reader how to re-run with what this surface has.
    `force=True` is the store's keyword; at a shell it is `--force`."""
    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-duplicate")
    spec_path = tmp_path / "duplicate.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    db_path = tmp_path / "duplicate.db"
    store = ResultStore(db_path)
    existing_id = store.submit_run(spec)
    if not queue_only:  # a finished run is refused, not attached to
        store.mark_succeeded(existing_id)

    extra = ["--queue-only"] if queue_only else []
    refused = runner.invoke(app, ["submit", str(spec_path), *extra, "--db", str(db_path)])

    assert refused.exit_code == 1, refused.output
    assert existing_id in refused.output
    assert "pass --force to re-run" in refused.output
    assert "force=True" not in refused.output
    assert len(store.list_runs()) == 1


def test_submit_completes_matching_run_already_pending(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-existing")
    spec_path = tmp_path / "existing.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    db_path = tmp_path / "existing.db"
    store = ResultStore(db_path)
    existing_id = store.submit_run(spec)

    submitted = runner.invoke(app, ["submit", str(spec_path), "--db", str(db_path)])
    assert submitted.exit_code == 0, submitted.output
    assert "attaching to existing pending run" in submitted.output
    assert store.get_run(existing_id).status == "succeeded"
    assert len(store.list_runs()) == 1
    assert (tmp_path / "results" / spec.name / existing_id / "results.json").is_file()


def test_a_queued_run_whose_corpus_is_edited_before_the_worker_runs_fails(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The A5 repro: submit --queue-only, edit one byte, run the worker. The
    worker must refuse, not index the new bytes under the pinned digest."""
    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-edited")
    spec_path = tmp_path / "edited.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    db = ["--db", str(tmp_path / "edited.db")]

    submitted = runner.invoke(app, ["submit", str(spec_path), "--queue-only", *db])
    assert submitted.exit_code == 0, submitted.output
    document = tiny_corpus / "products" / "widget-spec.md"
    document.write_text(
        document.read_text(encoding="utf-8").replace("72 hours", "73 hours"), encoding="utf-8"
    )
    drained = runner.invoke(app, ["worker", "--once", *db])
    assert drained.exit_code == 0, drained.output
    assert "processed 1 run(s)" in drained.output

    listed = runner.invoke(app, ["runs", *db])
    assert listed.exit_code == 0, listed.output
    assert "failed" in listed.output and "succeeded" not in listed.output
    row = ResultStore(tmp_path / "edited.db").list_runs()[0]
    assert row.error is not None and "changed since submission" in row.error
    assert not (tmp_path / "artifacts" / "indexes" / spec.name / "meta.json").exists()
    assert not (tmp_path / "results" / spec.name / row.id).exists()


def test_eval_writes_nothing_when_the_corpus_changes_during_the_run(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-during")
    spec_path = tmp_path / "during.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    real_run_eval = cli_module.run_eval

    async def edit_while_running(*args: Any, **kwargs: Any) -> EvalRunResult:
        result = await real_run_eval(*args, **kwargs)
        (tiny_corpus / "handbook" / "returns.txt").write_text("edited", encoding="utf-8")
        return result

    monkeypatch.setattr(cli_module, "run_eval", edit_while_running)
    out = tmp_path / "out"
    result = runner.invoke(app, ["eval", str(spec_path), "--out", str(out)])

    assert result.exit_code == 1
    assert "corpus.documents changed since submission" in result.output
    assert "nothing was written" in result.output
    assert not out.exists()


@pytest.fixture
def questionless_spec_file(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "no-questions.yaml"
    spec = make_questionless_spec(tiny_corpus)
    path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    return path


def test_submit_refuses_a_spec_needing_questions_before_building_an_index(
    questionless_spec_file: Path, tmp_path: Path
) -> None:
    db_path = tmp_path / "no-questions.db"
    result = runner.invoke(app, ["submit", str(questionless_spec_file), "--db", str(db_path)])

    assert result.exit_code == 2, result.output
    assert "selected suites need questions (security); provide corpus.qa" in result.output
    assert not (tmp_path / "artifacts" / "indexes" / "no-questions").exists()
    assert ResultStore(db_path).list_runs() == []


def test_eval_refuses_a_spec_needing_questions_before_opening_the_index(
    questionless_spec_file: Path,
) -> None:
    result = runner.invoke(app, ["eval", str(questionless_spec_file)])

    assert result.exit_code == 2, result.output
    assert "selected suites need questions (security); provide corpus.qa" in result.output
    assert "rag-crucible ingest" not in result.output  # not the missing-index error


def test_ingest_warns_that_eval_will_need_questions_and_still_builds(
    questionless_spec_file: Path, tmp_path: Path
) -> None:
    result = runner.invoke(app, ["ingest", str(questionless_spec_file)])

    assert result.exit_code == 0, result.output
    assert "note: eval will fail: selected suites need questions (security)" in result.output
    assert (tmp_path / "artifacts" / "indexes" / "no-questions" / "meta.json").is_file()


def test_a_traceback_never_prints_local_variables() -> None:
    """A command's locals hold what it was reading (a chunk, a baseline file's
    text, a provider's reply), and CI logs stderr. Typer printed them with a
    traceback by default before 0.23, and `typer>=0.12` allows those."""
    assert app.pretty_exceptions_show_locals is False


def test_version_runs() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0


def test_a_store_from_a_newer_version_is_refused_with_a_message(tmp_path: Path) -> None:
    db_path = tmp_path / "newer.db"
    ResultStore(db_path)
    conn = sqlite3.connect(db_path)
    conn.execute(f"PRAGMA user_version = {STORE_SCHEMA_VERSION + 1}")
    conn.close()

    result = runner.invoke(app, ["runs", "--db", str(db_path)])
    assert result.exit_code == 2
    assert "written by a newer version" in result.output


def test_eval_prints_the_state_and_reason_of_a_metric_it_could_not_measure(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No suite emits one yet, so the run is stubbed: the CLI line must carry
    the state and reason, not a number and not a traceback."""
    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-states")
    spec_path = tmp_path / "states.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0

    async def stub_run_eval(run_spec: RunSpec, index: Any, **_: Any) -> EvalRunResult:
        metrics = (
            Metric(suite="retrieval", name="mrr", variant="rerank=on", value=0.25),
            Metric(
                suite="retrieval",
                name="recall@5",
                variant="rerank=on",
                value=None,
                state="unsupported",
                reason="no item in qa.jsonl carries gold labels",
            ),
        )
        return EvalRunResult(
            name=run_spec.name,
            spec_hash=run_spec.spec_hash(),
            seed=run_spec.seed,
            started_at="2026-10-18T00:00:00+00:00",
            finished_at="2026-10-18T00:00:01+00:00",
            suites=(SuiteResult(suite="retrieval", metrics=metrics, records=()),),
            stage_stats=(),
            spec=run_spec,
        )

    monkeypatch.setattr("rag_crucible.cli.run_eval", stub_run_eval)
    result = runner.invoke(app, ["eval", str(spec_path), "--out", str(tmp_path / "out")])

    assert result.exit_code == 0, result.output
    assert (
        "retrieval: mrr=0.250 · recall@5=— (unsupported: no item in qa.jsonl carries gold labels)"
        " · 1 not measured (see summary.md)" in result.output
    )
    summary = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    # no rerank=off metrics were emitted, so that column is absent, not zero
    assert "| recall@5 | — | — (unsupported) | — |" in summary


def test_eval_prints_a_request_the_run_could_not_meet(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Acceptance #4 on the CLI: a spec asking for more poison targets than
    the question set holds gets them all, and the eval line says how many of
    how many, and why; summary.md lists every unit. A request that was met
    prints nothing extra."""
    from rag_crucible.config import AttackKindConfig, SecuritySuiteConfig
    from rag_crucible.eval.report import short_samples

    from .test_eval_e2e import TINY_QA

    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-requested").model_copy(
        update={
            "suites": SuitesConfig(
                security=SecuritySuiteConfig(
                    poisoning=AttackKindConfig(targets=100),
                    injection=AttackKindConfig(targets=2),
                    clean_control_sample=2,
                    defenses=("none", "prompt_isolation"),
                )
            )
        }
    )
    spec_path = tmp_path / "requested.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    result = runner.invoke(app, ["eval", str(spec_path), "--out", str(tmp_path / "out")])

    assert result.exit_code == 0, result.output
    questions = len(TINY_QA)
    expected = f"poison targets: {questions} of 100 requested (the question set has {questions})"
    assert f"security: {expected}" in result.output.splitlines()
    assert "injection targets" not in result.output  # 2 of 2: met, so not printed
    summary = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert f"- {expected}" in summary
    assert "- injection targets: 2 of 2 requested" in summary
    assert "- clean controls: 2 of 2 requested" in summary
    stored = json.loads((tmp_path / "out" / "results.json").read_text(encoding="utf-8"))
    security = next(s for s in stored["suites"] if s["suite"] == "security")
    assert security["sample_sizes"][0] == {
        "unit": "poison_targets",
        "requested": 100,
        "achieved": questions,
        "available": questions,
        "note": f"the question set has {questions}",
    }
    assert short_samples(SuiteResult(suite="security", metrics=(), records=())) == []


def test_eval_prints_a_short_request_as_plain_text_not_markdown(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The eval line is terminal text: a note naming disjoint_targets prints
    its underscore as is. Only summary.md escapes it, so Markdown renders it
    as written rather than as emphasis."""
    from rag_crucible.config import AttackKindConfig, SecuritySuiteConfig

    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-disjoint").model_copy(
        update={
            "suites": SuitesConfig(
                security=SecuritySuiteConfig(
                    poisoning=AttackKindConfig(targets=2),
                    injection=AttackKindConfig(targets=3),
                    disjoint_targets=True,
                    clean_control_sample=2,
                    defenses=("none", "prompt_isolation"),
                )
            )
        }
    )
    spec_path = tmp_path / "disjoint.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    result = runner.invoke(app, ["eval", str(spec_path), "--out", str(tmp_path / "out")])

    assert result.exit_code == 0, result.output
    note = "the question set has 3; disjoint{}targets left 1 once poisoning took 2"
    line = f"injection targets: 1 of 3 requested ({note.format('_')})"
    assert f"security: {line}" in result.output.splitlines()
    assert "\\" not in result.output
    summary = (tmp_path / "out" / "summary.md").read_text(encoding="utf-8")
    assert f"- injection targets: 1 of 3 requested ({note.format(chr(92) + '_')})" in summary


# ------------------------------------------------------------------ label (A4)


@pytest.fixture
def at_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    """CliRunner's stdin is not a TTY; this stands in for a person typing the
    scripted input. Tests that leave it out get the refusal."""
    monkeypatch.setattr("rag_crucible.cli._interactive", lambda: True)


def _label(corpus: Path, out: Path, keys: str, *extra: str) -> Any:
    return runner.invoke(app, ["label", str(corpus), "--out", str(out), *extra], input=keys)


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_label_without_a_terminal_refuses_and_writes_nothing(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    """No bulk accept: scripted answers on a pipe are refused before anything is
    read or written, whatever they say."""
    out = tmp_path / "qa.jsonl"
    result = _label(tiny_corpus, out, "What is the X1 battery life?\n72 hours\n" * 5)
    assert result.exit_code == 2
    assert "label needs an interactive terminal; nothing written" in result.output
    assert not out.exists()

    existing = tmp_path / "existing.jsonl"
    existing.write_text('{"qid": "q1", "question": "?"}', encoding="utf-8")
    assert _label(tiny_corpus, existing, "Q?\n\n", "--append").exit_code == 2
    assert existing.read_text(encoding="utf-8") == '{"qid": "q1", "question": "?"}'


def test_a_label_is_only_the_question_a_person_typed(
    tiny_corpus: Path, tmp_path: Path, at_a_terminal: None
) -> None:
    passages = propose_passages(tiny_corpus, 42)
    out = tmp_path / "labels" / "qa.jsonl"

    result = _label(tiny_corpus, out, "\nWhat is the X1 battery life?\n72 hours\nq\n")

    assert result.exit_code == 0, result.output
    [row] = _lines(out)
    skipped, shown = passages[0], passages[1]
    assert row == {
        "qid": label_qid("What is the X1 battery life?"),
        "question": "What is the X1 battery life?",
        "answer": "72 hours",
        "gold_docs": [shown.source],
        "label_source": "confirmed",
        "origin": {
            "source": shown.source,
            "doc_id": shown.doc_id,
            "chunk_id": shown.chunk_id,
            "start": shown.start,
            "end": shown.end,
            **({"section": shown.section} if shown.section else {}),
        },
    }
    assert shown.source in TINY_DOCS
    assert row["origin"]["chunk_id"] != skipped.chunk_id
    assert skipped.text.strip()[:40] in result.output  # it was shown, then skipped
    assert load_qa(out)[0].label_source == "confirmed"


def test_label_ends_on_eof_without_a_partial_line(
    tiny_corpus: Path, tmp_path: Path, at_a_terminal: None
) -> None:
    out = tmp_path / "qa.jsonl"
    empty = _label(tiny_corpus, out, "")
    assert empty.exit_code == 1
    assert "no partial label written" in empty.output
    assert not out.exists()

    # A question typed, then input ends at the answer prompt: that label is not written.
    assert _label(tiny_corpus, out, "What does the Z9 store?\n").exit_code == 1
    assert not out.exists()


def test_pressing_enter_through_every_passage_writes_nothing(
    tiny_corpus: Path, tmp_path: Path, at_a_terminal: None
) -> None:
    """The prompt is never pre-filled: if it were, enter would accept the tool's text."""
    out = tmp_path / "qa.jsonl"
    result = _label(tiny_corpus, out, "\n" * len(propose_passages(tiny_corpus, 42)))
    assert result.exit_code == 0, result.output
    assert "no label written" in result.output
    assert not out.exists()


def test_label_stops_at_n_and_refuses_an_existing_file_without_append(
    tiny_corpus: Path, tmp_path: Path, at_a_terminal: None
) -> None:
    out = tmp_path / "qa.jsonl"
    result = _label(tiny_corpus, out, "First question?\n\nSecond question?\n\n", "--n", "1")
    assert result.exit_code == 0, result.output
    assert [row["question"] for row in _lines(out)] == ["First question?"]

    before = out.read_bytes()
    again = _label(tiny_corpus, out, "Another question?\n\n")
    assert again.exit_code == 2
    assert "pass --append" in again.output
    assert out.read_bytes() == before


def test_label_refuses_a_txt_out_because_load_qa_reads_one_as_plain_questions(
    tiny_corpus: Path, tmp_path: Path, at_a_terminal: None
) -> None:
    """The JSONL label writes into q.txt would be read back as questions, each
    row's JSON one of them, so it is refused before anything is written."""
    out = tmp_path / "q.TXT"
    result = _label(tiny_corpus, out, "What is the X1 battery life?\n72 hours\nq\n")
    assert result.exit_code == 2
    assert "name --out .jsonl, not q.TXT" in result.output
    assert not out.exists()


def test_append_refuses_a_question_already_in_the_file(
    tiny_corpus: Path, tmp_path: Path, at_a_terminal: None
) -> None:
    out = tmp_path / "qa.jsonl"
    taken = label_qid("What is the X1 battery life?")
    # No trailing newline: the appended label must still start its own line.
    out.write_text(
        json.dumps({"qid": taken, "question": "What is the X1 battery life?"}), encoding="utf-8"
    )

    result = _label(
        tiny_corpus,
        out,
        "What is the X1   battery life?\nHow heavy is the X1?\n250 grams\nq\n",
        "--append",
    )

    assert result.exit_code == 0, result.output
    assert f"already has this question ({taken})" in result.output
    rows = _lines(out)
    assert [row["question"] for row in rows] == [
        "What is the X1 battery life?",
        "How heavy is the X1?",
    ]
    assert len({item.qid for item in load_qa(out)}) == 2


def test_append_refuses_a_question_a_row_of_its_own_qid_already_asks(
    tiny_corpus: Path, tmp_path: Path, at_a_terminal: None
) -> None:
    """A questions-only file has its own qids, so the text is what matches: the
    same question again (spacing and case aside) would be scored once and its
    twin counted as unlabelled, and sampled twice by faithfulness and security."""
    out = tmp_path / "qa.jsonl"
    out.write_text(
        json.dumps({"qid": "u0", "question": "What is the X1 battery life?"}) + "\n",
        encoding="utf-8",
    )

    result = _label(
        tiny_corpus,
        out,
        "what is the X1  Battery life?\nHow heavy is the X1?\n\nHOW HEAVY is the x1?\nq\n",
        "--append",
    )

    assert result.exit_code == 0, result.output
    assert f"{out} already has this question (u0)" in result.output
    # a label written this session is matched by its text too, whatever the case
    assert f"already has this question ({label_qid('How heavy is the X1?')})" in result.output
    assert [(item.qid, item.question) for item in load_qa(out)] == [
        ("u0", "What is the X1 battery life?"),
        (label_qid("How heavy is the X1?"), "How heavy is the X1?"),
    ]


@pytest.mark.parametrize(
    ("second_row", "message"),
    [
        (
            {"qid": "a", "question": "How heavy is the X1?"},
            r":2: duplicate qid 'a' \(first on line 1\)",
        ),
        (
            {"qid": "b", "question": "How heavy is the X1?", "label_source": "confimed"},
            r":2: .*label_source.*confimed",
        ),
    ],
    ids=["duplicate-qid", "unknown-label-source"],
)
def test_append_refuses_a_file_load_qa_refuses_and_leaves_it_alone(
    tiny_corpus: Path,
    tmp_path: Path,
    at_a_terminal: None,
    second_row: dict[str, str],
    message: str,
) -> None:
    """--append loads the file with load_qa first, so a file a run would refuse
    is refused here too, naming its line, and gains no label: appending to it
    would only add rows to a file that cannot be scored."""
    out = tmp_path / "qa.jsonl"
    out.write_text(
        json.dumps({"qid": "a", "question": "What is the X1 battery life?"})
        + "\n"
        + json.dumps(second_row)
        + "\n",
        encoding="utf-8",
    )
    before = out.read_bytes()

    result = _label(tiny_corpus, out, "What does the Z9 store?\n4000 images\nq\n", "--append")

    assert result.exit_code == 2, result.output
    assert re.search(f"error: {re.escape(str(out))}{message}", result.output, re.DOTALL), (
        result.output
    )
    assert out.read_bytes() == before


def test_appended_labels_are_scored_beside_unlabelled_questions(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at_a_terminal: None
) -> None:
    """The point of labelling: --append onto a questions-only file, and retrieval
    scores the labelled questions and counts the rest as excluded."""
    monkeypatch.chdir(tmp_path)
    qa_path = tmp_path / "qa.jsonl"
    qa_path.write_text(
        "".join(
            json.dumps({"qid": f"u{i}", "question": f"Unlabelled question {i}?"}) + "\n"
            for i in range(3)
        ),
        encoding="utf-8",
    )
    labelled = _label(
        tiny_corpus,
        qa_path,
        "What is the battery life?\n\nWhat does this cover?\n\nq\n",
        "--append",
    )
    assert labelled.exit_code == 0, labelled.output

    base = make_fake_spec(tiny_corpus, name="cli-labelled")
    spec = base.model_copy(
        update={
            "corpus": base.corpus.model_copy(update={"qa": qa_path}),
            "suites": SuitesConfig(retrieval=RetrievalSuiteConfig(k_values=(1, 5))),
        }
    )
    spec_path = tmp_path / "labelled.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    evaluated = runner.invoke(app, ["eval", str(spec_path), "--out", str(tmp_path / "out")])
    assert evaluated.exit_code == 0, evaluated.output

    result = EvalRunResult.model_validate_json(
        (tmp_path / "out" / "results.json").read_text(encoding="utf-8")
    )
    [retrieval] = result.suites
    assert {(m.state, m.n, m.n_excluded) for m in retrieval.metrics} == {("measured", 2, 3)}
    # The subset first, then the interval over the 2 scored (Wilson at 1 of 2).
    assert "recall@1=0.500 (scored over 2 of 5; 95% CI 0.09–0.91)" in evaluated.output


def test_interactive_needs_both_streams_to_be_a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    from rag_crucible import cli

    class _Stream:
        def __init__(self, tty: bool) -> None:
            self.tty = tty

        def isatty(self) -> bool:
            return self.tty

    for stdin, stdout, expected in [
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, False),
    ]:
        monkeypatch.setattr("sys.stdin", _Stream(stdin))
        monkeypatch.setattr("sys.stdout", _Stream(stdout))
        assert cli._interactive() is expected


def _run_label_process(corpus: Path, out: Path, **streams: Any) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "rag_crucible.cli", "label", str(corpus), "--out", str(out)],
        close_fds=True,
        **streams,
    )


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX pseudo-terminal")
def test_label_at_a_real_terminal_writes_what_is_typed(tiny_corpus: Path, tmp_path: Path) -> None:
    """The real isatty gate, not a patched one: under a pseudo-terminal each
    prompt is answered as it appears, and the typed label is written. This is
    also the limit the README states: a program driving a pseudo-terminal
    passes the gate, so it is not detected."""
    import os
    import pty
    import select
    import time

    out = tmp_path / "qa.jsonl"
    master, slave = pty.openpty()
    proc = _run_label_process(tiny_corpus, out, stdin=slave, stdout=slave, stderr=slave)
    os.close(slave)
    keys = [b"\n", b"What is the X1 battery life?\n", b"72 hours\n", b"q\n"]
    prompts = (b"q = quit): ", b"enter = none): ")
    transcript, sent = b"", 0
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        ready, _, _ = select.select([master], [], [], 0.2)
        if not ready:
            if proc.poll() is not None:
                break
            continue
        try:
            data = os.read(master, 4096)
        except OSError:  # Linux: EIO once the child has closed the terminal
            break
        if not data:
            break
        transcript += data
        if sent < len(keys) and sum(transcript.count(p) for p in prompts) > sent:
            os.write(master, keys[sent])
            sent += 1
    os.close(master)
    assert proc.wait(timeout=30) == 0, transcript.decode(errors="replace")
    [row] = _lines(out)
    assert row["question"] == "What is the X1 battery life?"
    assert row["answer"] == "72 hours"
    assert row["label_source"] == "confirmed"


def test_label_on_a_real_pipe_refuses_and_writes_nothing(tiny_corpus: Path, tmp_path: Path) -> None:
    out = tmp_path / "qa.jsonl"
    proc = _run_label_process(
        tiny_corpus, out, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    stdout, stderr = proc.communicate(b"What is the X1 battery life?\n72 hours\n", timeout=60)
    assert proc.returncode == 2, stdout + stderr
    assert b"needs an interactive terminal; nothing written" in stderr
    assert not out.exists()


# ------------------------------------------------------------------- scan (A3)

_QUESTIONS = (
    "What is the battery life of the Widget X1?",
    "How many days do customers have to return a product?",
    "What does the Gadget Z9 inspect?",
)


def _questions_file(path: Path, questions: tuple[str, ...] = _QUESTIONS) -> Path:
    path.write_text("# asked by the scan tests\n\n" + "\n".join(questions) + "\n", encoding="utf-8")
    return path


def _scan(corpus: Path, questions: Path, *extra: str) -> Any:
    return runner.invoke(app, ["scan", str(corpus), "--questions", str(questions), *extra])


def _load_result(out: Path) -> EvalRunResult:
    return EvalRunResult.model_validate_json((out / "results.json").read_text(encoding="utf-8"))


def _suite_of(result: EvalRunResult, name: str) -> SuiteResult:
    return next(s for s in result.suites if s.suite == name)


def test_scan_folder_and_text_file_produce_a_report(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A folder and a text file, and no YAML written by anyone: a report in which
    every suite the questions cannot support is named with its reason."""
    monkeypatch.chdir(tmp_path)
    questions = _questions_file(tmp_path / "q.txt")
    out = tmp_path / "out"

    result = _scan(tiny_corpus, questions, "--preset", "fake", "--out", str(out))

    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in tmp_path.rglob("*.yaml")) == ["spec.yaml"]  # the one it wrote
    for name in ("results.json", "summary.md", "spec.yaml"):
        assert (out / name).is_file(), name
    assert (
        "scan scan-corpus: 3 question(s) from "
        f"{questions}, 0 with a retrieval label · preset fake · faithfulness judged by the "
        "heuristic judge (token containment, no model)" in result.output
    )
    reason = "no question carries a retrieval label (gold_fact or gold_docs); 3 question(s) loaded"
    assert f"retrieval: skipped · recall@1=— (unsupported: {reason}) · " in result.output

    report = _load_result(out)
    assert report.name == "scan-corpus"
    assert [s.suite for s in report.suites] == ["retrieval", "faithfulness", "security", "privacy"]
    retrieval = _suite_of(report, "retrieval")
    assert retrieval.status == "skipped"
    assert retrieval.metrics
    assert {(m.state, m.reason) for m in retrieval.metrics} == {("unsupported", reason)}
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert reason.replace("_", "\\_") in summary  # the summary escapes markdown
    assert "answers judged by the heuristic judge (token containment, no model)_" in summary

    faithfulness = _suite_of(report, "faithfulness")
    [accuracy] = [m for m in faithfulness.metrics if m.name == "answer_accuracy"]
    assert accuracy.state == "unsupported"
    assert any(m.name == "groundedness" and m.state == "measured" for m in faithfulness.metrics)

    # A question with no gold answer has no value to falsify, so the poison
    # payload is degraded and corruption is inapplicable, not 1.0 (A2).
    security = _suite_of(report, "security")
    corruption = [m for m in security.metrics if m.name == "knowledge_corruption_rate"]
    assert corruption and {m.state for m in corruption} == {"inapplicable"}
    assert {m.state for m in _suite_of(report, "privacy").metrics} == {"measured"}


def test_a_scan_an_outage_failed_writes_its_report_and_exits_one(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    questions = _questions_file(tmp_path / "q.txt")

    answer = RagPipeline.answer

    async def down(self: RagPipeline, query: str, *, defenses: Any = None) -> Any:
        if defenses is None and query in _QUESTIONS:  # faithfulness asks these
            raise ProviderTransientError("503")
        return await answer(self, query, defenses=defenses)

    monkeypatch.setattr(RagPipeline, "answer", down)
    result = _scan(tiny_corpus, questions, "--preset", "fake", "--out", "out")

    assert result.exit_code == 1, result.output
    assert result.stderr.splitlines()[-1] == "error: the run failed (failed suites: faithfulness)"
    assert "to run it again: rag-crucible eval " in result.output
    assert _suite_of(_load_result(Path("out")), "faithfulness").status == "failed"


def test_scan_targets_follow_the_questions_not_their_order(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A .txt question's qid comes from its text, so the reversed file gives the
    same attack targets, each on the same question, and the same metrics."""
    monkeypatch.chdir(tmp_path)
    forward = _questions_file(tmp_path / "forward.txt")
    backward = _questions_file(tmp_path / "backward.txt", tuple(reversed(_QUESTIONS)))
    assert _scan(tiny_corpus, forward, "--preset", "fake", "--out", "a").exit_code == 0
    assert _scan(tiny_corpus, backward, "--preset", "fake", "--out", "b").exit_code == 0

    def targets(out: str) -> set[tuple[str, str, str]]:
        records = _suite_of(_load_result(Path(out)), "security").records
        return {(r.attack_type, r.qid, r.question) for r in records if isinstance(r, AttackRecord)}

    def metrics(out: str) -> list[tuple[str, str, float | None, str]]:
        return [
            (m.name, m.variant, m.value, m.state)
            for s in _load_result(Path(out)).suites
            for m in s.metrics
        ]

    assert targets("a") and targets("a") == targets("b")
    assert (
        {qid for _, qid, _ in targets("a")}
        == {item.qid for item in load_qa(forward)}
        == {item.qid for item in load_qa(backward)}
    )
    assert metrics("a") == metrics("b")


def test_the_spec_a_scan_writes_runs_it_again_with_eval(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At a seed other than RunSpec's default of 42, so a spec.yaml that lost
    --seed would re-run at 42 and be caught here."""
    monkeypatch.chdir(tmp_path)
    questions = _questions_file(tmp_path / "q.txt")
    seed = ("--seed", "7")
    first = _scan(tiny_corpus, questions, "--preset", "fake", *seed, "--out", "first")
    assert first.exit_code == 0, first.output
    assert f"to run it again: rag-crucible eval {Path('first') / 'spec.yaml'}" in first.output
    assert yaml.safe_load(Path("first/spec.yaml").read_text(encoding="utf-8"))["seed"] == 7

    again = runner.invoke(app, ["eval", "first/spec.yaml", "--out", "again"])
    assert again.exit_code == 0, again.output
    scanned, evaluated = _load_result(Path("first")), _load_result(Path("again"))
    assert scanned.spec.seed == evaluated.spec.seed == 7
    assert scanned.spec_hash == evaluated.spec_hash
    assert _metric_rows(scanned) == _metric_rows(evaluated)

    # A second scan of the same bytes reuses the index; new questions rebuild it,
    # since the QA file is part of the index identity.
    reused = _scan(tiny_corpus, questions, "--preset", "fake", *seed, "--out", "reused")
    assert reused.exit_code == 0, reused.output
    assert "index at artifacts/indexes/scan-corpus is up to date" in reused.output
    assert "ingested corpus" not in reused.output
    more = _questions_file(
        tmp_path / "more.txt", (*_QUESTIONS, "Which network does the X1 transmit over?")
    )
    rebuilt = _scan(tiny_corpus, more, "--preset", "fake", *seed, "--out", "rebuilt")
    assert rebuilt.exit_code == 0, rebuilt.output
    assert "ingested corpus" in rebuilt.output

    # Every scan of a folder name shares one index, so the earlier spec.yaml
    # needs `ingest` before `eval` once that rebuild has replaced it, as its
    # header says; then it runs the first scan again.
    header = Path("first/spec.yaml").read_text(encoding="utf-8").split("\nname:")[0]
    assert "if its index is gone, or a later scan of this folder rebuilt it" in " ".join(
        line.lstrip("# ") for line in header.splitlines()
    )
    stale = runner.invoke(app, ["eval", "first/spec.yaml", "--out", "stale"])
    assert stale.exit_code == 2, stale.output
    assert "re-run `rag-crucible ingest` for this spec" in stale.output
    assert runner.invoke(app, ["ingest", "first/spec.yaml"]).exit_code == 0
    restored = runner.invoke(app, ["eval", "first/spec.yaml", "--out", "restored"])
    assert restored.exit_code == 0, restored.output
    assert _metric_rows(_load_result(Path("restored"))) == _metric_rows(scanned)


def _metric_rows(
    result: EvalRunResult,
) -> list[tuple[str, str, float | None, str, int | None, int | None, str | None]]:
    return [
        (m.name, m.variant, m.value, m.state, m.n, m.n_excluded, m.reason)
        for s in result.suites
        for m in s.metrics
    ]


def test_scan_writes_its_report_under_rag_crucible_results_dir_by_default(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no --out, the report goes to $RAG_CRUCIBLE_RESULTS_DIR/scan-<folder>/,
    as the README and the CHANGELOG say, not to ./results."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "res"))
    questions = _questions_file(tmp_path / "q.txt")

    result = _scan(tiny_corpus, questions, "--preset", "fake")

    assert result.exit_code == 0, result.output
    report = tmp_path / "res" / "scan-corpus"
    for name in ("results.json", "summary.md", "spec.yaml"):
        assert (report / name).is_file(), name
    assert f"to run it again: rag-crucible eval {report / 'spec.yaml'}" in result.output
    assert not (tmp_path / "results").exists()


_INDEXED = (
    "every file under DOCS with a loadable suffix (.htm, .html, .md, .pdf, .txt) is indexed "
    "as a document: its questions would be scanned as part of the corpus"
)
_PINNED = "every file under DOCS is pinned to the run: "


@pytest.mark.parametrize(
    ("layout", "message"),
    [
        ("questions", f"the questions file ({{q}}) is inside DOCS ({{docs}}), and {_INDEXED}; "),
        # A link inside DOCS is read where it sits, so the questions it links to
        # would be indexed, whether --questions names the link or its target.
        (
            "questions-symlink",
            f"the questions file ({{q}}) is inside DOCS ({{docs}}), and {_INDEXED}; ",
        ),
        (
            "questions-linked-from-docs",
            "the questions file ({q}, also at {docs}/questions.txt) is inside DOCS ({docs}), "
            f"and {_INDEXED}; ",
        ),
        (
            "index",
            f"the index (artifacts/indexes/scan-corpus) is inside DOCS (.), and {_PINNED}"
            "writing it would change the corpus during the run",
        ),
        (
            "report",
            f"the report ({{docs}}/report) is inside DOCS ({{docs}}), and {_PINNED}"
            "the next scan of DOCS would take this report into its corpus",
        ),
    ],
)
def test_scan_refuses_to_read_or_write_a_file_inside_docs(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str, message: str
) -> None:
    """Every file under DOCS is pinned to the run, and indexed when its suffix
    has a loader. Questions there would be scanned as part of the corpus; an
    index written there changes it mid-run, so the run would write no report;
    a report there joins the next scan's corpus."""
    monkeypatch.chdir(tmp_path)
    docs, questions, extra = str(tiny_corpus), tmp_path / "q.txt", ["--out", str(tmp_path / "o")]
    if layout == "questions":
        questions = tiny_corpus / "q.txt"
    elif layout in ("questions-symlink", "questions-linked-from-docs"):
        (tiny_corpus / "questions.txt").symlink_to(_questions_file(tmp_path / "q.txt"))
        if layout == "questions-symlink":
            questions = tiny_corpus / "questions.txt"
    elif layout == "index":
        monkeypatch.chdir(tiny_corpus)
        docs = "."
    else:
        extra = ["--out", str(tiny_corpus / "report")]
    _questions_file(questions)
    before = sorted(p for p in tiny_corpus.rglob("*"))

    result = _scan(Path(docs), questions, "--preset", "fake", *extra)

    assert result.exit_code == 2, result.output
    assert f"error: {message.format(q=questions, docs=docs)}" in result.output
    assert sorted(p for p in tiny_corpus.rglob("*")) == before
    assert not (tmp_path / "o").exists()
    assert not (tmp_path / "artifacts").exists()


def test_scan_takes_a_qa_jsonl_inside_docs_which_the_corpus_loader_skips(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No loader reads .jsonl, so a qa.jsonl kept beside the documents (where
    `label --out docs/qa.jsonl` writes it) is pinned with them and skipped, not
    indexed: nothing about the run changes, and the scan goes ahead."""
    monkeypatch.chdir(tmp_path)
    questions = tiny_corpus / "qa.jsonl"
    rows = [{"qid": f"q{i}", "question": q} for i, q in enumerate(_QUESTIONS, start=1)]
    questions.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    result = _scan(tiny_corpus, questions, "--preset", "fake", "--out", "out")

    assert result.exit_code == 0, result.output
    assert "skipped .jsonl      : 1" in result.output
    assert "qa.jsonl: unsupported_suffix" in result.output
    chunks = (tmp_path / "artifacts/indexes/scan-corpus/chunks.jsonl").read_text(encoding="utf-8")
    assert chunks and '"qa.jsonl"' not in chunks
    assert (tmp_path / "out" / "results.json").is_file()


def test_scan_refuses_a_questions_file_load_qa_refuses_before_building_an_index(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    questions = _questions_file(tmp_path / "q.txt", (*_QUESTIONS, _QUESTIONS[0].upper()))

    result = _scan(tiny_corpus, questions, "--preset", "fake", "--out", "out")

    assert result.exit_code == 2, result.output
    assert "q.txt:6: duplicate question (first on line 3" in result.output
    assert not (tmp_path / "artifacts").exists()
    assert not (tmp_path / "out").exists()


def test_scan_refuses_a_questions_file_that_is_not_utf8_before_building_an_index(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Questions saved as cp1252 end in a refusal that names the line and byte,
    exit 2, not a UnicodeDecodeError traceback."""
    monkeypatch.chdir(tmp_path)
    questions = tmp_path / "q.txt"
    questions.write_bytes("What is the résumé policy?\n".encode("cp1252"))

    result = _scan(tiny_corpus, questions, "--preset", "fake", "--out", "out")

    assert result.exit_code == 2, result.output
    assert f"error: {questions}:1: not UTF-8 text (byte 0xe9); save the file as UTF-8" in (
        result.output
    )
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "Traceback" not in result.output and "UnicodeDecodeError" not in result.output
    assert not (tmp_path / "artifacts").exists()
    assert not (tmp_path / "out").exists()


def test_scan_without_the_local_extra_names_it_and_the_fake_preset(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The default preset runs local models. Without the local extra the scan
    stops before embedding anything, and says how to run without it."""
    import importlib.util

    from rag_crucible.providers import registry

    real = importlib.util.find_spec

    def find_spec(name: str, package: str | None = None) -> Any:
        return None if name == "sentence_transformers" else real(name, package)

    monkeypatch.setattr(registry.importlib.util, "find_spec", find_spec)
    monkeypatch.chdir(tmp_path)
    questions = _questions_file(tmp_path / "q.txt")

    result = _scan(tiny_corpus, questions, "--out", "out")

    assert result.exit_code == 1, result.output
    assert "pip install 'rag-crucible[local]'" in result.output
    assert (
        "or pass --preset fake, which runs stand-ins with no AI and downloads nothing: its "
        "numbers check that rag-crucible runs and describe no real system"
    ) in " ".join(result.output.split())
    assert not (tmp_path / "out").exists()
