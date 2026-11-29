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
from rag_crucible.config import RetrievalSuiteConfig, RunSpec, SuitesConfig, load_spec
from rag_crucible.eval.types import EvalRunResult, Metric, SuiteResult
from rag_crucible.label import label_qid, propose_passages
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
    rows = ResultStore(db_path).list_runs()
    assert len(rows) == 1 and rows[0].status == "pending"
    assert not (tmp_path / "results" / spec.name / rows[0].id).exists()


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
    assert "(2 of 5)" in evaluated.output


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
