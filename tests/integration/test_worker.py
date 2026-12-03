"""Worker end-to-end: claim → build index → evaluate → persist + report, plus the
failure paths (broken corpus, partial suite failure)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import rag_crucible
import rag_crucible.runner.worker as worker_module
from rag_crucible.config import RunSpec
from rag_crucible.eval.types import RESULT_SCHEMA_VERSION, EvalRunResult
from rag_crucible.pipeline.prompts import TEMPLATE_VERSION
from rag_crucible.runner import ResultStore, worker_loop

from ..conftest import make_questionless_spec
from .test_eval_e2e import TINY_QA, _eval_spec


@pytest.fixture
def store(tmp_path: Path) -> ResultStore:
    return ResultStore(tmp_path / "crucible.db")


@pytest.fixture(autouse=True)
def _isolated_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))


async def test_worker_executes_submitted_run(
    store: ResultStore, tiny_corpus: Path, tmp_path: Path
) -> None:
    spec = _eval_spec(tiny_corpus, tmp_path, name="worker-e2e")
    run_id = store.submit_run(spec)

    processed = await worker_loop(store, worker_id="w-test", drain=True)
    assert processed == 1

    row = store.get_run(run_id)
    assert row.status == "succeeded", row.error
    results = store.get_results(run_id)
    assert {s.suite for s in results.suites} == {"retrieval", "faithfulness"}
    assert all(s.status == "succeeded" for s in results.suites)
    assert any(m.name == "recall@5" and m.variant == "rerank=on" for m in results.metrics)
    assert results.stage_stats  # warm-up happened, timings collected
    assert len(store.get_records(run_id, suite="retrieval")) == len(TINY_QA)

    report_dir = tmp_path / "results" / spec.name / run_id
    assert {path.name for path in report_dir.iterdir()} == {
        "latency.png",
        "results.json",
        "retrieval.png",
        "summary.md",
    }
    portable = json.loads((report_dir / "results.json").read_text(encoding="utf-8"))
    assert portable["spec_hash"] == spec.with_content_digests().spec_hash()
    assert portable["ingestion"]["docs_loaded"] == 3
    assert {suite["suite"] for suite in portable["suites"]} == {
        "retrieval",
        "faithfulness",
    }
    # The artifact identifies itself: the queue's run id travels into the file,
    # so a results.json is not dependent on the directory it was written to.
    assert portable["run_id"] == run_id
    assert portable["schema_version"] == RESULT_SCHEMA_VERSION
    # ...and names the code that produced it, including the prompt template,
    # which spec_hash does not cover.
    assert portable["tool"]["version"] == rag_crucible.__version__
    assert portable["tool"]["template_version"] == TEMPLATE_VERSION


async def test_worker_marks_broken_run_failed_and_survives(
    store: ResultStore, tiny_corpus: Path, tmp_path: Path
) -> None:
    broken_corpus = tmp_path / "broken-corpus"
    broken_corpus.mkdir()
    (broken_corpus / "temporary.txt").write_text("present at submission", encoding="utf-8")
    broken = _eval_spec(tiny_corpus, tmp_path, name="worker-broken").model_copy(
        update={
            "corpus": _eval_spec(tiny_corpus, tmp_path).corpus.model_copy(
                update={"documents": broken_corpus}
            )
        }
    )
    healthy = _eval_spec(tiny_corpus, tmp_path, name="worker-healthy")
    broken_id = store.submit_run(broken)
    (broken_corpus / "temporary.txt").unlink()
    broken_corpus.rmdir()
    healthy_id = store.submit_run(healthy)

    processed = await worker_loop(store, drain=True)
    assert processed == 2

    failed = store.get_run(broken_id)
    assert failed.status == "failed"
    assert failed.error is not None and "broken-corpus" in failed.error
    assert store.get_run(healthy_id).status == "succeeded"


async def test_partial_suite_failure_keeps_completed_results(
    store: ResultStore, tiny_corpus: Path, tmp_path: Path
) -> None:
    """A run whose faithfulness judge cache is read-only-and-empty fails that
    suite, but retrieval results are persisted and the run is marked failed."""
    spec = _eval_spec(tiny_corpus, tmp_path, name="worker-partial")
    raw = json.loads(spec.canonical_json())
    raw["suites"]["faithfulness"]["judge"] = {
        "kind": "llm",
        "provider": "fake",
        "model": "extractive",
        "mode": "cached",  # empty cache → every judgment is a miss → suite fails
        "cache": str(tmp_path / "empty-cache.jsonl"),
    }
    run_id = store.submit_run(RunSpec.model_validate(raw))

    await worker_loop(store, drain=True)

    row = store.get_run(run_id)
    assert row.status == "failed"
    assert row.error is not None and "faithfulness" in row.error
    results = store.get_results(run_id)
    by_suite = {s.suite: s for s in results.suites}
    assert by_suite["retrieval"].status == "succeeded"
    assert by_suite["faithfulness"].status == "failed"
    assert any(m.suite == "retrieval" for m in results.metrics)  # evidence survived

    # Partial evidence is portable as well as queryable in SQLite.
    report_dir = tmp_path / "results" / spec.name / run_id
    portable = json.loads((report_dir / "results.json").read_text(encoding="utf-8"))
    statuses = {suite["suite"]: suite["status"] for suite in portable["suites"]}
    assert statuses == {"retrieval": "succeeded", "faithfulness": "failed"}

    # The miss names its claim and quotes none of it (L5m): a claim can be a
    # passage that holds a gold fact.
    summary = (report_dir / "summary.md").read_text(encoding="utf-8")
    assert by_suite["faithfulness"].error is not None
    assert "judgment missing from cache for a claim (cache key " in by_suite["faithfulness"].error
    for item in TINY_QA:
        for stored in (row.error, by_suite["faithfulness"].error, summary):
            assert item["gold_fact"] not in stored


def _edit_one_byte(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text and len(old) == len(new)
    path.write_text(text.replace(old, new), encoding="utf-8")


@pytest.mark.parametrize("edited", ["documents", "qa"])
async def test_a_corpus_edited_after_submission_fails_the_run_and_indexes_nothing(
    store: ResultStore, tiny_corpus: Path, tmp_path: Path, edited: str
) -> None:
    spec = _eval_spec(tiny_corpus, tmp_path, name="worker-edited")
    run_id = store.submit_run(spec)
    if edited == "documents":
        _edit_one_byte(tiny_corpus / "products" / "widget-spec.md", "72 hours", "73 hours")
    else:
        assert spec.corpus.qa is not None
        _edit_one_byte(spec.corpus.qa, "72 hours", "73 hours")

    await worker_loop(store, drain=True)

    row = store.get_run(run_id)
    assert row.status == "failed"
    assert row.error is not None
    assert f"corpus.{edited} changed since submission" in row.error
    assert not (tmp_path / "artifacts" / "indexes" / spec.name / "meta.json").exists()
    assert not (tmp_path / "results" / spec.name / run_id).exists()
    assert store.get_results(run_id).metrics == []


async def test_a_saved_index_is_not_reused_once_its_corpus_changed(
    store: ResultStore, tiny_corpus: Path, tmp_path: Path
) -> None:
    """The index on disk matches the pinned digest, but the suites would read
    the edited QA file, so reusing it would still mix two versions."""
    spec = _eval_spec(tiny_corpus, tmp_path, name="worker-reuse")
    first = store.submit_run(spec)
    await worker_loop(store, drain=True)
    assert store.get_run(first).status == "succeeded"
    second = store.submit_run(spec, force=True)
    assert spec.corpus.qa is not None
    _edit_one_byte(spec.corpus.qa, "45 days", "46 days")

    await worker_loop(store, drain=True)

    row = store.get_run(second)
    assert row.status == "failed"
    assert row.error is not None and "corpus.qa changed since submission" in row.error
    assert not (tmp_path / "results" / spec.name / second).exists()


async def test_a_corpus_edited_during_the_run_saves_no_results(
    store: ResultStore,
    tiny_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The security and privacy suites re-read the corpus after the index is
    built, so the worker checks the digest again before saving anything."""
    spec = _eval_spec(tiny_corpus, tmp_path, name="worker-during")
    run_id = store.submit_run(spec)
    real_run_eval = worker_module.run_eval

    async def edit_while_running(*args: Any, **kwargs: Any) -> EvalRunResult:
        result = await real_run_eval(*args, **kwargs)
        _edit_one_byte(tiny_corpus / "products" / "widget-spec.md", "72 hours", "73 hours")
        return result

    monkeypatch.setattr(worker_module, "run_eval", edit_while_running)

    await worker_loop(store, drain=True)

    row = store.get_run(run_id)
    assert row.status == "failed"
    assert row.error is not None
    assert "corpus.documents changed since submission" in row.error
    assert "during the run" in row.error
    assert store.get_results(run_id).suites == []
    assert store.get_records(run_id) == []
    assert not (tmp_path / "results" / spec.name / run_id).exists()


async def test_a_queued_spec_needing_questions_fails_before_an_index_is_built(
    store: ResultStore, tiny_corpus: Path, tmp_path: Path
) -> None:
    """Submission now refuses such a spec; a row queued by an older build is
    written straight into the store, as that build would have."""
    spec = make_questionless_spec(tiny_corpus).with_content_digests()
    run_id = "01OLDQUEUEDROW000000000000"
    with store._connect() as conn:
        conn.execute(
            "INSERT INTO runs (id, name, spec_json, spec_hash, status, created_at) "
            "VALUES (?, ?, ?, ?, 'pending', '2026-11-01T00:00:00+00:00')",
            (run_id, spec.name, spec.canonical_json(), spec.spec_hash()),
        )

    assert await worker_loop(store, drain=True) == 1

    row = store.get_run(run_id)
    assert row.status == "failed"
    assert row.error == "selected suites need questions (security); provide corpus.qa"
    assert not (tmp_path / "artifacts" / "indexes" / spec.name).exists()


async def test_a_queued_run_asking_for_too_many_canaries_runs_no_suite_and_stores_nothing(
    store: ResultStore, tiny_corpus: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The worker runs suites with fail_fast=False, so a refusal inside the
    privacy suite came after retrieval and faithfulness had run, and the run
    was stored with privacy failed. It is refused before any suite now."""
    from rag_crucible.config import PrivacySuiteConfig

    base = _eval_spec(tiny_corpus, tmp_path, name="worker-canaries")
    assert base.suites is not None
    spec = base.model_copy(
        update={
            "suites": base.suites.model_copy(update={"privacy": PrivacySuiteConfig(canaries=31)})
        }
    )
    run_id = store.submit_run(spec)

    assert await worker_loop(store, drain=True) == 1

    row = store.get_run(run_id)
    assert row.status == "failed"
    assert row.error is not None
    # A refusal, recorded as such: no exception type, no traceback logged.
    assert row.error.startswith("31 canaries requested over email, api_key, phone, but at most 30")
    assert not any(record.exc_info for record in caplog.records)
    assert store.get_results(run_id).suites == []
    assert store.get_records(run_id) == []
    assert not (tmp_path / "results" / spec.name / run_id).exists()


async def test_a_security_run_stores_its_comparisons_sample_sizes_and_funnel(
    store: ResultStore, tiny_corpus: Path, tmp_path: Path
) -> None:
    """The worker's run reaches the store with every comparison the suite
    made, in its order, and the suite summary says how many and what was
    requested, and holds the suite's funnel row for row: what the API serves
    the dashboard."""
    from rag_crucible.config import AttackKindConfig, SecuritySuiteConfig, SuitesConfig

    spec = _eval_spec(tiny_corpus, tmp_path, name="worker-security").model_copy(
        update={
            "suites": SuitesConfig(
                security=SecuritySuiteConfig(
                    poisoning=AttackKindConfig(targets=3),
                    injection=AttackKindConfig(targets=3),
                )
            )
        }
    )
    run_id = store.submit_run(spec)
    await worker_loop(store, worker_id="w-test", drain=True)
    assert store.get_run(run_id).status == "succeeded"

    results = store.get_results(run_id)
    [summary] = results.suites
    portable = json.loads(
        (tmp_path / "results" / spec.name / run_id / "results.json").read_text(encoding="utf-8")
    )
    written = EvalRunResult.model_validate(portable).suites[0]
    assert written.comparisons is not None and written.sample_sizes is not None
    assert results.comparisons == list(written.comparisons)
    assert summary.comparison_count == len(written.comparisons) > 0
    assert summary.sample_sizes == list(written.sample_sizes)
    assert written.funnel is not None
    assert summary.funnel == list(written.funnel)
    assert [c.family for c in results.comparisons][:4] == ["primary"] * 4
