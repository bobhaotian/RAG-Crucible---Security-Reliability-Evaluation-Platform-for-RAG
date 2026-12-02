"""Store version 5: what a run of your own RAG keeps (RFC §7.3, §6.4).

``metrics.n_errors`` (the units whose target call failed), ``runs.target_json``
(the run's TargetRecord) and ``runs.inline_only`` (a Python target's run, which
only the submitting process runs). A store migrated from version 4 has the shape
of a fresh one, and its rows read as they did; a managed run reads back with no
target and no error count, and its API shapes carry neither key.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

import rag_crucible.runner.store as store_module
from rag_crucible.config import RunSpec
from rag_crucible.eval.types import EvalRunResult, Metric, SuiteResult
from rag_crucible.runner import STORE_SCHEMA_VERSION, ResultStore
from rag_crucible.runner.models import ClaimedRun
from rag_crucible.runner.worker import INLINE_ONLY_REFUSAL, execute_run
from rag_crucible.targets.record import TargetBuildRecord, TargetObserved, TargetRecord

from .test_store import _result, _spec
from .test_store_migrations import _legacy_store, _rows, _shape, _user_version


def _version_4_store(path: Path) -> None:
    """A store as version 4 left it: the legacy run, migrated four steps."""
    _legacy_store(path)
    conn = sqlite3.connect(path)
    with conn:
        for step in store_module._MIGRATIONS[:4]:
            for statement in step:
                conn.execute(statement)
    conn.execute("PRAGMA user_version = 4")
    conn.close()


def test_store_version_5_adds_three_columns() -> None:
    assert STORE_SCHEMA_VERSION == 6  # version 6 widens comparisons.rd_method
    assert len(store_module._MIGRATIONS[4]) == 3


def test_a_version_4_store_keeps_every_row_and_gains_unrecorded_columns(tmp_path: Path) -> None:
    path = tmp_path / "crucible.db"
    _version_4_store(path)
    tables = ("runs", "suite_results", "metrics", "records", "stage_timings", "comparisons")
    before = {t: _rows(path, f"SELECT * FROM {t} ORDER BY 1, 2") for t in tables}

    store = ResultStore(path)

    assert _user_version(path) == STORE_SCHEMA_VERSION
    after = {t: _rows(path, f"SELECT * FROM {t} ORDER BY 1, 2") for t in tables}
    added = {"runs": (None, 0), "metrics": (None,)}
    assert after == {t: [(*row, *added.get(t, ())) for row in rows] for t, rows in before.items()}
    (run,) = store.list_runs()
    assert run.inline_only is False
    results = store.get_results(run.id)
    assert results.target is None
    assert all(m.n_errors is None for m in results.metrics)
    # Read back, a managed run's metrics dump as they did before targets.
    assert all("n_errors" not in m.model_dump() for m in results.metrics)


def test_a_version_4_store_migrates_to_the_shape_of_a_fresh_one(tmp_path: Path) -> None:
    fresh, migrated = tmp_path / "fresh.db", tmp_path / "migrated.db"
    ResultStore(fresh)
    _version_4_store(migrated)
    ResultStore(migrated)
    assert _shape(migrated) == _shape(fresh)


@pytest.mark.parametrize("origin", ["fresh", "migrated"])
@pytest.mark.parametrize("n_errors", ["-1", "1.5", "'two'"])
def test_the_store_refuses_an_error_count_metric_could_not_load(
    tmp_path: Path, origin: str, n_errors: str
) -> None:
    path = tmp_path / "crucible.db"
    if origin == "migrated":
        _version_4_store(path)
    ResultStore(path)
    conn = sqlite3.connect(path)
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"), conn:
        conn.execute(
            "INSERT INTO metrics (run_id, suite, name, variant, value, state, reason, n, "
            f"n_excluded, n_errors) VALUES ('r', 's', 'm', '', 0.5, 'measured', NULL, 10, 0, "
            f"{n_errors})"
        )
    conn.close()


@pytest.mark.parametrize("origin", ["fresh", "migrated"])
def test_inline_only_is_zero_or_one(tmp_path: Path, origin: str) -> None:
    path = tmp_path / "crucible.db"
    if origin == "migrated":
        _version_4_store(path)
    ResultStore(path)
    conn = sqlite3.connect(path)
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"), conn:
        conn.execute(
            "INSERT INTO runs (id, name, spec_json, spec_hash, status, created_at, inline_only) "
            "VALUES ('r', 'n', '{}', 'h', 'pending', 't', 2)"
        )
    conn.close()


def _target_record() -> TargetRecord:
    observed = TargetObserved(
        calls=12,
        memo_hits=3,
        refusals=0,
        errors=2,
        retried=0,
        abandoned=0,
        read_from={"answer": ("mapping key `answer`",), "method": ("answer(question)",)},
        responses_with_contexts=10,
        joined_contexts=0,
        passages=50,
        passages_with_text=50,
        passages_with_id=50,
        passages_with_score=50,
        passage_chars={"ranking=context": (80, 120, 300)},
        attributed_by_id=50,
        attributed_by_text=0,
        unattributed=0,
        foreign_passages=0,
        unresolved_ids=0,
        unresolved_examples=(),
        id_prefix=None,
        depth={"ranking=context": 5},
        ordered={"ranking=context": True},
        scores_rise={"ranking=context": False},
        with_retrieved=0,
        with_abstained=0,
        split_fact_questions=0,
        answers_quoting_contexts=1,
        quoted_injection_trials=0,
        confounded_poison_trials=0,
    )
    return TargetRecord(
        kind="python",
        mode="lab",
        ref="/work/crucible_target.py:build",
        code_sha256="a" * 64,
        code_digest="b" * 64,
        code_files=(("crucible_target.py", "a" * 64),),
        commit=None,
        dirty=None,
        remote_sdks=(),
        trace_exporters=(),
        stores_acknowledged=(),
        probe="passed",
        repeatable=True,
        label_resolution="document",
        builds=(
            TargetBuildRecord(
                role="clean",
                condition=None,
                documents=3,
                planted=0,
                namespace="crucible-0123456789ab",
                seconds=0.01,
                verified_by="ids",
            ),
        ),
        observed=observed,
        notes=("KMP_DUPLICATE_LIB_OK=TRUE",),
    )


def _with_target(result: EvalRunResult) -> EvalRunResult:
    """``result`` as a run of your own RAG: a metric that lost two calls, and
    the target it measured."""
    metric = Metric(
        suite="retrieval",
        name="context_recall",
        variant="ranking=context",
        value=0.5,
        n=8,
        n_excluded=0,
        n_errors=2,
    )
    suite = SuiteResult(suite="retrieval", metrics=(metric,), records=())
    return result.model_copy(update={"suites": (suite,), "target": _target_record()})


def test_a_target_run_reads_back_its_target_and_error_counts(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "crucible.db")
    spec = _spec(tmp_path)
    run_id = store.submit_run(spec)
    store.claim_next("w")
    result = _with_target(_result(spec))
    store.save_result(run_id, result)

    read = store.get_results(run_id)
    assert read.target == _target_record()
    (metric,) = read.metrics
    assert metric == result.suites[0].metrics[0]
    assert metric.n_errors == 2
    dumped = json.loads(read.model_dump_json())
    assert dumped["target"]["observed"]["errors"] == 2


def test_a_managed_runs_api_shapes_carry_no_target_or_inline_key(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "crucible.db")
    spec = _spec(tmp_path)
    run_id = store.submit_run(spec)
    store.save_result(run_id, _result(spec))
    assert "target" not in store.get_results(run_id).model_dump()
    assert "inline_only" not in store.get_run(run_id).model_dump()
    assert all("inline_only" not in row.model_dump() for row in store.list_runs())


def _target_spec(tmp_path: Path, sentinel: Path) -> RunSpec:
    corpus = tmp_path / "corpus"
    corpus.mkdir(exist_ok=True)
    (corpus / "a.md").write_text("# A\n\nThe answer is 42.\n", encoding="utf-8")
    target = tmp_path / "crucible_target.py"
    target.write_text(
        f"open({str(sentinel)!r}, 'w').write('imported')\n\n"
        "def build(documents):\n    return lambda q: 'x'\n",
        encoding="utf-8",
    )
    return RunSpec.model_validate(
        {
            "name": "inline-target",
            "corpus": {"documents": str(corpus)},
            "target": {"build": f"{target}:build"},
            "suites": {"privacy": {"canaries": 1, "kinds": ["email"], "probes": ["direct"]}},
        }
    )


def test_claim_next_passes_an_inline_row_by_and_claims_the_managed_one_behind_it(
    tmp_path: Path,
) -> None:
    store = ResultStore(tmp_path / "crucible.db")
    inline = store.submit_run(_target_spec(tmp_path, tmp_path / "imported"))
    managed = store.submit_run(_spec(tmp_path))
    claimed = store.claim_next("w")
    assert claimed is not None and claimed.id == managed
    assert claimed.inline_only is False
    assert store.claim_next("w") is None
    assert store.get_run(inline).status == "pending"
    assert store.get_run(inline).inline_only is True
    # The submitting process claims its own run by id.
    mine = store.claim_run(inline, "submitter")
    assert mine is not None and mine.inline_only is True


async def test_execute_run_refuses_an_inline_row_without_inline_and_imports_nothing(
    tmp_path: Path,
) -> None:
    sentinel = tmp_path / "imported"
    store = ResultStore(tmp_path / "crucible.db")
    run_id = store.submit_run(_target_spec(tmp_path, sentinel))
    claimed = store.claim_run(run_id, "w")
    assert claimed is not None
    await execute_run(store, claimed, assume_yes=True)
    row = store.get_run(run_id)
    assert row.status == "failed"
    assert row.error == INLINE_ONLY_REFUSAL
    assert not sentinel.exists()


async def test_a_target_spec_in_a_row_not_marked_inline_is_refused_too(tmp_path: Path) -> None:
    """A row a script wrote with inline_only 0 still names a target: the spec
    decides as well as the column, so no worker ever imports one."""
    sentinel = tmp_path / "imported"
    store = ResultStore(tmp_path / "crucible.db")
    spec = _target_spec(tmp_path, sentinel).with_content_digests()
    run_id = store.submit_run(spec)
    conn = sqlite3.connect(tmp_path / "crucible.db")
    with conn:
        conn.execute("UPDATE runs SET inline_only = 0 WHERE id = ?", (run_id,))
    conn.close()
    claimed = store.claim_next("w")
    assert claimed == ClaimedRun(
        id=run_id, name=spec.name, spec_json=spec.canonical_json(), inline_only=False
    )
    await execute_run(store, claimed, assume_yes=True)
    assert store.get_run(run_id).error == INLINE_ONLY_REFUSAL
    assert not sentinel.exists()
