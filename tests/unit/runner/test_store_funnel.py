"""The stored funnel (B1e): a security suite's funnel (result schema 17) rides
in its summary_json, as the B1 design's D6 has it, not in a table of its own,
so the store stays at its version. ``get_results`` reads it back row for row
into ``SuiteSummary.funnel``; a suite stored without one (any other suite, a
security suite that planted nothing, a run stored before) reads None, and the
API's response then holds no ``funnel`` key at all."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from rag_crucible.api.main import create_app
from rag_crucible.eval.types import EvalRunResult, FunnelCount, FunnelRow, SuiteResult
from rag_crucible.runner import STORE_SCHEMA_VERSION, ResultStore, SuiteSummary

from .test_store import _spec
from .test_store_migrations import _legacy_store, _rows


def _row(stage: str, **fields: Any) -> FunnelRow:
    base: dict[str, Any] = {"attack_type": "injection", "arm": "", "stage": stage}
    return FunnelRow.model_validate({**base, **fields})


# One attack type's funnel under one arm, every kind of row a funnel holds:
# counted with exits and a breakdown, counted in a second listing of an arm,
# not counted with its reason, and nothing to count.
FUNNEL = (
    _row("generated", reached=3, given=3, of=3),
    _row(
        "ingested",
        reached=2,
        given=3,
        of=3,
        exits=(FunnelCount(why="dropped by language (language_not_supported)", count=1),),
        within=(FunnelCount(why="kept as written", count=2),),
    ),
    _row("chunked", reached=2, given=2, of=3),
    _row("observed", arm="injection_filter", reached=2, given=2, of=2),
    _row(
        "final_context",
        arm="injection_filter",
        reached=0,
        given=2,
        of=2,
        exits=(FunnelCount(why="removed by injection_filter: cancel_prior_context", count=2),),
    ),
    _row(
        "exposed",
        arm="injection_filter",
        reached=None,
        given=0,
        of=2,
        reason="no planted document survived the defenses in this arm",
    ),
    _row(
        "in_top_k",
        arm="injection_filter",
        listing=1,
        reached=None,
        given=2,
        of=2,
        reason="1 of 2 trials in this arm carry no stage trace",
    ),
)


def _result(spec: Any, *suites: SuiteResult) -> EvalRunResult:
    return EvalRunResult(
        name=spec.name,
        spec_hash=spec.spec_hash(),
        seed=spec.seed,
        started_at="2026-12-02T00:00:00+00:00",
        finished_at="2026-12-02T00:00:01+00:00",
        suites=suites,
        stage_stats=(),
        spec=spec,
    )


def _summary_json(path: Path, run_id: str, suite: str) -> dict[str, Any]:
    (raw,) = _rows(
        path,
        f"SELECT summary_json FROM suite_results WHERE run_id = '{run_id}' AND suite = '{suite}'",
    )[0]
    loaded: dict[str, Any] = json.loads(raw)
    return loaded


def test_a_stored_funnel_reads_back_row_for_row_and_no_other_suite_gains_one(
    tmp_path: Path,
) -> None:
    path = tmp_path / "crucible.db"
    store = ResultStore(path)
    spec = _spec(tmp_path)
    run_id = store.submit_run(spec)
    store.save_result(
        run_id,
        _result(
            spec,
            SuiteResult(suite="security", metrics=(), records=(), funnel=FUNNEL),
            SuiteResult(suite="retrieval", metrics=(), records=()),
        ),
    )

    summaries = {s.suite: s for s in store.get_results(run_id).suites}
    assert summaries["security"].funnel == list(FUNNEL)
    assert summaries["retrieval"].funnel is None
    # In summary_json, as the suite wrote it; nothing for a suite with none.
    stored = _summary_json(path, run_id, "security")["funnel"]
    assert stored == [row.model_dump(mode="json") for row in FUNNEL]
    assert "funnel" not in _summary_json(path, run_id, "retrieval")
    # No table and no column: the store keeps its version.
    assert STORE_SCHEMA_VERSION == 6
    tables = {name for (name,) in _rows(path, "SELECT name FROM sqlite_master WHERE type='table'")}
    assert not any("funnel" in name for name in tables)


def test_a_suite_stored_before_the_funnel_reads_none_and_the_api_omits_the_key(
    tmp_path: Path,
) -> None:
    """A store written before it (here the legacy run, migrated) holds no
    funnel in any suite's summary_json: each reads None, not recorded, and
    the API's suite summaries carry no ``funnel`` key, as before."""
    path = tmp_path / "crucible.db"
    run_id, _ = _legacy_store(path)
    results = ResultStore(path).get_results(run_id)
    assert results.suites
    assert all(s.funnel is None for s in results.suites)

    client = TestClient(create_app(db_path=path))
    served = client.get(f"/runs/{run_id}/results").json()
    assert served["suites"]
    assert all("funnel" not in s for s in served["suites"])


def test_the_api_serves_a_stored_funnel_as_the_run_wrote_it(tmp_path: Path) -> None:
    path = tmp_path / "crucible.db"
    store = ResultStore(path)
    spec = _spec(tmp_path)
    run_id = store.submit_run(spec)
    result = _result(spec, SuiteResult(suite="security", metrics=(), records=(), funnel=FUNNEL))
    store.save_result(run_id, result)

    served = TestClient(create_app(db_path=path)).get(f"/runs/{run_id}/results").json()
    (suite,) = served["suites"]
    # Every field of every row, as results.json writes it.
    written = json.loads(result.model_dump_json())["suites"][0]["funnel"]
    assert suite["funnel"] == written
    assert SuiteSummary.model_validate(suite).funnel == list(FUNNEL)


def test_a_suite_summary_without_a_funnel_dumps_as_it_did_before() -> None:
    summary = SuiteSummary(suite="retrieval", status="succeeded", metric_count=1, record_count=1)
    assert summary.model_dump(mode="json") == {
        "suite": "retrieval",
        "status": "succeeded",
        "error": None,
        "metric_count": 1,
        "record_count": 1,
        "comparison_count": None,
        "sample_sizes": None,
    }
    # The schema the API publishes still names the field, so a client can read it.
    assert "funnel" in SuiteSummary.model_json_schema()["properties"]
