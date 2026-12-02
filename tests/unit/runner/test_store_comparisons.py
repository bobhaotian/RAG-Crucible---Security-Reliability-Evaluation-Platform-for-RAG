"""Store version 4: paired comparisons, and requested vs achieved per suite.

The comparisons table's CHECKs are PairedComparison's rules, so no row a
script writes can come back as a comparison the run did not make; a suite's
comparison_count and sample sizes ride in its summary_json, absent (not
recorded) for a run stored before them.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

import rag_crucible.runner.store as store_module
from rag_crucible.eval.types import (
    EvalRunResult,
    PairedComparison,
    SampleSize,
    SuiteResult,
)
from rag_crucible.runner import STORE_SCHEMA_VERSION, ResultStore

from ..eval.test_comparison_model import ACCEPTANCE
from .test_store import _spec
from .test_store_migrations import _legacy_store, _rows, _shape, _user_version, _write


def _version_3_store(path: Path) -> None:
    """A store as version 3 left it: the legacy run, migrated three steps."""
    _legacy_store(path)
    conn = sqlite3.connect(path)
    with conn:
        for step in store_module._MIGRATIONS[:3]:
            for statement in step:
                conn.execute(statement)
    conn.execute("PRAGMA user_version = 3")
    conn.close()


def test_a_version_3_store_gains_an_empty_comparisons_table_and_keeps_every_row(
    tmp_path: Path,
) -> None:
    path = tmp_path / "crucible.db"
    _version_3_store(path)
    tables = ("runs", "suite_results", "metrics", "records", "stage_timings")
    before = {t: _rows(path, f"SELECT * FROM {t} ORDER BY 1, 2") for t in tables}

    ResultStore(path)

    assert _user_version(path) == STORE_SCHEMA_VERSION == 6
    after = {t: _rows(path, f"SELECT * FROM {t} ORDER BY 1, 2") for t in tables}
    # Version 5 then appends its columns to each row, unrecorded: no target, no
    # errors counted, runnable by any worker; version 6 rebuilds the empty
    # comparisons table.
    added = {"runs": (None, 0), "metrics": (None,)}
    assert after == {t: [(*row, *added.get(t, ())) for row in rows] for t, rows in before.items()}
    assert _rows(path, "SELECT count(*) FROM comparisons") == [(0,)]


def test_a_version_3_store_migrates_to_the_shape_of_a_fresh_one(tmp_path: Path) -> None:
    fresh, migrated = tmp_path / "fresh.db", tmp_path / "migrated.db"
    ResultStore(fresh)
    _version_3_store(migrated)
    ResultStore(migrated)
    assert _shape(migrated) == _shape(fresh)


def test_an_older_run_reads_its_comparisons_and_sample_sizes_as_unrecorded(
    tmp_path: Path,
) -> None:
    """The legacy run made no comparison, and its summaries carry no count:
    every suite reads None, not 0, and the run's comparisons are empty."""
    path = tmp_path / "crucible.db"
    run_id, _ = _legacy_store(path)
    results = ResultStore(path).get_results(run_id)
    assert results.suites
    assert all(s.comparison_count is None and s.sample_sizes is None for s in results.suites)
    assert results.comparisons == []


def _comparison(**change: Any) -> PairedComparison:
    return PairedComparison(**{**ACCEPTANCE, **change})


def _result(spec: Any, *suites: SuiteResult) -> EvalRunResult:
    return EvalRunResult(
        name=spec.name,
        spec_hash=spec.spec_hash(),
        seed=spec.seed,
        started_at="2026-11-30T00:00:00+00:00",
        finished_at="2026-11-30T00:00:01+00:00",
        suites=suites,
        stage_stats=(),
        spec=spec,
    )


def test_every_comparison_and_sample_size_round_trips_in_order(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "crucible.db")
    spec = _spec(tmp_path)
    run_id = store.submit_run(spec)
    comparisons = (
        _comparison(),
        _comparison(arm="injection_filter", a=2, c=1, d=7, rd=0.1, rd_ci_low=-0.1049,
                    rd_ci_high=0.3148, p_exact=1.0, p_adjusted=1.0,
                    flags=("fewer_than_6_discordant", "floor_limited")),
        _comparison(metric="injection_compliance_rate@seen", family="exploratory",
                    adjustment="none", p_adjusted=None, family_size=None),
        # No flag at all: six one-way discordant pairs from six baseline wins.
        _comparison(arm="answer_integrity", a=0, b=6, c=0, d=4, rd=-0.6, rd_ci_low=-0.8,
                    rd_ci_high=-0.3, p_exact=0.03125, p_adjusted=0.0625, flags=()),
    )  # fmt: skip
    sizes = (
        SampleSize(
            unit="poison_targets",
            requested=100,
            achieved=56,
            available=56,
            note="the question set has 56",
        ),
        SampleSize(unit="clean_controls", requested=None, achieved=56, available=56),
    )
    store.save_result(
        run_id,
        _result(
            spec,
            SuiteResult(
                suite="security",
                metrics=(),
                records=(),
                comparisons=comparisons,
                sample_sizes=sizes,
            ),
            SuiteResult(suite="retrieval", metrics=(), records=()),
            SuiteResult(suite="privacy", metrics=(), records=(), comparisons=()),
        ),
    )
    results = store.get_results(run_id)
    assert results.comparisons == list(comparisons)
    summaries = {s.suite: s for s in results.suites}
    assert summaries["security"].comparison_count == 4
    assert summaries["security"].sample_sizes == list(sizes)
    # Compared and found none is 0; never compared is None.
    assert summaries["privacy"].comparison_count == 0
    assert summaries["retrieval"].comparison_count is None
    assert summaries["retrieval"].sample_sizes is None
    flags = _rows(tmp_path / "crucible.db", "SELECT flags FROM comparisons ORDER BY rowid")
    assert flags == [
        ("fewer_than_6_discordant,interval_excludes_zero_exact_does_not,floor_limited",),
        ("fewer_than_6_discordant,floor_limited",),
        ("fewer_than_6_discordant,interval_excludes_zero_exact_does_not,floor_limited",),
        ("",),
    ]
    summary = json.loads(
        _rows(
            tmp_path / "crucible.db",
            f"SELECT summary_json FROM suite_results WHERE run_id = '{run_id}' "
            "AND suite = 'retrieval'",
        )[0][0]
    )
    assert "comparison_count" not in summary and "sample_sizes" not in summary


# Each is one change to the acceptance comparison that PairedComparison refuses.
UNREADABLE = {
    "one arm twice": {"arm": "none"},
    "an unknown family": {"family": "tertiary"},
    "an unknown pair key": {"pair_key": "attack_id"},
    "an unknown method": {"rd_method": "wald"},
    "an unknown adjustment": {"adjustment": "bonferroni"},
    "cells that miss n_pairs": {"n_pairs": 11},
    "a negative cell": {"a": 7, "d": -1},
    "a fractional cell": {"a": 2.5, "d": 3.5},
    "no pair": {"n_pairs": 0, "a": 0, "b": 0, "c": 0, "d": 0},
    "rd that is not (c - b) / n": {"rd": 0.3, "rd_ci_low": 0.0},
    "an interval not holding rd": {"rd_ci_low": 0.41},
    "an interval past 1": {"rd_ci_high": 1.01},
    "an infinite bound": {"rd_ci_high": float("inf")},
    "a zero p": {"p_exact": 0.0},
    "a p over 1": {"p_exact": 1.5},
    "an unadjusted primary": {"adjustment": "none", "p_adjusted": None, "family_size": None},
    "an adjusted exploratory": {"family": "exploratory"},
    "an adjustment without its p": {"p_adjusted": None},
    "an adjustment without its family": {"family_size": None},
    "a family of none": {"family_size": 0},
    "a Holm p below p_exact": {"p_adjusted": 0.1},
    "a Holm p over family_size * p_exact": {"p_adjusted": 0.3},
    "flags the numbers do not give": {"flags": ("floor_limited",)},
    "no flags where the numbers give three": {"flags": ()},
    "a floor on a guardrail": {"family": "guardrail"},
}


def _sql(value: Any) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, tuple):
        return "'" + ",".join(value) + "'"
    if isinstance(value, str):
        return f"'{value}'"
    if value == float("inf"):
        return "9e999"
    return repr(value)


@pytest.mark.parametrize("origin", ["fresh", "migrated"])
@pytest.mark.parametrize("change", UNREADABLE.values(), ids=UNREADABLE.keys())
def test_the_store_refuses_a_comparison_the_model_could_not_load(
    tmp_path: Path, origin: str, change: dict[str, Any]
) -> None:
    fields = {**ACCEPTANCE, **change}
    with pytest.raises(ValidationError):
        PairedComparison(**fields)
    path = tmp_path / "crucible.db"
    if origin == "migrated":
        _version_3_store(path)
    ResultStore(path)
    columns = ", ".join(fields)
    values = ", ".join(_sql(v) for v in fields.values())
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        _write(path, f"INSERT INTO comparisons (run_id, {columns}) VALUES ('r', {values})")


@pytest.mark.parametrize("origin", ["fresh", "migrated"])
def test_the_store_accepts_the_acceptance_comparison_as_a_script_writes_it(
    tmp_path: Path, origin: str
) -> None:
    path = tmp_path / "crucible.db"
    if origin == "migrated":
        _version_3_store(path)
    ResultStore(path)
    columns = ", ".join(ACCEPTANCE)
    values = ", ".join(_sql(v) for v in ACCEPTANCE.values())
    _write(path, f"INSERT INTO comparisons (run_id, {columns}) VALUES ('r', {values})")
