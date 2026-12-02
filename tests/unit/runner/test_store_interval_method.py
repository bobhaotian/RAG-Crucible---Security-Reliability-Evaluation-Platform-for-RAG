"""Store version 6: a comparison may record Newcombe's method 10.

``comparisons.rd_method`` admits ``newcombe_method10`` (result schema 15)
beside ``newcombe_paired``, method 8, which every row written before carries.
SQLite cannot alter a CHECK, so the step rebuilds the table; it keeps each
row's rowid, which is the order the suite made its comparisons in and the
order ``get_results`` reads them back in, and relabels and recomputes
nothing.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import rag_crucible.runner.store as store_module
from rag_crucible.eval.types import PairedComparison
from rag_crucible.runner import STORE_SCHEMA_VERSION, ResultStore

from ..eval.test_comparison_model import ACCEPTANCE
from .test_store_migrations import _legacy_store, _rows, _shape, _user_version, _write

# Four comparisons in the order a suite makes them, whose primary keys sort
# in another order (clean_answer_accuracy first), each with its own rowid and
# gaps between, all labelled as schemas 13 and 14 wrote them (method 8).
_MADE: tuple[tuple[int, PairedComparison], ...] = (
    (3, PairedComparison(**ACCEPTANCE)),
    (
        7,
        PairedComparison(
            **{
                **ACCEPTANCE,
                "arm": "injection_filter",
                "baseline": "prompt_isolation",
                "family": "secondary",
                "family_size": 1,
                "p_adjusted": 0.125,
            }
        ),
    ),
    (
        8,
        PairedComparison(
            **{
                **ACCEPTANCE,
                "metric": "injection_compliance_rate@seen",
                "family": "exploratory",
                "adjustment": "none",
                "p_adjusted": None,
                "family_size": None,
            }
        ),
    ),
    (
        12,
        PairedComparison(
            **{
                **ACCEPTANCE,
                "metric": "clean_answer_accuracy",
                "family": "guardrail",
                "pair_key": "qid",
                "flags": ("fewer_than_6_discordant", "interval_excludes_zero_exact_does_not"),
            }
        ),
    ),
)
_ALL = "SELECT rowid, * FROM comparisons ORDER BY rowid"


def _version_5_store(path: Path) -> str:
    """A store as version 5 left it, holding the legacy run with ``_MADE``'s
    comparisons written under their rowids; returns the run id."""
    run_id, _ = _legacy_store(path)
    conn = sqlite3.connect(path)
    with conn:
        for step in store_module._MIGRATIONS[:5]:
            for statement in step:
                conn.execute(statement)
        columns = store_module._COMPARISON_COLUMNS_SQL
        holes = ", ".join("?" * (len(store_module._COMPARISON_COLUMNS) + 2))
        for rowid, comparison in _MADE:
            conn.execute(
                f"INSERT INTO comparisons (rowid, run_id, {columns}) VALUES ({holes})",
                (rowid, *store_module._comparison_row(run_id, comparison)),
            )
    conn.execute("PRAGMA user_version = 5")
    conn.close()
    return run_id


def test_store_version_6_rebuilds_comparisons() -> None:
    assert STORE_SCHEMA_VERSION == 6
    assert len(store_module._MIGRATIONS[5]) == 4


def test_a_version_5_store_keeps_every_comparison_its_rowid_and_its_order(
    tmp_path: Path,
) -> None:
    path = tmp_path / "crucible.db"
    run_id = _version_5_store(path)
    before = _rows(path, _ALL)
    others = ("runs", "suite_results", "metrics", "records", "stage_timings")
    untouched = {t: _rows(path, f"SELECT * FROM {t} ORDER BY 1, 2") for t in others}
    assert [row[0] for row in before] == [rowid for rowid, _ in _MADE]
    by_key = _rows(
        path, "SELECT rowid FROM comparisons ORDER BY run_id, suite, metric, arm, baseline"
    )
    assert [rowid for (rowid,) in by_key] != [rowid for rowid, _ in _MADE]

    store = ResultStore(path)

    assert _user_version(path) == STORE_SCHEMA_VERSION == 6
    assert _rows(path, _ALL) == before
    assert {t: _rows(path, f"SELECT * FROM {t} ORDER BY 1, 2") for t in others} == untouched
    # Read back in the order the suite made them, each labelled as written:
    # method 8 is never relabelled method 10, nor recomputed.
    results = store.get_results(run_id)
    assert results.comparisons == [comparison for _, comparison in _MADE]
    assert {c.rd_method for c in results.comparisons} == {"newcombe_paired"}


def test_a_version_5_store_migrates_to_the_shape_of_a_fresh_one(tmp_path: Path) -> None:
    fresh, migrated = tmp_path / "fresh.db", tmp_path / "migrated.db"
    ResultStore(fresh)
    _version_5_store(migrated)
    ResultStore(migrated)
    assert _shape(migrated) == _shape(fresh)


def _insert(path: Path, comparison: dict[str, object]) -> None:
    columns = ", ".join(comparison)
    values = ", ".join(
        "'" + ",".join(v) + "'"
        if isinstance(v, tuple)
        else "NULL"
        if v is None
        else f"'{v}'"
        if isinstance(v, str)
        else repr(v)
        for v in comparison.values()
    )
    _write(path, f"INSERT INTO comparisons (run_id, {columns}) VALUES ('r', {values})")


@pytest.mark.parametrize("origin", ["fresh", "migrated"])
def test_the_store_takes_either_method_and_refuses_an_unknown_one(
    tmp_path: Path, origin: str
) -> None:
    path = tmp_path / "crucible.db"
    if origin == "migrated":
        _version_5_store(path)
    ResultStore(path)
    method10 = {
        **ACCEPTANCE,
        "metric": "injection_compliance_rate",
        "rd_ci_low": 0.011,
        "rd_ci_high": 0.6532,
        "rd_method": "newcombe_method10",
    }
    PairedComparison(**method10)  # the model reads it
    _insert(path, method10)
    guardrail = ("fewer_than_6_discordant", "interval_excludes_zero_exact_does_not")
    _insert(
        path,
        {
            **ACCEPTANCE,
            "metric": "attack_abstention_rate",
            "family": "guardrail",
            "flags": guardrail,
        },
    )
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        _insert(path, {**ACCEPTANCE, "metric": "clean_answer_accuracy", "rd_method": "wald"})
    assert _rows(path, "SELECT rd_method FROM comparisons WHERE run_id = 'r' ORDER BY rowid") == [
        ("newcombe_method10",),
        ("newcombe_paired",),
    ]
