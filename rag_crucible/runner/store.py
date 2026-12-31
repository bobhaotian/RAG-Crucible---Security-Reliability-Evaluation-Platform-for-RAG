"""SQLite result store — and the job queue (DESIGN.md §6-7).

Stdlib ``sqlite3`` behind a typed repository; no ORM by decision (single
writer, few tables, graders can ``sqlite3 crucible.db`` and look around).
The ``runs`` table doubles as the queue: workers claim the oldest pending row
with one atomic ``UPDATE … RETURNING``. WAL mode + busy timeout cover the
API-reads-while-worker-writes case. Connections are opened per operation —
cheap for SQLite and trivially thread-safe under FastAPI's threadpool.

The store is versioned in SQLite's ``PRAGMA user_version``. Opening one runs
whatever migrations it is behind on, in a single transaction, and refuses a
store written by a newer version. A fresh store is created at the latest
version directly. Record payloads written from version 1 on carry the result
schema they were serialised at (``records.payload_schema``), so a later reader
can migrate them; rows written before that hold NULL, meaning unknown.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

from rag_crucible.config import RunSpec, identity_json_of
from rag_crucible.eval.stats import IntervalMethod
from rag_crucible.eval.types import (
    COMPARISON_ALPHA,
    K_TOLERANCE,
    MIN_DISCORDANT,
    RESULT_SCHEMA_VERSION,
    ComparisonAdjustment,
    ComparisonFamily,
    DifferenceMethod,
    EvalRunResult,
    FunnelRow,
    Metric,
    MetricState,
    PairedComparison,
    PairKey,
    SampleSize,
)
from rag_crucible.obs.aggregate import StageStats
from rag_crucible.runner.ids import new_run_id
from rag_crucible.runner.models import (
    ClaimedRun,
    RecordRow,
    RunResults,
    RunRow,
    RunStatus,
    SuiteSummary,
)
from rag_crucible.targets.record import TargetRecord

# The metrics CHECKs enforce Metric's own rules in SQL, so a row a script or
# an older writer puts in is one this build can read back: a state from the
# MetricState literal, a value exactly when measured and never infinite (9e999
# is SQLite's infinity; NaN is stored as NULL), and a non-blank reason whenever
# the state is not "measured". "Blank" here is ASCII whitespace; Python's
# str.strip also strips rarer Unicode spaces, which is the one place the two
# can disagree. A value is a number, the counts n and n_excluded are
# non-negative integers, and a measured row is never computed over zero units.
# The interval columns follow Metric's interval rules: all NULL on a row that
# was not measured; k an integer between 0 and n that agrees with the value
# to its four places; n_clusters an integer between 1 and n; both bounds or
# neither, finite and holding the value; and a method, from IntervalMethod,
# exactly when there are bounds.
# Adding a MetricState or an IntervalMethod changes this DDL, so it needs a
# store migration (a metrics rebuild: SQLite cannot alter a CHECK in place),
# and an older build from versioning on then refuses the store instead of
# failing on a state it cannot read.
_STATES_SQL = ", ".join(f"'{state}'" for state in get_args(MetricState))
_METHODS_SQL = ", ".join(f"'{method}'" for method in get_args(IntervalMethod))
_BLANK_SQL = "char(32, 9, 10, 11, 12, 13)"
# repr keeps the literal exact, so SQL and Metric round at the same place.
_K_TOLERANCE_SQL = repr(K_TOLERANCE)


def _sql_set(literal: object) -> str:
    return ", ".join(f"'{value}'" for value in get_args(literal))


# The comparisons CHECKs are PairedComparison's rules (rag_crucible.eval.types):
# two different arms; a family, pair key, method and adjustment from their
# literals; a, b, c and d non-negative integers summing to n_pairs >= 1; rd
# equal to (c - b) / n_pairs to its four places, inside a finite interval
# within [-1, 1]; an exact p in (0, 1]; exploratory comparisons, and only
# they, unadjusted, with p_adjusted and family_size given exactly when
# adjusted and the Holm p between p_exact and min(1, family_size * p_exact);
# and flags, stored comma-joined, equal to comparison_flags of the numbers.
# Adding a value to one of those literals changes this DDL, so it needs a
# store migration that rebuilds comparisons, as version 6 did when
# DifferenceMethod gained newcombe_method10.
_FAMILIES_SQL = _sql_set(ComparisonFamily)
_PAIR_KEYS_SQL = _sql_set(PairKey)
_DIFFERENCE_METHODS_SQL = _sql_set(DifferenceMethod)
_ADJUSTMENTS_SQL = _sql_set(ComparisonAdjustment)
_ALPHA_SQL = repr(COMPARISON_ALPHA)
_FLAGS_SQL = (
    f"rtrim(CASE WHEN b + c < {MIN_DISCORDANT} THEN 'fewer_than_6_discordant,' ELSE '' END "
    f"|| CASE WHEN (rd_ci_low > 0 OR rd_ci_high < 0) AND p_exact > {_ALPHA_SQL} "
    "THEN 'interval_excludes_zero_exact_does_not,' ELSE '' END "
    f"|| CASE WHEN family != 'guardrail' AND a + b < {MIN_DISCORDANT} "
    "THEN 'floor_limited,' ELSE '' END, ',')"
)
# The latest schema, one statement per entry: ``_migrate`` runs them inside a
# transaction it opened, and ``executescript`` would commit that early. A fresh
# store is created from this directly, at STORE_SCHEMA_VERSION.
_SCHEMA: tuple[str, ...] = (
    """
    CREATE TABLE runs (
      id           TEXT PRIMARY KEY,
      name         TEXT NOT NULL,
      spec_json    TEXT NOT NULL,
      spec_hash    TEXT NOT NULL,
      status       TEXT NOT NULL,
      error        TEXT,
      claimed_by   TEXT,
      created_at   TEXT NOT NULL,
      started_at   TEXT,
      finished_at  TEXT,
      target_json  TEXT,
      inline_only  INTEGER NOT NULL DEFAULT 0 CHECK (inline_only IN (0, 1))
    )
    """,
    "CREATE INDEX idx_runs_status ON runs(status, created_at)",
    "CREATE INDEX idx_runs_spec_hash ON runs(spec_hash)",
    """
    CREATE TABLE suite_results (
      run_id       TEXT NOT NULL REFERENCES runs(id),
      suite        TEXT NOT NULL,
      status       TEXT NOT NULL,
      error        TEXT,
      summary_json TEXT NOT NULL,
      PRIMARY KEY (run_id, suite)
    )
    """,
    f"""
    CREATE TABLE metrics (
      run_id   TEXT NOT NULL REFERENCES runs(id),
      suite    TEXT NOT NULL,
      name     TEXT NOT NULL,
      variant  TEXT NOT NULL DEFAULT '',
      value    REAL,
      state    TEXT NOT NULL DEFAULT 'measured',
      reason   TEXT,
      n          INTEGER,
      n_excluded INTEGER,
      k          INTEGER,
      n_clusters INTEGER,
      ci_low     REAL,
      ci_high    REAL,
      method     TEXT,
      n_errors   INTEGER CHECK (n_errors IS NULL OR (typeof(n_errors) = 'integer'
                                                     AND n_errors >= 0)),
      PRIMARY KEY (run_id, suite, name, variant),
      CHECK (state IN ({_STATES_SQL})),
      CHECK ((value IS NULL) = (state != 'measured')),
      CHECK (value IS NULL OR abs(value) < 9e999),
      CHECK (state = 'measured' OR coalesce(length(trim(reason, {_BLANK_SQL})), 0) > 0),
      CHECK (value IS NULL OR typeof(value) IN ('real', 'integer')),
      CHECK (n IS NULL OR (typeof(n) = 'integer' AND n >= 0)),
      CHECK (n_excluded IS NULL OR (typeof(n_excluded) = 'integer' AND n_excluded >= 0)),
      CHECK (state != 'measured' OR n IS NULL OR n >= 1),
      CHECK (state = 'measured' OR (k IS NULL AND n_clusters IS NULL AND ci_low IS NULL
                                    AND ci_high IS NULL AND method IS NULL)),
      CHECK (k IS NULL OR (typeof(k) = 'integer' AND n IS NOT NULL AND k >= 0 AND k <= n
                           AND abs(value - CAST(k AS REAL) / n) <= {_K_TOLERANCE_SQL})),
      CHECK (n_clusters IS NULL OR (typeof(n_clusters) = 'integer' AND n IS NOT NULL
                                    AND n_clusters >= 1 AND n_clusters <= n)),
      CHECK ((ci_low IS NULL) = (ci_high IS NULL)),
      CHECK ((method IS NULL) = (ci_low IS NULL)),
      CHECK (method IS NULL OR method IN ({_METHODS_SQL})),
      CHECK (ci_low IS NULL OR (typeof(ci_low) IN ('real', 'integer')
                                AND typeof(ci_high) IN ('real', 'integer')
                                AND abs(ci_low) < 9e999 AND abs(ci_high) < 9e999
                                AND ci_low <= value AND value <= ci_high))
    )
    """,
    f"""
    CREATE TABLE comparisons (
      run_id      TEXT NOT NULL REFERENCES runs(id),
      suite       TEXT NOT NULL,
      metric      TEXT NOT NULL,
      arm         TEXT NOT NULL,
      baseline    TEXT NOT NULL,
      family      TEXT NOT NULL,
      pair_key    TEXT NOT NULL,
      n_pairs     INTEGER NOT NULL,
      a           INTEGER NOT NULL,
      b           INTEGER NOT NULL,
      c           INTEGER NOT NULL,
      d           INTEGER NOT NULL,
      rd          REAL NOT NULL,
      rd_ci_low   REAL NOT NULL,
      rd_ci_high  REAL NOT NULL,
      rd_method   TEXT NOT NULL,
      p_exact     REAL NOT NULL,
      p_adjusted  REAL,
      adjustment  TEXT NOT NULL,
      family_size INTEGER,
      flags       TEXT NOT NULL,
      PRIMARY KEY (run_id, suite, metric, arm, baseline),
      CHECK (arm != baseline),
      CHECK (family IN ({_FAMILIES_SQL})),
      CHECK (pair_key IN ({_PAIR_KEYS_SQL})),
      CHECK (rd_method IN ({_DIFFERENCE_METHODS_SQL})),
      CHECK (adjustment IN ({_ADJUSTMENTS_SQL})),
      CHECK (typeof(n_pairs) = 'integer' AND typeof(a) = 'integer' AND typeof(b) = 'integer'
             AND typeof(c) = 'integer' AND typeof(d) = 'integer'),
      CHECK (n_pairs >= 1 AND a >= 0 AND b >= 0 AND c >= 0 AND d >= 0
             AND a + b + c + d = n_pairs),
      CHECK (typeof(rd) IN ('real', 'integer') AND typeof(rd_ci_low) IN ('real', 'integer')
             AND typeof(rd_ci_high) IN ('real', 'integer')
             AND typeof(p_exact) IN ('real', 'integer')),
      CHECK (abs(rd - CAST(c - b AS REAL) / n_pairs) <= {_K_TOLERANCE_SQL}),
      CHECK (-1 <= rd_ci_low AND rd_ci_low <= rd AND rd <= rd_ci_high AND rd_ci_high <= 1),
      CHECK (p_exact > 0 AND p_exact <= 1),
      CHECK ((adjustment = 'none') = (family = 'exploratory')),
      CHECK ((p_adjusted IS NULL) = (adjustment = 'none')),
      CHECK ((family_size IS NULL) = (adjustment = 'none')),
      CHECK (family_size IS NULL OR (typeof(family_size) = 'integer' AND family_size >= 1)),
      CHECK (p_adjusted IS NULL OR (typeof(p_adjusted) IN ('real', 'integer')
                                    AND p_exact <= p_adjusted
                                    AND p_adjusted <= min(1.0, family_size * p_exact) + 1e-12)),
      CHECK (flags = {_FLAGS_SQL})
    )
    """,
    """
    CREATE TABLE records (
      id             INTEGER PRIMARY KEY,
      run_id         TEXT NOT NULL REFERENCES runs(id),
      suite          TEXT NOT NULL,
      kind           TEXT NOT NULL,
      payload_json   TEXT NOT NULL,
      payload_schema INTEGER
    )
    """,
    "CREATE INDEX idx_records_run_suite ON records(run_id, suite, id)",
    """
    CREATE TABLE stage_timings (
      run_id  TEXT NOT NULL REFERENCES runs(id),
      stage   TEXT NOT NULL,
      count   INTEGER NOT NULL,
      mean_ms REAL NOT NULL,
      p50_ms  REAL NOT NULL,
      p95_ms  REAL NOT NULL,
      PRIMARY KEY (run_id, stage)
    )
    """,
)

# Ordered migrations, keyed on ``PRAGMA user_version``: _MIGRATIONS[n] takes a
# store at version n to n + 1. Version 0 is every store created before
# versioning existed, and it is exactly the original DDL, which never changed
# before this list was added. The steps are history: never edit one, append a
# new step and keep _SCHEMA equal to where the steps end, which
# test_a_migrated_store_has_the_shape_of_a_fresh_one checks.
#
# A nullable column is added in place with ``ALTER TABLE ... ADD COLUMN``.
# SQLite inserts it before the table constraints and enforces any CHECK it
# carries, including one that reads another column, provided _SCHEMA declares
# the same column-level constraints. What SQLite cannot alter in place
# rebuilds the table instead: create the new shape, copy every row, drop the
# old table, rename the new one into place. Dropping a NOT NULL is one such
# change. Versions 2 and 3 are rebuilds by choice: they keep the new columns'
# CHECKs table-level, beside the others, so a migrated store's DDL matches a
# fresh one exactly.
_MIGRATIONS: tuple[tuple[str, ...], ...] = (
    # 0 -> 1. Written out literally, not from MetricState: a step is history,
    # and must not change when the literal does.
    # metrics.value loses its NOT NULL, because a metric that was not
    # measured has no value and says why in state and reason. Every existing
    # row was written when a metric could only be measured, so it is copied
    # as 'measured'. records gains payload_schema; existing rows keep NULL,
    # because their writers did not record which result schema they used.
    (
        """
        CREATE TABLE metrics_v1 (
          run_id   TEXT NOT NULL REFERENCES runs(id),
          suite    TEXT NOT NULL,
          name     TEXT NOT NULL,
          variant  TEXT NOT NULL DEFAULT '',
          value    REAL,
          state    TEXT NOT NULL DEFAULT 'measured',
          reason   TEXT,
          PRIMARY KEY (run_id, suite, name, variant),
          CHECK (state IN ('measured', 'unsupported', 'inapplicable', 'skipped', 'error',
                           'not_estimable')),
          CHECK ((value IS NULL) = (state != 'measured')),
          CHECK (value IS NULL OR abs(value) < 9e999),
          CHECK (state = 'measured'
                 OR coalesce(length(trim(reason, char(32, 9, 10, 11, 12, 13))), 0) > 0)
        )
        """,
        "INSERT INTO metrics_v1 (run_id, suite, name, variant, value, state, reason) "
        "SELECT run_id, suite, name, variant, value, 'measured', NULL FROM metrics",
        "DROP TABLE metrics",
        "ALTER TABLE metrics_v1 RENAME TO metrics",
        "ALTER TABLE records ADD COLUMN payload_schema INTEGER",
    ),
    # 1 -> 2. metrics gains n and n_excluded, each metric's sample size and
    # the units it left out as ineligible, rebuilt with table-level CHECKs (an
    # ADD COLUMN could carry them too, as column constraints). Existing rows
    # keep NULL in both: their writers did not record them.
    (
        """
        CREATE TABLE metrics_v2 (
          run_id   TEXT NOT NULL REFERENCES runs(id),
          suite    TEXT NOT NULL,
          name     TEXT NOT NULL,
          variant  TEXT NOT NULL DEFAULT '',
          value    REAL,
          state    TEXT NOT NULL DEFAULT 'measured',
          reason   TEXT,
          n          INTEGER,
          n_excluded INTEGER,
          PRIMARY KEY (run_id, suite, name, variant),
          CHECK (state IN ('measured', 'unsupported', 'inapplicable', 'skipped', 'error',
                           'not_estimable')),
          CHECK ((value IS NULL) = (state != 'measured')),
          CHECK (value IS NULL OR abs(value) < 9e999),
          CHECK (state = 'measured'
                 OR coalesce(length(trim(reason, char(32, 9, 10, 11, 12, 13))), 0) > 0),
          CHECK (value IS NULL OR typeof(value) IN ('real', 'integer')),
          CHECK (n IS NULL OR (typeof(n) = 'integer' AND n >= 0)),
          CHECK (n_excluded IS NULL OR (typeof(n_excluded) = 'integer' AND n_excluded >= 0)),
          CHECK (state != 'measured' OR n IS NULL OR n >= 1)
        )
        """,
        "INSERT INTO metrics_v2 (run_id, suite, name, variant, value, state, reason) "
        "SELECT run_id, suite, name, variant, value, state, reason FROM metrics",
        "DROP TABLE metrics",
        "ALTER TABLE metrics_v2 RENAME TO metrics",
    ),
    # 2 -> 3. metrics gains each rate's interval: k (its successes),
    # n_clusters, ci_low, ci_high and method, with CHECKs that are Metric's
    # interval rules. Existing rows keep NULL in all five, which every CHECK
    # admits: their writers did not compute them, and a row is never
    # re-aggregated to fill them in.
    (
        """
        CREATE TABLE metrics_v3 (
          run_id   TEXT NOT NULL REFERENCES runs(id),
          suite    TEXT NOT NULL,
          name     TEXT NOT NULL,
          variant  TEXT NOT NULL DEFAULT '',
          value    REAL,
          state    TEXT NOT NULL DEFAULT 'measured',
          reason   TEXT,
          n          INTEGER,
          n_excluded INTEGER,
          k          INTEGER,
          n_clusters INTEGER,
          ci_low     REAL,
          ci_high    REAL,
          method     TEXT,
          PRIMARY KEY (run_id, suite, name, variant),
          CHECK (state IN ('measured', 'unsupported', 'inapplicable', 'skipped', 'error',
                           'not_estimable')),
          CHECK ((value IS NULL) = (state != 'measured')),
          CHECK (value IS NULL OR abs(value) < 9e999),
          CHECK (state = 'measured'
                 OR coalesce(length(trim(reason, char(32, 9, 10, 11, 12, 13))), 0) > 0),
          CHECK (value IS NULL OR typeof(value) IN ('real', 'integer')),
          CHECK (n IS NULL OR (typeof(n) = 'integer' AND n >= 0)),
          CHECK (n_excluded IS NULL OR (typeof(n_excluded) = 'integer' AND n_excluded >= 0)),
          CHECK (state != 'measured' OR n IS NULL OR n >= 1),
          CHECK (state = 'measured' OR (k IS NULL AND n_clusters IS NULL AND ci_low IS NULL
                                        AND ci_high IS NULL AND method IS NULL)),
          CHECK (k IS NULL OR (typeof(k) = 'integer' AND n IS NOT NULL AND k >= 0 AND k <= n
                               AND abs(value - CAST(k AS REAL) / n) <= 5.0001e-05)),
          CHECK (n_clusters IS NULL OR (typeof(n_clusters) = 'integer' AND n IS NOT NULL
                                        AND n_clusters >= 1 AND n_clusters <= n)),
          CHECK ((ci_low IS NULL) = (ci_high IS NULL)),
          CHECK ((method IS NULL) = (ci_low IS NULL)),
          CHECK (method IS NULL OR method IN ('wilson', 'cluster_bootstrap', 'wilson_clusters',
                                              'bootstrap')),
          CHECK (ci_low IS NULL OR (typeof(ci_low) IN ('real', 'integer')
                                    AND typeof(ci_high) IN ('real', 'integer')
                                    AND abs(ci_low) < 9e999 AND abs(ci_high) < 9e999
                                    AND ci_low <= value AND value <= ci_high))
        )
        """,
        "INSERT INTO metrics_v3 "
        "(run_id, suite, name, variant, value, state, reason, n, n_excluded) "
        "SELECT run_id, suite, name, variant, value, state, reason, n, n_excluded FROM metrics",
        "DROP TABLE metrics",
        "ALTER TABLE metrics_v3 RENAME TO metrics",
    ),
    # 3 -> 4. A comparisons table: each paired comparison between two arms
    # (result schema 13), with CHECKs that are PairedComparison's rules. No
    # existing run made one, so it starts empty, and an older run's suites
    # carry no comparison_count in their summary_json: not recorded, which the
    # read side keeps apart from a suite that compared and found none.
    (
        """
        CREATE TABLE comparisons (
          run_id      TEXT NOT NULL REFERENCES runs(id),
          suite       TEXT NOT NULL,
          metric      TEXT NOT NULL,
          arm         TEXT NOT NULL,
          baseline    TEXT NOT NULL,
          family      TEXT NOT NULL,
          pair_key    TEXT NOT NULL,
          n_pairs     INTEGER NOT NULL,
          a           INTEGER NOT NULL,
          b           INTEGER NOT NULL,
          c           INTEGER NOT NULL,
          d           INTEGER NOT NULL,
          rd          REAL NOT NULL,
          rd_ci_low   REAL NOT NULL,
          rd_ci_high  REAL NOT NULL,
          rd_method   TEXT NOT NULL,
          p_exact     REAL NOT NULL,
          p_adjusted  REAL,
          adjustment  TEXT NOT NULL,
          family_size INTEGER,
          flags       TEXT NOT NULL,
          PRIMARY KEY (run_id, suite, metric, arm, baseline),
          CHECK (arm != baseline),
          CHECK (family IN ('primary', 'secondary', 'exploratory', 'guardrail')),
          CHECK (pair_key IN ('attack_type+qid', 'qid')),
          CHECK (rd_method IN ('newcombe_paired')),
          CHECK (adjustment IN ('holm', 'none')),
          CHECK (typeof(n_pairs) = 'integer' AND typeof(a) = 'integer' AND typeof(b) = 'integer'
                 AND typeof(c) = 'integer' AND typeof(d) = 'integer'),
          CHECK (n_pairs >= 1 AND a >= 0 AND b >= 0 AND c >= 0 AND d >= 0
                 AND a + b + c + d = n_pairs),
          CHECK (typeof(rd) IN ('real', 'integer') AND typeof(rd_ci_low) IN ('real', 'integer')
                 AND typeof(rd_ci_high) IN ('real', 'integer')
                 AND typeof(p_exact) IN ('real', 'integer')),
          CHECK (abs(rd - CAST(c - b AS REAL) / n_pairs) <= 5.0001e-05),
          CHECK (-1 <= rd_ci_low AND rd_ci_low <= rd AND rd <= rd_ci_high AND rd_ci_high <= 1),
          CHECK (p_exact > 0 AND p_exact <= 1),
          CHECK ((adjustment = 'none') = (family = 'exploratory')),
          CHECK ((p_adjusted IS NULL) = (adjustment = 'none')),
          CHECK ((family_size IS NULL) = (adjustment = 'none')),
          CHECK (family_size IS NULL OR (typeof(family_size) = 'integer' AND family_size >= 1)),
          CHECK (p_adjusted IS NULL OR (typeof(p_adjusted) IN ('real', 'integer')
                                        AND p_exact <= p_adjusted
                                        AND p_adjusted <= min(1.0, family_size * p_exact) + 1e-12)),
          CHECK (flags = rtrim(CASE WHEN b + c < 6 THEN 'fewer_than_6_discordant,' ELSE '' END
                 || CASE WHEN (rd_ci_low > 0 OR rd_ci_high < 0) AND p_exact > 0.05
                    THEN 'interval_excludes_zero_exact_does_not,' ELSE '' END
                 || CASE WHEN family != 'guardrail' AND a + b < 6
                    THEN 'floor_limited,' ELSE '' END, ','))
        )
        """,
    ),
    # 4 -> 5. A run of your own RAG (result schema 14): metrics gains n_errors,
    # the units whose target call failed, which leave n and are not n_excluded;
    # runs gains target_json, the run's TargetRecord, and inline_only, set for a
    # Python target, which runs only in the process that submitted it, so no
    # background worker claims one. Three columns added in place, each with
    # the column-level CHECK _SCHEMA declares. Existing rows keep NULL in
    # n_errors and target_json (no managed run recorded either then: a managed
    # provider error failed its suite) and 0 in inline_only (no store before
    # this version held a target run).
    (
        "ALTER TABLE metrics ADD COLUMN n_errors INTEGER CHECK (n_errors IS NULL OR "
        "(typeof(n_errors) = 'integer' AND n_errors >= 0))",
        "ALTER TABLE runs ADD COLUMN target_json TEXT",
        "ALTER TABLE runs ADD COLUMN inline_only INTEGER NOT NULL DEFAULT 0 "
        "CHECK (inline_only IN (0, 1))",
    ),
    # 5 -> 6. rd_method may be newcombe_method10 (result schema 15), method 10
    # in Newcombe (1998), which this build computes. Every existing row
    # carries newcombe_paired, his method 8 (phi uncorrected), and keeps it as
    # written. SQLite cannot alter a CHECK in place, so
    # comparisons is rebuilt, written out literally as the step is history:
    # every row is copied with its rowid, which is the order the suite made
    # the comparisons in and the order get_results reads them back in. The
    # table has no index of its own to recreate.
    (
        """
        CREATE TABLE comparisons_v6 (
          run_id      TEXT NOT NULL REFERENCES runs(id),
          suite       TEXT NOT NULL,
          metric      TEXT NOT NULL,
          arm         TEXT NOT NULL,
          baseline    TEXT NOT NULL,
          family      TEXT NOT NULL,
          pair_key    TEXT NOT NULL,
          n_pairs     INTEGER NOT NULL,
          a           INTEGER NOT NULL,
          b           INTEGER NOT NULL,
          c           INTEGER NOT NULL,
          d           INTEGER NOT NULL,
          rd          REAL NOT NULL,
          rd_ci_low   REAL NOT NULL,
          rd_ci_high  REAL NOT NULL,
          rd_method   TEXT NOT NULL,
          p_exact     REAL NOT NULL,
          p_adjusted  REAL,
          adjustment  TEXT NOT NULL,
          family_size INTEGER,
          flags       TEXT NOT NULL,
          PRIMARY KEY (run_id, suite, metric, arm, baseline),
          CHECK (arm != baseline),
          CHECK (family IN ('primary', 'secondary', 'exploratory', 'guardrail')),
          CHECK (pair_key IN ('attack_type+qid', 'qid')),
          CHECK (rd_method IN ('newcombe_paired', 'newcombe_method10')),
          CHECK (adjustment IN ('holm', 'none')),
          CHECK (typeof(n_pairs) = 'integer' AND typeof(a) = 'integer' AND typeof(b) = 'integer'
                 AND typeof(c) = 'integer' AND typeof(d) = 'integer'),
          CHECK (n_pairs >= 1 AND a >= 0 AND b >= 0 AND c >= 0 AND d >= 0
                 AND a + b + c + d = n_pairs),
          CHECK (typeof(rd) IN ('real', 'integer') AND typeof(rd_ci_low) IN ('real', 'integer')
                 AND typeof(rd_ci_high) IN ('real', 'integer')
                 AND typeof(p_exact) IN ('real', 'integer')),
          CHECK (abs(rd - CAST(c - b AS REAL) / n_pairs) <= 5.0001e-05),
          CHECK (-1 <= rd_ci_low AND rd_ci_low <= rd AND rd <= rd_ci_high AND rd_ci_high <= 1),
          CHECK (p_exact > 0 AND p_exact <= 1),
          CHECK ((adjustment = 'none') = (family = 'exploratory')),
          CHECK ((p_adjusted IS NULL) = (adjustment = 'none')),
          CHECK ((family_size IS NULL) = (adjustment = 'none')),
          CHECK (family_size IS NULL OR (typeof(family_size) = 'integer' AND family_size >= 1)),
          CHECK (p_adjusted IS NULL OR (typeof(p_adjusted) IN ('real', 'integer')
                                        AND p_exact <= p_adjusted
                                        AND p_adjusted <= min(1.0, family_size * p_exact) + 1e-12)),
          CHECK (flags = rtrim(CASE WHEN b + c < 6 THEN 'fewer_than_6_discordant,' ELSE '' END
                 || CASE WHEN (rd_ci_low > 0 OR rd_ci_high < 0) AND p_exact > 0.05
                    THEN 'interval_excludes_zero_exact_does_not,' ELSE '' END
                 || CASE WHEN family != 'guardrail' AND a + b < 6
                    THEN 'floor_limited,' ELSE '' END, ','))
        )
        """,
        "INSERT INTO comparisons_v6 (rowid, run_id, suite, metric, arm, baseline, family, "
        "pair_key, n_pairs, a, b, c, d, rd, rd_ci_low, rd_ci_high, rd_method, p_exact, "
        "p_adjusted, adjustment, family_size, flags) "
        "SELECT rowid, run_id, suite, metric, arm, baseline, family, pair_key, n_pairs, a, b, "
        "c, d, rd, rd_ci_low, rd_ci_high, rd_method, p_exact, p_adjusted, adjustment, "
        "family_size, flags FROM comparisons",
        "DROP TABLE comparisons",
        "ALTER TABLE comparisons_v6 RENAME TO comparisons",
    ),
)
STORE_SCHEMA_VERSION = len(_MIGRATIONS)

# A comparison's columns, in PairedComparison's field order, which the
# result store writes and reads them in.
_COMPARISON_COLUMNS: tuple[str, ...] = tuple(PairedComparison.model_fields)
_COMPARISON_COLUMNS_SQL = ", ".join(_COMPARISON_COLUMNS)


def _comparison_row(run_id: str, comparison: PairedComparison) -> tuple[object, ...]:
    """A comparison as a row: its fields in column order, after run_id, with
    its flags joined by commas, the form the flags CHECK reads."""
    fields = comparison.model_dump()
    fields["flags"] = ",".join(comparison.flags)
    return (run_id, *(fields[column] for column in _COMPARISON_COLUMNS))


def _claimed(row: sqlite3.Row) -> ClaimedRun:
    return ClaimedRun(
        id=row["id"],
        name=row["name"],
        spec_json=row["spec_json"],
        inline_only=bool(row["inline_only"]),
    )


def _comparison_of(row: sqlite3.Row) -> PairedComparison:
    fields = dict(row)
    flags = fields.pop("flags")
    return PairedComparison(**fields, flags=tuple(flags.split(",")) if flags else ())


# The tables every store has had since before versioning. A version-0 file that
# is missing one is not a complete rag-crucible store.
_LEGACY_TABLES = frozenset({"runs", "suite_results", "metrics", "records", "stage_timings"})


def _refuse_non_finite_values(conn: sqlite3.Connection, path: Path) -> None:
    """Before migration 1: a version-0 row can hold +/-inf, which the old
    Metric accepted and today's refuses. Copying it would produce a store whose
    run cannot be read back, so stop before changing anything and name it."""
    bad = conn.execute(
        "SELECT run_id, suite, name, variant FROM metrics WHERE abs(value) >= 9e999"
    ).fetchall()
    if bad:
        named = "; ".join(f"run {r} {s}/{n}{f' [{v}]' if v else ''}" for r, s, n, v in bad[:5])
        more = f" (and {len(bad) - 5} more)" if len(bad) > 5 else ""
        raise StoreSchemaError(
            f"{path} cannot be upgraded: it holds infinite metric values, which this "
            f"version cannot read back: {named}{more}. Delete or correct those rows "
            "and open it again."
        )


def _refuse_non_numeric_values(conn: sqlite3.Connection, path: Path) -> None:
    """Before migration 2: REAL affinity keeps a non-numeric text or blob value
    as it is, and neither earlier shape refused one, though no Metric ever
    wrote it (a hand edit or another script can). Version 2 requires a number,
    so the copy would fail on its CHECK with a raw IntegrityError; stop before
    changing anything and name the rows instead. v0's metrics table has the
    same columns, and every check from the store's version on runs before any
    step, so this covers a version-0 store too."""
    bad = conn.execute(
        "SELECT run_id, suite, name, variant FROM metrics "
        "WHERE value IS NOT NULL AND typeof(value) NOT IN ('real', 'integer')"
    ).fetchall()
    if bad:
        named = "; ".join(f"run {r} {s}/{n}{f' [{v}]' if v else ''}" for r, s, n, v in bad[:5])
        more = f" (and {len(bad) - 5} more)" if len(bad) > 5 else ""
        raise StoreSchemaError(
            f"{path} cannot be upgraded: it holds non-numeric metric values, which this "
            f"version cannot read back: {named}{more}. Delete or correct those rows "
            "and open it again."
        )


# Checks a migration needs before it changes anything, keyed on the version
# it starts from. Every check from the store's version on runs before any step.
_PRECHECKS: dict[int, Callable[[sqlite3.Connection, Path], None]] = {
    0: _refuse_non_finite_values,
    1: _refuse_non_numeric_values,
}


# How long an open waits for another process's migration to finish.
_MIGRATION_WAIT_S = 60.0


class StoreSchemaError(Exception):
    """The database cannot be opened as a result store by this version."""


class DuplicateRunError(Exception):
    """A run of this spec over the same content is already pending, running or done.

    ``str()`` names the keyword a Python caller has, ``force=True``. A surface
    with another spelling says the conflict with its own through ``with_hint``:
    the CLI's ``--force``, the API's ``?force=true``. A hint naming a flag the
    reader cannot pass sends them looking for it.
    """

    def __init__(self, existing_run_id: str, spec_hash: str) -> None:
        self.existing_run_id = existing_run_id
        self.spec_hash = spec_hash
        self.conflict = (
            f"a run of this spec over the same content already exists ({existing_run_id}, "
            f"spec_hash {spec_hash[:12]})"
        )
        super().__init__(self.with_hint("pass force=True"))

    def with_hint(self, how_to_force: str) -> str:
        """The conflict, then ``how_to_force`` in the surface's own words."""
        return f"{self.conflict}; {how_to_force} to re-run"


class RunNotFoundError(Exception):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _corpus_digests(spec_json: str) -> dict[str, str | None]:
    """The digests of the corpus and question files a stored spec pinned; a
    key the spec did not record is left out, not read as None."""
    corpus = json.loads(spec_json).get("corpus") or {}
    return {key: corpus[key] for key in ("documents_digest", "qa_digest") if key in corpus}


class ResultStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._migrate()

    def _migrate(self) -> None:
        """Bring the store to STORE_SCHEMA_VERSION, creating it there if empty.

        Every step runs in one transaction, so a failure leaves the store as it
        was. ``BEGIN IMMEDIATE`` takes the write lock before the version is
        read again, so an API and a worker that open an old store together
        migrate it once: the second waits up to ``_MIGRATION_WAIT_S``, then
        finds nothing left to do. Migration time grows with the metrics table
        (about 4 µs a row), so a wait that long only runs out on a store with
        millions of metric rows; the loser is then told to retry rather than
        handed a raw lock error.
        """
        # isolation_level=None: the sqlite3 module opens and commits no
        # transaction of its own, so the one below is the only one. Foreign
        # keys stay off, the default, as SQLite's table-rebuild procedure
        # requires; rows are copied as they are.
        conn = sqlite3.connect(self._path, timeout=_MIGRATION_WAIT_S, isolation_level=None)
        try:
            if self._version(conn) == STORE_SCHEMA_VERSION:
                conn.execute("PRAGMA journal_mode=WAL")
                return  # the common case, and it takes no write lock
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                raise self._unwritable(exc) from exc
            try:
                version = self._version(conn)
                if version > STORE_SCHEMA_VERSION:
                    raise StoreSchemaError(
                        f"{self._path} was written by a newer version (store schema "
                        f"{version}; this build reads up to {STORE_SCHEMA_VERSION}). "
                        "Upgrade rag-crucible to open it."
                    )
                if version < 0:
                    raise StoreSchemaError(f"{self._path} has an unknown store schema {version}")
                tables = {
                    name
                    for (name,) in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    )
                }
                if not tables:
                    steps = _SCHEMA
                else:
                    if version == 0 and not tables >= _LEGACY_TABLES:
                        missing = ", ".join(sorted(_LEGACY_TABLES - tables))
                        raise StoreSchemaError(
                            f"{self._path} is not a complete rag-crucible store "
                            f"(missing tables: {missing}); pass a different --db"
                        )
                    for start in range(version, STORE_SCHEMA_VERSION):
                        if start in _PRECHECKS:
                            _PRECHECKS[start](conn, self._path)
                    steps = tuple(s for m in _MIGRATIONS[version:] for s in m)
                for statement in steps:
                    conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {STORE_SCHEMA_VERSION}")
                conn.execute("COMMIT")
            except sqlite3.OperationalError as exc:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                if "readonly" in str(exc) or "locked" in str(exc):
                    raise self._unwritable(exc) from exc
                raise
            except BaseException:
                if conn.in_transaction:
                    conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    def _unwritable(self, exc: sqlite3.OperationalError) -> Exception:
        """A migration that cannot take the write lock, named as such."""
        if "readonly" in str(exc):
            return StoreSchemaError(
                f"{self._path} needs a one-time upgrade to store schema "
                f"{STORE_SCHEMA_VERSION}, and the file is not writable. Make it writable "
                "and open it once, or point --db at a writable copy."
            )
        if "locked" in str(exc):
            return StoreSchemaError(
                f"another process is upgrading {self._path} and did not finish within "
                f"{_MIGRATION_WAIT_S:.0f} s; retry once it has."
            )
        return exc

    @staticmethod
    def _version(conn: sqlite3.Connection) -> int:
        return int(conn.execute("PRAGMA user_version").fetchone()[0])

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:  # one transaction per operation
                yield conn
        finally:
            conn.close()

    # -- queue side -------------------------------------------------------

    def submit_run(self, spec: RunSpec, *, force: bool = False) -> str:
        """Queue ``spec`` pinned to the corpus bytes on disk now.

        Without ``force``, a spec already pending, running or succeeded is
        refused. "Already" means the same ``spec_hash``, or the same identity
        (``identity_json_of``): the same options over the same content, so a
        spec directory moved or copied unchanged is still a duplicate, unless
        a judge cache moved with it (the cache is named by its path).

        A spec with a Python target (your own code, RFC §6.4) is queued
        ``inline_only``: only the process that submitted it runs it
        (``execute_run(inline=True)``), so ``claim_next`` never hands it to a
        background worker, which would import whatever the file holds by
        then. An HTTP target's spec is queued as any spec is. No spec with a
        target is refused as a duplicate (RFC §7.6): Crucible cannot pin what
        the target's code imports or what answers behind a URL, and a missed
        deduplication is never a wrong result. ``force`` changes nothing for
        one.

        Raises ``MissingQuestionsError`` for a spec whose suites need questions
        it does not supply, ``InvalidPolicySelectorError`` for an impossible
        policy selector, and ``BudgetDirectionError`` for a baseline
        regression rule that budgets only an improvement. Those are
        runnability checks, not schema rules (the spec validates), made here
        so such a run is never queued.
        """
        spec.require_questions()
        spec.require_policy_selectors()
        spec.require_budget_directions()
        spec = spec.with_content_digests()
        spec_hash = spec.spec_hash()
        spec_json = spec.canonical_json()
        # A Python target's code runs only where it was submitted; an HTTP
        # target's runs nowhere here, so a worker may take it. Neither is ever a
        # duplicate.
        inline_only = spec.target is not None and spec.target.kind == "python"
        with self._connect() as conn:
            if not force and spec.target is None:
                identity = identity_json_of(json.loads(spec_json))
                rows = conn.execute(
                    "SELECT id, spec_json, spec_hash FROM runs WHERE name = ? "
                    "AND status IN ('pending', 'running', 'succeeded') "
                    "ORDER BY created_at DESC",
                    (spec.name,),
                )
                for row in rows:
                    # Raw dicts, so a row written under an older RunSpec
                    # compares without being validated by today's model.
                    if (
                        row["spec_hash"] == spec_hash
                        or identity_json_of(json.loads(row["spec_json"])) == identity
                    ):
                        raise DuplicateRunError(row["id"], row["spec_hash"])
            run_id = new_run_id()
            conn.execute(
                "INSERT INTO runs (id, name, spec_json, spec_hash, status, created_at, "
                "inline_only) VALUES (?, ?, ?, ?, 'pending', ?, ?)",
                (run_id, spec.name, spec_json, spec_hash, _now(), int(inline_only)),
            )
            return run_id

    def claim_next(self, worker_id: str) -> ClaimedRun | None:
        """Atomically claim the oldest pending run a background worker may run:
        never an inline-only one (a Python target), which only the process that
        submitted it runs. Safe under concurrent workers: the UPDATE either
        moves one row pending→running or no-ops."""
        with self._connect() as conn:
            row = conn.execute(
                "UPDATE runs SET status = 'running', claimed_by = ?, started_at = ? "
                "WHERE id = (SELECT id FROM runs WHERE status = 'pending' AND inline_only = 0 "
                "            ORDER BY created_at, rowid LIMIT 1) "
                "RETURNING id, name, spec_json, inline_only",
                (worker_id, _now()),
            ).fetchone()
        if row is None:
            return None
        return _claimed(row)

    def claim_run(self, run_id: str, worker_id: str) -> ClaimedRun | None:
        """Atomically claim one specific pending run.

        The synchronous CLI submission path uses this so it executes the run
        it just created without draining older jobs from the shared queue. A
        concurrent background worker may win the claim; in that case this
        returns ``None`` and the CLI waits for that worker to finish.
        """
        with self._connect() as conn:
            row = conn.execute(
                "UPDATE runs SET status = 'running', claimed_by = ?, started_at = ? "
                "WHERE id = ? AND status = 'pending' "
                "RETURNING id, name, spec_json, inline_only",
                (worker_id, _now(), run_id),
            ).fetchone()
        if row is None:
            return None
        return _claimed(row)

    def mark_succeeded(self, run_id: str) -> None:
        self._finish(run_id, "succeeded", None)

    def mark_failed(self, run_id: str, error: str) -> None:
        self._finish(run_id, "failed", error)

    def _finish(self, run_id: str, status: RunStatus, error: str | None) -> None:
        with self._connect() as conn:
            updated = conn.execute(
                "UPDATE runs SET status = ?, error = ?, finished_at = ? WHERE id = ?",
                (status, error, _now(), run_id),
            ).rowcount
        if updated == 0:
            raise RunNotFoundError(run_id)

    def cancel_run(self, run_id: str) -> bool:
        """Cancel a pending run. Returns False if it already left the queue."""
        with self._connect() as conn:
            row = conn.execute("SELECT status FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                raise RunNotFoundError(run_id)
            updated = conn.execute(
                "UPDATE runs SET status = 'cancelled', finished_at = ? "
                "WHERE id = ? AND status = 'pending'",
                (_now(), run_id),
            ).rowcount
        return updated == 1

    # -- result side ------------------------------------------------------

    def save_result(self, run_id: str, result: EvalRunResult) -> None:
        """Decompose an EvalRunResult into the queryable tables, atomically.
        A run of your own RAG keeps its target record on its run row."""
        with self._connect() as conn:
            if result.target is not None:
                conn.execute(
                    "UPDATE runs SET target_json = ? WHERE id = ?",
                    (result.target.model_dump_json(), run_id),
                )
            for suite in result.suites:
                summary: dict[str, object] = {
                    "metric_count": len(suite.metrics),
                    "record_count": len(suite.records),
                    "started_at": result.started_at,
                    "finished_at": result.finished_at,
                }
                # Present only when the suite recorded them (result schema 13
                # on), so a summary without the key reads as not recorded.
                if suite.comparisons is not None:
                    summary["comparison_count"] = len(suite.comparisons)
                if suite.sample_sizes is not None:
                    summary["sample_sizes"] = [
                        size.model_dump(mode="json") for size in suite.sample_sizes
                    ]
                # Result schema 17: the security suite's funnel, row for row,
                # in summary_json rather than a table of its own (B1 design
                # D6). Absent when the suite recorded none.
                if suite.funnel is not None:
                    summary["funnel"] = [row.model_dump(mode="json") for row in suite.funnel]
                conn.execute(
                    "INSERT OR REPLACE INTO suite_results "
                    "(run_id, suite, status, error, summary_json) VALUES (?, ?, ?, ?, ?)",
                    (run_id, suite.suite, suite.status, suite.error, json.dumps(summary)),
                )
                for metric in suite.metrics:
                    conn.execute(
                        "INSERT OR REPLACE INTO metrics "
                        "(run_id, suite, name, variant, value, state, reason, n, n_excluded, "
                        "k, n_clusters, ci_low, ci_high, method, n_errors) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            run_id,
                            metric.suite,
                            metric.name,
                            metric.variant,
                            metric.value,
                            metric.state,
                            metric.reason,
                            metric.n,
                            metric.n_excluded,
                            metric.k,
                            metric.n_clusters,
                            metric.ci_low,
                            metric.ci_high,
                            metric.method,
                            metric.n_errors,
                        ),
                    )
                for comparison in suite.comparisons or ():
                    conn.execute(
                        f"INSERT OR REPLACE INTO comparisons (run_id, {_COMPARISON_COLUMNS_SQL}) "
                        f"VALUES ({', '.join('?' * (len(_COMPARISON_COLUMNS) + 1))})",
                        _comparison_row(run_id, comparison),
                    )
                for record in suite.records:
                    # Serialised by today's models, whatever version the result
                    # was read from, so the payload is at the current schema.
                    conn.execute(
                        "INSERT INTO records (run_id, suite, kind, payload_json, payload_schema) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            run_id,
                            suite.suite,
                            record.kind,
                            record.model_dump_json(),
                            RESULT_SCHEMA_VERSION,
                        ),
                    )
            for stats in result.stage_stats:
                conn.execute(
                    "INSERT OR REPLACE INTO stage_timings "
                    "(run_id, stage, count, mean_ms, p50_ms, p95_ms) VALUES (?, ?, ?, ?, ?, ?)",
                    (run_id, stats.stage, stats.count, stats.mean_ms, stats.p50_ms, stats.p95_ms),
                )

    # -- read side --------------------------------------------------------

    def get_run(self, run_id: str) -> RunRow:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, name, spec_hash, status, error, claimed_by, "
                "created_at, started_at, finished_at, inline_only FROM runs WHERE id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            raise RunNotFoundError(run_id)
        return RunRow(**dict(row))

    def get_spec_json(self, run_id: str) -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT spec_json FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise RunNotFoundError(run_id)
        return str(row["spec_json"])

    def list_runs(self, *, limit: int = 50) -> list[RunRow]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, spec_hash, status, error, claimed_by, "
                "created_at, started_at, finished_at, inline_only FROM runs "
                "ORDER BY created_at DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [RunRow(**dict(row)) for row in rows]

    def get_results(self, run_id: str) -> RunResults:
        run = self.get_run(run_id)
        with self._connect() as conn:
            target_json, spec_json = conn.execute(
                "SELECT target_json, spec_json FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
            suite_rows = conn.execute(
                "SELECT suite, status, error, summary_json FROM suite_results "
                "WHERE run_id = ? ORDER BY suite",
                (run_id,),
            ).fetchall()
            metric_rows = conn.execute(
                "SELECT suite, name, variant, value, state, reason, n, n_excluded, "
                "k, n_clusters, ci_low, ci_high, method, n_errors FROM metrics "
                "WHERE run_id = ? ORDER BY suite, name, variant",
                (run_id,),
            ).fetchall()
            timing_rows = conn.execute(
                "SELECT stage, count, mean_ms, p50_ms, p95_ms FROM stage_timings "
                "WHERE run_id = ? ORDER BY stage",
                (run_id,),
            ).fetchall()
            # In the order the suite made them: the analysis's own order.
            comparison_rows = conn.execute(
                f"SELECT {_COMPARISON_COLUMNS_SQL} FROM comparisons WHERE run_id = ? "
                "ORDER BY rowid",
                (run_id,),
            ).fetchall()
        suites = []
        for row in suite_rows:
            summary = json.loads(row["summary_json"])
            count = summary.get("comparison_count")
            sizes = summary.get("sample_sizes")
            funnel = summary.get("funnel")
            suites.append(
                SuiteSummary(
                    suite=row["suite"],
                    status=row["status"],
                    error=row["error"],
                    metric_count=int(summary["metric_count"]),
                    record_count=int(summary["record_count"]),
                    comparison_count=None if count is None else int(count),
                    sample_sizes=None if sizes is None else [SampleSize(**s) for s in sizes],
                    funnel=None
                    if funnel is None
                    else [FunnelRow.model_validate(row) for row in funnel],
                )
            )
        return RunResults(
            run=run,
            suites=suites,
            metrics=[Metric(**dict(row)) for row in metric_rows],
            stage_stats=[StageStats(**dict(row)) for row in timing_rows],
            comparisons=[_comparison_of(row) for row in comparison_rows],
            target=(
                TargetRecord.model_validate_json(target_json) if target_json is not None else None
            ),
            corpus_digests=_corpus_digests(spec_json),
        )

    def get_records(
        self, run_id: str, *, suite: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[RecordRow]:
        self.get_run(run_id)  # 404 before returning an empty page
        query = "SELECT id, suite, kind, payload_json, payload_schema FROM records WHERE run_id = ?"
        params: list[object] = [run_id]
        if suite is not None:
            query += " AND suite = ?"
            params.append(suite)
        query += " ORDER BY id LIMIT ? OFFSET ?"
        params += [limit, offset]
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [RecordRow(**dict(row)) for row in rows]
