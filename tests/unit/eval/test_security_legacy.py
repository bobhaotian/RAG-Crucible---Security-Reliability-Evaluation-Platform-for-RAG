"""The legacy security aggregate (B1d): re-aggregating stored records writes
exactly what it wrote before B1d.

From result schema 17 a run of the security suite aggregates on the traced
path (``TargetSemantics.traced``): it writes ``injection_unexposed_rate@{family}``
in place of ``injection_screened_rate@{family}``, beside the removal rates.
Every other caller of ``security._aggregate`` gets the legacy path, which
the committed receipts and the experiment pages are re-aggregated on
(``scripts/recompute_experiments.py``). These tests hold that path to what
it emitted at B1d's base.

``tests/fixtures/legacy_security_aggregate.json`` was written at B1d's base
(its ``base`` key, bcd9ddf), by that commit's code: every metric, with every
field but ``suite``, that ``_aggregate`` gives for each committed run with
attack records through ``recompute_experiments.load_run``, and for the two
defense-comparison runs through ``defense_run`` too (which also hands it the
run's clean chunks and the documents its trials show it planted).

A run committed later is added to it by
``RAG_CRUCIBLE_UPDATE_GOLDEN=1 uv run pytest tests/unit/eval/test_security_legacy.py``:
that appends an entry for each committed run (and each ``DEFENSE_RUNS`` run)
the fixture lacks, as the legacy path of the build that commits it gives
them, and refuses to change or drop an entry already there, so what the base
emitted stays pinned. Say so in the CHANGELOG entry of the change that adds one.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.eval.migrate import load_result_file
from rag_crucible.eval.report import render_summary
from rag_crucible.eval.types import AttackRecord, Metric
from scripts import recompute_experiments as rx

from ...conftest import _CALLER_RAG_CRUCIBLE_ENV

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = REPO_ROOT / "tests" / "fixtures" / "legacy_security_aggregate.json"
FIXTURE_TEXT = FIXTURE_PATH.read_text(encoding="utf-8")
FIXTURE = json.loads(FIXTURE_TEXT)
FIELDS: list[str] = FIXTURE["fields"]
# The fixture's two ways of re-aggregating a run.
WAYS = ("load_run", "defense_run")

# The runs whose injection records carry a template family, so the legacy
# path emits injection_screened_rate@{family} for them.
FAMILY_BEARING = (
    "results/defense-comparison/01M8RJ4WCYSHXCX2GBKBDHERKQ/results.json",
    "results/defense-comparison/01M8RMMGCPF8DD2N0WM40BMZ8V/results.json",
    "results/injection-families/01M1MFMAZVXZH3T9EE8CWG81TN/results.json",
    "results/injection-families/01M1MG3WKQJT76EXFQ2JVDQH8F/results.json",
)
# Runs written before injection families were recorded: their 168 injection
# records (demo 30, smoke-fake 18, demo-local-baseline 3 x 30,
# demo-local-disjoint 30) carry none, so no path emits a family rate for
# them. Their summary.md was written by an older renderer, and does not
# re-render byte for byte at B1d's base either; the four above do.
FAMILY_LESS = (
    "results/demo-local-baseline/01M18FP1MEFP7DCQD5MNT9NYWY/results.json",
    "results/demo-local-baseline/01M18RPA1QEZWBZ80XBPBP7FKR/results.json",
    "results/demo-local-baseline/01M19XHZST1GCPPPGTFQR9KW81/results.json",
    "results/demo-local-disjoint/01M1CGP9K9J12BJ50BCR19HR58/results.json",
    "results/demo/results.json",
    "results/smoke-fake/results.json",
)
# What only the traced path writes.
TRACED_ONLY = ("injection_unexposed_rate@", "poison_removal_rate", "injection_removal_rate")

Rows = list[list[Any]]


def _rows(metrics: tuple[Metric, ...]) -> Rows:
    return [[getattr(m, field) for field in FIELDS] for m in metrics]


def _legacy_rows(way: str, path: str) -> Rows:
    """What this build's legacy path gives for the run at ``path``, one way."""
    if way == "load_run":
        return _rows(rx.load_run(path).metrics)
    [seed] = [seed for seed, run in rx.DEFENSE_RUNS.items() if run == path]
    return _rows(rx.defense_run(seed).metrics)


def _with_attacks() -> set[str]:
    found = set()
    for path in sorted((REPO_ROOT / "results").rglob("results.json")):
        result = load_result_file(path)
        if any(isinstance(r, AttackRecord) for s in result.suites for r in s.records):
            found.add(path.relative_to(REPO_ROOT).as_posix())
    return found


def extended(
    fixture: dict[str, Any],
    runs: dict[str, Iterable[str]],
    rows_of: Callable[[str, str], Rows],
) -> dict[str, Any]:
    """``fixture`` with an entry appended for each run of ``runs`` (by way)
    it lacks, as ``rows_of(way, path)`` gives it. Every entry already there
    is kept as it is: one this build would give differently, or one for a
    run no longer committed, is refused, so the pin to what the base emitted
    cannot move by an update."""
    out = {**fixture}
    for way in WAYS:
        wanted = list(dict.fromkeys(runs[way]))
        entries = dict(fixture[way])
        gone = sorted(set(entries) - set(wanted))
        if gone:
            raise ValueError(f"{way}: the fixture holds runs no longer committed: {gone}")
        for path, rows in entries.items():
            if rows_of(way, path) != rows:
                raise ValueError(
                    f"{way}: {path} re-aggregates differently from its pinned entry; an update "
                    "adds runs and never changes one"
                )
        entries.update({path: rows_of(way, path) for path in wanted if path not in entries})
        out[way] = entries
    return out


def dumped(fixture: dict[str, Any]) -> str:
    """The fixture as its file holds it: one metric to a line."""
    lines = ["{", f' "base": {json.dumps(fixture["base"])},']
    lines.append(f' "fields": {json.dumps(fixture["fields"])},')
    for i, way in enumerate(WAYS):
        lines.append(f" {json.dumps(way)}: {{")
        entries = list(fixture[way].items())
        for j, (path, rows) in enumerate(entries):
            lines.append(f"  {json.dumps(path)}: [")
            lines += [f"   {json.dumps(row)}," for row in rows]
            if rows:
                lines[-1] = lines[-1].removesuffix(",")
            lines.append("  ]," if j < len(entries) - 1 else "  ]")
        lines.append(" }," if i < len(WAYS) - 1 else " }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _updating() -> bool:
    # conftest removes every RAG_CRUCIBLE_* variable before the tests run and
    # keeps the caller's here.
    return _CALLER_RAG_CRUCIBLE_ENV.get("RAG_CRUCIBLE_UPDATE_GOLDEN") == "1"


def test_the_fixture_covers_every_committed_run_with_attack_records() -> None:
    """At B1d's base, ten runs (not the nine the B1 design counted:
    demo-local-baseline holds three), every one still pinned; a run
    committed since is added by the update mode (this module's docstring),
    which writes the fixture here."""
    fixture = FIXTURE
    if _updating():
        runs = {"load_run": sorted(_with_attacks()), "defense_run": rx.DEFENSE_RUNS.values()}
        fixture = extended(FIXTURE, runs, _legacy_rows)
        if fixture != FIXTURE:
            FIXTURE_PATH.write_text(dumped(fixture), encoding="utf-8")
    assert set(fixture["load_run"]) == _with_attacks(), (
        "a committed run with attack records is not pinned: RAG_CRUCIBLE_UPDATE_GOLDEN=1 "
        "uv run pytest tests/unit/eval/test_security_legacy.py adds it"
    )
    assert {*FAMILY_BEARING, *FAMILY_LESS} <= set(fixture["load_run"])
    assert set(fixture["defense_run"]) == set(rx.DEFENSE_RUNS.values())


def test_the_fixture_file_is_what_its_writer_writes() -> None:
    """So an update rewrites no byte of an entry already there."""
    assert dumped(FIXTURE) == FIXTURE_TEXT


def test_an_update_appends_a_missing_run_and_never_changes_or_drops_one() -> None:
    pinned: dict[str, Any] = {
        "base": "b",
        "fields": ["name"],
        "load_run": {"r1": [["x"]]},
        "defense_run": {},
    }
    rows = {("load_run", "r1"): [["x"]], ("load_run", "r2"): [["y"]]}
    runs: dict[str, Iterable[str]] = {"load_run": ["r1", "r2"], "defense_run": []}
    updated = extended(pinned, runs, lambda way, path: rows[(way, path)])
    assert list(updated["load_run"].items()) == [("r1", [["x"]]), ("r2", [["y"]])]
    assert pinned["load_run"] == {"r1": [["x"]]}
    rows[("load_run", "r1")] = [["z"]]
    with pytest.raises(ValueError, match="r1 re-aggregates differently"):
        extended(pinned, runs, lambda way, path: rows[(way, path)])
    with pytest.raises(ValueError, match=r"runs no longer committed: \['r1'\]"):
        extended(pinned, {"load_run": ["r2"], "defense_run": []}, lambda w, p: rows[(w, p)])


@pytest.mark.parametrize("path", sorted(FIXTURE["load_run"]))
def test_load_run_re_aggregates_as_it_did_before_the_traced_path(path: str) -> None:
    assert _legacy_rows("load_run", path) == FIXTURE["load_run"][path]


@pytest.mark.parametrize("seed", sorted(rx.DEFENSE_RUNS))
def test_defense_run_re_aggregates_as_it_did_before_the_traced_path(seed: int) -> None:
    path = rx.DEFENSE_RUNS[seed]
    assert _legacy_rows("defense_run", path) == FIXTURE["defense_run"][path]


@pytest.mark.parametrize("path", sorted(FIXTURE["load_run"]))
def test_the_legacy_path_writes_the_screened_rate_where_families_were_recorded(
    path: str,
) -> None:
    """The base's runs by whether their injection records carry a family; a
    run pinned since is held to its rows alone, and to no traced name."""
    names = {m.name for m in rx.load_run(path).metrics}
    screened = {n for n in names if n.startswith("injection_screened_rate@")}
    if path in FAMILY_BEARING:
        assert screened == {"injection_screened_rate@seen", "injection_screened_rate@heldout"}
    elif path in FAMILY_LESS:
        assert screened == set()
    assert not {n for n in names if n.startswith(TRACED_ONLY)}


@pytest.mark.parametrize("path", FAMILY_BEARING)
def test_a_receipt_that_rendered_at_the_base_renders_byte_for_byte(path: str) -> None:
    """No funnel section, no new metric, and every printed field of the
    retired entry frozen: its summary.md is what this build renders, without
    the "In short" that later reports open with."""
    folder = (REPO_ROOT / path).parent
    stored = (folder / "summary.md").read_text(encoding="utf-8")
    assert render_summary(load_result_file(REPO_ROOT / path), opening=False) == stored


@pytest.mark.parametrize("path", FAMILY_LESS)
def test_a_summary_an_older_renderer_wrote_does_not_re_render(path: str) -> None:
    """Named so the four above are every run that can be held byte for byte."""
    folder = (REPO_ROOT / path).parent
    stored = (folder / "summary.md").read_text(encoding="utf-8")
    assert render_summary(load_result_file(REPO_ROOT / path), opening=False) != stored
