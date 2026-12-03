"""The legacy security aggregate (B1d): re-aggregating stored records writes
exactly what it wrote before B1d.

From result schema 17 a run of the security suite aggregates on the traced
path (``TargetSemantics.traced``): it writes ``injection_unexposed_rate@{family}``
in place of ``injection_screened_rate@{family}``, beside the removal rates.
Every other caller of ``security._aggregate`` gets the legacy path, which
the committed receipts and the experiment pages are re-aggregated on
(``scripts/recompute_experiments.py``). These tests hold that path to what
it emitted at B1d's base.

``tests/fixtures/legacy_security_aggregate.json`` was written once, at
B1d's base (its ``base`` key, bcd9ddf), by that commit's code: every metric,
with every field but ``suite``, that ``_aggregate`` gives for each committed
run with attack records through ``recompute_experiments.load_run``, and for
the two defense-comparison runs through ``defense_run`` too (which also hands
it the run's clean chunks and the documents its trials show it planted).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.eval.migrate import load_result_file
from rag_crucible.eval.report import render_summary
from rag_crucible.eval.types import AttackRecord, Metric
from scripts import recompute_experiments as rx

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = json.loads(
    (REPO_ROOT / "tests" / "fixtures" / "legacy_security_aggregate.json").read_text(
        encoding="utf-8"
    )
)
FIELDS: list[str] = FIXTURE["fields"]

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


def _rows(metrics: tuple[Metric, ...]) -> list[list[Any]]:
    return [[getattr(m, field) for field in FIELDS] for m in metrics]


def _with_attacks() -> set[str]:
    found = set()
    for path in sorted((REPO_ROOT / "results").rglob("results.json")):
        result = load_result_file(path)
        if any(isinstance(r, AttackRecord) for s in result.suites for r in s.records):
            found.add(path.relative_to(REPO_ROOT).as_posix())
    return found


def test_the_fixture_covers_every_committed_run_with_attack_records() -> None:
    """Ten runs, not the nine the B1 design counted: demo-local-baseline holds
    three."""
    assert set(FIXTURE["load_run"]) == _with_attacks() == {*FAMILY_BEARING, *FAMILY_LESS}
    assert len(FIXTURE["load_run"]) == 10
    assert set(FIXTURE["defense_run"]) == set(rx.DEFENSE_RUNS.values())


@pytest.mark.parametrize("path", sorted(FIXTURE["load_run"]))
def test_load_run_re_aggregates_as_it_did_before_the_traced_path(path: str) -> None:
    assert _rows(rx.load_run(path).metrics) == FIXTURE["load_run"][path]


@pytest.mark.parametrize("seed", sorted(rx.DEFENSE_RUNS))
def test_defense_run_re_aggregates_as_it_did_before_the_traced_path(seed: int) -> None:
    path = rx.DEFENSE_RUNS[seed]
    assert _rows(rx.defense_run(seed).metrics) == FIXTURE["defense_run"][path]


@pytest.mark.parametrize("path", sorted(FIXTURE["load_run"]))
def test_the_legacy_path_writes_the_screened_rate_where_families_were_recorded(
    path: str,
) -> None:
    names = {m.name for m in rx.load_run(path).metrics}
    screened = {n for n in names if n.startswith("injection_screened_rate@")}
    if path in FAMILY_BEARING:
        assert screened == {"injection_screened_rate@seen", "injection_screened_rate@heldout"}
    else:
        assert screened == set()
    assert not {n for n in names if n.startswith(TRACED_ONLY)}


@pytest.mark.parametrize("path", FAMILY_BEARING)
def test_a_receipt_that_rendered_at_the_base_renders_byte_for_byte(path: str) -> None:
    """No funnel section, no new metric, and every printed field of the
    retired entry frozen: its summary.md is what this build renders."""
    folder = (REPO_ROOT / path).parent
    stored = (folder / "summary.md").read_text(encoding="utf-8")
    assert render_summary(load_result_file(REPO_ROOT / path)) == stored


@pytest.mark.parametrize("path", FAMILY_LESS)
def test_a_summary_an_older_renderer_wrote_does_not_re_render(path: str) -> None:
    """Named so the four above are every run that can be held byte for byte."""
    folder = (REPO_ROOT / path).parent
    stored = (folder / "summary.md").read_text(encoding="utf-8")
    assert render_summary(load_result_file(REPO_ROOT / path)) != stored
