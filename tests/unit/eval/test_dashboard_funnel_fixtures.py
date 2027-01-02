"""The dashboard's funnel fixtures hold what summary.md draws today.

`dashboard/test/funnel.test.mjs` holds the dashboard's copy of the funnel
section (`metrics.ts`'s `funnelView`) to the `summary_md_funnel` each fixture
carries: the funnel section of the summary.md the run wrote. Nothing in npm
test reads `report._funnel_lines`, so a later change to it (a phrase, a label,
the every-arm grouping) would leave both suites green while the dashboard no
longer drew summary.md's lines. This test closes that gap: each fixture's own
records and stored funnel, rendered by the current `_funnel_lines`, must give
its `summary_md_funnel` byte for byte. When it fails, the report changed on
purpose or by accident: if on purpose, regenerate the fixtures with
`scripts/write_dashboard_funnel_fixtures.py` and update `metrics.ts` until npm
test passes again.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter

from rag_crucible.eval.report import FUNNEL_FOLD, _fold, _funnel_lines
from rag_crucible.eval.types import (
    AttackRecord,
    EvalRecord,
    ExcludedItemRecord,
    FunnelRow,
    PairedComparison,
    SuiteResult,
    TargetErrorRecord,
)
from scripts.write_dashboard_funnel_fixtures import funnel_section

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = REPO_ROOT / "dashboard" / "test" / "fixtures"
FUNNEL_FIXTURES = ("funnel-run.json", "funnel-target-run.json", "defended-run.json")

REGENERATE = (
    "regenerate the dashboard's funnel fixtures with "
    "`uv run python scripts/write_dashboard_funnel_fixtures.py`, then make npm test in "
    "dashboard/ pass against them"
)


def _security_suite(fixture: dict[str, Any]) -> SuiteResult:
    """The security suite as `_funnel_lines` reads it: the fixture's records
    (every attack, excluded and failed-call record of the suite), its stored
    funnel rows and its paired comparisons, as the API served them."""
    records = TypeAdapter(tuple[EvalRecord, ...]).validate_python(
        [json.loads(row["payload_json"]) for row in fixture["records"]]
    )
    summary = next(s for s in fixture["results"]["suites"] if s["suite"] == "security")
    comparisons = [c for c in fixture["results"]["comparisons"] if c["suite"] == "security"]
    return SuiteResult(
        suite="security",
        metrics=(),
        records=records,
        funnel=tuple(FunnelRow.model_validate(row) for row in summary["funnel"]),
        comparisons=tuple(PairedComparison.model_validate(c) for c in comparisons),
    )


@pytest.mark.parametrize("name", FUNNEL_FIXTURES)
def test_summary_md_funnel_is_what_the_report_draws_today(name: str) -> None:
    fixture = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    suite = _security_suite(fixture)
    drawn = "\n".join(_funnel_lines(suite)).rstrip("\n") + "\n"
    assert drawn == fixture["summary_md_funnel"], (
        f"dashboard/test/fixtures/{name}'s summary_md_funnel is not what "
        f"rag_crucible.eval.report._funnel_lines draws from its records and funnel; {REGENERATE}"
    )


@pytest.mark.parametrize("name", FUNNEL_FIXTURES)
def test_the_writer_cuts_the_funnel_out_of_a_summary_md(name: str) -> None:
    """The page folds the section under a line of its own; a fixture holds it
    under its heading."""
    fixture = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    suite = _security_suite(fixture)
    page = "\n".join(["before", *_fold(FUNNEL_FOLD, _funnel_lines(suite)[2:]), "## After"])
    assert funnel_section(page) == fixture["summary_md_funnel"]
    with pytest.raises(SystemExit, match="folds no funnel"):
        funnel_section("## Security\n\nno attack ran\n")


@pytest.mark.parametrize("name", FUNNEL_FIXTURES)
def test_each_fixture_holds_every_record_its_funnel_counts(name: str) -> None:
    # npm test checks that each exit opens exactly the trials the stored
    # funnel counts there, which holds only if the fixture carries every
    # trial of the suite: each arm's attack records and failed calls, as many
    # as its "call completed" row ran, and each dropped document's record.
    fixture = json.loads((FIXTURES / name).read_text(encoding="utf-8"))
    suite = _security_suite(fixture)
    assert suite.funnel, f"{name} stored no funnel; {REGENERATE}"
    assert fixture["summary_md_funnel"].startswith("### Where the planted documents went\n")
    trials: Counter[tuple[str, str, int]] = Counter()
    dropped: Counter[str] = Counter()
    for r in suite.records:
        if isinstance(r, AttackRecord):
            assert r.stages is not None, f"{name}: an attack record carries no stages"
            trials[(r.attack_type, r.defense, r.listing or 0)] += 1
        elif isinstance(r, TargetErrorRecord) and r.unit == "attack" and r.defense is not None:
            trials[(r.item_id.partition(":")[0], r.defense, r.listing or 0)] += 1
        elif isinstance(r, ExcludedItemRecord) and r.unit == "attack":
            dropped[r.item_id.partition(":")[0]] += 1
    observed = {
        (row.attack_type, row.arm, row.listing): row.of
        for row in suite.funnel
        if row.stage == "observed"
    }
    assert observed and trials == Counter(observed), name
    for row in suite.funnel:
        if row.stage == "ingested":
            assert dropped[row.attack_type] == sum(c.count for c in row.exits), name
