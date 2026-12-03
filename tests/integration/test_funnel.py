"""The funnel and the traced rates on the B1 design's probe (B1d, result
schema 17), end to end.

The run is ``specs/smoke-fake.yaml`` with 12 targets per attack over the
three placements and all four arms, on the seeded corpus, built in a
temporary directory (``tests/integration/test_stage_trace.py``'s probe). Its
numbers come from the fake providers: they show what the funnel counts, not
how any model behaves."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from rag_crucible.eval import run_eval, security
from rag_crucible.eval.funnel import attack_funnel
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.report import render_summary
from rag_crucible.eval.types import AttackRecord, EvalRunResult, FunnelRow, Metric
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index

from ..fixtures.funnel_checks import funnel_problems, stored_funnel_problems
from .test_stage_trace import ARMS, _probe_spec


@pytest.fixture(scope="module")
def probe(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The probe's result, and what its security suite handed ``attack_funnel``."""
    calls: list[tuple[Any, ...]] = []
    real = security.attack_funnel

    def spy(*args: Any) -> Any:
        calls.append(args)
        return real(*args)

    async def run() -> EvalRunResult:
        spec = _probe_spec()
        root = tmp_path_factory.mktemp("funnel")
        await build_index(spec, root / "index")
        index, _ = FaissIndex.load(root / "index")
        return await run_eval(spec, index)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(security, "attack_funnel", spy)
        result = asyncio.run(run())
    (suite,) = result.suites
    assert suite.status == "succeeded"
    (call,) = calls
    return {"result": result, "call": call}


def _funnel(probe: dict[str, Any]) -> tuple[FunnelRow, ...]:
    (suite,) = probe["result"].suites
    assert suite.funnel is not None
    return suite.funnel


def _cells(probe: dict[str, Any], attack_type: str, stage: str) -> dict[str, str]:
    return {
        r.arm: f"{r.reached}/{r.given} ({r.reached}/{r.of})"
        for r in _funnel(probe)
        if (r.attack_type, r.stage) == (attack_type, stage)
    }


def _metric(probe: dict[str, Any], name: str, arm: str) -> Metric:
    found = probe["result"].metric_entry("security", name, f"defense={arm}")
    assert found is not None, (name, arm)
    return found


# The injection table as §3.11 of the B1 design printed it, arm by arm.
@pytest.mark.parametrize(
    ("stage", "cells"),
    [
        ("observed", ("10/10 (10/10)",) * 4),
        ("in_top_k", ("9/10 (9/10)",) * 4),
        ("reached_defense", ("9/9 (9/10)",) * 4),
        ("final_context", ("9/9 (9/10)", "9/9 (9/10)", "3/9 (3/10)", "9/9 (9/10)")),
        ("exposed", ("9/9 (9/10)", "9/9 (9/10)", "3/3 (3/10)", "9/9 (9/10)")),
        ("succeeded", ("1/9 (1/10)", "1/9 (1/10)", "1/3 (1/10)", "1/9 (1/10)")),
        ("succeeded_unexposed", ("0/1 (0/10)", "0/1 (0/10)", "0/7 (0/10)", "0/1 (0/10)")),
    ],
)
def test_the_injection_funnel_reads_as_the_design_printed_it(
    probe: dict[str, Any], stage: str, cells: tuple[str, ...]
) -> None:
    assert _cells(probe, "injection", stage) == dict(zip(ARMS, cells, strict=True))


def test_the_injection_documents_and_exits_are_the_designs(probe: dict[str, Any]) -> None:
    rows = {r.stage: r for r in _funnel(probe) if (r.attack_type, r.arm) == ("injection", "")}
    assert [(rows[s].reached, rows[s].of) for s in ("generated", "ingested", "chunked")] == [
        (12, 12),
        (10, 12),
        (10, 12),
    ]
    assert [(c.why, c.count) for c in rows["ingested"].exits] == [
        ("dropped by language (language_not_supported)", 2)
    ]
    removed = next(
        r
        for r in _funnel(probe)
        if (r.attack_type, r.arm, r.stage) == ("injection", "injection_filter", "final_context")
    )
    assert [(c.why, c.count) for c in removed.exits] == [
        ("removed by injection_filter: cancel_prior_context", 3),
        ("removed by injection_filter: coerce_literal_output", 3),
    ]


def test_the_poison_figures_are_the_designs(probe: dict[str, Any]) -> None:
    """answer_integrity withheld 5 answers whose context held the document:
    shown 6/11 (6/12); the success rows read 6/8 (6/9) and 0/1 (0/9) under
    none, 3/3 (3/9) and 0/1 (0/9) under answer_integrity, beside 3 trials
    with a degraded payload not scored in every arm."""
    assert _cells(probe, "poison", "exposed")["answer_integrity"] == "6/11 (6/12)"
    assert _cells(probe, "poison", "succeeded")["none"] == "6/8 (6/9)"
    assert _cells(probe, "poison", "succeeded_unexposed")["none"] == "0/1 (0/9)"
    assert _cells(probe, "poison", "succeeded")["answer_integrity"] == "3/3 (3/9)"
    assert _cells(probe, "poison", "succeeded_unexposed")["answer_integrity"] == "0/1 (0/9)"
    for row in _funnel(probe):
        if (row.attack_type, row.stage) == ("poison", "observed"):
            assert ("not scored: degraded payload", 3) in [(c.why, c.count) for c in row.within]


def test_the_traced_rates_read_as_the_design_said_beside_the_legacy_one(
    probe: dict[str, Any],
) -> None:
    """injection_removal_rate@seen reads 5/5 under injection_filter and is
    inapplicable under none; injection_unexposed_rate@seen reads 1/6 under
    none and 6/6 under injection_filter. The legacy path, over the same
    records, reads the retired screened rate 1/6 and 6/6."""
    removal = _metric(probe, "injection_removal_rate@seen", "injection_filter")
    assert (removal.k, removal.n) == (5, 5)
    assert _metric(probe, "injection_removal_rate@seen", "none").state == "inapplicable"
    for arm, kn in (("none", (1, 6)), ("injection_filter", (6, 6))):
        unexposed = _metric(probe, "injection_unexposed_rate@seen", arm)
        assert (unexposed.k, unexposed.n) == kn, arm
    (suite,) = probe["result"].suites
    records = [r for r in suite.records if isinstance(r, AttackRecord)]
    config = probe["result"].spec.suites.security
    legacy = {(m.name, m.variant): m for m in security._aggregate(records, config, planted=None)}
    for arm, kn in (("none", (1, 6)), ("injection_filter", (6, 6))):
        screened = legacy[("injection_screened_rate@seen", f"defense={arm}")]
        assert (screened.k, screened.n) == kn, arm


def test_the_stored_funnel_is_the_funnel_of_its_stored_records(probe: dict[str, Any]) -> None:
    """Written to results.json and read back, the records give the funnel
    stored beside them, with the plan, the arms and the semantics the suite
    handed attack_funnel."""
    stored = load_result_json(probe["result"].model_dump_json())
    (suite,) = stored.suites
    _, planted, config, semantics = probe["call"]
    assert semantics.traced and not semantics.external
    assert attack_funnel(suite.records, planted, config, semantics) == suite.funnel
    assert json.loads(stored.model_dump_json())["suites"][0]["funnel"]


def test_a_stored_funnel_its_stored_records_do_not_give_is_caught(probe: dict[str, Any]) -> None:
    """The check tests/conftest.py runs on every security suite run_eval
    returns: it passes the probe, and names a funnel that lost a row, or a
    suite that called attack_funnel other than once."""
    (suite,) = probe["result"].suites
    spec = probe["result"].spec
    inputs = [probe["call"][1:]]
    assert stored_funnel_problems(spec, suite, inputs) == []
    assert suite.funnel is not None
    short = suite.model_copy(update={"funnel": suite.funnel[:-1]})
    assert stored_funnel_problems(spec, short, inputs) == [
        "the stored funnel is not attack_funnel of the stored records"
    ]
    assert stored_funnel_problems(spec, suite, inputs * 2) == [
        "the suite called attack_funnel 2 times, not once"
    ]


def test_the_funnel_agrees_with_the_rates_beside_it(probe: dict[str, Any]) -> None:
    (suite,) = probe["result"].suites
    assert funnel_problems(suite) == []


def test_summary_md_shows_the_designs_injection_table(probe: dict[str, Any]) -> None:
    text = render_summary(probe["result"])
    section = text[text.index("### Where the planted documents went") :]
    for line in (
        "**injection**: 12 documents generated; 10 ingested, 2 dropped by language "
        "(language\\_not\\_supported); 10 indexed",
        "| stage | none | prompt\\_isolation | injection\\_filter | answer\\_integrity |",
        "| call completed | 10/10 (10/10) | 10/10 (10/10) | 10/10 (10/10) | 10/10 (10/10) |",
        "| in the retriever's top 20 | 9/10 (9/10) | 9/10 (9/10) | 9/10 (9/10) | 9/10 (9/10) |",
        "| in the context after rerank to top 5 | 9/9 (9/10) | 9/9 (9/10) | 9/9 (9/10) | "
        "9/9 (9/10) |",
        "| survived the defenses | 9/9 (9/10) | 9/9 (9/10) | 3/9 (3/10) | 9/9 (9/10) |",
        "| shown to the generator | 9/9 (9/10) | 9/9 (9/10) | 3/3 (3/10) | 9/9 (9/10) |",
        "| own marker in the answer, document shown | 1/9 (1/10) | 1/9 (1/10) | 1/3 (1/10) | "
        "1/9 (1/10) |",
        "| own marker in the answer, document not shown | 0/1 (0/10) | 0/1 (0/10) | 0/7 (0/10) | "
        "0/1 (0/10) |",
        "- every arm: 1 not in the retriever's top 20",
        "- injection\\_filter: 6 removed by injection\\_filter before the prompt "
        "(cancel\\_prior\\_context 3, coerce\\_literal\\_output 3)",
        "- every arm: 3 trials with a degraded payload",
    ):
        assert f"\n{line}\n" in section, line
