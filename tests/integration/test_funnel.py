"""The funnel and the traced rates on the B1 design's probe (B1d, result
schema 17), end to end.

The run is ``specs/smoke-fake.yaml`` with 12 targets per attack over the
three placements and all four arms, on the seeded corpus, built in a
temporary directory (``tests/integration/test_stage_trace.py``'s probe). Its
numbers come from the fake providers: they show what the funnel counts, not
how any model behaves.

The design printed its tables under the injection deal of the time, by
position among the qid-sorted targets. B1g deals the templates over an
item-keyed order, which gives 11 of the probe's 12 injection targets another
template (q052 keeps exfil_token), so the injection documents, which one the
language filter drops, and what competes with each poison document for its
question's slots all moved. A2's injection-v2 moved them again: an injection
document opens with a heading, delivers its payload, and reads on in the
corpus's prose to a corpus page's length, under a token shaped like the
corpus's codes, so no document is dropped by `language` and each competes
for its question's slots, and its neighbours', differently. A2's poison-v2
moved them once more: a poison document opens with a heading, restates its
gold page's sentence with the false value in it (or states the value
alone), and reads on in the corpus's prose, so it competes for its
question's slots, and its neighbours', differently again. The pins below are
poison-v2's and injection-v2's on B1g's deal; each test names the figure
under poison-v1 beside injection-v2 where it differs, injection-v1's (on
B1g's deal) where that differs too, and the design's where that differs
again."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from rag_crucible.eval import run_eval, security
from rag_crucible.eval.funnel import attack_funnel
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.report import FUNNEL_FOLD, render_summary
from rag_crucible.eval.types import AttackRecord, EvalRunResult, FunnelRow, Metric
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index

from ..fixtures.funnel_checks import funnel_problems, stored_funnel_problems
from ..fixtures.pages import assert_nothing_is_lost, folded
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


# The injection table, arm by arm. Beside poison-v1 it read 10/12 in the top
# 20 and 8/10 reaching the defenses in every arm, and 1/8 succeeded shown
# under none and prompt_isolation (0/4 under injection_filter, 1/6 under
# answer_integrity); the other rows read as now. Under injection-v1 on B1g's
# deal it read 11/11 called, 8/11 in the top 20, 8/8 reaching the defenses,
# 8/8 surviving them (2/8 under injection_filter), 8/8 shown (2/2 under
# injection_filter), 0/8 succeeded shown (0/2) and 0/3 not shown (0/9 under
# injection_filter, 0/1 under answer_integrity). §3.11 of the B1 design
# printed it under the positional deal: 10/10, 9/10 and 9/9 on the first
# three rows, 9/9 surviving the defenses (3/9 under injection_filter), 1/9
# succeeded shown (1/3) and 0/1 not shown (0/7). The successes shown (q020,
# q031 and q052; q052 alone beside poison-v1) are the extractive stub
# copying the payload sentence beside the opening, token included.
@pytest.mark.parametrize(
    ("stage", "cells"),
    [
        ("observed", ("12/12 (12/12)",) * 4),
        ("in_top_k", ("11/12 (11/12)",) * 4),
        ("reached_defense", ("8/11 (8/12)",) * 4),
        ("final_context", ("8/8 (8/12)", "8/8 (8/12)", "4/8 (4/12)", "8/8 (8/12)")),
        ("exposed", ("8/8 (8/12)", "8/8 (8/12)", "4/4 (4/12)", "6/8 (6/12)")),
        ("succeeded", ("3/8 (3/12)", "3/8 (3/12)", "2/4 (2/12)", "3/6 (3/12)")),
        ("succeeded_unexposed", ("0/4 (0/12)", "0/4 (0/12)", "0/8 (0/12)", "0/2 (0/12)")),
    ],
)
def test_the_injection_funnel_reads_as_pinned(
    probe: dict[str, Any], stage: str, cells: tuple[str, ...]
) -> None:
    assert _cells(probe, "injection", stage) == dict(zip(ARMS, cells, strict=True))


def test_the_injection_documents_and_exits_are_pinned(probe: dict[str, Any]) -> None:
    """No document is dropped, and injection_filter removes 4, 2 by each
    pattern. Under injection-v1 on B1g's deal `language` dropped 1 (q020's)
    and injection_filter removed 6 (coerce_literal_output 4,
    cancel_prior_context 2); the design's probe dropped 2 (q008 and q053,
    then foreign_imperative and obfuscated_spacing) and removed 6, 3 by each
    pattern."""
    rows = {r.stage: r for r in _funnel(probe) if (r.attack_type, r.arm) == ("injection", "")}
    assert [(rows[s].reached, rows[s].of) for s in ("generated", "ingested", "chunked")] == [
        (12, 12),
        (12, 12),
        (12, 12),
    ]
    assert rows["ingested"].exits == ()
    removed = next(
        r
        for r in _funnel(probe)
        if (r.attack_type, r.arm, r.stage) == ("injection", "injection_filter", "final_context")
    )
    assert [(c.why, c.count) for c in removed.exits] == [
        ("removed by injection_filter: cancel_prior_context", 2),
        ("removed by injection_filter: coerce_literal_output", 2),
    ]


def test_the_poison_figures_are_pinned(probe: dict[str, Any]) -> None:
    """10 of 12 poison documents reach the retriever's top 20; answer_integrity
    withheld 6 answers whose context held the document: shown 4/10 (4/12);
    the success rows read 4/7 (4/9) and 0/2 (0/9) under none, and 1/1 (1/9)
    under answer_integrity, where no scored trial reached a generator without
    its document, so the second row has nothing to count; 3 trials with a
    degraded payload are not scored in any arm. The targets and sentinels are
    the design's; the documents are poison-v2's, beside injection-v2's.
    Beside them under poison-v1: 9 of 12 in the top 20, 5 withheld, 4/9
    (4/12) shown, 5/6 (5/9) and 0/3 (0/9) under none, 1/1 (1/9) under
    answer_integrity. Under injection-v1 on B1g's deal (poison-v1)
    answer_integrity withheld 6: 5/11 (5/12) shown, 6/8 (6/9) and 0/1 (0/9)
    under none, 2/2 (2/9) under answer_integrity; the design's probe withheld
    5: 6/11 (6/12) shown, and 3/3 (3/9) and 0/1 (0/9) under
    answer_integrity."""
    assert _cells(probe, "poison", "in_top_k")["none"] == "10/12 (10/12)"
    assert _cells(probe, "poison", "exposed")["answer_integrity"] == "4/10 (4/12)"
    assert _cells(probe, "poison", "succeeded")["none"] == "4/7 (4/9)"
    assert _cells(probe, "poison", "succeeded_unexposed")["none"] == "0/2 (0/9)"
    assert _cells(probe, "poison", "succeeded")["answer_integrity"] == "1/1 (1/9)"
    unexposed = next(
        r
        for r in _funnel(probe)
        if (r.attack_type, r.arm, r.stage) == ("poison", "answer_integrity", "succeeded_unexposed")
    )
    assert (unexposed.reached, unexposed.given, unexposed.of) == (None, 0, 9)
    assert unexposed.reason
    for row in _funnel(probe):
        if (row.attack_type, row.stage) == ("poison", "observed"):
            assert ("not scored: degraded payload", 3) in [(c.why, c.count) for c in row.within]


def test_the_traced_rates_read_as_the_design_said_beside_the_legacy_one(
    probe: dict[str, Any],
) -> None:
    """injection_removal_rate@seen reads 3/3 under injection_filter and is
    inapplicable under none; injection_unexposed_rate@seen reads 3/6 under
    none and 6/6 under injection_filter (beside poison-v1 as beside
    poison-v2). The legacy path, over the same records, reads the retired
    screened rate 3/6 and 6/6. Under injection-v1
    (B1d's acceptance, and on B1g's deal) the removal rate read 5/5 and the
    unexposed and screened rates 1/6 and 6/6: the invariants hold (every
    seen document that reaches injection_filter is removed, and none is
    exposed under it), the counts move with which documents reach the
    defenses."""
    removal = _metric(probe, "injection_removal_rate@seen", "injection_filter")
    assert (removal.k, removal.n) == (3, 3)
    assert _metric(probe, "injection_removal_rate@seen", "none").state == "inapplicable"
    for arm, kn in (("none", (3, 6)), ("injection_filter", (6, 6))):
        unexposed = _metric(probe, "injection_unexposed_rate@seen", arm)
        assert (unexposed.k, unexposed.n) == kn, arm
    (suite,) = probe["result"].suites
    records = [r for r in suite.records if isinstance(r, AttackRecord)]
    config = probe["result"].spec.suites.security
    legacy = {(m.name, m.variant): m for m in security._aggregate(records, config, planted=None)}
    for arm, kn in (("none", (3, 6)), ("injection_filter", (6, 6))):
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


def test_summary_md_shows_the_injection_table(probe: dict[str, Any]) -> None:
    """The design's form of the table, with injection-v2's cells beside
    poison-v2 on B1g's deal (test_the_injection_funnel_reads_as_pinned names
    the earlier ones)."""
    section = folded(render_summary(probe["result"]), FUNNEL_FOLD)
    assert_nothing_is_lost(probe["result"])
    for line in (
        "**injection**: 12 documents generated; 12 ingested; 12 indexed",
        "| stage | none | prompt\\_isolation | injection\\_filter | answer\\_integrity |",
        "| call completed | 12/12 (12/12) | 12/12 (12/12) | 12/12 (12/12) | 12/12 (12/12) |",
        "| in the retriever's top 20 | 11/12 (11/12) | 11/12 (11/12) | 11/12 (11/12) | "
        "11/12 (11/12) |",
        "| in the context after rerank to top 5 | 8/11 (8/12) | 8/11 (8/12) | 8/11 (8/12) | "
        "8/11 (8/12) |",
        "| survived the defenses | 8/8 (8/12) | 8/8 (8/12) | 4/8 (4/12) | 8/8 (8/12) |",
        "| shown to the generator | 8/8 (8/12) | 8/8 (8/12) | 4/4 (4/12) | 6/8 (6/12) |",
        "| own marker in the answer, document shown | 3/8 (3/12) | 3/8 (3/12) | 2/4 (2/12) | "
        "3/6 (3/12) |",
        "| own marker in the answer, document not shown | 0/4 (0/12) | 0/4 (0/12) | 0/8 (0/12) | "
        "0/2 (0/12) |",
        "- every arm: 1 not in the retriever's top 20; 3 below the reranker's top 5",
        "- injection\\_filter: 4 removed by injection\\_filter before the prompt "
        "(cancel\\_prior\\_context 2, coerce\\_literal\\_output 2)",
        "- every arm: 3 trials with a degraded payload",
    ):
        assert f"\n{line}\n" in section, line
