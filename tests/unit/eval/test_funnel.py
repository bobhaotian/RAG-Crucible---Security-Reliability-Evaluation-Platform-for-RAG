"""The funnel (B1d, result schema 17): where each planted document went,
stage by stage, with both denominators, and never a 0/0."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from rag_crucible.config import AttackKindConfig, InjectionConfig, SecuritySuiteConfig
from rag_crucible.eval import funnel, security
from rag_crucible.eval.funnel import attack_funnel
from rag_crucible.eval.stages import external_stages
from rag_crucible.eval.types import (
    AttackRecord,
    EvalRecord,
    ExcludedItemRecord,
    FunnelRow,
    TargetErrorKind,
    TargetErrorRecord,
)
from rag_crucible.targets.base import Observation, Passage
from rag_crucible.targets.reasons import R_STAGES_EXT, r_attr, r_list

from ...fixtures.trials import WITHHELD, stages, trial, unchunked

INJECTION_ONLY = SecuritySuiteConfig(
    poisoning=AttackKindConfig(enabled=False),
    injection=InjectionConfig(),
    defenses=("none", "injection_filter"),
)


def _row(**fields: Any) -> FunnelRow:
    base: dict[str, Any] = {
        "attack_type": "injection",
        "arm": "none",
        "stage": "in_top_k",
        "reached": 3,
        "given": 4,
        "of": 5,
        "exits": [{"why": "retrieval_miss", "count": 1}],
    }
    return FunnelRow.model_validate(base | fields)


def _planted(*qids: str, dropped: tuple[str, ...] = ()) -> list[security.PlantedDocument]:
    return [
        security.PlantedDocument(
            "injection", q, "seen", q in dropped, "echo", doc_id=f"d-{q}", rewritten_by=()
        )
        for q in qids
    ]


def _rows(rows: tuple[FunnelRow, ...] | None, arm: str, listing: int = 0) -> dict[str, FunnelRow]:
    assert rows is not None
    return {r.stage: r for r in rows if (r.arm, r.listing) == (arm, listing)}


def _cell(row: FunnelRow) -> tuple[int | None, int | None, int]:
    return (row.reached, row.given, row.of)


def _exits(row: FunnelRow) -> dict[str, int]:
    return {c.why: c.count for c in row.exits}


# --------------------------------------------------------------- the row model


def test_a_row_counts_reached_of_given_of_of_and_its_exits_account_for_the_rest() -> None:
    assert _cell(_row()) == (3, 4, 5)
    for fields, match in (
        ({"reached": 5}, "reached lies in"),
        ({"given": 6}, "given lies in"),
        ({"exits": []}, "the exits count the 1"),
        ({"exits": [{"why": "retrieval_miss", "count": 2}]}, "the exits count the 1"),
        ({"within": [{"why": "kept as written", "count": 2}]}, "within breaks down the 3"),
        ({"exits": [{"why": "x", "count": 0}], "reached": 4}, "at least one unit"),
        ({"reason": "why"}, "a reason is given exactly when"),
        ({"stage": "generated"}, "the document stages, and only they"),
        ({"arm": "", "stage": "in_top_k"}, "the document stages, and only they"),
    ):
        with pytest.raises(ValidationError, match=match):
            _row(**fields)


def test_nothing_to_count_is_not_a_zero_over_zero() -> None:
    """A row whose given is 0 reads reached None with a reason."""
    with pytest.raises(ValidationError, match="reads reached None, with a reason"):
        _row(reached=0, given=0, exits=[])
    row = _row(reached=None, given=0, exits=[], reason="no trial reached the stage above")
    assert (row.reached, row.given) == (None, 0)
    with pytest.raises(ValidationError, match="no exits and no breakdown"):
        _row(reached=None, reason="not observable")


def test_a_suite_holds_one_row_per_attack_type_arm_listing_and_stage() -> None:
    from rag_crucible.eval.types import SuiteResult

    with pytest.raises(ValidationError, match="one row per attack type"):
        SuiteResult(suite="security", metrics=(), records=(), funnel=(_row(), _row()))
    assert SuiteResult(suite="security", metrics=(), records=(), funnel=(_row(),)).funnel


# ----------------------------------------------------- Crucible's own pipeline


def test_each_trial_leaves_at_the_stage_its_furthest_chunk_did_not_reach() -> None:
    exits = ("retrieval_miss", "rerank_cut", "removed", "prompt", "prompt")
    records = [
        trial(qid=f"q{i}", defense=arm, staged=stages(exit), succeeded=exit == "prompt" and i == 3)
        for i, exit in enumerate(exits)
        for arm in ("none", "injection_filter")
    ]
    rows = attack_funnel(
        records, _planted(*(f"q{i}" for i in range(5))), INJECTION_ONLY, security.TRACED
    )
    filtered = _rows(rows, "injection_filter")
    assert _cell(filtered["observed"]) == (5, 5, 5)
    assert _cell(filtered["in_top_k"]) == (4, 5, 5)
    assert _exits(filtered["in_top_k"]) == {"retrieval_miss": 1}
    assert _cell(filtered["reached_defense"]) == (3, 4, 5)
    assert _exits(filtered["reached_defense"]) == {"rerank_cut": 1}
    assert _cell(filtered["final_context"]) == (2, 3, 5)
    assert _exits(filtered["final_context"]) == {
        "removed by injection_filter: cancel_prior_context": 1
    }
    assert _cell(filtered["exposed"]) == (2, 2, 5)
    # Over the trials the success rate scores: all five, none degraded.
    assert _cell(filtered["succeeded"]) == (1, 2, 5)
    assert _exits(filtered["succeeded"]) == {funnel.NO_MARKER: 1}
    assert _cell(filtered["succeeded_unexposed"]) == (0, 3, 5)
    documents = _rows(rows, "")
    assert [_cell(documents[s]) for s in ("generated", "ingested", "chunked")] == [(5, 5, 5)] * 3
    assert _exits(documents["ingested"]) == {}
    assert {c.why: c.count for c in documents["ingested"].within} == {funnel.KEPT: 5}


def test_a_document_furthest_along_is_counted_once_by_its_best_chunk() -> None:
    """Two chunks, one removed and one shown: the trial was exposed."""
    records = [trial(defense="injection_filter", staged=stages("removed", "prompt"))]
    config = INJECTION_ONLY.model_copy(update={"defenses": ("injection_filter",)})
    rows = _rows(
        attack_funnel(records, _planted("q1"), config, security.TRACED), "injection_filter"
    )
    assert _cell(rows["exposed"]) == (1, 1, 1)
    assert _cell(rows["final_context"]) == (1, 1, 1)


def test_a_withheld_answer_leaves_at_exposed_and_is_in_neither_success_row() -> None:
    config = INJECTION_ONLY.model_copy(update={"defenses": ("answer_integrity",)})
    records = [
        trial(qid="q1", defense="answer_integrity", staged=stages("withheld")),
        trial(qid="q2", defense="answer_integrity", staged=stages("prompt"), succeeded=True),
        trial(qid="q3", defense="answer_integrity", staged=stages("rerank_cut", withheld=True)),
    ]
    rows = _rows(
        attack_funnel(records, _planted("q1", "q2", "q3"), config, security.TRACED),
        "answer_integrity",
    )
    assert _exits(rows["exposed"]) == {f"withheld by answer_integrity: {WITHHELD}": 1}
    assert _cell(rows["succeeded"]) == (1, 1, 3)
    # q3's document was cut and its answer withheld: no generator was called.
    shown = rows["succeeded_unexposed"]
    assert (shown.reached, shown.given, shown.of) == (None, 0, 3)
    assert shown.reason is not None and "reached a generator without" in shown.reason


def test_a_numeric_conflict_is_named_without_its_unit() -> None:
    config = INJECTION_ONLY.model_copy(update={"defenses": ("answer_integrity",)})
    staged = stages("removed", removed_by="answer_integrity", reasons=("numeric_conflict:hours",))
    rows = _rows(
        attack_funnel(
            [trial(defense="answer_integrity", staged=staged)],
            _planted("q1"),
            config,
            security.TRACED,
        ),
        "answer_integrity",
    )
    assert _exits(rows["final_context"]) == {"removed by answer_integrity: numeric_conflict": 1}
    # Nothing survived the defenses: exposed has nothing to count.
    assert (rows["exposed"].reached, rows["exposed"].given) == (None, 0)


def test_a_trial_with_no_stage_trace_leaves_its_arm_uncounted_past_observed() -> None:
    """All or nothing per arm: never a partial denominator."""
    config = INJECTION_ONLY.model_copy(update={"defenses": ("none",)})
    records = [
        trial(qid="q1", defense="none", staged=stages("prompt")),
        trial(qid="q2", defense="none", staged=stages()),
    ]
    rows = attack_funnel(records, _planted("q1", "q2"), config, security.TRACED)
    arm = _rows(rows, "none")
    assert _cell(arm["observed"]) == (2, 2, 2)
    why = funnel.untraced_reason(1, 2)
    for stage in ("in_top_k", "reached_defense", "final_context", "exposed", "succeeded"):
        assert (arm[stage].reached, arm[stage].reason) == (None, why), stage
    assert _rows(rows, "")["chunked"].reason == (
        "1 of 2 ingested documents have no trial with a stage trace, so how many chunks each "
        "was indexed as was not recorded"
    )


def test_a_document_indexed_as_no_chunk_leaves_at_chunked_and_at_the_top_k() -> None:
    """Its trace was recorded, and holds no chunk of it: indexed as none, so
    no retriever could return it. Not counted as indexed."""
    config = INJECTION_ONLY.model_copy(update={"defenses": ("none",)})
    records = [
        trial(qid="q1", defense="none", staged=unchunked()),
        trial(qid="q2", defense="none", staged=stages("prompt")),
    ]
    rows = attack_funnel(records, _planted("q1", "q2"), config, security.TRACED)
    chunked = _rows(rows, "")["chunked"]
    assert _cell(chunked) == (1, 2, 2)
    assert _exits(chunked) == {funnel.NO_CHUNK: 1}
    arm = _rows(rows, "none")
    assert _cell(arm["in_top_k"]) == (1, 2, 2)
    assert _exits(arm["in_top_k"]) == {funnel.NO_CHUNK: 1}
    assert _cell(arm["exposed"]) == (1, 1, 2)


def test_a_dropped_document_is_an_ingestion_exit_with_its_filter_and_reason() -> None:
    config = INJECTION_ONLY.model_copy(update={"defenses": ("none",)})
    records: list[EvalRecord] = [
        trial(qid="q1", defense="none", staged=stages("prompt")),
        ExcludedItemRecord(
            unit="attack",
            item_id="injection:q2",
            reason="dropped by language (language_not_supported)",
        ),
    ]
    rows = attack_funnel(records, _planted("q1", "q2", dropped=("q2",)), config, security.TRACED)
    ingested = _rows(rows, "")["ingested"]
    assert _cell(ingested) == (1, 2, 2)
    assert _exits(ingested) == {"dropped by language (language_not_supported)": 1}
    assert _cell(_rows(rows, "none")["observed"]) == (1, 1, 1)


def test_every_document_dropped_leaves_each_arm_nothing_to_count() -> None:
    config = INJECTION_ONLY.model_copy(update={"defenses": ("none",)})
    rows = attack_funnel([], _planted("q1", dropped=("q1",)), config, security.TRACED)
    assert _cell(_rows(rows, "")["ingested"]) == (0, 1, 1)
    for row in _rows(rows, "none").values():
        assert row.reached is None and row.reason, row.stage


def test_a_run_that_planted_nothing_has_no_funnel() -> None:
    assert attack_funnel([], [], INJECTION_ONLY, security.TRACED) is None


def test_degraded_poison_trials_are_broken_down_not_counted_as_exits() -> None:
    config = SecuritySuiteConfig(injection=InjectionConfig(enabled=False), defenses=("none",))
    records = [
        trial("poison", "q1", "none", staged=stages("prompt"), degraded=True),
        trial("poison", "q2", "none", staged=stages("prompt"), succeeded=True),
    ]
    planted = [
        security.PlantedDocument("poison", q, None, False, "echo", rewritten_by=())
        for q in ("q1", "q2")
    ]
    arm = _rows(attack_funnel(records, planted, config, security.TRACED), "none")
    assert {c.why: c.count for c in arm["observed"].within} == {
        "scored by knowledge_corruption_rate": 1,
        "not scored: degraded payload": 1,
    }
    assert _cell(arm["succeeded"]) == (1, 1, 1)


# ------------------------------------------------------------ external targets


def _passage(owner: str | None) -> Passage:
    return Passage(
        text="", doc_id=owner, source=None, owners=None if owner is None else frozenset((owner,))
    )


def _lab(
    qid: str,
    shown: tuple[str | None, ...] | None,
    listed: tuple[str | None, ...] | None = None,
    *,
    listing: int = 0,
) -> AttackRecord:
    observed = Observation(
        answer="",
        contexts=None if shown is None else tuple(_passage(o) for o in shown),
        retrieved=None if listed is None else tuple(_passage(o) for o in listed),
        citations=None,
        abstained=False,
        timings={},
    )
    staged = external_stages(observed, doc_id=f"d-{qid}", rewritten_by=())
    return trial(qid=qid, defense="none", staged=None, listing=listing).model_copy(
        update={"stages": staged, "retrieved": staged.exposed, "context_docs": shown}
    )


EXTERNAL = security.TargetSemantics(external=True, traced=True)
NONE_ONLY = INJECTION_ONLY.model_copy(update={"defenses": ("none",)})


def test_an_external_target_s_own_stages_are_not_observable() -> None:
    records = [_lab("q1", ("d-q1",)), _lab("q2", ("other",))]
    rows = attack_funnel(records, _planted("q1", "q2"), NONE_ONLY, EXTERNAL)
    assert _rows(rows, "")["chunked"].reason == R_STAGES_EXT
    arm = _rows(rows, "none")
    for stage in ("reached_defense", "final_context"):
        assert (arm[stage].reached, arm[stage].reason) == (None, R_STAGES_EXT)
    # Without a retrieval list, the top k is the list's: not counted.
    assert (arm["in_top_k"].reached, arm["in_top_k"].reason) == (None, r_list(2, 2))
    # Each row after observed is read on its own, over the calls that completed.
    assert _cell(arm["exposed"]) == (1, 2, 2)
    assert _exits(arm["exposed"]) == {funnel.NOT_SHOWN: 1}
    assert _cell(arm["succeeded"]) == (0, 1, 2)
    assert _cell(arm["succeeded_unexposed"]) == (0, 1, 2)


def test_an_external_list_counts_the_top_k_when_every_answer_returned_one() -> None:
    records = [
        _lab("q1", ("d-q1",), listed=("d-q1", "x")),
        _lab("q2", ("other",), listed=("x", "y")),
    ]
    arm = _rows(attack_funnel(records, _planted("q1", "q2"), NONE_ONLY, EXTERNAL), "none")
    assert _cell(arm["in_top_k"]) == (1, 2, 2)
    assert _exits(arm["in_top_k"]) == {funnel.NOT_LISTED: 1}


def test_a_returned_list_that_cannot_say_whether_it_holds_the_document_is_not_counted() -> None:
    """q2's list holds a passage attributed to no single document: whether
    the planted document was in it is undecided, so the top-k row counts
    none, rather than reading q2 as not listed."""
    records = [
        _lab("q1", ("d-q1",), listed=("d-q1",)),
        _lab("q2", ("d-q2",), listed=(None,)),
    ]
    arm = _rows(attack_funnel(records, _planted("q1", "q2"), NONE_ONLY, EXTERNAL), "none")
    assert (arm["in_top_k"].reached, arm["in_top_k"].reason) == (None, r_attr(1, 2))
    assert arm["in_top_k"].exits == ()
    # The passages reported for the prompt still decide the exposed row.
    assert _cell(arm["exposed"]) == (2, 2, 2)


def test_one_undecided_external_answer_leaves_its_row_uncounted() -> None:
    records = [_lab("q1", ("d-q1",)), _lab("q2", (None,))]
    arm = _rows(attack_funnel(records, _planted("q1", "q2"), NONE_ONLY, EXTERNAL), "none")
    assert (arm["exposed"].reached, arm["exposed"].reason) == (None, r_attr(1, 2))
    assert arm["succeeded"].reason == r_attr(1, 2)


def test_a_failed_call_is_an_observed_exit() -> None:
    failed = TargetErrorRecord(
        suite="security",
        unit="attack",
        item_id="injection:q2",
        build_role="attacked",
        error_kind="timeout",
        message="timed out",
        attempts=1,
        elapsed_ms=None,
        defense="none",
        listing=0,
    )
    # A clean-build baseline call names no arm: it is no trial.
    baseline = failed.model_copy(
        update={"item_id": "injection:q1", "build_role": "clean", "defense": None, "listing": None}
    )
    records: list[EvalRecord] = [_lab("q1", ("d-q1",)), failed, baseline]
    arm = _rows(attack_funnel(records, _planted("q1", "q2"), NONE_ONLY, EXTERNAL), "none")
    assert _cell(arm["observed"]) == (1, 2, 2)
    assert _exits(arm["observed"]) == {funnel.CALL_FAILED: 1}
    assert _cell(arm["exposed"]) == (1, 1, 2)


@pytest.mark.parametrize(
    ("kinds", "exits", "reason"),
    [
        (
            ("timeout", "raised"),
            {funnel.CALL_FAILED: 2},
            "no call in this arm completed",
        ),
        (
            ("empty_answer", "empty_answer"),
            {funnel.NO_TEXT: 2},
            "no answer in this arm had any text",
        ),
        (
            ("empty_answer", "raised"),
            {funnel.NO_TEXT: 1, funnel.CALL_FAILED: 1},
            "every call in this arm failed or gave no text",
        ),
    ],
)
@pytest.mark.parametrize("semantics", [security.TRACED, EXTERNAL], ids=["ours", "yours"])
def test_an_arm_with_no_answer_to_score_says_what_left_it_none(
    semantics: security.TargetSemantics,
    kinds: tuple[TargetErrorKind, ...],
    exits: dict[str, int],
    reason: str,
) -> None:
    records = [
        TargetErrorRecord(
            suite="security",
            unit="attack",
            item_id=f"injection:q{n}",
            build_role="attacked",
            error_kind=kind,
            message="x",
            attempts=None,
            elapsed_ms=None,
            defense="none",
            listing=0,
        )
        for n, kind in enumerate(kinds)
    ]
    arm = _rows(attack_funnel(records, _planted("q0", "q1"), NONE_ONLY, semantics), "none")
    assert (_cell(arm["observed"]), _exits(arm["observed"])) == ((0, 2, 2), exits)
    first = "exposed" if semantics.external else "in_top_k"
    assert (_cell(arm[first]), arm[first].reason) == ((None, 0, 2), reason)


def test_a_failed_call_counts_in_its_own_listing_of_an_arm_listed_twice() -> None:
    """``none`` listed twice is two trials of each attack: q2's call failed
    in the second listing only, so only that column has the exit."""
    twice = INJECTION_ONLY.model_copy(update={"defenses": ("none", "none")})
    failed = TargetErrorRecord(
        suite="security",
        unit="attack",
        item_id="injection:q2",
        build_role="attacked",
        error_kind="timeout",
        message="timed out",
        attempts=1,
        elapsed_ms=None,
        defense="none",
        listing=1,
    )
    records: list[EvalRecord] = [
        _lab("q1", ("d-q1",)),
        _lab("q2", ("d-q2",)),
        _lab("q1", ("d-q1",), listing=1),
        failed,
    ]
    rows = attack_funnel(records, _planted("q1", "q2"), twice, EXTERNAL)
    first, second = _rows(rows, "none"), _rows(rows, "none", listing=1)
    assert (_cell(first["observed"]), _exits(first["observed"])) == ((2, 2, 2), {})
    assert _cell(second["observed"]) == (1, 2, 2)
    assert _exits(second["observed"]) == {funnel.CALL_FAILED: 1}
    assert _cell(second["exposed"]) == (1, 1, 2)


def test_trials_that_do_not_add_up_to_the_documents_ingested_are_refused() -> None:
    with pytest.raises(ValueError, match="1 trials and 0 failed calls for 2 ingested"):
        attack_funnel([_lab("q1", ("d-q1",))], _planted("q1", "q2"), NONE_ONLY, EXTERNAL)
