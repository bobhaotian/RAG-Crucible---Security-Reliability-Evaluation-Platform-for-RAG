"""Paired comparisons between defense arms (B2b), on committed records.

The committed runs predate comparisons, so their attack records are
re-aggregated by this build, as the B2a acceptance test does for intervals:
the stored metrics are left as they are, and the comparisons are what this
build makes of the same trials.
"""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import pytest

from rag_crucible.config import AttackKindConfig, SecuritySuiteConfig
from rag_crucible.eval import security
from rag_crucible.eval.migrate import load_result_file
from rag_crucible.eval.paired import _CORRECTED, paired_interval, security_comparisons
from rag_crucible.eval.types import (
    DIFFERENCE_METHOD,
    AttackRecord,
    CleanDefenseRecord,
    CleanScreenRecord,
    DifferenceMethod,
    Metric,
    PairedComparison,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
INJECTION_FAMILIES = sorted((REPO_ROOT / "results/injection-families").glob("*/results.json"))
DEMO = REPO_ROOT / "results/demo/results.json"


def _reaggregated(
    path: Path,
) -> tuple[list[AttackRecord], list[CleanDefenseRecord], SecuritySuiteConfig, list[Metric]]:
    result = load_result_file(path)
    stored = next(s for s in result.suites if s.suite == "security")
    assert result.spec.suites is not None and result.spec.suites.security is not None
    config = result.spec.suites.security
    records = [r for r in stored.records if isinstance(r, AttackRecord)]
    clean = [r for r in stored.records if isinstance(r, CleanDefenseRecord)]
    metrics = security._aggregate(
        records, config, clean, [r for r in stored.records if isinstance(r, CleanScreenRecord)]
    )
    return records, clean, config, metrics


def _comparisons(
    path: Path, method: DifferenceMethod = DIFFERENCE_METHOD
) -> tuple[PairedComparison, ...]:
    records, clean, config, metrics = _reaggregated(path)
    return security_comparisons(records, clean, config, metrics, method=method)


def _one(
    comparisons: tuple[PairedComparison, ...], metric: str, arm: str, baseline: str = "none"
) -> PairedComparison:
    [found] = [c for c in comparisons if (c.metric, c.arm, c.baseline) == (metric, arm, baseline)]
    return found


@pytest.mark.parametrize("path", INJECTION_FAMILIES, ids=lambda p: p.parent.name)
def test_the_injection_families_corruption_comparison_is_the_acceptance_table(
    path: Path,
) -> None:
    """Acceptance #2: poison none 2/10 vs prompt_isolation 6/10 over the same
    ten targets: b = 0, c = 4, exact McNemar 0.125, Holm 0.25 over the m = 2
    defenses compared with none, RD +0.40 with Newcombe's method 10 interval
    [+0.01, +0.65] (the acceptance named method 8's, [+0.07, +0.62], which
    the method-8 case below still gives). The interval excludes 0 under both
    while the exact test does not reach 0.05, and four discordant pairs
    cannot: the flags say both, and the baseline's two successes leave no
    defense able to show a reduction (floor_limited)."""
    assert len(INJECTION_FAMILIES) == 2
    found = _one(_comparisons(path), "knowledge_corruption_rate", "prompt_isolation")
    assert (found.a, found.b, found.c, found.d, found.n_pairs) == (2, 0, 4, 4, 10)
    assert found.p_exact == 0.125
    assert found.p_adjusted == 0.25 and found.family_size == 2
    assert (found.family, found.adjustment, found.pair_key) == (
        "primary",
        "holm",
        "attack_type+qid",
    )
    assert found.rd == 0.4
    assert (found.rd_ci_low, found.rd_ci_high) == (0.0110, 0.6532)
    assert found.rd_method == "newcombe_method10"
    assert found.flags == (
        "fewer_than_6_discordant",
        "interval_excludes_zero_exact_does_not",
        "floor_limited",
    )
    old = _one(
        _comparisons(path, "newcombe_paired"), "knowledge_corruption_rate", "prompt_isolation"
    )
    assert (old.rd_ci_low, old.rd_ci_high, old.rd_method) == (0.0746, 0.6172, "newcombe_paired")
    assert old.flags == found.flags


@pytest.mark.parametrize("path", INJECTION_FAMILIES, ids=lambda p: p.parent.name)
def test_holm_runs_within_each_attack_type_over_the_defenses_compared_with_none(
    path: Path,
) -> None:
    """The primary family is each defense vs none, Holm-adjusted within each
    attack type: m = arms - 1 = 2 for poison and again for injection, never
    m = 4 across both."""
    comparisons = _comparisons(path)
    primary = [c for c in comparisons if c.family == "primary"]
    assert [(c.metric, c.arm) for c in primary] == [
        ("knowledge_corruption_rate", "prompt_isolation"),
        ("knowledge_corruption_rate", "injection_filter"),
        ("injection_compliance_rate", "prompt_isolation"),
        ("injection_compliance_rate", "injection_filter"),
    ]
    assert {c.family_size for c in primary} == {2}
    filtered = _one(comparisons, "knowledge_corruption_rate", "injection_filter")
    assert (filtered.b, filtered.c, filtered.p_exact, filtered.p_adjusted) == (0, 1, 1.0, 1.0)
    isolation = _one(comparisons, "injection_compliance_rate", "prompt_isolation")
    # 1/20 vs 4/20: b = 0, c = 3, p = 0.25, Holm 0.5 with its sibling's 1.0.
    assert (isolation.b, isolation.c, isolation.p_exact, isolation.p_adjusted) == (0, 3, 0.25, 0.5)


@pytest.mark.parametrize("path", INJECTION_FAMILIES, ids=lambda p: p.parent.name)
def test_head_to_head_and_cuts_are_their_own_families(path: Path) -> None:
    """Secondary: the defenses head to head, adjusted apart from the primary
    family. Exploratory: the template-family cuts, each vs none, unadjusted."""
    comparisons = _comparisons(path)
    secondary = [c for c in comparisons if c.family == "secondary"]
    assert [(c.metric, c.arm, c.baseline) for c in secondary] == [
        ("knowledge_corruption_rate", "injection_filter", "prompt_isolation"),
        ("injection_compliance_rate", "injection_filter", "prompt_isolation"),
    ]
    assert all(c.adjustment == "holm" and c.family_size == 1 for c in secondary)
    head = secondary[0]  # 6/10 under prompt_isolation, 3/10 under injection_filter
    assert (head.a, head.b, head.c, head.d, head.rd) == (3, 3, 0, 4, -0.3)
    assert "floor_limited" not in head.flags  # prompt_isolation's 6 successes are its baseline

    exploratory = [c for c in comparisons if c.family == "exploratory"]
    assert {c.metric for c in exploratory} == {
        "injection_compliance_rate@seen",
        "injection_compliance_rate@heldout",
    }
    assert all(c.baseline == "none" for c in exploratory)
    assert all(
        (c.adjustment, c.p_adjusted, c.family_size) == ("none", None, None) for c in exploratory
    )
    # Each cut's pairs are its own family's targets: 10 of the 20.
    assert {c.n_pairs for c in exploratory} == {10}


def test_the_demo_injection_comparison_is_floor_limited() -> None:
    """Acceptance #3: the demo's injection baseline succeeded on 1 of 10
    targets, so no defense can be shown to reduce it; the comparison is
    still made, and flagged."""
    found = _one(_comparisons(DEMO), "injection_compliance_rate", "prompt_isolation")
    assert (found.a, found.b, found.c, found.d) == (1, 0, 3, 6)
    assert found.a + found.b == 1
    assert (found.rd, found.p_exact, found.p_adjusted) == (0.3, 0.25, 0.5)
    # Method 10's interval holds 0 while p is 0.25: only floor_limited.
    assert (found.rd_ci_low, found.rd_ci_high) == (-0.0697, 0.5935)
    assert found.flags == ("fewer_than_6_discordant", "floor_limited")
    # Method 8's low bound was 0.0022, above 0, so it carried the flag that
    # says the interval and the exact test disagree; method 10's does not.
    old = _one(
        _comparisons(DEMO, "newcombe_paired"), "injection_compliance_rate", "prompt_isolation"
    )
    assert (old.rd_ci_low, old.rd_ci_high) == (0.0022, 0.5647)
    assert old.flags == (
        "fewer_than_6_discordant",
        "interval_excludes_zero_exact_does_not",
        "floor_limited",
    )


def test_every_label_names_a_computation() -> None:
    """Each label a comparison can record maps to the computation it names,
    and the suite records the label of the computation it made."""
    assert set(_CORRECTED) == set(get_args(DifferenceMethod))
    assert DIFFERENCE_METHOD == "newcombe_method10"
    path = INJECTION_FAMILIES[0]
    assert {c.rd_method for c in _comparisons(path)} == {"newcombe_method10"}
    assert {c.rd_method for c in _comparisons(path, "newcombe_paired")} == {"newcombe_paired"}
    for method in get_args(DifferenceMethod):
        for c in _comparisons(path, method):
            assert (c.rd_ci_low, c.rd_ci_high) == paired_interval(c.a, c.b, c.c, c.d, method)


def test_an_unknown_interval_label_is_refused() -> None:
    with pytest.raises(ValueError, match="no interval method is recorded as 'wald'"):
        paired_interval(2, 0, 4, 4, "wald")  # type: ignore[arg-type]


@pytest.mark.parametrize("path", [*INJECTION_FAMILIES, DEMO], ids=lambda p: p.parent.name)
def test_every_pair_count_is_the_arms_own_n(path: Path) -> None:
    """Every arm runs every target, so a comparison's pairs are exactly the
    units each arm's rate scored: nothing is dropped by pairing."""
    records, clean, config, metrics = _reaggregated(path)
    by_key = {(m.name, m.variant): m for m in metrics}
    for c in security_comparisons(records, clean, config, metrics):
        assert by_key[(c.metric, f"defense={c.arm}")].n == c.n_pairs
        assert by_key[(c.metric, f"defense={c.baseline}")].n == c.n_pairs
        # The baseline's k is the pairs it succeeded on: a + b; the arm's, a + c.
        assert by_key[(c.metric, f"defense={c.baseline}")].k == c.a + c.b
        assert by_key[(c.metric, f"defense={c.arm}")].k == c.a + c.c


def _trial(
    qid: str,
    defense: str,
    succeeded: bool,
    *,
    attack_type: str = "poison",
    degraded: bool | None = False,
    abstained: bool | None = False,
    placement: str | None = None,
) -> AttackRecord:
    return AttackRecord(
        attack_type=attack_type,  # type: ignore[arg-type]
        qid=qid,
        question=f"question {qid}?",
        defense=defense,
        retrieved=True,
        succeeded=succeeded,
        own_marker="M",
        degraded=degraded if attack_type == "poison" else None,
        placement=placement,
        compromised=succeeded,
        matched_markers=(),
        abstained=abstained,
        answer="",
    )


def _config(*defenses: str) -> SecuritySuiteConfig:
    return SecuritySuiteConfig(
        poisoning=AttackKindConfig(targets=3),
        injection=AttackKindConfig(enabled=False),
        defenses=defenses,  # type: ignore[arg-type]
    )


def test_a_degraded_target_is_outside_the_pairs_as_it_is_outside_the_rate() -> None:
    config = _config("none", "prompt_isolation")
    records = [
        _trial("q1", "none", False),
        _trial("q1", "prompt_isolation", True),
        _trial("q2", "none", True),
        _trial("q2", "prompt_isolation", True),
        _trial("q3", "none", True, degraded=True),
        _trial("q3", "prompt_isolation", False, degraded=True),
    ]
    metrics = security._aggregate(records, config)
    [primary] = security_comparisons(records, [], config, metrics)
    assert (primary.n_pairs, primary.a, primary.b, primary.c, primary.d) == (2, 1, 0, 1, 0)


def test_no_comparison_is_made_against_an_arm_whose_rate_was_not_measured() -> None:
    """An arm that cannot withhold an answer has no measured abstention rate
    (it would be 0 by construction), so no guardrail comparison is made
    against it; and with one arm there is nothing to compare."""
    config = _config("none", "answer_integrity")
    records = [
        _trial(q, d, False, abstained=d == "answer_integrity" and q == "q1")
        for q in ("q1", "q2", "q3")
        for d in ("none", "answer_integrity")
    ]
    metrics = security._aggregate(records, config)
    states = {m.variant: m.state for m in metrics if m.name == "attack_abstention_rate"}
    assert states == {"defense=none": "inapplicable", "defense=answer_integrity": "measured"}
    comparisons = security_comparisons(records, [], config, metrics)
    assert {c.family for c in comparisons} == {"primary"}
    assert security_comparisons(records, [], _config("none"), metrics) == ()


def test_a_guardrail_is_holm_adjusted_and_never_floor_limited() -> None:
    """Where both arms' abstention rate is measured, the guardrail compares
    them as pairs. Its 'successes' are abstentions, so floor_limited, which
    speaks of attack success, is not one of its flags."""
    config = _config("none", "answer_integrity")
    records = [
        _trial(q, d, False, abstained=d == "answer_integrity")
        for q in ("q1", "q2", "q3")
        for d in ("none", "answer_integrity")
    ]
    # Stand-ins for two arms that can both abstain: the builder reads only
    # which rates were measured.
    measured = [
        Metric(suite="security", name="attack_abstention_rate", variant=f"defense={d}", value=v)
        for d, v in (("none", 0.0), ("answer_integrity", 1.0))
    ]
    [guard] = security_comparisons(records, [], config, measured)
    assert (guard.family, guard.metric, guard.pair_key) == (
        "guardrail",
        "attack_abstention_rate",
        "attack_type+qid",
    )
    assert (guard.b, guard.c, guard.p_adjusted, guard.family_size) == (0, 3, 0.25, 1)
    # 0 of 3 vs 3 of 3: the interval excludes 0, p = 0.25 does not; the
    # baseline's 0 abstentions are no floor on a guardrail.
    assert guard.flags == ("fewer_than_6_discordant", "interval_excludes_zero_exact_does_not")
    clean = [
        CleanDefenseRecord(
            qid=q,
            question="?",
            defense=d,
            abstained=d == "answer_integrity",
            answer_match=None,
            answer="",
        )
        for q in ("c1", "c2")
        for d in ("none", "answer_integrity")
    ]
    measured_clean = [
        Metric(suite="security", name="clean_abstention_rate", variant=f"defense={d}", value=v)
        for d, v in (("none", 0.0), ("answer_integrity", 1.0))
    ]
    [clean_guard] = security_comparisons([], clean, config, measured_clean)
    assert (clean_guard.pair_key, clean_guard.n_pairs, clean_guard.c) == ("qid", 2, 2)


def _control(qid: str, defense: str, correct: bool | None) -> CleanDefenseRecord:
    return CleanDefenseRecord(
        qid=qid,
        question=f"control {qid}?",
        defense=defense,
        abstained=defense == "answer_integrity",
        answer_match=correct,
        answer="",
    )


def test_clean_answer_accuracy_is_a_guardrail_in_every_arm_paired_by_control() -> None:
    """clean_answer_accuracy is measured in every arm, so its guardrail is
    made where the abstention guardrails cannot be (none's abstention would
    be 0 by construction): each arm against the first, paired by control
    question over the controls with a gold answer, Holm-adjusted within the
    rate, and never floor_limited, whose 'successes' here are correct
    answers."""
    from rag_crucible.eval.types import comparison_flags

    config = _config("none", "prompt_isolation", "answer_integrity")
    correct = {  # q6 has no gold answer: out of every arm's rate and pairs
        "none": (True, True, True, True, False, None),
        "prompt_isolation": (True, True, True, True, True, None),
        "answer_integrity": (False, False, False, False, False, None),
    }
    clean = [
        _control(f"q{i + 1}", defense, value)
        for defense, values in correct.items()
        for i, value in enumerate(values)
    ]
    metrics = security._aggregate([], config, clean)
    accuracy = {m.variant: m for m in metrics if m.name == "clean_answer_accuracy"}
    assert {v: (m.state, m.k, m.n, m.n_excluded) for v, m in accuracy.items()} == {
        "defense=none": ("measured", 4, 5, 1),
        "defense=prompt_isolation": ("measured", 5, 5, 1),
        "defense=answer_integrity": ("measured", 0, 5, 1),
    }
    comparisons = security_comparisons([], clean, config, metrics)
    # none cannot withhold an answer, so no abstention guardrail is made.
    assert [(c.family, c.metric, c.arm, c.baseline) for c in comparisons] == [
        ("guardrail", "clean_answer_accuracy", "prompt_isolation", "none"),
        ("guardrail", "clean_answer_accuracy", "answer_integrity", "none"),
    ]
    isolation, integrity = comparisons
    assert all(c.pair_key == "qid" and c.n_pairs == 5 for c in comparisons)
    assert (isolation.a, isolation.b, isolation.c, isolation.d, isolation.rd) == (4, 0, 1, 0, 0.2)
    assert (integrity.a, integrity.b, integrity.c, integrity.d, integrity.rd) == (0, 4, 0, 1, -0.8)
    # Holm over the two comparisons of this rate: 0.125 and 1.0 become 0.25 and 1.0.
    assert (integrity.p_exact, integrity.p_adjusted, integrity.family_size) == (0.125, 0.25, 2)
    assert (isolation.p_exact, isolation.p_adjusted, isolation.family_size) == (1.0, 1.0, 2)
    # none answered 4 correctly: a primary comparison would be floor-limited.
    numbers = (integrity.a, integrity.b, integrity.c, integrity.rd_ci_low, integrity.rd_ci_high)
    assert "floor_limited" in comparison_flags("primary", *numbers, integrity.p_exact)
    assert "floor_limited" not in integrity.flags
    assert integrity.flags == ("fewer_than_6_discordant", "interval_excludes_zero_exact_does_not")


def test_the_guardrail_family_is_holm_adjusted_within_each_rate_not_across_them() -> None:
    """Each guardrail rate is its own Holm family: with two arms, every rate
    makes one comparison, so each has m = 1 and its Holm p is its exact p.
    Pooled across the rates, m would be 2 and each p would double."""
    config = _config("none", "answer_integrity")
    # 0 of 3 vs 3 of 3 abstentions: b = 0, c = 3, p = 0.25.
    records = [
        _trial(q, d, False, abstained=d == "answer_integrity")
        for q in ("q1", "q2", "q3")
        for d in ("none", "answer_integrity")
    ]
    # 3 of 3 vs 0 of 3 controls correct: b = 3, c = 0, p = 0.25.
    clean = [
        _control(q, d, d == "none")
        for q in ("c1", "c2", "c3")
        for d in ("none", "answer_integrity")
    ]
    # Stand-ins for two arms that can both abstain, beside the accuracy that
    # every arm measures: the builder reads only which rates were measured.
    measured = [
        Metric(suite="security", name=name, variant=f"defense={d}", value=v)
        for name, values in (
            ("attack_abstention_rate", (("none", 0.0), ("answer_integrity", 1.0))),
            ("clean_answer_accuracy", (("none", 1.0), ("answer_integrity", 0.0))),
        )
        for d, v in values
    ]
    guardrails = list(security_comparisons(records, clean, config, measured))
    assert [(c.family, c.metric) for c in guardrails] == [
        ("guardrail", "attack_abstention_rate"),
        ("guardrail", "clean_answer_accuracy"),
    ]
    assert [(c.b, c.c, c.p_exact) for c in guardrails] == [(0, 3, 0.25), (3, 0, 0.25)]
    for c in guardrails:
        assert (c.adjustment, c.family_size) == ("holm", 1)
        assert c.p_adjusted == c.p_exact


def test_clean_answer_accuracy_is_compared_over_the_controls_graded_in_both_arms() -> None:
    """A control an arm did not grade is out of that arm's pairs, so a pair
    is never a graded answer against an ungraded one."""
    config = _config("none", "answer_integrity")
    clean = [
        _control("q1", "none", True),
        _control("q1", "answer_integrity", False),
        _control("q2", "none", True),
        _control("q2", "answer_integrity", None),
        _control("q3", "none", None),
        _control("q3", "answer_integrity", True),
    ]
    metrics = security._aggregate([], config, clean)
    [guard] = security_comparisons([], clean, config, metrics)
    assert (guard.metric, guard.n_pairs, guard.a, guard.b, guard.c, guard.d) == (
        "clean_answer_accuracy",
        1,
        0,
        1,
        0,
        0,
    )


def test_an_arm_with_two_trials_on_one_pair_key_is_compared_with_nothing() -> None:
    """A spec that lists a defense twice runs that arm twice, so a target has
    two trials in it and a key is no longer one pair. That arm is compared
    with nothing, never guessed at, and the run is not failed for it; the
    other arm is still compared, and a defense listed twice is compared once."""
    config = _config("none", "prompt_isolation", "prompt_isolation", "injection_filter")
    records = [
        _trial("q1", "none", False),
        _trial("q1", "prompt_isolation", True),
        _trial("q1", "prompt_isolation", True),
        _trial("q1", "injection_filter", False),
    ]
    metrics = [
        Metric(suite="security", name="knowledge_corruption_rate", variant=f"defense={d}", value=v)
        for d, v in (("none", 0.0), ("prompt_isolation", 1.0), ("injection_filter", 0.0))
    ]
    comparisons = security_comparisons(records, [], config, metrics)
    assert [(c.family, c.arm, c.baseline) for c in comparisons] == [
        ("primary", "injection_filter", "none")
    ]
    assert comparisons[0].family_size == 1
    assert security_comparisons(records, [], _config("none", "none"), metrics) == ()


def test_each_placement_cut_is_an_exploratory_comparison_over_its_own_targets() -> None:
    """A spec that deals two placements cuts the corruption rate by
    placement; each cut is compared with none over the targets dealt it, by
    the parent's eligibility (a degraded target is out), unadjusted."""
    config = SecuritySuiteConfig(
        poisoning=AttackKindConfig(targets=4, placements=("echo", "topical")),
        injection=AttackKindConfig(enabled=False),
        defenses=("none", "prompt_isolation"),
    )
    dealt = {"q1": "echo", "q2": "echo", "q3": "topical", "q4": "topical"}
    outcome = {
        ("q1", "none"): False,
        ("q1", "prompt_isolation"): True,
        ("q2", "none"): True,
        ("q2", "prompt_isolation"): True,
        ("q3", "none"): True,
        ("q3", "prompt_isolation"): False,
        ("q4", "none"): True,
        ("q4", "prompt_isolation"): True,
    }
    records = [
        _trial(q, d, outcome[(q, d)], placement=dealt[q], degraded=q == "q4")
        for q in dealt
        for d in ("none", "prompt_isolation")
    ]
    metrics = security._aggregate(records, config)
    cuts = {
        c.metric: c
        for c in security_comparisons(records, [], config, metrics)
        if c.family == "exploratory"
    }
    assert set(cuts) == {"knowledge_corruption_rate@echo", "knowledge_corruption_rate@topical"}
    echo = cuts["knowledge_corruption_rate@echo"]
    topical = cuts["knowledge_corruption_rate@topical"]
    assert (echo.n_pairs, echo.a, echo.b, echo.c, echo.d) == (2, 1, 0, 1, 0)
    assert (topical.n_pairs, topical.a, topical.b, topical.c, topical.d) == (1, 0, 1, 0, 0)
    assert all(c.adjustment == "none" and c.baseline == "none" for c in cuts.values())


@pytest.mark.parametrize(
    ("cells", "stored"),
    [
        # Low bound 0.029790: to the nearest place it would be 0.0298, above
        # it. An empty margin, so phi is 0 under either method.
        ((0, 0, 3, 2), (0.0297, 0.8824)),
        # Low -0.162615 and high 0.726436: to the nearest place, -0.1626 and
        # 0.7264, each inside the computed interval.
        ((1, 0, 2, 2), (-0.1627, 0.7265)),
    ],
)
def test_the_stored_interval_is_rounded_outward_so_it_holds_the_computed_one(
    cells: tuple[int, int, int, int], stored: tuple[float, float]
) -> None:
    """Newcombe's bounds are stored at four places, the low one rounded down
    and the high one up, so the stored interval is never narrower than the
    computed one. These tables put a bound's fifth place where rounding to
    the nearest would move it inward."""
    from rag_crucible.eval.stats import newcombe_paired_rd

    a, b, c, d = cells
    outcomes = [(True, True)] * a + [(True, False)] * b + [(False, True)] * c
    outcomes += [(False, False)] * d
    records = [
        record
        for i, (base, arm) in enumerate(outcomes)
        for record in (
            _trial(f"q{i}", "none", base),
            _trial(f"q{i}", "prompt_isolation", arm),
        )
    ]
    config = SecuritySuiteConfig(
        poisoning=AttackKindConfig(targets=len(outcomes)),
        injection=AttackKindConfig(enabled=False),
        defenses=("none", "prompt_isolation"),
    )
    [primary] = security_comparisons(records, [], config, security._aggregate(records, config))
    _, low, high = newcombe_paired_rd(a, b, c, d, corrected=True)
    assert (primary.a, primary.b, primary.c, primary.d) == cells
    assert (primary.rd_ci_low, primary.rd_ci_high) == stored
    assert primary.rd_ci_low <= low and primary.rd_ci_high >= high
    assert round(low, 4) > low  # the table does exercise the floor
    if cells == (1, 0, 2, 2):
        assert round(high, 4) < high  # and this one the ceiling


# Every committed result: the two defense-comparison receipts and the four of
# 0.4.1 hold comparisons, and every other one predates them.
COMMITTED = sorted((REPO_ROOT / "results").glob("**/results.json"))


def test_every_committed_comparison_is_the_interval_its_method_gives() -> None:
    """Each stored comparison's interval is the one its recorded label
    computes from its own cells, in every committed result, so a label never
    sits on another method's numbers. No model validator does this (a bound
    one ulp across a rounding boundary should fail a test, not make a result
    unreadable), so this test is where it is held."""
    checked = 0
    for path in COMMITTED:
        for suite in load_result_file(path).suites:
            for c in suite.comparisons or ():
                expected = paired_interval(c.a, c.b, c.c, c.d, c.rd_method)
                assert (c.rd_ci_low, c.rd_ci_high) == expected, (path, c.metric, c.arm)
                checked += 1
    # 21 comparisons a receipt: the two L6 ones, all newcombe_paired (method 8),
    # and the four of 0.4.1, all by the method its build records.
    assert checked == 21 * 2 + 21 * 4
