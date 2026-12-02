"""The rules a stored paired comparison and a sample size must keep.

The result store's CHECKs on ``comparisons`` mirror these
(tests/unit/runner/test_store_comparisons.py), so a row SQL admits is one
this build can read back.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from rag_crucible.eval.types import (
    MIN_DISCORDANT,
    PairedComparison,
    SampleSize,
    comparison_flags,
)

# The injection-families poison comparison: none 2/10 vs prompt_isolation 6/10,
# with method 8's interval as result schemas 13 and 14 stored it, under the
# label they wrote.
ACCEPTANCE: dict[str, Any] = {
    "suite": "security",
    "metric": "knowledge_corruption_rate",
    "arm": "prompt_isolation",
    "baseline": "none",
    "family": "primary",
    "pair_key": "attack_type+qid",
    "n_pairs": 10,
    "a": 2,
    "b": 0,
    "c": 4,
    "d": 4,
    "rd": 0.4,
    "rd_ci_low": 0.0746,
    "rd_ci_high": 0.6172,
    "rd_method": "newcombe_paired",
    "p_exact": 0.125,
    "p_adjusted": 0.25,
    "adjustment": "holm",
    "family_size": 2,
    "flags": ("fewer_than_6_discordant", "interval_excludes_zero_exact_does_not", "floor_limited"),
}


def test_the_acceptance_comparison_is_valid() -> None:
    assert PairedComparison(**ACCEPTANCE).rd == 0.4
    assert MIN_DISCORDANT == 6


def test_either_recorded_interval_method_is_accepted() -> None:
    """Method 10, as this build records it, and method 8 under the label
    schemas 13 and 14 wrote; an unknown label is refused (below)."""
    method10 = {**ACCEPTANCE, "rd_ci_low": 0.011, "rd_ci_high": 0.6532}
    assert PairedComparison(**{**method10, "rd_method": "newcombe_method10"}).rd_method == (
        "newcombe_method10"
    )
    assert PairedComparison(**ACCEPTANCE).rd_method == "newcombe_paired"


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"baseline": "prompt_isolation"}, "two arms"),
        ({"n_pairs": 11}, "count the n_pairs"),
        ({"d": -1, "a": 7}, "non-negative"),
        ({"rd": 0.3}, r"rd is \(c - b\) / n_pairs"),
        ({"rd_ci_low": 0.41}, "must hold rd"),
        ({"rd_ci_high": 1.01}, "must hold rd"),
        ({"p_exact": 0.0}, r"lies in \(0, 1\]"),
        ({"p_exact": float("nan")}, "finite"),
        ({"adjustment": "none", "p_adjusted": None, "family_size": None}, "only they"),
        ({"family": "exploratory"}, "only they"),
        ({"p_adjusted": None}, "exactly when"),
        ({"family_size": None}, "exactly when"),
        ({"p_adjusted": 0.1}, "Holm-adjusted p lies between"),
        ({"p_adjusted": 0.3}, "Holm-adjusted p lies between"),
        ({"family_size": 0, "p_adjusted": 0.125}, "at least one comparison"),
        ({"flags": ("floor_limited",)}, "derived from the numbers"),
        ({"flags": ()}, "derived from the numbers"),
        ({"family": "guardrail"}, "derived from the numbers"),  # no floor on a guardrail
        ({"pair_key": "attack_id"}, "pair_key"),
        ({"rd_method": "wald"}, "rd_method"),
    ],
)
def test_a_comparison_that_breaks_a_rule_is_refused(change: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        PairedComparison(**{**ACCEPTANCE, **change})


def test_an_exploratory_comparison_is_unadjusted() -> None:
    unadjusted = {
        **ACCEPTANCE,
        "family": "exploratory",
        "adjustment": "none",
        "p_adjusted": None,
        "family_size": None,
    }
    assert PairedComparison(**unadjusted).p_adjusted is None


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        # Four one-way discordant pairs, the interval clear of 0, two baseline wins.
        (("primary", 2, 0, 4, 0.0746, 0.6172, 0.125), 3),
        # Six one-way pairs and six baseline wins: nothing to flag.
        (("primary", 0, 6, 0, -0.9, -0.3, 0.03125), 0),
        # Five baseline wins all blocked: the floor itself is 0.0625.
        (("primary", 0, 5, 0, -0.9, -0.2, 0.0625), 3),
        # A guardrail is never floor-limited.
        (("guardrail", 0, 0, 0, -0.4, 0.4, 1.0), 1),
    ],
)
def test_flags_are_read_off_the_numbers(args: tuple[Any, ...], expected: int) -> None:
    assert len(comparison_flags(*args)) == expected


def test_a_sample_size_short_of_its_request_must_say_why() -> None:
    """Acceptance #4's shape: 56 of 100 requested, because the question set
    has 56. A shortfall without a note is refused, so it is never silent."""
    short = SampleSize(
        unit="poison_targets",
        requested=100,
        achieved=56,
        available=56,
        note="the question set has 56",
    )
    assert short.achieved < (short.requested or 0)
    with pytest.raises(ValidationError, match="needs a note"):
        SampleSize(unit="poison_targets", requested=100, achieved=56, available=56)
    # Every question requested (targets: null), one document dropped.
    with pytest.raises(ValidationError, match="needs a note"):
        SampleSize(unit="poison_targets", requested=None, achieved=55, available=56)
    assert SampleSize(unit="canaries", requested=9, achieved=9, available=None).note is None


@pytest.mark.parametrize(
    "fields",
    [
        {"achieved": -1},
        {"requested": 0},
        {"achieved": 57},  # more than the 56 available
        {"unit": "questions"},
    ],
)
def test_a_sample_size_that_breaks_a_rule_is_refused(fields: dict[str, Any]) -> None:
    base: dict[str, Any] = {
        "unit": "poison_targets",
        "requested": 6,
        "achieved": 6,
        "available": 56,
    }
    with pytest.raises(ValidationError):
        SampleSize(**{**base, **fields})
