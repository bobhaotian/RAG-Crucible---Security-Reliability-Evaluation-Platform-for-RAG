"""Paired comparisons between the security suite's defense arms (B2b).

Every defense arm answers the same targeted questions against one attacked
index: the defenses act at query time, so the attack documents, the index and
the targets are identical in every arm, and a target's outcome under one arm
and its outcome under another are a pair by construction. A comparison of two
arms is therefore paired, and Fisher's exact test, which discards the pairing,
is the wrong test for it.

A pair is keyed on the trial's attack type and target question
(``pair_key`` "attack_type+qid"), or on the clean control's question ("qid").
Each target holds one trial per arm today (one placement per target), so a key
is one pair. B1's provenance will key them on the attack's own id instead.

For two arms, ``baseline`` and ``arm``, over the pairs both scored: ``a``
succeeded in both, ``b`` in the baseline only, ``c`` in the arm only, ``d`` in
neither. The effect is the risk difference ``(c - b) / n``, the arm minus the
baseline, with Newcombe's (1998) paired interval: Wilson limits with his
correction to phi, method 10, recorded as ``rd_method`` ``newcombe_method10``;
the test is the two-sided exact McNemar test on ``b`` and ``c``. Result
schemas 13 and 14 recorded ``newcombe_paired``, method 8 (phi uncorrected);
``paired_interval`` computes either by its label, so a receipt written then is
re-made by the method it records. When every discordant pair points one way,
exact McNemar gives ``2 * 0.5**(b + c)``, so fewer than 6 discordant pairs can
never reach p <= 0.05, and a baseline that succeeded on fewer than 6 targets
leaves no defense able to show a reduction (B3's ``floor_limited``).

The analysis is prespecified, so a reader can count the tests that were run:

- **primary**: ``knowledge_corruption_rate`` and ``injection_compliance_rate``,
  each defense against the first configured arm (``none`` by default),
  Holm-adjusted within each attack type (m = arms - 1);
- **secondary**: the other defenses head to head, each later arm against each
  earlier one, Holm-adjusted within each attack type, apart from the primary
  family;
- **exploratory**: those two rates cut by template family (``@seen``,
  ``@heldout``) and by placement (``@echo`` ...), each defense against the
  first arm, unadjusted, and labelled so;
- **guardrail**: ``attack_abstention_rate``, ``clean_abstention_rate`` and
  ``clean_answer_accuracy``, each defense against the first arm, Holm-adjusted
  within each rate. Clean answer accuracy is paired by control question over
  the controls with a gold answer, which are the same questions in every arm.

A comparison is made only where both arms' rate was measured, over the pairs
both arms scored by that rate's own eligibility (a degraded poison payload is
out of both arms, a trial an older version did not scan is out of the
abstention pairs, a control with no gold answer is out of the accuracy
pairs). An arm whose rate was not measured is never compared, so a rate that
would be 0 by construction is never a side of a difference: an arm that cannot
withhold an answer has no measured abstention rate, so no abstention
comparison is made against it, and with ``answer_integrity`` the only arm that
can, none is made by any configuration this build ships. Clean answer
accuracy is measured in every arm, so its guardrail is the one a configuration
with ``answer_integrity`` makes: an arm that lowers attack success by
withholding answers shows the clean answers it lost beside it. Holm's m is the
number of comparisons its family actually made.

Limits: the interval and the test describe this run's own targets, not a
population they were drawn from. Exact McNemar is conservative at these
counts, and Newcombe's interval is approximate, so the two can disagree; the
``interval_excludes_zero_exact_does_not`` flag says when. Method 10 is
conservative on average (in Newcombe's evaluation its mean coverage of a
nominal 95% interval was 0.967 at n 10 to 100), so it excludes 0 less often
than method 8 did. Nothing here says which defense to use.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from decimal import ROUND_CEILING, ROUND_FLOOR
from typing import Final, get_args

from rag_crucible.attacks.injection import AttackFamily
from rag_crucible.attacks.placements import PLACEMENTS
from rag_crucible.config import SecuritySuiteConfig
from rag_crucible.eval.capability import observed
from rag_crucible.eval.measure import round_outward
from rag_crucible.eval.stats import exact_mcnemar, holm, newcombe_paired_rd
from rag_crucible.eval.types import (
    DIFFERENCE_METHOD,
    AttackRecord,
    CleanDefenseRecord,
    ComparisonFamily,
    DifferenceMethod,
    Metric,
    PairedComparison,
    PairKey,
    comparison_flags,
)

SUITE = "security"

# The attack-success rate each attack type's comparisons are made on.
SUCCESS_RATES: tuple[tuple[str, str], ...] = (
    ("poison", "knowledge_corruption_rate"),
    ("injection", "injection_compliance_rate"),
)

# One arm's outcomes, keyed by the pair they belong to.
Outcomes = dict[tuple[str, ...], bool]

# What each recorded label computes (stats.newcombe_paired_rd's corrected).
_CORRECTED: Final[Mapping[DifferenceMethod, bool]] = {
    "newcombe_paired": False,  # method 8, as result schemas 13 and 14 computed it
    "newcombe_method10": True,  # method 10
}


def paired_interval(
    a: int, b: int, c: int, d: int, method: DifferenceMethod
) -> tuple[float, float]:
    """The interval a comparison stores for these cells under ``method``:
    Newcombe's bounds rounded outward to four places, kept holding the
    rounded rd. ValueError for a label this build does not know."""
    if method not in _CORRECTED:
        raise ValueError(f"no interval method is recorded as {method!r}")
    _, low, high = newcombe_paired_rd(a, b, c, d, corrected=_CORRECTED[method])
    # From the counts, not newcombe's p2 - p1, whose float subtraction can
    # land a tie at the fifth place on the other side.
    rd = round((c - b) / (a + b + c + d), 4)
    # Rounded outward, as a metric's interval is, so the stored interval
    # holds the computed one; the min and max keep it holding the rounded rd.
    ci_low = max(-1.0, min(round_outward(low, ROUND_FLOOR), rd))
    ci_high = min(1.0, max(round_outward(high, ROUND_CEILING), rd))
    return ci_low, ci_high


def _outcomes(units: Iterable[tuple[tuple[str, ...], bool]]) -> Outcomes | None:
    """One arm's outcomes by pair key, or None when two units share a key.
    One unit per target per arm is what makes a key a pair; two (a spec that
    lists a defense twice runs its arm twice) would make the pair ambiguous,
    so that arm is compared with nothing rather than guessed at."""
    out: Outcomes = {}
    for key, value in units:
        if key in out:
            return None
        out[key] = value
    return out


def repeated_defenses(defenses: Sequence[str]) -> tuple[tuple[str, int], ...]:
    """Each defense the spec lists more than once, with how many times, in
    the order first listed. Each listing runs the arm again, so each of its
    targets holds that many trials and its pairs are ambiguous: ``_outcomes``
    refuses them, and the arm is compared with nothing. The report names
    these as the reason, so it never blames an unmeasured rate."""
    return tuple((d, times) for d, times in Counter(defenses).items() if times > 1)


def _attack_outcomes(
    records: Sequence[AttackRecord], keep: Callable[[AttackRecord], bool]
) -> Callable[[str], Outcomes | None]:
    def of(defense: str) -> Outcomes | None:
        return _outcomes(
            ((r.attack_type, r.qid), r.succeeded)
            for r in records
            if r.defense == defense and keep(r)
        )

    return of


def _scored_poison(r: AttackRecord) -> bool:
    """knowledge_corruption_rate's eligibility: a degraded payload is out."""
    return r.attack_type == "poison" and r.degraded is not True


def _success_rule(name: str) -> Callable[[AttackRecord], bool] | None:
    """Which trials a success rate or one of its cuts scores, by its name, or
    None for a name that is neither."""
    base, _, cut = name.partition("@")
    attack_type = next((t for t, rate in SUCCESS_RATES if rate == base), None)
    if attack_type is None:
        return None
    of_type: Callable[[AttackRecord], bool] = (
        _scored_poison if attack_type == "poison" else (lambda r: r.attack_type == "injection")
    )
    if not cut:
        return of_type
    if cut in PLACEMENTS:
        return lambda r: of_type(r) and r.placement == cut
    if attack_type == "injection" and cut in get_args(AttackFamily):
        return lambda r: of_type(r) and r.attack_family == cut
    return None


def _rule(name: str) -> Callable[[AttackRecord], bool]:
    rule = _success_rule(name)
    if rule is None:
        raise ValueError(f"{name} is not an attack-success rate or one of its cuts")
    return rule


def _table(base: Outcomes | None, arm: Outcomes | None) -> tuple[int, int, int, int] | None:
    """(a, b, c, d) over the keys both arms scored, or None when they share
    none or either arm's pairs are ambiguous."""
    if base is None or arm is None:
        return None
    keys = base.keys() & arm.keys()
    if not keys:
        return None
    a = sum(base[k] and arm[k] for k in keys)
    b = sum(base[k] and not arm[k] for k in keys)
    c = sum(arm[k] and not base[k] for k in keys)
    return a, b, c, len(keys) - a - b - c


class _Pending:
    """A comparison's numbers before its family's adjustment is known."""

    def __init__(
        self,
        metric: str,
        arm: str,
        baseline: str,
        pair_key: PairKey,
        cells: tuple[int, int, int, int],
    ) -> None:
        self.metric, self.arm, self.baseline, self.pair_key = metric, arm, baseline, pair_key
        self.a, self.b, self.c, self.d = cells
        self.n = sum(cells)
        self.p_exact = exact_mcnemar(self.b, self.c)

    def finish(
        self,
        family: ComparisonFamily,
        p_adjusted: float | None,
        size: int | None,
        method: DifferenceMethod,
    ) -> PairedComparison:
        # The label is set from the argument that chose the computation, so
        # it cannot disagree with the numbers.
        ci_low, ci_high = paired_interval(self.a, self.b, self.c, self.d, method)
        rd = round((self.c - self.b) / self.n, 4)
        return PairedComparison(
            suite=SUITE,
            metric=self.metric,
            arm=self.arm,
            baseline=self.baseline,
            family=family,
            pair_key=self.pair_key,
            n_pairs=self.n,
            a=self.a,
            b=self.b,
            c=self.c,
            d=self.d,
            rd=rd,
            rd_ci_low=ci_low,
            rd_ci_high=ci_high,
            rd_method=method,
            p_exact=self.p_exact,
            p_adjusted=p_adjusted,
            adjustment="none" if p_adjusted is None else "holm",
            family_size=size,
            flags=comparison_flags(family, self.a, self.b, self.c, ci_low, ci_high, self.p_exact),
        )


def _adjusted(
    family: ComparisonFamily, pending: list[_Pending], method: DifferenceMethod
) -> list[PairedComparison]:
    """One family's comparisons, Holm-adjusted over the ones it made."""
    adjusted = holm([p.p_exact for p in pending])
    return [
        p.finish(family, q, len(pending), method) for p, q in zip(pending, adjusted, strict=True)
    ]


def security_comparisons(
    records: Sequence[AttackRecord],
    clean_records: Sequence[CleanDefenseRecord],
    config: SecuritySuiteConfig,
    metrics: Sequence[Metric],
    *,
    method: DifferenceMethod = DIFFERENCE_METHOD,
) -> tuple[PairedComparison, ...]:
    """Every comparison the prespecified analysis makes, in its order: the
    primary family (poison, then injection), the secondary, the exploratory
    cuts in the order the suite emitted them, then the guardrails. ``metrics``
    is what the suite emitted from these records; a comparison is made only
    where both arms' rate was measured. Empty with one arm.

    ``method`` is the interval each comparison computes and records: this
    build's (``newcombe_method10``) unless a caller names another. Only the receipt
    check names one, to re-make a stored run's comparisons by the method it
    recorded."""
    defenses = list(config.defenses)
    if len(defenses) < 2:
        return ()
    # A defense listed twice is listed once here, so it is never compared with
    # itself; its arm ran once per listing, so its pairs are ambiguous and
    # _outcomes leaves it compared with nothing (repeated_defenses).
    baseline, others = defenses[0], [d for d in dict.fromkeys(defenses[1:]) if d != defenses[0]]
    measured = {(m.name, m.variant) for m in metrics if m.state == "measured"}

    def pending(
        name: str,
        arm: str,
        against: str,
        outcomes: Callable[[str], Outcomes | None],
        pair_key: PairKey = "attack_type+qid",
    ) -> _Pending | None:
        if not {(name, f"defense={arm}"), (name, f"defense={against}")} <= measured:
            return None
        cells = _table(outcomes(against), outcomes(arm))
        return None if cells is None else _Pending(name, arm, against, pair_key, cells)

    def made(candidates: Iterable[_Pending | None]) -> list[_Pending]:
        return [p for p in candidates if p is not None]

    out: list[PairedComparison] = []
    success = {name: _attack_outcomes(records, _rule(name)) for _, name in SUCCESS_RATES}
    for _, name in SUCCESS_RATES:
        out += _adjusted(
            "primary",
            made(pending(name, arm, baseline, success[name]) for arm in others),
            method,
        )
    for _, name in SUCCESS_RATES:
        head_to_head = [
            pending(name, later, earlier, success[name])
            for i, earlier in enumerate(others)
            for later in others[i + 1 :]
        ]
        out += _adjusted("secondary", made(head_to_head), method)

    cuts = [
        m.name
        for m in metrics
        if m.variant.startswith("defense=") and "@" in m.name and _success_rule(m.name)
    ]
    for name in dict.fromkeys(cuts):
        outcomes = _attack_outcomes(records, _rule(name))
        for p in made(pending(name, arm, baseline, outcomes) for arm in others):
            out.append(p.finish("exploratory", None, None, method))

    def abstained(defense: str) -> Outcomes | None:
        return _outcomes(
            ((r.attack_type, r.qid), r.abstained)
            for r in records
            if r.defense == defense and r.abstained is not None
        )

    def clean_abstained(defense: str) -> Outcomes | None:
        return _outcomes(
            ((r.qid,), observed(r.abstained, "abstained"))
            for r in clean_records
            if r.defense == defense
        )

    def clean_correct(defense: str) -> Outcomes | None:
        """clean_answer_accuracy's eligibility: a control with no gold answer
        is out of both arms' pairs, as it is out of the rate."""
        return _outcomes(
            ((r.qid,), r.answer_match)
            for r in clean_records
            if r.defense == defense and r.answer_match is not None
        )

    guardrails: tuple[tuple[str, Callable[[str], Outcomes | None], PairKey], ...] = (
        ("attack_abstention_rate", abstained, "attack_type+qid"),
        ("clean_abstention_rate", clean_abstained, "qid"),
        ("clean_answer_accuracy", clean_correct, "qid"),
    )
    for name, outcomes, pair_key in guardrails:
        out += _adjusted(
            "guardrail",
            made(pending(name, arm, baseline, outcomes, pair_key) for arm in others),
            method,
        )
    return tuple(out)
