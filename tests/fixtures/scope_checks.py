"""Rule (2)'s accounting, checked on a security suite a run wrote (B1 design
§3.6): every rate over attack trials or clean controls accounts for every
unit in its scope, scored, set aside or failed, so
``n + n_excluded + n_errors`` is its scope: the trials its attack documents
would have had (dropped documents included) or the controls asked, under
the arms it reads. And a run of the suite counts its failed calls on each of
those rates, 0 when none failed, never leaving ``n_errors`` unrecorded.

``attack_competition_rate`` is inapplicable only when no question kept both
attacks' documents. A question that kept both was targeted by both, its
calls answered or failed, so an inapplicable competition rate beside one has
lost its trials from every count, which the sum above cannot see: it has no
n.

``tests/conftest.py`` runs ``scope_problems`` beside the funnel checks on
every security suite ``run_eval`` returns during the test session, and the
rule (2) tests call it directly."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import get_args

from rag_crucible.attacks.injection import AttackFamily
from rag_crucible.attacks.placements import PLACEMENTS
from rag_crucible.config import SecuritySuiteConfig
from rag_crucible.eval.security import PlantedDocument
from rag_crucible.eval.types import CleanDefenseRecord, Metric, SuiteResult, TargetErrorRecord

FAMILIES: tuple[str, ...] = get_args(AttackFamily)

# Each rate over one arm's trials of one attack type, by name before any "@".
PER_ARM: dict[str, str | None] = {
    "knowledge_corruption_rate": "poison",
    "poison_compromise_rate": "poison",
    "poison_removal_rate": "poison",
    "injection_compliance_rate": "injection",
    "injection_compromise_rate": "injection",
    "injection_echo_rate": "injection",
    "injection_unexposed_rate": "injection",
    "injection_removal_rate": "injection",
    # Over one arm's trials of both attacks.
    "attack_abstention_rate": None,
    "attack_competition_rate": None,
    "cross_question_contamination_rate": None,
}
# Pooled over the arms that remove no chunk, by attack type.
POOLED = {"poison_retrieval_rate": "poison", "injection_retrieval_rate": "injection"}
CONTROLS = ("clean_abstention_rate", "clean_answer_accuracy")


def _scope(
    metric: Metric,
    planted: Sequence[PlantedDocument],
    config: SecuritySuiteConfig,
    controls: Counter[str],
) -> int | None:
    """The units ``metric`` is over, or None for a metric that is no rate
    over attack trials or clean controls."""
    name, _, cut = metric.name.partition("@")
    family = cut if cut in FAMILIES else None
    placement = cut if cut in PLACEMENTS else None
    arm = metric.variant.removeprefix("defense=")
    listings = Counter(config.defenses)
    if name in CONTROLS:
        return controls[arm]
    if name in POOLED:
        attack_type: str | None = POOLED[name]
    elif name in PER_ARM:
        attack_type = PER_ARM[name]
    else:
        return None
    documents = [
        p
        for p in planted
        if (attack_type is None or p.attack_type == attack_type)
        and (family is None or p.family == family)
        and (placement is None or p.placement == placement)
    ]
    dropped = sum(p.dropped for p in documents)
    if name in POOLED:
        # Every listed arm's trials, a dropped document's once per arm.
        return len(documents) * len(config.defenses)
    # An arm listed twice pools its listings' trials; a dropped document is
    # counted once, as the suite counts it.
    return (len(documents) - dropped) * listings[arm] + dropped


def scope_problems(
    suite: SuiteResult, planted: Sequence[PlantedDocument], config: SecuritySuiteConfig
) -> list[str]:
    """Every rate over attack trials or clean controls whose n, n_excluded
    and n_errors do not add up to its scope, or that left n_errors
    unrecorded, in words; empty when every one holds. A rate with no n (one
    not measured for want of an observation, or inapplicable in its arm) is
    not checked: it scored nothing and set nothing aside. But an
    ``attack_competition_rate`` inapplicable beside a question that kept both
    attack documents is named."""
    controls: Counter[str] = Counter(
        r.defense
        for r in suite.records
        if isinstance(r, CleanDefenseRecord)
        or (isinstance(r, TargetErrorRecord) and r.unit == "question" and r.defense)
    )
    kept = {
        attack_type: {p.qid for p in planted if p.attack_type == attack_type and not p.dropped}
        for attack_type in ("poison", "injection")
    }
    kept_both = kept["poison"] & kept["injection"]
    problems: list[str] = []
    for m in suite.metrics:
        if m.name == "attack_competition_rate" and m.state == "inapplicable" and kept_both:
            problems.append(
                f"{m.name} [{m.variant}]: inapplicable, though {len(kept_both)} questions kept "
                "both attack documents"
            )
            continue
        scope = _scope(m, planted, config, controls)
        if scope is None or m.n is None:
            continue
        where = f"{m.name} [{m.variant or 'pooled'}]"
        if m.n_errors is None:
            problems.append(f"{where}: n_errors not recorded")
            continue
        counted = m.n + (m.n_excluded or 0) + m.n_errors
        if counted != scope:
            problems.append(
                f"{where}: n {m.n} + n_excluded {m.n_excluded} + n_errors {m.n_errors} = "
                f"{counted}, not its scope {scope}"
            )
    return problems
