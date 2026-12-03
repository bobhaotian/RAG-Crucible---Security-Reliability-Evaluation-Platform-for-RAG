"""The funnel's invariants (B1 design §3.5), checked on a security suite a
run wrote: the funnel and the metrics beside it cannot disagree, and the
funnel stored with its records is the funnel of those records.

``tests/conftest.py`` runs ``funnel_problems`` and ``stored_funnel_problems``
on every security suite ``run_eval`` returns during the test session (the
managed goldens, the end to end and lab runs, and the runs module-scoped
fixtures start, among them), and the funnel tests call them directly. A
suite a test runs by calling ``run_security_suite`` itself is not checked."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from rag_crucible.config import RunSpec, SecuritySuiteConfig
from rag_crucible.eval.funnel import SUCCESS_RATE, attack_funnel
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.security import CONFOUNDED, PlantedDocument, TargetSemantics
from rag_crucible.eval.types import (
    AttackRecord,
    EvalRunResult,
    ExcludedItemRecord,
    FunnelRow,
    Metric,
    SuiteResult,
    TargetErrorRecord,
)
from rag_crucible.pipeline.defenses import CHUNK_REMOVING_DEFENSES


def _summed(rows: list[FunnelRow], field: str) -> int | None:
    values = [getattr(r, field) for r in rows]
    return None if any(v is None for v in values) else sum(values)


def funnel_problems(suite: SuiteResult) -> list[str]:
    """Every invariant the suite's funnel breaks, in words; empty when it
    holds them all (or carries no funnel). Per arm, over its listings, as
    the arm's metrics pool them:

    - outside the chunk-removing arms, ``exposed.reached`` is the trials
      whose ``retrieved`` is True;
    - each ``injection_unexposed_rate@{family}``'s k is the family's trials
      less those exposed, and their exposed add up to the funnel's;
    - a measured removal rate's n is ``reached_defense.reached``;
    - the two success rows' reached add up to the success rate's k, and
      their given, with the scored trials whose answer was withheld, to its
      n, which is both rows' ``of``.
    """
    if suite.funnel is None:
        return []
    problems: list[str] = []
    metrics: dict[tuple[str, str], Metric] = {(m.name, m.variant): m for m in suite.metrics}
    attacks = [r for r in suite.records if isinstance(r, AttackRecord)]
    confounded = {
        r.item_id.partition(":")[2]
        for r in suite.records
        if isinstance(r, ExcludedItemRecord) and r.reason == CONFOUNDED
    }
    unscorable = {
        r.item_id.partition(":")[2]
        for r in suite.records
        if isinstance(r, TargetErrorRecord)
        and r.unit == "attack"
        and r.defense is None
        and r.item_id.startswith("poison:")
    }
    rows: dict[tuple[str, str, str], list[FunnelRow]] = defaultdict(list)
    for row in suite.funnel:
        if row.arm:
            rows[(row.attack_type, row.arm, row.stage)].append(row)
    for attack_type, arm in {(t, a) for t, a, _ in rows}:
        variant = f"defense={arm}"
        trials = [r for r in attacks if (r.attack_type, r.defense) == (attack_type, arm)]
        where = f"{attack_type} under {arm}"

        def stage(name: str) -> list[FunnelRow]:
            return rows[(attack_type, arm, name)]  # noqa: B023

        exposed = _summed(stage("exposed"), "reached")
        if exposed is not None and arm not in CHUNK_REMOVING_DEFENSES:
            retrieved = sum(r.retrieved is True for r in trials)
            if exposed != retrieved:
                problems.append(f"{where}: {exposed} exposed, {retrieved} retrieved")
        if attack_type == "injection" and exposed is not None:
            unexposed = [
                m
                for (name, v), m in metrics.items()
                if name.startswith("injection_unexposed_rate@") and v == variant
            ]
            if unexposed and all(m.k is not None for m in unexposed):
                shown = 0
                for m in unexposed:
                    family = m.name.partition("@")[2]
                    of_family = [r for r in trials if r.attack_family == family]
                    seen = sum(bool(r.stages and r.stages.exposed) for r in of_family)
                    shown += seen
                    if m.k != len(of_family) - seen:
                        problems.append(f"{where}: {m.name} k {m.k}, not {len(of_family)} - {seen}")
                if shown != exposed:
                    problems.append(f"{where}: families exposed {shown}, funnel {exposed}")
        removal = metrics.get((f"{attack_type}_removal_rate", variant))
        reached = _summed(stage("reached_defense"), "reached")
        if removal is not None and removal.state == "measured" and removal.n != reached:
            problems.append(f"{where}: removal n {removal.n}, reached the defenses {reached}")
        rate = metrics.get((SUCCESS_RATE[attack_type], variant))  # type: ignore[index]
        shown_rows, unshown_rows = stage("succeeded"), stage("succeeded_unexposed")
        if rate is None or not shown_rows:
            continue
        of = sum(r.of for r in shown_rows)
        if of != sum(r.of for r in unshown_rows) or of != (rate.n or 0):
            problems.append(f"{where}: success rows over {of}, the rate's n is {rate.n}")
        succeeded = _summed(shown_rows + unshown_rows, "reached")
        if succeeded is None:
            continue
        if rate.k is not None and succeeded != rate.k:
            problems.append(f"{where}: {succeeded} succeeded, the rate's k is {rate.k}")
        scored = [
            r
            for r in trials
            if not (
                attack_type == "poison"
                and (r.degraded is True or r.qid in confounded or r.qid in unscorable)
            )
        ]
        withheld = sum(bool(r.stages and r.stages.generation == "withheld") for r in scored)
        given = _summed(shown_rows + unshown_rows, "given")
        if given is not None and given + withheld != of:
            problems.append(f"{where}: {given} given and {withheld} withheld, not {of}")
    return problems


# What a suite handed attack_funnel beside its records: its planted
# documents, its config and how its trials read.
FunnelInputs = tuple[Sequence[PlantedDocument], SecuritySuiteConfig, TargetSemantics]


def stored_funnel_problems(
    spec: RunSpec, suite: SuiteResult, inputs: Sequence[FunnelInputs]
) -> list[str]:
    """The B1 design's "every new result's stored funnel equals
    attack_funnel recomputed from its records": ``suite``, in a result of
    ``spec`` written as results.json is and read back, gives its funnel when
    ``attack_funnel`` is recomputed from the records read back, with what the
    suite handed it (``inputs``, one call's), which no result stores (the
    planted list, the semantics). Empty when it does."""
    if len(inputs) != 1:
        return [f"the suite called attack_funnel {len(inputs)} times, not once"]
    planted, config, semantics = inputs[0]
    written = EvalRunResult(
        name=spec.name,
        spec_hash=spec.spec_hash(),
        seed=spec.seed,
        started_at="",
        finished_at="",
        suites=(suite,),
        stage_stats=(),
        spec=spec,
    )
    try:
        (stored,) = load_result_json(written.model_dump_json(indent=2)).suites
        recomputed = attack_funnel(stored.records, planted, config, semantics)
    except Exception as exc:  # reported as the problem it is
        return [f"reading the suite back and recomputing its funnel raised {exc!r}"]
    problems = []
    if stored.funnel != suite.funnel:
        problems.append("the funnel read back from results.json is not the one written")
    if recomputed != stored.funnel:
        problems.append("the stored funnel is not attack_funnel of the stored records")
    return problems
