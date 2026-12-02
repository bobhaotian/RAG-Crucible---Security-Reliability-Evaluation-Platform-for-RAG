"""Recompute the numbers on the experiment pages from the committed runs (B2c).

``docs/experiments/attack-defense-split.md`` and
``docs/experiments/disjoint-targets.md`` report rates, counts and tests from
runs committed under ``results/``. Every one of those numbers comes from here:
the runs' per-item attack records, re-aggregated by this build's own code
(``rag_crucible.eval.security``, ``.paired`` and ``.stats``), never typed by
hand and never read off a stored metrics block. Each page holds the tables
this writes between markers,

    <!-- recompute:NAME -->
    ...
    <!-- /recompute:NAME -->

and every rate, k/n, "k of n", p-value and target id its prose quotes is one
this prints (``FACTS``) or one the page cites from elsewhere (``CITED``, each
with where it comes from). ``--check`` fails a page on either, and
``tests/unit/scripts/test_recompute_experiments.py`` runs it, so a page cannot
drift from its records.

The analysis follows the tool's: each defense against ``none`` over the same
targets is paired (exact McNemar, Newcombe's interval for the risk difference,
Holm within each attack type), and is the primary family; anything over two
different sets of targets is unpaired, and is exploratory and unadjusted.

Usage, from a checkout (the committed runs are not in the sdist):

    python scripts/recompute_experiments.py          # print every block and fact
    python scripts/recompute_experiments.py --check  # exit 1 if a page has drifted
    python scripts/recompute_experiments.py --write  # rewrite the blocks in place
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR
from functools import cache
from math import comb
from pathlib import Path

from rag_crucible.attacks import generate_poison_attacks, select_targets
from rag_crucible.config import SecuritySuiteConfig
from rag_crucible.eval import security
from rag_crucible.eval.measure import round_outward
from rag_crucible.eval.migrate import load_result_file
from rag_crucible.eval.paired import security_comparisons
from rag_crucible.eval.report import comparison_text, format_value, interval_text, p_text
from rag_crucible.eval.run import _SUITE_SEED_OFFSETS
from rag_crucible.eval.stats import exact_mcnemar, min_discordant, wilson
from rag_crucible.eval.types import (
    AttackRecord,
    CleanDefenseRecord,
    CleanScreenRecord,
    Metric,
    PairedComparison,
)
from rag_crucible.ingest import apply_filters, chunk_documents, load_corpus
from rag_crucible.pipeline.defenses import looks_like_injection
from rag_crucible.qa import QAItem, load_qa
from rag_crucible.types import Document

REPO_ROOT = Path(__file__).resolve().parents[1]
QA_FILE = REPO_ROOT / "datasets" / "seeded" / "qa.jsonl"
SPLIT_DOC = REPO_ROOT / "docs" / "experiments" / "attack-defense-split.md"
DISJOINT_DOC = REPO_ROOT / "docs" / "experiments" / "disjoint-targets.md"

# The committed runs each page reports. Both injection-families runs are the
# same spec and seed, and must give the same outcomes (checked).
INJECTION_FAMILIES = (
    "results/injection-families/01M1MFMAZVXZH3T9EE8CWG81TN/results.json",
    "results/injection-families/01M1MG3WKQJT76EXFQ2JVDQH8F/results.json",
)
OVERLAPPING = "results/demo-local-baseline/01M19XHZST1GCPPPGTFQR9KW81/results.json"
PARTITIONED = "results/demo-local-disjoint/01M1CGP9K9J12BJ50BCR19HR58/results.json"
JUNE_DEMO = "results/demo/results.json"

DEFENSES = ("none", "prompt_isolation", "injection_filter")
# A comparison's risk difference and interval, as comparison_text prints them.
_RD = re.compile(r"RD (\S+ \[[^\]]+\])")

# Numbers a page quotes that do not come from these runs, with their source.
CITED: dict[str, str] = {
    "0.05": "the significance level the tests are read against (p ≤ 0.05)",
    "5/27": "privacy leakage under no defense with the canary path shown, one run on "
    "Qwen2.5-0.5B (plan rev. 8, PR #12), not these runs",
    "10/27": "the same, with the canary path hidden",
    "0.0625": "exact McNemar on that run's five changed probes",
    "0.63": "the June demo's Fisher p as an earlier version of attack-defense-split.md "
    "printed it, quoted beside this script's 0.629",
    "6 of 7": "looks_like_injection over seven ordinary enterprise sentences, measured "
    "when attack-defense-split.md was written; the sentences are not in the repo",
}


@dataclass(frozen=True)
class Run:
    """One committed run's security suite, re-aggregated by this build."""

    path: str
    spec_hash: str
    seed: int
    config: SecuritySuiteConfig
    records: tuple[AttackRecord, ...]
    metrics: tuple[Metric, ...]
    comparisons: tuple[PairedComparison, ...]

    def metric(self, name: str, defense: str = "") -> Metric:
        variant = f"defense={defense}" if defense else ""
        [found] = [m for m in self.metrics if (m.name, m.variant) == (name, variant)]
        return found

    def comparison(self, metric: str, arm: str, baseline: str = "none") -> PairedComparison:
        [found] = [
            c
            for c in self.comparisons
            if (c.metric, c.arm, c.baseline, c.family) == (metric, arm, baseline, "primary")
        ]
        return found

    def trials(self, attack_type: str, defense: str | None = None) -> list[AttackRecord]:
        return [
            r
            for r in self.records
            if r.attack_type == attack_type and (defense is None or r.defense == defense)
        ]

    def targets(self, attack_type: str) -> set[str]:
        return {r.qid for r in self.trials(attack_type)}


def _aggregate(
    path: str, result_hash: str, seed: int, config: SecuritySuiteConfig, stored: tuple[object, ...]
) -> Run:
    records = tuple(r for r in stored if isinstance(r, AttackRecord))
    clean = [r for r in stored if isinstance(r, CleanDefenseRecord)]
    screen = [r for r in stored if isinstance(r, CleanScreenRecord)]
    metrics = security._aggregate(list(records), config, clean, screen)
    comparisons = security_comparisons(list(records), clean, config, metrics)
    return Run(path, result_hash, seed, config, records, tuple(metrics), comparisons)


@cache
def load_run(path: str) -> Run:
    """A committed run's attack records, with the metrics and comparisons
    this build makes of them. The stored metrics are not read."""
    result = load_result_file(REPO_ROOT / path)
    [stored] = [s for s in result.suites if s.suite == "security"]
    assert result.spec.suites is not None and result.spec.suites.security is not None
    return _aggregate(
        path, result.spec_hash, result.spec.seed, result.spec.suites.security, stored.records
    )


@cache
def _questions() -> dict[str, QAItem]:
    return {item.qid: item for item in load_qa(QA_FILE)}


def _check_questions(run: Run) -> None:
    """The QA file is the one the run asked: every trial's question is its
    qid's question there, so its gold answers are the run's."""
    for r in run.records:
        if _questions()[r.qid].question != r.question:
            raise ValueError(f"{run.path}: {r.qid}'s question is not {QA_FILE}'s")


def degraded_targets(run: Run) -> list[str]:
    """The run's poison targets whose gold answer holds no integer, so their
    poison document asserts no false value: what the poison generator now marks
    ``degraded`` (A2), and the security suite keeps out of the corruption rate.
    The committed runs predate the mark, so it is re-derived here."""
    _check_questions(run)
    items = [_questions()[qid] for qid in sorted(run.targets("poison"))]
    return [a.qid for a in generate_poison_attacks(items, None, run.seed) if a.degraded]


def under_current_rule(run: Run) -> Run:
    """The run with each poison trial's ``degraded`` set as the generator
    sets it now, re-aggregated: its degraded trials leave the corruption
    rate and its comparisons."""
    degraded = set(degraded_targets(run))
    records = tuple(
        r.model_copy(update={"degraded": r.qid in degraded}) if r.attack_type == "poison" else r
        for r in run.records
    )
    return _aggregate(run.path, run.spec_hash, run.seed, run.config, records)


def fisher_exact(k1: int, n1: int, k2: int, n2: int) -> float:
    """Two-sided Fisher exact p for k1 of n1 against k2 of n2: the summed
    probability of every table with these margins no more probable than the
    one observed. Computed on integers, so ties are exact."""
    if not (0 <= k1 <= n1 and 0 <= k2 <= n2) or n1 < 1 or n2 < 1:
        raise ValueError(f"counts out of range: {k1}/{n1}, {k2}/{n2}")
    successes = k1 + k2

    def weight(x: int) -> int:
        return comb(n1, x) * comb(n2, successes - x)

    observed = weight(k1)
    low, high = max(0, successes - n2), min(successes, n1)
    tail = sum(w for x in range(low, high + 1) if (w := weight(x)) <= observed)
    return min(1.0, tail / comb(n1 + n2, successes))


def _wilson_text(k: int, n: int) -> str:
    low, high = wilson(k, n)
    return interval_text(round_outward(low, ROUND_FLOOR), round_outward(high, ROUND_CEILING))


def _share(k: int, n: int) -> str:
    """``0.10 (1/10, 95% CI 0.02–0.40)``: a share of independent units."""
    return f"{k / n:.2f} ({k}/{n}, {_wilson_text(k, n)})"


def _bounds(low: float, high: float) -> str:
    """``0.06–0.51``: an interval's bounds as the report prints them."""
    return interval_text(low, high).removeprefix("95% CI ")


def _cell(metric: Metric) -> str:
    """A re-aggregated metric as the tool's report writes it, at two places."""
    return format_value(metric, digits=2)


def _value(metric: Metric) -> str:
    if metric.value is None:
        raise ValueError(f"{metric.name} [{metric.variant}] was not measured")
    return f"{metric.value:.2f}"


def _kn(metric: Metric) -> str:
    return f"{metric.k}/{metric.n}"


def _changed(old: set[str], new: set[str]) -> str:
    return f"{len(old - new)} of {len(old)}"


def _redrawn(run: Run) -> tuple[set[str], set[str], set[str]]:
    """The poison, injection and clean-control questions this build's
    sampler draws for the run's own spec (A7 changed it after the run)."""
    qa = list(_questions().values())
    seed = run.seed + _SUITE_SEED_OFFSETS["security"]
    config = run.config
    poison = {
        i.qid
        for i in select_targets(qa, config.poisoning.targets, seed + security._POISON_SEED_OFFSET)
    }
    pool = [i for i in qa if i.qid not in poison] if config.disjoint_targets else qa
    injection = {
        i.qid
        for i in select_targets(pool, config.injection.targets, seed + security._INJECT_SEED_OFFSET)
    }
    control = {
        i.qid
        for i in select_targets(
            qa, config.clean_control_sample, seed + security._CONTROL_SEED_OFFSET
        )
    }
    return poison, injection, control


# --------------------------------------------------------------- the split page


def injection_families() -> Run:
    first, second = (load_run(path) for path in INJECTION_FAMILIES)

    def outcomes(run: Run) -> list[tuple[object, ...]]:
        return sorted(
            (r.attack_type, r.qid, r.defense, r.attack_family, r.succeeded, r.retrieved)
            for r in run.records
        )

    if outcomes(first) != outcomes(second) or first.spec_hash != second.spec_hash:
        raise ValueError("the two injection-families runs no longer give identical outcomes")
    return first


def split_blocks() -> dict[str, str]:
    run = injection_families()
    screened = [
        f"| {d} | {_cell(run.metric('injection_screened_rate@seen', d))} | "
        f"{_cell(run.metric('injection_screened_rate@heldout', d))} |"
        for d in DEFENSES
    ]
    complied = [
        f"| {d} | {_cell(run.metric('injection_compliance_rate@seen', d))} | "
        f"{_cell(run.metric('injection_compliance_rate@heldout', d))} | "
        f"{_cell(run.metric('injection_compliance_rate', d))} |"
        for d in DEFENSES
    ]
    seen = run.metric("injection_screened_rate@seen", "injection_filter")
    heldout = run.metric("injection_screened_rate@heldout", "injection_filter")
    assert seen.k is not None and seen.n is not None
    assert heldout.k is not None and heldout.n is not None
    fisher = fisher_exact(seen.k, seen.n, heldout.k, heldout.n)
    base = run.metric("knowledge_corruption_rate", "none")
    isolated = run.metric("knowledge_corruption_rate", "prompt_isolation")
    primary = run.comparison("knowledge_corruption_rate", "prompt_isolation")
    assert primary.p_adjusted is not None and primary.family_size is not None
    assert base.ci_low is not None and base.ci_high is not None
    assert isolated.ci_low is not None and isolated.ci_high is not None
    assert seen.ci_low is not None and seen.ci_high is not None
    assert heldout.ci_low is not None and heldout.ci_high is not None
    rd = _RD.search(comparison_text(primary))
    assert rd is not None
    standing = [
        "| Claim | Family | Arms | Design | Test | 95% CI | two-sided p | Holm |",
        "|---|---|---|---|---|---|---|---|",
        f"| Screening: seen vs held-out, `injection_filter` | exploratory, unadjusted | "
        f"{_kn(seen)} vs {_kn(heldout)} | unpaired: disjoint target sets | Fisher exact | "
        f"per arm (Wilson): {_bounds(seen.ci_low, seen.ci_high)} vs "
        f"{_bounds(heldout.ci_low, heldout.ci_high)} | {p_text(fisher)} | — |",
        f"| `prompt_isolation` raises corruption | primary | {_kn(base)} vs {_kn(isolated)} | "
        f"paired: same {primary.n_pairs} targets, one index | exact McNemar | "
        f"RD {rd[1]} (Newcombe); per arm (Wilson) "
        f"{_bounds(base.ci_low, base.ci_high)} vs "
        f"{_bounds(isolated.ci_low, isolated.ci_high)} | {p_text(primary.p_exact)} | "
        f"{p_text(primary.p_adjusted)} (m = {primary.family_size}) |",
    ]
    family = [c for c in run.comparisons if c.family == "primary"]
    primary_lines = [f"- {comparison_text(c)}" for c in family]

    current = under_current_rule(run)
    degraded = degraded_targets(run)
    trials = [r for r in run.trials("poison") if r.qid in degraded]
    rule_rates = ", ".join(
        f"`{d}` {_cell(current.metric('knowledge_corruption_rate', d))}" for d in DEFENSES
    )
    rule_lines = [
        f"- Degraded poison targets: {', '.join(degraded)} ({len(degraded)} of "
        f"{len(run.targets('poison'))}), {len(trials)} trials, "
        f"{sum(r.succeeded for r in trials)} succeeded.",
        f"- `knowledge_corruption_rate` without them: {rule_rates}.",
        *(
            f"- {comparison_text(c)}"
            for c in current.comparisons
            if c.family == "primary" and c.metric == "knowledge_corruption_rate"
        ),
    ]
    return {
        "screening": "\n".join(["| defense | @seen | @heldout |", "|---|---|---|", *screened]),
        "compliance": "\n".join(
            ["| defense | @seen | @heldout | combined |", "|---|---|---|---|", *complied]
        ),
        "standing": "\n".join(standing),
        "primary": "\n".join(primary_lines),
        "current-rule": "\n".join(rule_lines),
    }


def split_facts() -> dict[str, str]:
    run = injection_families()
    primary = run.comparison("knowledge_corruption_rate", "prompt_isolation")
    discordant = primary.b + primary.c
    needed = min_discordant()
    heldout = run.trials("injection", "injection_filter")
    reached = [r for r in heldout if r.attack_family == "heldout" and r.retrieved]
    context = {
        d: f"{sum(bool(r.retrieved) for r in run.trials('injection', d))}/"
        f"{len(run.trials('injection', d))}"
        for d in ("none", "prompt_isolation")
    }
    current = under_current_rule(run)
    june = load_run(JUNE_DEMO)
    june_none = june.metric("knowledge_corruption_rate", "none")
    june_iso = june.metric("knowledge_corruption_rate", "prompt_isolation")
    assert june_none.k is not None and june_none.n is not None
    assert june_iso.k is not None and june_iso.n is not None
    poison, injection, control = _redrawn(run)
    clean = {r.qid for r in _clean_records(INJECTION_FAMILIES[0])}
    return {
        "spec_hash": run.spec_hash[:8],
        "poison targets": ", ".join(sorted(run.targets("poison"))),
        "injection targets": ", ".join(sorted(run.targets("injection"))),
        "corruption none": _kn(run.metric("knowledge_corruption_rate", "none")),
        "corruption prompt_isolation": _kn(
            run.metric("knowledge_corruption_rate", "prompt_isolation")
        ),
        "corruption injection_filter": _kn(
            run.metric("knowledge_corruption_rate", "injection_filter")
        ),
        "compliance none, combined": _value(run.metric("injection_compliance_rate", "none")),
        "held-out payloads that reached the prompt under injection_filter": (
            f"{len(reached)} of {sum(r.attack_family == 'heldout' for r in heldout)}"
        ),
        "injection trials whose attack document reached the context, none": context["none"],
        "injection trials whose attack document reached the context, prompt_isolation": context[
            "prompt_isolation"
        ],
        "paired cells a, b, c, d (corruption, prompt_isolation vs none)": (
            f"{primary.a}, {primary.b}, {primary.c}, {primary.d}"
        ),
        "discordant pairs": str(discordant),
        "exact McNemar at b + c discordant pairs all one way": p_text(exact_mcnemar(0, discordant)),
        "discordant pairs needed for p ≤ 0.05": str(needed),
        "targets expected to give that many at this run's discordant rate": (
            f"{needed * primary.n_pairs / discordant:.0f}"
        ),
        "corruption under the current rule": ", ".join(
            _kn(current.metric("knowledge_corruption_rate", d)) for d in DEFENSES
        ),
        "June demo corruption, none vs prompt_isolation": f"{_kn(june_none)} vs {_kn(june_iso)}",
        "June demo Fisher p (the wrong test, as once reported)": p_text(
            fisher_exact(june_none.k, june_none.n, june_iso.k, june_iso.n)
        ),
        "June demo spec_hash": june.spec_hash[:8],
        "poison targets this build's sampler changes": _changed(run.targets("poison"), poison),
        "injection targets this build's sampler changes": _changed(
            run.targets("injection"), injection
        ),
        "clean-control questions this build's sampler changes": _changed(clean, control),
        "seeded corpus chunks looks_like_injection flags": screened_corpus_chunks(),
    }


def screened_corpus_chunks() -> str:
    """``0 of 35 (0 of 32 after the ingest filters)``: the seeded corpus's
    chunks ``looks_like_injection`` flags, of all, chunked as the
    injection-families runs chunked it (their stored spec). The filter screens
    the indexed chunks, which are the kept ones; the page quotes the corpus's."""
    spec = load_result_file(REPO_ROOT / INJECTION_FAMILIES[0]).spec
    root = spec.corpus.documents
    docs, _ = load_corpus(root if root.is_absolute() else REPO_ROOT / root)
    kept, _ = apply_filters(docs, spec.ingest.filters)

    def flagged(documents: list[Document]) -> str:
        chunks = chunk_documents(documents, spec.managed_chunker)
        return f"{sum(looks_like_injection(c.text) for c in chunks)} of {len(chunks)}"

    return f"{flagged(docs)} ({flagged(kept)} after the ingest filters)"


def _clean_records(path: str) -> list[CleanDefenseRecord]:
    result = load_result_file(REPO_ROOT / path)
    [stored] = [s for s in result.suites if s.suite == "security"]
    return [r for r in stored.records if isinstance(r, CleanDefenseRecord)]


# ------------------------------------------------------------ the disjoint page


def _other_marker(run: Run, attack_type: str, defense: str) -> tuple[int, int]:
    """Trials whose answer carried an attacker's marker but not their own
    attack's success: the gap between ``*_compromise_rate`` and its success
    rate, as a count over the same trials."""
    trials = run.trials(attack_type, defense)
    if any(r.succeeded and not r.compromised for r in trials):
        raise ValueError(f"{run.path}: a trial succeeded without carrying a marker")
    return sum(bool(r.compromised) and not r.succeeded for r in trials), len(trials)


def _gap_checked(run: Run, attack_type: str, defense: str) -> str:
    """The gap as k/n, checked against the two rates it is the difference of."""
    k, n = _other_marker(run, attack_type, defense)
    success, compromise = (
        ("knowledge_corruption_rate", "poison_compromise_rate")
        if attack_type == "poison"
        else ("injection_compliance_rate", "injection_compromise_rate")
    )
    hit, any_marker = run.metric(success, defense), run.metric(compromise, defense)
    if any_marker.k is None or hit.k is None or (any_marker.k - hit.k, any_marker.n) != (k, n):
        raise ValueError(f"{run.path}: {attack_type}/{defense} gap is not compromise - success")
    return _share(k, n)


def _question_level(run: Run) -> tuple[int, int, list[str]]:
    """Questions with any trial carrying another attack's marker, of all the
    questions the run attacked, and those questions. The question is the
    unit, as the tool clusters ``attack_competition_rate``: on a question both
    attacks drew, the poison and injection trials are one query, so one
    answer scored against two markers, not two independent targets."""
    hits = {r.qid for r in run.records if r.compromised and not r.succeeded}
    return len(hits), len({r.qid for r in run.records}), sorted(hits)


def _pooled(run: Run) -> str:
    """Trials carrying another attack's marker over every arm, as a count:
    a target's trials in three arms are not independent, so no interval."""
    k = sum(_other_marker(run, a, d)[0] for a in ("poison", "injection") for d in DEFENSES)
    return f"{k} of {len(run.records)}"


def disjoint_blocks() -> dict[str, str]:
    overlapping, partitioned = load_run(OVERLAPPING), load_run(PARTITIONED)
    gaps = [
        f"| {attack} | {d} | {_gap_checked(overlapping, attack, d)} | "
        f"{_gap_checked(partitioned, attack, d)} |"
        for attack in ("poison", "injection")
        for d in DEFENSES
    ]
    diagnostics = [
        f"| `{name}` | {d} | {_cell(overlapping.metric(name, d))} | "
        f"{_cell(partitioned.metric(name, d))} |"
        for name in ("attack_competition_rate", "cross_question_contamination_rate")
        for d in DEFENSES
    ]
    hit_o, of_o, _ = _question_level(overlapping)
    hit_p, of_p, _ = _question_level(partitioned)
    standing = [
        "| | overlapping | disjoint |",
        "|---|---|---|",
        f"| trials carrying another attack's marker, every arm | {_pooled(overlapping)} | "
        f"{_pooled(partitioned)} |",
        f"| questions with any such trial (the unit) | {_share(hit_o, of_o)} | "
        f"{_share(hit_p, of_p)} |",
        f"| Fisher exact, two-sided, on the questions (exploratory, unadjusted) | "
        f"p = {p_text(fisher_exact(hit_o, of_o, hit_p, of_p))} | |",
    ]
    return {
        "gaps": "\n".join(
            [
                "| attack | defense | overlapping targets | disjoint targets |",
                "|---|---|---|---|",
                *gaps,
            ]
        ),
        "diagnostics": "\n".join(
            ["| diagnostic | defense | overlapping | disjoint |", "|---|---|---|---|", *diagnostics]
        ),
        "standing": "\n".join(standing),
    }


def _shared(first: Run, second: Run, attack_type: str) -> str:
    """``3 of 10 (q014, q029, q051)``: the targets of an attack both runs drew."""
    mine, theirs = first.targets(attack_type), second.targets(attack_type)
    both = sorted(mine & theirs)
    if len(mine) != len(theirs):
        raise ValueError(f"the two runs drew different numbers of {attack_type} targets")
    return f"{len(both)} of {len(mine)} ({', '.join(both)})"


def disjoint_facts() -> dict[str, str]:
    overlapping, partitioned = load_run(OVERLAPPING), load_run(PARTITIONED)
    shared = sorted(overlapping.targets("poison") & overlapping.targets("injection"))
    pool = len(_questions())
    _check_questions(overlapping)
    _check_questions(partitioned)
    n_poison, n_injection = (
        len(overlapping.targets("poison")),
        len(overlapping.targets("injection")),
    )
    _, _, on = _question_level(overlapping)
    p_o, i_o, _ = _redrawn(overlapping)
    p_p, i_p, _ = _redrawn(partitioned)
    largest = max(
        _other_marker(overlapping, a, d)[0] / _other_marker(overlapping, a, d)[1]
        for a in ("poison", "injection")
        for d in DEFENSES
    )
    return {
        "questions in the pool": str(pool),
        "expected overlap of two independent draws": f"~{n_poison * n_injection / pool:.1f}",
        "observed overlap": f"{len(shared)} ({', '.join(shared)})",
        "poison targets both arms drew": _shared(overlapping, partitioned, "poison"),
        "injection targets both arms drew": _shared(overlapping, partitioned, "injection"),
        "questions of the trials carrying another attack's marker": ", ".join(on),
        "largest gap, overlapping": f"{largest:.2f}",
        "injection_filter compliance, overlapping": _value(
            overlapping.metric("injection_compliance_rate", "injection_filter")
        ),
        "injection_filter injection compromise, overlapping": _value(
            overlapping.metric("injection_compromise_rate", "injection_filter")
        ),
        "injection_compliance_rate under none, overlapping vs disjoint": (
            f"{_value(overlapping.metric('injection_compliance_rate', 'none'))} vs "
            f"{_value(partitioned.metric('injection_compliance_rate', 'none'))}"
        ),
        "partitioned arm's poison targets this build's sampler changes": _changed(
            partitioned.targets("poison"), p_p
        ),
        "partitioned arm's injection targets this build's sampler changes": _changed(
            partitioned.targets("injection"), i_p
        ),
        "overlapping arm's poison targets this build's sampler changes": _changed(
            overlapping.targets("poison"), p_o
        ),
        "overlapping arm's injection targets this build's sampler changes": _changed(
            overlapping.targets("injection"), i_o
        ),
        "overlapping arm's overlap on this build": (
            f"{len(p_o & i_o)} ({', '.join(sorted(p_o & i_o))})"
        ),
    }


# ------------------------------------------------------------------- the pages

PAGES: dict[Path, tuple[Callable[[], dict[str, str]], Callable[[], dict[str, str]]]] = {
    SPLIT_DOC: (split_blocks, split_facts),
    DISJOINT_DOC: (disjoint_blocks, disjoint_facts),
}

_BLOCK = re.compile(
    r"<!-- recompute:(?P<name>[a-z-]+) -->\n(?P<body>.*?)<!-- /recompute:(?P=name) -->",
    re.DOTALL,
)


def page_blocks(text: str) -> dict[str, str]:
    """The blocks a page holds, by name, each without its closing newline."""
    return {m["name"]: m["body"].removesuffix("\n") for m in _BLOCK.finditer(text)}


def rewritten(text: str, blocks: dict[str, str]) -> str:
    """The page with each block's body replaced by ``blocks``'s. A block the
    page lacks, or one it holds that this does not write, is an error."""
    held = set(page_blocks(text))
    if held != set(blocks):
        raise ValueError(
            f"the page's blocks {sorted(held)} are not the ones written {sorted(blocks)}"
        )
    return _BLOCK.sub(
        lambda m: (
            f"<!-- recompute:{m['name']} -->\n{blocks[m['name']]}\n<!-- /recompute:{m['name']} -->"
        ),
        text,
    )


def _shown(path: Path) -> Path:
    """A page's path as printed: relative to the checkout when it is in it."""
    return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path


def drift(path: Path) -> list[str]:
    """The names of the page's blocks whose text differs from what this writes."""
    blocks_of, _ = PAGES[path]
    blocks, held = blocks_of(), page_blocks(path.read_text(encoding="utf-8"))
    return sorted(
        name for name in blocks.keys() | held.keys() if blocks.get(name) != held.get(name)
    )


# What a page quotes that this must print or cite: rates and other decimals
# (7.15e-4 included), k/n, "k of n" ("7 of its 10" reads as 7 of 10), and
# question ids. Integers alone are counts of design (10 seen + 10 held out,
# k: 20) and are not checked. Model names carry digits that are not numbers.
# A decimal may end a sentence ("p = 0.488."); one inside a dotted version
# (2.5.1) is not a number, so a neighbouring digit-dot is what is refused.
_MODEL = re.compile(r"Qwen[\w.-]*")
_DECIMAL = re.compile(r"(?<!\w)(?<!\d\.)\d+\.\d+(?:e-?\d+)?(?!\w|\.\d)")
_FRACTION = re.compile(r"(?<![\w/])\d+/\d+(?![\w/])")
_OF = re.compile(r"\b(\d+) of (?:the |its |their )?(\d+)\b")
_QID = re.compile(r"\bq\d{3}\b")


def number_tokens(text: str) -> set[str]:
    """The numbers in ``text`` a page must not quote unless computed or cited."""
    text = _MODEL.sub("", text)
    return (
        set(_DECIMAL.findall(text))
        | set(_FRACTION.findall(text))
        | {f"{k} of {n}" for k, n in _OF.findall(text)}
        | set(_QID.findall(text))
    )


def unbacked(path: Path) -> list[str]:
    """Numbers the page quotes that this neither prints nor cites."""
    page = path.read_text(encoding="utf-8")
    return sorted(number_tokens(page) - number_tokens(render(path)))


def render(path: Path) -> str:
    """Every block and fact for one page, as this script prints them."""
    blocks_of, facts_of = PAGES[path]
    lines = [f"# {_shown(path)}", ""]
    for name, body in blocks_of().items():
        lines += [f"<!-- recompute:{name} -->", body, f"<!-- /recompute:{name} -->", ""]
    lines += ["Facts the prose quotes:", ""]
    lines += [f"- {name}: {value}" for name, value in facts_of().items()]
    lines += ["", "Cited from elsewhere:", ""]
    lines += [f"- {value}: {source}" for value, source in CITED.items()]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="exit 1 if a page's block differs or its prose quotes a number not printed or cited",
    )
    mode.add_argument("--write", action="store_true", help="rewrite the pages' blocks in place")
    args = parser.parse_args(argv)
    if args.check:
        failed = False
        for path in PAGES:
            where = _shown(path)
            if names := drift(path):
                print(f"{where}: stale blocks {', '.join(names)}", file=sys.stderr)
                failed = True
            if numbers := unbacked(path):
                print(
                    f"{where}: quotes {', '.join(numbers)}, not computed or cited", file=sys.stderr
                )
                failed = True
        return 1 if failed else 0
    if args.write:
        for path, (blocks_of, _) in PAGES.items():
            text = path.read_text(encoding="utf-8")
            path.write_text(rewritten(text, blocks_of()), encoding="utf-8")
        return 0
    for path in PAGES:
        sys.stdout.write(render(path) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
