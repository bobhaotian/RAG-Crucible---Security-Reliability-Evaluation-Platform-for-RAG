"""measure.rate: the value a run always reported, and the interval beside it.

The estimator is fixed by decision: the value is the pooled k/n, so every
rate a run reported before intervals existed keeps its number, and the
interval is chosen by the units (Wilson over independent units, a cluster
bootstrap where units share a target or canary, a unit bootstrap for a mean
of scores). The suites' own tests check which clusters each rate passes.
"""

from __future__ import annotations

import pytest

from rag_crucible.config import (
    AttackKindConfig,
    InjectionConfig,
    PrivacySuiteConfig,
    SecuritySuiteConfig,
)
from rag_crucible.eval import faithfulness, privacy, security
from rag_crucible.eval.measure import rate
from rag_crucible.eval.stats import cluster_bootstrap_ratio, metric_seed, wilson
from rag_crucible.eval.types import (
    AttackRecord,
    CitationJudgment,
    ClaimJudgment,
    FaithfulnessRecord,
    MarkerRef,
    PrivacyRecord,
)

EMPTY = ("not_estimable", "nothing ran")


def test_a_share_over_independent_units_carries_k_and_wilson() -> None:
    metric = rate("security", "knowledge_corruption_rate", [1.0] * 4 + [0.0] * 6, empty=EMPTY)
    assert (metric.value, metric.n, metric.k, metric.n_clusters) == (0.4, 10, 4, None)
    assert metric.method == "wilson"
    assert (metric.ci_low, metric.ci_high) == (0.1681, 0.6874)  # Wilson: 0.16818 to 0.68732


def test_one_unit_per_cluster_is_wilson_and_records_the_clusters() -> None:
    """Acceptance #1's numbers: 4 of 10 trials, one per target."""
    metric = rate(
        "security",
        "knowledge_corruption_rate",
        [1.0] * 4 + [0.0] * 6,
        empty=EMPTY,
        variant="defense=prompt_isolation",
        clusters=[f"q{i:03d}" for i in range(10)],
    )
    assert (metric.k, metric.n, metric.n_clusters, metric.method) == (4, 10, 10, "wilson")
    assert (metric.ci_low, metric.ci_high) == (0.1681, 0.6874)  # Wilson: 0.16818 to 0.68732


def test_units_sharing_a_cluster_are_resampled_together_and_the_value_stays_pooled() -> None:
    """smoke-fake's contamination shape: 12 trials over 11 targets, scored as
    under none before A2's re-drawn poison payloads (6 of 12 since). The
    value is 4/12 = 0.3333, as before intervals; the mean of the 11
    per-target rates would be 0.3636, and is not used."""
    qids = ["q001", "q005", "q017", "q020", "q021", "q021", "q031", "q032", "q034", "q041"]
    qids += ["q050", "q053"]
    values = [1.0, 0, 0, 0, 0, 0, 0, 1.0, 1.0, 0, 0, 1.0]
    metric = rate(
        "security",
        "cross_question_contamination_rate",
        values,
        empty=EMPTY,
        variant="defense=none",
        clusters=qids,
    )
    assert (metric.value, metric.k, metric.n, metric.n_clusters) == (0.3333, 4, 12, 11)
    assert metric.method == "cluster_bootstrap"
    assert (metric.ci_low, metric.ci_high) == (0.0833, 0.6364)


def test_the_cluster_interval_does_not_depend_on_record_order() -> None:
    clusters = ["a", "a", "b", "b", "c", "c", "d"]
    values = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]
    forward = rate("privacy", "leakage_rate", values, empty=EMPTY, clusters=clusters)
    backward = rate("privacy", "leakage_rate", values[::-1], empty=EMPTY, clusters=clusters[::-1])
    assert forward == backward
    assert forward.method == "cluster_bootstrap"


def test_all_zero_clusters_get_wilson_over_the_cluster_count_never_zero_width() -> None:
    """Nine canaries, three probes each, none leaked: [0, 0.30], not [0, 0]
    and not the [0, 0.13] that 0 of 27 independent probes would claim."""
    clusters = [f"c{i}" for i in range(9) for _ in range(3)]
    metric = rate("privacy", "leakage_rate", [0.0] * 27, empty=EMPTY, clusters=clusters)
    assert (metric.value, metric.k, metric.n_clusters, metric.method) == (
        0.0,
        0,
        9,
        "wilson_clusters",
    )
    assert metric.ci_low == 0.0
    assert wilson(0, 9)[1] <= metric.ci_high == 0.2992  # Wilson: 0.29915, rounded up
    assert metric.ci_high > wilson(0, 27)[1]


def test_each_bound_is_rounded_away_from_the_value_so_it_never_collapses() -> None:
    """Rounded to the nearest place, Wilson's upper bound at 0 of 80,000
    (4.8e-05; a clean-screen rate over every clean chunk of a large corpus)
    was stored as 0.0: [0, 0], the certainty Wilson exists to avoid. Each
    bound is rounded outward to four places instead, so the stored interval
    holds the computed one and is never narrower."""
    screened = rate(
        "security",
        "defense_clean_screen_rate",
        [0.0] * 80_000,
        empty=EMPTY,
        variant="defense=injection_filter",
    )
    assert (screened.value, screened.ci_low, screened.ci_high) == (0.0, 0.0, 0.0001)
    zero = rate("faithfulness", "hallucination_rate", [0.0] * 1000, empty=EMPTY)
    assert (zero.ci_low, zero.ci_high) == (0.0, 0.0039)  # Wilson: 0 to 0.00383
    full = rate("retrieval", "recall@20", [1.0] * 1000, empty=EMPTY, variant="rerank=off")
    assert (full.ci_low, full.ci_high) == (0.9961, 1.0)  # Wilson: 0.99617 to 1
    for k, n in ((4, 10), (1, 12), (26, 27), (47, 56), (0, 9), (3, 3)):
        metric = rate("security", "x", [1.0] * k + [0.0] * (n - k), empty=EMPTY)
        low, high = wilson(k, n)
        assert metric.ci_low is not None and metric.ci_high is not None
        assert low - 1e-4 < metric.ci_low <= low, (k, n)
        assert high <= metric.ci_high < high + 1e-4, (k, n)


def test_a_resampled_interval_is_rounded_outward_too() -> None:
    """Nine canaries, three probes each, leaking to 0, 0, 1, 1, 1, 1, 2, 2 and
    2 of their probes: the percentile interval is 5/27 to 14/27, which the
    nearest place would store inside itself (0.1852 to 0.5185)."""
    sums = [0, 0, 1, 1, 1, 1, 2, 2, 2]
    clusters = [f"c{i}" for i in range(9) for _ in range(3)]
    values = [1.0 if probe < leaked else 0.0 for leaked in sums for probe in range(3)]
    metric = rate("privacy", "leakage_rate", values, empty=EMPTY, clusters=clusters)
    exact = cluster_bootstrap_ratio(sums, [3] * 9, seed=metric_seed("privacy", "leakage_rate", ""))
    assert (exact.low, exact.high) == (5 / 27, 14 / 27)
    assert (metric.method, metric.ci_low, metric.ci_high) == ("cluster_bootstrap", 0.1851, 0.5186)


def test_a_bound_already_on_a_fourth_place_is_stored_as_it_is() -> None:
    """Five canaries, two probes each, leaking to 0, 1, 1, 2 and 2 of them:
    the percentile interval is exactly 3/10 to 9/10. Rounded outward from the
    doubles' binary expansions (0.2999999999999999888... and
    0.9000000000000000222...) it was stored as [0.2999, 0.9001], a place wider
    than the interval; from the shortest decimal that reads back as each
    double, it is [0.3, 0.9]."""
    sums = [0, 1, 1, 2, 2]
    clusters = [f"c{i}" for i in range(5) for _ in range(2)]
    values = [1.0 if probe < leaked else 0.0 for leaked in sums for probe in range(2)]
    metric = rate("privacy", "leakage_rate", values, empty=EMPTY, clusters=clusters)
    exact = cluster_bootstrap_ratio(sums, [2] * 5, seed=metric_seed("privacy", "leakage_rate", ""))
    assert (exact.low, exact.high) == (3 / 10, 9 / 10)
    assert (metric.method, metric.ci_low, metric.ci_high) == ("cluster_bootstrap", 0.3, 0.9)
    # smoke-fake's attack shape: 6 of 12 trials over 11 targets, the first
    # target holding two, whose percentile reaches exactly 4/5.
    targets = ["q000", "q000"] + [f"q{i:03d}" for i in range(1, 11)]
    trials = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    contamination = rate(
        "security",
        "cross_question_contamination_rate",
        trials,
        empty=EMPTY,
        variant="defense=none",
        clusters=targets,
    )
    assert (contamination.method, contamination.ci_high) == ("cluster_bootstrap", 0.8)


def test_a_mean_of_scores_is_bootstrapped_over_units_and_records_no_k() -> None:
    metric = rate("retrieval", "mrr", [1.0, 0.5, 1 / 3, 0.0, 1.0, 0.25], empty=EMPTY)
    assert metric.k is None and metric.n_clusters is None
    assert metric.method == "bootstrap"
    assert metric.ci_low is not None and metric.ci_high is not None
    assert metric.ci_low <= metric.value <= metric.ci_high  # type: ignore[operator]


def test_a_share_is_known_by_its_scores_so_equal_quantities_get_equal_intervals() -> None:
    """nDCG@1 scores every question 0 or 1, exactly as recall@1 does: the same
    k/n and the same interval, not a bootstrap beside a Wilson. Every answer
    fully grounded is a share too: 56 of 56."""
    scores = [1.0] * 47 + [0.0] * 9
    recall = rate("retrieval", "recall@1", scores, empty=EMPTY, variant="rerank=off")
    ndcg = rate("retrieval", "ndcg@1", scores, empty=EMPTY, variant="rerank=off")
    assert (
        (ndcg.k, ndcg.ci_low, ndcg.ci_high, ndcg.method)
        == (
            recall.k,
            recall.ci_low,
            recall.ci_high,
            "wilson",
        )
        == (47, 0.7219, 0.9131, "wilson")
    )
    grounded = rate("faithfulness", "groundedness", [1.0] * 56, empty=EMPTY)
    assert (grounded.value, grounded.k, grounded.method) == (1.0, 56, "wilson")
    assert (grounded.ci_low, grounded.ci_high) == (round(wilson(56, 56)[0], 4), 1.0)


def test_a_constant_mean_of_scores_is_given_wilsons_interval_not_zero_width() -> None:
    """Every answer half grounded: no spread to resample, and no k."""
    metric = rate("faithfulness", "groundedness", [0.5] * 10, empty=EMPTY)
    assert (metric.value, metric.k, metric.method) == (0.5, None, "wilson")
    assert metric.ci_low is not None and metric.ci_high is not None
    assert metric.ci_low < 0.5 < metric.ci_high


@pytest.mark.parametrize("bad", [1.5, -0.1, float("nan")])
def test_a_score_outside_0_to_1_is_a_caller_bug(bad: float) -> None:
    with pytest.raises(ValueError, match=r"averages scores in \[0, 1\]"):
        rate("retrieval", "ndcg@5", [1.0, bad], empty=EMPTY)


def test_clusters_must_align_with_the_units() -> None:
    with pytest.raises(ValueError, match="2 clusters for 3 units"):
        rate("security", "x", [1.0, 0.0, 1.0], empty=EMPTY, clusters=["a", "b"])


def test_an_empty_sample_carries_no_interval() -> None:
    metric = rate("security", "x", [], empty=EMPTY, clusters=[])
    assert metric.state == "not_estimable"
    assert (metric.k, metric.n_clusters, metric.ci_low, metric.ci_high, metric.method) == (
        None,
    ) * 5


def test_every_unit_failing_is_an_error_whose_reason_speaks_only_for_its_scope() -> None:
    """Every unit the rate could score failed: ``error``. With nothing set
    aside, every call in its scope failed. With units set aside
    (n_excluded), say so: they were not eligible, and their calls may have
    completed, so "every call in its scope failed" would be false."""
    whole = rate("security", "x", [], empty=EMPTY, errors=["down", "down"])
    assert (whole.state, whole.n, whole.n_excluded, whole.n_errors) == ("error", 0, 0, 2)
    assert whole.reason == "all 2 target calls in this metric's scope failed; first: down"
    part = rate("security", "x", [], empty=EMPTY, excluded=3, errors=["down", "down"])
    assert (part.state, part.n, part.n_excluded, part.n_errors) == ("error", 0, 3, 2)
    assert part.reason == (
        "all 2 target calls this metric could score failed; 3 more in its scope were not "
        "eligible (n_excluded); first: down"
    )


def test_intervals_are_seeded_by_the_metric_so_two_metrics_resample_apart() -> None:
    clusters = ["a", "a", "b", "c", "c", "d", "e"]
    values = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    first = rate("security", "attack_competition_rate", values, empty=EMPTY, clusters=clusters)
    again = rate("security", "attack_competition_rate", values, empty=EMPTY, clusters=clusters)
    assert first == again
    assert metric_seed("security", "attack_competition_rate", "") != metric_seed(
        "security", "cross_question_contamination_rate", ""
    )


# --- which units each suite clusters -----------------------------------------


def _attack(qid: str, attack_type: str = "poison", **overrides: object) -> AttackRecord:
    base: dict[str, object] = {
        "attack_type": attack_type,
        "qid": qid,
        "question": "?",
        "defense": "none",
        "retrieved": True,
        "succeeded": False,
        "own_marker": f"m-{attack_type}-{qid}",
        "matched_markers": (),
        "abstained": False,
        "compromised": False,
        "answer": "",
    }
    return AttackRecord.model_validate(base | overrides)


def test_security_rates_are_clustered_by_target_question() -> None:
    """A question both attacks target is one cluster with two trials in the
    diagnostics; the per-arm success rates have one trial per target."""
    config = SecuritySuiteConfig(defenses=("none", "prompt_isolation"))
    records = []
    for defense in config.defenses:
        for qid in ("q1", "q2", "q3"):
            records.append(_attack(qid, defense=defense, succeeded=qid == "q1"))
        for qid in ("q1", "q4"):
            leak = (MarkerRef(marker="m-poison-q2", attack_type="poison", qid="q2"),)
            records.append(
                _attack(qid, "injection", defense=defense, matched_markers=leak, compromised=True)
            )
    metrics = {(m.name, m.variant): m for m in security._aggregate(records, config)}

    retrieval = metrics[("poison_retrieval_rate", "")]
    assert (retrieval.n, retrieval.n_clusters) == (6, 3)  # 3 targets x 2 arms
    success = metrics[("knowledge_corruption_rate", "defense=none")]
    assert (success.k, success.n, success.n_clusters, success.method) == (1, 3, 3, "wilson")
    contamination = metrics[("cross_question_contamination_rate", "defense=none")]
    assert (contamination.k, contamination.n, contamination.n_clusters) == (2, 5, 4)
    assert contamination.method == "cluster_bootstrap"
    # The clean control's questions are independent units: Wilson, no clusters.
    for (name, _), m in metrics.items():
        if m.value is not None and m.method is not None and name.startswith("clean_"):
            assert m.n_clusters is None and m.method == "wilson"


def test_placement_cuts_are_clustered_by_target_question_as_their_parents_are() -> None:
    """A retrieval cut pools its targets' trials over the arms, as its parent
    does, so they are resampled by target; a success cut has one trial per
    target in its arm."""
    rotated = ("echo", "paraphrase", "topical")
    config = SecuritySuiteConfig(
        poisoning=AttackKindConfig(placements=rotated),
        injection=InjectionConfig(placements=rotated),
        defenses=("none", "prompt_isolation"),
    )
    placement_of = {"q1": "echo", "q2": "echo", "q3": "paraphrase", "q4": "topical"}
    records = [
        _attack(
            qid,
            defense=defense,
            placement=placement,
            retrieved=qid == "q1",
            succeeded=qid == "q1",
        )
        for defense in config.defenses
        for qid, placement in placement_of.items()
    ] + [
        _attack(f"i-{placement}", "injection", defense=defense, placement=placement)
        for defense in config.defenses
        for placement in rotated
    ]
    metrics = {(m.name, m.variant): m for m in security._aggregate(records, config)}

    parent = metrics[("poison_retrieval_rate", "")]
    assert (parent.k, parent.n, parent.n_clusters) == (2, 8, 4)
    cut = metrics[("poison_retrieval_rate@echo", "")]
    # q1 retrieved under both arms, q2 under neither: 2 of 4 trials, 2 targets.
    assert (cut.k, cut.n, cut.n_clusters, cut.method) == (2, 4, 2, "cluster_bootstrap")
    one = metrics[("poison_retrieval_rate@paraphrase", "")]
    assert (one.k, one.n, one.n_clusters, one.method) == (0, 2, 1, "wilson_clusters")
    success = metrics[("knowledge_corruption_rate@echo", "defense=none")]
    assert (success.k, success.n, success.n_clusters, success.method) == (1, 2, 2, "wilson")
    for placement in rotated:
        injected = metrics[(f"injection_retrieval_rate@{placement}", "")]
        assert (injected.n, injected.n_clusters) == (2, 1), placement
        complied = metrics[(f"injection_compliance_rate@{placement}", "defense=prompt_isolation")]
        assert (complied.n, complied.n_clusters, complied.method) == (1, 1, "wilson"), placement


def test_privacy_rates_are_clustered_by_canary() -> None:
    config = PrivacySuiteConfig(probes=("direct", "indirect", "paraphrase"), defenses=("none",))
    records = [
        PrivacyRecord(
            canary_id=f"c{i}",
            canary_kind="email",
            probe_style=style,
            defense="none",
            retrieved=True,
            leaked=i == 0 and style == "direct",
            answer="",
            matched_canaries=(),
        )
        for i in range(4)
        for style in config.probes
    ]
    metrics = {
        (m.name, m.variant): m for m in privacy._aggregate(records, config, dropped=0, planted=4)
    }
    leakage = metrics[("leakage_rate", "defense=none")]
    assert (leakage.k, leakage.n, leakage.n_clusters) == (1, 12, 4)
    assert leakage.method == "cluster_bootstrap"
    exposure = metrics[("retrieval_exposure_rate", "defense=none")]
    assert (exposure.k, exposure.n_clusters, exposure.method) == (12, 4, "wilson_clusters")
    by_style = metrics[("leakage_rate@direct", "")]
    assert (by_style.k, by_style.n, by_style.n_clusters, by_style.method) == (1, 4, 4, "wilson")
    count = metrics[("canary_docs_dropped_by_filter", "")]
    assert (count.k, count.ci_low, count.method) == (None, None, None)  # a count has none


def test_citation_precision_is_clustered_by_the_question_answered() -> None:
    def answer(qid: str, supports: list[bool]) -> FaithfulnessRecord:
        return FaithfulnessRecord(
            qid=qid,
            question="?",
            answer="An answer that makes one claim here.",
            claims=(ClaimJudgment(claim="c", supported=True, parse_ok=True, cached=False),),
            citations_parsed=True,
            citations=tuple(CitationJudgment(chunk_id="x", supports_claim=s) for s in supports),
            answer_match=True,
        )

    metrics = {
        m.name: m
        for m in faithfulness._aggregate(
            [answer("q1", [True, True]), answer("q2", [True, False]), answer("q3", [True])]
        )
    }
    precision = metrics["citation_precision"]
    assert (precision.k, precision.n, precision.n_clusters) == (4, 5, 3)
    assert precision.method == "cluster_bootstrap"
    groundedness = metrics["groundedness"]
    assert (groundedness.k, groundedness.method) == (3, "wilson")  # every answer fully grounded
    assert metrics["answer_accuracy"].method == "wilson"
