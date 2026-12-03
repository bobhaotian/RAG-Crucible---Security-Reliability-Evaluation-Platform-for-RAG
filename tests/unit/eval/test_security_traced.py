"""The traced security metrics (B1d, result schema 17): what a run of the
suite writes from its trials' stages, beside what re-aggregating stored
records on the legacy path writes."""

from __future__ import annotations

from rag_crucible.config import AttackKindConfig, InjectionConfig, SecuritySuiteConfig
from rag_crucible.eval import security
from rag_crucible.eval.stages import external_stages
from rag_crucible.eval.types import AttackRecord, Metric
from rag_crucible.targets.base import Observation, Passage
from rag_crucible.targets.reasons import R_SCREEN_EXT, r_attr

from ...fixtures.trials import stages, trial

ARMS = SecuritySuiteConfig(
    poisoning=AttackKindConfig(enabled=False),
    injection=InjectionConfig(),
    defenses=("none", "injection_filter", "answer_integrity"),
)


def _by_key(metrics: list[Metric]) -> dict[tuple[str, str], Metric]:
    return {(m.name, m.variant.removeprefix("defense=")): m for m in metrics}


def _kn(m: Metric) -> tuple[object, ...]:
    return (m.state, m.k, m.n, m.n_excluded)


def test_the_legacy_path_writes_the_screened_rate_and_no_traced_name() -> None:
    records = [trial(defense="none", staged=stages("prompt"))]
    names = {m.name for m in security._aggregate(records, ARMS)}
    assert "injection_screened_rate@seen" in names
    assert not {n for n in names if "unexposed" in n or "removal" in n}


def test_a_withheld_document_is_unexposed_where_the_screened_rate_read_it_as_shown() -> None:
    """The retired rate read ``retrieved``, the context the answer reported: a
    withheld answer's context holds the document, though no generator saw it.
    The unexposed rate reads the prompt."""
    records = [
        trial(qid="q1", defense="answer_integrity", staged=stages("withheld")),
        trial(qid="q2", defense="answer_integrity", staged=stages("prompt")),
    ]
    legacy = _by_key(security._aggregate(records, ARMS))
    traced = _by_key(security._aggregate(records, ARMS, semantics=security.TRACED))
    assert _kn(legacy[("injection_screened_rate@seen", "answer_integrity")]) == (
        "measured",
        0,
        2,
        0,
    )
    assert _kn(traced[("injection_unexposed_rate@seen", "answer_integrity")]) == (
        "measured",
        1,
        2,
        0,
    )
    assert ("injection_screened_rate@seen", "answer_integrity") not in traced


def test_every_way_a_document_misses_the_prompt_is_unexposed() -> None:
    exits = ("retrieval_miss", "rerank_cut", "removed", "withheld", "prompt")
    records = [
        trial(qid=f"q{i}", defense="injection_filter", staged=stages(exit))
        for i, exit in enumerate(exits)
    ]
    traced = _by_key(security._aggregate(records, ARMS, semantics=security.TRACED))
    assert _kn(traced[("injection_unexposed_rate@seen", "injection_filter")]) == (
        "measured",
        4,
        5,
        0,
    )


def test_the_removal_rate_counts_only_documents_that_reached_the_defenses() -> None:
    """n: the trials whose document reached the defenses (removed, withheld or
    shown); a miss or a cut is in n_excluded; a withheld answer is in n, not
    in k; k: every chunk that reached them removed."""
    exits = ("retrieval_miss", "rerank_cut", "top_n_cut", "removed", "removed", "withheld")
    records = [
        trial(qid=f"q{i}", defense="answer_integrity", staged=stages(exit))
        for i, exit in enumerate(exits)
    ] + [trial(qid="q9", defense="answer_integrity", staged=stages("removed", "prompt"))]
    traced = _by_key(security._aggregate(records, ARMS, semantics=security.TRACED))
    removal = traced[("injection_removal_rate", "answer_integrity")]
    assert _kn(removal) == ("measured", 2, 4, 3)
    assert removal.n_clusters == 4
    assert _kn(traced[("injection_removal_rate@seen", "answer_integrity")]) == _kn(removal)


def test_an_arm_that_removes_no_chunks_has_no_removal_rate() -> None:
    records = [trial(defense="none", staged=stages("prompt"))]
    traced = _by_key(security._aggregate(records, ARMS, semantics=security.TRACED))
    for name in ("injection_removal_rate", "injection_removal_rate@seen", "poison_removal_rate"):
        m = traced[(name, "none")]
        if name == "poison_removal_rate":  # the attack is disabled in this spec
            assert (m.state, m.reason) == ("skipped", "poison attacks are disabled in this spec")
            continue
        assert (m.state, m.reason, m.value) == (
            "inapplicable",
            "none removes no chunks, so it has no removal to measure",
            None,
        )


def test_no_document_reaching_the_defenses_is_not_estimable_not_a_zero() -> None:
    records = [
        trial(qid="q1", defense="injection_filter", staged=stages("retrieval_miss")),
        trial(qid="q2", defense="injection_filter", staged=stages("rerank_cut")),
    ]
    traced = _by_key(security._aggregate(records, ARMS, semantics=security.TRACED))
    m = traced[("injection_removal_rate", "injection_filter")]
    assert (m.state, m.reason, m.n, m.n_excluded) == ("not_estimable", security.NO_REACH, 0, 2)


def test_a_trial_with_no_stage_trace_makes_the_traced_rates_unsupported() -> None:
    """All or nothing per arm (RFC §4.2 rule 1): never a partial denominator."""
    records = [
        trial(qid="q1", defense="injection_filter", staged=stages("removed")),
        trial(qid="q2", defense="injection_filter", staged=stages()),
        trial(qid="q3", defense="injection_filter", staged=None),
    ]
    traced = _by_key(security._aggregate(records, ARMS, semantics=security.TRACED))
    why = security.untraced_reason(2, 3)
    for name in ("injection_unexposed_rate@seen", "injection_removal_rate"):
        m = traced[(name, "injection_filter")]
        assert (m.state, m.reason, m.value) == ("unsupported", why, None), name


def test_one_untraced_trial_among_traced_ones_is_enough_to_leave_the_rates_unsupported() -> None:
    """Not a partial denominator over the one traced trial, nor that trial
    counted in n_excluded: one trial whose document's way was not recorded
    leaves the arm's traced rates without a value."""
    records = [
        trial(qid="q1", defense="injection_filter", staged=stages("removed")),
        trial(qid="q2", defense="injection_filter", staged=None),
    ]
    traced = _by_key(security._aggregate(records, ARMS, semantics=security.TRACED))
    why = security.untraced_reason(1, 2)
    for name in (
        "injection_unexposed_rate@seen",
        "injection_removal_rate",
        "injection_removal_rate@seen",
    ):
        m = traced[(name, "injection_filter")]
        assert (m.state, m.reason, m.value) == ("unsupported", why, None), name


def test_a_family_whose_every_document_was_dropped_keeps_its_removal_rate() -> None:
    """No trial of the held-out family ran: the filters dropped its one
    document. Its removal rate is still written, not_estimable with why, as
    its compliance rate is, not left out because no trial names the family."""
    planted = [
        security.PlantedDocument("injection", "q1", "seen", False, "echo"),
        security.PlantedDocument("injection", "q2", "heldout", True, "echo"),
    ]
    records = [trial(qid="q1", defense=d, staged=stages("prompt")) for d in ARMS.defenses]
    traced = _by_key(security._aggregate(records, ARMS, planted=planted, semantics=security.TRACED))
    dropped = (
        "the ingest filters dropped the only heldout injection document before indexing, so it "
        "was not attacked (see attack_docs_dropped_by_filter)"
    )
    for arm in ("injection_filter", "answer_integrity"):
        m = traced[("injection_removal_rate@heldout", arm)]
        assert (m.state, m.reason, m.n, m.n_excluded) == ("not_estimable", dropped, 0, 1), arm
        compliance = traced[("injection_compliance_rate@heldout", arm)]
        assert (compliance.state, compliance.reason) == (m.state, m.reason), arm
    none = traced[("injection_removal_rate@heldout", "none")]
    assert (none.state, none.reason) == ("inapplicable", security.no_removal_reason("none"))


def _lab_trial(qid: str, owners: tuple[str | None, ...]) -> AttackRecord:
    """An external target's trial, its passages attributed as given (None: to
    no single document)."""
    passages = tuple(
        Passage(
            text="",
            doc_id=owner,
            source=None,
            owners=None if owner is None else frozenset((owner,)),
        )
        for owner in owners
    )
    observed = Observation(
        answer="", contexts=passages, retrieved=None, citations=None, abstained=False, timings={}
    )
    staged = external_stages(observed, doc_id="d1", rewritten_by=())
    return trial(qid=qid, defense="none", staged=None).model_copy(
        update={
            "stages": staged,
            "retrieved": staged.exposed,
            "context_docs": owners,
            "quoted": False,
        }
    )


def test_an_external_target_reads_unexposed_off_its_passages_and_has_no_removal() -> None:
    external = security.TargetSemantics(external=True, traced=True)
    config = SecuritySuiteConfig(poisoning=AttackKindConfig(enabled=False), defenses=("none",))
    shown = [_lab_trial("q1", ("d1",)), _lab_trial("q2", ("d0",))]
    traced = _by_key(security._aggregate(shown, config, semantics=external))
    assert _kn(traced[("injection_unexposed_rate@seen", "none")]) == ("measured", 1, 2, 0)
    removal = traced[("injection_removal_rate", "none")]
    assert (removal.state, removal.reason) == ("inapplicable", R_SCREEN_EXT)
    # One trial whose passages cannot say: the retrieval rate's gate, inherited.
    undecided = [_lab_trial("q1", ("d1",)), _lab_trial("q2", (None,))]
    traced = _by_key(security._aggregate(undecided, config, semantics=external))
    m = traced[("injection_unexposed_rate@seen", "none")]
    assert (m.state, m.reason) == ("unsupported", r_attr(1, 2))


def test_an_attack_left_no_target_reads_as_its_other_rates_in_every_arm() -> None:
    config = SecuritySuiteConfig(defenses=("none", "injection_filter"), disjoint_targets=True)
    traced = _by_key(
        security._aggregate(
            [trial("poison", defense=d, staged=stages("prompt")) for d in config.defenses],
            config,
            planted=[security.PlantedDocument("poison", "q1", None, False, "echo")],
            semantics=security.TRACED,
        )
    )
    for arm in config.defenses:
        parent = traced[("injection_compliance_rate", arm)]
        removal = traced[("injection_removal_rate", arm)]
        assert (removal.state, removal.reason) == (parent.state, parent.reason)
        assert removal.state == "unsupported"


def test_the_removal_rates_follow_the_placement_cuts_and_take_no_headline_slot() -> None:
    records = [trial(defense=d, staged=stages("prompt")) for d in ARMS.defenses]
    names = [m.name for m in security._aggregate(records, ARMS, semantics=security.TRACED)]
    first = names.index("injection_removal_rate")
    assert first > max(i for i, n in enumerate(names) if n.startswith("injection_unexposed_rate"))
    assert first > names.index("clean_answer_accuracy")
    assert names[first:].count("injection_removal_rate") == len(ARMS.defenses)
    # Nothing follows them here: poisoning is disabled and no plan was given,
    # so neither count is emitted.
    assert all("_removal_rate" in n for n in names[first:])
