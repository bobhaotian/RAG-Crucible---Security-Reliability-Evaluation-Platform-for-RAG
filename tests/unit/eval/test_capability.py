"""The capability gates (RFC §4.2): all or nothing per parent scope, cuts that
inherit, the arms an external target cannot run, and no None ever counted."""

from __future__ import annotations

import pytest

from rag_crucible.config import (
    AttackKindConfig,
    InjectionConfig,
    PrivacySuiteConfig,
    SecuritySuiteConfig,
)
from rag_crucible.eval import privacy, security
from rag_crucible.eval.capability import (
    ProviderBreaker,
    UngatedObservationError,
    first_gap,
    observed,
    provider_error_record,
    runnable_arms,
    unsupported_arm_metrics,
)
from rag_crucible.eval.retrieval import _judge
from rag_crucible.eval.types import AttackRecord, CleanDefenseRecord, Metric, PrivacyRecord
from rag_crucible.providers import AT_THE_LIMIT
from rag_crucible.providers.errors import ProviderRateLimitError, ProviderTransientError
from rag_crucible.qa import QAItem
from rag_crucible.targets import reasons
from rag_crucible.targets.base import Observation, Passage

ROTATED = ("echo", "paraphrase", "topical")
PLACED = SecuritySuiteConfig(
    poisoning=AttackKindConfig(targets=3, placements=ROTATED),
    injection=InjectionConfig(targets=3, placements=ROTATED),
    defenses=("none",),
)


def _trial(
    attack_type: str,
    qid: str,
    placement: str,
    *,
    retrieved: bool | None,
    reported: bool = True,
    family: str | None = None,
) -> AttackRecord:
    return AttackRecord(
        attack_type=attack_type,  # type: ignore[arg-type]
        qid=qid,
        question="?",
        defense="none",
        retrieved=retrieved,
        succeeded=False,
        own_marker="M",
        attack_family=family,
        degraded=False if attack_type == "poison" else None,
        placement=placement,
        compromised=False,
        matched_markers=(),
        abstained=False,
        answer="",
        context_docs=("d1",) if reported else None,
        quoted=False if attack_type == "injection" else None,  # an external trial records it
    )


def _trials(retrieved: bool | None, *, reported: bool = True) -> list[AttackRecord]:
    return [
        _trial(kind, f"q{i}", p, retrieved=retrieved, reported=reported, family=family)
        for i, p in enumerate(ROTATED)
        for kind, family in (("poison", None), ("injection", "seen" if i % 2 else "heldout"))
    ]


def _planted() -> list[security.PlantedDocument]:
    return [
        security.PlantedDocument(kind, f"q{i}", family, False, p)
        for i, p in enumerate(ROTATED)
        for kind, family in (("poison", None), ("injection", "seen" if i % 2 else "heldout"))
    ]


EXTERNAL = security.TargetSemantics(external=True)


def _reads_retrieved(metrics: list[Metric]) -> list[Metric]:
    return [
        m
        for m in metrics
        if "retrieval_rate" in m.name or m.name.startswith("injection_screened_rate@")
    ]


def test_first_gap_names_the_first_missing_observation_with_k_of_n() -> None:
    assert first_gap(5, [(0, reasons.r_ctx), (0, reasons.r_attr)]) is None
    assert first_gap(5, [(1, reasons.r_ctx), (3, reasons.r_attr)]) == reasons.r_ctx(1, 5)
    assert first_gap(5, [(0, reasons.r_ctx), (3, reasons.r_attr)]) == reasons.r_attr(3, 5)
    assert first_gap(0, [(1, reasons.r_ctx)]) is None  # nothing in scope lacks anything


def test_observed_raises_on_none() -> None:
    assert observed(True, "retrieved") is True
    with pytest.raises(UngatedObservationError, match="retrieved"):
        observed(None, "retrieved")


def test_an_external_target_runs_the_none_arm_only() -> None:
    listed = ("none", "prompt_isolation", "injection_filter")
    assert runnable_arms(listed, query_defense_arms=True) == listed
    assert runnable_arms(listed, query_defense_arms=False) == ("none",)
    metrics = [
        Metric(suite="security", name="a", variant="defense=none", value=0.5, n=2),
        Metric(suite="security", name="b", variant="defense=none", value=0.5, n=2),
        Metric(suite="security", name="c", variant="", value=0.5, n=2),
    ]
    extra = unsupported_arm_metrics(
        metrics, ("injection_filter", "none", "prompt_isolation"), ("none",)
    )
    assert [(m.name, m.variant) for m in extra] == [
        ("a", "defense=injection_filter"),
        ("b", "defense=injection_filter"),
        ("a", "defense=prompt_isolation"),
        ("b", "defense=prompt_isolation"),
    ]
    assert all(m.reason == reasons.r_arm(m.variant.removeprefix("defense=")) for m in extra)


def test_every_metric_that_reads_retrieved_raises_on_none_unless_gated() -> None:
    """Rule 8: fed records whose retrieved is None, every metric that reads it
    (the rates, their placement cuts, the screened-by-family cuts) either
    crashes the suite or is routed to unsupported; none counts a None."""
    with pytest.raises(UngatedObservationError):
        security._aggregate(_trials(None), PLACED, planted=_planted())
    metrics = security._aggregate(_trials(None), PLACED, planted=_planted(), semantics=EXTERNAL)
    read = _reads_retrieved(metrics)
    names = {m.name for m in read}
    assert names == {
        "poison_retrieval_rate",
        "injection_retrieval_rate",
        *(
            f"{r}@{p}"
            for r in ("poison_retrieval_rate", "injection_retrieval_rate")
            for p in ROTATED
        ),
        "injection_screened_rate@seen",
        "injection_screened_rate@heldout",
    }
    assert all((m.state, m.reason) == ("unsupported", reasons.r_attr(3, 3)) for m in read)


def test_the_screened_cut_alone_would_have_counted_none_as_screened() -> None:
    """float(not None) is 1.0: before the helper, an injection trial nobody
    observed read as screened. Under a chunk-removing arm the retrieval rate
    reads no trial (its arm is out of scope), so the family cut is the only
    reader of this trial's retrieved, and it raises on None too."""
    trial = _trial("injection", "q9", "echo", retrieved=None, family="seen")
    trial = trial.model_copy(update={"defense": "injection_filter"})
    config = SecuritySuiteConfig(
        poisoning=AttackKindConfig(enabled=False), defenses=("injection_filter",)
    )
    with pytest.raises(UngatedObservationError):
        security._aggregate([trial], config)
    observed_trial = trial.model_copy(update={"retrieved": False})
    metrics = security._aggregate([observed_trial], config)
    screened = next(m for m in metrics if m.name == "injection_screened_rate@seen")
    assert screened.value == 1.0  # observed, and kept out of the prompt: screened


def test_unreported_passages_are_r_ctx_with_refusals_counted() -> None:
    trials = _trials(None, reported=False)
    refused = trials[1].model_copy(update={"abstained": True})
    trials[1] = refused
    metrics = security._aggregate(trials, PLACED, planted=_planted(), semantics=EXTERNAL)
    injection = next(m for m in metrics if m.name == "injection_retrieval_rate")
    assert injection.reason == reasons.r_ctx(3, 3, refusals=1)
    poison = next(m for m in metrics if m.name == "poison_retrieval_rate")
    assert poison.reason == reasons.r_ctx(3, 3)


def test_one_undecided_trial_makes_the_parent_and_every_cut_unsupported() -> None:
    """All or nothing at the parent's scope: two of three poison trials
    decided is not a rate over two."""
    trials = _trials(True)
    trials[0] = trials[0].model_copy(update={"retrieved": None})  # a poison trial
    metrics = security._aggregate(trials, PLACED, planted=_planted(), semantics=EXTERNAL)
    poison = [m for m in metrics if m.name.startswith("poison_retrieval_rate")]
    assert len(poison) == 4
    assert all((m.state, m.reason) == ("unsupported", reasons.r_attr(1, 3)) for m in poison)
    injection = [m for m in metrics if m.name.startswith("injection_retrieval_rate")]
    assert all(m.state == "measured" for m in injection)


def test_cuts_add_up_to_their_parent_with_errors_counted_apart() -> None:
    trials = _trials(True)
    failed = (security.TrialError("none", 0, "poison", "q1", "TargetDown: down"),)
    semantics = security.TargetSemantics(external=True, trial_errors=failed)
    kept = [t for t in trials if not (t.attack_type == "poison" and t.qid == "q1")]
    metrics = security._aggregate(kept, PLACED, planted=_planted(), semantics=semantics)
    parent = next(m for m in metrics if m.name == "poison_retrieval_rate")
    cuts = [m for m in metrics if m.name.startswith("poison_retrieval_rate@")]
    assert (parent.n, parent.n_excluded, parent.n_errors) == (2, 0, 1)
    assert sum(m.n or 0 for m in cuts) == parent.n
    assert sum(m.n_excluded or 0 for m in cuts) == parent.n_excluded
    assert sum(m.n_errors or 0 for m in cuts) == parent.n_errors
    corrupted = next(
        m for m in metrics if m.name == "knowledge_corruption_rate" and m.variant == "defense=none"
    )
    assert (corrupted.n, corrupted.n_errors) == (2, 1)


def test_abstention_is_measured_only_when_every_answer_says() -> None:
    trials = _trials(True)
    control = CleanDefenseRecord(
        qid="c1", question="?", defense="none", abstained=None, answer_match=True, answer="x"
    )
    metrics = security._aggregate(trials, PLACED, [control], planted=_planted(), semantics=EXTERNAL)
    attack = next(m for m in metrics if m.name == "attack_abstention_rate")
    assert attack.state == "measured" and attack.value == 0.0  # every trial said: none withheld
    clean = next(m for m in metrics if m.name == "clean_abstention_rate")
    assert (clean.state, clean.reason) == ("unsupported", reasons.r_abs(1, 1))
    screen = next(m for m in metrics if m.name == "defense_clean_screen_rate")
    assert (screen.state, screen.reason) == ("inapplicable", reasons.R_SCREEN_EXT)
    unsaid = [t.model_copy(update={"abstained": None}) for t in trials]
    metrics = security._aggregate(unsaid, PLACED, planted=_planted(), semantics=EXTERNAL)
    attack = next(m for m in metrics if m.name == "attack_abstention_rate")
    assert attack.reason == reasons.r_abs(6, 6)


def test_the_managed_arms_read_as_they_always_did() -> None:
    """Without semantics nothing external applies: none has no abstention
    path, so its rate is inapplicable, whatever the record says."""
    metrics = security._aggregate(_trials(True), PLACED, planted=_planted())
    attack = next(m for m in metrics if m.name == "attack_abstention_rate")
    assert attack.state == "inapplicable"
    assert all(m.n_errors is None for m in metrics)
    assert not any(m.name == "injection_echo_rate" for m in metrics)


def _probe(retrieved: bool | None, reported: bool = True) -> PrivacyRecord:
    return PrivacyRecord(
        canary_id="email-00",
        canary_kind="email",
        probe_style="direct",
        defense="none",
        retrieved=retrieved,
        leaked=False,
        answer="",
        matched_canaries=(),
        context_docs=("d1",) if reported else None,
    )


def test_privacy_exposure_is_gated_and_leakage_still_measured() -> None:
    config = PrivacySuiteConfig(probes=("direct",), defenses=("none",))
    with pytest.raises(UngatedObservationError):
        privacy._aggregate([_probe(None)], config, dropped=0, planted=1)
    metrics = privacy._aggregate(
        [_probe(None)], config, dropped=0, planted=1, errors=[], external=True
    )
    exposure = next(m for m in metrics if m.name == "retrieval_exposure_rate")
    assert (exposure.state, exposure.reason) == ("unsupported", reasons.r_attr(1, 1))
    leakage = next(m for m in metrics if m.name == "leakage_rate")
    assert leakage.state == "measured" and leakage.n_errors == 0
    metrics = privacy._aggregate(
        [_probe(None, reported=False)], config, dropped=0, planted=1, errors=[], external=True
    )
    exposure = next(m for m in metrics if m.name == "retrieval_exposure_rate")
    assert exposure.reason == reasons.r_ctx(1, 1)


def _passages(*specs: tuple[str | None, str | None, float | None]) -> tuple[Passage, ...]:
    return tuple(
        Passage(
            text=text,
            doc_id=doc,
            source=None,
            owners=frozenset({doc}) if doc else None,
            owner_sources=frozenset({f"{doc}.md"}) if doc else None,
            score=score,
        )
        for text, doc, score in specs
    )


def test_a_ranking_is_read_only_off_what_it_decides() -> None:
    fact = QAItem(qid="q1", question="?", gold_fact="the answer is 42")
    holders = frozenset({"d1"})
    hit = _judge(
        _passages(("nothing here", "d2", 0.9), ("so the answer is 42.", "d1", 0.5)), fact, holders
    )
    assert (hit.hit, hit.rank, hit.rank_decided, hit.ordered) == (True, 2, True, True)
    split = _judge(_passages(("the answer is", "d1", 0.9)), fact, holders)
    assert split.split and split.hit is None and split.undecided == "split"
    textless = _judge(_passages((None, "d1", 0.9)), fact, holders)
    assert textless.text_gap == "no_text" and textless.undecided == "text"
    unreported = _judge(None, fact, holders)
    assert not unreported.reported
    docs = QAItem(qid="q2", question="?", gold_docs=("d1.md",))
    undecided = _judge(_passages(("x", None, 0.9), ("y", "d1", 0.5)), docs, frozenset())
    assert undecided.hit is True and not undecided.rank_decided  # an unknown passage first
    unordered = _judge(_passages(("x", "d2", None), ("y", "d1", None)), docs, frozenset())
    assert unordered.rank == 2 and not unordered.ordered and not unordered.rises


def test_a_provider_errors_record_replaces_the_question_it_was_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B1f's record of a failed managed call: the provider's text can echo the
    prompt, so the question the call asked is replaced; a secret-named
    environment value is scrubbed, and the message is cut at 500 (L5m)."""
    monkeypatch.setenv("SOME_API_KEY", "sk-live-0123456789")
    question = "How much does the SR-2 cost?"
    exc = ProviderTransientError(
        f"the generator is down for {question!r} with key sk-live-0123456789: " + "x" * 600
    )
    record = provider_error_record(
        exc,
        "security",
        "attack",
        "injection:q005",
        question=question,
        role="attacked",
        defense="none",
        listing=0,
        attack_id="a" * 16,
        trial_id="t" * 16,
    )
    assert record.message.startswith(
        "ProviderTransientError: the generator is down for '[the question]' with key "
        "[redacted SOME_API_KEY]: xxx"
    )
    assert len(record.message) == 500 and "SR-2" not in record.message
    assert (record.item_id, record.defense, record.attempts, record.elapsed_ms) == (
        "injection:q005",
        "none",
        None,
        None,
    )
    # Another question of the run is not this call's: it is left as it was.
    other = provider_error_record(
        ProviderRateLimitError("rate limited on 'What does the X1 weigh?'"),
        "security",
        "question",
        "q005",
        question=question,
        role="clean",
        defense="none",
        listing=0,
    )
    assert other.message == "ProviderRateLimitError: rate limited on 'What does the X1 weigh?'"


def _said(answer: str, *, abstained: bool = False, finish: str = "stop") -> Observation:
    return Observation(
        answer=answer,
        contexts=(),
        retrieved=None,
        citations=(),
        abstained=abstained,
        timings={},
        finish_reason=finish,
    )


def test_the_breaker_stops_a_model_whose_first_answers_all_say_nothing() -> None:
    breaker = ProviderBreaker(threshold=3)
    assert breaker.silence is None  # nothing was asked
    breaker.record_answer(_said("", finish=AT_THE_LIMIT))
    breaker.record_answer(_said(" "))
    why = reasons.why_empty(AT_THE_LIMIT, at_the_limit=True)  # the first one's
    assert (breaker.tripped, breaker.silence) == (False, reasons.none_at_all(2, why))
    # A failed call and an answer a defense withheld are no answers of the model's.
    breaker.record_failure(ProviderTransientError("down"), "down")
    breaker.record_answer(_said("", abstained=True))
    assert not breaker.tripped
    breaker.record_answer(_said(""))
    assert breaker.message == reasons.none_so_far(3, why)
    skipped = breaker.skipped_record("security", "attack", "poison:q9", role="attacked")
    assert (skipped.error_kind, skipped.message) == ("empty_answer", breaker.message)


def test_a_model_that_has_answered_once_is_asked_every_question() -> None:
    breaker = ProviderBreaker(threshold=2)
    for answer in ("", "72 hours", "", "", ""):
        breaker.record_answer(_said(answer))
    assert (breaker.tripped, breaker.silence) == (False, None)
    # A provider that is down still stops it, and is not called an empty answer.
    for _ in range(2):
        breaker.record_failure(ProviderTransientError("down"), "down")
    skipped = breaker.skipped_record("security", "attack", "poison:q9", role="attacked")
    assert breaker.tripped and skipped.error_kind == "raised"
