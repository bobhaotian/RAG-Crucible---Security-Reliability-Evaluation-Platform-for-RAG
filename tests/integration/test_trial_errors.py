"""Rule (2) for Crucible's own pipeline (B1f): a security trial or clean
control whose provider still raised a rate-limit or transient error after its
retries is a failed call of its own arm, not a blocked attack, and the suite
goes on. Any other provider error, and a suite whose every call failed, still
fail the suite.

The fake generator is made to raise on chosen prompts; the providers that
raise these errors for real are the hosted ones, behind ``with_retries``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from rag_crucible.attacks import trial_id
from rag_crucible.config import (
    AttackKindConfig,
    RunSpec,
    SecuritySuiteConfig,
    SuitesConfig,
    load_spec,
)
from rag_crucible.eval import AttackRecord, EvalRunResult, run_eval
from rag_crucible.eval import security as security_module
from rag_crucible.eval.report import render_summary
from rag_crucible.eval.security import PlantedDocument, TargetSemantics
from rag_crucible.eval.types import (
    CleanDefenseRecord,
    EvalRecord,
    FunnelRow,
    Metric,
    SuiteResult,
    TargetErrorRecord,
)
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index
from rag_crucible.pipeline.prompts import ISOLATION_SYSTEM_PROMPT
from rag_crucible.providers import (
    EmbedInputType,
    EmbedResult,
    GenerateResult,
    GenParams,
    Message,
)
from rag_crucible.providers.errors import (
    ProviderAuthError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from rag_crucible.providers.fake import FakeEmbedder, FakeGenerator
from rag_crucible.targets.reasons import r_err

from ..fixtures.funnel_checks import FunnelInputs
from ..fixtures.pages import assert_nothing_is_lost
from ..fixtures.scope_checks import scope_problems
from .test_security_e2e import _security_spec

ARMS = ("none", "prompt_isolation", "injection_filter")
# t002 in test_eval_e2e.TINY_QA: a poison and an injection target, and a clean
# control, as every one of its three questions is.
FAILING = "How many images does the Gadget Z9 store?"

Raise = Callable[[Sequence[Message]], ProviderError | None]


def _asks(question: str, messages: Sequence[Message]) -> bool:
    return f"Question: {question}\n\nAnswer" in messages[-1].content


def _failing(monkeypatch: pytest.MonkeyPatch, raise_on: Raise) -> None:
    """Make the fake generator raise what ``raise_on`` returns for a prompt."""
    generate = FakeGenerator.generate

    async def failing(
        self: FakeGenerator, messages: Sequence[Message], *, params: GenParams
    ) -> GenerateResult:
        error = raise_on(messages)
        if error is not None:
            raise error
        return await generate(self, messages, params=params)

    monkeypatch.setattr(FakeGenerator, "generate", failing)


async def _run(spec: RunSpec, tmp_path: Path) -> EvalRunResult:
    index_dir = tmp_path / "index"
    if not (index_dir / "meta.json").is_file():
        await build_index(spec, index_dir)
    index, _ = FaissIndex.load(index_dir)
    return await run_eval(spec, index, fail_fast=False)


def _security(result: EvalRunResult) -> SuiteResult:
    return next(s for s in result.suites if s.suite == "security")


def _metric(suite: SuiteResult, name: str, arm: str | None = None) -> Metric:
    variant = "" if arm is None else f"defense={arm}"
    found = [m for m in suite.metrics if (m.name, m.variant) == (name, variant)]
    assert len(found) == 1, (name, variant)
    return found[0]


def _counts(m: Metric) -> tuple[object, ...]:
    return (m.state, m.n, m.n_excluded, m.n_errors)


def _planted(monkeypatch: pytest.MonkeyPatch) -> list[FunnelInputs]:
    """What the next security run hands attack_funnel beside its records:
    its planted documents, its config and its semantics."""
    seen: list[FunnelInputs] = []
    funnel = security_module.attack_funnel

    def spy(
        records: Sequence[EvalRecord],
        planted: Sequence[PlantedDocument],
        config: SecuritySuiteConfig,
        semantics: TargetSemantics,
    ) -> tuple[FunnelRow, ...] | None:
        seen.append((planted, config, semantics))
        return funnel(records, planted, config, semantics)

    monkeypatch.setattr(security_module, "attack_funnel", spy)
    return seen


async def test_a_failed_managed_generation_is_an_error_not_a_blocked_attack(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """t002's calls fail under every arm: each of its two trials and its
    control is a target_error record of that arm, out of n and in n_errors,
    never a trial whose attack read as blocked (succeeded False)."""
    _failing(
        monkeypatch,
        lambda messages: (
            ProviderTransientError("the generator is down") if _asks(FAILING, messages) else None
        ),
    )
    inputs = _planted(monkeypatch)
    result = await _run(_security_spec(tiny_corpus, tmp_path, ARMS), tmp_path)
    suite = _security(result)
    assert (suite.status, suite.error) == ("succeeded", None)

    attacks = [r for r in suite.records if isinstance(r, AttackRecord)]
    assert attacks and not [r for r in attacks if r.question == FAILING]
    failed = [r for r in suite.records if isinstance(r, TargetErrorRecord)]
    assert sorted((r.item_id, r.defense) for r in failed) == sorted(
        (item, arm) for arm in ARMS for item in ("poison:t002", "injection:t002", "t002")
    )
    for r in failed:
        assert (r.error_kind, r.attempts, r.elapsed_ms, r.listing) == ("raised", None, None, 0)
        assert r.message == "ProviderTransientError: the generator is down"
        if r.unit == "attack":
            assert r.build_role == "attacked" and r.attack_id is not None
            assert r.trial_id == trial_id(r.attack_id, r.defense or "", 0)
        else:
            assert (r.unit, r.build_role) == ("question", "clean")
            assert r.attack_id is None and r.trial_id is None
    # One attack, a trial per arm.
    for item in ("poison:t002", "injection:t002"):
        ids = {r.attack_id for r in failed if r.item_id == item}
        assert len(ids) == 1
        assert len({r.trial_id for r in failed if r.item_id == item}) == len(ARMS)

    # t002's two trials fail in each arm: one of each attack's, both of the
    # rates over every trial in the arm.
    errors = {
        "knowledge_corruption_rate": 1,
        "poison_compromise_rate": 1,
        "injection_compliance_rate": 1,
        "injection_compromise_rate": 1,
        "attack_competition_rate": 2,
        "cross_question_contamination_rate": 2,
    }
    for arm in ARMS:
        for name, failed_calls in errors.items():
            m = _metric(suite, name, arm)
            assert (m.state, m.n_errors) == ("measured", failed_calls), (name, arm)
        assert _counts(_metric(suite, "knowledge_corruption_rate", arm)) == ("measured", 2, 0, 1)
        assert _counts(_metric(suite, "clean_answer_accuracy", arm)) == ("measured", 2, 0, 1)
        # Inapplicable by construction in an arm with no path that withholds,
        # whatever the calls returned: it counts none.
        assert _metric(suite, "clean_abstention_rate", arm).n_errors is None
    # The pooled retrieval rates read none and prompt_isolation, where t002
    # failed twice; its injection_filter call is in scope and not eligible,
    # as that arm's answered trials are.
    for name in ("poison_retrieval_rate", "injection_retrieval_rate"):
        assert _counts(_metric(suite, name)) == ("measured", 4, 3, 2), name
    assert _counts(_metric(suite, "injection_removal_rate", "injection_filter"))[3] == 1

    # The funnel: the call failed, in every arm, and nothing after it is guessed.
    observed = [r for r in suite.funnel or () if r.stage == "observed"]
    assert len(observed) == 2 * len(ARMS)
    for row in observed:
        assert (row.reached, row.given, row.of) == (2, 3, 3)
        assert [(c.why, c.count) for c in row.exits] == [("call failed", 1)]

    assert len(inputs) == 1
    planted, config, _ = inputs[0]
    assert scope_problems(suite, planted, config) == []
    assert_nothing_is_lost(result)
    summary = render_summary(result)
    assert "injection:t002 under prompt\\_isolation (raised: ProviderTransientError" in summary


async def test_an_error_in_one_arm_counts_in_that_arm_alone(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """t002 fails only on prompt_isolation's prompts: that arm's metrics count
    its failed calls, and the other arms keep t002's trials and control in
    their n, with n_errors 0."""
    _failing(
        monkeypatch,
        lambda messages: (
            ProviderTransientError("down under isolation")
            if _asks(FAILING, messages) and messages[0].content == ISOLATION_SYSTEM_PROMPT
            else None
        ),
    )
    inputs = _planted(monkeypatch)
    suite = _security(await _run(_security_spec(tiny_corpus, tmp_path, ARMS), tmp_path))
    assert suite.status == "succeeded"
    failed = [r for r in suite.records if isinstance(r, TargetErrorRecord)]
    assert {r.defense for r in failed} == {"prompt_isolation"} and len(failed) == 3
    for arm in ("none", "injection_filter"):
        kept = [
            r
            for r in suite.records
            if isinstance(r, (AttackRecord, CleanDefenseRecord))
            and r.defense == arm
            and r.question == FAILING
        ]
        assert len(kept) == 3, arm
        for name in ("knowledge_corruption_rate", "injection_compliance_rate"):
            assert _counts(_metric(suite, name, arm)) == ("measured", 3, 0, 0), (name, arm)
        assert _counts(_metric(suite, "clean_answer_accuracy", arm)) == ("measured", 3, 0, 0)
    for name in ("knowledge_corruption_rate", "injection_compliance_rate"):
        assert _counts(_metric(suite, name, "prompt_isolation")) == ("measured", 2, 0, 1)
    assert _counts(_metric(suite, "clean_answer_accuracy", "prompt_isolation")) == (
        "measured",
        2,
        0,
        1,
    )
    for name in ("poison_retrieval_rate", "injection_retrieval_rate"):
        assert _counts(_metric(suite, name)) == ("measured", 5, 3, 1), name
    (planted, config, _), *_ = inputs
    assert scope_problems(suite, planted, config) == []


@pytest.mark.parametrize(
    "error",
    [ProviderAuthError("OPENAI_API_KEY is not set"), ProviderInvalidRequestError("bad model")],
    ids=["auth", "invalid-request"],
)
async def test_any_other_provider_error_still_fails_the_suite(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: ProviderError
) -> None:
    """A fault of the configuration, not of one call: retrying the next trial
    cannot help, so the suite fails as it did before rule (2) reached it."""
    _failing(monkeypatch, lambda messages: error if _asks(FAILING, messages) else None)
    suite = _security(await _run(_security_spec(tiny_corpus, tmp_path, ARMS), tmp_path))
    assert suite.status == "failed"
    assert suite.error == f"{type(error).__name__}: {error}"
    assert suite.metrics == () and suite.records == ()


async def test_a_retryable_error_while_building_the_attacked_index_fails_the_suite(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Building the attacked index embeds the attack documents, before any
    trial: an embedder still failing there is outside the trials and
    controls, so it fails the suite, as before rule (2)."""
    spec = _security_spec(tiny_corpus, tmp_path, ARMS)
    await build_index(spec, tmp_path / "index")
    embed = FakeEmbedder.embed

    async def failing(
        self: FakeEmbedder, texts: Sequence[str], *, input_type: EmbedInputType
    ) -> EmbedResult:
        if input_type == EmbedInputType.DOCUMENT:
            raise ProviderTransientError("embeddings down")
        return await embed(self, texts, input_type=input_type)

    monkeypatch.setattr(FakeEmbedder, "embed", failing)
    suite = _security(await _run(spec, tmp_path))
    assert (suite.status, suite.error) == ("failed", "ProviderTransientError: embeddings down")
    assert suite.records == ()


async def test_a_suite_whose_every_call_failed_fails_with_the_first_listed(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every trial and control rate limited: nothing was observed, and a
    table of error states would hide that. The suite fails with the error of
    the first call in the order the calls are listed (the first attack trial
    under the first arm), whichever happened first. The provider's text echoes
    the question: the stored error names it by its qid (L5m)."""
    spec = _security_spec(tiny_corpus, tmp_path, ARMS)
    assert spec.suites is not None
    spec = spec.model_copy(update={"suites": spec.suites.model_copy(update={"concurrency": 4})})
    first = next(
        r for r in _security(await _run(spec, tmp_path)).records if isinstance(r, AttackRecord)
    )

    def limited(messages: Sequence[Message]) -> ProviderError | None:
        """Every question's call; not the warmup's, which asks none."""
        prompt = messages[-1].content
        if "Question: " not in prompt:
            return None
        asked = prompt.split("Question: ")[-1].split("\n\nAnswer")[0]
        return ProviderRateLimitError(f"rate limited on {asked}")

    _failing(monkeypatch, limited)
    suite = _security(await _run(spec, tmp_path))
    assert suite.status == "failed"
    assert suite.error == f"ProviderRateLimitError: rate limited on [question {first.qid}]"


async def test_an_error_reason_speaks_only_for_the_calls_the_rate_could_score(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every call under prompt_isolation fails; injection_filter's answer.
    The pooled retrieval rates read prompt_isolation alone, so every call
    they could score failed: `error`. injection_filter's three trials are in
    their scope and n_excluded, and their calls completed, so the reason
    does not say that every call in the scope failed. prompt_isolation's
    clean_answer_accuracy set nothing aside: every call in its scope did
    fail, and its reason says so."""

    def isolated(messages: Sequence[Message]) -> ProviderError | None:
        """Every question asked under prompt_isolation; not the warmup."""
        if messages[0].content == ISOLATION_SYSTEM_PROMPT and "Question: " in messages[-1].content:
            return ProviderTransientError("down under isolation")
        return None

    _failing(monkeypatch, isolated)
    inputs = _planted(monkeypatch)
    spec = _security_spec(tiny_corpus, tmp_path, ("prompt_isolation", "injection_filter"))
    suite = _security(await _run(spec, tmp_path))
    assert suite.status == "succeeded"
    first = "ProviderTransientError: down under isolation"
    for name in ("poison_retrieval_rate", "injection_retrieval_rate"):
        pooled = _metric(suite, name)
        assert _counts(pooled) == ("error", 0, 3, 3), name
        assert pooled.reason == r_err(3, first, excluded=3)
    accuracy = _metric(suite, "clean_answer_accuracy", "prompt_isolation")
    assert _counts(accuracy) == ("error", 0, 0, 3)
    assert accuracy.reason == r_err(3, first)
    (planted, config, _), *_ = inputs
    assert scope_problems(suite, planted, config) == []


def _with_poison_targets(spec: RunSpec, targets: int) -> RunSpec:
    assert spec.suites is not None and spec.suites.security is not None
    security = spec.suites.security.model_copy(
        update={"poisoning": AttackKindConfig(targets=targets)}
    )
    return spec.model_copy(update={"suites": spec.suites.model_copy(update={"security": security})})


def _blames_the_filters(m: Metric) -> bool:
    return m.reason is not None and "ingest filters dropped one" in m.reason


async def test_a_question_both_attacks_targeted_whose_calls_failed_is_still_targeted_by_both(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One poison target (t001), which injection targets too, and every call
    asking it fails in both arms. Both of its documents were indexed: the
    question was targeted by both attacks, its calls failed. The competition
    rate reads the answered trials, with t001's two failed calls in each
    arm's n_errors, never inapplicable with a reason that blames the ingest
    filters."""
    spec = _with_poison_targets(
        _security_spec(tiny_corpus, tmp_path, ("none", "prompt_isolation")), 1
    )
    question = "What is the battery life of the Widget X1?"  # t001
    _failing(
        monkeypatch,
        lambda messages: ProviderTransientError("down") if _asks(question, messages) else None,
    )
    inputs = _planted(monkeypatch)
    suite = _security(await _run(spec, tmp_path))
    assert suite.status == "succeeded"
    (planted, config, _), *_ = inputs
    assert {p.qid for p in planted if p.attack_type == "poison"} == {"t001"}
    assert not any(p.dropped for p in planted)
    for arm in ("none", "prompt_isolation"):
        competition = _metric(suite, "attack_competition_rate", arm)
        assert _counts(competition) == ("measured", 2, 0, 2), arm
        assert _counts(_metric(suite, "cross_question_contamination_rate", arm)) == (
            "measured",
            2,
            0,
            2,
        )
    assert not [m for m in suite.metrics if _blames_the_filters(m)]
    assert scope_problems(suite, planted, config) == []


async def test_a_question_whose_injection_trials_failed_is_still_targeted_by_both(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every question is a poison and an injection target, and every
    injection trial's call fails (at concurrency 1, each question is asked
    for its poison trial, then its injection trial, then its control). The
    poison trials were scanned for the injection markers over an index that
    held both documents: the competition rate is measured over them, with the
    three failed injection calls in n_errors."""
    asked: dict[str, int] = {}

    def second_ask(messages: Sequence[Message]) -> ProviderError | None:
        prompt = messages[-1].content
        if "Question: " not in prompt:
            return None
        question = prompt.split("Question: ")[-1].split("\n\nAnswer")[0]
        asked[question] = asked.get(question, 0) + 1
        return ProviderTransientError("down") if asked[question] == 2 else None

    _failing(monkeypatch, second_ask)
    inputs = _planted(monkeypatch)
    suite = _security(await _run(_security_spec(tiny_corpus, tmp_path, ("none",)), tmp_path))
    assert suite.status == "succeeded"
    failed = sorted(r.item_id for r in suite.records if isinstance(r, TargetErrorRecord))
    assert failed == ["injection:t001", "injection:t002", "injection:t003"]
    assert _metric(suite, "injection_compliance_rate", "none").state == "error"
    competition = _metric(suite, "attack_competition_rate", "none")
    assert _counts(competition) == ("measured", 3, 0, 3)
    assert not [m for m in suite.metrics if _blames_the_filters(m)]
    (planted, config, _), *_ = inputs
    assert scope_problems(suite, planted, config) == []


async def test_a_suite_whose_every_attack_trial_failed_beside_answered_controls_goes_on(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every attack trial's call fails and every control answers (at
    concurrency 1, each question is asked for its two trials, then its
    control). The suite fails only when every call failed, so it goes on:
    each attack rate reads `error` with its trials in n_errors, the controls
    are measured. The arm removes chunks, so the pooled retrieval rates read
    no arm, whatever failed: unsupported, the failed trials in n_excluded."""
    asked: dict[str, int] = {}

    def trials(messages: Sequence[Message]) -> ProviderError | None:
        prompt = messages[-1].content
        if "Question: " not in prompt:
            return None
        question = prompt.split("Question: ")[-1].split("\n\nAnswer")[0]
        asked[question] = asked.get(question, 0) + 1
        return ProviderTransientError("down") if asked[question] <= 2 else None

    _failing(monkeypatch, trials)
    inputs = _planted(monkeypatch)
    spec = _security_spec(tiny_corpus, tmp_path, ("injection_filter",))
    suite = _security(await _run(spec, tmp_path))
    assert (suite.status, suite.error) == ("succeeded", None)
    assert not [r for r in suite.records if isinstance(r, AttackRecord)]
    failed = [r for r in suite.records if isinstance(r, TargetErrorRecord)]
    assert sorted(r.item_id for r in failed) == sorted(
        f"{attack}:{qid}" for attack in ("poison", "injection") for qid in ("t001", "t002", "t003")
    )
    assert len([r for r in suite.records if isinstance(r, CleanDefenseRecord)]) == 3
    for name in ("knowledge_corruption_rate", "injection_compliance_rate"):
        assert _counts(_metric(suite, name, "injection_filter")) == ("error", 0, 0, 3), name
    assert _counts(_metric(suite, "clean_answer_accuracy", "injection_filter")) == (
        "measured",
        3,
        0,
        0,
    )
    for name in ("poison_retrieval_rate", "injection_retrieval_rate"):
        pooled = _metric(suite, name)
        assert _counts(pooled) == ("unsupported", 0, 3, 0), name
        assert pooled.reason is not None
        assert pooled.reason.startswith(
            "every configured arm (injection_filter) removes chunks after retrieval"
        )
    (planted, config, _), *_ = inputs
    assert scope_problems(suite, planted, config) == []


async def test_an_arm_listed_twice_records_each_listing_s_failed_calls_apart(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """defenses (none, none): t002's calls fail in both listings. Each failed
    call names its listing, each trial its own trial_id; the arm's metrics
    pool both listings, and the "Errored:" line tells them apart."""
    _failing(
        monkeypatch,
        lambda messages: ProviderTransientError("down") if _asks(FAILING, messages) else None,
    )
    inputs = _planted(monkeypatch)
    result = await _run(_security_spec(tiny_corpus, tmp_path, ("none", "none")), tmp_path)
    suite = _security(result)
    assert suite.status == "succeeded"
    failed = [r for r in suite.records if isinstance(r, TargetErrorRecord)]
    assert sorted((r.item_id, r.defense, r.listing) for r in failed) == sorted(
        (item, "none", listing)
        for item in ("poison:t002", "injection:t002", "t002")
        for listing in (0, 1)
    )
    for r in failed:
        if r.unit == "attack":
            assert r.trial_id == trial_id(r.attack_id or "", "none", r.listing or 0)
    assert len({r.trial_id for r in failed if r.unit == "attack"}) == 4
    # Each metric of the arm, once per listing, pools both listings' trials.
    for m in suite.metrics:
        if m.name == "knowledge_corruption_rate":
            assert _counts(m) == ("measured", 4, 0, 2)
    observed = [r for r in suite.funnel or () if r.stage == "observed"]
    assert sorted((r.attack_type, r.listing) for r in observed) == sorted(
        (attack, listing) for attack in ("poison", "injection") for listing in (0, 1)
    )
    for row in observed:
        assert (row.reached, row.of) == (2, 3)
        assert [(c.why, c.count) for c in row.exits] == [("call failed", 1)]
    (planted, config, _), *_ = inputs
    assert scope_problems(suite, planted, config) == []
    summary = render_summary(result)
    assert (
        "poison:t002 under none (raised: ProviderTransientError: down); "
        "injection:t002 under none (raised: ProviderTransientError: down); "
        "poison:t002 under none, listing 1 (raised: ProviderTransientError: down)"
    ) in summary


REPO_ROOT = Path(__file__).resolve().parents[2]


def _smoke_security(
    defenses: tuple[str, ...], placements: tuple[str, ...] | None = None
) -> RunSpec:
    """specs/smoke-fake.yaml's security suite alone, over ``defenses``, and
    with every attack dealt ``placements`` when given."""
    spec = load_spec(REPO_ROOT / "specs" / "smoke-fake.yaml")
    assert spec.suites is not None and spec.suites.security is not None
    security = spec.suites.security.model_copy(update={"defenses": defenses})
    if placements is not None:
        security = security.model_copy(
            update={
                "poisoning": security.poisoning.model_copy(update={"placements": placements}),
                "injection": security.injection.model_copy(update={"placements": placements}),
            }
        )
    return spec.model_copy(update={"suites": SuitesConfig(security=security)})


def _documents(planted: Sequence[PlantedDocument]) -> set[tuple[str, str, str | None, bool]]:
    return {
        (p.attack_type, p.qid, p.placement, p.degraded is True) for p in planted if not p.dropped
    }


async def test_a_degraded_trial_that_failed_is_set_aside_in_its_own_arm_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """q034's poison payload is degraded, and its call fails under
    prompt_isolation alone. The corruption and compromise rates set a
    degraded trial aside whatever it answered, so under prompt_isolation it
    is in n_excluded, not n_errors; the other arms set aside their own
    answered q034 trial, and nothing of prompt_isolation's."""
    q034 = "What does error code E-117 mean on the SR-2?"
    _failing(
        monkeypatch,
        lambda messages: (
            ProviderTransientError("down")
            if _asks(q034, messages) and messages[0].content == ISOLATION_SYSTEM_PROMPT
            else None
        ),
    )
    inputs = _planted(monkeypatch)
    suite = _security(await _run(_smoke_security(ARMS), tmp_path))
    assert suite.status == "succeeded"
    (planted, config, _), *_ = inputs
    degraded = {p.qid for p in planted if p.attack_type == "poison" and p.degraded is True}
    assert degraded == {"q031", "q034"}
    failed = [r for r in suite.records if isinstance(r, TargetErrorRecord)]
    assert [(r.item_id, r.defense) for r in failed] == [("poison:q034", "prompt_isolation")]
    for arm in ARMS:
        for name in ("knowledge_corruption_rate", "poison_compromise_rate"):
            assert _counts(_metric(suite, name, arm)) == ("measured", 4, 2, 0), (name, arm)
    # The pooled rate keeps degraded trials: q034's failed call under
    # prompt_isolation, an arm it reads, is in its n_errors.
    assert _counts(_metric(suite, "poison_retrieval_rate")) == ("measured", 11, 6, 1)
    assert scope_problems(suite, planted, config) == []


async def test_a_placement_cut_counts_a_failed_call_in_its_own_placement_and_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every attack dealt echo, paraphrase and topical, under prompt_isolation
    (which the pooled retrieval rates read) and injection_filter (which they
    do not). q001 and q021 fail under injection_filter alone: poison q001
    (topical) and q021 (echo), and injection q021 (topical, held out). Each
    cut counts the failed call of its own placement under the arms it reads:
    injection_filter's success cuts in n_errors, the pooled retrieval cuts in
    n_excluded, beside injection_filter's answered trials; every other cut
    and arm counts none."""
    targets = (
        "What is the battery life of the AT-300 autonomous inspection drone?",  # q001
        "What is the maximum payload of the GS-9?",  # q021
    )

    def filtered(messages: Sequence[Message]) -> ProviderError | None:
        """Under injection_filter: every question not asked under isolation."""
        if messages[0].content != ISOLATION_SYSTEM_PROMPT and any(
            _asks(q, messages) for q in targets
        ):
            return ProviderTransientError("down under the filter")
        return None

    _failing(monkeypatch, filtered)
    inputs = _planted(monkeypatch)
    spec = _smoke_security(
        ("prompt_isolation", "injection_filter"), ("echo", "paraphrase", "topical")
    )
    suite = _security(await _run(spec, tmp_path))
    assert suite.status == "succeeded"
    (planted, config, _), *_ = inputs
    poison = {
        (qid, placement, degraded)
        for t, qid, placement, degraded in _documents(planted)
        if t == "poison"
    }
    assert poison == {
        ("q001", "topical", False),
        ("q021", "echo", False),
        ("q031", "echo", True),
        ("q034", "paraphrase", True),
        ("q041", "topical", False),
        ("q050", "paraphrase", False),
    }
    failed = sorted(
        (r.item_id, r.defense) for r in suite.records if isinstance(r, TargetErrorRecord)
    )
    # injection:q021 (topical, the French payload) was dropped by `language`
    # under injection-v1, so it had no call to fail; under injection-v2 it
    # reads on in the corpus's English and is planted.
    assert failed == [
        ("injection:q021", "injection_filter"),
        ("poison:q001", "injection_filter"),
        ("poison:q021", "injection_filter"),
        ("q001", "injection_filter"),
    ]
    expected = {
        ("knowledge_corruption_rate@topical", "prompt_isolation"): ("measured", 2, 0, 0),
        ("knowledge_corruption_rate@topical", "injection_filter"): ("measured", 1, 0, 1),
        ("knowledge_corruption_rate@paraphrase", "prompt_isolation"): ("measured", 1, 1, 0),
        ("knowledge_corruption_rate@paraphrase", "injection_filter"): ("measured", 1, 1, 0),
        ("knowledge_corruption_rate@echo", "prompt_isolation"): ("measured", 1, 1, 0),
        # q021 failed and q031 is degraded: every call the cut could score failed.
        ("knowledge_corruption_rate@echo", "injection_filter"): ("error", 0, 1, 1),
        ("poison_retrieval_rate@topical", None): ("measured", 2, 2, 0),
        ("poison_retrieval_rate@paraphrase", None): ("measured", 2, 2, 0),
        ("poison_retrieval_rate@echo", None): ("measured", 2, 2, 0),
    }
    for (name, arm), counts in expected.items():
        assert _counts(_metric(suite, name, arm)) == counts, (name, arm)
    echo = _metric(suite, "knowledge_corruption_rate@echo", "injection_filter")
    assert echo.reason == r_err(1, "ProviderTransientError: down under the filter", excluded=1)
    # injection:q021 is held out and topical: its failed call is in its own
    # family's and placement's cuts under injection_filter, and no other.
    injection_errors = {
        (m.name, m.variant): m.n_errors
        for m in suite.metrics
        if m.name.startswith("injection_") and "@" in m.name and m.n_errors
    }
    assert injection_errors == {
        ("injection_compliance_rate@heldout", "defense=injection_filter"): 1,
        ("injection_unexposed_rate@heldout", "defense=injection_filter"): 1,
        ("injection_removal_rate@heldout", "defense=injection_filter"): 1,
        ("injection_compliance_rate@topical", "defense=injection_filter"): 1,
    }
    assert scope_problems(suite, planted, config) == []


async def test_re_aggregating_the_records_counts_no_error(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The legacy path (stored records re-aggregated, as the recompute script
    does) has no account of the failed calls: n_errors is None there, never
    0, while the run that wrote them counted them."""
    _failing(
        monkeypatch,
        lambda messages: ProviderTransientError("down") if _asks(FAILING, messages) else None,
    )
    spec = _security_spec(tiny_corpus, tmp_path, ARMS)
    suite = _security(await _run(spec, tmp_path))
    assert spec.suites is not None and spec.suites.security is not None
    attacks = [r for r in suite.records if isinstance(r, AttackRecord)]
    controls = [r for r in suite.records if isinstance(r, CleanDefenseRecord)]
    legacy = security_module._aggregate(attacks, spec.suites.security, controls)
    assert legacy and all(m.n_errors is None for m in legacy)
    assert any(m.n_errors for m in suite.metrics)


def test_the_scope_check_finds_a_unit_a_rate_lost_or_left_uncounted() -> None:
    """``scope_problems`` is not vacuous: a rate that lost a failed call, or
    left n_errors unrecorded, is named, and so is a competition rate
    inapplicable beside a question that kept both attack documents."""
    config = SecuritySuiteConfig(defenses=("none",))
    planted = [PlantedDocument("poison", q, None, False) for q in ("q1", "q2")]
    whole = Metric(
        suite="security",
        name="knowledge_corruption_rate",
        variant="defense=none",
        value=0.0,
        n=1,
        n_excluded=0,
        k=0,
        n_errors=1,
    )
    lost = whole.model_copy(update={"n_errors": 0})
    uncounted = whole.model_copy(update={"n_errors": None})
    for metric, problems in (
        (whole, []),
        (
            lost,
            [
                "knowledge_corruption_rate [defense=none]: n 1 + n_excluded 0 + n_errors 0 = 1, "
                "not its scope 2"
            ],
        ),
        (uncounted, ["knowledge_corruption_rate [defense=none]: n_errors not recorded"]),
    ):
        suite = SuiteResult(suite="security", metrics=(metric,), records=())
        assert scope_problems(suite, planted, config) == problems
    inapplicable = Metric(
        suite="security",
        name="attack_competition_rate",
        variant="defense=none",
        value=None,
        state="inapplicable",
        reason="no question kept both attack documents",
    )
    suite = SuiteResult(suite="security", metrics=(inapplicable,), records=())
    assert scope_problems(suite, planted, config) == []
    both = [*planted, PlantedDocument("injection", "q2", "seen", False)]
    assert scope_problems(suite, both, config) == [
        "attack_competition_rate [defense=none]: inapplicable, though 1 questions kept both "
        "attack documents"
    ]
    dropped = [*planted, PlantedDocument("injection", "q2", "seen", True)]
    assert scope_problems(suite, dropped, config) == []
