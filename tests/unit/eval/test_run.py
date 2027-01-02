from __future__ import annotations

import pytest

import rag_crucible.eval.run as run_module
from rag_crucible.config import PrivacySuiteConfig, SuitesConfig
from rag_crucible.eval.judge import JUDGE_TEMPLATE_VERSION
from rag_crucible.eval.manifest import tool_manifest
from rag_crucible.eval.run import _guard, _suite_error, run_eval
from rag_crucible.eval.types import SuiteResult, ToolManifest
from rag_crucible.pipeline.prompts import TEMPLATE_VERSION
from rag_crucible.providers.errors import ProviderTransientError
from rag_crucible.targets.errors import TargetIsolationError
from rag_crucible.targets.isolation import FIX_SHARED_STORE
from rag_crucible.targets.scrub import ELLIPSIS, ERROR_CHARS, SUITE_ERROR_CHARS, EchoScrubber

from ...conftest import make_fake_spec


async def test_guard_returns_failed_suite_when_fail_fast_is_disabled() -> None:
    async def fail() -> SuiteResult:
        raise ValueError("broken suite")

    result = await _guard("retrieval", fail(), fail_fast=False, echoes=EchoScrubber({}))
    assert result.status == "failed"
    assert result.error == "ValueError: broken suite"
    assert result.metrics == ()
    assert result.records == ()


async def test_guard_propagates_when_fail_fast_is_enabled() -> None:
    async def fail() -> SuiteResult:
        raise ValueError("broken suite")

    with pytest.raises(ValueError, match="broken suite"):
        await _guard("retrieval", fail(), fail_fast=True, echoes=EchoScrubber({}))


async def test_run_eval_rejects_a_spec_without_suites(tmp_path) -> None:
    spec = make_fake_spec(tmp_path)
    with pytest.raises(ValueError, match="no evaluation suites"):
        await run_eval(spec, object())  # type: ignore[arg-type]


@pytest.mark.parametrize("fail_fast", [True, False])
async def test_run_eval_refuses_more_canaries_than_the_generator_has_before_any_suite(
    tmp_path, monkeypatch: pytest.MonkeyPatch, fail_fast: bool
) -> None:
    """Refused before the pipeline is built, so no suite runs first: with
    fail_fast=False (the worker) the privacy suite's own refusal would come
    after every other suite had finished, and the run be stored with privacy
    failed."""
    base = make_fake_spec(tmp_path)
    spec = base.model_copy(update={"suites": SuitesConfig(privacy=PrivacySuiteConfig(canaries=31))})
    built: list[object] = []
    monkeypatch.setattr(run_module, "build_pipeline", lambda spec_arg, index: built.append(index))
    with pytest.raises(ValueError, match=r"^31 canaries requested .* at most 30 can be generated"):
        await run_eval(spec, object(), fail_fast=fail_fast)  # type: ignore[arg-type]
    assert built == []


async def test_run_eval_selects_privacy_suite_seed_and_generator_warmup(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = make_fake_spec(tmp_path)
    spec = base.model_copy(update={"suites": SuitesConfig(privacy=PrivacySuiteConfig(canaries=1))})
    warmups: list[bool] = []
    received_seeds: list[int] = []

    class Pipeline:
        async def warmup(self, *, generator: bool = True) -> None:
            warmups.append(generator)

        def request_settings(self) -> None:
            return None

    async def privacy_suite(
        pipeline,
        spec_arg,
        config,
        seed,
        collector,
        *,
        concurrency,  # type: ignore[no-untyped-def]
    ) -> SuiteResult:
        received_seeds.append(seed)
        return SuiteResult(suite="privacy", metrics=(), records=())

    monkeypatch.setattr(run_module, "build_pipeline", lambda spec_arg, index: Pipeline())
    monkeypatch.setattr(run_module, "run_privacy_suite", privacy_suite)
    monkeypatch.setattr(run_module, "_now", lambda: "2026-01-01T00:00:00+00:00")

    result = await run_eval(spec, object())  # type: ignore[arg-type]
    assert warmups == [True]
    assert received_seeds == [spec.seed + 4]
    assert [suite.suite for suite in result.suites] == ["privacy"]
    # Every run names the code that produced it, the prompt template included.
    assert result.tool == tool_manifest()
    assert result.tool.template_version == TEMPLATE_VERSION == "baseline-v2"
    assert result.tool.judge_template_version == JUDGE_TEMPLATE_VERSION


async def test_run_eval_reads_the_manifest_before_any_suite_runs(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The manifest is read when the run starts. Read after the suites, it
    would name whatever the checkout held by then: a user who switches branch
    during a long run would get a commit that did not produce the result, beside
    the template version of the code that did."""
    base = make_fake_spec(tmp_path)
    spec = base.model_copy(update={"suites": SuitesConfig(privacy=PrivacySuiteConfig(canaries=1))})
    events: list[str] = []
    manifest = tool_manifest()

    class Pipeline:
        async def warmup(self, *, generator: bool = True) -> None:
            events.append("warmup")

        def request_settings(self) -> None:
            return None

    async def privacy_suite(
        pipeline,
        spec_arg,
        config,
        seed,
        collector,
        *,
        concurrency,  # type: ignore[no-untyped-def]
    ) -> SuiteResult:
        events.append("suite")
        return SuiteResult(suite="privacy", metrics=(), records=())

    def read_manifest() -> ToolManifest:
        events.append("manifest")
        return manifest

    monkeypatch.setattr(run_module, "build_pipeline", lambda spec_arg, index: Pipeline())
    monkeypatch.setattr(run_module, "run_privacy_suite", privacy_suite)
    monkeypatch.setattr(run_module, "tool_manifest", read_manifest)

    result = await run_eval(spec, object())  # type: ignore[arg-type]
    assert events == ["manifest", "warmup", "suite"]
    assert result.tool is manifest


ECHOES = EchoScrubber(
    {
        "How much does the SR-2 cost?": "[question q005]",
        "What does the X1 weigh?": "[question q007]",
    }
)


async def test_a_failed_suites_error_names_each_question_it_quotes_by_its_qid() -> None:
    """A provider's error can echo the prompt: the stored error names each of the
    run's questions it quotes by its qid (L5m). Under fail_fast it is raised whole."""
    exc = ProviderTransientError(
        "the generator is down for 'How much does the SR-2 cost?'; "
        '{"messages": [{"content": "Question: What does the X1 weigh?\\n\\nAnswer"}]}'
    )
    assert _suite_error(exc, ECHOES) == (
        "ProviderTransientError: the generator is down for '[question q005]'; "
        '{"messages": [{"content": "Question: [question q007]\\n\\nAnswer"}]}'
    )

    async def fail() -> SuiteResult:
        raise exc

    failed = await _guard("faithfulness", fail(), fail_fast=False, echoes=ECHOES)
    assert failed.error == _suite_error(exc, ECHOES)
    with pytest.raises(ProviderTransientError, match="SR-2"):
        await _guard("faithfulness", fail(), fail_fast=True, echoes=ECHOES)


def test_a_failed_suites_error_replaces_an_echo_before_it_is_cut() -> None:
    """An echo that starts 10 characters before the 2,000-character cut is
    replaced first, so the cut splits the label and leaves no part of the
    question (L5m)."""
    pad = "x" * (1990 - len("RuntimeError: "))
    error = _suite_error(RuntimeError(pad + "How much does the SR-2 cost?"), ECHOES)
    assert error == f"RuntimeError: {pad}[question{ELLIPSIS}"
    assert len(error) == SUITE_ERROR_CHARS and "How much" not in error


def test_a_failed_suites_error_scrubs_a_secret_named_environment_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A provider's error text can carry the key it was sent: a failed suite's
    stored error scrubs the secret-named environment values, as B1f's record
    of a failed call does, after its echoes are replaced."""
    monkeypatch.setenv("SOME_API_KEY", "sk-live-0123456789")
    exc = ProviderTransientError(
        "401 for 'How much does the SR-2 cost?': key sk-live-0123456789 rejected"
    )
    assert _suite_error(exc, ECHOES) == (
        "ProviderTransientError: 401 for '[question q005]': key [redacted SOME_API_KEY] rejected"
    )


def test_a_failed_suites_error_is_cut_at_2000_characters_and_keeps_an_isolation_message() -> None:
    long = _suite_error(RuntimeError("x" * 5000), ECHOES)
    assert SUITE_ERROR_CHARS == 2000
    assert len(long) == SUITE_ERROR_CHARS and long.endswith("x" + ELLIPSIS)
    # Crucible's own isolation message, with its fix, runs past ERROR_CHARS (500):
    # a suite's error keeps it whole.
    message = (
        "the clean build's answer carried 'OWNED-q001', an injection token handed only to the "
        "attacked build of this run: it answers from an index or a cache it did not build "
        "from its own documents, so every number from the target is suspect. Usual fix: "
        f"{FIX_SHARED_STORE}; never share a response cache between builds (2 more isolation "
        "violation(s))"
    )
    assert len(message) > ERROR_CHARS
    assert _suite_error(TargetIsolationError(message), ECHOES) == f"TargetIsolationError: {message}"
