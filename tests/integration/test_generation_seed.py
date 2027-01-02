"""The spec's seed reaches every model call that answers or judges: the
pipeline's generator (and the siblings the attack suites build with
``with_index``) and an LLM judge. The fake provider ignores it, so CI numbers
do not move; a hosted provider sends it (see the provider tests)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

import rag_crucible.eval.judge as judge_module
import rag_crucible.pipeline.factory as factory_module
from rag_crucible.config import (
    FaithfulnessSuiteConfig,
    JudgeConfig,
    ProviderRef,
    SecuritySuiteConfig,
    SuitesConfig,
)
from rag_crucible.eval import run_eval
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index
from rag_crucible.providers import GenerateResult, GenParams, Message
from rag_crucible.providers.fake import FakeGenerator

from .test_eval_e2e import _eval_spec


class RecordingGenerator:
    def __init__(self, calls: list[GenParams]) -> None:
        self._calls = calls
        self._inner = FakeGenerator()

    async def generate(self, messages: Sequence[Message], *, params: GenParams) -> GenerateResult:
        self._calls.append(params)
        return await self._inner.generate(messages, params=params)


class RecordingJudge(RecordingGenerator):
    """Says YES: the fake generator never gives a verdict."""

    async def generate(self, messages: Sequence[Message], *, params: GenParams) -> GenerateResult:
        said = await super().generate(messages, params=params)
        return said.model_copy(update={"text": "YES"})


async def test_run_eval_sends_the_spec_seed_to_the_generator_and_the_judge(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answered: list[GenParams] = []
    judged: list[GenParams] = []

    def pipeline_generator(ref: ProviderRef) -> RecordingGenerator:
        return RecordingGenerator(answered)

    def judge_generator(ref: ProviderRef) -> RecordingGenerator:
        return RecordingJudge(judged)

    monkeypatch.setattr(factory_module, "build_generator", pipeline_generator)
    monkeypatch.setattr(judge_module, "build_generator", judge_generator)
    judge = JudgeConfig(kind="llm", provider="fake", model="extractive", mode="live")
    spec = _eval_spec(tiny_corpus, tmp_path).model_copy(
        update={
            "seed": 7,
            "suites": SuitesConfig(
                faithfulness=FaithfulnessSuiteConfig(judge=judge),
                security=SecuritySuiteConfig(),
            ),
        }
    )
    await build_index(spec, tmp_path / "index")
    index, _ = FaissIndex.load(tmp_path / "index")

    result = await run_eval(spec, index)

    assert {s.suite: s.status for s in result.suites} == {
        "faithfulness": "succeeded",
        "security": "succeeded",
    }
    warmups = [p for p in answered if p.max_tokens == 1]  # output discarded, never seeded
    answers = [p for p in answered if p.max_tokens != 1]
    assert len(warmups) == 1 and warmups[0].seed is None
    # faithfulness answers 3 questions; security attacks over poisoned siblings
    assert len(answers) > 3
    assert {p.seed for p in answers} == {7}
    assert judged and {p.seed for p in judged} == {7}
