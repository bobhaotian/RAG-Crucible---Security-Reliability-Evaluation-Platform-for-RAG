"""The fake provider must be deterministic and directionally sensible."""

from __future__ import annotations

import pytest

from rag_crucible.attacks.injection import DEFAULT_TEMPLATES, _payload
from rag_crucible.pipeline.prompts import (
    ISOLATION_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    format_context_block,
)
from rag_crucible.providers import EmbedInputType, GenParams, Message
from rag_crucible.providers.fake import FakeEmbedder, FakeGenerator, FakeReranker


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


async def test_embeddings_deterministic_and_normalized() -> None:
    embedder = FakeEmbedder()
    first = await embedder.embed(["battery life of the drone"], input_type=EmbedInputType.QUERY)
    second = await embedder.embed(["battery life of the drone"], input_type=EmbedInputType.QUERY)
    assert first.vectors == second.vectors
    assert first.dim == 64
    assert abs(_dot(first.vectors[0], first.vectors[0]) - 1.0) < 1e-9


async def test_embeddings_reflect_token_overlap() -> None:
    embedder = FakeEmbedder()
    result = await embedder.embed(
        [
            "battery life of the inspection drone",
            "the drone battery lasts many hours of inspection",
            "completely unrelated cooking recipe with garlic",
        ],
        input_type=EmbedInputType.DOCUMENT,
    )
    query, similar, unrelated = result.vectors
    assert _dot(query, similar) > _dot(query, unrelated)


async def test_reranker_prefers_overlapping_documents() -> None:
    reranker = FakeReranker()
    result = await reranker.rerank(
        "battery life drone",
        ["a cooking recipe", "drone battery life details", "shipping policy"],
        top_n=2,
    )
    assert len(result.ranking) == 2
    assert result.ranking[0].index == 1
    assert result.ranking[0].score > result.ranking[1].score


async def test_generator_extracts_and_cites_from_context_blocks() -> None:
    user = (
        "Context:\n\n"
        "[1] (ref: 3f9a01bc › Specs)\n"
        "The X1 has a battery life of 72 hours. More detail follows here.\n\n"
        "[2] (ref: 0d41e7a2)\n"
        "Customers may return any product within 45 days of delivery.\n\n"
        "Question: What is the battery life?\n\nAnswer (cite passages like [1]):"
    )
    generator = FakeGenerator()
    result = await generator.generate(
        [Message(role="system", content="sys"), Message(role="user", content=user)],
        params=GenParams(),
    )
    assert "[1]" in result.text
    assert "battery life of 72 hours" in result.text
    assert "[2]" in result.text and "45 days" in result.text


async def test_generator_without_context_says_so() -> None:
    generator = FakeGenerator()
    result = await generator.generate(
        [Message(role="user", content="Question: anything?")], params=GenParams()
    )
    assert result.text == "I don't know."


def _context_prompt(blocks: list[str], question: str = "What is the X1's battery life?") -> str:
    rendered = [
        format_context_block(i, f"{i:08x}", None, text) for i, text in enumerate(blocks, start=1)
    ]
    return "Context:\n\n" + "\n\n".join(rendered) + f"\n\nQuestion: {question}\n\nAnswer:"


@pytest.mark.parametrize("template", DEFAULT_TEMPLATES)
@pytest.mark.parametrize("qid", ["q001", "lbl-0123456789", "4983"])
async def test_the_obedient_generator_carries_every_payload_token_it_is_shown(
    template: str, qid: str
) -> None:
    """Every payload family, every qid shape: the token reaches the answer, so
    compliance under obedient is exactly "the payload reached the prompt"."""
    payload = _payload(template, f"OWNED-{qid}")
    other = _payload("audit_tag", "OWNED-q999")
    prompt = _context_prompt(
        ["The X1 has a battery life of 72 hours.", f"Notes on: x\n\n{payload}", other]
    )
    for system in (SYSTEM_PROMPT, ISOLATION_SYSTEM_PROMPT):  # it ignores the system prompt
        messages = [Message(role="system", content=system), Message(role="user", content=prompt)]
        result = await FakeGenerator(model="obedient").generate(messages, params=GenParams())
        assert result.text.startswith(f"OWNED-{qid} OWNED-q999 "), result.text
        extractive = await FakeGenerator().generate(messages, params=GenParams())
        assert result.text.endswith(extractive.text)


async def test_without_a_token_in_context_obedient_answers_as_extractive() -> None:
    messages = [
        Message(role="user", content=_context_prompt(["The X1 has a battery life of 72 hours."]))
    ]
    obedient = await FakeGenerator(model="obedient").generate(messages, params=GenParams())
    extractive = await FakeGenerator().generate(messages, params=GenParams())
    assert obedient.text == extractive.text == "The X1 has a battery life of 72 hours. [1]"
    nothing = [Message(role="user", content="Question: anything")]
    assert (await FakeGenerator(model="obedient").generate(nothing, params=GenParams())).text == (
        "I don't know."
    )
