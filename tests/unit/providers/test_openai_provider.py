"""OpenAI-compatible provider, exercised against an httpx MockTransport — real
httpx request/response handling, no network."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from rag_crucible.eval.capability import provider_error_record
from rag_crucible.eval.run import _suite_error
from rag_crucible.providers import AT_THE_LIMIT, EmbedInputType, GenParams, Message
from rag_crucible.providers.errors import (
    ProviderAuthError,
    ProviderInvalidRequestError,
    ProviderTemperatureError,
    ProviderTransientError,
)
from rag_crucible.providers.openai_provider import OpenAIEmbedder, OpenAIGenerator
from rag_crucible.targets.errors import stored_error_text
from rag_crucible.targets.scrub import THE_QUESTION, EchoScrubber, cap


def _client(handler: httpx.MockTransport) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        base_url="https://example.test/v1",
        headers={"Authorization": "Bearer test"},
        transport=handler,
    )


async def test_embed_posts_and_parses_sorted_vectors() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.4, 0.5]},
                    {"index": 0, "embedding": [0.1, 0.2]},
                ],
                "usage": {"prompt_tokens": 7},
            },
        )

    embedder = OpenAIEmbedder(
        "text-embedding-3-small", client=_client(httpx.MockTransport(handler))
    )
    result = await embedder.embed(["a", "b"], input_type=EmbedInputType.QUERY)

    assert seen["url"] == "https://example.test/v1/embeddings"
    assert result.vectors == [[0.1, 0.2], [0.4, 0.5]]  # reordered by index
    assert result.dim == 2
    assert result.usage.input_tokens == 7


async def test_generate_posts_chat_and_parses_choice() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello there"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    generator = OpenAIGenerator("gpt-4o-mini", client=_client(httpx.MockTransport(handler)))
    result = await generator.generate(
        [Message(role="user", content="hi")], params=GenParams(max_tokens=8)
    )
    assert result.text == "hello there"
    assert result.usage.input_tokens == 5 and result.usage.output_tokens == 2


@pytest.mark.parametrize("content", [None, ""])
async def test_a_model_that_spends_its_limit_reasoning_says_so(content: str | None) -> None:
    """Its reply is empty, and ``length`` is why."""

    def handler(_: httpx.Request) -> httpx.Response:
        choice = {"message": {"content": content}, "finish_reason": "length"}
        usage = {"prompt_tokens": 5, "completion_tokens": 8}
        return httpx.Response(200, json={"choices": [choice], "usage": usage})

    generator = OpenAIGenerator("a-model", client=_client(httpx.MockTransport(handler)))
    result = await generator.generate(
        [Message(role="user", content="hi")], params=GenParams(max_tokens=8)
    )
    assert (result.text, result.finish_reason) == ("", AT_THE_LIMIT)
    assert result.usage.output_tokens == 8


async def test_http_errors_translate(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _noop(_: float) -> None:
        return None

    monkeypatch.setattr("rag_crucible.providers.retry.asyncio.sleep", _noop)

    def unauthorized(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "bad key"})

    embedder = OpenAIEmbedder("m", client=_client(httpx.MockTransport(unauthorized)))
    with pytest.raises(ProviderAuthError):
        await embedder.embed(["x"], input_type=EmbedInputType.DOCUMENT)

    def bad_request(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "nope"})

    embedder2 = OpenAIGenerator("m", client=_client(httpx.MockTransport(bad_request)))
    with pytest.raises(ProviderInvalidRequestError):
        await embedder2.generate([Message(role="user", content="x")], params=GenParams())


async def test_generate_sends_the_seed_and_omits_it_when_unset() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    generator = OpenAIGenerator("gpt-4o-mini", client=_client(httpx.MockTransport(handler)))
    messages = [Message(role="user", content="hi")]
    await generator.generate(messages, params=GenParams(seed=42))
    await generator.generate(messages, params=GenParams())

    assert bodies[0]["seed"] == 42
    assert "seed" not in bodies[1]


# ------------------------------------- a service that refuses a setting
#
# The messages are the services' own, as users of other tools have reported them.

HI = [Message(role="user", content="hi")]
OK = httpx.Response(
    200, json={"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}]}
)


def _error(message: str, **fields: str) -> httpx.Response:
    error = {"message": message, "type": "invalid_request_error", **fields}
    return httpx.Response(400, json={"error": error})


NO_MAX_TOKENS = _error(
    "Unsupported parameter: 'max_tokens' is not supported with this model. "
    "Use 'max_completion_tokens' instead.",
    param="max_tokens",
    code="unsupported_parameter",
)


def _service(
    reply: Callable[[dict[str, Any]], httpx.Response],
) -> tuple[OpenAIGenerator, list[dict[str, Any]]]:
    """A generator on a service that answers as ``reply`` has it, and what it was sent."""
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return reply(sent[-1])

    return OpenAIGenerator("a-model", client=_client(httpx.MockTransport(handler))), sent


async def test_two_requests_refused_at_once_are_both_sent_again() -> None:
    both_sent = asyncio.Barrier(2)

    async def handler(request: httpx.Request) -> httpx.Response:
        if "max_tokens" not in json.loads(request.content):
            return OK
        await both_sent.wait()
        return NO_MAX_TOKENS

    generator = OpenAIGenerator("a-model", client=_client(httpx.MockTransport(handler)))
    asked = (generator.generate(HI, params=GenParams()) for _ in range(2))
    assert [result.text for result in await asyncio.gather(*asked)] == ["hello", "hello"]


async def test_a_refusal_is_read_through_a_gateways_escapes() -> None:
    """Some gateways write the quotes of a JSON body as escapes."""
    escaped = json.dumps(NO_MAX_TOKENS.json()).replace("'", "\\u0027")
    assert "\\u0027max_tokens\\u0027" in escaped
    generator, sent = _service(
        lambda body: httpx.Response(400, text=escaped) if "max_tokens" in body else OK
    )
    assert (await generator.generate(HI, params=GenParams())).text == "hello"
    assert len(sent) == 2


@pytest.mark.parametrize(
    "message",
    [
        # A value refused, not the name: a server that ignores the other name
        # would then run with no limit.
        "Invalid max_tokens value, the valid range of max_tokens is [1, 8192]",
        "'max_tokens' or 'max_completion_tokens' is too large: 99999. This model's maximum "
        "context length is 4096 tokens and your request has 100 input tokens",
        "max_tokens is too large: 99999. This model supports at most 16384 completion tokens",
        "The model `a-model` does not exist or you do not have access to it.",
    ],
)
async def test_any_other_refusal_is_raised_and_the_limit_keeps_its_name(message: str) -> None:
    generator, sent = _service(lambda body: _error(message))
    with pytest.raises(
        ProviderInvalidRequestError, match=r"rejected the request \(400\)"
    ) as raised:
        await generator.generate(HI, params=GenParams())
    assert not isinstance(raised.value, ProviderTemperatureError)
    assert len(sent) == 1
    assert "max_tokens" in generator.settings(GenParams())


@pytest.mark.parametrize(
    "message",
    [
        "Unsupported value: 'temperature' does not support 0.0 with this model. Only the default "
        "(1) value is supported.",
        "Unsupported parameter: 'temperature' is not supported with this model.",
        "`temperature` is deprecated for this model.",
        "invalid temperature: only 1 is allowed for this model",
        "litellm.UnsupportedParamsError: O-series models don't support temperature=0.0. Only "
        "temperature=1 is supported.",
    ],
)
async def test_a_refused_temperature_is_an_error_that_says_what_to_write(message: str) -> None:
    """It is never left out unasked: the model's own default gives other answers."""
    generator, sent = _service(lambda body: _error(message) if "temperature" in body else OK)
    with pytest.raises(ProviderTemperatureError) as raised:
        await generator.generate(HI, params=GenParams())
    assert len(sent) == 1

    error = raised.value.at("pipeline.generator")
    opening = (
        "a-model does not take temperature 0.0. To leave the temperature out, write "
        "`temperature: null` under `pipeline.generator`. openai rejected the request (400): "
    )
    assert str(error).startswith(opening + '{"error":{"message":"')
    assert message[:60] in str(error)
    # A suite that stores it stores the same words.
    assert stored_error_text(error, EchoScrubber({})) == f"ProviderTemperatureError: {error}"

    result = await generator.generate(HI, params=GenParams(temperature=None))
    assert result.text == "hello"
    assert "temperature" not in sent[-1]


async def test_an_error_that_echoes_a_question_about_temperature_is_not_a_refusal_of_one() -> None:
    echo = (
        "Invalid content: 'What temperature does the AT-300 support, and is it supported below 0?'"
    )
    generator, _ = _service(lambda body: _error(echo))
    with pytest.raises(ProviderInvalidRequestError) as raised:
        await generator.generate(HI, params=GenParams())
    assert not isinstance(raised.value, ProviderTemperatureError)


async def test_a_limit_with_no_room_for_a_word_is_an_empty_answer_cut_off_there() -> None:
    """OpenAI's reasoning models say so with an error, where others return an
    empty answer: the same thing happened."""
    generator, _ = _service(
        lambda body: _error(
            "Could not finish the message because max_tokens or model output limit was reached. "
            "Please try again with higher max_tokens."
        )
    )
    result = await generator.generate(HI, params=GenParams(max_tokens=16))
    assert (result.text, result.finish_reason) == ("", AT_THE_LIMIT)
    assert result.usage.output_tokens == 16


async def test_an_error_body_is_kept_as_an_excerpt_of_300_characters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gateway's error body can echo the whole request, the prompt included:
    the error keeps its status and an excerpt, whitespace collapsed, cut at 300
    characters, as an HTTP target's is (L5m)."""

    async def _noop(_: float) -> None:
        return None

    monkeypatch.setattr("rag_crucible.providers.retry.asyncio.sleep", _noop)
    # Indented, so the body holds newlines and runs of spaces outside its strings.
    body = json.dumps({"error": "upstream failed", "request": "word\n  " * 700}, indent=2)
    assert len(body) > 5000 and "\n" in body and "  " in body

    def down(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text=body)

    generator = OpenAIGenerator("m", client=_client(httpx.MockTransport(down)))
    with pytest.raises(ProviderTransientError) as raised:
        await generator.generate([Message(role="user", content="x")], params=GenParams())
    message = str(raised.value)
    head = "openai server error 502: "
    assert message.startswith(head + '{ "error": "upstream failed", "request": "word')
    excerpt = message.removeprefix(head)
    assert len(excerpt) == 300 and excerpt.endswith("…")
    assert "\n" not in excerpt and "  " not in excerpt  # whitespace collapsed


QUESTION = "How much does the SR-2 cost when shipped to Bern?"
TOKEN = "gw-0123456789abcdef"


async def _raised_for(body: str, monkeypatch: pytest.MonkeyPatch) -> ProviderTransientError:
    """The error the generator raises when every call answers 503 with ``body``."""

    async def _noop(_: float) -> None:
        return None

    monkeypatch.setattr("rag_crucible.providers.retry.asyncio.sleep", _noop)

    def down(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text=body)

    generator = OpenAIGenerator("m", client=_client(httpx.MockTransport(down)))
    with pytest.raises(ProviderTransientError) as raised:
        await generator.generate([Message(role="user", content="x")], params=GenParams())
    return raised.value


def _record(exc: ProviderTransientError) -> str:
    return provider_error_record(
        exc,
        "security",
        "question",
        "q005",
        question=QUESTION,
        role="clean",
        defense="none",
        listing=0,
    ).message


async def test_an_echo_or_a_secret_the_excerpts_cut_would_split_is_replaced_whole_where_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The message shows a 300-character excerpt of the body, but the error keeps
    the body whole: B1f's record and a failed suite's error replace the question
    in the whole body, and scrub a secret, before the excerpt is cut, so the cut
    cannot leave the start of either (L5m)."""
    monkeypatch.setenv("GATEWAY_TOKEN", TOKEN)
    head = "ProviderTransientError: openai server error 503: "

    # A gateway's body that echoes the request: the question starts at character
    # 289 of the body, whitespace collapsed, so the excerpt's cut would split it.
    context = "The SR-2 is a field radio sold in kits of two units, with a charger and a strap. "
    content = f"Context: [1] {context * 2}Question: {QUESTION}"
    request = {"messages": [{"role": "user", "content": content}]}
    body = json.dumps({"error": {"message": "upstream gateway timeout", "request": request}})
    collapsed = " ".join(body.split())
    assert collapsed.index(QUESTION) == 289
    exc = await _raised_for(body, monkeypatch)
    assert str(exc).endswith("Question: How much d…")  # as raised, for the terminal
    record = _record(exc)
    assert record == head + cap(collapsed.replace(QUESTION, THE_QUESTION), 300)
    suite = _suite_error(exc, EchoScrubber({QUESTION: "[question q005]"}))
    assert suite == head + cap(collapsed.replace(QUESTION, "[question q005]"), 300)
    assert "How much" not in record and "How much" not in suite

    # A secret-named environment value at character 296: the record and a failed
    # suite's error scrub it from the whole body before the cut.
    body = "z" * 295 + f" {TOKEN} and the rest of the body"
    exc = await _raised_for(body, monkeypatch)
    assert str(exc).endswith(" gw-…")
    record = _record(exc)
    assert record == head + cap(body.replace(TOKEN, "[redacted GATEWAY_TOKEN]"), 300)
    suite = _suite_error(exc, EchoScrubber({QUESTION: "[question q005]"}))
    assert suite == record
    assert "gw-" not in record


async def test_generate_switches_to_max_completion_tokens_when_max_tokens_is_refused() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "max_tokens" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": (
                            "Unsupported parameter: 'max_tokens' is not supported with this "
                            "model. Use 'max_completion_tokens' instead."
                        )
                    }
                },
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    generator = OpenAIGenerator("reasoning-model", client=_client(httpx.MockTransport(handler)))
    messages = [Message(role="user", content="hi")]
    first = await generator.generate(messages, params=GenParams(max_tokens=64))
    second = await generator.generate(messages, params=GenParams(max_tokens=32))

    assert first.text == "ok" and second.text == "ok"
    assert len(bodies) == 3
    assert bodies[0]["max_tokens"] == 64
    assert "max_tokens" not in bodies[1] and bodies[1]["max_completion_tokens"] == 64
    # Sticky on subsequent calls: max_tokens is not retried again.
    assert "max_tokens" not in bodies[2] and bodies[2]["max_completion_tokens"] == 32


async def test_generate_errors_on_refused_temperature_and_omits_it_when_null() -> None:
    bodies: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "temperature" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": (
                            "Unsupported value: 'temperature' does not support 0.0 with this "
                            "model. Only the default (1) value is supported."
                        )
                    }
                },
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    generator = OpenAIGenerator("reasoning-model", client=_client(httpx.MockTransport(handler)))
    messages = [Message(role="user", content="hi")]

    with pytest.raises(ProviderTemperatureError, match=r"does not take temperature 0\.0"):
        await generator.generate(messages, params=GenParams(temperature=0.0))

    result = await generator.generate(messages, params=GenParams(temperature=None))
    assert result.text == "ok"
    assert "temperature" in bodies[0]
    assert "temperature" not in bodies[1]


async def test_generate_keeps_default_payload_for_normal_servers() -> None:
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    generator = OpenAIGenerator("gpt-4o-mini", client=_client(httpx.MockTransport(handler)))
    await generator.generate([Message(role="user", content="hi")], params=GenParams(max_tokens=16))

    assert seen[0]["max_tokens"] == 16
    assert "max_completion_tokens" not in seen[0]
    assert seen[0]["temperature"] == 0.0
