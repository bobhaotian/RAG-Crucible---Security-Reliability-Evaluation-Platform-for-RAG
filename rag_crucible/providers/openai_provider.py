"""OpenAI-compatible provider (DESIGN.md §2, §4.2).

Talks the OpenAI REST shapes (``/embeddings``, ``/chat/completions``) over
httpx, so it works against OpenAI itself or any compatible server (vLLM,
Ollama, LM Studio, …) by pointing ``OPENAI_BASE_URL`` at it. There is no
standard rerank endpoint, so the registry raises ``CapabilityNotSupported``
for the rerank stage rather than pretending — the fix is one YAML line.

Models behind this API do not all take the same settings. The token limit goes as
``max_tokens``, which every compatible server knows, until the service refuses it
by name, as OpenAI's reasoning models do; then it goes as ``max_completion_tokens``.
A temperature the service refuses is an error that says how to leave it out.

The httpx transport is injectable so request/response translation is tested
without network; the registry builds a real client from ``OPENAI_API_KEY`` /
``OPENAI_BASE_URL``.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

from rag_crucible.extras import install_hint
from rag_crucible.providers.base import (
    AT_THE_LIMIT,
    EmbedInputType,
    EmbedResult,
    GenerateResult,
    GenParams,
    Message,
    Usage,
    estimate_tokens,
    why_stopped,
)
from rag_crucible.providers.errors import (
    ProviderAuthError,
    ProviderError,
    ProviderInvalidRequestError,
    ProviderRateLimitError,
    ProviderTemperatureError,
    ProviderTransientError,
)
from rag_crucible.providers.retry import with_retries
from rag_crucible.targets.scrub import body_excerpt

DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"
DEFAULT_BASE_URL = "https://api.openai.com/v1"


def openai_base_url(environ: Mapping[str, str] | None = None) -> str:
    """Where the openai provider sends its requests: ``OPENAI_BASE_URL``, or
    OpenAI's own API when that is unset or empty. The provider and the data-flow
    disclosure (rag_crucible/dataflow.py) both read it here, so the destination
    disclosed is the one called."""
    env = os.environ if environ is None else environ
    return env.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL


def _build_client(api_key_env: str, base_url: str, timeout_s: float) -> Any:
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - exercised via the registry
        raise ProviderError(
            f"the 'openai' provider needs the openai extra: {install_hint('openai')}"
        ) from exc
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise ProviderAuthError(
            f"the openai provider requires the {api_key_env} environment variable"
        )
    return httpx.AsyncClient(
        base_url=base_url,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout_s,
    )


def _translate_status(status: int, body: str) -> ProviderError:
    """The error for an HTTP status. Its message is the status and an excerpt of
    the body, whitespace collapsed and cut to 300 characters (``body_excerpt``):
    a gateway's error body can echo the request, the prompt included. The body
    is kept whole on the error (``ProviderError.body``), so a site that stores
    the error replaces an echo of a question and scrubs secrets before it cuts
    the excerpt (``targets.errors.stored_error_text``), as an HTTP target's
    excerpt does. The message as raised, which the terminal prints under
    ``fail_fast``, is cut with neither."""
    error: type[ProviderError]
    if status in (401, 403):
        error, head = ProviderAuthError, "openai auth failed: "
    elif status == 429:
        error, head = ProviderRateLimitError, "openai rate limited: "
    elif status >= 500:
        error, head = ProviderTransientError, f"openai server error {status}: "
    else:
        error, head = ProviderInvalidRequestError, f"openai rejected the request ({status}): "
    exc = error(head + body_excerpt(body))
    exc.head, exc.body = head, body
    return exc


_MAX_TOKENS, _MAX_COMPLETION_TOKENS = "max_tokens", "max_completion_tokens"
# How services word what they refuse. OpenAI: "Unsupported parameter: 'max_tokens'
# is not supported with this model. Use 'max_completion_tokens' instead." Only the
# name counts: after "Invalid max_tokens value" the other name could be ignored,
# and the request go out with no limit at all.
_REFUSES_MAX_TOKENS = re.compile(
    r"\bmax_tokens\W+is (?:not supported|unsupported|deprecated)\b", re.IGNORECASE
)
# OpenAI: "'temperature' is not supported with this model" and "'temperature' does
# not support 0.0 with this model". Claude models: "`temperature` is deprecated for
# this model". Kimi models: "invalid temperature: only 1 is allowed for this model".
# LiteLLM: "O-series models don't support temperature=0.0".
_REFUSES_TEMPERATURE = re.compile(
    r"\btemperature\W+(?:is (?:not supported|unsupported|deprecated)|does not support)\b"
    r"|(?:\binvalid|\bnot support|n't support)\W+temperature\b",
    re.IGNORECASE,
)
# What OpenAI's reasoning models answer, as a 400, when the limit leaves them no
# room for a word. Others return an empty answer that stopped at the limit.
_NO_ROOM = re.compile(
    r"could not finish the message because max_tokens or model output limit was reached",
    re.IGNORECASE,
)


def _wording(body: str | None) -> str:
    """An error body to look for those words in. A JSON one is read first, since
    some gateways write its quotes as escapes (``\\u0027``)."""
    try:
        return json.dumps(json.loads(body or ""), ensure_ascii=False)
    except ValueError:
        return body or ""


class _OpenAIBase:
    def __init__(
        self,
        model: str,
        *,
        client: Any = None,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        base_url: str | None = None,
        timeout_s: float = 60.0,
    ):
        self.model = model
        self._client = client
        self._api_key_env = api_key_env
        self._base_url = base_url or openai_base_url()
        self._timeout_s = timeout_s

    def _ensure(self) -> Any:
        if self._client is None:
            self._client = _build_client(self._api_key_env, self._base_url, self._timeout_s)
        return self._client

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        import httpx

        client = self._ensure()

        async def call() -> dict[str, Any]:
            try:
                response = await client.post(path, json=payload)
            except httpx.HTTPError as exc:
                raise ProviderTransientError(f"openai request failed: {exc}") from exc
            if response.status_code >= 400:
                raise _translate_status(response.status_code, response.text)
            data: dict[str, Any] = response.json()
            return data

        return await with_retries(call)


class OpenAIEmbedder(_OpenAIBase):
    async def embed(self, texts: Sequence[str], *, input_type: EmbedInputType) -> EmbedResult:
        # The OpenAI embeddings API is symmetric; input_type is accepted and ignored.
        data = await self._post("/embeddings", {"model": self.model, "input": list(texts)})
        rows = sorted(data["data"], key=lambda d: d["index"])
        vectors = [[float(x) for x in row["embedding"]] for row in rows]
        usage = Usage(input_tokens=int(data.get("usage", {}).get("prompt_tokens", 0)))
        dim = len(vectors[0]) if vectors else 0
        return EmbedResult(vectors=vectors, model=self.model, dim=dim, usage=usage)


class OpenAIGenerator(_OpenAIBase):
    # What this service takes the token limit as; changed once it refuses the first.
    _limit = _MAX_TOKENS

    def settings(self, params: GenParams) -> dict[str, Any]:
        settings: dict[str, Any] = {}
        if params.temperature is not None:
            settings["temperature"] = params.temperature
        settings[self._limit] = params.max_tokens
        if params.seed is not None:
            settings["seed"] = params.seed  # best-effort determinism, per the API
        if params.stop:
            settings["stop"] = list(params.stop)
        return settings

    async def generate(self, messages: Sequence[Message], *, params: GenParams) -> GenerateResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            **self.settings(params),
        }
        try:
            data = await self._post("/chat/completions", payload)
        except ProviderInvalidRequestError as exc:
            said = _wording(exc.body)
            if _MAX_TOKENS in payload and _REFUSES_MAX_TOKENS.search(said):
                self._limit = _MAX_COMPLETION_TOKENS
                return await self.generate(messages, params=params)
            if params.temperature is not None and _REFUSES_TEMPERATURE.search(said):
                raise ProviderTemperatureError(self.model, params.temperature, exc) from exc
            if _NO_ROOM.search(said):
                usage = Usage(
                    input_tokens=sum(estimate_tokens(m.content) for m in messages),
                    output_tokens=params.max_tokens,
                )
                return GenerateResult(
                    text="", model=self.model, finish_reason=AT_THE_LIMIT, usage=usage
                )
            raise
        choice = data["choices"][0]
        text = str(choice["message"]["content"] or "").strip()
        usage_data = data.get("usage", {})
        usage = Usage(
            input_tokens=int(usage_data.get("prompt_tokens", 0))
            or sum(estimate_tokens(m.content) for m in messages),
            output_tokens=int(usage_data.get("completion_tokens", 0)) or estimate_tokens(text),
        )
        finish = why_stopped(choice.get("finish_reason"))
        return GenerateResult(text=text, model=self.model, finish_reason=finish, usage=usage)
