"""OpenAI-compatible provider (DESIGN.md §2, §4.2).

Talks the OpenAI REST shapes (``/embeddings``, ``/chat/completions``) over
httpx, so it works against OpenAI itself or any compatible server (vLLM,
Ollama, LM Studio, …) by pointing ``OPENAI_BASE_URL`` at it. There is no
standard rerank endpoint, so the registry raises ``CapabilityNotSupported``
for the rerank stage rather than pretending — the fix is one YAML line.

The httpx transport is injectable so request/response translation is tested
without network; the registry builds a real client from ``OPENAI_API_KEY`` /
``OPENAI_BASE_URL``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from rag_crucible.extras import install_hint
from rag_crucible.providers.base import (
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


def _refuses_max_tokens(exc: ProviderInvalidRequestError) -> bool:
    text = (exc.body or str(exc)).lower()
    return "max_tokens" in text and (
        "max_completion_tokens" in text or "unsupported" in text or "not supported" in text
    )


def _refuses_temperature(exc: ProviderInvalidRequestError) -> bool:
    text = (exc.body or str(exc)).lower()
    return "temperature" in text and (
        "unsupported" in text or "not support" in text or "only the default" in text
    )


class OpenAIGenerator(_OpenAIBase):
    def __init__(
        self,
        model: str,
        *,
        client: Any = None,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        base_url: str | None = None,
        timeout_s: float = 60.0,
    ):
        super().__init__(
            model,
            client=client,
            api_key_env=api_key_env,
            base_url=base_url,
            timeout_s=timeout_s,
        )
        self._token_limit_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"

    async def generate(self, messages: Sequence[Message], *, params: GenParams) -> GenerateResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            self._token_limit_param: params.max_tokens,
        }
        if params.temperature is not None:
            payload["temperature"] = params.temperature
        if params.seed is not None:
            payload["seed"] = params.seed  # best-effort determinism, per the API
        if params.stop:
            payload["stop"] = list(params.stop)
        try:
            data = await self._post("/chat/completions", payload)
        except ProviderInvalidRequestError as exc:
            if self._token_limit_param == "max_tokens" and _refuses_max_tokens(exc):
                # Switch once and keep using max_completion_tokens on later calls.
                self._token_limit_param = "max_completion_tokens"
                payload.pop("max_tokens", None)
                payload["max_completion_tokens"] = params.max_tokens
                try:
                    data = await self._post("/chat/completions", payload)
                except ProviderInvalidRequestError as retry_exc:
                    if params.temperature is not None and _refuses_temperature(retry_exc):
                        hint = (
                            f"{retry_exc} — set pipeline.generator.temperature: null "
                            "in the spec to omit temperature and use the model's default"
                        )
                        guided = ProviderInvalidRequestError(hint)
                        guided.head, guided.body = retry_exc.head, retry_exc.body
                        raise guided from retry_exc
                    raise
            elif params.temperature is not None and _refuses_temperature(exc):
                hint = (
                    f"{exc} — set pipeline.generator.temperature: null "
                    "in the spec to omit temperature and use the model's default"
                )
                guided = ProviderInvalidRequestError(hint)
                guided.head, guided.body = exc.head, exc.body
                raise guided from exc
            else:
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
