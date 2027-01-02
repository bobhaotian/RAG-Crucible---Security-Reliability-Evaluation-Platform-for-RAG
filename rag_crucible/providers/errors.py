"""Shared provider error taxonomy (DESIGN.md §4.4).

Hosted SDK/HTTP exceptions are translated into these at the provider boundary;
nothing outside ``rag_crucible.providers`` ever catches a vendor exception.
"""

from __future__ import annotations


class ProviderError(Exception):
    """Base class for everything raised across the provider boundary.

    An error raised for an HTTP status (``openai_provider._translate_status``)
    keeps the response body whole in ``body``, and its message is ``head``
    followed by an excerpt of that body. A site that stores the error rebuilds
    the excerpt from the whole body after replacing an echo of a question and
    scrubbing secrets (``targets.errors.stored_error_text``), so the excerpt's
    cut cannot split either."""

    head: str = ""  # the message's text before the body's excerpt
    body: str | None = None  # the response body, whole; None when there is none


class ProviderAuthError(ProviderError):
    """Missing/invalid credentials. Never retried; message names the env var."""


class ProviderRateLimitError(ProviderError):
    """Rate limited. Retryable with backoff."""


class ProviderTransientError(ProviderError):
    """Network/5xx-style failure. Retryable with backoff."""


class ProviderInvalidRequestError(ProviderError):
    """The request itself is wrong (bug or bad config). Not retryable."""


class ProviderTemperatureError(ProviderInvalidRequestError):
    """The service does not take the temperature a request carried; ``said`` is
    its refusal. The temperature is never left out for that, since the model's
    own default gives other answers: the error says what to write instead, once
    whoever read the temperature from a spec has named its section (``at``)."""

    def __init__(
        self, model: str, temperature: float, said: ProviderError, section: str | None = None
    ) -> None:
        self._refused = (model, temperature, said)
        head = f"{model} does not take temperature {temperature}. "
        if section is not None:
            head += f"To leave the temperature out, write `temperature: null` under `{section}`. "
        super().__init__(f"{head}{said}")
        self.head, self.body = head + said.head, said.body

    def at(self, section: str) -> ProviderTemperatureError:
        """This error, for a temperature set in ``section`` of a spec."""
        return ProviderTemperatureError(*self._refused, section)


class CapabilityNotSupportedError(ProviderError):
    """The selected provider cannot serve this pipeline stage at all
    (e.g. the OpenAI-compatible API has no rerank endpoint). Raised at
    config-validation/build time, never mid-run."""


class ProviderDependencyError(ProviderError):
    """The provider's optional dependency extra is not installed."""


class ProviderNotImplementedError(ProviderError):
    """The provider is designed but not wired yet (cohere/openai land in Phase 6)."""
