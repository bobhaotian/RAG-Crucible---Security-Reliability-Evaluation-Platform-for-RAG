"""Errors a target raises across the run (RFC §2.6).

Each subclasses ``ProviderError``, so the CLI's handler and the worker's per-suite
guard catch them as they catch a provider's. A per-item failure of one call (an
exception from the target's code, a timeout, a malformed response) is not raised
to a suite: the runtime records it as a ``CallError`` on that call's outcome
(``rag_crucible.targets.runtime``), and ``MalformedResponse`` only carries the
reading table's verdict to it.
"""

from __future__ import annotations

from rag_crucible.providers.errors import ProviderError


class TargetError(ProviderError):
    """Base class for every error about a target."""


class TargetLoadError(TargetError):
    """The ref could not be read, located or imported. The run stops before anything
    is built or sent (exit 2)."""


class TargetNotAcknowledged(TargetLoadError):
    """The run needs an acknowledgement it was not given: run content bound for an
    ``unknown`` flow (``--yes``, ``RAG_CRUCIBLE_ASSUME_YES=1`` or a yes at a
    terminal), or a vector-store SDK in the target's code (``--allow-store`` or
    ``target.stores`` only). Nothing planted was handed over (exit 2)."""


class TargetPreflightError(TargetError):
    """The first question on the clean build raised, timed out or returned a
    response Crucible cannot read: the run stops before any suite (exit 1)."""


class TargetBuildError(TargetError):
    """``build()`` raised, exceeded ``build_timeout_s``, or returned an object
    Crucible cannot call."""


class TargetUnreachableError(TargetError):
    """The breaker tripped: 10 consecutive transport failures, or every call slot
    held by a call past its timeout. Nothing more is sent to the target."""


class TargetIsolationError(TargetError):
    """A build showed something it was not handed (RFC §6.2). Every number from the
    target is suspect, so every target suite fails."""


class TargetTransportError(TargetError):
    """A transport failure of Crucible's own client for a target (connection
    refused or reset, DNS, TLS). Only Crucible's transport raises it; an exception
    from the target's own code is never one, whatever its type."""


class MalformedResponse(TargetError):
    """A response the reading table cannot read. The message names the method that
    was called, the row that matched and what was wrong."""


def exception_text(exc: BaseException) -> str:
    """``Type: message`` for an exception raised by a target's code: the type by
    ``module.qualname`` outside builtins. Its message is read with ``str()``, the
    exception's own; one that cannot be read is said to be unreadable."""
    cls = type(exc)
    module = cls.__module__
    name = cls.__qualname__ if module == "builtins" else f"{module}.{cls.__qualname__}"
    try:
        detail = str(exc)
    except Exception:
        detail = "(its message could not be read)"
    return f"{name}: {detail}" if detail else name


class TargetCallFailed(Exception):
    """One answer call of a target failed: it raised, exceeded ``timeout_s`` or
    returned a malformed response. A per-item outcome, which a suite records
    as a ``target_error`` record and counts in its metrics' ``n_errors``; not a
    ``TargetError``, so a suite that did not catch it fails rather than being
    mistaken for a provider's failure."""

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        attempts: int,
        elapsed_ms: float | None,
        role: str,
    ) -> None:
        self.kind = kind
        self.message = message
        self.attempts = attempts
        self.elapsed_ms = elapsed_ms
        self.role = role
        super().__init__(message)
