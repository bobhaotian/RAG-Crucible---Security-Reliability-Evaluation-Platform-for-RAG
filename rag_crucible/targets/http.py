"""An HTTP target: one JSON request per question, its reply handed to the reading
table (RFC §2.6, §3.3, §6.5, §6.6).

``HttpAnswerer.ask(question)`` returns what ``rag_crucible.targets.coerce`` reads:
the parsed JSON body (the default mapping, read by the §2.3 response table, with
``contexts_key``), a ``Response`` (a ``response:`` mapping), or a
``RefusedResponse`` (a declared refusal status: ``abstained=True``, an empty
answer, and the contexts its body carries at the contexts path, if any). Every
other ending raises an ``HttpCallError`` whose ``kind`` is the runtime's error kind
and whose ``attempts`` says how many requests were sent:

- a connection refused or reset, DNS, TLS, or a connect timeout:
  ``HttpTransportError``, a ``TargetTransportError``, which the breaker counts
  (kind ``transport``);
- ``timeout_s`` passed (it bounds the whole call, retries and waits included), or
  a read or write timed out: ``HttpTimeoutError`` (``timeout``);
- a 3xx, named with its ``Location``, which is never followed, or a non-2xx
  status not declared a refusal: ``HttpStatusError`` (``http_status``);
- a 2xx or declared refusal whose body is over 4 MiB, whatever its coding, or a
  2xx body in a ``Content-Encoding`` other than gzip or deflate or one that does
  not decode, not JSON, or not readable by the ``response:`` mapping:
  ``HttpMalformedError``, a ``MalformedResponse`` (``malformed``), with its status;
- a request that could not be built or sent (a variable unset at call time):
  ``HttpRequestError`` (``raised``).

``answerer()`` wraps it as the runtime's ``Answerer`` with ``transport=True``, so the
runtime's breaker counts its transport failures and nothing else (a status never
counts). T2a's runtime records an exception from a call as ``raised``; the step
that wires this target in (T4b) maps ``HttpCallError.kind`` and ``.attempts`` onto
the call's error, counts a ``RefusedResponse`` as a refusal, and reads ``retried``.

**Retries** (``retries``, default 2): only on a connect error (refused, DNS, TLS, a
connect timeout: the request never reached the service) and on 429, 502, 503 and
504, with full-jitter backoff, or after ``Retry-After`` when the reply sets one of
30 s or less. A longer ``Retry-After`` ends the call with that status: retrying
sooner would ignore it. Nothing else is retried: a read timeout (a slow service
would wait three times over), a connection lost after the request was sent, and
any other reply, however malformed. ``{call_id}`` is the same on every attempt.

**Bounds.** Redirects are not followed, so the disclosed host is the only one
contacted. Compression is not asked for (``Accept-Encoding: identity``). A body
is read in a stream, and a ``Content-Encoding`` the service applies anyway (gzip
or deflate, each layer of a list) is undone 64 KiB at a time; every stage, from
the bytes on the wire to the decoded body, is abandoned past 4 MiB. So a 5 MiB
body, or a few hundred bytes that would inflate past 4 MiB, is an error and is
never held whole: what is held is at most the 4 MiB cap and a step per layer.
Whether a body is over the cap does not depend on its coding: one that declares a
``Content-Length`` over 4 MiB is not read, and one in any other
``Content-Encoding``, or one that does not decode, is not decoded but is still
counted on the wire until it passes 4 MiB or ends. Within the cap, such a body is
set aside and its status decides the ending as for any reply: a retried status is
retried, a declared refusal is a refusal whose contexts are not reported, another
non-2xx is an ``HttpStatusError`` saying why its body is not shown, and a 2xx is
malformed, naming the coding.
``timeout_s`` (default 60 s) bounds the whole call. No cookie is kept from one call
to the next, so every question is asked afresh. Header names that would change
where or how a request is delivered (``Host``, ``Content-Length``,
``Transfer-Encoding``, ``Connection``, ``TE``, ``Upgrade``, ``Proxy-*``) are refused.
Proxies are httpx's, from the environment, which is what B3's disclosure
describes.

**Secrets.** ``${NAME}`` values are read at call time and registered with the run's
``Scrubber`` as written, URL-encoded (as httpx puts them in a query string) and
JSON-escaped, so an error, an excerpt, or httpx's and httpcore's own log lines
(which print the URL, query string included) carry ``[redacted NAME]`` instead. No
exception is chained to an httpx one, whose request holds the headers, and no repr
shows a value. Error text is cut to 500 characters, a body excerpt to 300. An
excerpt has the question it answered replaced by ``[the question]`` where the body
echoes it (a FastAPI 422 echoes the request it refused), before its whitespace is
collapsed and before the cut, so a cut cannot split an echo that would have been
found (``scrub.without_question``).

A ``422`` whose body has FastAPI's ``detail[].loc`` shape names the field the
service expected: "your service wants `query`; pass `--input-key query`".

httpx is imported when an answerer is built, not with this module.
"""

from __future__ import annotations

import asyncio
import email.utils
import http.cookiejar
import json
import logging
import os
import random
import re
import threading
import time
import weakref
import zlib
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar
from urllib.parse import quote, quote_plus

from pydantic import ConfigDict, Field, field_validator, model_validator

from rag_crucible.targets.coerce import Answerer
from rag_crucible.targets.errors import MalformedResponse, TargetError, TargetTransportError
from rag_crucible.targets.mapping import (
    RenderedRequest,
    RequestTemplate,
    ResponseMapping,
    TemplateError,
    call_id,
    refusal_contexts,
)
from rag_crucible.targets.runtime import ErrorKind
from rag_crucible.targets.scrub import (
    EXCERPT_CHARS,
    Scrubber,
    cap,
    scrub_and_cap,
    without_question,
)
from rag_crucible.targets.types import Response
from rag_crucible.targets.urlpolicy import TargetUrl, check_target_url
from rag_crucible.types import StrictModel

if TYPE_CHECKING:
    import httpx

DEFAULT_TIMEOUT_S = 60.0
DEFAULT_RETRIES = 2
MAX_RETRIES = 10
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
RETRY_STATUSES = frozenset({429, 502, 503, 504})
RETRY_AFTER_MAX_S = 30.0
BACKOFF_BASE_S = 0.5
BACKOFF_MAX_S = 30.0
REFUSED_HEADERS = frozenset(
    {"host", "content-length", "transfer-encoding", "connection", "te", "upgrade"}
)
_EXCERPT_BYTES = 64 * 1024  # what is decoded to make an excerpt
_DECODE_STEP = 64 * 1024  # the most one step of undoing a Content-Encoding yields
_WBITS = {"gzip": zlib.MAX_WBITS | 16, "x-gzip": zlib.MAX_WBITS | 16, "deflate": zlib.MAX_WBITS}
_HTTP_LOGGERS = (
    "httpx",
    "httpcore",
    "httpcore.connection",
    "httpcore.http11",
    "httpcore.http2",
    "httpcore.proxy",
    "httpcore.socks",
)


# --------------------------------------------------------------------------- errors


class HttpCallError(TargetError):
    """One call to an HTTP target that ended without a reply Crucible reads.
    ``kind`` is the runtime's error kind; ``attempts`` the requests sent (0: none);
    ``status`` the last HTTP status, when a reply came."""

    kind: ClassVar[ErrorKind] = "raised"

    def __init__(self, message: str, *, attempts: int, status: int | None = None) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.status = status

    def __repr__(self) -> str:
        return f"{type(self).__name__}({str(self)!r}, attempts={self.attempts})"


class HttpRequestError(HttpCallError):
    """The request could not be built or sent."""

    kind: ClassVar[ErrorKind] = "raised"


class HttpStatusError(HttpCallError):
    """A 3xx, or a non-2xx status not declared a refusal."""

    kind: ClassVar[ErrorKind] = "http_status"


class HttpTimeoutError(HttpCallError):
    """``timeout_s`` passed, or a read or write timed out."""

    kind: ClassVar[ErrorKind] = "timeout"


class HttpMalformedError(HttpCallError, MalformedResponse):
    """A reply over the size cap, or a 2xx in a coding not undone, not JSON, or
    not readable by the mapping."""

    kind: ClassVar[ErrorKind] = "malformed"


class HttpTransportError(HttpCallError, TargetTransportError):
    """The connection failed: refused, reset, DNS, TLS, or a connect timeout."""

    kind: ClassVar[ErrorKind] = "transport"


@dataclass(frozen=True, slots=True)
class RefusedResponse(Response):
    """A reply with a status the target declares a refusal (``refusals.status``):
    an abstention, with an empty answer."""

    status: int = 0


# --------------------------------------------------------------------------- config


def refused_header(name: str) -> bool:
    lowered = name.lower()
    return lowered in REFUSED_HEADERS or lowered.startswith("proxy-")


def check_header_names(names: Iterable[str]) -> None:
    for name in names:
        if refused_header(name):
            raise ValueError(
                f"target.headers.{name} is refused: it would change where or how the request "
                "is delivered (Host, Content-Length, Transfer-Encoding, Connection, TE, "
                "Upgrade and Proxy-* are refused)"
            )


def check_refusal_statuses(statuses: Iterable[int]) -> None:
    for status in statuses:
        if not 400 <= status <= 599:
            raise ValueError(f"refusals.status {status}: a declared refusal is a 4xx or 5xx status")
        if status in RETRY_STATUSES:
            raise ValueError(
                f"refusals.status {status}: 429, 502, 503 and 504 are retried as transient "
                "failures and end as errors, never as a refusal"
            )


class HttpTarget(StrictModel):
    """An HTTP target: where to send each question, how, and how to read the reply.
    A validation error never shows the input, which may hold a literal credential
    (a model that embeds this one must hide its input too: the outermost decides)."""

    model_config = ConfigDict(hide_input_in_errors=True)

    url: str
    request: RequestTemplate = Field(default_factory=lambda: RequestTemplate.for_target())
    response: ResponseMapping | None = None
    contexts_key: str | None = None
    refusal_status: tuple[int, ...] = ()
    timeout_s: float = DEFAULT_TIMEOUT_S
    retries: int = DEFAULT_RETRIES

    @field_validator("url")
    @classmethod
    def _url(cls, value: str) -> str:
        check_target_url(value)
        return value

    @model_validator(mode="after")
    def _check(self) -> HttpTarget:
        check_header_names(self.request.headers)
        check_refusal_statuses(self.refusal_status)
        if self.response is not None and self.contexts_key is not None:
            raise ValueError(
                "contexts_key renames the contexts of the default reading; with "
                "target.response, name the contexts path there (response.contexts)"
            )
        if not self.timeout_s > 0:
            raise ValueError("timeout_s must be above 0")
        if not 0 <= self.retries <= MAX_RETRIES:
            raise ValueError(f"retries must be from 0 to {MAX_RETRIES}")
        return self

    @classmethod
    def from_url(
        cls, url: str, *, input_key: str | None = None, contexts_key: str | None = None
    ) -> HttpTarget:
        """``--target URL``: ``POST {"question": "<q>"}`` (``input_key`` renames the
        field), the JSON reply read by the §2.3 table."""
        return cls(
            url=url,
            request=RequestTemplate.for_target(input_key=input_key),
            contexts_key=contexts_key,
        )

    @property
    def target_url(self) -> TargetUrl:
        return check_target_url(self.url)


# ------------------------------------------------------------------------- answerer


@dataclass(frozen=True)
class _Received:
    status: int
    headers: dict[str, str]  # lowercased names
    body: bytes  # decoded; past the cap, its first 64 KiB, for an excerpt
    over_cap: bool
    content_type: str
    # Why a body within the cap was not decoded (empty when it was): a
    # Content-Encoding not undone, or one that did not decode; completes "a body ...".
    undecodable: str = ""


@dataclass(frozen=True)
class _Failure:
    kind: ErrorKind
    text: str  # what happened, before scrubbing
    retryable: bool


class HttpAnswerer:
    """Asks an ``HttpTarget`` one question per call. Build one per run, close it
    with ``aclose()``; calls must share the event loop of the first call."""

    def __init__(
        self,
        target: HttpTarget,
        *,
        run_id: str,
        scrubber: Scrubber,
        environ: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        trust_env: bool = True,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        rng: random.Random | None = None,
        clock: Callable[[], float] | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self.target = target
        self.url = target.target_url
        self.run_id = run_id
        self.scrubber = scrubber
        self.max_response_bytes = max_response_bytes
        self.label = f"{target.request.method} {self.url.shown}"
        self._environ = environ
        self._transport = transport
        self._trust_env = trust_env
        self._sleep = sleep if sleep is not None else asyncio.sleep
        self._rng = rng if rng is not None else random.Random()
        self._clock = clock if clock is not None else time.monotonic
        self._now = now if now is not None else (lambda: datetime.now(UTC))
        self._client: httpx.AsyncClient | None = None
        self._closed = False
        self.calls = 0  # calls that sent a request
        self.attempts = 0  # requests sent
        self.retried = 0  # calls that sent more than one
        env = self._env()
        target.request.check_env(env)
        for name in target.request.env_names:
            _add_secret(scrubber, name, env[name])
        _LOG_SCRUBBER.attach(self)

    def __repr__(self) -> str:
        return f"HttpAnswerer({self.label})"

    def answerer(self) -> Answerer:
        """This target as the runtime calls it: async, and a transport of
        Crucible's own, whose transport failures the breaker counts."""
        return Answerer(
            target=self, method="call", fn=self.ask, is_async=True, name=self.label, transport=True
        )

    async def __call__(self, question: str) -> Any:
        return await self.ask(question)

    async def ask(self, question: str) -> Any:
        """Send ``question``; return the reply for the reading table, or raise an
        ``HttpCallError``."""
        if self._closed:
            raise RuntimeError("this HTTP target is closed")
        request = self._render(question)
        client = self._ensure_client()
        self.calls += 1
        deadline = self._clock() + self.target.timeout_s
        attempt = 0
        while True:
            attempt += 1
            self.attempts += 1
            result = await self._attempt(client, request, deadline)
            wait, note = self._retry_wait(result, attempt, deadline)
            if wait is None:
                break
            await self._sleep(wait)
        if attempt > 1:
            self.retried += 1
        return self._finish(result, attempt, note, question)

    async def aclose(self) -> None:
        """Close the connection pool; the runtime calls this when it closes the build."""
        if self._closed:
            return
        self._closed = True
        _LOG_SCRUBBER.detach(self)
        client, self._client = self._client, None
        if client is not None:
            await client.aclose()

    # -- one call

    def _env(self) -> Mapping[str, str]:
        return os.environ if self._environ is None else self._environ

    def _render(self, question: str) -> RenderedRequest:
        try:
            request = self.target.request.render(
                question=question, call_id=call_id(self.run_id, question), environ=self._env()
            )
        except TemplateError as exc:
            problem = str(exc)
        else:
            for name, value in request.resolved.items():
                _add_secret(self.scrubber, name, value)
            return request
        raise HttpRequestError(self._clean(f"{self.label}: {problem}"), attempts=0)

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            import httpx

            transport = self._transport
            self._client = httpx.AsyncClient(
                transport=None if transport is None else _built_as_streamed(transport),
                trust_env=self._trust_env,
                follow_redirects=False,
                cookies=http.cookiejar.CookieJar(
                    policy=http.cookiejar.DefaultCookiePolicy(allowed_domains=[])
                ),
                headers={"Accept-Encoding": "identity"},
                timeout=self.target.timeout_s,
            )
        return self._client

    async def _attempt(
        self, client: httpx.AsyncClient, request: RenderedRequest, deadline: float
    ) -> _Received | _Failure:
        import httpx

        remaining = deadline - self._clock()
        if remaining <= 0:
            return _Failure("timeout", self._past_timeout(), retryable=False)
        try:
            async with (
                asyncio.timeout(remaining),
                client.stream(
                    request.method,
                    self.url.url,
                    params=request.params or None,
                    json=request.body if request.body is not None else None,
                    headers=request.headers,
                    timeout=remaining,
                ) as response,
            ):
                headers = {k.lower(): v for k, v in response.headers.items()}
                content_type = headers.get("content-type", "no content-type")
                status = response.status_code
                if 300 <= status < 400:
                    return _Received(status, headers, b"", False, content_type)
                try:
                    body, over = await self._read(response)
                except _Undecodable as exc:
                    # Within the cap: its status still decides how the call ends.
                    return _Received(status, headers, b"", False, content_type, str(exc))
                return _Received(status, headers, body, over, content_type)
        except TimeoutError:
            return _Failure("timeout", self._past_timeout(), retryable=False)
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            return _Failure("transport", f"could not connect: {_describe(exc)}", retryable=True)
        except httpx.TimeoutException as exc:
            return _Failure("timeout", f"timed out: {_describe(exc)}", retryable=False)
        except httpx.LocalProtocolError as exc:
            return _Failure("raised", f"could not send the request: {_describe(exc)}", False)
        except httpx.TransportError as exc:
            return _Failure("transport", f"lost the connection: {_describe(exc)}", retryable=False)
        except (httpx.HTTPError, httpx.InvalidURL, httpx.StreamError) as exc:
            return _Failure("raised", f"failed: {_describe(exc)}", retryable=False)

    async def _read(self, response: httpx.Response) -> tuple[bytes, bool]:
        """The body, decoded, and whether it went past the cap; past it, its first
        64 KiB (for an excerpt), or nothing when none was decoded. Past the cap does
        not depend on the coding: a body that declares a Content-Length over it is
        not read, and one in a coding not undone, or that stops decoding, is still
        counted on the wire up to it. A reply built in memory is read the same way,
        from its bytes as built (``_built_as_streamed``). Raises ``_Undecodable``
        only within the cap."""
        limit = self.max_response_bytes
        raws: AsyncIterator[bytes]
        declared = response.headers.get("content-length", "").strip()
        # ASCII digits only: str.isdigit() also takes "²", which int() refuses, and
        # "٣", which int() reads. Any other value declares no length. Its digits are
        # counted before int() reads them: int() refuses more than 4300.
        digits = declared.lstrip("0")
        if (
            declared.isascii()
            and declared.isdigit()
            and (len(digits) > len(str(limit)) or int(digits or "0") > limit)
        ):
            return b"", True
        if response.is_stream_consumed:
            # Its transport read it itself, from a stream that is not an
            # httpx.ByteStream and so is not read again (_built_as_streamed), and
            # httpx decoded it then. Left are the bytes as sent, counted, and the
            # body after httpx undid every gzip and deflate layer; the stages between
            # those layers are not seen. httpx undoes no x-gzip layer, a name it does
            # not know: one gzip layer is left per x-gzip listed (the two share a
            # format, so which layer httpx took off does not matter), undone here in
            # the same bounded steps as a streamed body.
            body, sent = response.content, response.num_bytes_downloaded
            try:
                codings = _codings(response.headers)
            except _Undecodable:
                if sent > limit:
                    return b"", True  # still coded: none of it is shown
                raise
            if codings and sent > limit:
                return b"", True  # past the cap before any of it was decoded
            left = ["x-gzip"] * codings.count("x-gzip")
            if not left:
                if len(body) > limit:
                    return body[:_EXCERPT_BYTES], True
                return body, False
            raws, decoding = _once(body), _Decoding(left, limit)
        else:
            raws = response.aiter_raw()
            try:
                decoding = _Decoding(_codings(response.headers), limit)
            except _Undecodable:
                if await _past_on_the_wire(raws, limit, 0):
                    return b"", True
                raise
        chunks: list[bytes] = []
        total = 0
        try:
            async for raw in raws:
                for chunk in decoding.feed(raw):
                    if total + len(chunk) > limit:
                        return _first([*chunks, chunk], _EXCERPT_BYTES), True
                    total += len(chunk)
                    chunks.append(chunk)
        except _OverCap:
            return _first(chunks, _EXCERPT_BYTES), True
        except _Undecodable:
            if await _past_on_the_wire(raws, limit, decoding.wire):
                return b"", True
            raise
        return b"".join(chunks), False

    def _retry_wait(
        self, result: _Received | _Failure, attempt: int, deadline: float
    ) -> tuple[float | None, str]:
        """How long to wait before the next attempt, or None to stop; and a note on
        why a retryable ending was not retried."""
        if isinstance(result, _Failure):
            if not result.retryable or attempt > self.target.retries:
                return None, ""
            delay = self._backoff(attempt)
        else:
            if result.status not in RETRY_STATUSES or attempt > self.target.retries:
                return None, ""
            after = retry_after_s(result.headers.get("retry-after"), self._now())
            if after is not None and after > RETRY_AFTER_MAX_S:
                return None, (
                    f"; not retried: Retry-After {after:g} s is over the "
                    f"{RETRY_AFTER_MAX_S:g} s rag-crucible waits"
                )
            delay = after if after is not None else self._backoff(attempt)
        if self._clock() + delay >= deadline:
            return None, (
                f"; not retried: waiting {delay:.3g} s would pass "
                f"timeout_s={self.target.timeout_s:g} s"
            )
        return delay, ""

    def _backoff(self, attempt: int) -> float:
        return self._rng.uniform(0.0, min(BACKOFF_MAX_S, BACKOFF_BASE_S * 2 ** (attempt - 1)))

    def _finish(self, result: _Received | _Failure, attempts: int, note: str, question: str) -> Any:
        tried = f" (after {attempts} attempts)" if attempts > 1 else ""
        if isinstance(result, _Failure):
            error = {
                "transport": HttpTransportError,
                "timeout": HttpTimeoutError,
                "malformed": HttpMalformedError,
            }.get(result.kind, HttpRequestError)
            raise error(self._clean(f"{self.label} {result.text}{tried}{note}"), attempts=attempts)
        status = result.status
        if 300 <= status < 400:
            raise HttpStatusError(self._redirect(result, tried), attempts=attempts, status=status)
        if status in self.target.refusal_status:
            return self._refusal(result, attempts)
        if 200 <= status < 300:
            return self._reply(result, attempts, question)
        hint = ""
        if status == 422:
            found = fastapi_hint(_json_or_none(result.body), self.target.request)
            hint = f" {found};" if found else ""
        if result.undecodable:
            shown = f"(a body {result.undecodable}, not shown)"
        elif result.over_cap and not result.body:  # not read, or none of it decoded
            shown = f"(a body over {self.max_response_bytes} bytes, not shown)"
        elif result.over_cap:
            excerpt = self._excerpt(result.body, question)
            shown = f"{excerpt} (over the size cap; first part shown)"
        else:
            shown = self._excerpt(result.body, question)
        raise HttpStatusError(
            self._clean(f"{self.label} answered HTTP {status}{tried}{note}:{hint} {shown}"),
            attempts=attempts,
            status=status,
        )

    def _reply(self, result: _Received, attempts: int, question: str) -> Any:
        status = result.status
        if result.over_cap:
            raise HttpMalformedError(self._too_large(status), attempts=attempts, status=status)
        data, problem = None, ""
        if result.undecodable:
            problem = f"a body {result.undecodable}"
        elif not result.body:
            problem = "an empty body"
        else:
            try:
                data = json.loads(result.body)
            except (ValueError, RecursionError):
                excerpt = self._excerpt(result.body, question)
                problem = f"a body that is not JSON ({result.content_type}): {excerpt}"
        if problem:
            raise HttpMalformedError(
                self._clean(f"{self.label} answered HTTP {status} with {problem}"),
                attempts=attempts,
                status=status,
            )
        mapping = self.target.response
        if mapping is None:
            return data
        try:
            return mapping.apply(data)
        except MalformedResponse as exc:
            problem = str(exc)
        raise HttpMalformedError(
            self._clean(f"{self.label} answered HTTP {status}, but {problem}"),
            attempts=attempts,
            status=status,
        )

    def _refusal(self, result: _Received, attempts: int) -> RefusedResponse:
        status = result.status
        if result.over_cap:
            raise HttpMalformedError(self._too_large(status), attempts=attempts, status=status)
        # A body not read (``undecodable``) is empty here: its status still makes it a
        # refusal, and the contexts it may carry read as not reported (None), as for
        # a body that is not JSON.
        try:
            contexts = refusal_contexts(
                _json_or_none(result.body),
                mapping=self.target.response,
                contexts_key=self.target.contexts_key,
            )
        except MalformedResponse as exc:
            problem = str(exc)
        else:
            return RefusedResponse(answer="", contexts=contexts, abstained=True, status=status)
        raise HttpMalformedError(
            self._clean(f"{self.label} answered HTTP {status} (a declared refusal), but {problem}"),
            attempts=attempts,
            status=status,
        )

    # -- messages

    def _redirect(self, result: _Received, tried: str) -> str:
        location = result.headers.get("location")
        where = (
            f"a redirect to {_shown_location(self.url.url, location)}"
            if location
            else ("a redirect with no Location")
        )
        return self._clean(
            f"{self.label} answered HTTP {result.status}{tried}, {where}; redirects are not "
            "followed, so that only the disclosed host is contacted: set target.url to the "
            "address the service answers at"
        )

    def _too_large(self, status: int) -> str:
        return self._clean(
            f"{self.label} answered HTTP {status} with a body over "
            f"{self.max_response_bytes} bytes, which rag-crucible stops reading"
        )

    def _past_timeout(self) -> str:
        return f"exceeded timeout_s={self.target.timeout_s:g} s"

    def _excerpt(self, body: bytes, question: str) -> str:
        """``body``'s first 300 characters, its whitespace collapsed: an echo of
        ``question`` replaced first, then secrets, then the cut."""
        decoded = without_question(body[:_EXCERPT_BYTES].decode("utf-8", "replace"), question)
        text = " ".join(decoded.split())
        return cap(self.scrubber.text(text), EXCERPT_CHARS) if text else "(empty body)"

    def _clean(self, message: str) -> str:
        return scrub_and_cap(message, self.scrubber)


# ------------------------------------------------------------------------- helpers


def retry_after_s(value: str | None, now: datetime) -> float | None:
    """``Retry-After`` in seconds: delay-seconds or an HTTP date (a past one is 0).
    None when absent or unreadable."""
    if value is None:
        return None
    text = value.strip()
    if re.fullmatch(r"[0-9]+(\.[0-9]+)?", text):
        return float(text)
    try:
        when = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - now).total_seconds())


def fastapi_hint(data: Any, request: RequestTemplate) -> str | None:
    """For a 422 body of FastAPI's shape (``{"detail": [{"loc": [...], "type":
    "missing", ...}]}``): which fields the service wanted and where to write them.
    A field is missing by its error type, ``missing`` (FastAPI on pydantic 2) or
    ``value_error.missing`` (on pydantic 1), never by its ``msg``, which is prose."""
    if not isinstance(data, Mapping) or not isinstance(data.get("detail"), list):
        return None
    missing: list[tuple[str, str]] = []
    for entry in data["detail"]:
        if not isinstance(entry, Mapping):
            continue
        loc, kind = entry.get("loc"), entry.get("type")
        if not isinstance(loc, list) or len(loc) < 2 or loc[0] not in ("body", "query"):
            continue
        if not all(isinstance(part, str | int) and not isinstance(part, bool) for part in loc):
            continue
        if kind in ("missing", "value_error.missing"):
            missing.append((str(loc[0]), ".".join(str(part) for part in loc[1:])))
    if not missing:
        return None
    default_in = "query" if request.method == "GET" else "body"
    source, field = missing[0]
    if (
        len(missing) == 1
        and request.default_key is not None
        and source == default_in
        and "." not in field
    ):
        return f"your service wants `{field}`; pass `--input-key {field}` (target.input_key)"
    names = ", ".join(f"`{name}`" for _, name in missing)
    sources = {src for src, _ in missing}
    where = (
        "target.body"
        if sources == {"body"}
        else "target.params"
        if sources == {"query"}
        else "target.body and target.params"
    )
    return f"your service wants {names}; write them in {where}"


class _Undecodable(Exception):
    """A body within the cap in a Content-Encoding rag-crucible does not undo, or
    that does not decode; the message completes "a body ...". The reply's status
    still decides how the call ends."""


class _OverCap(Exception):
    """A stage of decoding passed the cap."""


def _codings(headers: httpx.Headers) -> list[str]:
    """The body's content codings, in the order the service applied them (identity
    dropped). Raises ``_Undecodable`` naming one this module does not undo."""
    listed = (c.strip().lower() for c in headers.get_list("content-encoding", split_commas=True))
    codings = [c for c in listed if c and c != "identity"]
    for coding in codings:
        if coding not in _WBITS:
            raise _Undecodable(
                f"in Content-Encoding {coding}, which rag-crucible does not decode "
                "(it asks for identity, and undoes gzip and deflate)"
            )
    return codings


class _Inflate:
    """One gzip or deflate layer, undone at most ``_DECODE_STEP`` bytes at a time:
    zlib is given that ``max_length`` and the input it has not consumed is fed
    back, so one small chunk never inflates whole."""

    def __init__(self, coding: str) -> None:
        self.coding = coding
        self.produced = 0
        self._zlib = zlib.decompressobj(_WBITS[coding])
        self._first = True

    def steps(self, data: bytes) -> Iterator[bytes]:
        while True:
            try:
                out = self._zlib.decompress(data, _DECODE_STEP)
            except zlib.error as exc:
                if self.coding == "deflate" and self._first:
                    # Deflate sent without zlib's wrapper: httpx retries it the same way.
                    self._zlib, self._first = zlib.decompressobj(-zlib.MAX_WBITS), False
                    continue
                raise _Undecodable(f"that could not be decoded ({self.coding}: {exc})") from None
            self._first = False
            data = self._zlib.unconsumed_tail
            if out:
                self.produced += len(out)
                yield out
            if not data and len(out) < _DECODE_STEP:
                return  # all input consumed and all output given


class _Decoding:
    """A body's content codings undone in bounded steps, the last applied first.
    Every stage counts against ``limit``: the bytes on the wire and each layer's
    output (the last layer's is counted by the caller, which keeps it)."""

    def __init__(self, codings: list[str], limit: int) -> None:
        self.limit = limit
        self.wire = 0
        self.layers = [_Inflate(coding) for coding in reversed(codings)]

    def feed(self, raw: bytes) -> Iterator[bytes]:
        """The decoded bytes of ``raw``, at most ``_DECODE_STEP`` at a time when
        encoded. Raises ``_OverCap`` or ``_Undecodable``."""
        if not self.layers:
            yield raw
            return
        self.wire += len(raw)
        if self.wire > self.limit:
            raise _OverCap
        yield from self._through(0, raw)

    def _through(self, index: int, data: bytes) -> Iterator[bytes]:
        layer = self.layers[index]
        last = index == len(self.layers) - 1
        for out in layer.steps(data):
            if last:
                yield out
                continue
            if layer.produced > self.limit:
                raise _OverCap
            yield from self._through(index + 1, out)


def _built_as_streamed(transport: httpx.AsyncBaseTransport) -> httpx.AsyncBaseTransport:
    """``transport``, with each reply it built in memory handed on unread.

    httpx reads and decodes a reply built from bytes when it builds it
    (httpx.MockTransport's replies), and keeps the bytes as built in an
    ``httpx.ByteStream``. A new reply over that stream is read as a streamed one
    is: every stage, from the bytes as built to the decoded body, is held to the
    cap. This is decided here, while the stream is still the transport's own: one
    that is not a ``ByteStream`` may be a connection already read, which, read
    again, would wait for bytes that never come."""
    import httpx

    class BuiltAsStreamed(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            response = await transport.handle_async_request(request)
            if response.is_stream_consumed and isinstance(response.stream, httpx.ByteStream):
                return httpx.Response(
                    response.status_code,
                    headers=response.headers,
                    stream=response.stream,
                    extensions=response.extensions,
                )
            return response

        async def aclose(self) -> None:
            await transport.aclose()

    return BuiltAsStreamed()


async def _once(body: bytes) -> AsyncIterator[bytes]:
    """A body already held, given as a stream of one chunk."""
    yield body


async def _past_on_the_wire(raws: AsyncIterator[bytes], limit: int, counted: int) -> bool:
    """Whether a body passes ``limit`` on the wire: ``counted`` bytes of it already
    read, the rest in ``raws``, read without being kept until it passes or ends."""
    if counted <= limit:
        async for raw in raws:
            counted += len(raw)
            if counted > limit:
                break
    return counted > limit


def _first(chunks: list[bytes], size: int) -> bytes:
    """The first ``size`` bytes of ``chunks``, joined without copying the rest."""
    head = bytearray()
    for chunk in chunks:
        head += chunk[: size - len(head)]
        if len(head) >= size:
            break
    return bytes(head)


def _json_or_none(body: bytes) -> Any:
    try:
        return json.loads(body) if body else None
    except (ValueError, RecursionError):
        return None


def _describe(exc: BaseException) -> str:
    """An httpx exception's type and message; the caller scrubs it."""
    try:
        detail = str(exc)
    except Exception:
        detail = ""
    return f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__


def _shown_location(base: str, location: str) -> str:
    """A redirect's target, made absolute against the request URL and printed as
    the disclosure prints a destination (no credentials, query or fragment)."""
    import httpx

    from rag_crucible.dataflow import _shown

    try:
        absolute = str(httpx.URL(base).join(location))
    except (httpx.InvalidURL, ValueError, TypeError):
        absolute = location
    return _shown(absolute)


def _add_secret(scrubber: Scrubber, name: str, value: str) -> None:
    """Scrub ``value`` from now on as written, URL-encoded and JSON-escaped."""
    import httpx

    query = str(httpx.QueryParams({"k": value}))[2:]
    for variant in (
        value,
        query,
        quote(value, safe=""),
        quote_plus(value, safe=""),
        json.dumps(value)[1:-1],
        json.dumps(value, ensure_ascii=False)[1:-1],
    ):
        scrubber.add(name, variant)


class _LogScrubber(logging.Filter):
    """Scrubs the records of httpx's and httpcore's loggers with the scrubber of
    every open answerer: httpx logs every request's URL at INFO, query string and
    all. Answerers are registered, not scrubbers, so closing one leaves another
    that shares its scrubber (the run's) scrubbing."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._answerers: weakref.WeakSet[HttpAnswerer] = weakref.WeakSet()
        self._installed = False

    def attach(self, answerer: HttpAnswerer) -> None:
        with self._lock:
            self._answerers.add(answerer)
            if not self._installed:
                for name in _HTTP_LOGGERS:
                    logging.getLogger(name).addFilter(self)
                self._installed = True

    def detach(self, answerer: HttpAnswerer) -> None:
        with self._lock:
            self._answerers.discard(answerer)

    def filter(self, record: logging.LogRecord) -> bool:
        with self._lock:  # records come from any thread; a WeakSet is not thread-safe
            scrubbers = list({id(a.scrubber): a.scrubber for a in self._answerers}.values())
        if not scrubbers:
            return True
        try:
            message = record.getMessage()
        except Exception:
            return True
        scrubbed = message
        for scrubber in scrubbers:
            scrubbed = scrubber.text(scrubbed)
        if scrubbed != message:
            record.msg, record.args = scrubbed, None
        return True


_LOG_SCRUBBER = _LogScrubber()
