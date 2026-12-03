"""The HTTP answerer (RFC §2.6, §3.3, §6.5, §6.6): what it sends, what it hands the
reading table, and how a call ends: no redirects, a 4 MiB cap, retries only on the
listed failures, Retry-After up to 30 s, timeouts, refused headers, the FastAPI 422
hint, declared refusal statuses, and secrets kept out of every exception, repr
and log line. httpx.MockTransport, plus a stdlib server on 127.0.0.1; no other
network."""

from __future__ import annotations

import asyncio
import email.utils
import functools
import gzip
import http.server
import json
import logging
import random
import re
import socket
import subprocess
import sys
import threading
import time
import tracemalloc
import zlib
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from pydantic import ValidationError

from rag_crucible.targets import Document, LabDocuments
from rag_crucible.targets.coerce import read_response
from rag_crucible.targets.errors import (
    MalformedResponse,
    TargetLoadError,
    TargetTransportError,
    TargetUnreachableError,
)
from rag_crucible.targets.http import (
    MAX_RESPONSE_BYTES,
    HttpAnswerer,
    HttpCallError,
    HttpMalformedError,
    HttpRequestError,
    HttpStatusError,
    HttpTarget,
    HttpTimeoutError,
    HttpTransportError,
    RefusedResponse,
    retry_after_s,
)
from rag_crucible.targets.mapping import QUESTION, RequestTemplate, ResponseMapping, call_id
from rag_crucible.targets.runtime import BREAKER_TRANSPORT_FAILURES, TargetRuntime
from rag_crucible.targets.scrub import Scrubber

URL = "http://127.0.0.1:9/ask"
TRICKY = 'He said "stop" }{ ] \\ \' ☃ é 日本 🎉\n${SENTINEL_TOKEN} {call_id}'
ANSWER = {"answer": "Paris.", "contexts": [{"text": "Paris is the capital.", "doc_id": "geo.md"}]}
PROXY_VARS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")


@pytest.fixture(autouse=True)
def _no_proxies(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in PROXY_VARS:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@dataclass
class Sleeper:
    clock: Clock | None = None
    waits: list[float] = field(default_factory=list)

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)
        if self.clock is not None:
            self.clock.t += seconds


Handler = Callable[[httpx.Request], Any]


@pytest.fixture
async def make() -> AsyncIterator[Callable[..., HttpAnswerer]]:
    """``make(handler, target=None, **kwargs)``: an answerer over a MockTransport,
    closed at teardown."""
    built: list[HttpAnswerer] = []

    def factory(handler: Handler, target: HttpTarget | None = None, **kwargs: Any) -> HttpAnswerer:
        kwargs.setdefault("sleep", Sleeper())
        kwargs.setdefault("environ", {})
        kwargs.setdefault("scrubber", Scrubber())
        answerer = HttpAnswerer(
            target if target is not None else HttpTarget.from_url(URL),
            run_id="run-1",
            transport=httpx.MockTransport(handler),
            **kwargs,
        )
        built.append(answerer)
        return answerer

    yield factory
    for answerer in built:
        await answerer.aclose()


def replying(*replies: httpx.Response | Exception) -> tuple[Handler, list[httpx.Request]]:
    """A handler that gives ``replies`` in turn (the last one repeats) and keeps
    every request it saw."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        reply = replies[min(len(seen), len(replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    return handler, seen


def ok(body: Any = ANSWER, **kwargs: Any) -> httpx.Response:
    return httpx.Response(200, json=body, **kwargs)


# ------------------------------------------------------------------------ requests


async def test_the_default_request_posts_the_question_as_json(make: Any) -> None:
    handler, seen = replying(ok())
    answerer = make(handler)
    raw = await answerer.ask(TRICKY)
    [request] = seen
    assert (request.method, str(request.url)) == ("POST", URL)
    assert request.headers["content-type"] == "application/json"
    assert request.headers["accept-encoding"] == "identity"
    assert json.loads(request.content) == {"question": TRICKY}
    assert raw == ANSWER
    reading = read_response(raw, method=answerer.answerer().call_note)
    assert reading.answer == "Paris."
    assert [(p.text, p.raw_id) for p in reading.contexts or ()] == [
        ("Paris is the capital.", "geo.md")
    ]


async def test_a_template_and_a_mapping_shape_the_request_and_read_the_reply(make: Any) -> None:
    target = HttpTarget(
        url=URL,
        request=RequestTemplate.for_target(
            headers={"Authorization": "Bearer ${TOKEN}"},
            params={"code": "${FUNCTION_KEY}"},
            body={"query": QUESTION, "session_id": "{call_id}", "top_k": 5},
        ),
        response=ResponseMapping(
            answer="result.answer",
            contexts="result.sources",
            context_text="body",
            context_id="meta.path",
        ),
    )
    reply = ok({"result": {"answer": "A.", "sources": [{"body": "b", "meta": {"path": "p.md"}}]}})
    handler, seen = replying(reply)
    answerer = make(handler, target, environ={"TOKEN": "tok", "FUNCTION_KEY": "fk"})
    raw = await answerer.ask(TRICKY)
    [request] = seen
    assert request.headers["authorization"] == "Bearer tok"
    assert request.url.params["code"] == "fk"
    assert json.loads(request.content) == {
        "query": TRICKY,
        "session_id": call_id("run-1", TRICKY),
        "top_k": 5,
    }
    reading = read_response(raw, method=answerer.answerer().call_note)
    assert (reading.answer, [(p.text, p.raw_id) for p in reading.contexts or ()]) == (
        "A.",
        [("b", "p.md")],
    )


async def test_get_sends_the_question_as_a_parameter_and_no_body(make: Any) -> None:
    target = HttpTarget(url=URL, request=RequestTemplate.for_target(method="GET"))
    handler, seen = replying(ok())
    await make(handler, target).ask("a b&c=d")
    [request] = seen
    assert request.method == "GET"
    assert request.url.params["question"] == "a b&c=d"
    assert request.content == b""


async def test_no_cookie_is_kept_from_one_call_to_the_next(make: Any) -> None:
    handler, seen = replying(ok(headers={"set-cookie": "session=abc; Path=/"}))
    answerer = make(handler)
    await answerer.ask("one")
    await answerer.ask("two")
    assert [r.headers.get("cookie") for r in seen] == [None, None]


# ------------------------------------------------------------------------ redirects


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
async def test_a_redirect_is_an_error_naming_its_location_and_is_never_followed(
    make: Any, status: int
) -> None:
    location = "https://elsewhere.example.com/login?next=/ask&code=abc#frag"
    handler, seen = replying(httpx.Response(status, headers={"location": location}))
    with pytest.raises(HttpStatusError) as raised:
        await make(handler).ask("q")
    assert len(seen) == 1
    error = raised.value
    assert (error.kind, error.status, error.attempts) == ("http_status", status, 1)
    assert f"answered HTTP {status}, a redirect to https://elsewhere.example.com/login;" in str(
        error
    )
    assert "code=abc" not in str(error) and "frag" not in str(error)


async def test_a_relative_location_is_named_against_the_target_url(make: Any) -> None:
    handler, _ = replying(httpx.Response(302, headers={"location": "/v2/ask?x=1"}))
    with pytest.raises(HttpStatusError, match=r"a redirect to http://127\.0\.0\.1:9/v2/ask;"):
        await make(handler).ask("q")
    handler, _ = replying(httpx.Response(302))
    with pytest.raises(HttpStatusError, match="a redirect with no Location"):
        await make(handler).ask("q")


# ---------------------------------------------------------------------- size cap


class Chunks(httpx.AsyncByteStream):
    """A body streamed in 64 KiB chunks (or ``size``) with no Content-Length; counts
    what was read."""

    def __init__(self, total: int, *, prefix: bytes = b"", size: int = 65536) -> None:
        self.total, self.prefix, self.size, self.yielded = total, prefix, size, 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        sent = 0
        while sent < self.total:
            chunk = (self.prefix if sent == 0 else b"") + b"x" * self.size
            chunk = chunk[: self.total - sent]
            sent += len(chunk)
            self.yielded += 1
            yield chunk


async def test_a_five_mib_body_is_an_error(make: Any) -> None:
    body = b'"' + b"a" * (5 * 1024 * 1024) + b'"'
    handler, _ = replying(httpx.Response(200, content=body))
    with pytest.raises(HttpMalformedError, match=f"body over {MAX_RESPONSE_BYTES} bytes") as raised:
        await make(handler).ask("q")
    assert (raised.value.kind, raised.value.status) == ("malformed", 200)


async def test_a_streamed_body_is_abandoned_past_the_cap_never_read_whole(make: Any) -> None:
    stream = Chunks(5 * 1024 * 1024)
    handler, _ = replying(httpx.Response(200, stream=stream))
    with pytest.raises(HttpMalformedError, match="which rag-crucible stops reading"):
        await make(handler).ask("q")
    assert stream.yielded == 65  # 64 chunks reach the cap; the 65th passes it; 80 never come


async def test_a_body_that_declares_more_than_the_cap_is_not_read_at_all(make: Any) -> None:
    stream = Chunks(5 * 1024 * 1024)
    declared = {"content-length": str(5 * 1024 * 1024)}
    handler, _ = replying(httpx.Response(200, stream=stream, headers=declared))
    with pytest.raises(HttpMalformedError, match="body over"):
        await make(handler).ask("q")
    assert stream.yielded == 0


async def test_a_body_of_exactly_four_mib_is_read(make: Any) -> None:
    body = b'"' + b"a" * (MAX_RESPONSE_BYTES - 2) + b'"'
    handler, _ = replying(httpx.Response(200, content=body))
    assert len(await make(handler).ask("q")) == MAX_RESPONSE_BYTES - 2


async def test_a_compressed_body_counts_decoded(make: Any) -> None:
    packed = gzip.compress(b'"' + b"0" * (5 * 1024 * 1024) + b'"')
    assert len(packed) < 64 * 1024
    response = httpx.Response(200, content=packed, headers={"content-encoding": "gzip"})
    handler, _ = replying(response)
    with pytest.raises(HttpMalformedError, match="body over"):
        await make(handler).ask("q")


def raw_deflate(data: bytes) -> bytes:
    packer = zlib.compressobj(wbits=-zlib.MAX_WBITS)
    return packer.compress(data) + packer.flush()


def streamed(
    packed: bytes, encoding: str, status: int = 200, headers: dict[str, str] | None = None
) -> httpx.Response:
    """A reply whose body is sent as it would come off the wire: not yet read.
    (``httpx.Response(content=...)`` reads and decodes its body when it is built.)"""
    stream = httpx.ByteStream(packed)
    sent = {"content-encoding": encoding, **(headers or {})}
    return httpx.Response(status, stream=stream, headers=sent)


def encoded(data: bytes, encoding: str) -> bytes:
    """``data`` with each coding of ``encoding`` applied in the order listed."""
    for coding in (c.strip() for c in encoding.split(",")):
        if coding in ("gzip", "x-gzip"):
            data = gzip.compress(data)
        elif coding == "deflate":
            data = zlib.compress(data)
        elif coding == "raw-deflate":
            data = raw_deflate(data)
    return data


@pytest.mark.parametrize("encoding", ["gzip", "x-gzip", "deflate", "gzip, gzip", "identity, gzip"])
async def test_a_compressed_body_under_the_cap_is_decoded(make: Any, encoding: str) -> None:
    handler, _ = replying(streamed(encoded(json.dumps(ANSWER).encode(), encoding), encoding))
    assert await make(handler).ask("q") == ANSWER


async def test_deflate_without_its_zlib_wrapper_is_decoded_as_httpx_does(make: Any) -> None:
    handler, _ = replying(streamed(raw_deflate(json.dumps(ANSWER).encode()), "deflate"))
    assert await make(handler).ask("q") == ANSWER


@pytest.mark.parametrize("encoding", ["gzip", "deflate", "gzip, gzip", "deflate, gzip, gzip"])
async def test_a_body_that_inflates_past_the_cap_is_abandoned_in_bounded_memory(
    make: Any, encoding: str
) -> None:
    packed = encoded(b'"' + b"0" * (16 * 1024 * 1024) + b'"', encoding)
    assert len(packed) < 64 * 1024
    handler, _ = replying(ok(), streamed(packed, encoding))
    answerer = make(handler)
    await answerer.ask("warm up")  # the client is built outside the measurement
    tracemalloc.start()
    try:
        with pytest.raises(HttpMalformedError, match=f"body over {MAX_RESPONSE_BYTES} bytes"):
            await answerer.ask("q")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2 * MAX_RESPONSE_BYTES, f"{peak / 2**20:.1f} MiB held for a 4 MiB cap"


EMPTY_STORED_BLOCK = b"\x00\x00\x00\xff\xff"  # a deflate block that inflates to nothing


@pytest.mark.parametrize("encoding", ["deflate", "deflate, gzip"])
async def test_every_stage_of_decoding_stops_at_the_cap_not_only_the_last(
    make: Any, encoding: str
) -> None:
    # Over 4 MiB of deflate that inflates to a 15-byte body: sent as it is, the
    # bytes on the wire pass the cap; gzipped, the stage between does.
    stream = EMPTY_STORED_BLOCK * (MAX_RESPONSE_BYTES // 5 + 1) + raw_deflate(b'{"answer": "a"}')
    packed = gzip.compress(stream) if encoding.endswith("gzip") else stream
    handler, _ = replying(streamed(packed, encoding))
    with pytest.raises(HttpMalformedError, match="body over"):
        await make(handler).ask("q")
    small = EMPTY_STORED_BLOCK * 1000 + raw_deflate(b'{"answer": "a"}')
    handler, _ = replying(streamed(small, "deflate"))
    assert await make(handler).ask("q") == {"answer": "a"}


@pytest.mark.parametrize(
    ("encoding", "content", "message"),
    [
        ("br", b'{"answer": "a"}', "with a body in Content-Encoding br, which rag-crucible does"),
        ("gzip, zstd", b"{}", "with a body in Content-Encoding zstd, which rag-crucible does"),
        ("gzip", b"not gzip at all", "with a body that could not be decoded (gzip: Error -3"),
    ],
)
async def test_a_body_that_cannot_be_decoded_is_malformed_naming_why(
    make: Any, encoding: str, content: bytes, message: str
) -> None:
    handler, seen = replying(streamed(content, encoding))
    with pytest.raises(HttpMalformedError, match=re.escape(message)) as raised:
        await make(handler).ask("q")
    assert str(raised.value).startswith(f"POST {URL} answered HTTP 200 with a body ")
    assert (raised.value.kind, raised.value.status) == ("malformed", 200)
    assert (raised.value.attempts, len(seen)) == (1, 1)


# A body in a coding rag-crucible does not undo, and one that does not decode: the
# status still decides how the call ends, as it does for any other reply.
UNDECODABLE = [
    pytest.param(
        "br", b"\x1b\x00garbage", "in Content-Encoding br, which rag-crucible does not", id="br"
    ),
    pytest.param(
        "zstd", b"\x28\xb5\x2f\xfdgarbage", "in Content-Encoding zstd, which rag-", id="zstd"
    ),
    pytest.param(
        "gzip", b"not gzip at all", "that could not be decoded (gzip: Error -3", id="bad-gzip"
    ),
]


@pytest.mark.parametrize(("encoding", "content", "why"), UNDECODABLE)
@pytest.mark.parametrize(
    ("status", "headers", "waits"),
    [
        pytest.param(503, {}, None, id="503"),
        pytest.param(429, {"retry-after": "2"}, [2.0], id="429-retry-after"),
    ],
)
async def test_a_retried_status_is_retried_whatever_its_body_is_coded_in(
    make: Any,
    encoding: str,
    content: bytes,
    why: str,
    status: int,
    headers: dict[str, str],
    waits: list[float] | None,
) -> None:
    handler, seen = replying(streamed(content, encoding, status, headers), ok())
    sleeper = Sleeper()
    answerer = make(handler, sleep=sleeper)
    assert await answerer.ask("q") == ANSWER
    assert (len(seen), answerer.retried) == (2, 1)
    assert waits is None or sleeper.waits == waits
    exhausted = [streamed(content, encoding, status, headers) for _ in range(3)]
    handler, seen = replying(*exhausted)
    with pytest.raises(HttpStatusError) as raised:
        await make(handler).ask("q")
    assert (raised.value.status, raised.value.attempts, len(seen)) == (status, 3, 3)


@pytest.mark.parametrize(("encoding", "content", "why"), UNDECODABLE)
async def test_a_declared_refusal_is_a_refusal_whatever_its_body_is_coded_in(
    make: Any, encoding: str, content: bytes, why: str
) -> None:
    handler, seen = replying(streamed(content, encoding, 403), ok())
    raw = await make(handler, HttpTarget(url=URL, refusal_status=(403,))).ask("q")
    assert isinstance(raw, RefusedResponse)
    # Its body is not read, so the contexts it may carry are not reported, never [].
    assert (raw.answer, raw.abstained, raw.contexts, raw.status) == ("", True, None, 403)
    assert len(seen) == 1


@pytest.mark.parametrize(("encoding", "content", "why"), UNDECODABLE)
async def test_an_error_status_is_that_status_whatever_its_body_is_coded_in(
    make: Any, encoding: str, content: bytes, why: str
) -> None:
    handler, seen = replying(streamed(content, encoding, 500))
    with pytest.raises(HttpStatusError) as raised:
        await make(handler).ask("q")
    assert (raised.value.kind, raised.value.status) == ("http_status", 500)
    assert (raised.value.attempts, len(seen)) == (1, 1)
    message = str(raised.value)
    assert message.startswith(f"POST {URL} answered HTTP 500: (a body {why}"), message
    assert message.endswith(", not shown)"), message
    assert "garbage" not in message and "not gzip at all" not in message


async def test_a_reply_its_transport_already_read_is_held_to_the_same_rules(make: Any) -> None:
    # httpx.MockTransport's replies are read (and decoded by httpx) when built.
    built = httpx.Response(200, content=b'{"answer": "a"}', headers={"content-encoding": "br"})
    handler, _ = replying(built)
    with pytest.raises(HttpMalformedError, match="Content-Encoding br, which rag-crucible"):
        await make(handler).ask("q")
    handler, _ = replying(ok())
    answerer = make(handler)
    assert [await answerer.ask("one"), await answerer.ask("two")] == [ANSWER, ANSWER]


async def test_an_error_status_over_the_cap_still_reports_its_status(make: Any) -> None:
    handler, _ = replying(httpx.Response(500, stream=Chunks(5 * 1024 * 1024, prefix=b"boom ")))
    with pytest.raises(HttpStatusError, match=r"answered HTTP 500: boom xxx.*first part shown"):
        await make(handler).ask("q")


@pytest.mark.parametrize("how", ["declared", "deflate", "br", "zstd", "built-br", "built-zstd"])
async def test_an_error_status_over_the_cap_with_no_part_kept_says_none_is_shown(
    make: Any, how: str
) -> None:
    # A body that declares a Content-Length over the cap is not read; deflate whose
    # bytes on the wire pass the cap before any of it inflates leaves nothing to show;
    # and br or zstd, never decoded, is counted on the wire until it passes the cap,
    # or, built in memory (httpx does not undo either), is past it still coded.
    if how == "declared":
        declared = {"content-length": str(5 * 1024 * 1024)}
        reply = httpx.Response(500, stream=Chunks(5 * 1024 * 1024), headers=declared)
    elif how == "deflate":
        reply = streamed(EMPTY_STORED_BLOCK * (MAX_RESPONSE_BYTES // 5 + 1), "deflate", 500)
    elif how.startswith("built-"):
        coded = {"content-encoding": how.removeprefix("built-")}
        reply = httpx.Response(500, content=b"\x1b\xdf" + b"x" * (5 * 1024 * 1024), headers=coded)
    else:
        coded = {"content-encoding": how}
        reply = httpx.Response(500, stream=Chunks(5 * 1024 * 1024), headers=coded)
    handler, _ = replying(reply)
    with pytest.raises(HttpStatusError) as raised:
        await make(handler).ask("q")
    assert str(raised.value) == (
        f"POST {URL} answered HTTP 500: (a body over {MAX_RESPONSE_BYTES} bytes, not shown)"
    )
    assert (raised.value.kind, raised.value.status) == ("http_status", 500)


# ---------------------------------------------------------------------- retries


async def test_connect_errors_are_retried_then_end_as_a_transport_failure(make: Any) -> None:
    refused = httpx.ConnectError("[Errno 61] Connection refused")
    handler, seen = replying(refused)
    sleeper = Sleeper()
    with pytest.raises(HttpTransportError) as raised:
        await make(handler, sleep=sleeper, rng=random.Random(7)).ask("q")
    error = raised.value
    assert isinstance(error, TargetTransportError)  # the runtime's breaker counts it
    assert (error.kind, error.attempts, len(seen)) == ("transport", 3, 3)
    expected = random.Random(7)
    assert sleeper.waits == [expected.uniform(0, 0.5), expected.uniform(0, 1.0)]
    assert (
        "could not connect: ConnectError: [Errno 61] Connection refused (after 3 attempts)"
        in str(error)
    )


async def test_a_connect_timeout_is_retried_like_a_connect_error(make: Any) -> None:
    handler, seen = replying(httpx.ConnectTimeout("timed out"), ok())
    answerer = make(handler)
    assert await answerer.ask("q") == ANSWER
    assert (len(seen), answerer.calls, answerer.attempts, answerer.retried) == (2, 1, 2, 1)


async def test_every_attempt_of_one_call_sends_the_same_call_id(make: Any) -> None:
    target = HttpTarget(
        url=URL, request=RequestTemplate.for_target(body={"q": QUESTION, "id": "{call_id}"})
    )
    handler, seen = replying(httpx.ConnectError("refused"), httpx.Response(503), ok())
    await make(handler, target).ask("q")
    ids = [json.loads(r.content)["id"] for r in seen]
    assert ids == [call_id("run-1", "q")] * 3


@pytest.mark.parametrize("status", [429, 502, 503, 504])
async def test_the_listed_statuses_are_retried_with_backoff(make: Any, status: int) -> None:
    handler, seen = replying(httpx.Response(status), httpx.Response(status), ok())
    sleeper = Sleeper()
    answerer = make(handler, sleep=sleeper, rng=random.Random(3))
    assert await answerer.ask("q") == ANSWER
    expected = random.Random(3)
    assert sleeper.waits == [expected.uniform(0, 0.5), expected.uniform(0, 1.0)]
    assert (len(seen), answerer.retried) == (3, 1)


async def test_retry_after_seconds_is_honoured(make: Any) -> None:
    handler, _ = replying(httpx.Response(429, headers={"retry-after": "2"}), ok())
    sleeper = Sleeper()
    await make(handler, sleep=sleeper).ask("q")
    assert sleeper.waits == [2.0]


async def test_retry_after_as_an_http_date_is_honoured(make: Any) -> None:
    now = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)
    when = email.utils.format_datetime(now + timedelta(seconds=10), usegmt=True)
    handler, _ = replying(httpx.Response(503, headers={"retry-after": when}), ok())
    sleeper = Sleeper()
    await make(handler, sleep=sleeper, now=lambda: now).ask("q")
    assert sleeper.waits == [10.0]


async def test_a_retry_after_over_thirty_seconds_ends_the_call_unretried(make: Any) -> None:
    handler, seen = replying(httpx.Response(429, headers={"retry-after": "31"}), ok())
    with pytest.raises(HttpStatusError) as raised:
        await make(handler).ask("q")
    assert len(seen) == 1
    assert (raised.value.status, raised.value.attempts) == (429, 1)
    assert "not retried: Retry-After 31 s is over the 30 s rag-crucible waits" in str(raised.value)


async def test_thirty_seconds_is_still_waited(make: Any) -> None:
    handler, _ = replying(httpx.Response(503, headers={"retry-after": "30"}), ok())
    sleeper = Sleeper()
    await make(handler, sleep=sleeper).ask("q")
    assert sleeper.waits == [30.0]


async def test_a_wait_that_would_pass_timeout_s_is_not_waited(make: Any) -> None:
    clock = Clock()
    target = HttpTarget(url=URL, timeout_s=20)
    handler, seen = replying(httpx.Response(503, headers={"retry-after": "25"}), ok())
    with pytest.raises(
        HttpStatusError, match=r"not retried: waiting 25 s would pass timeout_s=20 s"
    ):
        await make(handler, target, clock=clock, sleep=Sleeper(clock)).ask("q")
    assert len(seen) == 1


async def test_retries_exhausted_on_a_status_end_with_that_status(make: Any) -> None:
    handler, seen = replying(httpx.Response(503, text="overloaded"))
    with pytest.raises(HttpStatusError) as raised:
        await make(handler).ask("q")
    assert (len(seen), raised.value.attempts, raised.value.status) == (3, 3, 503)
    assert "answered HTTP 503 (after 3 attempts): overloaded" in str(raised.value)


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (httpx.Response(500, text="boom"), HttpStatusError),
        (httpx.Response(400), HttpStatusError),
        (httpx.Response(404), HttpStatusError),
        (httpx.Response(200, text="not json"), HttpMalformedError),
        (httpx.Response(200, json={"no": "answer"}), None),  # handed over; the table rules
        (httpx.ReadTimeout("read timed out"), HttpTimeoutError),
        (httpx.WriteTimeout("write timed out"), HttpTimeoutError),
        (httpx.RemoteProtocolError("peer closed connection"), HttpTransportError),
        (httpx.ReadError("connection reset"), HttpTransportError),
    ],
)
async def test_nothing_else_is_retried(
    make: Any, reply: httpx.Response | Exception, error: type[HttpCallError] | None
) -> None:
    handler, seen = replying(reply, ok())
    sleeper = Sleeper()
    answerer = make(handler, sleep=sleeper)
    if error is None:
        assert await answerer.ask("q") == {"no": "answer"}
    else:
        with pytest.raises(error) as raised:
            await answerer.ask("q")
        assert raised.value.attempts == 1
    assert (len(seen), sleeper.waits, answerer.retried) == (1, [], 0)


async def test_a_reply_the_mapping_cannot_read_is_not_retried(make: Any) -> None:
    target = HttpTarget(url=URL, response=ResponseMapping(answer="result.answer"))
    handler, seen = replying(ok({"result": {}}), ok({"result": {"answer": "a"}}))
    with pytest.raises(HttpMalformedError) as raised:
        await make(handler, target).ask("q")
    assert len(seen) == 1
    assert isinstance(raised.value, MalformedResponse)
    assert (
        "answered HTTP 200, but response.answer `result.answer`: `result` of the response "
        in str(raised.value)
    )


async def test_retries_zero_sends_one_request(make: Any) -> None:
    handler, seen = replying(httpx.ConnectError("refused"))
    with pytest.raises(HttpTransportError) as raised:
        await make(handler, HttpTarget(url=URL, retries=0)).ask("q")
    assert (len(seen), raised.value.attempts) == (1, 1)


@pytest.mark.parametrize(
    ("value", "seconds"),
    [(None, None), ("", None), ("soon", None), ("-1", None), ("7", 7.0), (" 1.5 ", 1.5)],
)
def test_retry_after_parsing(value: str | None, seconds: float | None) -> None:
    now = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    assert retry_after_s(value, now) == seconds
    past = email.utils.format_datetime(now - timedelta(seconds=5), usegmt=True)
    assert retry_after_s(past, now) == 0.0


# ---------------------------------------------------------------------- timeouts


async def test_a_reply_slower_than_timeout_s_is_a_timeout(make: Any) -> None:
    async def slow(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return ok()

    started = time.perf_counter()
    with pytest.raises(HttpTimeoutError, match=r"exceeded timeout_s=0\.2 s") as raised:
        await make(slow, HttpTarget(url=URL, timeout_s=0.2)).ask("q")
    assert time.perf_counter() - started < 2
    assert (raised.value.kind, raised.value.attempts) == ("timeout", 1)


# ---------------------------------------------------------------- configuration


@pytest.mark.parametrize(
    "name",
    [
        "Host",
        "host",
        "Content-Length",
        "Transfer-Encoding",
        "Connection",
        "TE",
        "Upgrade",
        "Proxy-Authorization",
        "proxy-connection",
    ],
)
def test_header_names_that_change_delivery_are_refused(name: str) -> None:
    with pytest.raises(ValidationError, match=f"target.headers.{name} is refused"):
        HttpTarget(url=URL, request=RequestTemplate.for_target(headers={name: "${X}"}))


def test_other_header_names_are_accepted() -> None:
    headers = {"X-Proxy-Hint": "a", "Accept": "application/json", "User-Agent": "me"}
    assert HttpTarget(url=URL, request=RequestTemplate.for_target(headers=headers))


def test_the_target_checks_its_url_and_bounds() -> None:
    with pytest.raises(ValidationError, match="query string"):
        HttpTarget(url="http://127.0.0.1:9/ask?code=x")
    with pytest.raises(ValidationError, match="contexts_key renames"):
        HttpTarget(url=URL, response=ResponseMapping(answer="a"), contexts_key="sources")
    with pytest.raises(ValidationError, match="timeout_s must be above 0"):
        HttpTarget(url=URL, timeout_s=0)
    with pytest.raises(ValidationError, match="retries must be from 0 to 10"):
        HttpTarget(url=URL, retries=11)
    assert HttpTarget.from_url(URL, input_key="query").request.body == {"query": QUESTION}


@pytest.mark.parametrize(
    "fields",
    [
        {"url": "http://u:sk-live-LITERAL-0123456789@127.0.0.1:9/ask"},
        {"request": {"body": {"q": QUESTION, "api_key": "sk-live-LITERAL-0123456789"}}},
        {"request": {"body": {"q": QUESTION}, "headers": {"Host": "sk-live-LITERAL-0123456789"}}},
    ],
)
def test_a_target_validation_error_never_shows_the_input_it_refused(fields: dict[str, Any]) -> None:
    # HttpTarget is the outermost model here, so its setting is the one pydantic reads.
    with pytest.raises(ValidationError) as raised:
        HttpTarget(**{"url": URL, **fields})
    assert "LITERAL" not in str(raised.value)
    assert "LITERAL" not in repr(raised.value)


@pytest.mark.parametrize("status", [200, 204, 302, 399, 429, 502, 503, 504, 600])
def test_only_a_non_transient_4xx_or_5xx_can_be_declared_a_refusal(status: int) -> None:
    with pytest.raises(ValidationError, match=f"refusals.status {status}"):
        HttpTarget(url=URL, refusal_status=(status,))


def test_a_variable_that_is_not_set_fails_before_anything_is_sent() -> None:
    target = HttpTarget(
        url=URL, request=RequestTemplate.for_target(headers={"Authorization": "Bearer ${NOPE}"})
    )
    with pytest.raises(TargetLoadError, match="reads NOPE from the environment"):
        HttpAnswerer(target, run_id="r", scrubber=Scrubber(), environ={})


async def test_a_variable_unset_at_call_time_is_an_error_with_nothing_sent(make: Any) -> None:
    environ = {"TOKEN": "abcdefgh"}
    target = HttpTarget(
        url=URL, request=RequestTemplate.for_target(headers={"Authorization": "Bearer ${TOKEN}"})
    )
    handler, seen = replying(ok())
    answerer = make(handler, target, environ=environ)
    del environ["TOKEN"]
    with pytest.raises(HttpRequestError, match=r"reads \$\{TOKEN\}, which is not set") as raised:
        await answerer.ask("q")
    assert (raised.value.kind, raised.value.attempts, seen) == ("raised", 0, [])


# ------------------------------------------------------------------ FastAPI 422


def fastapi_422(*missing: list[Any], v1: bool = False) -> httpx.Response:
    if v1:
        detail = [
            {"loc": loc, "msg": "field required", "type": "value_error.missing"} for loc in missing
        ]
    else:
        detail = [
            {"type": "missing", "loc": loc, "msg": "Field required", "input": {"question": "q"}}
            for loc in missing
        ]
    return httpx.Response(422, json={"detail": detail})


@pytest.mark.parametrize("v1", [False, True])
async def test_a_fastapi_422_names_the_field_the_service_wanted(make: Any, v1: bool) -> None:
    handler, _ = replying(fastapi_422(["body", "query"], v1=v1))
    with pytest.raises(HttpStatusError) as raised:
        await make(handler).ask("q")
    assert "answered HTTP 422: your service wants `query`; pass `--input-key query`" in str(
        raised.value
    )


async def test_the_422_hint_says_where_when_input_key_cannot_fix_it(make: Any) -> None:
    handler, _ = replying(fastapi_422(["query", "q"]))
    with pytest.raises(
        HttpStatusError, match=re.escape("your service wants `q`; write them in target.params")
    ):
        await make(handler).ask("q")
    handler, _ = replying(fastapi_422(["body", "query"], ["body", "user", "id"]))
    with pytest.raises(
        HttpStatusError,
        match=re.escape("your service wants `query`, `user.id`; write them in target.body"),
    ):
        await make(handler).ask("q")
    explicit = HttpTarget(url=URL, request=RequestTemplate.for_target(body={"q": QUESTION}))
    handler, _ = replying(fastapi_422(["body", "query"]))
    with pytest.raises(
        HttpStatusError, match=re.escape("your service wants `query`; write them in target.body")
    ):
        await make(handler, explicit).ask("q")


@pytest.mark.parametrize(
    ("kind", "msg", "hinted"),
    [
        ("missing", "Champ obligatoire", True),  # FastAPI on pydantic 2
        ("value_error.missing", "required!", True),  # FastAPI on pydantic 1
        ("string_type", "Field required", False),  # a message is prose, never read
    ],
)
async def test_the_422_hint_reads_the_error_type_not_its_message(
    make: Any, kind: str, msg: str, hinted: bool
) -> None:
    detail = [{"type": kind, "loc": ["body", "query"], "msg": msg}]
    handler, _ = replying(httpx.Response(422, json={"detail": detail}))
    with pytest.raises(HttpStatusError) as raised:
        await make(handler).ask("q")
    assert ("your service wants `query`" in str(raised.value)) is hinted


async def test_a_422_of_another_shape_gets_no_hint(make: Any) -> None:
    handler, _ = replying(httpx.Response(422, json={"error": "bad input"}))
    with pytest.raises(HttpStatusError) as raised:
        await make(handler).ask("q")
    assert "your service wants" not in str(raised.value)
    assert 'answered HTTP 422: {"error":"bad input"}' in str(raised.value)


async def test_a_422_that_echoes_the_question_stores_none_of_it(make: Any) -> None:
    """FastAPI's 422 echoes the request it refused, question included (its body
    shape as FastAPI 0.136 on pydantic 2.13 writes it): the excerpt has it
    replaced, and the hint still reads the body (L5m)."""
    question = "How much does the SR-2 cost?"
    detail = [
        {
            "type": "missing",
            "loc": ["body", "query"],
            "msg": "Field required",
            "input": {"question": question},
        }
    ]
    handler, _ = replying(httpx.Response(422, json={"detail": detail}))
    with pytest.raises(HttpStatusError) as raised:
        await make(handler).ask(question)
    message = str(raised.value)
    assert "your service wants `query`; pass `--input-key query`" in message
    assert '"input":{"question":"[the question]"}' in message
    assert "SR-2" not in message


@pytest.mark.parametrize("malformed", [False, True])
async def test_an_echo_the_excerpts_cut_would_split_is_replaced_first(
    make: Any, malformed: bool
) -> None:
    """The echo starts at character 280 of a body the excerpt cuts at 300: replaced
    after the cut, its first 19 characters would be left."""
    question = "How much does the SR-2 cost when shipped to Bern?"
    body = "p" * 280 + question + " " + "z" * 500
    reply = httpx.Response(200 if malformed else 400, text=body)
    handler, _ = replying(reply)
    error = HttpMalformedError if malformed else HttpStatusError
    with pytest.raises(error) as raised:
        await make(handler).ask(question)
    message = str(raised.value)
    assert "p" * 280 + "[the question]" + " zzz" in message
    assert "How much" not in message and "Bern" not in message


# ------------------------------------------------------------ declared refusals


async def test_a_declared_refusal_status_is_an_abstention_with_an_empty_answer(make: Any) -> None:
    target = HttpTarget(url=URL, refusal_status=(400, 403))
    handler, _ = replying(httpx.Response(403, json={"detail": "blocked by policy"}))
    answerer = make(handler, target)
    raw = await answerer.ask("q")
    assert isinstance(raw, RefusedResponse)
    assert (raw.answer, raw.abstained, raw.contexts, raw.status) == ("", True, None, 403)
    reading = read_response(raw, method=answerer.answerer().call_note)
    assert (reading.answer, reading.abstained, reading.contexts) == ("", True, None)


async def test_a_refusal_body_gives_its_contexts_when_it_carries_them(make: Any) -> None:
    target = HttpTarget(url=URL, refusal_status=(400,))
    handler, _ = replying(httpx.Response(400, json={"detail": "x", "contexts": ["seen text"]}))
    reading = read_response(await make(handler, target).ask("q"), method="m")
    assert [p.text for p in reading.contexts or ()] == ["seen text"]
    mapped = HttpTarget(
        url=URL,
        refusal_status=(400,),
        response=ResponseMapping(answer="a", contexts="data.hits", context_text="t"),
    )
    handler, _ = replying(httpx.Response(400, json={"data": {"hits": [{"t": "hit"}]}}))
    reading = read_response(await make(handler, mapped).ask("q"), method="m")
    assert [p.text for p in reading.contexts or ()] == ["hit"]
    handler, _ = replying(httpx.Response(400, text="not json at all"))
    assert (await make(handler, mapped).ask("q")).contexts is None


async def test_a_status_not_declared_is_an_error_with_an_excerpt(make: Any) -> None:
    target = HttpTarget(url=URL, refusal_status=(403,))
    handler, _ = replying(httpx.Response(400, text="x" * 2000))
    with pytest.raises(HttpStatusError) as raised:
        await make(handler, target).ask("q")
    message = str(raised.value)
    assert message.startswith(f"POST {URL} answered HTTP 400: xxx")
    assert len(message) <= len(f"POST {URL} answered HTTP 400: ") + 300


@pytest.mark.parametrize("encoding", ["identity", "gzip", "br", "zstd"])
@pytest.mark.parametrize("shape", ["built", "declared", "streamed"])
async def test_a_declared_refusal_over_the_cap_is_malformed_not_a_refusal(
    make: Any, shape: str, encoding: str
) -> None:
    # Over the cap is over it whatever the body's coding: br and zstd, which are
    # not decoded, are judged by their Content-Length or counted on the wire.
    five_mib = 5 * 1024 * 1024
    head = b'{"contexts": ["'
    payload = head + b"x" * five_mib + b'"]}'
    coded = {} if encoding == "identity" else {"content-encoding": encoding}
    stream = None
    if shape == "built":  # read whole when built (gzip is decoded by httpx then)
        content = gzip.compress(payload) if encoding == "gzip" else payload
        reply = httpx.Response(403, content=content, headers=coded)
    elif shape == "declared":  # a Content-Length over the cap: not read at all
        stream = Chunks(five_mib, prefix=head)
        declared = {**coded, "content-length": str(five_mib)}
        reply = httpx.Response(403, stream=stream, headers=declared)
    elif encoding == "gzip":  # a few KiB on the wire that inflate past the cap
        reply = streamed(gzip.compress(payload), "gzip", 403)
    else:  # no Content-Length: read until it passes the cap
        stream = Chunks(five_mib, prefix=head)
        reply = httpx.Response(403, stream=stream, headers=coded)
    handler, _ = replying(reply)
    with pytest.raises(HttpMalformedError) as raised:
        await make(handler, HttpTarget(url=URL, refusal_status=(403,))).ask("q")
    assert f"answered HTTP 403 with a body over {MAX_RESPONSE_BYTES} bytes" in str(raised.value)
    assert (raised.value.kind, raised.value.status) == ("malformed", 403)
    if stream is not None:  # the 64th chunk passes the cap by the length of head
        assert stream.yielded == (0 if shape == "declared" else 64), stream.yielded


@pytest.mark.parametrize("encoding", ["identity", "br", "zstd", "gzip"])
async def test_a_declared_refusal_streamed_past_a_small_cap_is_malformed_whatever_its_coding(
    make: Any, encoding: str
) -> None:
    # 2000 bytes in 500-byte chunks, against a 1000-byte cap. None of them decodes:
    # br and zstd are not undone, and as gzip the first chunk fails, under the cap.
    target = HttpTarget(url=URL, refusal_status=(403,))
    coded = {"content-encoding": encoding}
    stream = Chunks(2000, size=500)
    handler, _ = replying(httpx.Response(403, stream=stream, headers=coded))
    with pytest.raises(HttpMalformedError) as raised:
        await make(handler, target, max_response_bytes=1000).ask("q")
    assert "answered HTTP 403 with a body over 1000 bytes" in str(raised.value)
    assert (raised.value.kind, raised.value.status) == ("malformed", 403)
    assert stream.yielded == 3  # the third passes the cap; the fourth never comes
    # At the cap, the same reply is a refusal: its body, not JSON or not decoded,
    # reports no contexts.
    handler, _ = replying(httpx.Response(403, stream=Chunks(1000, size=500), headers=coded))
    raw = await make(handler, target, max_response_bytes=1000).ask("q")
    assert isinstance(raw, RefusedResponse)
    assert (raw.abstained, raw.contexts, raw.status) == (True, None, 403)


GZIP_HEADER = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff"  # no name, no time


@pytest.mark.parametrize("past", [False, True], ids=["at-the-cap", "one-byte-past"])
async def test_gzip_that_stops_decoding_at_exactly_the_cap_is_still_counted_past_it(
    make: Any, past: bool
) -> None:
    # A first chunk of exactly 1000 bytes on the wire: a gzip header and an empty
    # stored block, then bytes that do not inflate. Decoding fails on it at the cap,
    # and the rest is counted on the wire: one more byte passes the cap.
    head = GZIP_HEADER + EMPTY_STORED_BLOCK
    stream = Chunks(1001 if past else 1000, prefix=head, size=1000 - len(head))
    with pytest.raises(zlib.error, match="invalid stored block lengths"):
        zlib.decompressobj(zlib.MAX_WBITS | 16).decompress(head + b"x" * (1000 - len(head)))
    target = HttpTarget(url=URL, refusal_status=(403,))
    reply = httpx.Response(403, stream=stream, headers={"content-encoding": "gzip"})
    handler, _ = replying(reply)
    answerer = make(handler, target, max_response_bytes=1000)
    if past:
        with pytest.raises(HttpMalformedError) as raised:
            await answerer.ask("q")
        assert "answered HTTP 403 with a body over 1000 bytes" in str(raised.value)
        assert (raised.value.kind, raised.value.status) == ("malformed", 403)
        assert stream.yielded == 2
    else:
        raw = await answerer.ask("q")
        assert isinstance(raw, RefusedResponse)
        assert (raw.abstained, raw.contexts, raw.status) == (True, None, 403)
        assert stream.yielded == 1


@pytest.mark.parametrize("encoding", ["identity", "gzip", "br", "zstd"])
async def test_a_declared_length_of_exactly_the_cap_is_read_and_one_byte_more_is_not(
    make: Any, encoding: str
) -> None:
    # A Content-Length of the cap is read: as a declared refusal, its body (not JSON,
    # or not decoded) reports no contexts. One byte more is not read at all.
    target = HttpTarget(url=URL, refusal_status=(403,))
    stream = Chunks(1000, size=500)
    headers = {"content-encoding": encoding, "content-length": "1000"}
    handler, _ = replying(httpx.Response(403, stream=stream, headers=headers))
    raw = await make(handler, target, max_response_bytes=1000).ask("q")
    assert isinstance(raw, RefusedResponse)
    assert (raw.abstained, raw.contexts, raw.status) == (True, None, 403)
    assert stream.yielded == 2
    stream = Chunks(1001, size=500)
    headers = {"content-encoding": encoding, "content-length": "1001"}
    handler, _ = replying(httpx.Response(403, stream=stream, headers=headers))
    with pytest.raises(HttpMalformedError) as raised:
        await make(handler, target, max_response_bytes=1000).ask("q")
    assert "answered HTTP 403 with a body over 1000 bytes" in str(raised.value)
    assert (raised.value.kind, raised.value.status) == ("malformed", 403)
    assert stream.yielded == 0


@pytest.mark.parametrize("shape", ["built", "streamed"])
@pytest.mark.parametrize(
    "length",
    [
        pytest.param(b"\xb2", id="superscript-two"),
        pytest.param("٣".encode() * 8, id="arabic-indic-digits"),
    ],
)
async def test_a_content_length_not_in_ascii_digits_declares_nothing(
    make: Any, shape: str, length: bytes
) -> None:
    # httpx reads these as "²" and "٣٣٣٣٣٣٣٣". str.isdigit() accepts both; int()
    # refuses the first and reads the second as 33333333, over the cap. A
    # Content-Length is ASCII digits: any other value is no length, and the body is
    # read and held to the cap as one that declares none.
    def reply(body: bytes) -> httpx.Response:
        headers = [(b"content-length", length)]
        if shape == "built":
            return httpx.Response(200, content=body, headers=headers)
        return httpx.Response(200, stream=httpx.ByteStream(body), headers=headers)

    handler, _ = replying(reply(json.dumps(ANSWER).encode()))
    assert await make(handler).ask("q") == ANSWER
    handler, _ = replying(reply(b'"' + b"x" * 999 + b'"'))
    with pytest.raises(HttpMalformedError) as raised:
        await make(handler, max_response_bytes=1000).ask("q")
    assert "answered HTTP 200 with a body over 1000 bytes" in str(raised.value)


@pytest.mark.parametrize("shape", ["built", "streamed"])
@pytest.mark.parametrize(
    ("length", "over"),
    [
        pytest.param("9" * 4301, True, id="4301-nines"),
        pytest.param("0" * 4300 + "1001", True, id="zeros-then-one-byte-past"),
        pytest.param("0" * 4300 + "1000", False, id="zeros-then-the-cap"),
        pytest.param("0" * 4300 + str(len(json.dumps(ANSWER))), False, id="zeros-then-its-own"),
        pytest.param("0" * 4301, False, id="only-zeros"),
    ],
)
async def test_a_content_length_of_more_digits_than_int_reads_is_compared_all_the_same(
    make: Any, shape: str, length: str, over: bool
) -> None:
    # int() refuses a string of more than 4300 digits, so the digits are counted
    # first: 4301 nines are over the cap, and the body is not read. Leading zeros
    # count for nothing: what they pad is compared to the cap as it is, and zeros
    # alone are a length of 0.
    body = json.dumps(ANSWER).encode()
    headers = {"content-length": length}
    if shape == "built":
        reply = httpx.Response(200, content=body, headers=headers)
    else:
        reply = httpx.Response(200, stream=httpx.ByteStream(body), headers=headers)
    handler, _ = replying(reply)
    answerer = make(handler, max_response_bytes=1000)
    if over:
        with pytest.raises(HttpMalformedError) as raised:
            await answerer.ask("q")
        assert "answered HTTP 200 with a body over 1000 bytes" in str(raised.value)
        assert (raised.value.kind, raised.value.status) == ("malformed", 200)
    else:
        assert await answerer.ask("q") == ANSWER


@pytest.mark.parametrize("shape", ["built", "streamed"])
@pytest.mark.parametrize("length", ["0", "00"])
async def test_a_declared_refusal_with_a_content_length_of_zero_is_a_refusal(
    make: Any, shape: str, length: str
) -> None:
    # Its leading zeros dropped, a Content-Length of 0 leaves no digits: it is read
    # as a length of 0, not handed to int() empty. The default transport passes one
    # on (h11 accepts "Content-Length: 0"), as a refusal with no body sends.
    headers = {"content-length": length}
    if shape == "built":
        reply = httpx.Response(403, content=b"", headers=headers)
    else:
        reply = httpx.Response(403, stream=httpx.ByteStream(b""), headers=headers)
    handler, _ = replying(reply)
    raw = await make(handler, HttpTarget(url=URL, refusal_status=(403,))).ask("q")
    assert isinstance(raw, RefusedResponse)
    assert (raw.abstained, raw.contexts, raw.status) == (True, None, 403)


@pytest.mark.parametrize("encoding", ["br", "zstd", "x-unknown"])
async def test_a_built_reply_in_a_coding_not_undone_of_exactly_the_cap_is_within_it(
    make: Any, encoding: str
) -> None:
    # Built in memory, the body is still coded (httpx undoes none of these): one of
    # exactly the cap is within it, a refusal that reports no contexts; one byte
    # more is past it.
    target = HttpTarget(url=URL, refusal_status=(403,))
    coded = {"content-encoding": encoding}
    handler, _ = replying(httpx.Response(403, content=b"\x1b\xdf" + b"x" * 998, headers=coded))
    raw = await make(handler, target, max_response_bytes=1000).ask("q")
    assert isinstance(raw, RefusedResponse)
    assert (raw.abstained, raw.contexts, raw.status) == (True, None, 403)
    handler, _ = replying(httpx.Response(403, content=b"\x1b\xdf" + b"x" * 999, headers=coded))
    with pytest.raises(HttpMalformedError) as raised:
        await make(handler, target, max_response_bytes=1000).ask("q")
    assert "answered HTTP 403 with a body over 1000 bytes" in str(raised.value)
    assert (raised.value.kind, raised.value.status) == ("malformed", 403)


def x_gzip(status: int, data: bytes, encoding: str = "x-gzip") -> httpx.Response:
    """A reply built in memory: httpx undoes its gzip layers then, but no x-gzip one."""
    return httpx.Response(
        status, content=encoded(data, encoding), headers={"content-encoding": encoding}
    )


@pytest.mark.parametrize("encoding", ["x-gzip", "gzip, x-gzip", "x-gzip, gzip", "x-gzip, x-gzip"])
async def test_a_built_reply_in_x_gzip_is_decoded_as_a_streamed_one_is(
    make: Any, encoding: str
) -> None:
    handler, _ = replying(x_gzip(200, json.dumps(ANSWER).encode(), encoding))
    assert await make(handler).ask("q") == ANSWER


@pytest.mark.parametrize("past", [False, True], ids=["at-the-cap", "one-byte-past"])
async def test_a_built_reply_in_x_gzip_is_held_to_the_cap_once_decoded(
    make: Any, past: bool
) -> None:
    # Its gzip bytes are far under the cap; what they decode to is what counts.
    head, tail = b'{"contexts": ["', b'"]}'
    padding = b"x" * (1000 - len(head) - len(tail) + (1 if past else 0))
    reply = x_gzip(403, head + padding + tail)
    assert len(reply.content) < 100
    handler, _ = replying(reply)
    answerer = make(handler, HttpTarget(url=URL, refusal_status=(403,)), max_response_bytes=1000)
    if past:
        with pytest.raises(HttpMalformedError) as raised:
            await answerer.ask("q")
        assert "answered HTTP 403 with a body over 1000 bytes" in str(raised.value)
        assert (raised.value.kind, raised.value.status) == ("malformed", 403)
    else:
        raw = await answerer.ask("q")
        assert isinstance(raw, RefusedResponse)
        assert (raw.abstained, raw.contexts, raw.status) == (True, [padding.decode()], 403)


def noise(size: int) -> bytes:
    """``size`` bytes that do not compress: gzip stores them whole, adding 23 bytes,
    and zlib adding 11."""
    return random.Random(size).randbytes(size)


@pytest.mark.parametrize("shape", ["built", "streamed"])
@pytest.mark.parametrize("encoding", ["x-gzip", "gzip, x-gzip"])
@pytest.mark.parametrize("past", [False, True], ids=["at-the-cap", "one-byte-past"])
async def test_x_gzip_is_held_to_the_cap_on_the_wire_and_between_its_layers(
    make: Any, shape: str, encoding: str, past: bool
) -> None:
    # What these decode to is under the cap. In x-gzip, the gzip bytes on the wire
    # are 1000 (or 1001); in "gzip, x-gzip", the stage between the layers is, a
    # stored gzip that the outer layer packs to under 50 bytes on the wire.
    size = 978 if past else 977
    if encoding == "x-gzip":
        packed = gzip.compress(noise(size), mtime=0)
        assert len(packed) == size + 23
    else:
        between = gzip.compress(b"x" * size, compresslevel=0, mtime=0)
        assert len(between) == size + 23
        packed = gzip.compress(between, mtime=0)
        assert len(packed) < 50
    if shape == "built":
        reply = httpx.Response(403, content=packed, headers={"content-encoding": encoding})
    else:
        reply = streamed(packed, encoding, 403)
    handler, _ = replying(reply)
    target = HttpTarget(url=URL, refusal_status=(403,))
    answerer = make(handler, target, max_response_bytes=1000)
    if past:
        with pytest.raises(HttpMalformedError) as raised:
            await answerer.ask("q")
        assert "answered HTTP 403 with a body over 1000 bytes" in str(raised.value)
        assert (raised.value.kind, raised.value.status) == ("malformed", 403)
    else:
        raw = await answerer.ask("q")
        assert isinstance(raw, RefusedResponse)
        assert (raw.abstained, raw.contexts, raw.status) == (True, None, 403)


@pytest.mark.parametrize("encoding", ["x-gzip", "gzip, x-gzip"])
async def test_a_built_reply_in_x_gzip_that_inflates_past_the_cap_is_abandoned_in_bounded_memory(
    make: Any, encoding: str
) -> None:
    reply = x_gzip(200, b'"' + b"0" * (16 * 1024 * 1024) + b'"', encoding)
    assert len(reply.content) < 64 * 1024  # what httpx left: one gzip layer
    handler, _ = replying(ok(), reply)
    answerer = make(handler)
    await answerer.ask("warm up")  # the client is built outside the measurement
    tracemalloc.start()
    try:
        with pytest.raises(HttpMalformedError, match=f"body over {MAX_RESPONSE_BYTES} bytes"):
            await answerer.ask("q")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2 * MAX_RESPONSE_BYTES, f"{peak / 2**20:.1f} MiB held for a 4 MiB cap"


@pytest.mark.parametrize("shape", ["built", "streamed"])
@pytest.mark.parametrize(
    ("encoding", "size"),
    [("gzip", 977), ("deflate", 989), ("gzip, x-gzip", 954), ("x-gzip, deflate", 966)],
)
@pytest.mark.parametrize("past", [False, True], ids=["at-the-cap", "one-byte-past"])
async def test_a_built_reply_httpx_decodes_is_held_to_the_cap_by_its_bytes_as_sent(
    make: Any, shape: str, encoding: str, size: int, past: bool
) -> None:
    # Noise does not compress: 1000 bytes on the wire (or 1001) that decode to fewer.
    # httpx undoes gzip and deflate when it builds a reply in memory, and keeps the
    # Content-Length of the bytes as built: that, not what httpx decoded, is what
    # counts against the cap, as the bytes on the wire do when streamed.
    packed = encoded(noise(size + past), encoding)
    assert len(packed) == 1000 + past
    if shape == "built":
        reply = httpx.Response(403, content=packed, headers={"content-encoding": encoding})
    else:
        reply = streamed(packed, encoding, 403)
    handler, _ = replying(reply)
    target = HttpTarget(url=URL, refusal_status=(403,))
    answerer = make(handler, target, max_response_bytes=1000)
    if past:
        with pytest.raises(HttpMalformedError) as raised:
            await answerer.ask("q")
        assert "answered HTTP 403 with a body over 1000 bytes" in str(raised.value)
        assert (raised.value.kind, raised.value.status) == ("malformed", 403)
    else:
        raw = await answerer.ask("q")
        assert isinstance(raw, RefusedResponse)
        assert (raw.abstained, raw.contexts, raw.status) == (True, None, 403)


@pytest.mark.parametrize(
    ("encoding", "shape"),
    [
        ("gzip", "built"),
        ("gzip", "streamed"),
        ("deflate", "built"),
        ("deflate", "streamed"),
        ("identity", "built"),
        ("identity", "declared"),
    ],
)
async def test_an_error_status_built_past_the_cap_as_sent_shows_none_of_its_body(
    make: Any, encoding: str, shape: str
) -> None:
    # 1001 bytes as sent. Built, the reply's Content-Length says so, and it is judged
    # as a streamed reply that declares it is: none of its body is read or shown,
    # whatever httpx decoded it to. Streamed with no length, gzip and deflate are
    # counted on the wire, and pass the cap before any of them is decoded.
    packed = encoded(noise({"gzip": 978, "deflate": 990, "identity": 1001}[encoding]), encoding)
    assert len(packed) == 1001
    coded = {"content-encoding": encoding}
    if shape == "built":
        reply = httpx.Response(500, content=packed, headers=coded)
    elif shape == "declared":
        declared = {**coded, "content-length": "1001"}
        reply = httpx.Response(500, stream=httpx.ByteStream(packed), headers=declared)
    else:
        reply = streamed(packed, encoding, 500)
    handler, _ = replying(reply)
    with pytest.raises(HttpStatusError) as raised:
        await make(handler, max_response_bytes=1000).ask("q")
    assert str(raised.value) == f"POST {URL} answered HTTP 500: (a body over 1000 bytes, not shown)"
    assert (raised.value.kind, raised.value.status) == ("http_status", 500)


async def test_an_error_status_built_in_x_gzip_shows_its_decoded_body(make: Any) -> None:
    handler, _ = replying(x_gzip(500, b"upstream exploded"))
    with pytest.raises(HttpStatusError) as raised:
        await make(handler).ask("q")
    assert str(raised.value) == f"POST {URL} answered HTTP 500: upstream exploded"


async def test_a_built_reply_in_x_gzip_that_does_not_decode_names_why(make: Any) -> None:
    built = httpx.Response(200, content=b"not gzip at all", headers={"content-encoding": "x-gzip"})
    handler, _ = replying(built)
    with pytest.raises(HttpMalformedError) as raised:
        await make(handler).ask("q")
    assert str(raised.value).startswith(
        f"POST {URL} answered HTTP 200 with a body that could not be decoded (x-gzip: Error -3"
    )


def stored(data: bytes, coding: str) -> bytes:
    """``data`` in one gzip or deflate layer that keeps it as it is: 23 or 11 bytes more."""
    if coding == "gzip":
        return gzip.compress(data, compresslevel=0, mtime=0)
    return zlib.compress(data, 0)


async def assert_refused_and_error_status(
    make: Any, reply: Callable[[int], httpx.Response], *, refused: bool, shown: str
) -> None:
    """Against a 1000-byte cap: ``reply(403)``, declared a refusal, is a refusal with
    no contexts when ``refused`` and over the cap when not; ``reply(500)`` is an
    ``HttpStatusError`` showing ``shown``."""
    handler, _ = replying(reply(403))
    answerer = make(handler, HttpTarget(url=URL, refusal_status=(403,)), max_response_bytes=1000)
    if refused:
        raw = await answerer.ask("q")
        assert isinstance(raw, RefusedResponse)
        assert (raw.abstained, raw.contexts, raw.status) == (True, None, 403)
    else:
        with pytest.raises(HttpMalformedError) as malformed:
            await answerer.ask("q")
        assert "answered HTTP 403 with a body over 1000 bytes" in str(malformed.value)
        assert (malformed.value.kind, malformed.value.status) == ("malformed", 403)
    handler, _ = replying(reply(500))
    with pytest.raises(HttpStatusError) as raised:
        await make(handler, max_response_bytes=1000).ask("q")
    assert str(raised.value) == f"POST {URL} answered HTTP 500: {shown}"


@pytest.mark.parametrize("shape", ["built", "streamed"])
@pytest.mark.parametrize("encoding", ["gzip, gzip", "deflate, gzip", "gzip, deflate"])
@pytest.mark.parametrize("past", [False, True], ids=["at-the-cap", "one-byte-past"])
async def test_a_built_reply_is_held_to_the_cap_between_the_layers_httpx_undid(
    make: Any, shape: str, encoding: str, past: bool
) -> None:
    # Under 50 bytes on the wire whose stage between the two layers is 1000 bytes
    # (or 1001): x's in a layer that keeps them as they are. httpx undoes both layers
    # when it builds the reply in memory; the stage between counts all the same, as
    # when streamed.
    inner, outer = (coding.strip() for coding in encoding.split(","))
    between = stored(b"x" * ((977 if inner == "gzip" else 989) + past), inner)
    assert len(between) == 1000 + past
    packed = encoded(between, outer)
    assert len(packed) < 50

    def reply(status: int) -> httpx.Response:
        if shape == "built":
            return httpx.Response(status, content=packed, headers={"content-encoding": encoding})
        return streamed(packed, encoding, status)

    shown = "(a body over 1000 bytes, not shown)" if past else "x" * 299 + "…"
    await assert_refused_and_error_status(make, reply, refused=not past, shown=shown)


@pytest.mark.parametrize("shape", ["built", "streamed"])
@pytest.mark.parametrize("encoding", ["br, gzip", "zstd, gzip", "br, deflate"])
@pytest.mark.parametrize("past", [False, True], ids=["at-the-cap", "one-byte-past"])
async def test_a_built_reply_under_a_coding_not_undone_is_counted_on_the_wire_alone(
    make: Any, encoding: str, shape: str, past: bool
) -> None:
    # A br (or zstd) stage of 1000 bytes (or 1001), gzipped or deflated to under 50
    # on the wire. Under a coding rag-crucible does not undo, no layer is undone and
    # only the bytes on the wire count: within the cap, built as streamed. httpx
    # undid the outer layer when it built the reply; the stage it left does not count.
    unknown, outer = (coding.strip() for coding in encoding.split(","))
    packed = encoded(b"\x1b" + b"\0" * (999 + past), outer)
    assert len(packed) < 50

    def reply(status: int) -> httpx.Response:
        if shape == "built":
            return httpx.Response(status, content=packed, headers={"content-encoding": encoding})
        return streamed(packed, encoding, status)

    shown = (
        f"(a body in Content-Encoding {unknown}, which rag-crucible does not decode "
        "(it asks for identity, and undoes gzip and deflate), not shown)"
    )
    await assert_refused_and_error_status(make, reply, refused=True, shown=shown)


class Once(httpx.AsyncByteStream):
    """A body that can be read once: read again, it gives nothing."""

    def __init__(self, body: bytes) -> None:
        self.parts = iter([body])

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for part in self.parts:
            yield part


def read_by_its_transport(status: int, body: bytes, encoding: str, how: str) -> Handler:
    """A handler whose reply it reads itself, from a stream that cannot be read
    again: an async generator (read again, httpx raises StreamConsumed) or ``Once``."""

    async def generator() -> AsyncIterator[bytes]:
        yield body

    async def handler(request: httpx.Request) -> httpx.Response:
        coded = {"content-encoding": encoding}
        if how == "generator":
            reply = httpx.Response(status, content=generator(), headers=coded)
        else:
            reply = httpx.Response(status, stream=Once(body), headers=coded)
        await reply.aread()
        return reply

    return handler


@pytest.mark.parametrize("how", ["generator", "once"])
@pytest.mark.parametrize(
    "encoding", ["identity", "gzip", "x-gzip", "gzip, x-gzip", "x-gzip, x-gzip"]
)
async def test_a_reply_whose_stream_cannot_be_read_again_is_read_as_httpx_holds_it(
    make: Any, how: str, encoding: str
) -> None:
    # A transport that read its reply itself leaves only what httpx decoded: every
    # gzip and deflate layer undone, and one gzip layer per x-gzip left.
    body = encoded(json.dumps(ANSWER).encode(), encoding)
    assert await make(read_by_its_transport(200, body, encoding, how)).ask("q") == ANSWER


@pytest.mark.parametrize("how", ["generator", "once"])
@pytest.mark.parametrize(
    ("encoding", "data", "past"),
    [
        # What httpx decoded counts: x-gzip, which httpx leaves, is undone here.
        pytest.param("x-gzip", b"x" * 1000, False, id="x-gzip-decoded-at-the-cap"),
        pytest.param("x-gzip", b"x" * 1001, True, id="x-gzip-decoded-one-byte-past"),
        # With nothing left to undo, what httpx decoded is the body that counts.
        pytest.param("identity", b"x" * 1000, False, id="identity-at-the-cap"),
        pytest.param("identity", b"x" * 1001, True, id="identity-one-byte-past"),
        pytest.param("gzip", b"x" * 1000, False, id="gzip-decoded-at-the-cap"),
        pytest.param("gzip", b"x" * 1001, True, id="gzip-decoded-one-byte-past"),
        # And the bytes as sent: gzipped noise of 1000 or 1001 bytes decodes to fewer.
        pytest.param("gzip", noise(977), False, id="gzip-sent-at-the-cap"),
        pytest.param("gzip", noise(978), True, id="gzip-sent-one-byte-past"),
        # br is not undone: only the bytes as sent count, never the stage httpx left
        # once it undid the gzip over it (1001 bytes, from under 50 sent).
        pytest.param("br", b"\x1b" + b"\0" * 999, False, id="br-sent-at-the-cap"),
        pytest.param("br", b"\x1b" + b"\0" * 1000, True, id="br-sent-one-byte-past"),
        pytest.param("br, gzip", b"\x1b" + b"\0" * 1000, False, id="br-under-gzip"),
    ],
)
async def test_a_reply_whose_stream_cannot_be_read_again_is_held_to_the_cap(
    make: Any, how: str, encoding: str, data: bytes, past: bool
) -> None:
    handler = read_by_its_transport(403, encoded(data, encoding), encoding, how)
    answerer = make(handler, HttpTarget(url=URL, refusal_status=(403,)), max_response_bytes=1000)
    if past:
        with pytest.raises(HttpMalformedError) as raised:
            await answerer.ask("q")
        assert "answered HTTP 403 with a body over 1000 bytes" in str(raised.value)
    else:
        raw = await answerer.ask("q")
        assert isinstance(raw, RefusedResponse)
        assert (raw.abstained, raw.contexts, raw.status) == (True, None, 403)


@pytest.mark.parametrize("how", ["generator", "once"])
@pytest.mark.parametrize("encoding", ["x-gzip, gzip", "x-gzip, x-gzip"])
@pytest.mark.parametrize("past", [False, True], ids=["at-the-cap", "one-byte-past"])
async def test_a_reply_whose_stream_cannot_be_read_again_is_held_to_the_cap_between_x_gzip_layers(
    make: Any, how: str, encoding: str, past: bool
) -> None:
    # Under 50 bytes sent whose x-gzip stage is 1000 bytes (or 1001): x's in a gzip
    # layer that keeps them as they are. httpx undid the gzip over it, or no layer
    # in "x-gzip, x-gzip"; what it left is undone here, and that stage counts.
    between = stored(b"x" * (977 + past), "gzip")
    assert len(between) == 1000 + past
    packed = gzip.compress(between, mtime=0)
    assert len(packed) < 50
    handler = read_by_its_transport(403, packed, encoding, how)
    answerer = make(handler, HttpTarget(url=URL, refusal_status=(403,)), max_response_bytes=1000)
    if past:
        with pytest.raises(HttpMalformedError) as raised:
            await answerer.ask("q")
        assert "answered HTTP 403 with a body over 1000 bytes" in str(raised.value)
        assert (raised.value.kind, raised.value.status) == ("malformed", 403)
    else:
        raw = await answerer.ask("q")
        assert isinstance(raw, RefusedResponse)
        assert (raw.abstained, raw.contexts, raw.status) == (True, None, 403)


async def test_a_declared_refusal_is_never_retried(make: Any) -> None:
    handler, seen = replying(httpx.Response(403), ok())
    answerer = make(handler, HttpTarget(url=URL, refusal_status=(403,)))
    assert isinstance(await answerer.ask("q"), RefusedResponse)
    assert len(seen) == 1


# ------------------------------------------------------------------------ secrets

MARK = "z9q7mark"  # in every sentinel value, in every encoding, and in no name
SENTINELS = {
    "SENTINEL_TOKEN": f'{MARK}tok+/123=="{MARK}',
    "SENTINEL_KEY": f"{MARK} key é&456 {MARK}",
    "SENTINEL_BODY": f"{MARK}-body-789-{MARK}",
}


def secret_target(url: str = URL, **kwargs: Any) -> HttpTarget:
    return HttpTarget(
        url=url,
        request=RequestTemplate.for_target(
            headers={"Authorization": "Bearer ${SENTINEL_TOKEN}"},
            params={"code": "${SENTINEL_KEY}"},
            body={"query": QUESTION, "api_key": "${SENTINEL_BODY}"},
        ),
        **kwargs,
    )


def echo(request: httpx.Request) -> str:
    return f"{request.method} {request.url} {dict(request.headers)} {request.content.decode()}"


def leaked(text: str) -> list[str]:
    """Every sentinel fragment found in ``text``, in any encoding the request used."""
    return [part for part in (MARK[:4],) if part in text]  # a cut secret counts too


@pytest.mark.parametrize(
    "case",
    ["status", "fastapi", "redirect", "transport", "malformed", "mapping", "timeout"],
)
async def test_secrets_never_reach_an_exception_a_repr_or_a_log_line(
    make: Any, caplog: pytest.LogCaptureFixture, case: str
) -> None:
    caplog.set_level(logging.DEBUG)

    async def handler(request: httpx.Request) -> httpx.Response:
        if case == "status":
            return httpx.Response(500, text=echo(request), headers={"x-echo": str(request.url)})
        if case == "fastapi":
            detail = [
                {"type": "missing", "loc": ["body", "q"], "input": json.loads(request.content)}
            ]
            return httpx.Response(422, json={"detail": detail})
        if case == "redirect":
            return httpx.Response(302, headers={"location": str(request.url)})
        if case == "transport":
            raise httpx.ConnectError(f"cannot reach {request.url}: {request.headers}")
        if case == "malformed":
            return httpx.Response(200, text=echo(request))
        if case == "mapping":
            return httpx.Response(200, json={"echo": {echo(request): 1}})
        await asyncio.sleep(5)
        return ok()

    kwargs: dict[str, Any] = {"retries": 1}
    if case == "mapping":
        kwargs["response"] = ResponseMapping(answer="echo.x")  # the message lists the keys
    if case == "timeout":
        kwargs["timeout_s"] = 0.2
    answerer = make(handler, secret_target(**kwargs), environ=dict(SENTINELS))
    with pytest.raises(HttpCallError) as raised:
        await answerer.ask(f"question {case}")
    error = raised.value
    assert error.__cause__ is None and error.__context__ is None  # no httpx request chained
    texts = [str(error), repr(error), repr(answerer), repr(answerer.answerer())]
    texts += [record.getMessage() for record in caplog.records]
    texts += [caplog.text]
    assert [leaked(text) for text in texts if leaked(text)] == []
    assert "[redacted" in str(error) or case in ("timeout", "transport", "redirect")
    requests = [r for r in caplog.records if r.name == "httpx" and "HTTP Request" in r.getMessage()]
    if case not in ("transport", "timeout"):
        assert requests, "httpx logs each request's URL; the test must see that line"
        assert "code=[redacted SENTINEL_KEY]" in requests[0].getMessage()


async def test_closing_one_answerer_keeps_scrubbing_the_log_of_another_sharing_its_scrubber(
    make: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # T4b passes the run's one Scrubber to every answerer it builds.
    caplog.set_level(logging.INFO)
    target = HttpTarget(url=URL, request=RequestTemplate.for_target(params={"code": "${FN_KEY}"}))
    shared, environ = Scrubber(), {"FN_KEY": "SECRETVALUE42"}
    handler, _ = replying(ok())
    first = make(handler, target, scrubber=shared, environ=environ)
    second = make(handler, target, scrubber=shared, environ=environ)
    await second.ask("before")
    await first.aclose()
    await second.ask("after")
    lines = [r.getMessage() for r in caplog.records if r.name == "httpx"]
    assert len(lines) == 2
    assert all("code=[redacted FN_KEY]" in line for line in lines), lines
    assert "SECRETVALUE42" not in caplog.text


async def test_two_open_answerers_with_their_own_scrubbers_each_scrub_httpx_lines(
    make: Any, caplog: pytest.LogCaptureFixture
) -> None:
    # Two HTTP targets, or two runs in one process: httpx's one logger carries the
    # lines of both, and each answerer's scrubber holds its own secret only.
    caplog.set_level(logging.INFO)
    handler, _ = replying(ok())
    secrets = {"FIRST_KEY": "FIRSTSECRET41", "SECOND_KEY": "SECONDSECRET42"}
    answerers = [
        make(
            handler,
            HttpTarget(url=URL, request=RequestTemplate.for_target(params={"code": f"${{{n}}}"})),
            scrubber=Scrubber(),
            environ={n: value},
        )
        for n, value in secrets.items()
    ]
    assert answerers[0].scrubber is not answerers[1].scrubber
    for answerer in [*answerers, *answerers]:  # both open throughout
        await answerer.ask("q")
    lines = [r.getMessage() for r in caplog.records if r.name == "httpx"]
    names = ["FIRST_KEY", "SECOND_KEY"] * 2
    assert len(lines) == len(names)
    redacted = [f"code=[redacted {n}]" in line for n, line in zip(names, lines, strict=True)]
    assert redacted == [True] * 4, lines
    assert [value for value in secrets.values() if value in caplog.text] == []


async def test_a_secret_in_the_question_is_not_scrubbed_away_from_what_is_sent(make: Any) -> None:
    # Scrubbing applies to what is stored and logged, never to what is sent.
    handler, seen = replying(ok())
    await make(handler, secret_target(), environ=dict(SENTINELS)).ask("q")
    [request] = seen
    assert request.headers["authorization"] == f"Bearer {SENTINELS['SENTINEL_TOKEN']}"
    assert request.url.params["code"] == SENTINELS["SENTINEL_KEY"]
    assert json.loads(request.content)["api_key"] == SENTINELS["SENTINEL_BODY"]


# ---------------------------------------------------- with T2a's runtime, as T4b wires it


@pytest.fixture
def docs(tmp_path: Path) -> LabDocuments:
    return LabDocuments(
        [Document(id="0123456789abcdef", text="alpha")],
        namespace="crucible-0123456789ab",
        workdir=tmp_path,
    )


async def test_the_runtime_reads_its_replies_and_closes_it(make: Any, docs: LabDocuments) -> None:
    handler, _ = replying(ok(), httpx.Response(403))
    answerer = make(handler, HttpTarget(url=URL, refusal_status=(403,)))
    runtime = TargetRuntime(timeout_s=10, scrubber=answerer.scrubber)
    handle = await runtime.build(lambda documents: answerer, docs)
    handle.answerer = answerer.answerer()
    first = (await handle.ask("q1")).outcome
    assert first.reading is not None and first.reading.answer == "Paris."
    refused = (await handle.ask("q2")).outcome
    assert refused.reading is not None
    assert (refused.reading.answer, refused.reading.abstained) == ("", True)
    await runtime.aclose()
    with pytest.raises(RuntimeError, match="closed"):
        await answerer.ask("q3")


async def test_the_runtime_breaker_counts_its_transport_failures_and_not_statuses(
    make: Any, docs: LabDocuments
) -> None:
    handler, _ = replying(httpx.Response(500))
    answerer = make(handler, HttpTarget(url=URL, retries=0))
    runtime = TargetRuntime(timeout_s=10, scrubber=answerer.scrubber)
    handle = await runtime.build(lambda documents: answerer, docs)
    handle.answerer = answerer.answerer()
    for i in range(3 * BREAKER_TRANSPORT_FAILURES):
        outcome = (await handle.ask(f"status {i}")).outcome
        assert outcome.error is not None
    assert not runtime.breaker.tripped

    refusing, _ = replying(httpx.ConnectError("refused"))
    unreachable = make(refusing, HttpTarget(url=URL, retries=0))
    runtime = TargetRuntime(timeout_s=10, scrubber=unreachable.scrubber)
    handle = await runtime.build(lambda documents: unreachable, docs)
    handle.answerer = unreachable.answerer()
    for i in range(BREAKER_TRANSPORT_FAILURES):
        outcome = (await handle.ask(f"down {i}")).outcome
        assert outcome.error is not None and outcome.error.kind == "transport"
    with pytest.raises(TargetUnreachableError, match="10 consecutive transport failures"):
        await handle.ask("one more")
    await runtime.aclose()


# ---------------------------------------------------- a real server on 127.0.0.1


@functools.cache
def double_gzip_bomb() -> bytes:
    """gzip(gzip(64 MiB)): a few hundred bytes on the wire."""
    return gzip.compress(gzip.compress(b'"' + b"x" * (64 * 1024 * 1024) + b'"', 9), 9)


class _Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    seen: list[tuple[str, str, dict[str, str], bytes]]

    def handle_error(self, request: Any, client_address: Any) -> None:
        pass  # a client that stopped reading (the size cap, a timeout) is expected


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Server

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()

    def _handle(self) -> None:
        length = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(length) if length else b""
        self.server.seen.append((self.command, self.path, dict(self.headers), body))
        parts = urlsplit(self.path)
        if parts.path == "/ask":
            if self.command == "POST":
                question = json.loads(body)["question"]
            else:
                question = parse_qs(parts.query)["question"][0]
            self._json(200, {"answer": f"you asked: {question}", "contexts": [question]})
        elif parts.path == "/redirect":
            self._json(302, {}, {"Location": "/ask?code=from-redirect"})
        elif parts.path == "/cookie":
            self._json(200, {"answer": "a"}, {"Set-Cookie": "session=abc; Path=/"})
        elif parts.path == "/big":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            for _ in range(80):  # 5 MiB, close-delimited
                self.wfile.write(b"x" * 65536)
        elif parts.path == "/bomb" and json.loads(body)["question"] == "warm up":
            self._json(200, {"answer": "warm"})
        elif parts.path == "/bomb":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Encoding", "gzip, gzip")
            self.send_header("Content-Length", str(len(double_gzip_bomb())))
            self.end_headers()
            self.wfile.write(double_gzip_bomb())
        elif parts.path == "/slow":
            time.sleep(1.0)
            self._json(200, {"answer": "late"})
        elif parts.path == "/echo":
            echoed = f"{self.path} {dict(self.headers)} {body.decode()}"
            self._json(500, {"echo": echoed}, {"X-Echo": self.headers.get("Authorization", "")})
        else:
            self._json(404, {"detail": "Not Found"})

    def _json(self, status: int, payload: Any, headers: dict[str, str] | None = None) -> None:
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server() -> Iterator[_Server]:
    srv = _Server(("127.0.0.1", 0), _Handler)
    srv.seen = []
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()


def at(srv: _Server, path: str) -> str:
    return f"http://127.0.0.1:{srv.server_address[1]}{path}"


@pytest.fixture
async def real() -> AsyncIterator[Callable[..., HttpAnswerer]]:
    built: list[HttpAnswerer] = []

    def factory(target: HttpTarget, **kwargs: Any) -> HttpAnswerer:
        kwargs.setdefault("scrubber", Scrubber())
        kwargs.setdefault("environ", {})
        kwargs.setdefault("sleep", Sleeper())
        answerer = HttpAnswerer(target, run_id="run-1", **kwargs)
        built.append(answerer)
        return answerer

    yield factory
    for answerer in built:
        await answerer.aclose()


async def test_end_to_end_a_question_reaches_the_server_exactly(real: Any, server: _Server) -> None:
    answerer = real(HttpTarget.from_url(at(server, "/ask")))
    reading = read_response(await answerer.ask(TRICKY), method=answerer.answerer().call_note)
    assert reading.answer == f"you asked: {TRICKY}"
    assert [p.text for p in reading.contexts or ()] == [TRICKY]
    [(method, path, _, body)] = server.seen
    assert (method, path, json.loads(body)) == ("POST", "/ask", {"question": TRICKY})
    get = real(HttpTarget(url=at(server, "/ask"), request=RequestTemplate.for_target(method="GET")))
    assert read_response(await get.ask("a&b c"), method="m").answer == "you asked: a&b c"


class ReadingTransport(httpx.AsyncBaseTransport):
    """The default transport, each reply read before it is handed on, as a
    transport that records or caches replies may do."""

    def __init__(self) -> None:
        self.inner = httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.inner.handle_async_request(request)
        await response.aread()
        return response

    async def aclose(self) -> None:
        await self.inner.aclose()


async def test_end_to_end_a_reply_its_transport_read_is_not_read_again(
    real: Any, server: _Server
) -> None:
    # Its stream is the connection, read already: read again, it would wait for
    # bytes that never come, until timeout_s.
    answerer = real(HttpTarget(url=at(server, "/ask"), timeout_s=5), transport=ReadingTransport())
    for question in ("one", "two"):
        assert read_response(await answerer.ask(question), method="m").answer == (
            f"you asked: {question}"
        )


async def test_end_to_end_a_redirect_is_not_followed(real: Any, server: _Server) -> None:
    with pytest.raises(HttpStatusError) as raised:
        await real(HttpTarget.from_url(at(server, "/redirect"))).ask("q")
    assert f"a redirect to {at(server, '/ask')};" in str(raised.value)
    assert [path for _, path, _, _ in server.seen] == ["/redirect"]


async def test_end_to_end_a_five_mib_body_is_abandoned(real: Any, server: _Server) -> None:
    with pytest.raises(HttpMalformedError, match="body over 4194304 bytes"):
        await real(HttpTarget.from_url(at(server, "/big"))).ask("q")


async def test_end_to_end_a_double_gzip_bomb_is_abandoned_in_bounded_memory(
    real: Any, server: _Server
) -> None:
    assert len(double_gzip_bomb()) < 4096
    answerer = real(HttpTarget.from_url(at(server, "/bomb")))
    assert await answerer.ask("warm up") == {"answer": "warm"}  # builds the client unmeasured
    tracemalloc.start()
    try:
        with pytest.raises(HttpMalformedError, match="body over 4194304 bytes"):
            await answerer.ask("q")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2 * MAX_RESPONSE_BYTES, f"{peak / 2**20:.1f} MiB held for a 4 MiB cap"


async def test_end_to_end_a_slow_reply_times_out(real: Any, server: _Server) -> None:
    started = time.perf_counter()
    with pytest.raises(HttpTimeoutError, match=r"exceeded timeout_s=0\.3 s"):
        await real(HttpTarget(url=at(server, "/slow"), timeout_s=0.3)).ask("q")
    assert time.perf_counter() - started < 1.0


async def test_end_to_end_a_closed_port_is_a_transport_failure_after_retries(real: Any) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    sleeper = Sleeper()
    with pytest.raises(HttpTransportError, match="could not connect") as raised:
        await real(HttpTarget.from_url(f"http://127.0.0.1:{port}/ask"), sleep=sleeper).ask("q")
    assert (raised.value.attempts, len(sleeper.waits)) == (3, 2)


async def test_end_to_end_no_cookie_is_sent_back(real: Any, server: _Server) -> None:
    answerer = real(HttpTarget.from_url(at(server, "/cookie")))
    await answerer.ask("one")
    await answerer.ask("two")
    assert [headers.get("Cookie") for _, _, headers, _ in server.seen] == [None, None]


async def test_end_to_end_secrets_stay_out_of_errors_and_httpcore_logs(
    real: Any, server: _Server, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    answerer = real(secret_target(url=at(server, "/echo")), environ=dict(SENTINELS))
    with pytest.raises(HttpStatusError) as raised:
        await answerer.ask("q")
    [(_, path, headers, _)] = server.seen
    assert MARK in path and MARK in headers["Authorization"]  # it was sent
    assert "httpcore" in {r.name.split(".")[0] for r in caplog.records}
    for text in (str(raised.value), repr(raised.value), caplog.text):
        assert MARK not in text


@pytest.mark.parametrize("end", ["\t", "\x0b", "\x0c", " "])
async def test_end_to_end_a_secret_no_header_can_carry_is_refused_unsent_and_unlogged(
    real: Any, server: _Server, caplog: pytest.LogCaptureFixture, end: str
) -> None:
    # h11 refuses these values and prints them in its error and in httpcore's
    # DEBUG line, escaped, where no registered form of the secret matches.
    caplog.set_level(logging.DEBUG)
    target = HttpTarget(
        url=at(server, "/ask"),
        request=RequestTemplate.for_target(headers={"Authorization": "Bearer ${SENTINEL_TOKEN}"}),
    )
    answerer = real(target, environ={"SENTINEL_TOKEN": f"{MARK}-tok-{MARK}{end}"})
    with pytest.raises(HttpRequestError) as raised:
        await answerer.ask("q")
    assert "the value of SENTINEL_TOKEN is not a valid header value" in str(raised.value)
    assert (raised.value.attempts, server.seen) == (0, [])
    for text in (str(raised.value), repr(raised.value), caplog.text):
        assert MARK not in text


# ------------------------------------------------------------------------- imports


def test_importing_the_http_modules_loads_neither_httpx_nor_the_index() -> None:
    probe = (
        "import json, sys\n"
        "import rag_crucible.targets.http, rag_crucible.targets.mapping\n"
        "print(json.dumps(sorted(m for m in ('httpx', 'faiss', 'numpy', 'torch', "
        "'rag_crucible.dataflow') if m in sys.modules)))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=120, check=True
    )
    assert json.loads(out.stdout) == []
