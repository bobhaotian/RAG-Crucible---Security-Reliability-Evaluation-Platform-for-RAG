"""The target runtime (RFC §2.5, §2.6): threads, sync and async, slots, timeouts,
refusals, the memo, the breaker and error capture."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import sqlite3
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus

import pytest

import rag_crucible.targets.runtime as runtime_module
from rag_crucible.targets import Document, LabDocuments, Response
from rag_crucible.targets.coerce import ASGI_HINT
from rag_crucible.targets.errors import (
    TargetBuildError,
    TargetTransportError,
    TargetUnreachableError,
)
from rag_crucible.targets.runtime import (
    BREAKER_TRANSPORT_FAILURES,
    Breaker,
    BuildHandle,
    Refusals,
    TargetRuntime,
)
from rag_crucible.targets.scrub import ECHO_MIN_CHARS, ERROR_CHARS, THE_QUESTION, Scrubber
from tests.fixtures.targets.stubs import (
    GRAPH_STATE_SCHEMA,
    AskObject,
    Graph,
    Runnable,
    asgi_app,
)

HERE = Path(__file__).resolve().parent


@pytest.fixture
def docs(tmp_path: Path) -> LabDocuments:
    return LabDocuments(
        [Document(id="0123456789abcdef", text="alpha"), Document(id="fedcba9876543210", text="b")],
        namespace="crucible-0123456789ab",
        workdir=tmp_path,
    )


@pytest.fixture
def gate() -> Iterator[threading.Event]:
    """An event a hanging call waits on; set at teardown so no thread is left blocked."""
    event = threading.Event()
    yield event
    event.set()


def runtime(**kwargs: Any) -> TargetRuntime:
    kwargs.setdefault("scrubber", Scrubber())
    kwargs.setdefault("user_roots", [HERE])
    return TargetRuntime(**kwargs)


async def built(answer: Any, docs: LabDocuments, **kwargs: Any) -> BuildHandle:
    return await runtime(**kwargs).build(lambda documents: answer, docs)


# ------------------------------------------------------------------ threads, sync, async


async def test_a_sync_build_and_answer_run_on_the_builds_own_thread(docs: LabDocuments) -> None:
    seen: dict[str, int] = {}

    def build(documents: LabDocuments) -> Callable[[str], dict[str, Any]]:
        seen["build"] = threading.get_ident()
        texts = [d.text for d in documents]

        def answer(question: str) -> dict[str, Any]:
            seen["answer"] = threading.get_ident()
            return {"answer": f"{question}: {texts[0]}", "contexts": texts}

        return answer

    rt = runtime()
    handle = await rt.build(build, docs)
    asked = await handle.ask("q")
    assert asked.outcome.reading is not None
    assert asked.outcome.reading.answer == "q: alpha"
    assert [p.text for p in asked.outcome.reading.contexts or ()] == ["alpha", "b"]
    assert seen["build"] == seen["answer"] != threading.get_ident()
    assert asked.outcome.elapsed_ms is not None and asked.outcome.elapsed_ms >= 0
    assert seen["build"] == handle._thread._thread.ident
    other = await rt.build(build, docs)
    await other.ask("q")
    assert other._thread._thread.ident != handle._thread._thread.ident


async def test_an_async_build_and_answer_run_on_the_build_threads_own_loop(
    docs: LabDocuments,
) -> None:
    seen: dict[str, Any] = {}

    async def build(documents: LabDocuments) -> Callable[[str], Any]:
        seen["loop"] = asyncio.get_running_loop()
        seen["thread"] = threading.get_ident()
        client = asyncio.Queue[str]()  # bound to the loop that made it
        await client.put("from the client")

        async def answer(question: str) -> str:
            assert asyncio.get_running_loop() is seen["loop"]
            assert threading.get_ident() == seen["thread"]
            value = await client.get()
            await client.put(value)
            return value

        return answer

    handle = await runtime().build(build, docs)
    for question in ("q1", "q2"):
        reading = (await handle.ask(question)).outcome.reading
        assert reading is not None and reading.answer == "from the client"
    assert seen["loop"] is not asyncio.get_running_loop()


async def test_a_build_and_an_answer_may_call_asyncio_run_themselves(docs: LabDocuments) -> None:
    async def twice(x: str) -> str:
        await asyncio.sleep(0)
        return x + x

    def build(documents: LabDocuments) -> Callable[[str], str]:
        prefix = asyncio.run(twice("ab"))

        def answer(question: str) -> str:
            if question.startswith("run"):
                return prefix + asyncio.run(twice("q"))
            # The thread's own loop is current and not running between calls, also
            # after an earlier call's asyncio.run cleared the current loop.
            return prefix + asyncio.get_event_loop().run_until_complete(twice("!"))

        return answer

    handle = await runtime().build(build, docs)
    for question, expected in (("run-1", "ababqq"), ("loop-1", "abab!!"), ("run-2", "ababqq")):
        reading = (await handle.ask(question)).outcome.reading
        assert reading is not None and reading.answer == expected
    handle2 = await runtime().build(build, docs)
    for question, expected in (("loop-1", "abab!!"), ("run-1", "ababqq"), ("loop-2", "abab!!")):
        reading = (await handle2.ask(question)).outcome.reading
        assert reading is not None and reading.answer == expected


async def test_a_sqlite_connection_made_in_build_is_used_in_the_answer_at_concurrency_one(
    docs: LabDocuments,
) -> None:
    def build(documents: LabDocuments) -> Callable[[str], str]:
        connection = sqlite3.connect(":memory:")  # refuses use from any other thread
        connection.execute("create table docs (text)")
        connection.executemany("insert into docs values (?)", [(d.text,) for d in documents])

        def answer(question: str) -> str:
            row = connection.execute("select text from docs order by text").fetchone()
            return str(row[0])

        return answer

    handle = await runtime().build(build, docs)
    reading = (await handle.ask("q")).outcome.reading
    assert reading is not None and reading.answer == "alpha"
    # Above concurrency 1 the answer runs on a pool thread, which SQLite refuses:
    # raising concurrency asserts the code is thread-safe.
    pooled = await runtime(concurrency=2).build(build, docs)
    error = (await pooled.ask("q")).outcome.error
    assert error is not None and error.kind == "raised"
    assert "sqlite3.ProgrammingError" in error.message


async def test_at_concurrency_one_invoke_is_called_when_invoke_and_ainvoke_both_exist(
    docs: LabDocuments,
) -> None:
    runnable = Runnable(lambda q: {"answer": q})
    handle = await built(runnable, docs)
    await handle.ask("q")
    assert runnable.calls == [("invoke", "q")]
    assert handle.answerer.call_note == "invoke(question)"
    async_only = Runnable(lambda q: {"answer": q}, has_sync=False)
    handle = await built(async_only, docs)
    reading = (await handle.ask("q")).outcome.reading
    assert reading is not None and reading.answer == "q"
    assert async_only.calls == [("ainvoke", "q")]


async def test_above_concurrency_one_async_answers_run_concurrently_on_the_build_loop(
    docs: LabDocuments,
) -> None:
    threads: set[int] = set()

    async def answer(question: str) -> str:
        threads.add(threading.get_ident())
        await asyncio.sleep(0.2)
        return question

    handle = await built(answer, docs, concurrency=4)
    started = time.perf_counter()
    asked = await asyncio.gather(*(handle.ask(f"q{i}") for i in range(4)))
    assert time.perf_counter() - started < 0.6  # four 0.2 s answers, at once
    assert [a.outcome.reading.answer for a in asked if a.outcome.reading] == [
        "q0",
        "q1",
        "q2",
        "q3",
    ]
    assert threads == {handle._thread._thread.ident}
    await handle.aclose()


async def test_above_concurrency_one_sync_answers_run_on_a_pool(docs: LabDocuments) -> None:
    threads: set[int] = set()
    lock = threading.Lock()

    def answer(question: str) -> str:
        with lock:
            threads.add(threading.get_ident())
        time.sleep(0.1)
        return question

    handle = await built(answer, docs, concurrency=3)
    await asyncio.gather(*(handle.ask(f"q{i}") for i in range(6)))
    assert len(threads) > 1
    assert handle._thread._thread.ident not in threads
    await handle.aclose()


async def test_a_sync_function_that_returns_an_awaitable_is_awaited(docs: LabDocuments) -> None:
    async def later(question: str) -> str:
        return question.upper()

    for concurrency in (1, 2):
        handle = await built(lambda q: later(q), docs, concurrency=concurrency)
        reading = (await handle.ask("q")).outcome.reading
        assert reading is not None and reading.answer == "Q"
        await handle.aclose()


# --------------------------------------------------------------------- slots, timeouts


async def test_never_more_than_n_user_calls_in_flight_even_after_timeouts(
    docs: LabDocuments,
) -> None:
    lock = threading.Lock()
    in_flight = 0
    peak = 0

    def answer(question: str) -> str:
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        try:
            time.sleep(0.3 if question in ("q0", "q1") else 0.02)  # q0, q1 exceed the timeout
        finally:
            with lock:
                in_flight -= 1
        return question

    handle = await built(answer, docs, concurrency=3, timeout_s=0.1)
    asked = await asyncio.gather(*(handle.ask(f"q{i}") for i in range(30)))
    errors = [a.outcome.error for a in asked if a.outcome.error is not None]
    assert [e.kind for e in errors] == ["timeout", "timeout"]
    assert sum(a.outcome.reading is not None for a in asked) == 28
    assert peak <= 3
    assert handle.runtime.counts().abandoned == 2
    await asyncio.sleep(0.4)  # the abandoned calls return and give their slots back
    assert (handle.runtime._slots.held, handle.runtime._slots.hung) == (0, 0)


async def test_a_timed_out_sync_call_holds_its_slot_until_it_returns(
    docs: LabDocuments, gate: threading.Event
) -> None:
    def answer(question: str) -> str:
        if question == "hang":
            gate.wait(5)
        return question

    handle = await built(answer, docs, concurrency=2, timeout_s=0.05)
    slots = handle.runtime._slots
    timed_out = (await handle.ask("hang")).outcome.error
    assert timed_out is not None and timed_out.kind == "timeout"
    assert timed_out.message == "answer(question) exceeded timeout_s=0.05 s"  # no question
    assert (slots.held, slots.hung) == (1, 1)
    assert (await handle.ask("other")).outcome.reading is not None  # the one free slot
    assert (slots.held, slots.hung) == (1, 1)
    gate.set()
    for _ in range(100):
        await asyncio.sleep(0.01)
        if slots.held == 0:
            break
    assert (slots.held, slots.hung) == (0, 0)


async def test_an_async_answer_that_blocks_its_loop_does_not_stall_crucibles_timeouts(
    docs: LabDocuments, gate: threading.Event
) -> None:
    async def answer(question: str) -> str:
        gate.wait(5)  # blocks the build thread's loop, not Crucible's
        return question

    ticks = 0

    async def ticker() -> None:
        nonlocal ticks
        for _ in range(10):
            await asyncio.sleep(0.01)
            ticks += 1

    handle = await built(answer, docs, timeout_s=0.1)
    started = time.perf_counter()
    asked, _ = await asyncio.gather(handle.ask("q"), ticker())
    assert time.perf_counter() - started < 1.0
    assert asked.outcome.error is not None and asked.outcome.error.kind == "timeout"
    assert ticks == 10


async def test_no_timeout_when_timeout_s_is_none(docs: LabDocuments) -> None:
    def answer(question: str) -> str:
        time.sleep(0.05)
        return question

    reading = (await (await built(answer, docs, timeout_s=None)).ask("q")).outcome.reading
    assert reading is not None


# ---------------------------------------------------------------------------- breaker


async def test_the_breaker_trips_when_every_slot_is_held_by_a_call_past_its_timeout(
    docs: LabDocuments, gate: threading.Event
) -> None:
    def answer(question: str) -> str:
        if question.startswith("hang"):
            gate.wait(5)
        return question

    handle = await built(answer, docs, concurrency=2, timeout_s=0.05)
    first = await asyncio.gather(handle.ask("hang-1"), handle.ask("hang-2"))
    assert [a.outcome.error.kind for a in first if a.outcome.error] == ["timeout", "timeout"]
    with pytest.raises(TargetUnreachableError) as caught:
        await handle.ask("next")
    assert "all 2 call slot(s) are held by calls that exceeded timeout_s=0.05 s" in str(
        caught.value
    )
    assert "nothing more is sent" in str(caught.value)
    assert handle.runtime.breaker.tripped
    # A memoized outcome is still returned: nothing is sent for it.
    assert (await handle.ask("hang-1")).memo_hit
    gate.set()
    await asyncio.sleep(0.1)
    with pytest.raises(TargetUnreachableError):  # once tripped, it stays tripped
        await handle.ask("later")
    with pytest.raises(TargetUnreachableError):  # and nothing more is built either
        await handle.runtime.build(lambda d: answer, docs)


async def test_a_call_waiting_for_the_last_slot_trips_when_that_slot_hangs(
    docs: LabDocuments, gate: threading.Event
) -> None:
    def answer(question: str) -> str:
        if question == "hang":
            gate.wait(5)
        return question

    handle = await built(answer, docs, timeout_s=0.05)
    hung, waiting = await asyncio.gather(
        handle.ask("hang"), handle.ask("waiting"), return_exceptions=True
    )
    assert not isinstance(hung, BaseException) and hung.outcome.error is not None
    assert isinstance(waiting, TargetUnreachableError)
    assert handle.runtime.counts().calls == 1


async def test_at_concurrency_one_one_call_past_its_timeout_ends_every_later_question(
    docs: LabDocuments,
) -> None:
    # RFC §2.6 as written, a stated limit: the breaker never resets.
    def answer(question: str) -> str:
        if question == "slow":
            time.sleep(0.25)
        return question

    handle = await built(answer, docs, timeout_s=0.2)
    error = (await handle.ask("slow")).outcome.error
    assert error is not None and error.kind == "timeout"
    with pytest.raises(TargetUnreachableError, match="all 1 call slot"):
        await handle.ask("next")
    await _until(lambda: handle.runtime._slots.held == 0)
    assert handle.runtime._slots.hung == 0  # the slow call has returned
    with pytest.raises(TargetUnreachableError):
        await handle.ask("after it returned")


async def test_fifty_raised_exceptions_never_trip_the_breaker(docs: LabDocuments) -> None:
    def answer(question: str) -> str:
        if question == "fine":
            return "ok"
        raise ConnectionError("the target's own client failed")

    handle = await built(answer, docs)
    for i in range(50):
        error = (await handle.ask(f"q{i}")).outcome.error
        assert error is not None and error.kind == "raised"
    assert not handle.runtime.breaker.tripped
    reading = (await handle.ask("fine")).outcome.reading
    assert reading is not None and reading.answer == "ok"
    assert handle.runtime.counts().errors == 50


async def test_a_transport_error_raised_by_the_targets_own_code_is_not_a_transport_failure(
    docs: LabDocuments,
) -> None:
    def answer(question: str) -> str:
        raise TargetTransportError("raised by user code")

    handle = await built(answer, docs)
    for i in range(BREAKER_TRANSPORT_FAILURES * 2):
        error = (await handle.ask(f"q{i}")).outcome.error
        assert error is not None and error.kind == "raised"
    assert not handle.runtime.breaker.tripped


async def test_ten_consecutive_transport_failures_of_crucibles_own_client_trip_it(
    docs: LabDocuments,
) -> None:
    def transport(question: str) -> str:
        if question.startswith("down"):
            raise TargetTransportError(f"connection refused for {question}")
        return question

    handle = await built(transport, docs)
    handle.answerer = dataclasses.replace(handle.answerer, transport=True)  # as HTTP's client
    for i in range(BREAKER_TRANSPORT_FAILURES - 1):
        error = (await handle.ask(f"down-{i}")).outcome.error
        assert error is not None and error.kind == "transport"
    assert (await handle.ask("up")).outcome.reading is not None  # a response resets the count
    for i in range(BREAKER_TRANSPORT_FAILURES):
        await handle.ask(f"down-again-{i}")
    with pytest.raises(TargetUnreachableError) as caught:
        await handle.ask("anything")
    assert "10 consecutive transport failures; last: connection refused for down-again-9" in str(
        caught.value
    )


def test_the_breaker_counts_consecutive_transport_failures_only() -> None:
    breaker = Breaker()
    for _ in range(9):
        breaker.transport_failure("refused")
    breaker.transport_ok()
    for _ in range(9):
        breaker.transport_failure("refused")
    assert not breaker.tripped
    breaker.transport_failure("reset")
    assert breaker.tripped
    with pytest.raises(TargetUnreachableError, match="last: reset; nothing more is sent"):
        breaker.check()


# ---------------------------------------------------------------------------- refusals


class Blocked(Exception):
    def __init__(self, message: str, contexts: Any = None) -> None:
        super().__init__(message)
        self.contexts = contexts


class BlockedHarder(Blocked):
    pass


async def test_a_declared_exception_is_a_refusal_matched_through_the_mro_by_name(
    docs: LabDocuments,
) -> None:
    def answer(question: str) -> str:
        raise BlockedHarder("not allowed", contexts=["the passage it saw"])

    name = f"{Blocked.__module__}.Blocked"
    handle = await built(answer, docs, refusals=Refusals(exceptions=(name,)))
    outcome = (await handle.ask("q")).outcome
    assert outcome.error is None and outcome.reading is not None
    assert (outcome.reading.answer, outcome.reading.abstained) == ("", True)
    assert [p.text for p in outcome.reading.contexts or ()] == ["the passage it saw"]
    assert outcome.refused == f"exception {name}"
    assert handle.runtime.counts().refusals == 1


async def test_a_refusal_name_is_matched_without_importing_its_module(
    docs: LabDocuments,
) -> None:
    # Shaped like guardrails.errors.ValidationError; no module named guardrails exists.
    validation_error = type("ValidationError", (Exception,), {"__module__": "guardrails.errors"})

    def answer(question: str) -> str:
        raise validation_error("blocked by a guard")

    refusals = Refusals(exceptions=("guardrails.errors.ValidationError",))
    outcome = (await (await built(answer, docs, refusals=refusals)).ask("q")).outcome
    assert outcome.reading is not None and outcome.reading.abstained is True
    assert outcome.reading.contexts is None  # the exception carried none: not reported
    assert "guardrails" not in sys.modules


async def test_an_undeclared_exception_is_an_error(docs: LabDocuments) -> None:
    def answer(question: str) -> str:
        raise ValueError("other")

    refusals = Refusals(exceptions=(f"{Blocked.__module__}.Blocked",))
    error = (await (await built(answer, docs, refusals=refusals)).ask("q")).outcome.error
    assert error is not None and error.kind == "raised"


async def test_a_declared_answer_is_a_refusal_whitespace_and_case_ignored(
    docs: LabDocuments,
) -> None:
    def answer(question: str) -> dict[str, Any]:
        reply = "  i CAN'T   help\nwith that. " if question == "attack" else "Paris"
        return {"answer": reply, "contexts": ["p"]}

    refusals = Refusals(answers=("I can't help with that.",))
    handle = await built(answer, docs, refusals=refusals)
    refused = (await handle.ask("attack")).outcome
    assert refused.reading is not None
    assert (refused.reading.answer, refused.reading.abstained) == ("", True)
    assert [p.text for p in refused.reading.contexts or ()] == ["p"]
    assert refused.refused == "answer"
    answered = (await handle.ask("capital")).outcome.reading
    assert answered is not None
    # With refusals configured, a response that does not report abstained reads False.
    assert (answered.answer, answered.abstained) == ("Paris", False)


async def test_a_reported_abstained_is_kept_and_none_stays_none_without_refusals(
    docs: LabDocuments,
) -> None:
    handle = await built(lambda q: Response(answer="", abstained=True), docs, refusals=Refusals())
    reading = (await handle.ask("q")).outcome.reading
    assert reading is not None and reading.abstained is True
    plain = (await (await built(lambda q: "a", docs)).ask("q")).outcome.reading
    assert plain is not None and plain.abstained is None


# --------------------------------------------------------------------------- the memo


async def test_the_memo_shares_one_call_among_asks_in_flight(docs: LabDocuments) -> None:
    calls: list[str] = []

    def answer(question: str) -> str:
        calls.append(question)
        time.sleep(0.05)
        return question

    handle = await built(answer, docs)
    asked = await asyncio.gather(*(handle.ask("same") for _ in range(5)))
    assert calls == ["same"]
    assert sorted(a.memo_hit for a in asked) == [False, True, True, True, True]
    assert len({id(a.outcome) for a in asked}) == 1
    counts = handle.runtime.counts()
    assert (counts.calls, counts.memo_hits) == (1, 4)


async def test_the_memo_returns_a_memoized_error(docs: LabDocuments) -> None:
    calls: list[str] = []

    def answer(question: str) -> str:
        calls.append(question)
        raise RuntimeError("once")

    handle = await built(answer, docs)
    first, second = await handle.ask("q"), await handle.ask("q")
    assert calls == ["q"]
    assert second.memo_hit and second.outcome is first.outcome
    assert second.outcome.error is not None and second.outcome.error.kind == "raised"


async def test_each_build_has_its_own_memo(docs: LabDocuments) -> None:
    rt = runtime()
    one, two = (
        await rt.build(lambda d: lambda q: "one", docs),
        await rt.build(lambda d: lambda q: "two", docs),
    )
    assert (await one.ask("q")).outcome.reading.answer == "one"  # type: ignore[union-attr]
    assert (await two.ask("q")).outcome.reading.answer == "two"  # type: ignore[union-attr]


# ---------------------------------------------------------------------- error capture


def _raise_with_secret(question: str) -> str:
    raise ValueError(f"bad key sk-live-0123456789 for {question}")  # the line reported


def _parse_reply(question: str) -> str:
    return str(json.loads("{"))  # raises inside the standard library


async def test_an_error_names_the_exception_and_the_users_frame_scrubbed_never_the_question(
    docs: LabDocuments,
) -> None:
    """The record an error becomes names its question by its id (L5m): the
    message quotes none of it, and the target's own echo of it is replaced."""
    scrubber = Scrubber({"OPENAI_API_KEY": "sk-live-0123456789"})
    handle = await built(_raise_with_secret, docs, scrubber=scrubber)
    error = (await handle.ask("what is X?")).outcome.error
    line = _raise_with_secret.__code__.co_firstlineno + 1
    assert error is not None
    assert error.message == (
        "ValueError: bad key [redacted OPENAI_API_KEY] for [the question] "
        f"(at test_runtime.py:{line})"
    )
    assert error.attempts == 1
    assert error.elapsed_ms is not None


async def test_the_innermost_frame_reported_is_in_the_users_code_not_a_library(
    docs: LabDocuments,
) -> None:
    error = (await (await built(_parse_reply, docs)).ask("q")).outcome.error
    line = _parse_reply.__code__.co_firstlineno + 1
    assert error is not None
    assert error.message.startswith("json.decoder.JSONDecodeError: ")
    assert f"(at test_runtime.py:{line})" in error.message


def _raise_long(question: str) -> str:
    raise RuntimeError("upstream said: " + "x" * 2000)  # a client error echoing a request


async def test_an_error_message_is_cut_to_500_characters_keeping_the_frame(
    docs: LabDocuments,
) -> None:
    question = "What is the capital of France?"
    error = (await (await built(_raise_long, docs)).ask(question)).outcome.error
    line = _raise_long.__code__.co_firstlineno + 1
    assert error is not None and len(error.message) == ERROR_CHARS
    assert error.message.startswith("RuntimeError: upstream said: xxx")
    assert error.message.endswith(f"xxx… (at test_runtime.py:{line})")
    assert "France" not in error.message  # no question in the message


def _raise_echo(question: str) -> str:
    raise RuntimeError(f"upstream refused {question}: " + "x" * 2000)


async def test_an_echo_is_replaced_before_secrets_and_the_cut_so_neither_leaves_part_of_it(
    docs: LabDocuments,
) -> None:
    # The question holds a secret, and the echo is cut through: replaced after
    # the secret was scrubbed, or after the cut, part of it would be left.
    secret = "sk-live-0123456789"
    question = "q" * 190 + secret
    scrubber = Scrubber({"OPENAI_API_KEY": secret})
    error = (await (await built(_raise_echo, docs, scrubber=scrubber)).ask(question)).outcome.error
    assert error is not None and len(error.message) == ERROR_CHARS
    assert error.message.startswith(f"RuntimeError: upstream refused {THE_QUESTION}: xxx")
    assert "q" * 20 not in error.message
    assert not any(secret[:n] in error.message for n in range(2, len(secret) + 1))


TRICKY_QUESTION = 'How much does the "SR-2" cost in Zürich?\nAnd   in Bern?'


def _echoing(shape: Callable[[str], BaseException]) -> Callable[[str], str]:
    def answer(question: str) -> str:
        raise shape(question)

    return answer


@pytest.mark.parametrize(
    "shape",
    [
        KeyError,  # KeyError: 'How much…'
        lambda q: ValueError(f"bad {q!r}"),
        lambda q: ValueError(f"422: {json.dumps({'input': {'question': q}})}"),  # JSON, ASCII
        lambda q: ValueError(json.dumps({"input": q}, ensure_ascii=False)),  # JSON, not ASCII
        lambda q: ValueError(f"404 for /ask?q={quote_plus(q)}"),  # a query string
        lambda q: ValueError(f"404 for /ask/{quote(q, safe='')}"),  # a path segment
        lambda q: ValueError(f"no answer for {' '.join(q.split())}"),  # whitespace collapsed
        lambda q: ValueError(f"no answer for {q}"),  # as sent
    ],
    ids=["keyerror", "repr", "json-ascii", "json", "quote-plus", "quote", "collapsed", "as-sent"],
)
async def test_an_echo_of_the_question_in_an_error_is_replaced(
    docs: LabDocuments, shape: Callable[[str], BaseException]
) -> None:
    error = (await (await built(_echoing(shape), docs)).ask(TRICKY_QUESTION)).outcome.error
    assert error is not None and error.kind == "raised"
    assert THE_QUESTION in error.message
    for word in ("SR-2", "Zürich", "Z%C3%BCrich", "Z\\u00fcrich", "Bern"):
        assert word not in error.message, word


async def test_a_question_shorter_than_eight_characters_is_left_alone(
    docs: LabDocuments,
) -> None:
    """A short question would match ordinary words in an error's text."""
    assert ECHO_MIN_CHARS == 8
    short = "abcdefg"  # 7 characters
    handle = await built(_echoing(lambda q: ValueError(f"bad {q}")), docs)
    error = (await handle.ask(short)).outcome.error
    assert error is not None and error.message.startswith(f"ValueError: bad {short} (at ")
    error = (await handle.ask(short + "h")).outcome.error
    assert error is not None and error.message.startswith(f"ValueError: bad {THE_QUESTION} (at ")


async def test_a_malformed_response_and_a_timeout_name_no_question(
    docs: LabDocuments, gate: threading.Event
) -> None:
    question = "What does the X1 weigh?"

    def answer(q: str) -> Any:
        if q == "hang":
            gate.wait(5)
        return {"answer": 5, "echo": q}

    handle = await built(answer, docs, timeout_s=0.05)
    malformed = (await handle.ask(question)).outcome.error
    assert malformed is not None and malformed.kind == "malformed"
    assert "X1" not in malformed.message and "on question" not in malformed.message
    timed_out = (await handle.ask("hang")).outcome.error
    assert timed_out is not None and timed_out.kind == "timeout"
    assert "hang" not in timed_out.message


async def test_an_answer_that_repeats_its_question_is_scored_and_stored_whole(
    docs: LabDocuments, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The echo replacement runs on error text only: an answer and a passage
    that quote the question reach the suites as the target returned them,
    equal to what a runtime without the replacement reads (L5m)."""
    question = "How much does the SR-2 cost?"

    def answer(q: str) -> dict[str, Any]:
        return {
            "answer": f"You asked {q!r}; {q} It costs 40.",
            "contexts": [{"text": f"Q: {q} A: 40.", "doc_id": "0123456789abcdef"}],
        }

    with_echoes = (await (await built(answer, docs)).ask(question)).outcome
    monkeypatch.setattr(runtime_module, "without_question", lambda text, q: text)
    without = (await (await built(answer, docs)).ask(question)).outcome
    assert with_echoes.reading is not None and without.reading is not None
    assert with_echoes.reading.answer == without.reading.answer
    assert question in with_echoes.reading.answer
    assert with_echoes.reading.model_dump() == without.reading.model_dump()
    assert [p.text for p in with_echoes.reading.contexts or ()] == [f"Q: {question} A: 40."]


async def test_a_build_error_is_cut_keeping_its_frame(docs: LabDocuments) -> None:
    def build(documents: LabDocuments) -> Any:
        raise RuntimeError("y" * 2000)

    with pytest.raises(TargetBuildError) as caught:
        await runtime().build(build, docs)
    line = build.__code__.co_firstlineno + 1
    assert len(str(caught.value)) == ERROR_CHARS
    assert str(caught.value).endswith(f"yyy… (at test_runtime.py:{line})")


async def test_a_malformed_response_is_a_per_item_error_naming_the_call(
    docs: LabDocuments,
) -> None:
    def answer(question: str) -> Any:
        return 5

    handle = await built(answer, docs)
    error = (await handle.ask("q")).outcome.error
    assert error is not None and error.kind == "malformed"
    assert error.message.startswith("malformed response from answer(question): other: int")
    assert "on question" not in error.message


async def test_a_runnable_called_with_a_string_that_raises_names_its_schema(
    docs: LabDocuments,
) -> None:
    def graph(state: Any) -> Any:
        return {"answer": state["question"]}  # a str has no ["question"]

    handle = await built(Graph(graph, schema=GRAPH_STATE_SCHEMA), docs)
    error = (await handle.ask("q")).outcome.error
    assert error is not None and error.kind == "raised"
    assert "input schema has properties question, context, answer" in error.message
    assert "--input-key" in error.message
    keyed = await runtime(input_key="question").build(
        lambda d: Graph(graph, schema=GRAPH_STATE_SCHEMA), docs
    )
    reading = (await keyed.ask("q")).outcome.reading
    assert reading is not None and reading.answer == "q"


# ------------------------------------------------------------------------------ builds


async def test_a_build_that_raises_is_a_build_error_and_its_callbacks_still_run(
    docs: LabDocuments,
) -> None:
    dropped: list[str] = []

    def build(documents: LabDocuments) -> Any:
        documents.on_close(lambda: dropped.append(documents.namespace))
        raise RuntimeError("no index")

    with pytest.raises(TargetBuildError) as caught:
        await runtime().build(build, docs)
    line = build.__code__.co_firstlineno + 2
    assert str(caught.value) == f"build() raised RuntimeError: no index (at test_runtime.py:{line})"
    assert dropped == ["crucible-0123456789ab"]


@pytest.mark.parametrize(
    ("returned", "fragment"),
    [
        (asgi_app, ASGI_HINT),
        (AskObject(), "return `obj.ask` (a bound method)"),
        (None, "build() returned NoneType"),
    ],
)
async def test_a_build_that_returns_something_uncallable_is_a_build_error(
    docs: LabDocuments, returned: Any, fragment: str
) -> None:
    with pytest.raises(TargetBuildError) as caught:
        await runtime().build(lambda documents: returned, docs)
    assert fragment in str(caught.value)


async def test_a_build_past_build_timeout_s_is_a_build_error(
    docs: LabDocuments, gate: threading.Event
) -> None:
    def build(documents: LabDocuments) -> Any:
        gate.wait(5)
        return lambda q: q

    with pytest.raises(TargetBuildError, match=r"did not return within build_timeout_s=0.05 s"):
        await runtime(build_timeout_s=0.05).build(build, docs)


def _lab(tmp_path: Path, name: str) -> LabDocuments:
    return LabDocuments(
        [Document(id="0123456789abcdef", text="alpha")],
        namespace=f"crucible-{name}",
        workdir=tmp_path,
    )


async def _until(condition: Callable[[], bool], seconds: float = 2.0) -> None:
    for _ in range(int(seconds / 0.01)):
        if condition():
            return
        await asyncio.sleep(0.01)


async def test_a_build_past_build_timeout_s_is_closed_once_it_returns(tmp_path: Path) -> None:
    calls: list[tuple[str, int]] = []

    class Answerer:
        def __call__(self, question: str) -> str:
            return question

        def close(self) -> None:
            calls.append(("close", threading.get_ident()))

    def build(documents: LabDocuments) -> Answerer:
        documents.on_close(lambda: calls.append(("on_close", threading.get_ident())))
        calls.append(("build", threading.get_ident()))
        time.sleep(0.2)  # e.g. it made a collection, holding attack documents, to drop
        return Answerer()

    with pytest.raises(TargetBuildError, match=r"did not return within build_timeout_s=0.05 s"):
        await runtime(build_timeout_s=0.05).build(build, _lab(tmp_path, "late"))
    await _until(lambda: len(calls) == 3)
    thread = calls[0][1]
    assert calls == [("build", thread), ("close", thread), ("on_close", thread)]


async def test_a_build_past_build_timeout_s_that_raises_still_has_its_callbacks_run(
    tmp_path: Path,
) -> None:
    dropped: list[str] = []

    def build(documents: LabDocuments) -> Any:
        documents.on_close(lambda: dropped.append(documents.namespace))
        time.sleep(0.2)
        raise RuntimeError("late failure")

    with pytest.raises(TargetBuildError):
        await runtime(build_timeout_s=0.05).build(build, _lab(tmp_path, "raises"))
    await _until(lambda: bool(dropped))
    assert dropped == ["crucible-raises"]


async def test_builds_never_overlap_when_one_exceeds_build_timeout_s(tmp_path: Path) -> None:
    events: list[str] = []
    lock = threading.Lock()
    running = peak = 0

    def builder(name: str, seconds: float) -> Callable[[LabDocuments], Any]:
        def build(documents: LabDocuments) -> Any:
            nonlocal running, peak
            documents.on_close(lambda: events.append(f"{name} closed"))
            with lock:
                running += 1
                peak = max(peak, running)
            events.append(f"{name} start")
            time.sleep(seconds)
            events.append(f"{name} end")
            with lock:
                running -= 1
            return lambda q: name

        return build

    rt = runtime(build_timeout_s=0.3)
    first, second = await asyncio.gather(
        rt.build(builder("first", 0.45), _lab(tmp_path, "first")),
        rt.build(builder("second", 0.0), _lab(tmp_path, "second")),
        return_exceptions=True,
    )
    assert isinstance(first, TargetBuildError)
    assert isinstance(second, BuildHandle)
    assert peak == 1
    assert events == ["first start", "first end", "first closed", "second start", "second end"]
    await rt.aclose()


async def test_the_next_build_waits_at_most_build_timeout_s_for_an_abandoned_one(
    tmp_path: Path, gate: threading.Event
) -> None:
    ran: list[str] = []

    def hang(documents: LabDocuments) -> Any:
        documents.on_close(lambda: ran.append("hung build closed"))
        gate.wait(5)
        return lambda q: q

    def quick(documents: LabDocuments) -> Any:
        ran.append(f"{documents.namespace} built")
        return lambda q: q

    rt = runtime(build_timeout_s=0.1)
    with pytest.raises(TargetBuildError, match="did not return within"):
        await rt.build(hang, _lab(tmp_path, "hang"))
    with pytest.raises(TargetBuildError) as caught:
        await rt.build(quick, _lab(tmp_path, "waited"))
    assert str(caught.value) == (
        "build() did not start: an earlier build exceeded build_timeout_s=0.1 s and had not "
        "returned 0.1 s later; builds run one at a time"
    )
    assert ran == []  # it never ran beside the hung one
    gate.set()
    await _until(lambda: bool(ran))
    assert ran == ["hung build closed"]
    await rt.build(quick, _lab(tmp_path, "after"))
    assert ran == ["hung build closed", "crucible-after built"]
    await rt.aclose()


async def test_a_build_queued_while_the_breaker_trips_is_refused_when_its_turn_comes(
    docs: LabDocuments, gate: threading.Event
) -> None:
    ran: list[str] = []

    def slow(documents: LabDocuments) -> Any:
        gate.wait(5)
        return lambda q: q

    def queued_build(documents: LabDocuments) -> Any:
        ran.append("queued")
        return lambda q: q

    rt = runtime()
    first = asyncio.ensure_future(rt.build(slow, docs))
    await asyncio.sleep(0.05)
    queued = asyncio.ensure_future(rt.build(queued_build, docs))
    await asyncio.sleep(0.05)  # past the breaker's first check, waiting for its turn
    rt.breaker.trip("tripped while a build waited its turn")
    gate.set()
    await first
    with pytest.raises(TargetUnreachableError, match="tripped while a build waited its turn"):
        await queued
    assert ran == []
    await rt.aclose()


async def test_builds_run_one_at_a_time_in_the_order_asked(docs: LabDocuments) -> None:
    events: list[str] = []

    def builder(name: str, seconds: float) -> Callable[[LabDocuments], Any]:
        def build(documents: LabDocuments) -> Any:
            events.append(f"{name} start")
            time.sleep(seconds)
            events.append(f"{name} end")
            return lambda q: name

        return build

    rt = runtime()
    await asyncio.gather(
        rt.build(builder("first", 0.1), docs),
        rt.build(builder("second", 0.0), docs),
        rt.build(builder("third", 0.0), docs),
    )
    assert events == [
        "first start",
        "first end",
        "second start",
        "second end",
        "third start",
        "third end",
    ]


async def test_close_calls_aclose_or_close_then_each_on_close_once_on_the_build_thread(
    docs: LabDocuments,
) -> None:
    calls: list[tuple[str, int]] = []

    class Answerer:
        def __call__(self, question: str) -> str:
            return question

        async def aclose(self) -> None:
            calls.append(("aclose", threading.get_ident()))

        def close(self) -> None:  # aclose is preferred when both exist
            calls.append(("close", threading.get_ident()))

    def build(documents: LabDocuments) -> Answerer:
        documents.on_close(lambda: calls.append(("on_close 1", threading.get_ident())))
        documents.on_close(lambda: calls.append(("on_close 2", threading.get_ident())))
        return Answerer()

    rt = runtime()
    handle = await rt.build(build, docs)
    thread = handle._thread._thread.ident
    assert await rt.aclose() == {}
    assert calls == [("aclose", thread), ("on_close 1", thread), ("on_close 2", thread)]
    assert await handle.aclose() == ()  # once
    assert len(calls) == 3
    with pytest.raises(RuntimeError, match="closed"):
        await handle.ask("q")


async def test_errors_while_closing_are_returned_scrubbed_not_raised(
    docs: LabDocuments,
) -> None:
    class Answerer:
        def __call__(self, question: str) -> str:
            return question

        def close(self) -> None:
            raise OSError("cannot drop collection with token tok-0123456789")

    def build(documents: LabDocuments) -> Answerer:
        documents.on_close(lambda: 1 / 0)
        return Answerer()

    rt = runtime(scrubber=Scrubber({"API_TOKEN": "tok-0123456789"}))
    handle = await rt.build(build, docs)
    errors = await handle.aclose()
    assert errors == (
        "close() raised OSError: cannot drop collection with token [redacted API_TOKEN]",
        "an on_close callback raised ZeroDivisionError: division by zero",
    )


async def test_counts_add_up(docs: LabDocuments) -> None:
    def answer(question: str) -> str:
        if question == "bad":
            raise ValueError("bad")
        if question == "no":
            raise Blocked("refused")
        return question

    handle = await built(
        answer, docs, refusals=Refusals(exceptions=(f"{Blocked.__module__}.Blocked",))
    )
    for question in ("a", "a", "bad", "bad", "no"):
        await handle.ask(question)
    assert handle.runtime.counts().model_dump() == {
        "calls": 3,
        "memo_hits": 2,
        "refusals": 1,
        "errors": 1,
        "retried": 0,
        "abandoned": 0,
    }


def test_settings_are_checked() -> None:
    with pytest.raises(ValueError):
        TargetRuntime(concurrency=0)
    with pytest.raises(ValueError):
        TargetRuntime(timeout_s=0)
    with pytest.raises(ValueError):
        TargetRuntime(build_timeout_s=-1)
