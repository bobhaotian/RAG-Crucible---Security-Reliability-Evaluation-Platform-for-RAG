"""Where a target's code runs, and how each of its calls ends (RFC §2.5, §2.6).

**Threads.** Each build gets its own thread with its own event loop, which is *not
running* between calls. A sync ``build`` or answer is a plain call on that thread,
so the target's code may call ``asyncio.run`` or ``loop.run_until_complete`` itself;
an async one runs as ``loop.run_until_complete(...)`` on the thread's own loop, so
async clients a build creates stay on the loop they were made on, and objects stay
on the thread that made them (SQLite-backed stores require it). Crucible's own loop
awaits each call through ``asyncio.wrap_future``, so a call that blocks its thread,
or its loop, cannot stall Crucible's timeouts.

Above concurrency 1, sync answers run on a pool of N threads per build (raising N
asserts the code is thread-safe), and async answers run concurrently on the build
thread's loop, which then runs until the build is closed.

**Slots.** ``concurrency`` caps the target's calls in flight across every build and
every suite. A timed-out sync call cannot be killed, so its slot stays held until it
returns: the target's code never runs more than N calls at once, even after
timeouts. Each call's clock starts when it gets its slot.

**How a call ends.** With a response, a declared refusal, or an error:

- a declared refusal (an exception whose class, or any class in its MRO, is named by
  ``module.qualname`` in ``refusals.exceptions``; or an answer equal to one of
  ``refusals.answers``, whitespace and case ignored) is a response with
  ``abstained=True`` and an empty answer. Nothing is imported to match a name. When
  ``refusals`` is configured, a response that does not report ``abstained`` reads
  ``abstained=False``;
- an error (``raised``, ``timeout``, ``malformed``; ``transport`` and
  ``http_status`` are an HTTP client's) is a ``CallError`` on the outcome: its text
  names the exception, the innermost frame in the target's own code and the
  question (cut to 200 characters), is scrubbed of secrets and is cut to 500
  characters, from the exception's own text first, so a long message keeps the
  frame and the question.

Outcomes, errors included, are memoized per (build, question), with calls in flight
shared, so every suite sees the same outcome for one question on one build.

**Breaker.** ``TargetUnreachableError`` when every slot is held by a call past its
timeout, or after 10 consecutive transport failures of Crucible's own client (HTTP).
An exception raised by the target's code never counts toward it. Once tripped,
nothing more is sent, even after the hung calls return. This is RFC §2.6 as written,
and at concurrency 1 (the Python default) it means one call: a question asked while
the first call past ``timeout_s`` is still running trips it, so every question still
to be asked is refused.

**A connected target** (``connect``) is one answerer the target already runs, a
Python function or Crucible's own HTTP client: no build, so no documents, on a
thread of its own, under the same slots, memo, breaker and error rules. An HTTP
answerer's error (``rag_crucible.targets.http.HttpCallError``) keeps its kind
(``transport``, ``timeout``, ``http_status``, ``malformed``) and how many
requests it sent; a reply with a status the target declares a refusal is a
declared refusal; and the calls it retried are counted.

**Builds** run one at a time, in the order asked. A build past ``build_timeout_s``
is a ``TargetBuildError`` but keeps its turn: once it returns, what it built is
closed like any build, and the next build waits for that, at most
``build_timeout_s``, or is a ``TargetBuildError`` too, so two builds never overlap.

The limit: an abandoned call or build keeps running on its thread until it returns,
and may keep spending the target's resources; threads are daemons, so they do not
hold the process open at exit, and a build still running then is never closed. What
the late close of an abandoned build raises is not reported.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import inspect
import itertools
import queue
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import model_validator

from rag_crucible.targets.coerce import (
    Answerer,
    Reading,
    dispatch,
    read_contexts,
    read_response,
)
from rag_crucible.targets.errors import (
    MalformedResponse,
    TargetBuildError,
    TargetTransportError,
    TargetUnreachableError,
    exception_text,
)
from rag_crucible.targets.refs import user_frame
from rag_crucible.targets.scrub import Scrubber, cap, scrub_and_cap, scrub_and_cap_head
from rag_crucible.targets.types import LabDocuments
from rag_crucible.types import StrictModel

DEFAULT_TIMEOUT_S = 300.0  # per answer call, Python targets
BREAKER_TRANSPORT_FAILURES = 10
QUESTION_CHARS = 200  # a question, as an error message names it
CONNECTED = "connected"  # a connected target's one handle, where a build has a namespace

ErrorKind = Literal["raised", "timeout", "malformed", "http_status", "transport"]


class Refusals(StrictModel):
    """How the target declares a refusal (``target.refusals``); each list may be
    empty. ``status`` is HTTP only."""

    exceptions: tuple[str, ...] = ()  # module.qualname, matched against the raised type's MRO
    status: tuple[int, ...] = ()
    answers: tuple[str, ...] = ()  # exact replies, whitespace and case ignored


class CallError(StrictModel):
    kind: ErrorKind
    message: str  # scrubbed, at most 500 characters
    attempts: int = 1
    elapsed_ms: float | None


class Outcome(StrictModel):
    """How one call for one question on one build ended: a reading (a response or a
    declared refusal) or an error, never both."""

    question: str
    reading: Reading | None
    error: CallError | None
    refused: str | None = None  # the declaration that matched: "exception NAME" or "answer"
    elapsed_ms: float | None

    @model_validator(mode="after")
    def _one_of_reading_or_error(self) -> Outcome:
        if (self.reading is None) == (self.error is None):
            raise ValueError("an outcome has a reading or an error, never both or neither")
        return self


@dataclass(frozen=True)
class Asked:
    """One ``ask``: the outcome, and whether it came from the memo (a hit adds no
    timing sample)."""

    outcome: Outcome
    memo_hit: bool


class RuntimeCounts(StrictModel):
    calls: int  # target calls made
    memo_hits: int
    refusals: int
    errors: int
    retried: int  # calls an HTTP client sent more than once; always 0 for Python code
    abandoned: int  # calls that exceeded timeout_s, left running on their thread


# ------------------------------------------------------------------------------ runtime


class TargetRuntime:
    """Builds, calls and closes one target's builds, under one set of slots."""

    def __init__(
        self,
        *,
        concurrency: int = 1,
        timeout_s: float | None = DEFAULT_TIMEOUT_S,
        build_timeout_s: float | None = None,
        refusals: Refusals | None = None,
        input_key: str | None = None,
        contexts_key: str | None = None,
        scrubber: Scrubber | None = None,
        user_roots: Sequence[Path] = (),
    ) -> None:
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        for name, value in (("timeout_s", timeout_s), ("build_timeout_s", build_timeout_s)):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be above 0, or None for no limit")
        self.concurrency = concurrency
        self.timeout_s = timeout_s
        self.build_timeout_s = build_timeout_s
        self.refusals = refusals
        self.input_key = input_key
        self.contexts_key = contexts_key
        self.scrubber = scrubber if scrubber is not None else Scrubber.from_environment()
        self.user_roots = tuple(Path(root).resolve() for root in user_roots)
        self._refusal_answers = frozenset(_normalise(a) for a in (refusals or Refusals()).answers)
        self._slots = _Slots(concurrency)
        self._breaker = Breaker()
        self._build_lock: asyncio.Lock | None = None
        self._builds = itertools.count(1)
        self._abandoned_build: concurrent.futures.Future[list[str]] | None = None
        self._open: list[BuildHandle] = []
        self._handles: list[BuildHandle] = []  # every handle made, closed ones included
        self._loop: asyncio.AbstractEventLoop | None = None
        self.calls = 0
        self.memo_hits = 0
        self.refusals_seen = 0
        self.errors = 0
        self.abandoned = 0

    def counts(self) -> RuntimeCounts:
        return RuntimeCounts(
            calls=self.calls,
            memo_hits=self.memo_hits,
            refusals=self.refusals_seen,
            errors=self.errors,
            retried=sum(
                int(getattr(h.answerer.target, "retried", 0))
                for h in self._handles
                if h.answerer.transport
            ),
            abandoned=self.abandoned,
        )

    @property
    def breaker(self) -> Breaker:
        return self._breaker

    async def build(
        self,
        builder: Callable[[LabDocuments], Any],
        documents: LabDocuments,
        *,
        resolve_id: Callable[[str], bool] | None = None,
    ) -> BuildHandle:
        """Call ``builder(documents)`` on a new build thread, one build at a time in
        the order asked (FIFO), and dispatch what it returns. Raises
        ``TargetBuildError`` when the build raises, exceeds ``build_timeout_s`` or
        returns something Crucible cannot call; the documents' ``on_close``
        callbacks still run, for a build past ``build_timeout_s`` once it returns
        (with its answerer's ``aclose()`` or ``close()``). That build keeps its
        turn until it has returned and been closed: the next build waits for it,
        at most ``build_timeout_s``, then raises ``TargetBuildError`` without
        running. Once the breaker has tripped, nothing more is built either:
        ``TargetUnreachableError``."""
        self._breaker.check()
        self._loop = asyncio.get_running_loop()
        if self._build_lock is None:
            self._build_lock = asyncio.Lock()  # FIFO: waiters are woken in order
        async with self._build_lock:
            self._breaker.check()  # it may have tripped while this build waited its turn
            await self._wait_for_abandoned_build()
            thread = _BuildThread(f"rag-crucible-build-{next(self._builds)}")
            job = thread.submit(lambda: self._run_build(thread, builder, documents))
            try:
                result = await asyncio.wait_for(
                    asyncio.shield(asyncio.wrap_future(job)), self.build_timeout_s
                )
            except TimeoutError:
                # Jobs run one at a time, so this close runs once build() returns, and
                # the thread ends after it.
                self._abandoned_build = thread.submit(lambda: _close_late(thread, job, documents))
                thread.stop()
                raise TargetBuildError(
                    f"build() did not return within build_timeout_s={self.build_timeout_s:g} s"
                ) from None
            if isinstance(result, _BuildFailure):
                errors = await _wait_close(thread, lambda: _run_close(thread, None, documents))
                thread.stop()
                message = result.message
                if errors:
                    message = scrub_and_cap(f"{message}; closing it: {errors[0]}", self.scrubber)
                raise TargetBuildError(message)
            handle = BuildHandle(self, thread, result, documents, resolve_id)
            self._open.append(handle)
            self._handles.append(handle)
            return handle

    async def connect(
        self,
        answerer: Answerer,
        *,
        resolve_id: Callable[[str], bool] | None = None,
    ) -> BuildHandle:
        """A connected target's one handle: ``answerer`` (``dispatch`` of the
        object a spec's ``answer:`` names, or an HTTP client's ``answerer()``)
        on a thread of its own, called under this runtime's slots, memo and
        breaker. Nothing is built, so nothing is handed over."""
        self._breaker.check()
        self._loop = asyncio.get_running_loop()
        thread = _BuildThread(f"rag-crucible-{CONNECTED}")
        handle = BuildHandle(self, thread, answerer, None, resolve_id)
        self._open.append(handle)
        self._handles.append(handle)
        return handle

    async def _wait_for_abandoned_build(self) -> None:
        """Wait, at most ``build_timeout_s``, for a build that exceeded it to return
        and be closed, so that its code never runs beside the next build's."""
        abandoned = self._abandoned_build
        if abandoned is None:
            return
        assert self.build_timeout_s is not None  # only a build past it is abandoned
        try:
            await asyncio.wait_for(
                asyncio.shield(asyncio.wrap_future(abandoned)), self.build_timeout_s
            )
        except TimeoutError:
            limit = f"{self.build_timeout_s:g} s"
            raise TargetBuildError(
                f"build() did not start: an earlier build exceeded build_timeout_s={limit} "
                f"and had not returned {limit} later; builds run one at a time"
            ) from None
        except Exception:
            pass  # what its close raised is not this build's error
        self._abandoned_build = None

    async def aclose(self) -> dict[str, tuple[str, ...]]:
        """Close every open build; ``{namespace: errors}`` for the ones whose close
        reported an error."""
        errors: dict[str, tuple[str, ...]] = {}
        for handle in list(self._open):
            found = await handle.aclose()
            if found:
                errors[handle.namespace] = found
        return errors

    # -- on the build thread

    def _run_build(
        self, thread: _BuildThread, builder: Callable[[LabDocuments], Any], documents: LabDocuments
    ) -> Answerer | _BuildFailure:
        try:
            built = builder(documents)
            if inspect.isawaitable(built):
                built = thread.run(built)
        except (Exception, SystemExit) as exc:
            text = f"build() raised {exception_text(exc)}"
            where = user_frame(exc, self.user_roots)
            return _BuildFailure(scrub_and_cap_head(text, where, self.scrubber))
        try:
            return dispatch(built, concurrency=self.concurrency, input_key=self.input_key)
        except TargetBuildError as exc:
            return _BuildFailure(scrub_and_cap(str(exc), self.scrubber))

    # -- on Crucible's loop

    def _check(self) -> None:
        """Raise when the breaker has tripped, or trip it when every slot is held by a
        call past its timeout."""
        self._breaker.check()
        if self._slots.hung >= self._slots.n:
            self._breaker.trip(
                f"the target stopped answering: all {self._slots.n} call slot(s) are held by "
                f"calls that exceeded timeout_s={self.timeout_s:g} s and have not returned"
            )
            self._breaker.check()

    def _release(self, state: _CallState) -> None:
        state.finished = True
        self._slots.release(hung=state.timed_out)

    def _schedule_release(self, state: _CallState) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):  # the loop closed after the check
            loop.call_soon_threadsafe(self._release, state)

    def _timed_out(self, state: _CallState) -> None:
        if not state.finished:
            self.abandoned += 1
            state.timed_out = True
            self._slots.mark_hung()

    def _outcome(self, question: str, answerer: Answerer, result: _JobResult) -> Outcome:
        if result.reading is not None:
            reading, refused = result.reading, result.refused
            if refused is None and _normalise(reading.answer) in self._refusal_answers:
                reading = _as_refusal(reading, "a declared refusal answer (refusals.answers)")
                refused = "answer"
            if self.refusals is not None and reading.abstained is None:
                read_from = {**reading.read_from, "abstained": "false: no declared refusal matched"}
                reading = reading.model_copy(update={"abstained": False, "read_from": read_from})
            if refused is not None:
                self.refusals_seen += 1
            if answerer.transport:
                self._breaker.transport_ok()
            return Outcome(
                question=question,
                reading=reading,
                error=None,
                refused=refused,
                elapsed_ms=result.elapsed_ms,
            )
        self.errors += 1
        on = self._on_question(question)
        attempts = 1
        if result.malformed is not None:
            kind: ErrorKind = "malformed"
            text, tail = result.malformed, on
        elif answerer.transport and _http_error(result.exc) is not None:
            # Crucible's own HTTP client: its kind and the requests it sent, its
            # text already naming the request; transport failures trip the breaker.
            kind, attempts = _http_error(result.exc) or ("raised", 1)
            if kind == "transport":
                self._breaker.transport_failure(str(result.exc))
            else:
                self._breaker.transport_ok()
            text, tail = str(result.exc), on
        else:
            assert result.exc is not None
            kind = "raised"
            if answerer.transport and isinstance(result.exc, TargetTransportError):
                kind = "transport"
                self._breaker.transport_failure(str(result.exc))
            elif answerer.transport:
                self._breaker.transport_ok()
            text = exception_text(result.exc)
            tail = user_frame(result.exc, self.user_roots) + on
            if answerer.input_key is None and answerer.schema_properties and kind == "raised":
                tail += (
                    f"; the runnable's input schema has properties "
                    f"{', '.join(answerer.schema_properties)}: if it takes a dict, pass "
                    "--input-key (target.input_key) naming the question's key"
                )
        return Outcome(
            question=question,
            reading=None,
            error=CallError(
                kind=kind,
                message=scrub_and_cap_head(text, tail, self.scrubber),
                attempts=attempts,
                elapsed_ms=result.elapsed_ms,
            ),
            elapsed_ms=result.elapsed_ms,
        )

    def _timeout_outcome(self, question: str, answerer: Answerer) -> Outcome:
        self.errors += 1
        assert self.timeout_s is not None
        text = f"{answerer.call_note} exceeded timeout_s={self.timeout_s:g} s"
        message = scrub_and_cap_head(text, self._on_question(question), self.scrubber)
        elapsed = self.timeout_s * 1000.0
        return Outcome(
            question=question,
            reading=None,
            error=CallError(kind="timeout", message=message, elapsed_ms=elapsed),
            elapsed_ms=elapsed,
        )

    def _on_question(self, question: str) -> str:
        """`` on question '…'``, the question scrubbed and then cut to
        ``QUESTION_CHARS``, so that it leaves room for the error's own text."""
        return f" on question {cap(self.scrubber.text(question), QUESTION_CHARS)!r}"


class BuildHandle:
    """One build: its answerer, its documents, its memo and its thread."""

    def __init__(
        self,
        runtime: TargetRuntime,
        thread: _BuildThread,
        answerer: Answerer,
        documents: LabDocuments | None,
        resolve_id: Callable[[str], bool] | None,
    ) -> None:
        self.runtime = runtime
        self.answerer = answerer
        self.documents = documents
        self.resolve_id = resolve_id
        self._thread = thread
        self._memo: dict[str, asyncio.Future[Outcome]] = {}
        self._closed = False
        self._pool: concurrent.futures.ThreadPoolExecutor | None = None
        if runtime.concurrency > 1:
            if answerer.is_async:
                thread.serve()
            else:
                self._pool = concurrent.futures.ThreadPoolExecutor(
                    max_workers=runtime.concurrency, thread_name_prefix=f"{thread.name}-call"
                )

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def namespace(self) -> str:
        """The build's namespace; ``connected`` for a connected target's handle."""
        return self.documents.namespace if self.documents is not None else CONNECTED

    async def ask(self, question: str) -> Asked:
        """The outcome for ``question`` on this build: called once, shared by every
        asker, in flight or after. Raises ``TargetUnreachableError`` when the
        breaker has tripped before this question was asked."""
        if self._closed:
            raise RuntimeError("this build is closed")
        memo = self._memo.get(question)
        if memo is not None:
            outcome = await asyncio.shield(memo)
            self.runtime.memo_hits += 1
            return Asked(outcome, memo_hit=True)
        task = asyncio.ensure_future(self._call(question))
        self._memo[question] = task
        try:
            outcome = await asyncio.shield(task)
        except TargetUnreachableError:
            if self._memo.get(question) is task:
                del self._memo[question]  # never asked; a later ask meets the breaker again
            raise
        return Asked(outcome, memo_hit=False)

    async def ask_again(self, question: str) -> Outcome:
        """A new call for ``question``, outside the memo and leaving it as it is:
        the isolation probe asks one build the same question more than once
        (RFC §6.2). Raises ``TargetUnreachableError`` when the breaker has
        tripped."""
        if self._closed:
            raise RuntimeError("this build is closed")
        return await self._call(question)

    async def aclose(self) -> tuple[str, ...]:
        """Call the answerer's ``aclose()`` or ``close()``, then every ``on_close``
        callback, once each, on the build thread. Returns what any of them raised,
        scrubbed. A build thread still busy with an abandoned call gets
        ``timeout_s`` to finish closing."""
        if self._closed:
            return ()
        self._closed = True
        if self in self.runtime._open:
            self.runtime._open.remove(self)
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        self._thread.stop_serving()
        errors = await _wait_close(
            self._thread,
            lambda: _run_close(self._thread, self.answerer.target, self.documents),
            timeout_s=self.runtime.timeout_s,
        )
        self._thread.stop()
        return tuple(scrub_and_cap(e, self.runtime.scrubber) for e in errors)

    async def _call(self, question: str) -> Outcome:
        runtime = self.runtime
        await runtime._slots.acquire(runtime._check)
        state = _CallState()
        runtime.calls += 1
        try:
            job = self._start(question)
        except BaseException:
            runtime._release(state)
            raise
        job.add_done_callback(lambda _: runtime._schedule_release(state))
        try:
            result = await asyncio.wait_for(
                asyncio.shield(asyncio.wrap_future(job)), runtime.timeout_s
            )
        except TimeoutError:
            runtime._timed_out(state)
            return runtime._timeout_outcome(question, self.answerer)
        return runtime._outcome(question, self.answerer, result)

    def _start(self, question: str) -> concurrent.futures.Future[_JobResult]:
        if self._pool is not None:
            return self._pool.submit(self._sync_job, question)
        if self._thread.serving:
            return asyncio.run_coroutine_threadsafe(self._async_job(question), self._thread.loop)
        return self._thread.submit(lambda: self._sync_job(question))

    # -- on the build thread or a pool thread

    def _sync_job(self, question: str) -> _JobResult:
        started = time.perf_counter()
        try:
            raw = self.answerer.call(question)
            if inspect.isawaitable(raw):
                raw = self._thread.run(raw)
        except (Exception, SystemExit) as exc:
            return self._failed(exc, started)
        return self._read(raw, started)

    async def _async_job(self, question: str) -> _JobResult:
        started = time.perf_counter()
        try:
            raw = self.answerer.call(question)
            if inspect.isawaitable(raw):
                raw = await raw
        except (Exception, SystemExit) as exc:
            return self._failed(exc, started)
        return self._read(raw, started)

    def _read(self, raw: Any, started: float) -> _JobResult:
        try:
            reading = read_response(
                raw,
                method=self.answerer.call_note,
                contexts_key=self.runtime.contexts_key,
                resolve_id=self.resolve_id,
            )
        except MalformedResponse as exc:
            return _JobResult(malformed=str(exc), elapsed_ms=_ms_since(started))
        refused = None
        if self.answerer.transport:
            reading, refused = _http_reading(self.answerer, raw, reading)
        return _JobResult(reading=reading, refused=refused, elapsed_ms=_ms_since(started))

    def _failed(self, exc: BaseException, started: float) -> _JobResult:
        elapsed = _ms_since(started)
        refusals = self.runtime.refusals
        name = _declared(exc, refusals.exceptions) if refusals is not None else None
        if name is None:
            return _JobResult(exc=exc, elapsed_ms=elapsed)
        try:
            contexts = read_contexts(
                _attr(exc, "contexts"),
                method=self.answerer.call_note,
                where=f"the refusal's {name}.contexts",
                resolve_id=self.resolve_id,
            )
        except MalformedResponse as malformed:
            return _JobResult(malformed=str(malformed), elapsed_ms=elapsed)
        read_from = {
            "method": self.answerer.call_note,
            "response": f"declared refusal: exception {name}",
            "answer": "empty: a declared refusal",
            "contexts": f"{name}.contexts" if contexts is not None else "not reported",
            "retrieved": "not reported",
            "abstained": "true: a declared refusal",
        }
        reading = Reading(
            answer="", contexts=contexts, retrieved=None, abstained=True, read_from=read_from
        )
        return _JobResult(reading=reading, refused=f"exception {name}", elapsed_ms=elapsed)


# ------------------------------------------------------------------------------ breaker


class Breaker:
    """Trips on ``BREAKER_TRANSPORT_FAILURES`` consecutive transport failures of
    Crucible's own client, or when the runtime finds every slot held by a call past
    its timeout. Once tripped it stays tripped."""

    def __init__(self, threshold: int = BREAKER_TRANSPORT_FAILURES) -> None:
        self.threshold = threshold
        self.message: str | None = None
        self._consecutive = 0

    @property
    def tripped(self) -> bool:
        return self.message is not None

    def transport_failure(self, description: str) -> None:
        self._consecutive += 1
        if self._consecutive >= self.threshold:
            self.trip(
                f"the target is unreachable: {self._consecutive} consecutive transport "
                f"failures; last: {description}"
            )

    def transport_ok(self) -> None:
        self._consecutive = 0

    def trip(self, message: str) -> None:
        if self.message is None:
            self.message = message

    def check(self) -> None:
        if self.message is not None:
            raise TargetUnreachableError(f"{self.message}; nothing more is sent to it")


# ------------------------------------------------------------------------------- slots


class _Slots:
    """N call slots on Crucible's loop. ``hung`` counts slots held by a call that
    exceeded its timeout and has not returned."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.held = 0
        self.hung = 0
        self._waiters: deque[asyncio.Future[None]] = deque()

    async def acquire(self, check: Callable[[], None]) -> None:
        while True:
            check()
            if self.held < self.n:
                self.held += 1
                return
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.append(waiter)
            try:
                await waiter
            finally:
                if waiter in self._waiters:
                    self._waiters.remove(waiter)

    def release(self, *, hung: bool) -> None:
        self.held -= 1
        if hung:
            self.hung -= 1
        self._wake()

    def mark_hung(self) -> None:
        self.hung += 1
        self._wake()

    def _wake(self) -> None:
        while self._waiters:
            waiter = self._waiters.popleft()
            if not waiter.done():
                waiter.set_result(None)


@dataclass
class _CallState:
    finished: bool = False  # the call returned (its slot was released)
    timed_out: bool = False  # it exceeded timeout_s before returning


# ------------------------------------------------------------------------- build thread


class _BuildThread:
    """A build's own thread and event loop. Jobs run one at a time; the loop is not
    running between them, unless the build serves async answers above concurrency 1."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.serving = False
        self._jobs: queue.SimpleQueue[
            tuple[Callable[[], Any], concurrent.futures.Future[Any]] | None
        ] = queue.SimpleQueue()
        self._started = threading.Event()
        self._stopped = False
        self.loop: asyncio.AbstractEventLoop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._main, name=name, daemon=True)
        self._thread.start()

    def _main(self) -> None:
        loop = self.loop
        try:
            while True:
                job = self._jobs.get()
                if job is None:
                    break
                fn, future = job
                if not future.set_running_or_notify_cancel():
                    continue
                asyncio.set_event_loop(loop)  # the target's own asyncio.run clears it
                try:
                    result = fn()
                except BaseException as exc:  # a job's own failure, for its awaiter
                    future.set_exception(exc)
                else:
                    future.set_result(result)
        finally:
            with contextlib.suppress(Exception):
                loop.run_until_complete(loop.shutdown_asyncgens())
            loop.close()

    def submit(self, fn: Callable[[], Any]) -> concurrent.futures.Future[Any]:
        future: concurrent.futures.Future[Any] = concurrent.futures.Future()
        if self._stopped:
            future.set_exception(RuntimeError("this build's thread has stopped"))
            return future
        self._jobs.put((fn, future))
        return future

    def run(self, awaitable: Awaitable[Any]) -> Any:
        """Run ``awaitable`` to completion on this thread's loop. Called from a job on
        this thread, or from a pool thread, which hands it to this thread."""
        if threading.current_thread() is self._thread:
            return self.loop.run_until_complete(_await(awaitable))
        if self.serving:
            return asyncio.run_coroutine_threadsafe(_await(awaitable), self.loop).result()
        return self.submit(lambda: self.loop.run_until_complete(_await(awaitable))).result()

    def serve(self) -> None:
        """Run the loop from now on, for async answers above concurrency 1."""
        self.serving = True
        self.submit(self.loop.run_forever)

    def stop_serving(self) -> None:
        if self.serving:
            self.serving = False
            with contextlib.suppress(RuntimeError):  # the loop is already closed
                self.loop.call_soon_threadsafe(self.loop.stop)

    def stop(self) -> None:
        """Let the thread end after the jobs already queued."""
        if not self._stopped:
            self._stopped = True
            self.stop_serving()
            self._jobs.put(None)


async def _await(awaitable: Awaitable[Any]) -> Any:
    return await awaitable


async def _wait_close(
    thread: _BuildThread, job: Callable[[], list[str]], *, timeout_s: float | None = None
) -> list[str]:
    future = thread.submit(job)
    try:
        return await asyncio.wait_for(asyncio.wrap_future(future), timeout_s)
    except TimeoutError:
        return [f"closing the build did not finish within {timeout_s:g} s"]


def _close_late(
    thread: _BuildThread, job: concurrent.futures.Future[Any], documents: LabDocuments
) -> list[str]:
    """On the build thread, after a build that exceeded ``build_timeout_s`` has
    returned (jobs run one at a time): close what it built, as any build is closed."""
    try:
        built = job.result(timeout=0)
    except BaseException:  # the build job's own failure; its callbacks still run
        built = None
    return _run_close(thread, built.target if isinstance(built, Answerer) else None, documents)


def _run_close(thread: _BuildThread, target: Any, documents: LabDocuments | None) -> list[str]:
    """On the build thread: the answerer's ``aclose()`` or ``close()``, then each
    ``on_close`` callback once. What raised is returned, not raised."""
    errors: list[str] = []
    if target is not None:
        aclose, close = _callable_attr(target, "aclose"), _callable_attr(target, "close")
        try:
            if aclose is not None:
                thread.run(aclose())
            elif close is not None:
                result = close()
                if inspect.isawaitable(result):
                    thread.run(result)
        except Exception as exc:
            errors.append(f"close() raised {exception_text(exc)}")
    for callback in documents._take_close_callbacks() if documents is not None else ():
        try:
            result = callback()
            if inspect.isawaitable(result):
                thread.run(result)
        except Exception as exc:
            errors.append(f"an on_close callback raised {exception_text(exc)}")
    return errors


# ------------------------------------------------------------------------------ helpers


@dataclass(frozen=True)
class _BuildFailure:
    message: str


@dataclass(frozen=True)
class _JobResult:
    reading: Reading | None = None
    refused: str | None = None
    malformed: str | None = None
    exc: BaseException | None = field(default=None)
    elapsed_ms: float | None = None


def _ms_since(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _http_error(exc: BaseException | None) -> tuple[ErrorKind, int] | None:
    """An HTTP client's error kind and the requests it sent, or None for any
    other exception (``rag_crucible.targets.http.HttpCallError``, imported here:
    that module imports this one)."""
    from rag_crucible.targets.http import HttpCallError

    if isinstance(exc, HttpCallError):
        return exc.kind, exc.attempts
    return None


def _http_reading(answerer: Answerer, raw: Any, reading: Reading) -> tuple[Reading, str | None]:
    """An HTTP client's reply as read: where its ``response:`` mapping read each
    field from, and, for a reply with a status the target declares a refusal,
    that refusal (``status N``)."""
    from rag_crucible.targets.http import HttpAnswerer, RefusedResponse

    read_from = dict(reading.read_from)
    target = answerer.target
    mapping = target.target.response if isinstance(target, HttpAnswerer) else None
    if mapping is not None:
        for field_name, note in mapping.notes().items():
            read_from[field_name] = f"{note} of the reply"
        # The table read each passage at the key the mapping wrote it to, not
        # where the reply held it: ``passages.<name>`` says where.
        for name, path in (
            ("text", mapping.context_text),
            ("id", mapping.context_id),
            ("score", mapping.context_score),
        ):
            if path is not None:
                for field_name in ("contexts", "retrieved"):
                    read_from.pop(f"{field_name}.{name}", None)
    refused = None
    if isinstance(raw, RefusedResponse):
        refused = f"status {raw.status}"
        read_from["response"] = f"declared refusal: HTTP {raw.status}"
        read_from["answer"] = "empty: a declared refusal"
        read_from["abstained"] = "true: a declared refusal"
    if read_from == reading.read_from:
        return reading, refused
    return reading.model_copy(update={"read_from": read_from}), refused


def _normalise(text: str) -> str:
    return " ".join(text.split()).casefold()


def _as_refusal(reading: Reading, how: str) -> Reading:
    read_from = {**reading.read_from, "abstained": f"true: {how}", "answer": f"empty: {how}"}
    return reading.model_copy(update={"answer": "", "abstained": True, "read_from": read_from})


def _declared(exc: BaseException, names: Sequence[str]) -> str | None:
    """The first class in the raised type's MRO whose ``module.qualname`` is declared."""
    declared = set(names)
    for cls in type(exc).__mro__:
        name = f"{cls.__module__}.{cls.__qualname__}"
        if name in declared:
            return name
    return None


def _attr(obj: Any, name: str) -> Any:
    try:
        return getattr(obj, name, None)
    except Exception:
        return None


def _callable_attr(obj: Any, name: str) -> Any:
    value = _attr(obj, name)
    return value if callable(value) else None
