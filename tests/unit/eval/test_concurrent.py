from __future__ import annotations

import asyncio
import inspect

import pytest

from rag_crucible.eval.concurrent import bounded_gather


async def test_bounded_gather_preserves_input_order() -> None:
    async def finish_after(value: int, delay: float) -> int:
        await asyncio.sleep(delay)
        return value

    results = await bounded_gather(
        [
            finish_after(1, 0.03),
            finish_after(2, 0.01),
            finish_after(3, 0.0),
        ],
        limit=3,
    )

    assert results == [1, 2, 3]


async def test_bounded_gather_never_exceeds_limit() -> None:
    active = 0
    peak = 0

    async def observe_concurrency(value: int) -> int:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.01)
        active -= 1
        return value

    results = await bounded_gather(
        [observe_concurrency(value) for value in range(6)],
        limit=2,
    )

    assert results == list(range(6))
    assert peak == 2


async def test_bounded_gather_propagates_task_failure() -> None:
    async def fail() -> None:
        raise RuntimeError("task failed")

    with pytest.raises(RuntimeError, match="task failed"):
        await bounded_gather([fail()], limit=1)


async def test_a_failure_closes_the_coroutines_that_never_started() -> None:
    """The items behind the semaphore when one fails are never run: each is closed,
    so none is left un-awaited (Python warns of such a coroutine when it is
    collected), and none runs after the failure."""
    ran: list[int] = []

    async def item(value: int) -> int:
        if value == 0:
            raise RuntimeError("the first item failed")
        ran.append(value)
        return value

    coros = [item(value) for value in range(4)]
    with pytest.raises(RuntimeError, match="the first item failed"):
        await bounded_gather(coros, limit=1)
    await asyncio.sleep(0.01)
    assert ran == []
    assert [inspect.getcoroutinestate(c) for c in coros] == [inspect.CORO_CLOSED] * 4


async def test_cancelling_the_gather_closes_what_never_started() -> None:
    started = asyncio.Event()

    async def slow() -> None:
        started.set()
        await asyncio.sleep(10)

    async def quick() -> None:
        return None

    coros = [slow(), quick(), quick()]
    task = asyncio.ensure_future(bounded_gather(coros, limit=1))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0.01)
    assert [inspect.getcoroutinestate(c) for c in coros] == [inspect.CORO_CLOSED] * 3
