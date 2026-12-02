"""Bounded concurrency for suite items.

Suite items are independent by construction; ``bounded_gather`` runs them
through a semaphore sized by ``suites.concurrency`` and preserves input order,
so aggregation and records stay deterministic regardless of completion order.
When one item raises, or the gather is cancelled, the items still running are
cancelled and those that never started are closed: none runs after the
failure, and none is left un-awaited (Python warns of each such coroutine when
it is collected, which a failed lab run printed to its user).
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")


async def bounded_gather(coros: list[Coroutine[Any, Any, T]], limit: int) -> list[T]:
    semaphore = asyncio.Semaphore(limit)
    failed = False

    async def run_one(coro: Coroutine[Any, Any, T]) -> T:
        nonlocal failed
        async with semaphore:
            if failed:  # an item failed while this one waited: it never starts
                coro.close()
                raise asyncio.CancelledError
            try:
                return await coro
            except BaseException:
                failed = True
                raise

    tasks = [asyncio.ensure_future(run_one(coro)) for coro in coros]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        for coro in coros:
            if inspect.getcoroutinestate(coro) == inspect.CORO_CREATED:
                coro.close()
        raise
