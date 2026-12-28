"""``worker.mark_interrupted``: the runs a process was executing when its
event loop stopped under them, which nothing in ``execute_run`` could mark."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.runner import ResultStore, mark_interrupted, worker
from rag_crucible.runner.models import ClaimedRun
from rag_crucible.runner.worker import INTERRUPTED, execute_run

from ...conftest import make_fake_spec


@pytest.fixture(autouse=True)
def _no_claim_left_over() -> Iterator[None]:
    worker._EXECUTING.clear()
    yield
    worker._EXECUTING.clear()


@pytest.fixture
def store(tmp_path: Path) -> ResultStore:
    return ResultStore(tmp_path / "crucible.db")


def _claimed(store: ResultStore, tmp_path: Path) -> ClaimedRun:
    corpus = tmp_path / "corpus"
    corpus.mkdir(exist_ok=True)
    (corpus / "document.txt").write_text("a run to interrupt", encoding="utf-8")
    store.submit_run(make_fake_spec(corpus, name="interrupted"))
    claimed = store.claim_next("w")
    assert claimed is not None
    return claimed


class _Suspend:
    """An await that hands control back and is never resumed by a loop."""

    def __await__(self) -> Generator[None, None, None]:
        yield


def _suspended_at_the_index_build(
    store: ResultStore, claimed: ClaimedRun, monkeypatch: pytest.MonkeyPatch
) -> Any:
    """``execute_run`` driven by hand up to its first await, as a task holds it."""

    async def pause(*args: object, **kwargs: object) -> None:
        await _Suspend()

    monkeypatch.setattr(worker, "load_or_build_index", pause)
    coroutine = execute_run(store, claimed, assume_yes=True)
    coroutine.send(None)
    assert store.get_run(claimed.id).status == "running"
    return coroutine


def test_a_run_whose_task_was_dropped_is_marked(
    store: ResultStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A loop that closes with the task still pending closes its coroutine: no
    ``except`` there sees an interruption, and the run stays ``running``."""
    claimed = _claimed(store, tmp_path)
    coroutine = _suspended_at_the_index_build(store, claimed, monkeypatch)

    coroutine.close()

    assert store.get_run(claimed.id).status == "running"
    assert mark_interrupted() == [claimed.id]
    stopped = store.get_run(claimed.id)
    assert (stopped.status, stopped.error) == ("failed", INTERRUPTED)
    assert mark_interrupted() == []


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, asyncio.CancelledError])
def test_a_run_execute_run_marked_itself_is_left_as_it_is(
    store: ResultStore,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    interruption: type[BaseException],
) -> None:
    claimed = _claimed(store, tmp_path)
    coroutine = _suspended_at_the_index_build(store, claimed, monkeypatch)

    with pytest.raises(interruption):
        coroutine.throw(interruption())

    stopped = store.get_run(claimed.id)
    assert (stopped.status, stopped.error) == ("failed", INTERRUPTED)
    assert mark_interrupted() == []


def test_a_second_interruption_inside_the_marking_leaves_the_run_to_be_marked(
    store: ResultStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A terminal's second hangup landed here: inside the store call that
    ``execute_run`` makes to mark the run."""
    claimed = _claimed(store, tmp_path)
    coroutine = _suspended_at_the_index_build(store, claimed, monkeypatch)
    mark_failed = store.mark_failed

    def interrupted_again(run_id: str, error: str) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(store, "mark_failed", interrupted_again)
    with pytest.raises(KeyboardInterrupt):
        coroutine.throw(KeyboardInterrupt())
    assert store.get_run(claimed.id).status == "running"

    monkeypatch.setattr(store, "mark_failed", mark_failed)
    assert mark_interrupted() == [claimed.id]
    assert store.get_run(claimed.id).error == INTERRUPTED


def test_a_run_that_crashed_leaves_nothing_to_mark(
    store: ResultStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``execute_run`` marks a crash with its own reason, and forgets the run."""
    claimed = _claimed(store, tmp_path)

    async def build(*args: object, **kwargs: object) -> None:
        raise RuntimeError("the build crashed")

    monkeypatch.setattr(worker, "load_or_build_index", build)
    asyncio.run(execute_run(store, claimed, assume_yes=True))

    assert worker._EXECUTING == {}
    assert mark_interrupted() == []
    stopped = store.get_run(claimed.id)
    assert (stopped.status, stopped.error) == ("failed", "RuntimeError: the build crashed")


def test_a_run_another_worker_holds_is_never_marked(store: ResultStore, tmp_path: Path) -> None:
    """A `submit` waiting on a worker's run executes nothing, so stopping it
    marks nothing."""
    claimed = _claimed(store, tmp_path)

    assert mark_interrupted() == []
    assert store.get_run(claimed.id).status == "running"


def test_a_store_that_cannot_be_read_is_logged_and_does_not_raise(
    store: ResultStore, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """It runs while an interruption is being raised, which a second error
    would replace."""
    claimed = _claimed(store, tmp_path)

    class Unreadable:
        def get_run(self, run_id: str) -> None:
            raise OSError("disk gone")

    worker._EXECUTING["gone"] = Unreadable()  # type: ignore[assignment]
    worker._EXECUTING[claimed.id] = store

    with caplog.at_level(logging.ERROR, logger=worker.logger.name):
        assert mark_interrupted() == [claimed.id]

    assert "run gone could not be marked interrupted" in caplog.text
    assert worker._EXECUTING == {}
