"""Send real signals after the CLI has claimed a run in SQLite."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rag_crucible.runner.store import ResultStore
from rag_crucible.runner.worker import INTERRUPTED

SPEC = Path(__file__).resolve().parents[2] / "specs" / "smoke-fake.yaml"

# The child starts as a command typed at a terminal does, whatever the test
# run inherited: under `nohup`, or as a script's background job, SIGHUP or
# SIGINT arrive ignored, and an ignored signal stops nothing.
_AS_FROM_A_TERMINAL = """
import signal
signal.signal(signal.SIGINT, signal.default_int_handler)
signal.signal(signal.SIGTERM, signal.SIG_DFL)
signal.signal(signal.SIGHUP, signal.SIG_DFL)
"""

# Pause only the expensive index build: the main task is suspended at an await.
# The CLI, claim and failure path are real.
_AT_THE_INDEX_BUILD = (
    _AS_FROM_A_TERMINAL
    + """
import asyncio
import sys
from pathlib import Path
from rag_crucible.cli import app
from rag_crucible.runner import worker

ready = Path(sys.argv.pop(1))

async def pause(*args, **kwargs):
    ready.touch()
    await asyncio.sleep(60)

worker.load_or_build_index = pause
app()
"""
)

# Pause there too, and have the signal reach a thread that does nothing, where
# the system may put it. The parent says when, by writing the file `go`.
_IN_AN_IDLE_THREAD = (
    _AS_FROM_A_TERMINAL
    + """
import asyncio
import sys
import threading
import time
from pathlib import Path
from rag_crucible.cli import app
from rag_crucible.runner import worker

ready = Path(sys.argv.pop(1))
idle = threading.Thread(target=threading.Event().wait, daemon=True)
idle.start()

def send():
    while not ready.with_name("go").exists():
        time.sleep(0.01)
    signal.pthread_kill(idle.ident, signal.SIGTERM)

async def pause(*args, **kwargs):
    threading.Thread(target=send, daemon=True).start()
    ready.touch()
    await asyncio.sleep(60)

worker.load_or_build_index = pause
app()
"""
)

# Pause inside a suite's own task, in work that does not yield to the event
# loop: where a run spends its time, and where the signal finds a task that is
# not the one holding the run.
_IN_A_SUITE_TASK = (
    _AS_FROM_A_TERMINAL
    + """
import sys
import time
from pathlib import Path
from rag_crucible.cli import app
from rag_crucible.targets import managed

ready = Path(sys.argv.pop(1))
answer = managed.ManagedTarget.ask

async def pause(self, *args, **kwargs):
    ready.touch()
    time.sleep(1.5)
    return await answer(self, *args, **kwargs)

managed.ManagedTarget.ask = pause
app()
"""
)


def _stop(
    tmp_path: Path, child_code: str, command: str, signals: list[tuple[str, float]]
) -> tuple[ResultStore, str, int, str]:
    """Start ``command`` on the smoke spec, wait until its run is ``running``
    and the child is paused, then send each of ``signals`` (a name, and the
    seconds to wait after sending it). Returns the store, the run's id, the
    command's exit code and what it wrote to stderr."""
    db = tmp_path / "runs.db"
    ready = tmp_path / "ready"
    env = {**os.environ, "RAG_CRUCIBLE_ARTIFACTS_DIR": str(tmp_path / "artifacts")}
    cli = [sys.executable, "-c", child_code, str(ready)]
    submit = ["submit", str(SPEC), "--db", str(db)]
    if command == "worker":
        subprocess.run(
            [*cli, *submit, "--queue-only"], env=env, cwd=tmp_path, check=True, timeout=30
        )
        args = ["worker", "--once", "--db", str(db)]
    else:
        args = submit
    with subprocess.Popen(
        [*cli, *args], env=env, cwd=tmp_path, stderr=subprocess.PIPE, text=True
    ) as child:
        try:
            deadline = time.monotonic() + 30
            while not ready.exists():
                assert child.poll() is None, "CLI exited before its pause"
                assert time.monotonic() < deadline, "CLI never reached its pause"
                time.sleep(0.02)
            store = ResultStore(db)
            (run,) = store.list_runs()
            assert run.status == "running"
            (tmp_path / "go").touch()
            for signame, wait in signals:
                child.send_signal(getattr(signal, signame))
                time.sleep(wait)
            _, stderr = child.communicate(timeout=20)
        finally:
            if child.poll() is None:
                child.kill()
    return store, run.id, child.returncode, stderr


def _assert_marked_interrupted(
    store: ResultStore, run_id: str, returncode: int, stderr: str, command: str
) -> None:
    stopped = store.get_run(run_id)
    assert stopped.status == "failed"
    assert stopped.error == INTERRUPTED
    assert returncode == 130
    # `submit` says what became of its run.
    said = f"run {run_id} is stored as failed, interrupted" in stderr
    assert said is (command == "submit")


@pytest.mark.skipif(os.name != "posix", reason="POSIX process signals")
@pytest.mark.parametrize("command", ["submit", "worker"])
@pytest.mark.parametrize("signame", ["SIGTERM", "SIGHUP", "SIGINT"])
def test_interrupted_run(tmp_path: Path, command: str, signame: str) -> None:
    store, run_id, returncode, stderr = _stop(
        tmp_path, _AT_THE_INDEX_BUILD, command, [(signame, 0)]
    )

    _assert_marked_interrupted(store, run_id, returncode, stderr, command)
    assert "Traceback" not in stderr
    # Nothing was written beside the database.
    assert not (tmp_path / "results").exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process signals")
@pytest.mark.parametrize("command", ["submit", "worker"])
@pytest.mark.parametrize("signame", ["SIGTERM", "SIGHUP", "SIGINT"])
def test_a_run_interrupted_inside_a_suite_task_is_marked(
    tmp_path: Path, command: str, signame: str
) -> None:
    """A handler that raises KeyboardInterrupt raises it inside the suite's
    task, the event loop closes before the task holding the run is resumed, and
    the run stays ``running`` behind a traceback. The signal is taken as a
    Ctrl-C: it cancels the main task, which marks the run once the suite's
    task yields."""
    store, run_id, returncode, stderr = _stop(tmp_path, _IN_A_SUITE_TASK, command, [(signame, 0)])

    _assert_marked_interrupted(store, run_id, returncode, stderr, command)
    assert "Traceback" not in stderr


@pytest.mark.skipif(os.name != "posix", reason="POSIX process signals")
@pytest.mark.parametrize("command", ["submit", "worker"])
@pytest.mark.parametrize(
    "child_code",
    [
        pytest.param(_AT_THE_INDEX_BUILD, id="at-the-index-build"),
        pytest.param(_IN_A_SUITE_TASK, id="in-a-suite-task"),
    ],
)
def test_a_closing_terminals_two_hangups_mark_the_run(
    tmp_path: Path, command: str, child_code: str
) -> None:
    """A closing terminal sends SIGHUP twice, about a millisecond apart (the
    shell forwards one and the kernel hangs up the foreground group). The
    second arrived while the first was marking the run, and ended the marking.
    After the first, a later SIGHUP or SIGTERM is ignored."""
    store, run_id, returncode, stderr = _stop(
        tmp_path, child_code, command, [("SIGHUP", 0.001), ("SIGHUP", 0), ("SIGTERM", 0)]
    )

    _assert_marked_interrupted(store, run_id, returncode, stderr, command)
    assert "Traceback" not in stderr


@pytest.mark.skipif(os.name != "posix", reason="POSIX process signals")
@pytest.mark.parametrize("command", ["submit", "worker"])
@pytest.mark.parametrize(
    "child_code",
    [
        pytest.param(_AT_THE_INDEX_BUILD, id="at-the-index-build"),
        pytest.param(_IN_A_SUITE_TASK, id="in-a-suite-task"),
    ],
)
def test_two_signals_that_arrive_together_mark_the_run(
    tmp_path: Path, command: str, child_code: str
) -> None:
    """A SIGHUP and a SIGTERM that both land before Python has handled either,
    as on a busy machine. Here the process is stopped while they are sent, so
    it gets the two at once when it continues. Setting SIG_IGN from the first
    one's handler made Python print a traceback for the second ("Signal 15
    ignored due to race condition")."""
    store, run_id, returncode, stderr = _stop(
        tmp_path,
        child_code,
        command,
        [("SIGSTOP", 0.05), ("SIGHUP", 0), ("SIGTERM", 0), ("SIGCONT", 0)],
    )

    _assert_marked_interrupted(store, run_id, returncode, stderr, command)
    assert "Traceback" not in stderr


@pytest.mark.skipif(os.name != "posix", reason="POSIX process signals")
@pytest.mark.parametrize("command", ["submit", "worker"])
def test_a_signal_that_another_thread_receives_stops_the_run(tmp_path: Path, command: str) -> None:
    """The main thread, where Python runs the handler, sleeps in an event loop
    that has nothing to do for a minute. Linux hands a stopped process's signals
    to whichever thread runs first, and the test above timed out on that once
    in a while."""
    store, run_id, returncode, stderr = _stop(tmp_path, _IN_AN_IDLE_THREAD, command, [])

    _assert_marked_interrupted(store, run_id, returncode, stderr, command)
    assert "Traceback" not in stderr


@pytest.mark.skipif(os.name != "posix", reason="POSIX process signals")
@pytest.mark.parametrize("command", ["submit", "worker"])
def test_a_second_ctrl_c_that_closes_the_loop_still_marks_the_run(
    tmp_path: Path, command: str
) -> None:
    """The first Ctrl-C asks the main task to stop; the second raises
    KeyboardInterrupt in whatever is running, here a suite's task, and the loop
    closes with the task holding the run never resumed. The command marks what
    it was executing once the loop has stopped (``mark_interrupted``)."""
    store, run_id, returncode, stderr = _stop(
        tmp_path, _IN_A_SUITE_TASK, command, [("SIGINT", 0.2), ("SIGINT", 0)]
    )

    _assert_marked_interrupted(store, run_id, returncode, stderr, command)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process signals")
def test_run_signals_restore_defaults_and_respect_ignored_signals() -> None:
    from rag_crucible.cli import _run_signals

    term = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    hup = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with pytest.raises(KeyboardInterrupt), _run_signals():
            assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
            handler = signal.getsignal(signal.SIGTERM)
            assert callable(handler)
            assert handler is not signal.default_int_handler
            raise KeyboardInterrupt
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, term)
        signal.signal(signal.SIGHUP, hup)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process signals")
def test_a_signal_is_handed_to_the_ctrl_c_handler_once_and_later_ones_are_ignored() -> None:
    from rag_crucible.cli import _run_signals

    seen: list[int] = []
    term = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    hup = signal.signal(signal.SIGHUP, signal.SIG_DFL)
    ctrl_c = signal.signal(signal.SIGINT, lambda signum, frame: seen.append(signum))
    try:
        with _run_signals():
            os.kill(os.getpid(), signal.SIGTERM)
            assert seen == [signal.SIGINT]
            os.kill(os.getpid(), signal.SIGHUP)
            os.kill(os.getpid(), signal.SIGTERM)
            assert seen == [signal.SIGINT]
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_DFL
        assert signal.getsignal(signal.SIGINT) is not signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, term)
        signal.signal(signal.SIGHUP, hup)
        signal.signal(signal.SIGINT, ctrl_c)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process signals")
def test_with_ctrl_c_ignored_a_signal_still_stops_the_command() -> None:
    from rag_crucible.cli import _run_signals

    term = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    ctrl_c = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        with pytest.raises(KeyboardInterrupt), _run_signals():
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(1)  # the handler runs here
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, term)
        signal.signal(signal.SIGINT, ctrl_c)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process signals")
def test_a_signal_on_the_way_out_does_not_skip_the_marking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It lands once Ctrl-C is ignored and before SIGTERM is. Nothing is left to
    stop by then, and raising there left the run ``running``."""
    from rag_crucible import cli

    marked: list[bool] = []
    monkeypatch.setattr(cli, "mark_interrupted", lambda: marked.append(True))
    set_handler = signal.signal

    def just_before_it_is_ignored(sig: signal.Signals, handler: object) -> object:
        if sig == signal.SIGTERM and handler == signal.SIG_IGN:
            signal.raise_signal(signal.SIGTERM)
        return set_handler(sig, handler)  # type: ignore[arg-type]

    term = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    ctrl_c = signal.getsignal(signal.SIGINT)
    try:
        monkeypatch.setattr(signal, "signal", just_before_it_is_ignored)
        with cli._run_signals():
            pass
        assert marked == [True]
        assert signal.getsignal(signal.SIGINT) == ctrl_c
    finally:
        monkeypatch.undo()
        signal.signal(signal.SIGTERM, term)
        signal.signal(signal.SIGINT, ctrl_c)
