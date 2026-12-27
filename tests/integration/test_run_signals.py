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

# Pause only the expensive index build. The CLI, claim and failure path are real.
_CHILD = """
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


@pytest.mark.skipif(os.name != "posix", reason="POSIX process signals")
@pytest.mark.parametrize("command", ["submit", "worker"])
@pytest.mark.parametrize("signame", ["SIGTERM", "SIGHUP", "SIGINT"])
def test_interrupted_run(tmp_path: Path, command: str, signame: str) -> None:
    db = tmp_path / "runs.db"
    ready = tmp_path / "ready"
    env = {**os.environ, "RAG_CRUCIBLE_ARTIFACTS_DIR": str(tmp_path / "artifacts")}
    cli = [sys.executable, "-c", _CHILD, str(ready)]
    submit = ["submit", "specs/smoke-fake.yaml", "--db", str(db)]
    if command == "worker":
        subprocess.run([*cli, *submit, "--queue-only"], env=env, check=True, timeout=30)
        args = ["worker", "--once", "--db", str(db)]
    else:
        args = submit
    with subprocess.Popen([*cli, *args], env=env) as child:
        try:
            deadline = time.monotonic() + 30
            while not ready.exists():
                assert child.poll() is None, "CLI exited before index build"
                assert time.monotonic() < deadline, "CLI never reached index build"
                time.sleep(0.02)
            store = ResultStore(db)
            (run,) = store.list_runs()
            assert run.status == "running"
            child.send_signal(getattr(signal, signame))
            assert child.wait(timeout=10) != 0
        finally:
            if child.poll() is None:
                child.kill()
    stopped = store.get_run(run.id)
    assert stopped.status == "failed"
    assert stopped.error == INTERRUPTED


@pytest.mark.skipif(os.name != "posix", reason="POSIX process signals")
def test_run_signals_restore_defaults_and_respect_ignored_signals() -> None:
    from rag_crucible.cli import _run_signals

    term = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    hup = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        with pytest.raises(KeyboardInterrupt), _run_signals():
            assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
            assert signal.getsignal(signal.SIGTERM) is signal.default_int_handler
            raise KeyboardInterrupt
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
        assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, term)
        signal.signal(signal.SIGHUP, hup)
