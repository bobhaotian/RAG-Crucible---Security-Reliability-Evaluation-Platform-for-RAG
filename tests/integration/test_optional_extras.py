"""The `serve` and `plots` extras are optional: without them the CLI still
imports and runs, `serve` exits with an install hint, and an eval writes
results.json and summary.md, with summary.md saying the plots were skipped.
`eval` and `submit` print the plots line of the report they name, so a run a
worker with matplotlib drew is not reported as skipped.

The subprocess tests block the extras' modules (``sys.modules[name] = None``
makes every import of them fail) before anything of rag_crucible is
imported, so a module-level import anywhere on the CLI's path fails them.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rag_crucible import __version__
from rag_crucible.cli import app
from rag_crucible.config import RunSpec, load_spec
from rag_crucible.runner import ResultStore
from rag_crucible.runner.worker import execute_run

from ..conftest import before_in_short
from .test_eval_e2e import _eval_spec

SERVE_MODULES = ("fastapi", "uvicorn", "starlette")
PLOTS_MODULES = ("matplotlib",)
NOT_DRAWN = (
    "plots: not drawn, because matplotlib is not installed (pip install 'rag-crucible[plots]')"
)

_BLOCKED_CLI = """\
import sys
for name in sys.argv[1].split(","):
    sys.modules[name] = None
from rag_crucible.cli import app
sys.argv = ["rag-crucible", *sys.argv[2:]]
app()
"""


def _blocked_argv(blocked: tuple[str, ...], *args: str) -> list[str]:
    return [sys.executable, "-c", _BLOCKED_CLI, ",".join(blocked), *args]


def _blocked_env(cwd: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAG_CRUCIBLE_")}
    env["RAG_CRUCIBLE_ARTIFACTS_DIR"] = str(cwd / "artifacts")  # never the user's store
    env["RAG_CRUCIBLE_RESULTS_DIR"] = str(cwd / "results")
    return env


def _cli_without(
    blocked: tuple[str, ...], *args: str, cwd: Path
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _blocked_argv(blocked, *args),
        cwd=cwd,
        env=_blocked_env(cwd),
        capture_output=True,
        text=True,
        timeout=300,
    )


def _line_after(stdout: str, line: str) -> str | None:
    lines = stdout.splitlines()
    at = lines.index(line)
    return lines[at + 1] if at + 1 < len(lines) else None


def _spec_file(spec: RunSpec, tmp_path: Path) -> Path:
    path = tmp_path / f"{spec.name}.yaml"
    path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    return path


def test_version_runs_without_serve_or_plots(tmp_path: Path) -> None:
    done = _cli_without(SERVE_MODULES + PLOTS_MODULES, "version", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == __version__


def test_serve_without_the_serve_extra_exits_2_with_the_install_hint(tmp_path: Path) -> None:
    done = _cli_without(SERVE_MODULES, "serve", "--db", str(tmp_path / "x.db"), cwd=tmp_path)
    assert done.returncode == 2, done.stderr
    assert "pip install 'rag-crucible[serve]'" in done.stderr
    assert "Traceback" not in done.stderr
    assert not (tmp_path / "x.db").exists()  # refused before touching the store


def test_eval_without_the_plots_extra_writes_json_and_summary_and_says_so(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    spec_path = _spec_file(_eval_spec(tiny_corpus, tmp_path, name="no-plots"), tmp_path)
    blocked = SERVE_MODULES + PLOTS_MODULES
    ingest = _cli_without(blocked, "ingest", str(spec_path), cwd=tmp_path)
    assert ingest.returncode == 0, ingest.stderr

    out = tmp_path / "out"
    done = _cli_without(blocked, "eval", str(spec_path), "--out", str(out), cwd=tmp_path)

    assert done.returncode == 0, done.stderr
    assert sorted(p.name for p in out.iterdir()) == ["results.json", "summary.md"]
    assert before_in_short(done.stdout).endswith(f"\n{NOT_DRAWN}\n")
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert (
        "- plots: not drawn, because matplotlib is not installed "
        "(`pip install 'rag-crucible[plots]'`)\n" in summary
    )
    assert "## Retrieval" in summary  # the tables are all still there


def test_eval_without_the_plots_extra_names_an_earlier_plot_as_the_summary_does(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    spec_path = _spec_file(_eval_spec(tiny_corpus, tmp_path, name="stale-plot"), tmp_path)
    blocked = SERVE_MODULES + PLOTS_MODULES
    assert _cli_without(blocked, "ingest", str(spec_path), cwd=tmp_path).returncode == 0
    out = tmp_path / "out"
    out.mkdir()
    (out / "retrieval.png").write_bytes(b"an earlier run's chart")

    done = _cli_without(blocked, "eval", str(spec_path), "--out", str(out), cwd=tmp_path)

    assert done.returncode == 0, done.stderr
    stale = "; retrieval.png in this folder was drawn by an earlier run"
    assert before_in_short(done.stdout).endswith(f"\n{NOT_DRAWN}{stale}\n")
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert (
        "- plots: not drawn, because matplotlib is not installed "
        "(`pip install 'rag-crucible[plots]'`); `retrieval.png` in this folder was drawn "
        "by an earlier run\n" in summary
    )
    assert (out / "retrieval.png").read_bytes() == b"an earlier run's chart"


def test_submit_without_the_plots_extra_says_the_plots_were_not_drawn(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    spec = _eval_spec(tiny_corpus, tmp_path, name="no-plots-submit")
    spec_path = _spec_file(spec, tmp_path)
    blocked = SERVE_MODULES + PLOTS_MODULES
    assert _cli_without(blocked, "ingest", str(spec_path), cwd=tmp_path).returncode == 0

    done = _cli_without(
        blocked, "submit", str(spec_path), "--db", str(tmp_path / "x.db"), cwd=tmp_path
    )

    assert done.returncode == 0, done.stderr
    (run_id,) = (row.id for row in ResultStore(tmp_path / "x.db").list_runs())
    report = tmp_path / "results" / spec.name / run_id
    assert sorted(p.name for p in report.iterdir()) == ["results.json", "summary.md"]
    assert _line_after(done.stdout, f"report: {report}") == NOT_DRAWN
    assert before_in_short(done.stdout).endswith("\nsucceeded\n")


def test_submit_reports_the_plots_its_report_has_not_its_own_process(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`submit` without matplotlib attaches to a run that a worker with it (this
    test's process) executes. That worker draws the plots, so `submit` must not
    say they were skipped."""
    pytest.importorskip("matplotlib")
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))
    spec = _eval_spec(tiny_corpus, tmp_path, name="drawn-elsewhere")
    spec_path = _spec_file(spec, tmp_path)
    assert CliRunner().invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    db = tmp_path / "x.db"
    store = ResultStore(db)
    run_id = store.submit_run(load_spec(spec_path))
    claimed = store.claim_run(run_id, "worker-with-matplotlib")
    assert claimed is not None

    stderr = (tmp_path / "submit.err").open("w", encoding="utf-8")
    attached = subprocess.Popen(
        _blocked_argv(SERVE_MODULES + PLOTS_MODULES, "submit", str(spec_path), "--db", str(db)),
        cwd=tmp_path,
        env=_blocked_env(tmp_path),
        stdout=subprocess.PIPE,
        stderr=stderr,
        text=True,
    )
    try:
        assert attached.stdout is not None
        before = []
        while line := attached.stdout.readline():  # wait until it is waiting on the run
            before.append(line)
            if line.startswith("running evaluation"):
                break
        assert before[0] == "attaching to existing running run\n", before
        asyncio.run(execute_run(store, claimed))  # matplotlib is here: the plots are drawn
        rest, _ = attached.communicate(timeout=300)
    finally:
        if attached.poll() is None:
            attached.kill()
        stderr.close()

    assert attached.returncode == 0, (tmp_path / "submit.err").read_text(encoding="utf-8")
    report = tmp_path / "results" / spec.name / run_id
    assert (report / "retrieval.png").is_file()
    assert "- plots:" not in (report / "summary.md").read_text(encoding="utf-8")
    # The report records the policy the worker wrote it under, minimal.
    assert before_in_short(rest) == (
        f"report: {report}\n"
        "text: the report leaves out answers, questions and claims (retain: minimal); the "
        f"result store at {db} keeps them in full, for the dashboard\n"
        "succeeded\n"
    )


def test_an_unrelated_import_error_in_serve_is_not_blamed_on_the_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "rag_crucible.api.main", None)

    result = CliRunner().invoke(app, ["serve", "--db", str(tmp_path / "x.db")])

    assert isinstance(result.exception, ImportError)
    assert "rag-crucible[serve]" not in result.output


def test_a_spec_needing_a_missing_extra_names_the_pip_command(tmp_path: Path) -> None:
    # What a user set up by `pip install` and `rag-crucible init` meets on demo.yaml.
    demo = Path(__file__).resolve().parents[2] / "specs" / "demo.yaml"
    done = _cli_without(("sentence_transformers",), "ingest", str(demo), cwd=tmp_path)

    assert done.returncode == 1, done.stderr
    assert "pip install 'rag-crucible[local]'" in done.stderr
    assert "Traceback" not in done.stderr
