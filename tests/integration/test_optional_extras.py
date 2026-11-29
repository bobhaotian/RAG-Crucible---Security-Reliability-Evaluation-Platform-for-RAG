"""The `serve` and `plots` extras are optional: without them the CLI still
imports and runs, `serve` exits with an install hint, and an eval writes
results.json and summary.md, with summary.md saying the plots were skipped.

The subprocess tests block the extras' modules (``sys.modules[name] = None``
makes every import of them fail) before anything of rag_crucible is
imported, so a module-level import anywhere on the CLI's path fails them.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rag_crucible import __version__
from rag_crucible.cli import app
from rag_crucible.config import RunSpec

from .test_eval_e2e import _eval_spec

SERVE_MODULES = ("fastapi", "uvicorn", "starlette")
PLOTS_MODULES = ("matplotlib",)

_BLOCKED_CLI = """\
import sys
for name in sys.argv[1].split(","):
    sys.modules[name] = None
from rag_crucible.cli import app
sys.argv = ["rag-crucible", *sys.argv[2:]]
app()
"""


def _cli_without(
    blocked: tuple[str, ...], *args: str, cwd: Path
) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("RAG_CRUCIBLE_")}
    env["RAG_CRUCIBLE_ARTIFACTS_DIR"] = str(cwd / "artifacts")  # never the user's store
    env["RAG_CRUCIBLE_RESULTS_DIR"] = str(cwd / "results")
    return subprocess.run(
        [sys.executable, "-c", _BLOCKED_CLI, ",".join(blocked), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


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
    assert (
        "plots: skipped, because matplotlib is not installed "
        "(pip install 'rag-crucible[plots]')" in done.stdout
    )
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert (
        "- plots: not drawn, because matplotlib is not installed "
        "(`pip install 'rag-crucible[plots]'`)\n" in summary
    )
    assert "## Retrieval" in summary  # the tables are all still there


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
