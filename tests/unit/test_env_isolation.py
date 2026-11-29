"""No test, no fixture of any scope and no test module's import sees the caller's
RAG_CRUCIBLE_* variables.

They say where indexes, the result store and reports go, and which spec the API
serves. A developer who exported them for real runs used to get test indexes and
reports written into those stores, and four CLI tests failed because their output
went there instead of under the test's tmp directory.

tests/conftest.py removes them in pytest_configure, before any test module is
imported or any fixture is set up, and puts them back in pytest_unconfigure. Its
autouse fixture removes them again before each test, so a test that sets one
without monkeypatch does not hand it to the next.

The limit: code that runs before pytest_configure still sees the caller's value.
That is pytest's plugins and what a conftest.py imports when pytest loads it
before configuring (tests/conftest.py imports rag_crucible.config). Nothing in
rag_crucible reads a variable at import today: paths.py and the API read them
when called.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rag_crucible.paths import artifacts_dir, default_db_path, results_dir

REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULTS = ([], Path("artifacts"), Path("artifacts") / "crucible.db", Path("results"))


def _seen() -> tuple[list[str], Path, Path, Path]:
    names = sorted(name for name in os.environ if name.startswith("RAG_CRUCIBLE_"))
    return names, artifacts_dir(), default_db_path(), results_dir()


SEEN_AT_IMPORT = _seen()


# pytest sets up higher-scoped fixtures before the function-scoped autouse one.
@pytest.fixture(scope="session")
def seen_by_a_session_fixture() -> tuple[list[str], Path, Path, Path]:
    return _seen()


@pytest.fixture(scope="module")
def seen_by_a_module_fixture() -> tuple[list[str], Path, Path, Path]:
    return _seen()


def test_no_rag_crucible_variable_reaches_a_test(
    seen_by_a_session_fixture: tuple[list[str], Path, Path, Path],
    seen_by_a_module_fixture: tuple[list[str], Path, Path, Path],
) -> None:
    assert SEEN_AT_IMPORT == DEFAULTS
    assert seen_by_a_session_fixture == DEFAULTS
    assert seen_by_a_module_fixture == DEFAULTS
    assert _seen() == DEFAULTS


# Runs pytest in-process, so the variables can be read once pytest returns.
_RUN_PYTEST_THEN_PRINT_ENV = """
import json, os, sys
import pytest
code = pytest.main(sys.argv[1:])
print(json.dumps({k: v for k, v in os.environ.items() if k.startswith("RAG_CRUCIBLE_")}))
sys.exit(code)
"""


def test_variables_exported_to_pytest_do_not_reach_a_test(tmp_path: Path) -> None:
    exported = {
        "RAG_CRUCIBLE_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        "RAG_CRUCIBLE_DB": str(tmp_path / "crucible.db"),
        "RAG_CRUCIBLE_RESULTS_DIR": str(tmp_path / "results"),
        "RAG_CRUCIBLE_SERVE_SPEC": str(tmp_path / "serve.yaml"),
    }
    inner = f"{Path(__file__).relative_to(REPO_ROOT)}::test_no_rag_crucible_variable_reaches_a_test"

    result = subprocess.run(
        [sys.executable, "-c", _RUN_PYTEST_THEN_PRINT_ENV, "-q", "-p", "no:cacheprovider", inner],
        cwd=REPO_ROOT,
        env={**os.environ, **exported},
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
    # pytest_unconfigure gave the caller's values back.
    assert json.loads(result.stdout.splitlines()[-1]) == exported
