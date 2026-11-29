"""No test sees the caller's RAG_CRUCIBLE_* variables (the autouse fixture in
tests/conftest.py removes them).

They say where indexes, the result store and reports go, and which spec the API
serves. A developer who exported them for real runs used to get test indexes and
reports written into those stores, and four CLI tests failed because their output
went there instead of under the test's tmp directory.

The limit: the fixture runs per test, so code that reads a variable at import or
collection time still sees the caller's value. Nothing in rag_crucible does today.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from rag_crucible.paths import artifacts_dir, default_db_path, results_dir

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_no_rag_crucible_variable_reaches_a_test() -> None:
    assert [name for name in os.environ if name.startswith("RAG_CRUCIBLE_")] == []
    assert artifacts_dir() == Path("artifacts")
    assert default_db_path() == Path("artifacts") / "crucible.db"
    assert results_dir() == Path("results")


def test_variables_exported_to_pytest_do_not_reach_a_test(tmp_path: Path) -> None:
    exported = {
        "RAG_CRUCIBLE_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
        "RAG_CRUCIBLE_DB": str(tmp_path / "crucible.db"),
        "RAG_CRUCIBLE_RESULTS_DIR": str(tmp_path / "results"),
        "RAG_CRUCIBLE_SERVE_SPEC": str(tmp_path / "serve.yaml"),
    }
    inner = f"{Path(__file__).relative_to(REPO_ROOT)}::test_no_rag_crucible_variable_reaches_a_test"

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", inner],
        cwd=REPO_ROOT,
        env={**os.environ, **exported},
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
