"""The funnel check in ``tests/conftest.py`` holds a security run that a
module-scoped fixture starts, as it holds one a test function starts.

pytest sets up a fixture of a wider scope before any function-scoped one, so
a check installed by a function-scoped fixture never wrapped the ``run_eval``
calls of the module-scoped fixtures (``test_defense_comparison``'s,
``test_target_equivalence``'s, ``test_demo_spec``'s and ``test_stage_trace``'s
among them): their stored funnels were never recomputed.
``tests/fixtures/funnel_run_in_a_module_fixture.py`` runs such a suite with
its stored funnel made wrong, in a pytest process of its own; the check has to
fail it, at the teardown of the test that set the fixture up."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
INNER = "tests/fixtures/funnel_run_in_a_module_fixture.py"


def test_a_run_in_a_module_scoped_fixture_is_held_to_its_stored_funnel() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", INNER],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )
    output = result.stdout + result.stderr

    assert result.returncode == 1, output
    assert "1 passed, 1 error" in result.stdout, output
    assert "ERROR at teardown of test_the_suite_stores_its_funnel_rotated" in result.stdout
    assert "the stored funnel is not attack_funnel of the stored records" in result.stdout
    # Named with the test whose setup ran it.
    assert f"{INNER}::test_the_suite_stores_its_funnel_rotated (setup)" in result.stdout
    assert (
        "funnel invariants and stored funnels checked on 1 security suites "
        "run_eval returned; 0 held"
    ) in result.stdout
