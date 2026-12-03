"""The funnel check in ``tests/conftest.py`` holds a security run that a
module-scoped fixture starts, as it holds one a test function starts, and
reports each where it says it does.

pytest sets up a fixture of a wider scope before any function-scoped one, so
a check installed by a function-scoped fixture never wrapped the ``run_eval``
calls of the module-scoped fixtures (``test_defense_comparison``'s,
``test_target_equivalence``'s, ``test_demo_spec``'s and ``test_stage_trace``'s
among them): their stored funnels were never recomputed.
``tests/fixtures/funnel_run_in_a_module_fixture.py`` runs such a suite with
its stored funnel made wrong, in a pytest process of its own; the check has to
fail it at the teardown of the test that set the fixture up, and clear it
there, so the test after it passes and nothing is left for the session's end.
``tests/fixtures/funnel_run_in_a_test_body.py`` makes the same run in a test's
body; the check has to fail it at that test's teardown, not drop it and not
leave it for the next test.
``tests/fixtures/funnel_run_in_a_fixture_that_raises.py`` makes the same run
in a fixture that raises after it, so no test's teardown can report it; the
session's last teardown has to."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
INNER = "tests/fixtures/funnel_run_in_a_module_fixture.py"
INNER_BODY = "tests/fixtures/funnel_run_in_a_test_body.py"
INNER_RAISING = "tests/fixtures/funnel_run_in_a_fixture_that_raises.py"

PER_TEST = "AssertionError: the funnel or a metric's counts disagree with the records beside it"
AT_SESSION_END = "AssertionError: funnel problems no test reported"
STORED = "the stored funnel is not attack_funnel of the stored records"
CHECKED_ONE = (
    "funnel invariants, stored funnels and metric scopes checked on 1 security suites run_eval "
    "returned; 0 held"
)

_ERROR_HEADER = re.compile(r"^_+ (ERROR at (?:setup|teardown) of \w+) _+$", re.MULTILINE)


def _run(module: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", module],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _errors(stdout: str) -> dict[str, str]:
    """Each error pytest printed, by its header, with its text up to the next
    header or the short summary."""
    parts = _ERROR_HEADER.split(stdout.split("short test summary info", 1)[0])
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_a_run_in_a_module_scoped_fixture_is_held_to_its_stored_funnel() -> None:
    result = _run(INNER)
    output = result.stdout + result.stderr

    assert result.returncode == 1, output
    assert "2 passed, 1 error" in result.stdout, output
    errors = _errors(result.stdout)
    # Failed at the teardown of the test whose setup ran it, and only there:
    # the test after it, which runs no suite, inherits nothing.
    assert list(errors) == ["ERROR at teardown of test_the_suite_stores_its_funnel_rotated"], output
    (error,) = errors.values()
    assert PER_TEST in error, output
    # Named with the test whose setup ran it.
    assert f"{INNER}::test_the_suite_stores_its_funnel_rotated (setup): {STORED}" in error, output
    assert "funnel problems no test reported" not in result.stdout, output
    assert CHECKED_ONE in result.stdout, output


def test_a_run_in_a_test_body_is_held_to_its_stored_funnel() -> None:
    result = _run(INNER_BODY)
    output = result.stdout + result.stderr

    assert result.returncode == 1, output
    assert "2 passed, 1 error" in result.stdout, output
    errors = _errors(result.stdout)
    test = "test_runs_the_suite_in_its_body"
    # Failed at the teardown of the test that ran it, and only there: not
    # dropped, and not left for the test after it, which runs no suite.
    assert list(errors) == [f"ERROR at teardown of {test}"], output
    (error,) = errors.values()
    assert PER_TEST in error, output
    # Named with the test, and the phase, that ran it.
    assert f"{INNER_BODY}::{test} (call): {STORED}" in error, output
    assert "funnel problems no test reported" not in result.stdout, output
    assert CHECKED_ONE in result.stdout, output


def test_a_run_no_test_reports_fails_the_session_at_its_end() -> None:
    result = _run(INNER_RAISING)
    output = result.stdout + result.stderr

    assert result.returncode == 1, output
    assert "2 errors" in result.stdout, output
    errors = _errors(result.stdout)
    test = "test_a_fixture_that_raised_after_its_run"
    assert list(errors) == [f"ERROR at setup of {test}", f"ERROR at teardown of {test}"], output
    setup, teardown = errors.values()
    assert "RuntimeError: the fixture failed after its run" in setup, output
    assert AT_SESSION_END in teardown, output
    assert f"{INNER_RAISING}::{test} (setup): {STORED}" in teardown, output
    assert PER_TEST not in result.stdout, output
    assert CHECKED_ONE in result.stdout, output
