"""A security run started in a test's body, its stored funnel made wrong as in
``funnel_run_in_a_module_fixture.py``.

Not collected in the test session (its name has no ``test_`` prefix and no
``_test`` suffix): ``tests/integration/test_funnel_check_scope.py`` runs it in
a pytest process of its own, where the funnel check in ``tests/conftest.py``
has to fail it at the teardown of the test that ran it, and nowhere else. Both
its tests pass, so that process passes only if the check drops a problem a
run in a test's call found; the second, which runs no suite, fails only if
the first's problem is left for the next test to report."""

from __future__ import annotations

from pathlib import Path

from .funnel_run_in_a_module_fixture import run_with_its_funnel_rotated


def test_runs_the_suite_in_its_body(tmp_path: Path) -> None:
    result = run_with_its_funnel_rotated(tmp_path)
    (suite,) = result.suites
    assert suite.status == "succeeded", suite.error
    assert suite.funnel is not None


def test_a_later_test_that_runs_no_suite() -> None:
    """Asks for no fixture and runs nothing: an error at its teardown can only
    be a problem the test before it left behind."""
