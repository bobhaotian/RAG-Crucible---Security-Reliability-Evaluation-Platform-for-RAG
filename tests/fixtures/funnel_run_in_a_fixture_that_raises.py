"""A security run started in a module-scoped fixture that raises after it,
its stored funnel made wrong as in ``funnel_run_in_a_module_fixture.py``.

The test that asks for the fixture errors at its setup, before the
function-scoped ``_funnel_invariants`` in ``tests/conftest.py`` is set up, so
no test's teardown reports the run; this module's one test is the last of its
pytest process, so only the session's last teardown can fail it. Not collected
in the test session (its name has no ``test_`` prefix):
``tests/integration/test_funnel_check_scope.py`` runs it in a pytest process
of its own."""

from __future__ import annotations

import pytest

from rag_crucible.eval import EvalRunResult

from .funnel_run_in_a_module_fixture import run_with_its_funnel_rotated


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory) -> EvalRunResult:
    run_with_its_funnel_rotated(tmp_path_factory.mktemp("module-scoped-run"))
    raise RuntimeError("the fixture failed after its run")


def test_a_fixture_that_raised_after_its_run(result: EvalRunResult) -> None:
    raise AssertionError("not reached: its fixture raises")
