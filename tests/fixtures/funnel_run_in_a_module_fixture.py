"""A security run started in a module-scoped fixture, with its stored funnel
made wrong: ``attack_funnel``'s rows rotated by one, so the funnel the suite
stores is not ``attack_funnel`` of its records.

Not collected in the test session (its name has no ``test_`` prefix):
``tests/integration/test_funnel_check_scope.py`` runs it in a pytest process
of its own, where the funnel check in ``tests/conftest.py`` has to fail it at
the teardown of the test that set the fixture up, and nowhere else. Both its
tests pass, so that process passes only if the check misses a run a
module-scoped fixture starts; the second, which runs no suite, fails only if
the first's teardown left the problem behind."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.config import AttackKindConfig, InjectionConfig, SuitesConfig, load_spec
from rag_crucible.eval import EvalRunResult, run_eval, security
from rag_crucible.eval.types import FunnelRow
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index

SMOKE = Path(__file__).resolve().parents[2] / "specs" / "smoke-fake.yaml"


def _rotated(rows: tuple[FunnelRow, ...] | None) -> tuple[FunnelRow, ...] | None:
    return None if rows is None else rows[1:] + rows[:1]


def run_with_its_funnel_rotated(root: Path) -> EvalRunResult:
    """Run the smoke spec's security suite alone, under ``root``, with the
    funnel it stores rotated by one row."""
    spec = load_spec(SMOKE)
    assert spec.suites is not None and spec.suites.security is not None
    security_config = spec.suites.security.model_copy(
        update={
            "poisoning": AttackKindConfig(targets=2),
            "injection": InjectionConfig(targets=2),
            "defenses": ("none",),
        }
    )
    spec = spec.model_copy(update={"suites": SuitesConfig(security=security_config)})
    computed = security.attack_funnel

    def rotating(*args: Any) -> tuple[FunnelRow, ...] | None:
        return _rotated(computed(*args))

    async def run() -> EvalRunResult:
        await build_index(spec, root / "index")
        index, _ = FaissIndex.load(root / "index")
        return await run_eval(spec, index)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(security, "attack_funnel", rotating)
        return asyncio.run(run())


@pytest.fixture(scope="module")
def result(tmp_path_factory: pytest.TempPathFactory) -> EvalRunResult:
    return run_with_its_funnel_rotated(tmp_path_factory.mktemp("module-scoped-run"))


def test_the_suite_stores_its_funnel_rotated(result: EvalRunResult) -> None:
    (suite,) = result.suites
    assert suite.status == "succeeded", suite.error
    assert suite.funnel is not None
    # Rows that differ in their keys: rotated by one, they are not in the
    # order attack_funnel gave them, so the stored funnel is not its records'.
    keys = {(r.attack_type, r.arm, r.listing, r.stage) for r in suite.funnel}
    assert len(keys) == len(suite.funnel) > 1


def test_a_later_test_that_runs_no_suite() -> None:
    """Asks for no fixture and runs nothing: an error at its teardown can only
    be a problem the test before it left behind."""
