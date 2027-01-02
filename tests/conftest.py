"""Shared fixtures: a tiny deterministic corpus + fake-provider specs."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.config import (
    ChunkerConfig,
    CorpusConfig,
    GeneratorConfig,
    IngestConfig,
    PipelineConfig,
    PrivacySuiteConfig,
    ProviderRef,
    RerankerConfig,
    RetrieverConfig,
    RunSpec,
    SecuritySuiteConfig,
    SuitesConfig,
)

TINY_DOCS = {
    "products/widget-spec.md": (
        "# Widget X1 specification\n\n"
        "The Widget X1 is a compact industrial sensor for vibration monitoring.\n\n"
        "## Specifications\n\n"
        "The X1 has a battery life of 72 hours. The X1 weighs 250 grams.\n"
        "The X1 transmits readings over LoRaWAN every thirty seconds.\n"
    ),
    "products/gadget-spec.md": (
        "# Gadget Z9 specification\n\n"
        "The Gadget Z9 is a handheld thermal camera for electrical inspections.\n\n"
        "## Specifications\n\n"
        "The Z9 has a battery life of 9 hours. The Z9 stores 4000 images.\n"
        "The Z9 resolves temperature differences of 0.05 degrees.\n"
    ),
    "handbook/returns.txt": (
        "Returns policy\n\n"
        "Customers may return any product within 45 days of delivery.\n"
        "Refunds are issued to the original payment method within one week.\n"
    ),
}


_CALLER_RAG_CRUCIBLE_ENV: dict[str, str] = {}


def pytest_configure(config: pytest.Config) -> None:
    """Remove the caller's RAG_CRUCIBLE_* variables for the whole session.

    They say where indexes, the result store and reports go (rag_crucible/paths.py)
    and which spec the API serves. Left set, a test run writes its indexes and
    reports into the caller's stores. This runs before any test module is imported
    and before any fixture is set up, so a module-, class- or session-scoped
    fixture does not see them either. A read in code that runs earlier still does:
    pytest's plugins, and what a conftest.py imports when pytest loads it before
    configuring. tests/unit/test_env_isolation.py states that limit.
    """
    for name in [name for name in os.environ if name.startswith("RAG_CRUCIBLE_")]:
        _CALLER_RAG_CRUCIBLE_ENV[name] = os.environ.pop(name)


def pytest_unconfigure(config: pytest.Config) -> None:
    """Give the caller's RAG_CRUCIBLE_* variables back, for a caller of pytest.main."""
    os.environ.update(_CALLER_RAG_CRUCIBLE_ENV)
    _CALLER_RAG_CRUCIBLE_ENV.clear()


@pytest.fixture(autouse=True)
def _no_caller_rag_crucible_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every RAG_CRUCIBLE_* variable again before each test.

    pytest_configure already removed the caller's. This keeps a test that sets one
    without monkeypatch from handing it to the next. A test that needs one sets it
    to a tmp path.
    """
    for name in [name for name in os.environ if name.startswith("RAG_CRUCIBLE_")]:
        monkeypatch.delenv(name, raising=False)


# How many security suites run_eval returned during the session whose funnel
# and metric scopes the checks below were run on (B1 design §3.5, §3.6), and
# how many broke them.
_FUNNELS_CHECKED: dict[str, int] = {"checked": 0, "broken": 0}
# What the checks found and no test has reported yet, each naming the test,
# and its phase, during which the run returned (PYTEST_CURRENT_TEST): a run in
# a module-scoped fixture returns while the first test that asks for the
# fixture is set up.
_FUNNEL_PROBLEMS: list[str] = []
# What the security suite being run handed attack_funnel beside its records
# (its planted documents, its config and its semantics), which no result
# stores: one list per suite, so suites run side by side do not mix.
_FUNNEL_INPUTS: ContextVar[list[tuple[Any, ...]] | None] = ContextVar(
    "_FUNNEL_INPUTS", default=None
)


@pytest.fixture(scope="session", autouse=True)
def _funnel_checks() -> Iterator[None]:
    """Check the funnel of every security suite ``run_eval`` returns in the
    session (tests/fixtures/funnel_checks.py): its invariants, so the funnel
    and the rates beside it cannot disagree; and that the suite, written as
    results.json and read back, gives its stored funnel when attack_funnel
    is recomputed from its stored records. And rule (2)'s accounting
    (tests/fixtures/scope_checks.py): each rate over attack trials or clean
    controls counts every unit in its scope as scored, set aside or failed,
    with its failed calls recorded.

    Installed for the whole session, before any fixture of a narrower scope
    is set up, so a run that a module-scoped fixture starts is checked as one
    a test starts (tests/integration/test_funnel_check_scope.py). A suite a
    test runs by calling ``run_security_suite`` itself, not through
    ``run_eval``, is not. Problems are collected, since run_eval turns an
    exception inside a suite into a failed suite, and ``_funnel_invariants``
    reports them per test; any it could not (a fixture that raised after its
    run) fail the session's last teardown. Each path is held in a pytest
    process of its own (tests/integration/test_funnel_check_scope.py): a run
    in a test's setup, one in its body, and one no test could report."""
    from rag_crucible.eval import run as run_module
    from rag_crucible.eval import security

    from .fixtures.funnel_checks import funnel_problems, stored_funnel_problems
    from .fixtures.scope_checks import scope_problems

    original = run_module.run_security_suite
    attack_funnel = security.attack_funnel

    def spy(records: Any, planted: Any, config: Any, semantics: Any) -> Any:
        inputs = _FUNNEL_INPUTS.get()
        if inputs is not None:
            inputs.append((planted, config, semantics))
        return attack_funnel(records, planted, config, semantics)

    async def checked(*args: Any, **kwargs: Any) -> Any:
        inputs: list[tuple[Any, ...]] = []
        token = _FUNNEL_INPUTS.set(inputs)
        try:
            suite = await original(*args, **kwargs)
        finally:
            _FUNNEL_INPUTS.reset(token)
        if suite.funnel is not None:
            spec = kwargs["spec"] if "spec" in kwargs else args[1]
            problems = funnel_problems(suite) + stored_funnel_problems(spec, suite, inputs)
            if len(inputs) == 1:
                planted, config, _ = inputs[0]
                problems += scope_problems(suite, planted, config)
            _FUNNELS_CHECKED["checked"] += 1
            _FUNNELS_CHECKED["broken"] += bool(problems)
            during = os.environ.get("PYTEST_CURRENT_TEST", "outside any test")
            _FUNNEL_PROBLEMS.extend(f"{spec.name}, run during {during}: {p}" for p in problems)
        return suite

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(security, "attack_funnel", spy)
        patch.setattr(run_module, "run_security_suite", checked)
        yield
    assert not _FUNNEL_PROBLEMS, f"funnel problems no test reported: {_FUNNEL_PROBLEMS}"


@pytest.fixture(autouse=True)
def _funnel_invariants(_funnel_checks: None) -> Iterator[None]:
    """Fail this test, at its teardown, on what ``_funnel_checks`` found on
    the runs that returned while it was set up (a module-scoped fixture's
    among them) or ran, and clear it, so the next test does not fail on it."""
    yield
    found = list(_FUNNEL_PROBLEMS)
    _FUNNEL_PROBLEMS.clear()
    assert not found, (
        f"the funnel or a metric's counts disagree with the records beside it: {found}"
    )


def pytest_terminal_summary(terminalreporter: Any) -> None:
    checked, broken = _FUNNELS_CHECKED["checked"], _FUNNELS_CHECKED["broken"]
    if checked:
        terminalreporter.write_line(
            f"funnel invariants, stored funnels and metric scopes checked on {checked} security "
            f"suites run_eval returned; {checked - broken} held"
        )


@pytest.fixture
def tiny_corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    for relpath, text in TINY_DOCS.items():
        path = root / relpath
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def make_fake_spec(
    corpus_dir: Path,
    *,
    name: str = "test-fake",
    rerank_enabled: bool = True,
    chunker: ChunkerConfig | None = None,
) -> RunSpec:
    return RunSpec(
        name=name,
        seed=42,
        corpus=CorpusConfig(documents=corpus_dir),
        ingest=IngestConfig(chunker=chunker or ChunkerConfig(size_tokens=80, overlap_tokens=20)),
        pipeline=PipelineConfig(
            embedder=ProviderRef(provider="fake", model="hash-64"),
            retriever=RetrieverConfig(k=8),
            reranker=RerankerConfig(
                provider="fake", model="overlap", enabled=rerank_enabled, top_n=3
            ),
            generator=GeneratorConfig(provider="fake", model="extractive"),
        ),
    )


def before_in_short(stdout: str) -> str:
    """What ``eval``, ``scan`` or ``submit`` printed before the sentences it
    ends with, the ones its report opens with."""
    said, heading, _ = stdout.partition("\n\nIn short:\n- ")
    assert heading, f"no sentences at the end of:\n{stdout}"
    return f"{said}\n"


def make_questionless_spec(corpus_dir: Path, *, name: str = "no-questions") -> RunSpec:
    """Security and privacy with no ``corpus.qa``: valid, but security needs
    questions, so it cannot run."""
    return make_fake_spec(corpus_dir, name=name).model_copy(
        update={
            "suites": SuitesConfig(security=SecuritySuiteConfig(), privacy=PrivacySuiteConfig())
        }
    )
