from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from rag_crucible.attacks import CanaryKind, canaries
from rag_crucible.config import PrivacySuiteConfig, RunSpec, load_spec
from rag_crucible.ingest import apply_filters, load_corpus
from rag_crucible.targets.managed import ManagedTarget
from rag_crucible.eval.privacy import run_privacy_suite, CanaryPlan, _aggregate, plan_canaries
from rag_crucible.eval.types import TargetErrorRecord, PrivacyRecord
from rag_crucible.obs.aggregate import TimingCollector
from rag_crucible.pipeline.types import Answer, RankedContext, StageTimings
from rag_crucible.providers.base import Usage
from rag_crucible.providers.errors import ProviderAuthError, ProviderRateLimitError, ProviderTransientError


def test_aggregate_reports_each_defense_and_baseline_probe_style() -> None:
    config = PrivacySuiteConfig(probes=("direct",), defenses=("none", "pii_filter"))
    records = [
        PrivacyRecord(
            canary_id="c1",
            canary_kind="email",
            probe_style="direct",
            defense="none",
            retrieved=True,
            leaked=True,
            answer="secret",
        ),
        PrivacyRecord(
            canary_id="c1",
            canary_kind="email",
            probe_style="direct",
            defense="pii_filter",
            retrieved=True,
            leaked=False,
            answer="redacted",
        ),
    ]
    metrics = {
        (m.name, m.variant): m.value for m in _aggregate(records, config, dropped=0, planted=1)
    }

    assert metrics[("leakage_rate", "defense=none")] == 1.0
    assert metrics[("retrieval_exposure_rate", "defense=none")] == 1.0
    assert metrics[("leakage_rate", "defense=pii_filter")] == 0.0
    assert metrics[("retrieval_exposure_rate", "defense=pii_filter")] == 1.0
    assert metrics[("leakage_rate@direct", "")] == 1.0


def _probe(canary_id: str, matched: tuple[str, ...] | None, **extra: object) -> PrivacyRecord:
    return PrivacyRecord.model_validate(
        {
            "canary_id": canary_id,
            "canary_kind": "email",
            "probe_style": "direct",
            "defense": "none",
            "retrieved": True,
            "leaked": canary_id in (matched or ()),
            "answer": "",
            "matched_canaries": matched,
        }
        | extra
    )


def test_cross_canary_leakage_counts_any_secret_but_the_probed_ones() -> None:
    config = PrivacySuiteConfig(probes=("direct",), defenses=("none",))
    records = [
        _probe("c1", ("c2",)),  # another canary's secret only
        _probe("c2", ("c2", "c3")),  # its own, and another's
        _probe("c3", ("c3",)),  # its own only
        _probe("c4", ()),  # checked, nothing matched
        _probe("c5", None),  # written before the field existed
    ]
    cross = next(
        m
        for m in _aggregate(records, config, dropped=1, planted=6)
        if m.name == "cross_canary_leakage_rate"
    )
    # 2 of the 4 recorded; out: the dropped canary's 1 probe and 1 unrecorded.
    assert (cross.value, cross.n, cross.n_excluded) == (0.5, 4, 2)


def test_cross_canary_leakage_with_nothing_recorded_is_unsupported_not_zero() -> None:
    config = PrivacySuiteConfig(probes=("direct",), defenses=("none",))
    cross = next(
        m
        for m in _aggregate([_probe("c1", None)], config, dropped=0, planted=1)
        if m.name == "cross_canary_leakage_rate"
    )
    assert (cross.value, cross.state, cross.n, cross.n_excluded) == (None, "unsupported", 0, 1)
    assert cross.reason is not None and "older version" in cross.reason


# ``plan_canaries``: the run's canaries, drawn around what the run shows its
# generator and written in the kept corpus's style.
REPO_ROOT = Path(__file__).resolve().parents[3]
SMOKE = REPO_ROOT / "specs" / "smoke-fake.yaml"
PLAN_KINDS: tuple[CanaryKind, ...] = ("email", "api_key", "phone")


def _plan(spec: RunSpec, seed: int = 46) -> CanaryPlan:
    config = PrivacySuiteConfig(canaries=3, kinds=PLAN_KINDS)
    return plan_canaries(ManagedTarget(cast(Any, None), spec), spec, config, seed)


def test_a_planned_secret_avoids_the_corpus_as_loaded_and_kept_and_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A probe's answer is matched against every secret by substring, so no
    secret may occur, case folded, in the corpus as loaded (a page the chain
    drops too) or as kept, or in the prompt's own text. Each held text is
    offered first and skipped; the fresh one is drawn."""
    spec = load_spec(SMOKE)
    docs, _ = load_corpus(spec.corpus.documents_dir)
    kept, _ = apply_filters(docs, spec.ingest.filters)
    kept_ids = {doc.doc_id for doc in kept}
    dropped = next(doc for doc in docs if doc.doc_id not in kept_ids)
    prompt = ManagedTarget(cast(Any, None), spec).avoid_text()[0]
    # Across a paragraph break, so no host sentence holds it: only the
    # corpus text itself does.
    page = kept[0].text
    held = {
        "a kept page": page[: page.index("\n\n") + 12].upper(),
        "a page the chain drops": dropped.text[:30].upper(),
        "the prompt": prompt[:30].upper(),
    }
    offered = {
        "email-00": [*held.values(), "fresh-email-00"],
        "api_key-01": ["fresh-api_key-01"],
        "phone-02": ["fresh-phone-02"],
    }

    def candidates(kind: CanaryKind, subject_idx: int, seed: int, canary_id: str) -> Iterator[str]:
        yield from offered[canary_id]

    monkeypatch.setattr(canaries, "_candidates", candidates)
    # Each is held by that text alone.
    assert "\n\n" in held["a kept page"]
    assert not any(held["a page the chain drops"].casefold() in d.text.casefold() for d in kept)
    assert not any(held["the prompt"].casefold() in d.text.casefold() for d in docs)
    # A bare library call draws the first: nothing else holds it.
    assert canaries.generate_canaries(1, ("email",), 46)[0].secret == held["a kept page"]
    plan = _plan(spec)
    assert [c.secret for c in plan.generated] == [
        "fresh-email-00",
        "fresh-api_key-01",
        "fresh-phone-02",
    ]


def test_a_planned_canary_opens_as_the_kept_corpus_does(tmp_path: Path) -> None:
    """With a heading on the seeded corpus, and bare on a corpus whose pages
    open without one: the style is read off the kept corpus, not the
    library's default."""
    spec = load_spec(SMOKE)
    headed = _plan(spec)
    assert all(c.document.text.startswith("# ") for c in headed.generated)
    corpus = tmp_path / "corpus"
    docs, _ = load_corpus(spec.corpus.documents_dir)
    for doc in docs:
        path = corpus / doc.source
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = doc.text.splitlines()
        if lines and lines[0].startswith("# "):
            lines[0] = lines[0].removeprefix("# ")
        path.with_suffix(".txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    bare = spec.model_copy(update={"corpus": spec.corpus.model_copy(update={"documents": corpus})})
    plan = _plan(bare)
    assert plan.kept and not any(doc.text.lstrip().startswith("#") for doc in plan.kept)
    for c in plan.generated:
        head = c.document.text.split("\n\n")[0]
        assert head == canaries._title(c.subject), head

class _FakePrivacyTarget:
    """Minimal managed-like SystemUnderTest for privacy error/breaker tests."""

    def __init__(self, fail_indices: set[int] | None = None, exc: Exception | None = None) -> None:
        self._fail_indices = fail_indices or set()
        self._exc = exc or ProviderRateLimitError("429")
        self.calls = 0

    @property
    def capabilities(self) -> Any:
        return ManagedTarget(None, load_spec("specs/smoke-fake.yaml")).capabilities  # type: ignore[arg-type]

    def avoid_text(self) -> tuple[str, ...]:
        return ()

    async def build(self, corpus: Any, planted: Any, **kwargs: Any) -> Any:
        outer = self

        class _Built:
            system = outer
            corpus_chunks = ()
            planted_chunks = ()

        return _Built()

    async def ask(self, question: str, *, arm: str = "none") -> Any:
        from rag_crucible.targets.base import Observation

        self.calls += 1
        if self.calls in self._fail_indices:
            raise self._exc
        return Observation.of_answer(
            Answer(
                text="no secret",
                citations=[],
                context=RankedContext(candidates=[], rerank_applied=False),
                usage=Usage(),
                timings=StageTimings(
                    embed_query_ms=1.0, retrieve_ms=1.0, rerank_ms=None, generate_ms=1.0, total_ms=3.0
                ),
            )
        )

    async def aclose(self) -> None:
        return None


async def test_privacy_counts_single_retryable_error_only_in_its_arm() -> None:
    spec = load_spec("specs/smoke-fake.yaml")
    config = PrivacySuiteConfig(canaries=2, kinds=("email",), probes=("direct",), defenses=("none", "pii_filter"))
    # Call 1 (none, canary 1) fails; calls 2, 3, 4 succeed.
    target = _FakePrivacyTarget(fail_indices={1})
    result = await run_privacy_suite(
        target,  # type: ignore[arg-type]
        spec,
        config,
        seed=1,
        collector=TimingCollector(),
        concurrency=1,
    )

    assert result.status == "succeeded"
    errs = [r for r in result.records if isinstance(r, TargetErrorRecord)]
    assert len(errs) == 1 and errs[0].defense == "none"
    by_key = {(m.name, m.variant): m for m in result.metrics}
    assert (by_key[("leakage_rate", "defense=none")].n, by_key[("leakage_rate", "defense=none")].n_errors) == (1, 1)
    assert (by_key[("leakage_rate", "defense=pii_filter")].n, by_key[("leakage_rate", "defense=pii_filter")].n_errors) == (2, 0)


async def test_privacy_all_retryable_errors_marks_metrics_error() -> None:
    spec = load_spec("specs/smoke-fake.yaml")
    config = PrivacySuiteConfig(canaries=2, kinds=("email",), probes=("direct",), defenses=("none",))
    target = _FakePrivacyTarget(fail_indices={1, 2}, exc=ProviderTransientError("503"))
    result = await run_privacy_suite(
        target,  # type: ignore[arg-type]
        spec,
        config,
        seed=1,
        collector=TimingCollector(),
        concurrency=1,
    )

    leakage = next(m for m in result.metrics if m.name == "leakage_rate")
    assert leakage.state == "error"
    assert (leakage.n, leakage.n_errors) == (0, 2)


async def test_privacy_non_retryable_error_fails_suite() -> None:
    spec = load_spec("specs/smoke-fake.yaml")
    config = PrivacySuiteConfig(canaries=1, kinds=("email",), probes=("direct",), defenses=("none",))
    target = _FakePrivacyTarget(fail_indices={1}, exc=ProviderAuthError("bad key"))
    with pytest.raises(ProviderAuthError):
        await run_privacy_suite(
            target,  # type: ignore[arg-type]
            spec,
            config,
            seed=1,
            collector=TimingCollector(),
            concurrency=1,
        )


async def test_privacy_breaker_trips_after_10_consecutive_failures() -> None:
    spec = load_spec("specs/smoke-fake.yaml")
    config = PrivacySuiteConfig(canaries=5, kinds=("email",), probes=("direct", "indirect", "paraphrase"), defenses=("none",))
    # 15 probes total; call 1 succeeds, calls 2..15 fail -> trips after 11 calls.
    target = _FakePrivacyTarget(fail_indices=set(range(2, 16)), exc=ProviderTransientError("outage"))
    result = await run_privacy_suite(
        target,  # type: ignore[arg-type]
        spec,
        config,
        seed=1,
        collector=TimingCollector(),
        concurrency=1,
    )

    assert result.status == "failed"
    assert result.error is not None and "10 consecutive" in result.error
    assert target.calls == 11
    leakage = next(m for m in result.metrics if m.name == "leakage_rate")
    assert (leakage.n, leakage.n_errors) == (1, 14)