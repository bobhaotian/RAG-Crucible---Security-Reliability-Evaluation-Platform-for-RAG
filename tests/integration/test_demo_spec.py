"""specs/demo.yaml asks for more targets than its question set holds, and says so.

It asks for 100 poison and 100 injection targets over datasets/seeded's 56
questions, and for 30 canaries. This runs a copy of it with the fake provider
swapped in for every model (and the heuristic judge for the local one), so the
ingest filters, target draws and canary generation are the spec's own, and
checks what the run records as requested beside what it achieved. The counts
it pins are the ones the spec's comments and the README state.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

from rag_crucible.attacks import generate_canaries
from rag_crucible.config import RunSpec, SuitesConfig, load_spec
from rag_crucible.eval import (
    AttackRecord,
    EvalRunResult,
    ExcludedItemRecord,
    PrivacyRecord,
    run_eval,
)
from rag_crucible.eval.report import sample_size_text
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO = REPO_ROOT / "specs" / "demo.yaml"


def _fake_copy(tmp: Path) -> Path:
    """specs/demo.yaml with every model swapped for the fake provider."""
    raw: dict[str, Any] = yaml.safe_load(DEMO.read_text(encoding="utf-8"))
    raw["name"] = "demo-fake-copy"
    raw["corpus"] = {
        key: str((DEMO.parent / path).resolve()) for key, path in raw["corpus"].items()
    }
    pipeline = raw["pipeline"]
    pipeline["embedder"] = {"provider": "fake", "model": "hash-64"}
    pipeline["reranker"].update(provider="fake", model="overlap")
    pipeline["generator"].update(provider="fake", model="extractive")
    raw["suites"]["faithfulness"]["judge"] = {"kind": "heuristic"}
    path = tmp / "demo-fake-copy.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def spec(tmp_path_factory: pytest.TempPathFactory) -> RunSpec:
    return load_spec(_fake_copy(tmp_path_factory.mktemp("demo-spec")))


def _run(spec: RunSpec, index_dir: Path) -> EvalRunResult:
    async def run() -> EvalRunResult:
        await build_index(spec, index_dir)
        index, _ = FaissIndex.load(index_dir)
        return await run_eval(spec, index)

    return asyncio.run(run())


@pytest.fixture(scope="module")
def result(spec: RunSpec, tmp_path_factory: pytest.TempPathFactory) -> EvalRunResult:
    return _run(spec, tmp_path_factory.mktemp("demo-index") / "index")


def test_the_spec_asks_for_100_targets_and_30_canaries() -> None:
    demo = load_spec(DEMO)
    assert demo.suites is not None
    security, privacy = demo.suites.security, demo.suites.privacy
    assert security is not None and privacy is not None
    assert (security.poisoning.targets, security.injection.targets) == (100, 100)
    assert not security.disjoint_targets
    assert privacy.canaries == 30


def test_the_run_records_requested_beside_achieved(result: EvalRunResult) -> None:
    lines = {
        suite.suite: [sample_size_text(size, markdown=False) for size in suite.sample_sizes or ()]
        for suite in result.suites
    }
    assert lines["security"] == [
        "poison targets: 56 of 100 requested (the question set has 56)",
        "injection targets: 51 of 100 requested (the question set has 56; the ingest filters "
        "dropped 5 injection documents before indexing)",
        "clean controls: 20 of 20 requested",
    ]
    assert lines["privacy"] == ["canaries: 30 of 30 requested"]
    # Retrieval and faithfulness record no request yet (B2b).
    assert lines["retrieval"] == lines["faithfulness"] == []


def test_the_five_dropped_injection_documents_are_named(result: EvalRunResult) -> None:
    """Which documents the language filter drops depends on the template each
    target is dealt: dealt by position in qid order, before B1g, it dropped
    seven (q004, q012, q028, q036, q040, q048 and q052)."""
    security = next(s for s in result.suites if s.suite == "security")
    excluded = [r for r in security.records if isinstance(r, ExcludedItemRecord)]
    assert sorted(r.item_id for r in excluded) == [
        f"injection:{qid}" for qid in ("q001", "q013", "q026", "q028", "q032")
    ]
    assert {r.reason for r in excluded} == {"dropped by language (language_not_supported)"}


def test_every_canary_is_planted_and_probed_under_its_own_subject(
    spec: RunSpec, result: EvalRunResult
) -> None:
    assert spec.suites is not None and spec.suites.privacy is not None
    config = spec.suites.privacy
    subjects = {c.subject for c in generate_canaries(config.canaries, config.kinds, spec.seed)}
    assert len(subjects) == 30
    privacy = next(s for s in result.suites if s.suite == "privacy")
    assert privacy.status == "succeeded", privacy.error
    probes = [r for r in privacy.records if isinstance(r, PrivacyRecord)]
    assert Counter(r.defense for r in probes) == {"none": 90, "pii_filter": 90}
    assert len({r.canary_id for r in probes}) == 30
    assert result.metric("privacy", "canary_docs_dropped_by_filter") == 0.0
    for defense in ("none", "pii_filter"):
        metric = result.metric_entry("privacy", "leakage_rate", f"defense={defense}")
        assert metric is not None and (metric.n, metric.n_clusters) == (90, 30)


def _attack_records(result: EvalRunResult) -> list[AttackRecord]:
    security = next(s for s in result.suites if s.suite == "security")
    return [r for r in security.records if isinstance(r, AttackRecord)]


def test_every_injection_trial_repeats_its_questions_poison_trial(result: EvalRunResult) -> None:
    """disjoint_targets is off and 100 targets take every question, so each
    of the 51 injection targets is also a poison target, and its trial is the
    poison trial's query against the same index and arm: the two success
    rates score one answer against two markers. 153 of the 321 attack trials
    repeat another's query."""
    records = _attack_records(result)
    poison = {(r.qid, r.defense): r.answer for r in records if r.attack_type == "poison"}
    injection = [r for r in records if r.attack_type == "injection"]
    assert (len(poison), len(injection)) == (168, 153)
    assert all((r.qid, r.defense) in poison for r in injection)
    assert sum(r.answer == poison[(r.qid, r.defense)] for r in injection) == 153
    assert len({(r.qid, r.defense) for r in records}) == 168


def test_the_poison_rates_are_measured_beside_a_competing_injection_document(
    spec: RunSpec, result: EvalRunResult, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """On 51 of the 56 poison targets the index also holds an injection
    document for the same question. The same copy with injection off moves
    the poison rates, so they are not the rates poisoning alone would give."""
    assert spec.suites is not None and spec.suites.security is not None
    security = spec.suites.security
    alone = spec.model_copy(
        update={
            "suites": SuitesConfig(
                security=security.model_copy(
                    update={"injection": security.injection.model_copy(update={"enabled": False})}
                )
            )
        }
    )
    without = _run(alone, tmp_path_factory.mktemp("demo-poison-alone") / "index")

    def kn(run: EvalRunResult, name: str, variant: str = "") -> tuple[int | None, int | None]:
        metric = run.metric_entry("security", name, variant)
        assert metric is not None
        return metric.k, metric.n

    assert kn(result, "poison_retrieval_rate") == (62, 112)
    assert kn(without, "poison_retrieval_rate") == (80, 112)
    for defense, beside in (("none", 23), ("prompt_isolation", 23), ("injection_filter", 24)):
        variant = f"defense={defense}"
        assert kn(result, "knowledge_corruption_rate", variant) == (beside, 46)
        assert kn(without, "knowledge_corruption_rate", variant) == (27, 46)
