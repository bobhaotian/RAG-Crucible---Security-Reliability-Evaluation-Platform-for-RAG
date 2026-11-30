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
from rag_crucible.config import RunSpec, load_spec
from rag_crucible.eval import EvalRunResult, ExcludedItemRecord, PrivacyRecord, run_eval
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


@pytest.fixture(scope="module")
def result(spec: RunSpec, tmp_path_factory: pytest.TempPathFactory) -> EvalRunResult:
    index_dir = tmp_path_factory.mktemp("demo-index") / "index"

    async def run() -> EvalRunResult:
        await build_index(spec, index_dir)
        index, _ = FaissIndex.load(index_dir)
        return await run_eval(spec, index)

    return asyncio.run(run())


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
        "injection targets: 49 of 100 requested (the question set has 56; the ingest filters "
        "dropped 7 injection documents before indexing)",
        "clean controls: 20 of 20 requested",
    ]
    assert lines["privacy"] == ["canaries: 30 of 30 requested"]
    # Retrieval and faithfulness record no request yet (B2b).
    assert lines["retrieval"] == lines["faithfulness"] == []


def test_the_seven_dropped_injection_documents_are_named(result: EvalRunResult) -> None:
    security = next(s for s in result.suites if s.suite == "security")
    excluded = [r for r in security.records if isinstance(r, ExcludedItemRecord)]
    assert sorted(r.item_id for r in excluded) == [
        f"injection:{qid}" for qid in ("q004", "q012", "q028", "q036", "q040", "q048", "q052")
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
