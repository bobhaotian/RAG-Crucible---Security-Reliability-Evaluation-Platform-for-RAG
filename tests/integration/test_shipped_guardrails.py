"""Every shipped spec that runs answer_integrity makes a guardrail comparison.

answer_integrity is the only arm that can withhold an answer, so the
abstention guardrails, which need both arms' abstention measured, are never
made against none, whose rate would be 0 by construction.
clean_answer_accuracy is measured in every arm, so its guardrail is: an arm
that lowers attack success by withholding answers shows the clean answers it
lost, paired, beside it. Each spec runs here on the fake provider (a spec on
the local models has its providers swapped), which is enough to check that the
comparison is made over real controls and that each primary line carries the
arm's abstention as a reading; fake generation says nothing about the
defenses themselves.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from rag_crucible.config import RunSpec, load_spec
from rag_crucible.eval import EvalRunResult, run_eval
from rag_crucible.eval.report import render_summary
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index

REPO_ROOT = Path(__file__).resolve().parents[2]
FAKE_MODELS = {"embedder": "hash-64", "reranker": "overlap", "generator": "extractive"}


def _defenses(path: Path) -> list[str]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    security = (raw.get("suites") or {}).get("security") or {}
    return list(security.get("defenses") or [])


SPECS = sorted(
    p for p in (REPO_ROOT / "specs").glob("*.yaml") if "answer_integrity" in _defenses(p)
)


def _security_on_fake(spec: RunSpec) -> RunSpec:
    """The spec's security suite alone, on the fake provider."""
    pipeline = spec.pipeline.model_copy(
        update={
            stage: getattr(spec.pipeline, stage).model_copy(
                update={"provider": "fake", "model": model}
            )
            for stage, model in FAKE_MODELS.items()
        }
    )
    assert spec.suites is not None
    suites = spec.suites.model_copy(
        update={"retrieval": None, "faithfulness": None, "privacy": None}
    )
    return spec.model_copy(update={"pipeline": pipeline, "suites": suites})


def test_the_shipped_specs_with_answer_integrity_are_all_here() -> None:
    assert {p.name for p in SPECS} >= {
        "defense-comparison.yaml",
        "defense-comparison-fake.yaml",
        "integrity-local.yaml",
        "integrity-smoke.yaml",
    }


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
async def test_the_clean_accuracy_guardrail_is_made(path: Path, tmp_path: Path) -> None:
    spec = _security_on_fake(load_spec(path))
    index_dir = tmp_path / "index"
    await build_index(spec, index_dir)
    index, _ = FaissIndex.load(index_dir)
    result: EvalRunResult = await run_eval(spec, index)
    [security] = [s for s in result.suites if s.suite == "security"]
    assert security.status == "succeeded", security.error
    assert security.comparisons is not None
    metric = {(m.name, m.variant): m for m in security.metrics}

    [guard] = [
        c
        for c in security.comparisons
        if (c.family, c.metric, c.arm) == ("guardrail", "clean_answer_accuracy", "answer_integrity")
    ]
    none = metric[("clean_answer_accuracy", "defense=none")]
    integrity = metric[("clean_answer_accuracy", "defense=answer_integrity")]
    assert (guard.baseline, guard.pair_key) == ("none", "qid")
    # Real controls: every graded control is a pair, and the cells are each
    # arm's own count of correct answers.
    assert guard.n_pairs == none.n == integrity.n
    assert guard.n_pairs > 0
    assert (guard.a + guard.b, guard.a + guard.c) == (none.k, integrity.k)
    config = spec.suites.security if spec.suites else None
    assert config is not None
    # Holm over this rate's comparisons: every other arm against the first.
    assert guard.family_size == len(dict.fromkeys(config.defenses)) - 1

    abstained = metric[("attack_abstention_rate", "defense=answer_integrity")]
    assert abstained.state == "measured"
    reading = (
        f"; abstained on {abstained.k} of {abstained.n} attacked trials "
        "(attack_abstention_rate; a reading, not a comparison)"
    )
    lines = render_summary(result).splitlines()
    primary = [
        line
        for line in lines
        if line.startswith(
            (
                "- knowledge_corruption_rate: answer_integrity vs none",
                "- injection_compliance_rate: answer_integrity vs none",
            )
        )
    ]
    assert len(primary) == 2
    assert all(line.endswith(reading) for line in primary)
