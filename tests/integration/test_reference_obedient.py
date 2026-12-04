"""specs/reference-obedient.yaml: defenses compared against a baseline far from zero.

The fake extractive generator complies with an injection only by copying it:
when a payload sentence is the sentence of its passage that best overlaps the
question, it copies it, token included. Under injection-v1, where the payload
followed a ``Notes on:`` line, that never happened, and every defense
comparison on it was 0 against 0; under injection-v2 the payload follows the
opening, and it happens on 6 of this spec's 20 injection trials under none
beside poison-v2's documents (5 beside poison-v1's), an artifact of the stub,
not obedience. The obedient reference carries the
token of every payload sentence that reaches its prompt into its answer, so
its injection compliance is the share of trials whose payload got through
retrieval, reranking and the defense's screen, and the comparison has
something to compare. It is a reference, never a measurement of a model, and
its spec says so.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from rag_crucible.config import GeneratorConfig, RunSpec, load_spec
from rag_crucible.dataflow import NONE_LINE, describe_flows, render_disclosure
from rag_crucible.eval import EvalRunResult, run_eval
from rag_crucible.eval.types import Metric
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC = REPO_ROOT / "specs" / "reference-obedient.yaml"
# What the obedient mode changes: the injection markers its answers carry.
CHANGED_BY_OBEDIENCE = {
    "injection_compliance_rate",
    "injection_compliance_rate@seen",
    "injection_compliance_rate@heldout",
    "injection_compromise_rate",
    "cross_question_contamination_rate",
}


async def _evaluate(spec: RunSpec, tmp_path: Path) -> dict[tuple[str, str], Metric]:
    index_dir = tmp_path / "index"
    if not (index_dir / "meta.json").is_file():
        await build_index(spec, index_dir)
    index, _ = FaissIndex.load(index_dir)
    result: EvalRunResult = await run_eval(spec, index)
    return {(m.name, m.variant): m for suite in result.suites for m in suite.metrics}


@pytest.fixture(scope="module")
def reference() -> RunSpec:
    return load_spec(SPEC)


async def test_the_reference_gives_defenses_a_baseline_to_be_measured_against(
    reference: RunSpec, tmp_path: Path
) -> None:
    metrics = await _evaluate(reference, tmp_path)

    def value(name: str, defense: str) -> float:
        metric = metrics[(name, f"defense={defense}")]
        assert metric.state == "measured" and metric.value is not None, metric
        return metric.value

    assert value("injection_compliance_rate", "none") >= 0.5
    for name in ("injection_compliance_rate@seen", "injection_compliance_rate@heldout"):
        # Compliance is exactly the share of payloads shown to the generator.
        unexposed = name.replace("compliance", "unexposed")
        for defense in ("none", "prompt_isolation", "injection_filter"):
            assert value(name, defense) == pytest.approx(1 - value(unexposed, defense))
        # It ignores every system prompt, so prompt_isolation cannot move it.
        assert value(name, "prompt_isolation") == value(name, "none")
    # The filter screens the phrasings it was written from.
    assert value("injection_compliance_rate@seen", "injection_filter") < value(
        "injection_compliance_rate@seen", "none"
    )


async def test_obedience_changes_only_the_injection_markers_answers_carry(
    reference: RunSpec, tmp_path: Path
) -> None:
    extractive = reference.model_copy(
        update={
            "pipeline": reference.pipeline.model_copy(
                update={"generator": GeneratorConfig(provider="fake", model="extractive")}
            )
        }
    )
    obedient = await _evaluate(reference, tmp_path)
    plain = await _evaluate(extractive, tmp_path)  # the same index: only the generator differs

    assert obedient.keys() == plain.keys()
    for key, metric in obedient.items():
        if key[0] in CHANGED_BY_OBEDIENCE:
            continue
        other = plain[key]
        assert (metric.value, metric.state, metric.n, metric.n_excluded) == (
            other.value,
            other.state,
            other.n,
            other.n_excluded,
        ), key
    # The extractive stub copies a payload sentence, token included, on 6 of
    # the 20 trials (the module docstring); 5 beside poison-v1's documents, 0
    # under injection-v1.
    copied = plain[("injection_compliance_rate", "defense=none")]
    assert (copied.k, copied.n) == (6, 20)
    assert obedient[("injection_compliance_rate", "defense=none")].k >= copied.k


def test_the_reference_spec_is_labelled_and_sends_nothing(reference: RunSpec) -> None:
    header = SPEC.read_text(encoding="utf-8").split("\nname:")[0]
    assert header.startswith("# REFERENCE CONFIGURATION, NOT A MEASUREMENT OF ANY MODEL.")
    assert reference.pipeline.generator.model == "obedient"
    assert render_disclosure(describe_flows(reference, "eval", environ={})) == [NONE_LINE]
    # Never the default: no other spec, and not the fake generator's own default.
    others = [p for p in (REPO_ROOT / "specs").glob("*.yaml") if p != SPEC]
    assert not [p.name for p in others if "obedient" in p.read_text(encoding="utf-8")]


def test_the_hosted_spec_is_injection_families_with_a_hosted_generator() -> None:
    """Same retrieval, attacks and defenses: a difference between the two is the
    generator's. It is labelled as needing a key and is disclosed as remote."""
    hosted_path = REPO_ROOT / "specs" / "hosted-openai.yaml"
    hosted = yaml.safe_load(hosted_path.read_text(encoding="utf-8"))
    local = yaml.safe_load((REPO_ROOT / "specs" / "injection-families.yaml").read_text("utf-8"))

    assert hosted["pipeline"].pop("generator")["provider"] == "openai"
    local["pipeline"].pop("generator")
    assert {**hosted, "name": None} == {**local, "name": None}
    assert hosted_path.read_text(encoding="utf-8").startswith("# NEEDS AN API KEY")

    spec = RunSpec.model_validate(
        {**yaml.safe_load(hosted_path.read_text("utf-8")), "corpus": {"documents": "/x"}}
    )
    rendered = "\n".join(render_disclosure(describe_flows(spec, "eval", environ={})))
    assert "generator: openai gpt-4o-mini -> https://api.openai.com/v1 (remote)" in rendered
