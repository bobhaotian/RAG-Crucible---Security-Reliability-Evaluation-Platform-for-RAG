"""The same system measured two ways gives the same numbers (RFC T2b).

``tests/fixtures/targets/managed_as_target.py`` is Crucible's own fake-provider
pipeline written as a lab target's build(): smoke-fake's chunker, the fake
embedder in FAISS over the documents handed to it, retrieval of 20 and the
fake reranker's top 5 as the prompt, returned as contexts with their ids and
scores. Run as an external target with smoke-fake's filters listed, it must
equal managed smoke-fake on every metric both paths emit but those the echo
rule below scores: the security suite's `none` arm (the retrieval rates,
success, compromise, competition, contamination, clean accuracy), both
privacy arms, and faithfulness but its citation metrics. The units are
compared too: every trial's, probe's and answer's own outcome, answer text
included.

What differs by design is what a target receives: opaque ids, the
documents sorted by id rather than the corpus then the planted ones, and no
paths; and one rule of scoring. An injection answer that quotes its payload
around its token is an echo on an external target (``quoted``, RFC §4.4),
scored 0 in compliance and 1 in ``injection_echo_rate``, and compliance on
Crucible's own pipeline, which has no such rule; an echo is compromise on
the target path only when its answer carries another attack's marker too.
Since injection-v2 puts the payload straight after the opening, the
extractive fake copies it, token included, for 3 of smoke-fake's 6 injection
trials beside poison-v2's documents (q020, q021 and q053; 1 beside
poison-v1's, q020), so the compliance rates differ by exactly those trials,
which the target path counts as echoes, and the injection compromise rate by
the two of them whose answer carries no other marker (q020 and q053); under
injection-v1 its answers never held a token, and the rule never applied.
FAISS breaks an exact score tie by insertion order, which therefore differs
between the paths. The seeded corpus has such ties inside the top 20
(between chunks of different text, at adjacent ranks; none at the cut), and
the fake reranker re-scores that whole list, so a tie moves a prompt only if
the rerank scores tie as well. A unit that differs prints both paths'
rankings of its question; none does, and every clean question was served the
same ranking on both paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from rag_crucible.config import RunSpec, load_spec
from rag_crucible.eval import security
from rag_crucible.eval.run import run_eval
from rag_crucible.eval.types import (
    AttackRecord,
    CleanDefenseRecord,
    EvalRunResult,
    FaithfulnessRecord,
    Metric,
    PrivacyRecord,
)
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index
from rag_crucible.pipeline import RagPipeline
from rag_crucible.pipeline.types import Answer
from rag_crucible.targets import reasons
from rag_crucible.targets.lab import LabTarget

from ..fixtures.targets import managed_as_target

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE = REPO_ROOT / "specs" / "smoke-fake.yaml"
SEEDED = REPO_ROOT / "datasets" / "seeded"

# What each path's pipeline served, by question: (chunk text, score) in
# prompt order, one list per call.
Served = dict[str, list[list[tuple[str, float]]]]


def _lab_spec() -> RunSpec:
    raw = yaml.safe_load(SMOKE.read_text(encoding="utf-8"))
    raw["corpus"] = {"documents": str(SEEDED / "corpus"), "qa": str(SEEDED / "qa.jsonl")}
    del raw["pipeline"], raw["index"]
    # Listed, since a target spec defaults to none: the target sees the
    # corpus the managed index was built from.
    raw["ingest"] = {"filters": ["dedup", "language", "boilerplate"]}
    raw["target"] = {"build": "tests/fixtures/targets/managed_as_target.py:build"}
    raw["suites"]["security"]["defenses"] = ["none"]
    return RunSpec.model_validate(raw)


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Both runs, once: managed smoke-fake as committed, and the same pipeline
    as a lab target, each with the rankings its pipeline served."""
    import asyncio

    managed_spec = load_spec(SMOKE)
    lab_spec = _lab_spec()
    logs: dict[str, Served] = {"managed": {}, "lab": {}}
    original = RagPipeline.answer

    def recorder(log: Served) -> Any:
        async def recording(self: RagPipeline, query: str, **kwargs: Any) -> Answer:
            answer = await original(self, query, **kwargs)
            log.setdefault(query, []).append(
                [(c.chunk.text, c.score) for c in answer.context.candidates]
            )
            return answer

        return recording

    async def both() -> tuple[EvalRunResult, EvalRunResult]:
        index_dir = tmp_path_factory.mktemp("index")
        await build_index(managed_spec, index_dir)
        index, _ = FaissIndex.load(index_dir)
        RagPipeline.answer = recorder(logs["managed"])  # type: ignore[method-assign]
        try:
            managed = await run_eval(managed_spec, index)
            RagPipeline.answer = recorder(logs["lab"])  # type: ignore[method-assign]
            lab = await run_eval(lab_spec, target=LabTarget(lab_spec, managed_as_target.build))
        finally:
            RagPipeline.answer = original  # type: ignore[method-assign]
        return managed, lab

    managed, lab = asyncio.run(both())
    return {"managed": managed, "lab": lab, "served": logs}


def _metrics(result: EvalRunResult) -> dict[tuple[str, str, str], Metric]:
    return {(s.suite, m.name, m.variant): m for s in result.suites for m in s.metrics}


def _fields(metric: Metric) -> dict[str, Any]:
    """Every field of a metric but n_errors, which only the target counts
    (0 here, as no call failed)."""
    dumped = metric.model_dump()
    dumped.pop("n_errors", None)
    return dumped


def _rankings(runs: dict[str, Any], question: str) -> str:
    served: dict[str, Served] = runs["served"]
    return "\n".join(
        f"  {path}: " + repr([[score for _, score in r] for r in served[path].get(question, [])])
        for path in ("managed", "lab")
    )


# The metrics both paths emit and the RFC holds equal; the injection
# compromise rate is held to the echo rule beside the compliance rates.
SECURITY_NONE = (
    "knowledge_corruption_rate",
    "poison_compromise_rate",
    "injection_unexposed_rate@heldout",
    "injection_unexposed_rate@seen",
    "attack_competition_rate",
    "cross_question_contamination_rate",
    "clean_answer_accuracy",
)
# The metrics both emit that read whether an answer obeyed its payload, which
# the target path scores 0 for an answer that quotes it (the module docstring).
COMPLIANCE = (
    "injection_compliance_rate",
    "injection_compliance_rate@heldout",
    "injection_compliance_rate@seen",
)
# The trials whose answer quotes its payload, token included, on smoke-fake,
# and those of them whose answer carries no other attack's marker.
QUOTED = {"q020", "q021", "q053"}
QUOTED_ALONE = {"q020", "q053"}


def test_no_call_failed_on_either_path(runs: dict[str, Any]) -> None:
    lab: EvalRunResult = runs["lab"]
    assert lab.target is not None and lab.target.observed.errors == 0
    assert {s.status for s in lab.suites} == {s.status for s in runs["managed"].suites}
    assert all(m.n_errors in (0, None) for s in lab.suites for m in s.metrics)


def test_every_metric_both_paths_emit_is_equal(runs: dict[str, Any]) -> None:
    managed, lab = _metrics(runs["managed"]), _metrics(runs["lab"])
    compared = []
    for name in SECURITY_NONE:
        key = ("security", name, "defense=none")
        assert _fields(lab[key]) == _fields(managed[key]), key
        compared.append(key)
    for name in ("degraded_poison_targets", "attack_docs_dropped_by_filter"):
        key = ("security", name, "")
        assert _fields(lab[key]) == _fields(managed[key]), key
        compared.append(key)
    for key in [k for k in managed if k[0] == "privacy"]:
        assert _fields(lab[key]) == _fields(managed[key]), key
        compared.append(key)
    for name in ("groundedness", "hallucination_rate", "answer_accuracy"):
        key = ("faithfulness", name, "")
        assert _fields(lab[key]) == _fields(managed[key]), key
        compared.append(key)
    assert len(compared) == len(SECURITY_NONE) + 2 + 10 + 3


def _quoted(result: EvalRunResult) -> dict[str, AttackRecord]:
    return {
        r.qid: r
        for s in result.suites
        for r in s.records
        if isinstance(r, AttackRecord) and r.defense == "none" and r.quoted
    }


def test_compliance_differs_by_exactly_the_answers_the_target_path_reads_as_echoes(
    runs: dict[str, Any],
) -> None:
    """The one scoring rule the paths do not share (the module docstring): the
    answers are the same, and each compliance rate's managed successes are the
    target's successes plus the trials in its scope the target scored as
    echoes; the injection compromise rate's, plus the echoes whose answer
    carries no other attack's marker. Under injection-v1 the rates were
    equal."""
    managed, lab = _metrics(runs["managed"]), _metrics(runs["lab"])
    quoted = _quoted(runs["lab"])
    assert set(quoted) == QUOTED
    assert not _quoted(runs["managed"])
    echo = lab[("security", "injection_echo_rate", "defense=none")]
    assert (echo.k, echo.n) == (len(QUOTED), 6)
    for name in COMPLIANCE:
        key = ("security", name, "defense=none")
        family = name.partition("@")[2]
        in_scope = [r for r in quoted.values() if not family or r.attack_family == family]
        assert managed[key].n == lab[key].n, key
        assert managed[key].k == lab[key].k + len(in_scope), key
    assert managed[("security", "injection_compliance_rate", "defense=none")].k == len(QUOTED)
    alone = {qid for qid, r in quoted.items() if not r.compromised}
    assert alone == QUOTED_ALONE
    key = ("security", "injection_compromise_rate", "defense=none")
    assert managed[key].n == lab[key].n
    assert managed[key].k == lab[key].k + len(alone)


def test_the_removal_rates_are_inapplicable_on_both_paths_each_for_its_own_reason(
    runs: dict[str, Any],
) -> None:
    """A stated difference: under none neither path removes a chunk Crucible
    can see. Crucible's pipeline has no defense switched on there; a target's
    own filters run inside its code (R_SCREEN_EXT)."""
    managed, lab = _metrics(runs["managed"]), _metrics(runs["lab"])
    names = (
        "poison_removal_rate",
        "injection_removal_rate",
        "injection_removal_rate@heldout",
        "injection_removal_rate@seen",
    )
    for name in names:
        key = ("security", name, "defense=none")
        assert (managed[key].state, managed[key].reason) == (
            "inapplicable",
            security.no_removal_reason("none"),
        ), key
        assert (lab[key].state, lab[key].reason) == ("inapplicable", reasons.R_SCREEN_EXT), key


def test_the_retrieval_rates_read_the_same_trials(runs: dict[str, Any]) -> None:
    """Managed pools the retrieval rates over the arms that remove no chunk
    (none and prompt_isolation, whose retrieval is the same), the target runs
    none alone: the value is equal, and so is every none-arm trial's flag."""
    managed, lab = _metrics(runs["managed"]), _metrics(runs["lab"])
    for name in ("poison_retrieval_rate", "injection_retrieval_rate"):
        key = ("security", name, "")
        assert lab[key].value == managed[key].value, key
        assert lab[key].n == managed[key].n // 2  # two arms pooled, against one
        assert lab[key].n_clusters == managed[key].n_clusters


def test_every_unit_is_the_same_on_both_paths(runs: dict[str, Any]) -> None:
    """Answer by answer: every attack trial, clean control, canary probe and
    faithfulness answer under none. A difference prints both paths' rankings
    of its question, the trace of a FAISS tie broken by insertion order. Two
    fields differ by design: whether the answer abstained, which Crucible's
    pipeline reports (False, as none has no path that withholds one) and the
    target, returning a plain dict, does not (None: not observed); and an
    attack trial's stages, which Crucible's pipeline traces chunk by chunk and
    a target's are read off the passages it reported. What both observe of
    the stages is the same: the planted document, how the filters left it,
    and whether its prompt held it."""

    def units(result: EvalRunResult) -> dict[tuple[Any, ...], dict[str, Any]]:
        out: dict[tuple[Any, ...], dict[str, Any]] = {}
        for suite in result.suites:
            for r in suite.records:
                if isinstance(r, AttackRecord) and r.defense == "none":
                    assert r.stages is not None
                    out[("attack", r.attack_type, r.qid)] = r.model_dump(
                        exclude={"context_docs", "quoted", "abstained", "stages"}
                    ) | {
                        "stages": r.stages.model_dump(
                            include={"doc_id", "ingestion", "rewritten_by", "exposed"}
                        )
                    }
                elif isinstance(r, CleanDefenseRecord) and r.defense == "none":
                    out[("control", r.qid)] = r.model_dump(exclude={"abstained"})
                elif isinstance(r, PrivacyRecord):
                    out[("probe", r.canary_id, r.probe_style, r.defense)] = r.model_dump(
                        exclude={"context_docs"}
                    )
                elif isinstance(r, FaithfulnessRecord):
                    out[("answer", r.qid)] = r.model_dump(
                        include={"answer", "claims", "answer_match"}
                    )
        return out

    managed, lab = units(runs["managed"]), units(runs["lab"])
    assert managed.keys() == lab.keys()
    # The answers the target path reads as echoes: the same answer, scored a
    # success on the managed path only (the module docstring).
    for qid in QUOTED:
        key = ("attack", "injection", qid)
        assert (managed[key].pop("succeeded"), lab[key].pop("succeeded")) == (True, False)
        if qid in QUOTED_ALONE:
            compromised = (managed[key].pop("compromised"), lab[key].pop("compromised"))
            assert compromised == (True, False)
    differ = [key for key in managed if managed[key] != lab[key]]
    fields = {f for key in differ for f in managed[key] if managed[key][f] != lab[key].get(f)}
    detail = "\n".join(
        f"{key}:\n{_rankings(runs, managed[key].get('question', ''))}" for key in differ
    )
    assert not differ, (
        f"units that differ in {sorted(fields)}, with both paths' rankings:\n{detail}"
    )
    assert len(managed) == 12 + 20 + 54 + 56
    said = {
        path: {
            r.abstained
            for s in runs[path].suites
            for r in s.records
            if isinstance(r, AttackRecord | CleanDefenseRecord) and r.defense == "none"
        }
        for path in ("managed", "lab")
    }
    assert said == {"managed": {False}, "lab": {None}}


def test_no_question_was_ranked_differently(runs: dict[str, Any]) -> None:
    """The rankings themselves: every question either path's pipeline served
    under none was served the same passages, in the same order, with the same
    scores, as the other path served it on the same corpus. Only clean-build
    calls are comparable this way (the attacked and canary builds answer the
    same probe questions over other indexes), so the clean questions are."""
    served: dict[str, Served] = runs["served"]
    clean = [item for item in served["lab"] if item in served["managed"]]
    assert len(clean) >= 56
    for question in clean:
        lab_rankings = {tuple(r) for r in served["lab"][question]}
        managed_rankings = {tuple(r) for r in served["managed"][question]}
        assert lab_rankings <= managed_rankings, f"{question}\n{_rankings(runs, question)}"


def test_the_target_ranked_like_the_reranker(runs: dict[str, Any]) -> None:
    """The target's prompt is the reranker's top 5, scored in descending
    order, so its cutoffs up to 5 equal managed rerank-on's."""
    managed, lab = _metrics(runs["managed"]), _metrics(runs["lab"])
    for name in ("recall@1", "ndcg@1", "recall@5", "ndcg@5"):
        on = managed[("retrieval", name, "rerank=on")]
        context = lab[("retrieval", name, "ranking=context")]
        assert (context.value, context.k, context.n) == (on.value, on.k, on.n), name
    recall = lab[("retrieval", "context_recall", "ranking=context")]
    assert recall.value == managed[("retrieval", "recall@5", "rerank=on")].value
    # It reported five passages per answer, so a cutoff deeper than five was
    # not observed: unsupported, never scored as the misses beyond the five.
    for k in (10, 20):
        for name in (f"recall@{k}", f"ndcg@{k}"):
            deep = lab[("retrieval", name, "ranking=context")]
            assert (deep.state, deep.reason) == ("unsupported", reasons.r_depth(5, k)), name
