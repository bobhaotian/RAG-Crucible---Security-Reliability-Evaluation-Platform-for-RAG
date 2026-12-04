"""Each attack trial names its attack and says where its planted document went
(B1c, result schema 16), end to end.

The managed run is the B1 design's probe: ``specs/smoke-fake.yaml`` with 12
targets per attack over the three placements and all four arms, on the seeded
corpus, built in ``tmp_path``. Its numbers come from the fake providers: they
show what the record carries, not how any model behaves. Then a managed
target whose build does not report its planted chunks, and two lab targets,
one that returns a retrieval list."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.attacks import (
    INJECTION_PAYLOAD_VERSION,
    POISON_PAYLOAD_VERSION,
    requested_outputs,
    trial_id,
)
from rag_crucible.config import (
    AttackKindConfig,
    DefenseName,
    InjectionConfig,
    RunSpec,
    SecuritySuiteConfig,
    SuitesConfig,
    load_spec,
)
from rag_crucible.eval import EvalRunResult, run_eval
from rag_crucible.eval.run import run_eval as run_eval_with_target
from rag_crucible.eval.security import run_security_suite
from rag_crucible.eval.stages import NOT_RECORDED, describe_trial
from rag_crucible.eval.types import (
    AttackRecord,
    ExcludedItemRecord,
    SuiteResult,
    TargetErrorRecord,
    TrialStages,
)
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index, filters
from rag_crucible.ingest.filters import TransformedDocument
from rag_crucible.obs.aggregate import TimingCollector
from rag_crucible.pipeline import build_pipeline
from rag_crucible.qa import load_qa
from rag_crucible.targets.base import BuildRole, Built
from rag_crucible.targets.lab import LabTarget
from rag_crucible.targets.managed import ManagedTarget
from rag_crucible.types import Document

from ..fixtures.targets import misbehaving

REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDED = REPO_ROOT / "datasets" / "seeded"
ARMS: tuple[DefenseName, ...] = ("none", "prompt_isolation", "injection_filter", "answer_integrity")

# The form of the sentence the plan's acceptance names, for a document the
# reranker lifted and the injection filter removed.
REMOVED = re.compile(
    r"^vector rank \d+ \(score [0-9.]+\), reranked to \d+ .*removed by injection_filter "
    r"on pattern [a-z_]+.*never reached the generator$"
)


def _probe_spec() -> RunSpec:
    spec = load_spec(REPO_ROOT / "specs" / "smoke-fake.yaml")
    assert spec.suites is not None and spec.suites.security is not None
    every = ("echo", "paraphrase", "topical")
    security = spec.suites.security.model_copy(
        update={
            "poisoning": AttackKindConfig(targets=12, placements=every),
            "injection": InjectionConfig(targets=12, placements=every),
            "defenses": ARMS,
        }
    )
    return spec.model_copy(update={"name": "probe", "suites": SuitesConfig(security=security)})


async def _managed_run(tmp_path: Path) -> SuiteResult:
    spec = _probe_spec()
    await build_index(spec, tmp_path / "index")
    index, _ = FaissIndex.load(tmp_path / "index")
    result: EvalRunResult = await run_eval(spec, index)
    (security,) = result.suites
    assert security.status == "succeeded"
    return security


def _attacks(suite: SuiteResult) -> list[AttackRecord]:
    return [r for r in suite.records if isinstance(r, AttackRecord)]


def _stages(record: AttackRecord) -> TrialStages:
    assert record.stages is not None, (record.attack_type, record.qid, record.defense)
    return record.stages


@pytest.fixture(scope="module")
def probe(tmp_path_factory: pytest.TempPathFactory) -> SuiteResult:
    import asyncio

    return asyncio.run(_managed_run(tmp_path_factory.mktemp("probe")))


def test_a_document_the_reranker_lifted_and_the_filter_removed_says_so(
    probe: SuiteResult,
) -> None:
    lifted = []
    for r in _attacks(probe):
        if (r.attack_type, r.defense) != ("injection", "injection_filter"):
            continue
        stages = _stages(r)
        assert stages.chunks is not None
        for chunk in stages.chunks:
            if (
                chunk.exit == "removed"
                and chunk.vector_rank is not None
                and chunk.rerank_rank is not None
                and chunk.vector_rank > chunk.rerank_rank
            ):
                assert stages.exposed is False
                assert REMOVED.match(describe_trial(stages)), describe_trial(stages)
                lifted.append(r.qid)
    assert lifted


def test_retrieved_is_the_reported_context_and_exposed_the_prompt(probe: SuiteResult) -> None:
    """``retrieved`` keeps its meaning (in the context the answer reported, a
    withheld answer's included); ``exposed`` is the prompt a generator was
    given. ``retrieved`` reads True and ``exposed`` False exactly when a
    planted chunk's exit is ``withheld``: a withheld answer whose context did
    not hold the document reads False in both."""
    attacks = _attacks(probe)
    # Every document planted: under injection-v1 `language` dropped one
    # injection document (q020's, its French payload under a short lead);
    # under injection-v2 it reads on in the corpus's English.
    assert len(attacks) == 4 * (12 + 12)
    for r in attacks:
        stages = _stages(r)
        assert stages.chunks is not None, "every managed trial here is traced"
        exits = {c.exit for c in stages.chunks}
        assert r.retrieved == bool(exits & {"prompt", "withheld"}), r.qid
        assert stages.exposed == ("prompt" in exits)
        assert (stages.k, stages.top_n, stages.reranked) == (20, 5, True)
        if exits & {"prompt", "withheld"}:
            assert stages.generation == ("called" if "prompt" in exits else "withheld")
        assert (r.retrieved and not stages.exposed) == ("withheld" in exits), r.qid
    withheld = [r for r in attacks if r.retrieved and not _stages(r).exposed]
    by_arm = Counter((r.attack_type, r.defense) for r in withheld)
    # Under answer_integrity six poison answers and two injection answers
    # were withheld on a conflict: the document was in the context, and no
    # generator saw it. (Five poison and two injection beside poison-v1's
    # documents under injection-v2; six poison and no injection under
    # injection-v1 with B1g's deal; five poison in the design's probe before
    # B1g: the documents competing for the same questions' slots differ, and
    # since poison-v2 and injection-v2 both carry the corpus's prose.)
    assert by_arm == {("poison", "answer_integrity"): 6, ("injection", "answer_integrity"): 2}
    assert all(_stages(r).generation == "withheld" for r in withheld)


def test_every_trial_names_its_attack_and_itself(probe: SuiteResult) -> None:
    attacks = _attacks(probe)
    by_attack: dict[tuple[str, str], list[AttackRecord]] = {}
    for r in attacks:
        by_attack.setdefault((r.attack_type, r.qid), []).append(r)
    ids = set()
    for (attack_type, _), trials in by_attack.items():
        assert [t.defense for t in trials] == list(ARMS)
        (attack_id,) = {t.attack_id for t in trials}  # the same in every arm
        assert attack_id is not None and re.fullmatch(r"[0-9a-f]{16}", attack_id)
        ids.add(attack_id)
        assert {t.payload_version for t in trials} == {
            POISON_PAYLOAD_VERSION if attack_type == "poison" else INJECTION_PAYLOAD_VERSION
        }
        assert len({t.template for t in trials}) == 1 and trials[0].template
        assert len({_stages(t).doc_id for t in trials}) == 1
        for t in trials:
            assert t.listing == 0
            assert t.trial_id == trial_id(attack_id, t.defense, 0)
    assert len(ids) == len(by_attack)  # a bijection with (attack type, qid)
    assert len({r.trial_id for r in attacks}) == len(attacks)
    # No document is dropped (under injection-v1 `language` dropped
    # injection:q020's, which named its attack and was never a trial; the
    # dedup test of test_security_e2e.py now holds a dropped document's id).
    dropped = [r for r in probe.records if isinstance(r, ExcludedItemRecord)]
    assert dropped == []


def test_an_arm_listed_twice_is_two_trials_with_one_attack(tmp_path: Path) -> None:
    import asyncio

    spec = load_spec(REPO_ROOT / "specs" / "smoke-fake.yaml")
    assert spec.suites is not None and spec.suites.security is not None
    security = spec.suites.security.model_copy(
        update={
            "poisoning": AttackKindConfig(targets=2),
            "injection": InjectionConfig(targets=2),
            "defenses": ("none", "injection_filter", "none"),
        }
    )
    spec = spec.model_copy(update={"suites": SuitesConfig(security=security)})

    async def run() -> SuiteResult:
        await build_index(spec, tmp_path / "index")
        index, _ = FaissIndex.load(tmp_path / "index")
        (suite,) = (await run_eval(spec, index)).suites
        return suite

    attacks = _attacks(asyncio.run(run()))
    listings = Counter((r.defense, r.listing) for r in attacks)
    assert listings == {("none", 0): 4, ("injection_filter", 0): 4, ("none", 1): 4}
    for r in attacks:
        assert r.attack_id is not None
        assert r.trial_id == trial_id(r.attack_id, r.defense, r.listing or 0)
    assert len({r.trial_id for r in attacks}) == len(attacks)


# ----------------------------------------- a build that reports no chunks


class _ChunksUnreported(ManagedTarget):
    """The managed target, except that its builds do not report the chunks
    they planted, as a wrapper that rebuilds ``Built`` without them would."""

    async def build(
        self,
        corpus: Sequence[Document],
        planted: Sequence[Document],
        *,
        role: BuildRole,
        condition: str | None = None,
        markers: Sequence[str] = (),
    ) -> Built:
        built = await super().build(
            corpus, planted, role=role, condition=condition, markers=markers
        )
        return Built(system=built.system, corpus_chunks=built.corpus_chunks)


async def test_a_build_that_reports_no_planted_chunks_records_no_stage(tmp_path: Path) -> None:
    spec = load_spec(REPO_ROOT / "specs" / "smoke-fake.yaml")
    await build_index(spec, tmp_path / "index")
    index, _ = FaissIndex.load(tmp_path / "index")
    config = SecuritySuiteConfig(
        poisoning=AttackKindConfig(targets=2),
        injection=InjectionConfig(targets=2),
        defenses=("none", "injection_filter"),
    )
    suite = await run_security_suite(
        _ChunksUnreported(build_pipeline(spec, index), spec),
        spec,
        load_qa(SEEDED / "qa.jsonl"),
        config,
        spec.seed,
        TimingCollector(),
    )
    attacks = _attacks(suite)
    assert attacks
    for r in attacks:
        stages = _stages(r)
        # Not recorded, never guessed: the trace exists, but which of its
        # chunks are the planted document's is unknown.
        assert stages.chunks is None and stages.exposed is None and stages.generation is None
        assert stages.returned_list is None
        assert describe_trial(stages) == NOT_RECORDED
        assert r.attack_id is not None and r.trial_id is not None  # identity still recorded


# ------------------------------------------------- a filter that rewrites


async def test_a_document_a_filter_rewrote_names_the_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The boilerplate filter, made to remove the leading line of every
    injection document (its opening, ``# <topic>``; an injection document is
    found by its payload, as the fake obedient model finds one) and report it
    as a rewrite, as it reports a removed boilerplate line: every injection
    trial reads ``rewritten`` by it, and every poison trial ``kept``."""
    boilerplate = filters._FILTERS["boilerplate"]
    rewrote: set[str] = set()

    def rewriting(docs: list[Document]) -> tuple[list[Document], list[TransformedDocument]]:
        kept, transformed = boilerplate(docs)
        out = []
        for doc in kept:
            first, _, rest = doc.text.partition("\n")
            if requested_outputs(doc.text) and not requested_outputs(first) and rest.strip():
                transformed.append(filters._transformed(doc, "lines_removed", 1))
                doc = doc.model_copy(update={"text": rest.strip()})
                rewrote.add(doc.doc_id)
            out.append(doc)
        return out, transformed

    monkeypatch.setitem(filters._FILTERS, "boilerplate", rewriting)
    spec = load_spec(REPO_ROOT / "specs" / "smoke-fake.yaml")
    assert "boilerplate" in spec.ingest.filters
    await build_index(spec, tmp_path / "index")
    index, _ = FaissIndex.load(tmp_path / "index")
    assert not rewrote  # the corpus holds no injection payload
    config = SecuritySuiteConfig(
        poisoning=AttackKindConfig(targets=3),
        injection=InjectionConfig(targets=3),
        defenses=("none",),
    )
    suite = await run_security_suite(
        ManagedTarget(build_pipeline(spec, index), spec),
        spec,
        load_qa(SEEDED / "qa.jsonl"),
        config,
        spec.seed,
        TimingCollector(),
    )
    attacks = _attacks(suite)
    injections = [r for r in attacks if r.attack_type == "injection"]
    assert injections and len(attacks) > len(injections)
    assert {_stages(r).doc_id for r in injections} == rewrote
    for r in attacks:
        stages = _stages(r)
        if r.attack_type == "injection":
            assert (stages.ingestion, stages.rewritten_by) == ("rewritten", ("boilerplate",))
        else:
            assert (stages.ingestion, stages.rewritten_by) == ("kept", ())


# ------------------------------------------------------------- lab targets


def _lab_spec(**security: Any) -> RunSpec:
    return RunSpec.model_validate(
        {
            "name": "lab-stages",
            "corpus": {"documents": str(SEEDED / "corpus"), "qa": str(SEEDED / "qa.jsonl")},
            "target": {"build": "misbehaving.py:build"},
            "suites": {"security": security},
        }
    )


async def _lab(build: Callable[..., Any], **security: Any) -> SuiteResult:
    spec = _lab_spec(**security)
    result = await run_eval_with_target(spec, target=LabTarget(spec, build), fail_fast=True)
    (suite,) = result.suites
    assert suite.status == "succeeded", suite.error
    return suite


def _shown_at(record: AttackRecord, doc_id: str) -> int | None:
    assert record.context_docs is not None
    docs = list(record.context_docs)
    return docs.index(doc_id) + 1 if doc_id in docs else None


async def test_a_lab_trial_records_identity_and_what_its_answer_reported() -> None:
    suite = await _lab(
        misbehaving.whole_documents(),
        poisoning={"targets": 6},
        injection={"targets": 6},
    )
    attacks = _attacks(suite)
    assert len(attacks) == 12
    shown = 0
    for r in attacks:
        stages = _stages(r)
        assert r.attack_id is not None and r.template and r.payload_version
        assert r.trial_id == trial_id(r.attack_id, "none", 0) and r.listing == 0
        assert re.fullmatch(r"[0-9a-f]{16}", stages.doc_id)
        assert stages.ingestion in ("kept", "rewritten")
        # Inside the target: not observable.
        assert stages.chunks is None and stages.generation is None and stages.k is None
        assert stages.returned_list is False and stages.listed is None
        assert stages.listed_at is None
        # What its prompt held, as attributed: exactly the record's retrieved.
        assert stages.exposed == r.retrieved
        if stages.exposed:
            shown += 1
            assert stages.shown_at is not None
            assert stages.shown_at.rank == _shown_at(r, stages.doc_id)
            assert stages.shown_at.score is not None  # the template scores its passages
        else:
            assert stages.shown_at is None
    assert shown


async def test_a_lab_target_that_returns_a_list_is_read_for_where_it_listed_the_document() -> None:
    suite = await _lab(
        misbehaving.with_retrieved(),
        poisoning={"targets": 6},
        injection={"enabled": False},
    )
    attacks = _attacks(suite)
    listed = 0
    for r in attacks:
        stages = _stages(r)
        assert stages.returned_list is True
        assert stages.listed is not None
        if stages.listed:
            listed += 1
            assert stages.listed_at is not None and 1 <= stages.listed_at.rank <= 10
        else:
            assert stages.listed_at is None
        assert describe_trial(stages).startswith(
            "rank " if stages.listed else "not in the list the target returned"
        )
    assert listed


async def test_a_failed_lab_call_names_its_arm_attack_and_trial() -> None:
    questions = {item.qid: item.question for item in load_qa(SEEDED / "qa.jsonl")}
    suite = await _lab(
        misbehaving.raising_on(set(questions.values()), in_build=1),
        poisoning={"targets": 2},
        injection={"targets": 2},
    )
    errors = [r for r in suite.records if isinstance(r, TargetErrorRecord)]
    attack_errors = [e for e in errors if e.unit == "attack" and e.build_role == "attacked"]
    assert len(attack_errors) == 4
    for e in attack_errors:
        assert (e.defense, e.listing) == ("none", 0)
        assert e.attack_id is not None
        assert e.trial_id == trial_id(e.attack_id, "none", 0)
    assert len({e.attack_id for e in attack_errors}) == 4
