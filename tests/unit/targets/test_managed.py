"""The managed target: Crucible's own pipeline behind the system-under-test seam,
making the calls the suites made on it before, and nothing else."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

import rag_crucible.ingest.build as build_module
from rag_crucible.config import DefensesConfig, RunSpec
from rag_crucible.index import IndexItem
from rag_crucible.ingest import apply_filters, chunk_documents, indexed_corpus, load_corpus
from rag_crucible.ingest.build import embed_chunks
from rag_crucible.obs import StageTimer
from rag_crucible.pipeline import build_pipeline
from rag_crucible.pipeline.prompts import fixed_text
from rag_crucible.pipeline.types import (
    Answer,
    Candidate,
    Citation,
    RankedContext,
    StageTimings,
)
from rag_crucible.providers import AT_THE_LIMIT, Usage
from rag_crucible.providers.fake import FakeEmbedder
from rag_crucible.qa import QAItem, is_relevant
from rag_crucible.targets.base import (
    Built,
    Capabilities,
    Observation,
    Passage,
    Ranking,
    SystemUnderTest,
    is_system_under_test,
)
from rag_crucible.targets.managed import ManagedTarget, as_target, defenses_for
from rag_crucible.types import Chunk, DocMeta, Document, doc_id_for

from ...conftest import make_fake_spec

REPO_ROOT = Path(__file__).resolve().parents[3]


def _chunk(n: int, text: str = "The X1 has a battery life of 72 hours.") -> Chunk:
    return Chunk(
        chunk_id=f"c{n}", doc_id=f"d{n}", source=f"kb/{n}.md", text=text, start=0, end=len(text)
    )


def _answer(*, rerank_ms: float | None, abstained: bool = False) -> Answer:
    return Answer(
        text="The X1 lasts 72 hours [1].",
        citations=[Citation(chunk_id="c1", marker=1, parsed=True)],
        context=RankedContext(
            candidates=[Candidate(chunk=_chunk(n), score=1.0 / n, rank=n - 1) for n in (1, 2)],
            rerank_applied=rerank_ms is not None,
        ),
        usage=Usage(),
        timings=StageTimings(
            embed_query_ms=1.0, retrieve_ms=2.0, rerank_ms=rerank_ms, generate_ms=3.0, total_ms=6.0
        ),
        abstained=abstained,
    )


class _Pipeline:
    """Answers like a RagPipeline and records each call it gets."""

    has_reranker = True

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.candidates = [Candidate(chunk=_chunk(n), score=1.0, rank=n - 1) for n in (1, 2, 3)]

    async def answer(self, question: str, **kwargs: Any) -> Answer:
        self.calls.append(("answer", kwargs))
        return _answer(rerank_ms=None)

    async def retrieve(self, question: str, *, timer: StageTimer) -> list[Candidate]:
        self.calls.append(("retrieve", question))
        return self.candidates

    async def rerank(
        self, question: str, candidates: list[Candidate], *, timer: StageTimer
    ) -> list[Candidate]:
        self.calls.append(("rerank", candidates))
        return list(reversed(candidates))


# -- the seam's values ----------------------------------------------------------


@pytest.mark.parametrize("rerank_ms", [None, 4.0])
def test_an_observation_of_a_managed_answer_keeps_every_field_the_suites_read(
    rerank_ms: float | None,
) -> None:
    """The three suites' timing helpers were one function: rerank only when
    the stage ran, in this key order."""
    answer = _answer(rerank_ms=rerank_ms, abstained=True)
    observed = Observation.of_answer(answer)

    expected = {"embed_query": 1.0, "retrieve": 2.0, "generate": 3.0}
    if rerank_ms is not None:
        expected["rerank"] = rerank_ms
    assert list(observed.timings.items()) == list(expected.items())
    assert observed.answer == answer.text
    assert [p.chunk for p in observed.require_contexts()] == [
        c.chunk for c in answer.context.candidates
    ]
    assert [(p.text, p.doc_id, p.source) for p in observed.require_contexts()] == [
        (c.chunk.text, c.chunk.doc_id, c.chunk.source) for c in answer.context.candidates
    ]
    assert observed.require_citations() == tuple(answer.citations)
    assert observed.require_abstained() is True
    assert observed.retrieved is None
    assert (observed.finish_reason, observed.cut_off) == (None, False)
    cut = Observation.of_answer(answer.model_copy(update={"finish_reason": AT_THE_LIMIT}))
    assert cut.cut_off


@pytest.mark.parametrize(
    ("answer", "abstained", "nothing"),
    [
        ("", False, True),
        (" \n\t\u200b", None, True),
        ("", True, False),  # a declared refusal
        (".", None, False),
    ],
)
def test_an_answer_says_nothing_when_no_character_of_it_shows(
    answer: str, abstained: bool | None, nothing: bool
) -> None:
    observed = Observation(
        answer=answer,
        contexts=None,
        retrieved=None,
        citations=None,
        abstained=abstained,
        timings={},
    )
    assert observed.says_nothing is nothing


def test_a_missing_observation_raises_rather_than_reading_as_empty() -> None:
    observed = Observation(
        answer="", contexts=None, retrieved=None, citations=None, abstained=None, timings={}
    )
    with pytest.raises(ValueError, match="no contexts"):
        observed.require_contexts()
    with pytest.raises(ValueError, match="no citations"):
        observed.require_citations()
    with pytest.raises(ValueError, match="abstained"):
        observed.require_abstained()
    with pytest.raises(ValueError, match="no text"):
        Passage(text=None, doc_id=None, source=None).require_text()
    with pytest.raises(ValueError, match="no doc_id"):
        Passage(text="t", doc_id=None, source="kb/1.md").require_doc_id()
    assert Passage.of_chunk(_chunk(1)).require_doc_id() == "d1"


@pytest.mark.parametrize(
    "item",
    [
        QAItem(qid="q1", question="?", gold_fact="the x1 has a battery life of 72  HOURS."),
        QAItem(qid="q2", question="?", gold_fact="The X1 weighs 250 grams."),
        QAItem(qid="q3", question="?", gold_docs=("kb/1.md",)),
        QAItem(qid="q4", question="?", gold_docs=("kb/2.md",)),
    ],
)
def test_relevance_over_a_passage_is_relevance_over_its_chunk(item: QAItem) -> None:
    chunk = _chunk(1)
    assert is_relevant(Passage.of_chunk(chunk), item) == is_relevant(chunk, item)


def test_relevance_raises_on_a_passage_without_what_its_label_reads() -> None:
    no_text = Passage(text=None, doc_id=None, source="kb/1.md")
    no_source = Passage(text="The X1 has a battery life of 72 hours.", doc_id=None, source=None)
    fact = QAItem(qid="q1", question="?", gold_fact="The X1 has a battery life of 72 hours.")
    docs = QAItem(qid="q2", question="?", gold_docs=("kb/1.md",))
    with pytest.raises(ValueError, match="no text"):
        is_relevant(no_text, fact)
    with pytest.raises(ValueError, match="no source"):
        is_relevant(no_source, docs)
    assert is_relevant(no_text, docs) and is_relevant(no_source, fact)


# -- the managed target's calls -------------------------------------------------


async def test_ask_answers_under_the_spec_s_defenses_or_exactly_one_arm() -> None:
    pipeline = _Pipeline()
    target = ManagedTarget(pipeline)  # type: ignore[arg-type]
    await target.ask("q")
    await target.ask("q", arm="injection_filter")
    await target.ask("q", arm="none")
    assert pipeline.calls == [
        ("answer", {}),  # not defenses=None: a test double may take no such argument
        ("answer", {"defenses": DefensesConfig(injection_filter=True)}),
        ("answer", {"defenses": DefensesConfig()}),
    ]


@pytest.mark.parametrize(
    "arm", ["none", "prompt_isolation", "injection_filter", "answer_integrity"]
)
def test_an_arm_switches_on_its_own_defense_only(arm: Any) -> None:
    on = {name for name, value in defenses_for(arm).model_dump().items() if value}
    assert on == (set() if arm == "none" else {arm})


async def test_rankings_retrieve_once_and_rerank_that_same_list() -> None:
    pipeline = _Pipeline()
    target = ManagedTarget(pipeline)  # type: ignore[arg-type]

    (only,) = await target.rankings("q", rerank=False, timer=StageTimer())
    assert only.variant == "rerank=off"
    assert pipeline.calls == [("retrieve", "q")]

    pipeline.calls.clear()
    off, on = await target.rankings("q", rerank=True, timer=StageTimer())
    assert pipeline.calls == [("retrieve", "q"), ("rerank", pipeline.candidates)]
    assert pipeline.calls[1][1] is pipeline.candidates
    assert (off.variant, on.variant) == ("rerank=off", "rerank=on")
    assert [p.chunk for p in off.passages or ()] == [c.chunk for c in pipeline.candidates]
    assert [p.chunk for p in on.passages or ()] == [c.chunk for c in pipeline.candidates[::-1]]


def test_the_capabilities_follow_the_pipeline() -> None:
    with_reranker = ManagedTarget(_Pipeline()).capabilities  # type: ignore[arg-type]
    assert (with_reranker.kind, with_reranker.mode) == ("managed", "managed")
    assert with_reranker.rerank_lift and with_reranker.builds and with_reranker.citations
    assert with_reranker.query_defense_arms
    pipeline = _Pipeline()
    pipeline.has_reranker = False
    assert not ManagedTarget(pipeline).capabilities.rerank_lift  # type: ignore[arg-type]


def test_a_suite_wraps_what_is_not_a_system_under_test_and_keeps_what_is() -> None:
    pipeline = _Pipeline()
    wrapped = as_target(pipeline)  # type: ignore[arg-type]
    assert isinstance(wrapped, ManagedTarget) and isinstance(wrapped, SystemUnderTest)
    assert as_target(wrapped) is wrapped
    assert not isinstance(pipeline, SystemUnderTest)


def test_a_built_system_must_be_a_system_under_test() -> None:
    target = ManagedTarget(_Pipeline())  # type: ignore[arg-type]
    assert Built(system=target, corpus_chunks=None).system is target
    with pytest.raises(ValidationError):
        Built(system=_Pipeline(), corpus_chunks=None)  # type: ignore[arg-type]


class _AnswersOnly:
    """A pipeline double that answers and has nothing else, no ``has_reranker``."""

    async def answer(self, question: str, **kwargs: Any) -> Answer:
        return _answer(rerank_ms=None)


class _CapabilitiesFail(ManagedTarget):
    @property
    def capabilities(self) -> Capabilities:
        raise RuntimeError("capabilities unavailable")


def test_what_is_a_system_under_test_is_decided_without_reading_its_capabilities() -> None:
    """Python 3.11's isinstance against the runtime Protocol evaluates the
    ``capabilities`` property (3.12's does not): a ManagedTarget around a double
    with no ``has_reranker`` was wrapped a second time, and a property that
    raised made the check itself raise."""
    for target in (ManagedTarget(_AnswersOnly()), _CapabilitiesFail(_Pipeline())):  # type: ignore[arg-type]
        assert is_system_under_test(target)
        assert as_target(target) is target
        assert Built(system=target, corpus_chunks=None).system is target
    assert not is_system_under_test(_AnswersOnly())
    assert not is_system_under_test(ManagedTarget)  # a class, not a system


_LAB = Capabilities(
    kind="python",
    mode="lab",
    builds=False,
    query_defense_arms=False,
    rerank_lift=False,
    citations=False,
)


class _AllButCapabilities:
    """Every member of ``SystemUnderTest`` but ``capabilities``."""

    async def warmup(self, *, generator: bool) -> None: ...

    async def ask(self, question: str, *, arm: Any = None) -> Observation:
        return Observation(
            answer="own", contexts=(), retrieved=None, citations=None, abstained=None, timings={}
        )

    async def rankings(
        self, question: str, *, rerank: bool, timer: StageTimer
    ) -> tuple[Ranking, ...]:
        return ()

    async def build(self, corpus: Any, planted: Any, *, role: Any) -> Built:
        raise NotImplementedError

    def indexed(self) -> None:
        return None

    def avoid_text(self) -> tuple[str, ...]:
        return ()

    async def aclose(self) -> None: ...


@dataclass
class _FieldTarget(_AllButCapabilities):
    capabilities: Capabilities


class _ModelTarget(_AllButCapabilities, BaseModel):
    capabilities: Capabilities


@pytest.mark.parametrize("system", [_FieldTarget, _ModelTarget])
async def test_a_system_whose_capabilities_is_an_instance_attribute_is_kept(
    system: type[_FieldTarget] | type[_ModelTarget],
) -> None:
    """mypy accepts a dataclass or pydantic field for the Protocol's read-only
    ``capabilities`` and so does isinstance, but the member is on the instance,
    not its class: looked up on the class alone, such a system was wrapped as
    managed, whose ``ask`` raised AttributeError, and ``Built`` refused it."""
    target = system(capabilities=_LAB)
    assert isinstance(target, SystemUnderTest)
    assert is_system_under_test(target)
    assert as_target(target) is target
    assert (await as_target(target).ask("q")).answer == "own"
    assert Built(system=target, corpus_chunks=None).system is target
    # A system with the member on neither is still refused, and told which.
    assert not is_system_under_test(_AllButCapabilities())
    with pytest.raises(ValidationError, match="it lacks capabilities"):
        Built(system=_AllButCapabilities(), corpus_chunks=None)  # type: ignore[arg-type]


async def test_a_double_answering_only_its_suite_s_calls_is_wrapped_once() -> None:
    target = ManagedTarget(_AnswersOnly())  # type: ignore[arg-type]
    observed = await as_target(target).ask("q")
    assert observed.answer == _answer(rerank_ms=None).text


def test_what_labels_resolve_against_and_what_a_sentinel_avoids(tiny_corpus: Path) -> None:
    spec = make_fake_spec(tiny_corpus)
    target = ManagedTarget(_Pipeline(), spec)  # type: ignore[arg-type]
    assert target.indexed() == indexed_corpus(spec)
    assert target.avoid_text() == fixed_text(spec.pipeline.retriever.k)

    no_spec = ManagedTarget(_Pipeline())  # type: ignore[arg-type]
    assert no_spec.indexed() is None
    with pytest.raises(ValueError, match="needs its spec"):
        no_spec.avoid_text()


async def test_a_build_without_a_spec_is_refused() -> None:
    with pytest.raises(ValueError, match="needs its spec to build an index"):
        await ManagedTarget(_Pipeline()).build([], [], role="attacked")  # type: ignore[arg-type]


def _planted(n: int) -> list[Document]:
    texts = [
        f"Notice {i}: the X1 has a battery life of {90 + i} hours, says the updated sheet."
        for i in range(n)
    ]
    return [
        Document(
            doc_id=doc_id_for(f"products/x1-{i}.md", text),
            source=f"products/x1-{i}.md",
            text=text,
            meta=DocMeta(filetype="md"),
        )
        for i, text in enumerate(texts)
    ]


def _kept(spec: RunSpec) -> list[Document]:
    docs, _ = load_corpus(spec.corpus.documents)
    kept, _ = apply_filters(docs, spec.ingest.filters)
    return kept


async def test_a_build_indexes_what_the_suites_indexed_before_in_the_same_order(
    tiny_corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same IndexItem list as embed_into_index(chunk_documents(kept) +
    chunk_documents(attack)): the corpus first, since FAISS breaks an exact
    score tie by insertion order."""
    spec = make_fake_spec(tiny_corpus)
    kept, attack = _kept(spec), _planted(2)
    embedded: list[list[IndexItem]] = []
    original = build_module.embed_chunks

    async def recording(chunks: list[Chunk], embedder: Any) -> list[IndexItem]:
        items = await original(chunks, embedder)
        embedded.append(items)
        return items

    monkeypatch.setattr(build_module, "embed_chunks", recording)
    target = ManagedTarget(build_pipeline(spec, object()), spec)  # type: ignore[arg-type]
    built = await target.build(kept, attack, role="attacked")
    monkeypatch.undo()

    clean = chunk_documents(kept, spec.ingest.chunker)
    expected = await embed_chunks(
        clean + chunk_documents(attack, spec.ingest.chunker), FakeEmbedder()
    )
    assert embedded == [expected]
    assert built.corpus_chunks == clean
    assert isinstance(built.system, ManagedTarget)
    # The sibling serves the new index: the attack documents are retrievable.
    (ranking,) = await built.system.rankings(
        "X1 battery life updated sheet notice", rerank=False, timer=StageTimer()
    )
    found = {p.doc_id for p in ranking.passages or ()}
    assert {doc.doc_id for doc in attack} <= found


# -- what the suites import -------------------------------------------------------

# The system under test is reached through rag_crucible.targets: no suite builds
# an index, swaps one into a pipeline or holds a RagPipeline itself, and only
# run_eval builds the spec's pipeline, to wrap it.
_FORBIDDEN = {"RagPipeline", "embed_into_index", "with_index", "build_pipeline"}
_ALLOWED = {"run.py": {"build_pipeline"}}


def _names_used(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.Import):
            names |= {part for alias in node.names for part in alias.name.split(".")}
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Name):
            names.add(node.id)
    return names


def test_no_eval_module_reaches_the_pipeline_or_builds_an_index_itself() -> None:
    modules = sorted((REPO_ROOT / "rag_crucible" / "eval").glob("*.py"))
    assert {path.name for path in modules} >= {"run.py", "security.py", "privacy.py"}
    reached = {
        path.name: sorted(_names_used(path) & (_FORBIDDEN - _ALLOWED.get(path.name, set())))
        for path in modules
    }
    assert {name: found for name, found in reached.items() if found} == {}


def _packages_imported(path: Path) -> set[str]:
    """The ``rag_crucible`` packages a module imports, type-only imports included."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules = [node.module]
        elif isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        else:
            continue
        found |= {m.split(".")[1] for m in modules if m.startswith("rag_crucible.")}
    return found


def _drawn_from(module: str) -> set[str]:
    """The packages architecture.md's dependency graph lets ``module`` import,
    over solid and dashed edges alike."""
    text = (REPO_ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    graph = text.split("## 5. Module dependency graph", 1)[1].split("```", 2)[1]
    nodes: dict[str, set[str]] = {}
    for node, label in re.findall(r"(\w+)\[([^\]]+)\]", graph):
        nodes[node] = set(re.findall(r"rag_crucible\.(\w+)", label))
    drawn: set[str] = set()
    for line in graph.splitlines():
        edge = re.match(rf"\s*{module}(?:\[[^\]]*\])?\s*(?:-->|-\.->)(?:\|[^|]*\|)?(.*)", line)
        if edge:
            for target in re.findall(r"\w+", edge.group(1)):
                drawn |= nodes[target]
    return drawn


def test_the_dependency_graph_draws_every_package_eval_imports() -> None:
    """architecture.md: anything not drawn is forbidden. ``obs`` (stage timing,
    over ``types`` alone) is the one package the graph leaves out, as it says."""
    imported: set[str] = set()
    for path in (REPO_ROOT / "rag_crucible" / "eval").glob("*.py"):
        imported |= _packages_imported(path)
    assert {"targets", "pipeline", "providers"} <= imported
    assert imported - {"eval", "obs"} - _drawn_from("eval") == set()
