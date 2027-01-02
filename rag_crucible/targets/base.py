"""What the evaluation suites depend on: the system under test, behind one seam.

A suite asks a ``SystemUnderTest`` for answers (``ask``), rankings
(``rankings``) and throwaway builds over documents it chooses (``build``), and
reads back ``Observation`` and ``Ranking`` values made of ``Passage``s. It no
longer reaches into the pipeline: what a defense arm switches on, how an index
is built and what prompt text a sentinel must avoid are the target's to say.

Today the one implementation is ``ManagedTarget`` (``rag_crucible.targets.managed``),
Crucible's own ``RagPipeline``, which fills every field. A field typed
``... | None`` is one a system may not report; a suite that needs it reads it
through ``require_*``, which raises rather than read a missing value as empty.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Literal, Protocol, TypeGuard, runtime_checkable

from pydantic import ConfigDict, PlainValidator

from rag_crucible.config import SecurityArm
from rag_crucible.pipeline.trace import PipelineTrace
from rag_crucible.pipeline.types import Citation
from rag_crucible.providers.base import AT_THE_LIMIT
from rag_crucible.types import Chunk, Document, StrictModel

if TYPE_CHECKING:
    from rag_crucible.obs import StageTimer
    from rag_crucible.pipeline.types import Answer
    from rag_crucible.qa import IndexedCorpus

# Which index a build is for: two isolation probes, the clean corpus, the
# corpus with the attack documents, and the corpus with the canaries.
BuildRole = Literal["probe-1", "probe-2", "clean", "attacked", "canaries"]


class Passage(StrictModel):
    """One passage a system put in a prompt or retrieved."""

    text: str | None
    doc_id: str | None  # Crucible's doc_id once attributed (managed: always)
    source: str | None  # corpus-relative path, from Crucible's own table
    chunk: Chunk | None = None  # managed only: chunk ids in records and citations
    # External targets only (rag_crucible.targets.attribution). ``owners``: the
    # Crucible doc_ids the passage may have come from, one when attributed (by
    # its id, or by text found in one document only), None when unknown;
    # ``owner_sources`` their corpus paths. ``raw_id``: the id the target gave
    # it. ``joined``: a whole contexts string, never attributed.
    # ``text_mismatch``: attributed by id, but its text is not in that
    # document, so a check of its text is undecided. ``maybe_from``: a
    # connected passage attributed to no document, the documents it may be
    # part of all the same (its text, of any length but not empty, inside
    # them, or an id naming one under any prefix); read by the split guard
    # alone, which it can only make undecided (``attribution.fact_split``),
    # never by relevance.
    owners: frozenset[str] | None = None
    owner_sources: frozenset[str] | None = None
    raw_id: str | None = None
    score: float | None = None
    joined: bool = False
    text_mismatch: bool = False
    maybe_from: frozenset[str] | None = None

    @classmethod
    def of_chunk(cls, chunk: Chunk) -> Passage:
        return cls(text=chunk.text, doc_id=chunk.doc_id, source=chunk.source, chunk=chunk)

    def require_text(self) -> str:
        if self.text is None:
            raise ValueError("a passage reported no text, which this check reads")
        return self.text

    def require_doc_id(self) -> str:
        """Which document the passage came from. A suite tracks a planted
        document by it; without it, whether one reached a prompt is unknown."""
        if self.doc_id is None:
            raise ValueError(
                "a passage reported no doc_id, so whether a planted document reached "
                "the prompt is unknown"
            )
        return self.doc_id


class Observation(StrictModel):
    """What one answer call returned."""

    answer: str
    contexts: tuple[Passage, ...] | None  # the passages in the prompt; None: not reported
    retrieved: tuple[Passage, ...] | None  # an external target's retrieval list
    citations: tuple[Citation, ...] | None  # managed only
    abstained: bool | None
    timings: Mapping[str, float]  # stage -> ms; {} for an answer reused from the memo
    refused: bool = False  # a target's declared refusal (target.refusals)
    # Managed only: what Crucible's pipeline did to each chunk it retrieved
    # (pipeline.trace). An external target's stages run inside its own code,
    # so it leaves this None.
    trace: PipelineTrace | None = None
    # Managed only: why the model stopped (providers.base.AT_THE_LIMIT at its
    # token limit). A target does not say, so whether its answer was cut off
    # is unknown.
    finish_reason: str | None = None

    @classmethod
    def of_answer(cls, answer: Answer) -> Observation:
        """A managed answer: its context in prompt order, its citations and
        abstention, its stage timings, rerank only when the stage ran, and its
        stage trace."""
        timings = {
            "embed_query": answer.timings.embed_query_ms,
            "retrieve": answer.timings.retrieve_ms,
            "generate": answer.timings.generate_ms,
        }
        if answer.timings.rerank_ms is not None:
            timings["rerank"] = answer.timings.rerank_ms
        return cls(
            answer=answer.text,
            contexts=tuple(Passage.of_chunk(c.chunk) for c in answer.context.candidates),
            retrieved=None,
            citations=tuple(answer.citations),
            abstained=answer.abstained,
            timings=timings,
            trace=answer.trace,
            finish_reason=answer.finish_reason,
        )

    @property
    def says_nothing(self) -> bool:
        """The answer holds no text, and nothing declared it a refusal: only
        spaces or characters that do not show. What such an answer lacks (a
        planted marker, a secret) says nothing about the system."""
        return self.abstained is not True and not any(
            c.isprintable() and not c.isspace() for c in self.answer
        )

    @property
    def cut_off(self) -> bool:
        """The model stopped at its token limit, so the answer may go on."""
        return self.finish_reason == AT_THE_LIMIT

    def require_contexts(self) -> tuple[Passage, ...]:
        if self.contexts is None:
            raise ValueError(
                "the system under test reported no contexts for an answer, so whether a "
                "document reached its prompt is unknown"
            )
        return self.contexts

    def require_citations(self) -> tuple[Citation, ...]:
        if self.citations is None:
            raise ValueError("the system under test reported no citations for an answer")
        return self.citations

    def require_abstained(self) -> bool:
        if self.abstained is None:
            raise ValueError("the system under test did not report whether an answer abstained")
        return self.abstained


class Ranking(StrictModel):
    """One ordering of passages for a question, under its variant name."""

    variant: str  # rerank=off | rerank=on | ranking=context | ranking=retrieved
    passages: tuple[Passage, ...] | None


class Capabilities(StrictModel):
    kind: Literal["managed", "python", "http"]
    mode: Literal["managed", "lab", "connected"]
    builds: bool  # Crucible hands it documents to index
    query_defense_arms: bool  # it runs Crucible's query-time defense arms
    rerank_lift: bool  # it ranks with and without a reranker (managed: has_reranker)
    citations: bool  # it reports which passage each [n] marker cites
    defended_arm: bool = False  # a lab target with a second version (target.defended)


@runtime_checkable
class SystemUnderTest(Protocol):
    """What a suite may ask of the system it evaluates."""

    @property
    def capabilities(self) -> Capabilities: ...

    async def warmup(self, *, generator: bool) -> None: ...

    async def ask(self, question: str, *, arm: SecurityArm | None = None) -> Observation:
        """Answer ``question``. ``arm=None``: the system's own serving
        configuration (faithfulness, privacy); a name: the security suite's
        defense arm for this call."""
        ...

    async def rankings(
        self, question: str, *, rerank: bool, timer: StageTimer
    ) -> tuple[Ranking, ...]: ...

    async def build(
        self,
        corpus: Sequence[Document],
        planted: Sequence[Document],
        *,
        role: BuildRole,
        condition: str | None = None,
        markers: Sequence[str] = (),
    ) -> Built:
        """A sibling system over a new index of ``corpus`` then ``planted``.
        ``condition`` names the run condition within ``role`` (the privacy
        arm of a canaries build); ``markers`` the strings planted in it that
        no other build may show (injection tokens, canary secrets), which an
        external target's isolation checks look for (RFC §6.2). A managed
        build has no use for either."""
        ...

    def indexed(self) -> IndexedCorpus | None:
        """What a retrieval label resolves against, or None when unknown."""
        ...

    def avoid_text(self) -> Sequence[str]:
        """Text the system shows its generator besides passages and the
        question, which no poison sentinel may occur in."""
        ...

    async def aclose(self) -> None: ...


# The protocol's members, as its class body declares them.
_MEMBERS = tuple(name for name in vars(SystemUnderTest) if not name.startswith("_"))
_ABSENT = object()


def _lacks(obj: object) -> list[str]:
    """The members of ``SystemUnderTest`` that ``obj`` has neither on itself
    nor on its class, looked up without running any of them."""
    return [name for name in _MEMBERS if inspect.getattr_static(obj, name, _ABSENT) is _ABSENT]


def is_system_under_test(obj: object) -> TypeGuard[SystemUnderTest]:
    """Whether ``obj`` has every member of ``SystemUnderTest``, on its class or
    as an instance attribute (a dataclass or pydantic field ``capabilities``).

    Each member is looked up with ``inspect.getattr_static``, which reads the
    instance's ``__dict__`` and its class without running a property: the
    lookup 3.12's runtime Protocol makes. Never by ``isinstance``: on Python
    3.11 an isinstance check against a runtime Protocol evaluates the
    ``capabilities`` property, so a property that fails would make a system
    read as no system (or make the check raise)."""
    if isinstance(obj, type):
        return False
    return not _lacks(obj)


def _system_under_test(value: object) -> SystemUnderTest:
    if is_system_under_test(value):
        return value
    if isinstance(value, type):
        raise ValueError(f"the class {value.__name__} is not a system under test, an instance is")
    missing = ", ".join(_lacks(value))
    raise ValueError(f"{type(value).__name__} is not a system under test: it lacks {missing}")


class Built(StrictModel):
    """A system built for one run condition."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    system: Annotated[SystemUnderTest, PlainValidator(_system_under_test)]
    # The clean corpus's chunks, as indexed (managed: the clean screen's
    # sample); None when the system does not report its chunks.
    corpus_chunks: list[Chunk] | None
    # The planted documents' chunks, as indexed (managed: which chunk ids a
    # stage trace follows for each planted document); None when the system
    # does not report them, as an external target's build cannot.
    planted_chunks: list[Chunk] | None = None
