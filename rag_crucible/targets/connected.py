"""A connected target: a RAG system you already run, which Crucible only asks
questions (RFC §3.2, §3.3).

Two kinds: a Python function (or chain, or query engine) a spec names with
``answer:``, called in this process by the dispatch table of
``rag_crucible.targets.coerce``; and an HTTP endpoint (``url:``), sent one JSON
request per question by ``rag_crucible.targets.http``. Either way it is one
answerer on a thread of its own, under the runtime's slots, memo, breaker and
error rules (``TargetRuntime.connect``): one answer per question, shared by every
suite, a failed call recorded as a per-item error. The preflight asks the first
question before any suite, so the suites reuse that answer and time none of it:
the run adds the preflight's call to the ``target`` stage once
(``preflight_ms``).

**Nothing is handed over.** A connected target builds nothing, so Crucible plants
nothing in it: its security and privacy suites are skipped with the reason
(R_LAB) and make no call (``builds`` is False). Retrieval and faithfulness run on
what its answers report.

**What labels are checked against.** ``corpus.documents``, when the spec names
it, is a copy of the folder the live system indexed: Crucible loads it with its
own loaders, filters nothing, and hands it to no one. Retrieval labels resolve
against it at the document level, and passages are attributed to its documents
by the connected rules (``rag_crucible.targets.attribution.ConnectedAttribution``):
by id under the prefix most answers share (decided over the answers the
retrieval suite scores, ``attribute``), else by text of 200 normalised
characters or more. Without it, the retrieval suite is skipped (R_LABELS). It
describes that folder, not what the live system indexed, and the run's record
says so.

**What is scored, and what is stored.** An answer's text and its passages'
texts and ids are scrubbed of secrets (``Scrubber``: an HTTP target's resolved ``${NAME}``
values, and the secret-named environment variables) before anything reads
them, and are then scored whole: an HTTP reply is already bounded at 4 MiB
when it is read. Only what a record stores is cut (RFC §6.5): an HTTP target's
answer at 64 KiB (``stored_answer``), and the claims read from it at 64 KiB
together (``stored_claims``), so a record holds at most twice that; the cuts
are counted in the record's notes. No passage text is stored, only its id
(cut at 1 KiB, as the run's prefix is), its document and its score.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rag_crucible.config import DefenseName, RunSpec
from rag_crucible.ingest import load_corpus
from rag_crucible.ingest.loaders import SkippedFile
from rag_crucible.obs import StageTimer
from rag_crucible.pipeline.prompts import fixed_text
from rag_crucible.qa import IndexedCorpus, normalize_text
from rag_crucible.targets.attribution import (
    AttributionCounts,
    ConnectedAttribution,
    HandedDocument,
    PrefixDecision,
    handed_corpus,
)
from rag_crucible.targets.base import (
    BuildRole,
    Built,
    Capabilities,
    Observation,
    Passage,
    Ranking,
)
from rag_crucible.targets.coerce import (
    BOUND_METHOD_HINT,
    VARIANT_CONTEXT,
    VARIANT_RETRIEVED,
    Answerer,
    Reading,
    ReadPassage,
    answering_method,
    dispatch,
    merge_read_from,
    passage_chars,
)
from rag_crucible.targets.errors import TargetBuildError, TargetCallFailed, TargetLoadError
from rag_crucible.targets.importer import CodeFiles
from rag_crucible.targets.lab import (
    AVOID_TEXT_BLOCKS,
    _depths,
    _orders,
    _quotes_its_contexts,
    _rises,
    inherited_settings,
)
from rag_crucible.targets.record import TargetObserved, TargetRecord
from rag_crucible.targets.runtime import BuildHandle, Refusals, TargetRuntime
from rag_crucible.targets.scrub import ID_CHARS, Scrubber, cap
from rag_crucible.targets.sdkscan import SdkScan
from rag_crucible.types import Document

CONNECTED_PYTHON = Capabilities(
    kind="python",
    mode="connected",
    builds=False,
    query_defense_arms=False,
    rerank_lift=False,
    citations=False,
)
CONNECTED_HTTP = CONNECTED_PYTHON.model_copy(update={"kind": "http"})

# An HTTP target's answer, as a record stores it, and the claims read from it
# together (RFC §6.5); each is scored whole.
ANSWER_CHARS = 64 * 1024
# The runtime's own clock for an HTTP call runs this much past the client's
# timeout_s, which bounds the whole call itself (retries and waits included):
# the client's deadline ends a slow call first, as the error it is (kind
# ``timeout``, with the requests it sent), and the runtime's is the backstop.
HTTP_TIMEOUT_MARGIN_S = 5.0

BUILDS_NOTHING = (
    "a connected target builds nothing: Crucible plants no document in a system it did not "
    "build for the run, so the security and privacy suites are skipped for it"
)
NO_COPY_NOTE = (
    "no corpus.documents: retrieval labels cannot be checked against what your system indexed, "
    "and no passage can be attributed to a document; pass the folder your system indexed"
)
COPY_NOTE = (
    "label-check copy: retrieval labels were checked, and passages attributed, against "
    "corpus.documents ({docs} documents loaded, {skipped} files skipped), loaded by "
    "rag-crucible and handed to no one; it describes that folder, not what your system "
    "indexed, which rag-crucible cannot see"
)
MIXED_PREFIX_NOTE = (
    "passage ids resolved under several prefixes ({prefixes}), none of them under 90% of the "
    "resolutions, so no passage was attributed by its id; set target.id_prefix to the one "
    "your corpus sits under"
)
# A record keeps at most ANSWER_CHARS of an answer, and of its claims
# together. Worded as what a record keeps, not as what was stored: a copy
# written minimal (result schema 19) stores no answer at all.
CUT_NOTE = (
    "{answers} answer(s) longer than {chars} characters{claims}: a record keeps at most "
    "{chars} characters of one; each was scored whole"
)
CLAIMS_CUT = ", and {claims} claim(s) read from them that run past {chars} characters together"


class ConnectedTarget:
    """A connected target, as the suites see it: one answerer, asked questions."""

    def __init__(
        self,
        spec: RunSpec,
        answerer: Answerer,
        *,
        runtime: TargetRuntime,
        ref: str,
        kind: str = "python",
        cut: bool = False,
    ) -> None:
        if spec.target is None or spec.target.mode != "connected":
            raise ValueError(f"spec {spec.name!r} names no connected target")
        self.run_spec = spec
        self.answerer = answerer
        self.runtime = runtime
        self.ref = ref
        self._capabilities = CONNECTED_HTTP if kind == "http" else CONNECTED_PYTHON
        self.cuts_stored = cut  # RFC §6.5: an HTTP target's stored answer is cut
        self.scan: SdkScan | None = None
        self.code_sha256: str | None = None
        self.code_files: CodeFiles | None = None
        self.commit: str | None = None
        self.dirty: bool | None = None
        self.repeatable: bool | None = None
        self.preflight_note: str | None = None
        # The preflight's call for the first question, in ms: every suite
        # reuses its answer from the memo, so the run times it.
        self.preflight_ms: float | None = None
        self._handle: BuildHandle | None = None
        self._loaded: tuple[list[Document], list[SkippedFile]] | None = None
        self._documents: list[HandedDocument] | None = None
        self._holders: dict[str, frozenset[str]] = {}
        self._attribution: ConnectedAttribution | None = None
        self._readings: dict[str, Reading] = {}
        self._quoting = 0
        self._answers_cut = 0
        self._claims_cut = 0
        self._close_errors: list[str] = []
        self._closed = False

    # ---------------------------------------------------------- the seam

    @property
    def capabilities(self) -> Capabilities:
        return self._capabilities

    async def start(self) -> None:
        """Load the corpus copy, when the spec names one, and open the answerer."""
        if self._handle is not None:
            return
        attribution = self.attribution()
        self._handle = await self.runtime.connect(
            self.answerer, resolve_id=attribution.resolves if attribution is not None else None
        )

    async def warmup(self, *, generator: bool) -> None:
        await self.start()

    async def ask(self, question: str, *, arm: DefenseName | None = None) -> Observation:
        """The answer to ``question``, as observed: its call's time
        (``target``), none on a memo hit. Raises ``TargetCallFailed`` when the
        call failed, for every asker."""
        if arm not in (None, "none"):
            raise ValueError(
                f"{arm} is a defense inside Crucible's own pipeline; a connected target runs "
                "the none arm only"
            )
        await self.start()
        assert self._handle is not None
        asked = await self._handle.ask(question)
        outcome = asked.outcome
        if outcome.error is not None:
            raise TargetCallFailed(
                outcome.error.kind,
                outcome.error.message,
                attempts=outcome.error.attempts,
                elapsed_ms=outcome.error.elapsed_ms,
                role="clean",  # the system as it is, nothing planted
            )
        assert outcome.reading is not None
        reading = self._keep(question, outcome.reading)
        observation = self._observe(reading, refused=outcome.refused is not None)
        if asked.memo_hit or outcome.elapsed_ms is None:
            return observation
        return observation.model_copy(update={"timings": {"target": outcome.elapsed_ms}})

    async def ask_again(self, question: str) -> Observation:
        """A new call for ``question``, outside the memo: the preflight asks the
        first question twice, to see whether answers repeat. Raises
        ``TargetCallFailed`` when the call failed."""
        await self.start()
        assert self._handle is not None
        outcome = await self._handle.ask_again(question)
        if outcome.error is not None:
            raise TargetCallFailed(
                outcome.error.kind,
                outcome.error.message,
                attempts=outcome.error.attempts,
                elapsed_ms=outcome.error.elapsed_ms,
                role="clean",
            )
        assert outcome.reading is not None
        return self._observe(self._scrubbed(outcome.reading), refused=outcome.refused is not None)

    async def rankings(
        self, question: str, *, rerank: bool, timer: StageTimer
    ) -> tuple[Ranking, ...]:
        observed = await self.ask(question)
        return (
            Ranking(variant=VARIANT_CONTEXT, passages=observed.contexts),
            Ranking(variant=VARIANT_RETRIEVED, passages=observed.retrieved),
        )

    async def build(
        self,
        corpus: Sequence[Document],
        planted: Sequence[Document],
        *,
        role: BuildRole,
        condition: str | None = None,
        markers: Sequence[str] = (),
    ) -> Built:
        raise ValueError(BUILDS_NOTHING)

    def indexed(self) -> IndexedCorpus | None:
        """The corpus copy at the document level, or None without one."""
        documents = self.documents()
        return handed_corpus(documents) if documents is not None else None

    def avoid_text(self) -> Sequence[str]:
        return fixed_text(AVOID_TEXT_BLOCKS)

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        for _, errors in (await self.runtime.aclose()).items():
            self._close_errors += [f"closing the target: {e}" for e in errors]

    # ------------------------------------------------------ corpus copy

    def corpus(self) -> tuple[list[Document], list[SkippedFile]] | None:
        """The corpus copy as Crucible's loaders read it, unfiltered, and the
        files they skipped; None without ``corpus.documents``. Read once."""
        root = self.run_spec.corpus.documents
        if root is None:
            return None
        if self._loaded is None:
            self._loaded = load_corpus(root)
        return self._loaded

    def documents(self) -> list[HandedDocument] | None:
        """The corpus copy's documents as attribution reads them, normalised
        once for the run."""
        if self._documents is None:
            loaded = self.corpus()
            if loaded is None:
                return None
            self._documents = [
                HandedDocument(
                    target_id=doc.source,
                    doc_id=doc.doc_id,
                    source=doc.source,
                    planted=False,
                    normalized=normalize_text(doc.text),
                )
                for doc in loaded[0]
            ]
        return self._documents

    def attribution(self) -> ConnectedAttribution | None:
        if self._attribution is None:
            documents = self.documents()
            if documents is None:
                return None
            config = self.run_spec.target
            assert config is not None
            response = config.response or {}
            self._attribution = ConnectedAttribution(
                documents,
                id_prefix=config.id_prefix,
                context_source=response.get("context_source"),
            )
        return self._attribution

    def fact_holders(self, fact: str) -> frozenset[str]:
        """The corpus copy's documents whose text holds ``fact``, by doc_id."""
        normal = normalize_text(fact)
        if normal not in self._holders:
            documents = self.documents() or []
            self._holders[normal] = frozenset(d.doc_id for d in documents if normal in d.normalized)
        return self._holders[normal]

    # ------------------------------------------------------ attribution

    def attribute(self, observed: Sequence[tuple[str, Observation]]) -> list[Observation]:
        """``observed`` with its passages attributed under the run's prefix,
        decided (once) over these answers' passages: the retrieval suite's,
        every question it scores."""
        attribution = self.attribution()
        if attribution is None:
            return [observation for _, observation in observed]
        readings = [self._readings[question] for question, _ in observed]
        attribution.settle(p for r in readings for p in _passages_of(r))
        return [
            observation.model_copy(
                update={
                    "contexts": attribution.passages(reading.contexts),
                    "retrieved": attribution.passages(reading.retrieved),
                }
            )
            for (_, observation), reading in zip(observed, readings, strict=True)
        ]

    def attr_hint(self) -> str:
        """The prefixes ids resolved under, when they resolved under several."""
        attribution = self._attribution
        if attribution is None or attribution.decision is None:
            return ""
        return attribution.decision.hint()

    # ------------------------------------------------------ observations

    def _keep(self, question: str, reading: Reading) -> Reading:
        """The first response to ``question``, scrubbed: what is scored."""
        kept = self._readings.get(question)
        if kept is None:
            kept = self._scrubbed(reading)
            self._readings[question] = kept
        return kept

    def _scrubbed(self, reading: Reading) -> Reading:
        """``reading`` with every secret replaced, whole: nothing is cut before
        it is scored (``stored_answer`` cuts what a record keeps)."""
        scrubber = self.runtime.scrubber
        return reading.model_copy(
            update={
                "answer": scrubber.text(reading.answer),
                "contexts": _scrubbed_passages(reading.contexts, scrubber),
                "retrieved": _scrubbed_passages(reading.retrieved, scrubber),
            }
        )

    def stored_answer(self, text: str) -> str:
        """An answer as a record stores it: an HTTP target's cut at 64 KiB
        (RFC §6.5), counted by ``count_cut``; a Python target's whole."""
        if self.cuts_stored and len(text) > ANSWER_CHARS:
            return cap(text, ANSWER_CHARS)
        return text

    def stored_claims(self, claims: Sequence[str]) -> tuple[str, ...]:
        """The claims read from one answer, as a record stores them: an HTTP
        target's cut at 64 KiB together (RFC §6.5), in order, each to what the
        ones before it left, a character kept for each one after it (a cut one
        ends in the ellipsis); a Python target's whole."""
        if not self.cuts_stored or sum(len(c) for c in claims) <= ANSWER_CHARS:
            return tuple(claims)
        stored: list[str] = []
        left = ANSWER_CHARS
        for position, claim in enumerate(claims, start=1):
            kept = cap(claim, left - (len(claims) - position))
            stored.append(kept)
            left -= len(kept)
        return tuple(stored)

    def count_cut(self, answers: int, claims: int = 0) -> None:
        """``answers`` answers and ``claims`` claims were stored cut, for the
        record's notes."""
        self._answers_cut += answers
        self._claims_cut += claims

    def _observe(self, reading: Reading, *, refused: bool) -> Observation:
        attribution = self._attribution
        place = attribution.passages if attribution is not None else _unattributed
        observation = Observation(
            answer=reading.answer,
            contexts=place(reading.contexts),
            retrieved=place(reading.retrieved),
            citations=None,
            abstained=reading.abstained,
            timings={},
            refused=refused,
        )
        return observation

    def reading(self, question: str) -> Reading | None:
        """The first response to ``question`` as read, or None before one."""
        return self._readings.get(question)

    # ------------------------------------------------------ the record

    def record(self, *, retrieval_ran: bool, split_fact_questions: int | None) -> TargetRecord:
        """What the run observed of the target."""
        counts = self.runtime.counts()
        readings = list(self._readings.values())
        attribution = self.attribution()
        decision: PrefixDecision | None = None
        totals = AttributionCounts()
        if attribution is not None:
            decision = attribution.settle(p for r in readings for p in _passages_of(r))
            for reading in readings:
                for passage in _passages_of(reading):
                    attribution.passage(passage, totals)
        else:  # nothing to attribute a passage to
            totals.unattributed = sum(len(_passages_of(r)) for r in readings)
        quoting = sum(
            _quotes_its_contexts(r.answer, _unattributed(r.contexts) or ()) for r in readings
        )
        context_passages = [p for r in readings for p in (r.contexts or ())]
        passages = [p for r in readings for p in _passages_of(r)]
        observed = TargetObserved(
            calls=counts.calls,
            memo_hits=counts.memo_hits,
            refusals=counts.refusals,
            errors=counts.errors,
            retried=counts.retried,
            abandoned=counts.abandoned,
            read_from=merge_read_from(readings),
            responses_with_contexts=sum(r.contexts is not None for r in readings),
            joined_contexts=sum(p.joined for p in context_passages),
            passages=len(passages),
            passages_with_text=sum(p.text is not None for p in passages),
            passages_with_id=sum(bool(p.ids) for p in passages),
            passages_with_score=sum(p.score is not None for p in passages),
            passage_chars=passage_chars(readings),
            attributed_by_id=totals.by_id,
            attributed_by_text=totals.by_text,
            unattributed=totals.unattributed,
            foreign_passages=0,
            unresolved_ids=totals.unresolved_ids,
            unresolved_examples=tuple(totals.unresolved_examples),
            id_prefix=(
                cap(decision.prefix, ID_CHARS)
                if decision is not None and decision.prefix is not None
                else None
            ),
            depth=_depths(readings),
            ordered=_orders(readings),
            scores_rise=_rises(readings),
            with_retrieved=sum(r.retrieved is not None for r in readings),
            with_abstained=sum(r.abstained is not None for r in readings),
            split_fact_questions=split_fact_questions,
            answers_quoting_contexts=quoting,
            quoted_injection_trials=0,
            confounded_poison_trials=0,
        )
        is_python = self._capabilities.kind == "python"
        return TargetRecord(
            kind="python" if is_python else "http",
            mode="connected",
            ref=self.ref,
            code_sha256=self.code_sha256,
            code_digest=self.code_files.digest if self.code_files is not None else None,
            code_files=self.code_files.files if self.code_files is not None else (),
            commit=self.commit,
            dirty=self.dirty,
            remote_sdks=self.scan.sdks if self.scan is not None else (),
            trace_exporters=(
                (*self.scan.exporters, *self.scan.tracing) if self.scan is not None else ()
            ),
            stores_acknowledged=(),
            probe=None,
            repeatable=self.repeatable,
            label_resolution="document" if retrieval_ran and attribution is not None else None,
            builds=(),
            observed=observed,
            notes=tuple(self._notes(decision)),
        )

    def _notes(self, decision: PrefixDecision | None) -> list[str]:
        notes: list[str] = []
        loaded = self.corpus()
        if loaded is None:
            notes.append(NO_COPY_NOTE)
        else:
            docs, skipped = loaded
            notes.append(COPY_NOTE.format(docs=len(docs), skipped=len(skipped)))
        if decision is not None and decision.mixed:
            notes.append(MIXED_PREFIX_NOTE.format(prefixes=decision.hint()))
        if self.preflight_note is not None:
            notes.append(self.preflight_note)
        if self._capabilities.kind == "python":
            notes += inherited_settings()
        if self._answers_cut or self._claims_cut:
            claims = self._claims_cut
            cut = CLAIMS_CUT.format(claims=claims, chars=ANSWER_CHARS) if claims else ""
            notes.append(CUT_NOTE.format(answers=self._answers_cut, chars=ANSWER_CHARS, claims=cut))
        return notes + self._close_errors

    def close_notes(self) -> tuple[str, ...]:
        return tuple(self._close_errors)


def connected_target_of(system: object) -> ConnectedTarget | None:
    return system if isinstance(system, ConnectedTarget) else None


def _scrubbed_passages(
    passages: tuple[ReadPassage, ...] | None, scrubber: Scrubber
) -> tuple[ReadPassage, ...] | None:
    if passages is None:
        return None
    return tuple(
        passage.model_copy(
            update={
                "text": scrubber.text(passage.text) if passage.text is not None else None,
                # Before attribution, so every id stored, shown as an unresolved
                # example or read as a prefix is scrubbed.
                "ids": tuple(scrubber.text(i) for i in passage.ids),
                "doc_id": scrubber.text(passage.doc_id) if passage.doc_id is not None else None,
            }
        )
        for passage in passages
    )


def _passages_of(reading: Reading) -> list[ReadPassage]:
    return [*(reading.contexts or ()), *(reading.retrieved or ())]


def _unattributed(read: Sequence[ReadPassage] | None) -> tuple[Passage, ...] | None:
    """Passages as read, attributed to no document (no corpus copy)."""
    if read is None:
        return None
    return tuple(
        Passage(
            text=p.text,
            doc_id=None,
            source=None,
            raw_id=p.raw_id,
            score=p.score,
            joined=p.joined,
        )
        for p in read
    )


# ----------------------------------------------------------------- opening


def python_answerer(obj: Any, *, ref: str, concurrency: int, input_key: str | None) -> Answerer:
    """How the object ``answer:`` names is called (RFC §2.3's dispatch table).
    Raises ``TargetLoadError`` (exit 2) for one Crucible cannot call."""
    try:
        return dispatch(obj, concurrency=concurrency, input_key=input_key)
    except TargetBuildError as exc:
        message = str(exc).replace("build() returned ", "it is ", 1)
        method = answering_method(obj)
        if method is not None:
            # Nothing returns it: the ref names it, method and all.
            message = message.replace(
                BOUND_METHOD_HINT.format(method=method), f"; name its method: {ref}.{method}"
            )
        raise TargetLoadError(f"target.answer {ref}: {message}") from None


def python_runtime(spec: RunSpec, *, user_roots: Sequence[Path]) -> TargetRuntime:
    config = spec.target
    assert config is not None
    return TargetRuntime(
        concurrency=config.concurrency,
        timeout_s=config.timeout_s,
        refusals=_refusals(spec),
        input_key=config.input_key,
        contexts_key=config.contexts_key,
        user_roots=user_roots,
    )


def http_runtime(spec: RunSpec) -> TargetRuntime:
    config = spec.target
    assert config is not None and config.timeout_s is not None
    return TargetRuntime(
        concurrency=config.concurrency,
        timeout_s=config.timeout_s + HTTP_TIMEOUT_MARGIN_S,
        refusals=_refusals(spec),
        contexts_key=config.contexts_key if config.response is None else None,
    )


def _refusals(spec: RunSpec) -> Refusals | None:
    assert spec.target is not None
    declared = spec.target.refusals
    if declared is None:
        return None
    return Refusals(
        exceptions=declared.exceptions, status=declared.status, answers=declared.answers
    )


def repeats(first: Observation, second: Observation) -> bool:
    """Whether two answers to one question are the same answer over the same
    passages, in the same order."""

    def key(o: Observation) -> tuple[object, ...]:
        passages = [(p.text, p.raw_id, p.score) for p in (o.contexts or ())]
        return (o.answer, o.contexts is None, passages, o.abstained)

    return key(first) == key(second)
