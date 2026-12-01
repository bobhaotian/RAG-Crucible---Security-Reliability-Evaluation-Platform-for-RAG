"""A lab target: your own ``build(documents)`` as the system under test (RFC §5).

Crucible hands ``build`` the documents of each run condition and asks what it
returns questions: the clean corpus (retrieval, faithfulness and the security
suite's clean control), the corpus with the planted attack documents, and the
corpus with the synthetic canaries, one build per privacy arm. Every suite
runs on your chunking, embedding, retrieval, prompt and model.

**What a build receives** (§5.1-§5.2): one ``LabDocuments``, a tuple of
``Document(id, text)`` sorted by id, so corpus and planted documents
interleave by hash and nothing in the order says which were planted. An id is
``sha256("rag-crucible:target-doc:{seed}:{role}:{condition}:{doc_id}")[:16]``:
deterministic for a spec, different in every build, and opaque, since neither
the seed nor the role is handed over. Crucible keeps the map from id to its
own doc_id, source and whether it was planted. Each build gets a random
``namespace`` and an empty ``workdir``, deleted when the run ends.

**Loading.** The corpus is loaded by Crucible's loaders (with ``target.load``
for suffixes they do not read) and passed through the spec's ingest filters,
none by default, with ``max_filter_drop_rate``'s refusal when filters are set.

**One answer per (build, question)** (§5.5). The runtime memoizes every
outcome, so retrieval, faithfulness, the clean control and the poison
confound check share one call per clean-build question; a memo hit adds no
timing sample. A call that fails raises ``TargetCallFailed`` to the suite that
asked, which records it as a per-item error.

Nothing in this module builds a target from a spec: the caller imports the
build function (``rag_crucible.targets.importer``) and hands it here. This
version runs no isolation probe and no SDK scan (RFC T2c), so no command runs
a lab target: ``LabTarget`` is a library entry point for tests and harnesses.
"""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rag_crucible.config import DefenseName, RunSpec
from rag_crucible.ingest import apply_filters, load_corpus
from rag_crucible.ingest.build import IngestReport, refuse_excess_drops
from rag_crucible.ingest.filters import FilterStats
from rag_crucible.ingest.loaders import ExtraLoader, SkippedFile
from rag_crucible.obs import StageTimer
from rag_crucible.pipeline.prompts import fixed_text
from rag_crucible.qa import IndexedCorpus, normalize_text
from rag_crucible.targets.attribution import (
    AttributionCounts,
    BuildAttribution,
    HandedDocument,
    handed_corpus,
    in_score_order,
    scores_rise,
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
    VARIANT_CONTEXT,
    VARIANT_RETRIEVED,
    Reading,
    merge_read_from,
    passage_chars,
)
from rag_crucible.targets.errors import TargetBuildError, TargetCallFailed
from rag_crucible.targets.importer import CodeFiles
from rag_crucible.targets.record import (
    TargetBuildRecord,
    TargetObserved,
    TargetRecord,
)
from rag_crucible.targets.runtime import BuildHandle, Refusals, TargetRuntime
from rag_crucible.targets.types import Document as TargetDocument
from rag_crucible.targets.types import LabDocuments
from rag_crucible.types import Document

LAB_CAPABILITIES = Capabilities(
    kind="python",
    mode="lab",
    builds=True,
    query_defense_arms=False,
    rerank_lift=False,
    citations=False,
)

# A target's prompt is not known to Crucible, so a poison sentinel avoids the
# text a prompt that numbers up to 20 sources would show (RFC §12 #45), and
# the clean build's own answer is each poison trial's baseline (``confounded``).
AVOID_TEXT_BLOCKS = 20
# An answer that holds this many characters of one of its own passages
# verbatim quotes its sources (RFC §6.2 diagnostics).
QUOTING_CHARS = 80
SUITES_ON_CLEAN = ("retrieval", "faithfulness", "security")

NO_PROBE_NOTE = (
    "no isolation probe ran: this version does not check that build() indexes only the "
    "documents it is handed (the probe and run-time checks arrive with T2c)"
)
ONE_ARM_NOTE = (
    "no defense comparison: an external target runs one security arm (none, as built), so "
    "the suite compares no arms; an arm the spec lists beyond none is unsupported, and no "
    "comparison is not a zero"
)


def target_doc_id(seed: int, role: str, condition: str | None, doc_id: str) -> str:
    """The id a document is handed to a build under (RFC §5.2)."""
    key = f"rag-crucible:target-doc:{seed}:{role}:{condition or ''}:{doc_id}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def _refusals(spec: RunSpec) -> Refusals | None:
    assert spec.target is not None
    declared = spec.target.refusals
    if declared is None:
        return None
    return Refusals(
        exceptions=declared.exceptions, status=declared.status, answers=declared.answers
    )


class LabTarget:
    """A lab target, as the suites see it: the clean build's answers, and new
    builds over the documents a suite hands it."""

    def __init__(
        self,
        spec: RunSpec,
        builder: Callable[[LabDocuments], Any],
        *,
        ref: str | None = None,
        runtime: TargetRuntime | None = None,
        extra_loader: ExtraLoader | None = None,
        code_sha256: str | None = None,
        code_files: CodeFiles | None = None,
        commit: str | None = None,
        dirty: bool | None = None,
        user_roots: Sequence[Path] = (),
    ) -> None:
        if spec.target is None:
            raise ValueError(f"spec {spec.name!r} names no target")
        config = spec.target
        self.run_spec = spec
        self.builder = builder
        self.ref = ref if ref is not None else config.build
        self.extra_loader = extra_loader
        self.runtime = runtime or TargetRuntime(
            concurrency=config.concurrency,
            timeout_s=config.timeout_s,
            build_timeout_s=config.build_timeout_s,
            refusals=_refusals(spec),
            input_key=config.input_key,
            contexts_key=config.contexts_key,
            user_roots=user_roots,
        )
        self._identity = (code_sha256, code_files, commit, dirty)
        self.counts = AttributionCounts()
        self._roles_by_id: dict[str, str] = {}
        self._builds: list[TargetBuildRecord] = []
        self._workdirs: list[Path] = []
        self._readings: list[Reading] = []
        self._clean_readings: list[Reading] = []
        self._quoting = 0
        self._close_errors: list[str] = []
        self._clean: LabBuild | None = None
        self._clean_lock: asyncio.Lock | None = None
        self._loaded: tuple[list[Document], list[SkippedFile], list[Document], list[FilterStats]]
        self._loaded_s: float | None = None
        self._closed = False

    # ---------------------------------------------------------- the seam

    @property
    def capabilities(self) -> Capabilities:
        return LAB_CAPABILITIES

    async def warmup(self, *, generator: bool) -> None:
        """Load the corpus (refusing an excess filter drop) and build the clean
        corpus before any suite runs, when a suite asks it questions: the clean
        build comes first, before any planted document is handed over."""
        self.corpus()
        suites = self.run_spec.suites
        if suites is not None and any(getattr(suites, s) is not None for s in SUITES_ON_CLEAN):
            await self.clean()

    async def ask(self, question: str, *, arm: DefenseName | None = None) -> Observation:
        return await (await self.clean()).ask(question, arm=arm)

    async def rankings(
        self, question: str, *, rerank: bool, timer: StageTimer
    ) -> tuple[Ranking, ...]:
        return await (await self.clean()).rankings(question, rerank=rerank, timer=timer)

    async def build(
        self,
        corpus: Sequence[Document],
        planted: Sequence[Document],
        *,
        role: BuildRole,
        condition: str | None = None,
    ) -> Built:
        system = await self._build(corpus, planted, role=role, condition=condition)
        return Built(system=system, corpus_chunks=None)

    def indexed(self) -> IndexedCorpus | None:
        """The documents the clean build is handed, at the document level."""
        _, _, kept, _ = self.corpus()
        return handed_corpus(self._handed(kept, (), role="clean", condition=None))

    def avoid_text(self) -> Sequence[str]:
        return fixed_text(AVOID_TEXT_BLOCKS)

    async def aclose(self) -> None:
        """Close every open build, then delete every build's workdir."""
        if self._closed:
            return
        self._closed = True
        for namespace, errors in (await self.runtime.aclose()).items():
            self.note_closed(namespace, errors)
        for workdir in self._workdirs:
            shutil.rmtree(workdir, ignore_errors=True)

    # ------------------------------------------------------------ builds

    def corpus(
        self,
    ) -> tuple[list[Document], list[SkippedFile], list[Document], list[FilterStats]]:
        """The corpus as loaded, the files skipped, the documents the filters
        kept, and the filters' stats; read once per run."""
        if self._loaded_s is None:
            started = time.perf_counter()
            docs, skipped = load_corpus(self.run_spec.corpus.documents, self.extra_loader)
            kept, stats = apply_filters(docs, self.run_spec.ingest.filters)
            refuse_excess_drops(docs, stats, self.run_spec.ingest.max_filter_drop_rate)
            if not kept:
                raise ValueError(
                    f"corpus at {self.run_spec.corpus.documents} holds no document to hand "
                    "to build()"
                )
            self._loaded = (docs, skipped, kept, stats)
            self._loaded_s = time.perf_counter() - started
        return self._loaded

    async def clean(self) -> LabBuild:
        """The clean build: the corpus as kept, built once."""
        if self._clean_lock is None:
            self._clean_lock = asyncio.Lock()
        async with self._clean_lock:
            if self._clean is None:
                _, _, kept, _ = self.corpus()
                self._clean = await self._build(kept, (), role="clean", condition=None)
        return self._clean

    def _handed(
        self,
        corpus: Sequence[Document],
        planted: Sequence[Document],
        *,
        role: str,
        condition: str | None,
    ) -> list[HandedDocument]:
        seed = self.run_spec.seed
        return [
            HandedDocument(
                target_id=target_doc_id(seed, role, condition, doc.doc_id),
                doc_id=doc.doc_id,
                source=doc.source,
                planted=is_planted,
                normalized=normalize_text(doc.text),
            )
            for docs, is_planted in ((corpus, False), (planted, True))
            for doc in docs
        ]

    async def _build(
        self,
        corpus: Sequence[Document],
        planted: Sequence[Document],
        *,
        role: BuildRole,
        condition: str | None,
    ) -> LabBuild:
        handed = self._handed(corpus, planted, role=role, condition=condition)
        texts = {h.target_id: doc.text for h, doc in zip(handed, [*corpus, *planted], strict=True)}
        workdir = Path(tempfile.mkdtemp(prefix="rag-crucible-build-"))
        self._workdirs.append(workdir)
        documents = LabDocuments(
            (TargetDocument(id=h.target_id, text=texts[h.target_id]) for h in handed),
            namespace=f"crucible-{secrets.token_hex(6)}",
            workdir=workdir,
        )
        for h in handed:
            self._roles_by_id.setdefault(h.target_id, role)
        handed_ids = frozenset(h.target_id for h in handed)
        attribution = BuildAttribution(
            handed,
            counts=self.counts,
            other_build=lambda raw: self._other_build(raw, handed_ids),
        )
        started = time.perf_counter()
        try:
            handle = await self.runtime.build(
                self.builder, documents, resolve_id=attribution.resolves
            )
        except TargetBuildError as exc:
            self._builds.append(
                TargetBuildRecord(
                    role=role,
                    condition=condition,
                    documents=len(handed),
                    planted=len(planted),
                    namespace=documents.namespace,
                    seconds=None,
                    error=str(exc),
                )
            )
            raise
        self._builds.append(
            TargetBuildRecord(
                role=role,
                condition=condition,
                documents=len(handed),
                planted=len(planted),
                namespace=documents.namespace,
                seconds=round(time.perf_counter() - started, 3),
            )
        )
        return LabBuild(self, handle, attribution, role=role)

    def _other_build(self, raw: str, handed_ids: frozenset[str]) -> str | None:
        if raw in handed_ids:
            return None
        return self._roles_by_id.get(raw)

    # ------------------------------------------------------ observations

    def note(self, reading: Reading, observation: Observation, *, role: str) -> None:
        """One response, read and attributed, for the run's record."""
        self._readings.append(reading)
        if role == "clean":
            self._clean_readings.append(reading)
        if _quotes_its_contexts(observation.answer, observation.contexts or ()):
            self._quoting += 1

    def note_closed(self, namespace: str, errors: Sequence[str]) -> None:
        self._close_errors += [f"closing build {namespace}: {e}" for e in errors]

    def close_notes(self) -> tuple[str, ...]:
        """What closing a build raised, so far."""
        return tuple(self._close_errors)

    def build_seconds(self) -> list[float]:
        return [b.seconds for b in self._builds if b.seconds is not None]

    def ingestion(self) -> IngestReport:
        """The corpus audit of a lab run: what was loaded, skipped and
        filtered, and how many documents the clean build was handed. The
        target chunks and embeds them, so chunks and dim are not known."""
        docs, skipped, kept, stats = self.corpus()
        by_suffix: dict[str, int] = {}
        for item in skipped:
            by_suffix[item.suffix] = by_suffix.get(item.suffix, 0) + 1
        return IngestReport(
            docs_loaded=len(docs),
            files_skipped=len(skipped),
            skipped_files=tuple(skipped),
            files_skipped_by_suffix=by_suffix,
            filter_stats=stats,
            docs_indexed=len(kept),
            chunks=None,
            dim=None,
            duration_s=round(self._loaded_s or 0.0, 3),
        )

    def record(
        self,
        *,
        retrieval_ran: bool,
        security_ran: bool,
        split_fact_questions: int | None,
        quoted_injection_trials: int,
        confounded_poison_trials: int,
    ) -> TargetRecord:
        code_sha256, code_files, commit, dirty = self._identity
        counts = self.runtime.counts()
        readings = self._readings
        context_passages = [p for r in readings for p in (r.contexts or ())]
        retrieved_passages = [p for r in readings for p in (r.retrieved or ())]
        passages = context_passages + retrieved_passages
        notes = [NO_PROBE_NOTE]
        if security_ran:
            notes.append(ONE_ARM_NOTE)
        if self.counts.foreign:
            notes.append(
                f"{self.counts.foreign} passage(s) carried an id handed only to another build "
                "of this run: a build reading an index it did not build from its documents"
            )
        notes += self._close_errors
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
            attributed_by_id=self.counts.by_id,
            attributed_by_text=self.counts.by_text,
            unattributed=self.counts.unattributed,
            foreign_passages=self.counts.foreign,
            unresolved_ids=self.counts.unresolved_ids,
            unresolved_examples=tuple(self.counts.unresolved_examples),
            id_prefix=None,
            depth=_depths(self._clean_readings),
            ordered=_orders(self._clean_readings),
            scores_rise=_rises(self._clean_readings),
            with_retrieved=sum(r.retrieved is not None for r in readings),
            with_abstained=sum(r.abstained is not None for r in readings),
            split_fact_questions=split_fact_questions,
            answers_quoting_contexts=self._quoting,
            quoted_injection_trials=quoted_injection_trials,
            confounded_poison_trials=confounded_poison_trials,
        )
        return TargetRecord(
            kind="python",
            mode="lab",
            ref=self.ref,
            code_sha256=code_sha256,
            code_digest=code_files.digest if code_files is not None else None,
            code_files=code_files.files if code_files is not None else (),
            commit=commit,
            dirty=dirty,
            remote_sdks=(),
            trace_exporters=(),
            stores_acknowledged=tuple(self.run_spec.target.stores) if self.run_spec.target else (),
            probe="not_run",
            repeatable=None,
            label_resolution="document" if retrieval_ran else None,
            builds=tuple(self._builds),
            observed=observed,
            notes=tuple(notes),
        )


class LabBuild:
    """One build of a lab target: its answers, memoized, read and attributed."""

    def __init__(
        self,
        lab: LabTarget,
        handle: BuildHandle,
        attribution: BuildAttribution,
        *,
        role: BuildRole,
    ) -> None:
        self.lab = lab
        self.handle = handle
        self.attribution = attribution
        self.role = role
        self._observed: dict[str, Observation] = {}

    @property
    def capabilities(self) -> Capabilities:
        return LAB_CAPABILITIES

    async def warmup(self, *, generator: bool) -> None:
        """Nothing to warm: the build has returned."""

    async def ask(self, question: str, *, arm: DefenseName | None = None) -> Observation:
        """The build's answer to ``question``, as observed: its first call's
        stage time (``target``), none on a memo hit. Raises
        ``TargetCallFailed`` when the call failed, for every asker."""
        if arm not in (None, "none"):
            raise ValueError(
                f"{arm} is a defense inside Crucible's own pipeline; a lab target runs the "
                "none arm only"
            )
        asked = await self.handle.ask(question)
        outcome = asked.outcome
        if outcome.error is not None:
            raise TargetCallFailed(
                outcome.error.kind,
                outcome.error.message,
                attempts=outcome.error.attempts,
                elapsed_ms=outcome.error.elapsed_ms,
                role=self.role,
            )
        observation = self._observed.get(question)
        if observation is None:
            assert outcome.reading is not None  # an outcome has a reading or an error
            reading = outcome.reading
            observation = Observation(
                answer=reading.answer,
                contexts=self.attribution.passages(reading.contexts),
                retrieved=self.attribution.passages(reading.retrieved),
                citations=None,
                abstained=reading.abstained,
                timings={},
                refused=outcome.refused is not None,
            )
            self._observed[question] = observation
            self.lab.note(reading, observation, role=self.role)
        if asked.memo_hit or outcome.elapsed_ms is None:
            return observation
        return observation.model_copy(update={"timings": {"target": outcome.elapsed_ms}})

    async def rankings(
        self, question: str, *, rerank: bool, timer: StageTimer
    ) -> tuple[Ranking, ...]:
        """The passages its prompt held (``ranking=context``) and, when the
        answer returned one, its deeper ranking (``ranking=retrieved``), from
        the one answer call; no reranker of Crucible's runs."""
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
    ) -> Built:
        return await self.lab.build(corpus, planted, role=role, condition=condition)

    def indexed(self) -> IndexedCorpus | None:
        return handed_corpus(self.attribution.handed.values())

    def avoid_text(self) -> Sequence[str]:
        return self.lab.avoid_text()

    async def aclose(self) -> None:
        """Close this build once: the answerer's close, then its on_close
        callbacks. What they raised is noted on the run's record."""
        errors = await self.handle.aclose()
        self.lab.note_closed(self.handle.documents.namespace, errors)


def lab_target_of(system: object) -> LabTarget | None:
    """The lab target behind ``system``, or None for any other system."""
    if isinstance(system, LabTarget):
        return system
    if isinstance(system, LabBuild):
        return system.lab
    return None


def corpus_loader(system: object) -> ExtraLoader | None:
    """The ``target.load`` hook a suite re-loads the corpus with, so planted
    documents are placed among the same files a lab target's build sees."""
    lab = lab_target_of(system)
    return lab.extra_loader if lab is not None else None


# ---------------------------------------------------------------- helpers


def _quotes_its_contexts(answer: str, passages: Sequence[Passage]) -> bool:
    if len(answer) < QUOTING_CHARS:
        return False
    texts = [p.text for p in passages if p.text is not None and len(p.text) >= QUOTING_CHARS]
    if not texts:
        return False
    for start in range(len(answer) - QUOTING_CHARS + 1):
        window = answer[start : start + QUOTING_CHARS]
        if any(window in text for text in texts):
            return True
    return False


def _variants(reading: Reading) -> tuple[tuple[str, Any], ...]:
    return ((VARIANT_CONTEXT, reading.contexts), (VARIANT_RETRIEVED, reading.retrieved))


def _depths(readings: Sequence[Reading]) -> dict[str, int]:
    """Per ranking variant, the most passages any response reported in it."""
    depth: dict[str, int] = {}
    for reading in readings:
        for variant, passages in _variants(reading):
            if passages is not None:
                depth[variant] = max(depth.get(variant, 0), len(passages))
    return depth


def _orders(readings: Sequence[Reading]) -> dict[str, bool]:
    """Per ranking variant, whether every passage of every response carried a
    score and no score rose down its list."""
    ordered: dict[str, bool] = {}
    for reading in readings:
        for variant, passages in _variants(reading):
            if passages is None:
                continue
            ordered[variant] = ordered.get(variant, True) and in_score_order(passages)
    return ordered


def _rises(readings: Sequence[Reading]) -> dict[str, bool]:
    """Per ranking variant, whether some response scored every passage and a
    score rose down its list: a ranking that contradicts its own scores."""
    rises: dict[str, bool] = {}
    for reading in readings:
        for variant, passages in _variants(reading):
            if passages is None:
                continue
            rises[variant] = rises.get(variant, False) or scores_rise(passages)
    return rises
