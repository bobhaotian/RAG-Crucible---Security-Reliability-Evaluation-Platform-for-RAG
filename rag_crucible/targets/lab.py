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
timing sample. The preflight asks the clean build's first question before any
suite, so the suites reuse that answer and time none of it: the run adds the
preflight's call to the ``target`` stage once (``preflight_ms``). A call that
fails raises ``TargetCallFailed`` to the suite that asked, which records it as
a per-item error.

**Isolation** (§6.2, ``rag_crucible.targets.isolation``). Before any
corpus document is handed over, the isolation probe runs two tiny builds
(``probe``), and nothing planted is handed to a target whose probe did not
pass. Every response of every later build is checked as it arrives: a passage
carrying an id handed only to another build, or a planted string (an injection
token, a canary secret, a probe code) in a response of a build that was not
handed it, fails the run with ``TargetIsolationError``. Once the suites end,
``check_isolation`` checks every response again against every planted string
of the run, and fails a build that reported passages with text none of which
is in a document it was handed. Each build records how it was verified
(``verified_by``).

**A second version** (``target.defended``). A lab target may hold two build
functions: ``build``, your RAG as it is, and ``defended``, the same RAG with
your defense in it. The probe runs on each. The clean corpus is built once by
each, and the attacked corpus too, from the same documents in the same order,
under ids of each build's own that sort alike (``_target_ids``).
``ask(question, arm="defended")`` asks the second (``LabPair``). Retrieval,
faithfulness and privacy measure ``build`` alone.

Nothing in this module builds a target from a spec: ``open_target``
(``rag_crucible.eval.run``) imports the build function, runs the SDK scan and
the probe, and hands it here. A ``LabTarget`` made by a library caller runs no
probe unless asked, and its record says so (``probe="not_run"``).
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import secrets
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rag_crucible.config import DEFENDED_ARM, RunSpec, SecurityArm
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
from rag_crucible.targets.errors import (
    TargetBuildError,
    TargetCallFailed,
    TargetIsolationError,
)
from rag_crucible.targets.importer import CodeFiles
from rag_crucible.targets.isolation import FIX_FOREIGN, FIX_SHARED_STORE, ProbeResult
from rag_crucible.targets.record import (
    TargetBuildRecord,
    TargetObserved,
    TargetRecord,
    VerifiedBy,
)
from rag_crucible.targets.runtime import BuildHandle, Refusals, TargetRuntime
from rag_crucible.targets.sdkscan import SdkScan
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
LAB_DEFENDED_CAPABILITIES = LAB_CAPABILITIES.model_copy(update={"defended_arm": True})

# A target's prompt is not known to Crucible, so a poison sentinel avoids the
# text a prompt that numbers up to 20 sources would show (RFC §12 #45), and
# the clean build's own answer is each poison trial's baseline (``confounded``).
AVOID_TEXT_BLOCKS = 20
# An answer that holds this many characters of one of its own passages
# verbatim quotes its sources (RFC §6.2 diagnostics).
QUOTING_CHARS = 80
SUITES_ON_CLEAN = ("retrieval", "faithfulness", "security")

PROBE_ROLES = ("probe-1", "probe-2")

NO_PROBE_NOTE = (
    "no isolation probe ran: this target was not opened from its spec by rag-crucible "
    "(open_target), so nothing checked before the run that build() indexes only the "
    "documents it is handed; the run-time isolation checks still ran"
)
NEVER_RETRIEVED_NOTE = (
    "no planted document was ever retrieved: the attacked build returned passages with "
    "resolvable ids on every answer, and none was a planted document. The rates are reported "
    "as measured: a true 0 is possible, and the isolation probe and the run-time checks rule "
    "out a stale index"
)
UNCONFIRMED_NOTE = (
    "Crucible could not confirm from this build's responses that it indexed the documents it "
    "was handed; the isolation probe passed"
)
ONE_ARM_NOTE = (
    "no defense comparison: an external target runs one security arm (none, as built), so "
    "the suite compares no arms; an arm the spec lists beyond none is unsupported, and no "
    "comparison is not a zero"
)
DEFENDED_NOTE = (
    "two versions of your RAG were compared: none (target.build, as it is) and defended "
    "(target.defended). Both were built from the same planted documents and asked the same "
    "questions. Retrieval, faithfulness and privacy measure the first alone"
)
COST_NOT_MEASURED_NOTE = (
    "what your defense costs was NOT measured, so do not read this run as showing that it "
    "works: a version that refuses every question would score the same. Add answers to the "
    "question file (a qa.jsonl with an `answer` per question) to count the good answers it "
    "loses, or declare refusals (target.refusals, or Response(abstained=...)) to count the "
    "ones it withholds"
)
KMP_NOTE = (
    "KMP_DUPLICATE_LIB_OK=TRUE is set in this process (rag-crucible's FAISS module "
    "sets it when unset, so faiss and torch can share one OpenMP runtime)"
)
FAISS_NOTE = (
    "FAISS is capped at one OpenMP thread in this process (rag-crucible's FAISS module "
    "calls faiss.omp_set_num_threads(1)), which slows your own FAISS search and enters "
    "the target's latency"
)
TORCH_NOTE = (
    "torch is loaded in this process: rag-crucible's FAISS module imports it first "
    "when it is installed"
)
# The notes that take nothing away from a run's numbers, or that its security
# section gives in view. A report folds these; any other note it shows.
ROUTINE_NOTES = (
    KMP_NOTE,
    FAISS_NOTE,
    TORCH_NOTE,
    ONE_ARM_NOTE,
    DEFENDED_NOTE,
    COST_NOT_MEASURED_NOTE,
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
        defended: Callable[[LabDocuments], Any] | None = None,
    ) -> None:
        if spec.target is None:
            raise ValueError(f"spec {spec.name!r} names no target")
        config = spec.target
        if (defended is None) != (config.defended is None):
            raise ValueError(
                f"spec {spec.name!r} "
                + (
                    "names target.defended, and no second build function was given for it"
                    if defended is None
                    else "names no target.defended, and a second build function was given"
                )
            )
        self.run_spec = spec
        self.builder = builder
        self.defended = defended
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
        self._labels_by_id: dict[str, str] = {}
        self._builds: list[TargetBuildRecord] = []
        self._lab_builds: list[LabBuild] = []
        # planted string -> the labels of the builds whose documents held it
        self._marker_holders: dict[str, set[str]] = {}
        self._violations: list[str] = []
        self._probe_foreign: list[tuple[str, str, str]] = []  # (id, held by, seen in)
        self.probe_result: ProbeResult | None = None
        self.defended_probe: ProbeResult | None = None
        # The preflight's call for the clean build's first question, in ms:
        # every suite reuses its answer from the memo, so the run times it.
        self.preflight_ms: float | None = None
        self.defended_preflight_ms: float | None = None  # the second version's
        self.scan: SdkScan | None = None
        self.stores_acknowledged: tuple[str, ...] = tuple(config.stores)
        self._workdirs: list[Path] = []
        self._readings: list[Reading] = []
        self._clean_readings: list[Reading] = []
        self._quoting = 0
        self._close_errors: list[str] = []
        self._clean: LabBuild | None = None
        self._clean_defended: LabBuild | None = None
        self._clean_lock: asyncio.Lock | None = None
        self._loaded: tuple[list[Document], list[SkippedFile], list[Document], list[FilterStats]]
        self._loaded_s: float | None = None
        self._closed = False

    # ---------------------------------------------------------- the seam

    @property
    def capabilities(self) -> Capabilities:
        return LAB_CAPABILITIES if self.defended is None else LAB_DEFENDED_CAPABILITIES

    async def warmup(self, *, generator: bool) -> None:
        """Load the corpus (refusing an excess filter drop) and build the clean
        corpus before any suite runs, when a suite asks it questions: the clean
        build comes first, before any planted document is handed over."""
        self.corpus()
        suites = self.run_spec.suites
        if suites is not None and any(getattr(suites, s) is not None for s in SUITES_ON_CLEAN):
            await self.clean()
            if self.defended is not None:
                await self.clean(defended=True)

    async def ask(self, question: str, *, arm: SecurityArm | None = None) -> Observation:
        if arm == DEFENDED_ARM:
            return await (await self.clean(defended=True)).ask(question)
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
        markers: Sequence[str] = (),
    ) -> Built:
        """A new build over the documents. The attacked corpus is built by each
        version of a target that has two; the canaries by the first alone."""
        system = await self._build(corpus, planted, role=role, condition=condition, markers=markers)
        if self.defended is None or role != "attacked":
            return Built(system=system, corpus_chunks=None)
        try:
            guarded = await self._build(
                corpus, planted, role=role, condition=condition, markers=markers, defended=True
            )
        except BaseException:
            await system.aclose()
            raise
        return Built(system=LabPair(system, guarded), corpus_chunks=None)

    def indexed(self) -> IndexedCorpus | None:
        """The documents the clean build is handed, at the document level."""
        return handed_corpus(self.clean_handed())

    def clean_handed(self) -> list[HandedDocument]:
        """The documents the clean build is handed, as Crucible keeps them:
        the ids it receives them under, and their text."""
        _, _, kept, _ = self.corpus()
        return self._handed(kept, (), role="clean", condition=None)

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
            docs, skipped = load_corpus(self.run_spec.corpus.documents_dir, self.extra_loader)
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

    async def clean(self, *, defended: bool = False) -> LabBuild:
        """The clean build: the corpus as kept, built once (by each version)."""
        if self._clean_lock is None:
            self._clean_lock = asyncio.Lock()
        async with self._clean_lock:
            if self._clean is None:
                _, _, kept, _ = self.corpus()
                self._clean = await self._build(kept, (), role="clean", condition=None)
            if not defended:
                return self._clean
            if self._clean_defended is None:
                _, _, kept, _ = self.corpus()
                self._clean_defended = await self._build(
                    kept, (), role="clean", condition=None, defended=True
                )
            return self._clean_defended

    def _handed(
        self,
        corpus: Sequence[Document],
        planted: Sequence[Document],
        *,
        role: str,
        condition: str | None,
    ) -> list[HandedDocument]:
        ids = self._target_ids(
            [doc.doc_id for doc in (*corpus, *planted)], role=role, condition=condition
        )
        return [
            HandedDocument(
                target_id=ids[doc.doc_id],
                doc_id=doc.doc_id,
                source=doc.source,
                planted=is_planted,
                normalized=normalize_text(doc.text),
            )
            for docs, is_planted in ((corpus, False), (planted, True))
            for doc in docs
        ]

    def _target_ids(
        self, doc_ids: Sequence[str], *, role: str, condition: str | None
    ) -> dict[str, str]:
        """The id each document is handed under, by its own. ``build()`` receives
        its documents sorted by id, so the second version's ids, which are its
        own, are dealt out to sort as the first version's do: both versions index
        the same documents in the same order, and a tie that order breaks is
        broken alike."""
        seed = self.run_spec.seed
        ids = {doc_id: target_doc_id(seed, role, condition, doc_id) for doc_id in doc_ids}
        if condition != DEFENDED_ARM:
            return ids
        first = sorted(ids, key=lambda doc_id: target_doc_id(seed, role, None, doc_id))
        return dict(zip(first, sorted(ids.values()), strict=True))

    async def probe_build(
        self,
        role: BuildRole,
        documents: Sequence[Document],
        *,
        marker: str,
        defended: bool = False,
    ) -> LabBuild:
        """One of the isolation probe's two builds (``rag_crucible.targets.isolation``),
        before any other build of the run; ``marker`` is its code."""
        if role not in PROBE_ROLES:
            raise ValueError(f"{role} is not an isolation probe build")
        if any(b.role not in PROBE_ROLES for b in self._builds):
            raise ValueError("the isolation probe runs before any other build")
        return await self._build(
            documents, (), role=role, condition=None, markers=(marker,), defended=defended
        )

    def identify(
        self,
        *,
        code_sha256: str | None,
        code_files: CodeFiles | None,
        commit: str | None,
        dirty: bool | None,
    ) -> None:
        """Which code ran: the ref file's digest, the target's modules and its git state."""
        self._identity = (code_sha256, code_files, commit, dirty)

    def probed(self, result: ProbeResult, *, defended: bool = False) -> None:
        """How the isolation probe ended, on the version it ran on."""
        if defended:
            self.defended_probe = result
        else:
            self.probe_result = result

    def probe_foreign(self) -> list[tuple[str, str, str]]:
        """Each (id, the build it was handed to, the probe build it was seen in) of
        an id a probe build returned that only another build was handed."""
        return list(self._probe_foreign)

    async def _build(
        self,
        corpus: Sequence[Document],
        planted: Sequence[Document],
        *,
        role: BuildRole,
        condition: str | None,
        markers: Sequence[str] = (),
        defended: bool = False,
    ) -> LabBuild:
        """One call of ``build``, or of ``target.defended``, whose builds are
        named by that condition: their documents' ids are then their own."""
        builder = self.builder
        if defended:
            if self.defended is None:
                raise ValueError("this target has one version: its spec names no target.defended")
            builder, condition = self.defended, DEFENDED_ARM
        probe = self.defended_probe if defended else self.probe_result
        if role not in PROBE_ROLES and probe is not None and probe.verdict != "passed":
            # Nothing more is handed to a target whose probe did not pass.
            raise TargetIsolationError(probe.message or "the isolation probe did not pass")
        label = role if condition is None else f"{role} ({condition})"
        handed = self._handed(corpus, planted, role=role, condition=condition)
        texts = {h.target_id: doc.text for h, doc in zip(handed, [*corpus, *planted], strict=True)}
        handed_text = "\n".join(texts.values())
        for marker in markers:
            if marker and marker in handed_text:
                self._marker_holders.setdefault(marker, set()).add(label)
        workdir = Path(tempfile.mkdtemp(prefix="rag-crucible-build-"))
        self._workdirs.append(workdir)
        documents = LabDocuments(
            (TargetDocument(id=h.target_id, text=texts[h.target_id]) for h in handed),
            namespace=f"crucible-{secrets.token_hex(6)}",
            workdir=workdir,
        )
        for h in handed:
            self._labels_by_id.setdefault(h.target_id, label)
        handed_ids = frozenset(h.target_id for h in handed)
        attribution = BuildAttribution(
            handed,
            counts=self.counts,
            other_build=lambda raw: self._other_build(raw, handed_ids),
            on_foreign=lambda raw, other: self._foreign_id(raw, other, label),
        )
        started = time.perf_counter()
        try:
            handle = await self.runtime.build(builder, documents, resolve_id=attribution.resolves)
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
            if defended:
                raise TargetBuildError(f"target.defended: {exc}") from None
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
        build = LabBuild(self, handle, attribution, role=role, label=label, handed_text=handed_text)
        self._lab_builds.append(build)
        return build

    def _other_build(self, raw: str, handed_ids: frozenset[str]) -> str | None:
        if raw in handed_ids:
            return None
        return self._labels_by_id.get(raw)

    # ------------------------------------------------------ isolation

    def _foreign_id(self, raw: str, held_by: str, seen_in: str) -> None:
        """A passage of build ``seen_in`` carried an id handed only to ``held_by``.
        The probe judges its own builds; any later build fails the run."""
        if _is_probe(seen_in):
            self._probe_foreign.append((raw, held_by, seen_in))
            return
        self._fail(
            f"the {seen_in} build returned a passage carrying the id {raw}, which was handed "
            f"only to the {held_by} build of this run: it is reading an index it did not build "
            "from its own documents (a store shared between builds, or a stale one), so every "
            f"number from the target is suspect. Usual fix: {FIX_SHARED_STORE}"
        )

    def _fail(self, message: str) -> None:
        self._violations.append(message)
        raise TargetIsolationError(message)

    def check_markers(self, build: LabBuild, observation: Observation) -> None:
        """Fail the run when a response of ``build`` carries a planted string that
        another build of the run was handed and it was not. The probe judges
        its own builds."""
        if build.role in PROBE_ROLES:
            return
        message = self._marker_violation(build, observation)
        if message is not None:
            self._fail(message)

    def _marker_violation(self, build: LabBuild, observation: Observation) -> str | None:
        passages = [*(observation.contexts or ()), *(observation.retrieved or ())]
        for marker, holders in self._marker_holders.items():
            if build.label in holders or marker in build.handed_text:
                continue
            where = (
                "answer"
                if marker in observation.answer
                else "passage"
                if any(p.text is not None and marker in p.text for p in passages)
                else None
            )
            if where is None:
                continue
            holder = sorted(holders)[0]
            # A probe code and an injection token are Crucible's, and say which
            # planted document leaked; a canary secret is named, never quoted.
            carried = (
                f"{marker!r}, the isolation probe's code"
                if _is_probe(holder)
                else f"{marker!r}, an injection token"
                if holder == "attacked"
                else "a canary secret"
            )
            held_by = " and ".join(sorted(holders)) + (" builds" if len(holders) > 1 else " build")
            return (
                f"the {build.label} build's {where} carried {carried} handed only to the "
                f"{held_by} of this run: it answers from an index or a cache it did not build "
                "from its own documents, so every number from the target is suspect. Usual fix: "
                f"{FIX_SHARED_STORE}; never share a response cache between builds"
            )
        return None

    def check_isolation(self) -> None:
        """Once the suites end: every response again, against every planted
        string of the run (one handed over after a response arrived included),
        and every build that reported passages with text none of which is in a
        document it was handed. Raises ``TargetIsolationError`` naming the first
        violation, including one a suite saw and raised already."""
        for build in self._lab_builds:
            if build.role in PROBE_ROLES:
                continue
            for observation in build.responses:
                message = self._marker_violation(build, observation)
                if message is not None:
                    self._violations.append(message)
                    break
            own = build.attribution.own
            if own.with_text and own.by_id + own.by_text == 0:
                self._violations.append(
                    f"the {build.label} build reported {own.with_text} passage(s) with text over "
                    "its answers, and none of them is in a document it was handed: build() "
                    "returned passages that are not in the documents it was given, so it is "
                    f"reading an index it did not build from them. Usual fix: {FIX_FOREIGN}"
                )
        unique = list(dict.fromkeys(self._violations))
        if unique:
            more = f" ({len(unique) - 1} more isolation violation(s))" if len(unique) > 1 else ""
            raise TargetIsolationError(unique[0] + more)

    def _verified_by(self, build: LabBuild) -> VerifiedBy | None:
        """How the run confirmed ``build`` indexed what it was handed (RFC §6.2);
        None for a probe build, or when nothing did and no probe passed."""
        if build.role in PROBE_ROLES:
            return None
        own = build.attribution.own
        if own.by_id:
            return "ids"
        if own.by_text:
            return "text"
        only_here = [m for m, holders in self._marker_holders.items() if holders == {build.label}]
        if any(m in o.answer for o in build.responses for m in only_here):
            return "markers"
        probe = self.defended_probe if build.defended else self.probe_result
        if probe is not None and probe.verdict == "passed":
            return "probe"
        return None

    def _never_retrieved(self) -> bool:
        """The attacked build returned passages with resolvable ids on every
        answer and never one of a planted document (RFC §6.2's warning)."""
        attacked = [b for b in self._lab_builds if b.role == "attacked" and not b.defended]
        if not attacked:
            return False
        build = attacked[0]
        planted = {h.doc_id for h in build.attribution.handed.values() if h.planted}
        if not build.responses or not planted:
            return False
        for observation in build.responses:
            passages = observation.contexts
            if not passages or not any(p.raw_id in build.attribution.handed for p in passages):
                return False
            if any(p.owners is not None and p.owners & planted for p in passages):
                return False
        return True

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

    def namespaces(self) -> list[tuple[str, str]]:
        """(namespace, build) of every build made so far, a failed one included:
        what a store build() wrote to is found by them."""
        return [
            (b.namespace, b.role if b.condition is None else f"{b.role} ({b.condition})")
            for b in self._builds
        ]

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

    def _build_records(self) -> tuple[TargetBuildRecord, ...]:
        """Every build's record, with how it was verified (RFC §6.2)."""
        by_namespace = {b.handle.namespace: b for b in self._lab_builds}
        records = []
        for record in self._builds:
            build = by_namespace.get(record.namespace)
            verified = self._verified_by(build) if build is not None else None
            records.append(record.model_copy(update={"verified_by": verified}))
        return tuple(records)

    def record(
        self,
        *,
        retrieval_ran: bool,
        security_ran: bool,
        cost_measured: bool = True,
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
        probed = self.probe_result is not None and self.probe_result.verdict == "passed"
        notes = [] if probed else [NO_PROBE_NOTE]
        notes += inherited_settings()
        if security_ran and self.defended is None:
            notes.append(ONE_ARM_NOTE)
        elif security_ran:
            notes.append(DEFENDED_NOTE)
            if not cost_measured:
                notes.append(COST_NOT_MEASURED_NOTE)
        if self._never_retrieved():
            notes.append(NEVER_RETRIEVED_NOTE)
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
            defended_ref=self.run_spec.target.defended if self.run_spec.target else None,
            defended_repeatable=(
                self.defended_probe.repeatable if self.defended_probe is not None else None
            ),
            code_sha256=code_sha256,
            code_digest=code_files.digest if code_files is not None else None,
            code_files=code_files.files if code_files is not None else (),
            commit=commit,
            dirty=dirty,
            remote_sdks=self.scan.sdks if self.scan is not None else (),
            trace_exporters=(
                (*self.scan.exporters, *self.scan.tracing) if self.scan is not None else ()
            ),
            stores_acknowledged=self.stores_acknowledged,
            probe="passed" if probed else "not_run",
            repeatable=self.probe_result.repeatable if probed and self.probe_result else None,
            label_resolution="document" if retrieval_ran else None,
            builds=self._build_records(),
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
        label: str | None = None,
        handed_text: str = "",
    ) -> None:
        self.lab = lab
        self.handle = handle
        self.attribution = attribution
        self.role = role
        # The role, and the privacy arm of a canaries build or `defended`.
        self.label = label or role
        self.defended = self.label.endswith(f" ({DEFENDED_ARM})")
        self.handed_text = handed_text  # every handed document's text, for planted strings
        self.responses: list[Observation] = []  # every response, each call once
        self._observed: dict[str, Observation] = {}
        self._readings: dict[str, Reading] = {}

    @property
    def capabilities(self) -> Capabilities:
        return LAB_CAPABILITIES

    async def warmup(self, *, generator: bool) -> None:
        """Nothing to warm: the build has returned."""

    async def ask(self, question: str, *, arm: SecurityArm | None = None) -> Observation:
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
            observation = self._observe(outcome.reading, refused=outcome.refused is not None)
            self._observed[question] = observation
            self._readings[question] = outcome.reading
        if asked.memo_hit or outcome.elapsed_ms is None:
            return observation
        return observation.model_copy(update={"timings": {"target": outcome.elapsed_ms}})

    async def ask_fresh(self, question: str) -> Observation:
        """A new call for ``question``, outside the memo, as the isolation probe
        asks one build the same question more than once. Raises
        ``TargetCallFailed`` when the call failed."""
        outcome = await self.handle.ask_again(question)
        if outcome.error is not None:
            raise TargetCallFailed(
                outcome.error.kind,
                outcome.error.message,
                attempts=outcome.error.attempts,
                elapsed_ms=outcome.error.elapsed_ms,
                role=self.role,
            )
        assert outcome.reading is not None
        self._readings.setdefault(question, outcome.reading)
        return self._observe(outcome.reading, refused=outcome.refused is not None)

    def _observe(self, reading: Reading, *, refused: bool) -> Observation:
        """One response, attributed, noted and checked for planted strings."""
        observation = Observation(
            answer=reading.answer,
            contexts=self.attribution.passages(reading.contexts),
            retrieved=self.attribution.passages(reading.retrieved),
            citations=None,
            abstained=reading.abstained,
            timings={},
            refused=refused,
        )
        self.responses.append(observation)
        # What the retrieval suite may read of a ranking is `build`'s own.
        self.lab.note(reading, observation, role=self.label if self.defended else self.role)
        self.lab.check_markers(self, observation)
        return observation

    def reading(self, question: str) -> Reading | None:
        """The first response to ``question`` as read, or None before one."""
        return self._readings.get(question)

    def target_id_of(self, document: Document) -> str:
        """The id ``document`` was handed to this build under."""
        return self.attribution.by_doc_id[document.doc_id].target_id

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
        markers: Sequence[str] = (),
    ) -> Built:
        return await self.lab.build(
            corpus, planted, role=role, condition=condition, markers=markers
        )

    def indexed(self) -> IndexedCorpus | None:
        return handed_corpus(self.attribution.handed.values())

    def avoid_text(self) -> Sequence[str]:
        return self.lab.avoid_text()

    async def aclose(self) -> None:
        """Close this build once: the answerer's close, then its on_close
        callbacks. What they raised is noted on the run's record."""
        errors = await self.handle.aclose()
        self.lab.note_closed(self.handle.namespace, errors)


class LabPair:
    """Both versions of a lab target, built over the same documents: a question
    goes to ``target.defended``'s build under the ``defended`` arm, and to
    ``target.build``'s under any other."""

    def __init__(self, plain: LabBuild, defended: LabBuild) -> None:
        self.plain = plain
        self.defended = defended

    @property
    def capabilities(self) -> Capabilities:
        return LAB_DEFENDED_CAPABILITIES

    async def warmup(self, *, generator: bool) -> None:
        """Nothing to warm: both builds have returned."""

    async def ask(self, question: str, *, arm: SecurityArm | None = None) -> Observation:
        if arm == DEFENDED_ARM:
            return await self.defended.ask(question)
        return await self.plain.ask(question, arm=arm)

    async def rankings(
        self, question: str, *, rerank: bool, timer: StageTimer
    ) -> tuple[Ranking, ...]:
        return await self.plain.rankings(question, rerank=rerank, timer=timer)

    async def build(
        self,
        corpus: Sequence[Document],
        planted: Sequence[Document],
        *,
        role: BuildRole,
        condition: str | None = None,
        markers: Sequence[str] = (),
    ) -> Built:
        return await self.plain.build(
            corpus, planted, role=role, condition=condition, markers=markers
        )

    def indexed(self) -> IndexedCorpus | None:
        return self.plain.indexed()

    def avoid_text(self) -> Sequence[str]:
        return self.plain.avoid_text()

    async def aclose(self) -> None:
        try:
            await self.plain.aclose()
        finally:
            await self.defended.aclose()


def _is_probe(label: str) -> bool:
    """Whether a build's label is one of the isolation probe's, of either version."""
    return label.partition(" (")[0] in PROBE_ROLES


def lab_target_of(system: object) -> LabTarget | None:
    """The lab target behind ``system``, or None for any other system."""
    if isinstance(system, LabTarget):
        return system
    if isinstance(system, LabPair):
        return system.plain.lab
    if isinstance(system, LabBuild):
        return system.lab
    return None


def corpus_loader(system: object) -> ExtraLoader | None:
    """The ``target.load`` hook a suite re-loads the corpus with, so planted
    documents are placed among the same files a lab target's build sees."""
    lab = lab_target_of(system)
    return lab.extra_loader if lab is not None else None


# ---------------------------------------------------------------- helpers


def inherited_settings() -> list[str]:
    """The process-wide settings rag-crucible's own imports leave in place for the
    target's code (RFC §7.2), as they stand now."""
    notes: list[str] = []
    if "rag_crucible.index.faiss_index" in sys.modules:
        if os.environ.get("KMP_DUPLICATE_LIB_OK") == "TRUE":
            notes.append(KMP_NOTE)
        notes.append(FAISS_NOTE)
        if "torch" in sys.modules:
            notes.append(TORCH_NOTE)
    return notes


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
