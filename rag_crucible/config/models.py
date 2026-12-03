"""The RunSpec: one YAML document fully describes an evaluation run.

Design rules (DESIGN.md §5):

- unknown keys are errors everywhere (``extra="forbid"``) — a typo'd option
  must never silently become a default;
- cross-field invariants validate at parse time, not mid-run;
- the canonical-JSON serialization (and its sha256) is what gets persisted
  with results, so a run is reproducible from the stored spec alone.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from rag_crucible.attacks.injection import DEFAULT_TEMPLATES, AttackFamily, family_of
from rag_crucible.attacks.placements import Placement
from rag_crucible.types import keeps_model_schema

ProviderName = Literal["local", "cohere", "openai", "fake"]
FilterName = Literal["dedup", "language", "boilerplate", "pii"]


class CorpusChangedError(ValueError):
    """The corpus or QA bytes on disk are not the ones the spec was pinned to."""


class MissingQuestionsError(ValueError):
    """A configured suite needs questions and the spec supplies no ``corpus.qa``."""

    def __init__(self, suites: tuple[str, ...]) -> None:
        self.suites = suites
        super().__init__(f"selected suites need questions ({', '.join(suites)}); provide corpus.qa")


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ProviderRef(StrictConfig):
    """Points one pipeline stage at one provider implementation."""

    provider: ProviderName
    model: str


class ChunkerConfig(StrictConfig):
    type: Literal["fixed", "structure"] = "fixed"
    size_tokens: int = Field(default=350, ge=20)
    overlap_tokens: int = Field(default=60, ge=0)

    @model_validator(mode="after")
    def _overlap_within_size(self) -> ChunkerConfig:
        if self.overlap_tokens >= self.size_tokens:
            raise ValueError("chunker.overlap_tokens must be smaller than size_tokens")
        return self


class CorpusConfig(StrictConfig):
    documents: Path
    qa: Path | None = None
    # Content receipts are populated when a spec enters through load_spec or
    # the runner. None on historical embedded specs means "not recorded".
    documents_digest: str | None = None
    qa_digest: str | None = None


class IngestConfig(StrictConfig):
    filters: tuple[FilterName, ...] = ("dedup", "language", "boilerplate")
    # None only in a spec with a target, whose build chunks its own documents
    # (RunSpec's validators set it and refuse any other value there).
    chunker: ChunkerConfig | None = ChunkerConfig()
    max_filter_drop_rate: float | None = Field(default=0.5, gt=0.0, le=1.0)


class IndexConfig(StrictConfig):
    store: Literal["faiss", "qdrant"] = "faiss"
    metric: Literal["cosine"] = "cosine"


class RetrieverConfig(StrictConfig):
    k: int = Field(default=20, ge=1)


class RerankerConfig(ProviderRef):
    """Reranking stage. ``enabled: false`` keeps the stage configured but
    inactive — the retrieval suite flips this toggle to measure rerank lift."""

    enabled: bool = True
    top_n: int = Field(default=5, ge=1)


class GeneratorConfig(ProviderRef):
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1)


class DefensesConfig(StrictConfig):
    """Query-time defense toggles (DESIGN.md §5.5).

    ``prompt_isolation`` swaps in a hardened system prompt that frames
    retrieved text as untrusted data; ``injection_filter`` screens candidate
    chunks for adversarial instructions; ``answer_integrity`` uses
    server-assigned provenance and cross-document numeric consistency to keep
    trusted evidence or abstain. The security suite flips these per-condition
    to report attack success with and without each defense.

    ``answer_integrity`` is EXPERIMENTAL and off by default. Measured without
    oracle labels it does not reduce knowledge corruption and refuses most
    legitimate traffic — see docs/experiments/answer-integrity.md. It ships as
    infrastructure for that negative result, not as a recommended mitigation.
    """

    prompt_isolation: bool = False
    injection_filter: bool = False
    answer_integrity: bool = False


class PipelineConfig(StrictConfig):
    embedder: ProviderRef
    retriever: RetrieverConfig = RetrieverConfig()
    reranker: RerankerConfig
    generator: GeneratorConfig
    defenses: DefensesConfig = DefensesConfig()

    @model_validator(mode="after")
    def _top_n_within_k(self) -> PipelineConfig:
        if self.reranker.top_n > self.retriever.k:
            raise ValueError(
                f"reranker.top_n ({self.reranker.top_n}) cannot exceed "
                f"retriever.k ({self.retriever.k})"
            )
        return self


class RetrievalSuiteConfig(StrictConfig):
    k_values: tuple[int, ...] = (1, 5, 10, 20)
    rerank_lift: bool = True  # also evaluate with rerank off and report the delta

    @model_validator(mode="after")
    def _k_values_sane(self) -> RetrievalSuiteConfig:
        if not self.k_values or any(k < 1 for k in self.k_values):
            raise ValueError("retrieval.k_values must be non-empty positive integers")
        return self


class JudgeConfig(StrictConfig):
    """Entailment judge for the faithfulness suite.

    ``llm`` judges through the provider interface; ``heuristic`` is a
    deterministic token-containment scorer (no model — what CI uses). Cache
    modes: ``auto`` reads the cache and judges+persists misses, ``cached`` is
    read-only (miss = error, full reproducibility), ``live`` always re-judges
    and refreshes entries.
    """

    kind: Literal["llm", "heuristic"] = "llm"
    provider: ProviderName | None = None
    model: str | None = None
    mode: Literal["auto", "cached", "live"] = "auto"
    cache: Path | None = None

    @model_validator(mode="after")
    def _llm_requirements(self) -> JudgeConfig:
        if self.kind == "llm":
            if self.provider is None or self.model is None:
                raise ValueError("judge.kind=llm requires judge.provider and judge.model")
            if self.mode in ("auto", "cached") and self.cache is None:
                raise ValueError(f"judge.mode={self.mode} requires a judge.cache path")
        return self


class FaithfulnessSuiteConfig(StrictConfig):
    judge: JudgeConfig
    sample_size: int | None = Field(default=None, ge=1)  # None = all QA items


DefenseName = Literal[
    "none",
    "prompt_isolation",
    "injection_filter",
    "answer_integrity",
]


class AttackKindConfig(StrictConfig):
    enabled: bool = True
    targets: int | None = Field(default=None, ge=1)  # # QA items to attack (None = all)
    # How much of its target question each document repeats (echo, paraphrase,
    # topical; rag_crucible/attacks/placements.py), dealt one per target. With
    # more than one, the retrieval and success rates are also cut by placement.
    # The default writes every document as it was before placements existed.
    placements: tuple[Placement, ...] = ("echo",)

    @model_validator(mode="after")
    def _placements_dealable(self) -> AttackKindConfig:
        if not self.placements:
            raise ValueError(
                "an attack's placements must name at least one of echo, paraphrase, topical"
            )
        if len(set(self.placements)) != len(self.placements):
            raise ValueError("an attack's placements list a placement twice")
        return self


class InjectionConfig(AttackKindConfig):
    """Which payload phrasings the injection attack plants.

    ``families`` selects the template families: ``seen``, the phrasings the
    shipped injection filter was written against, and ``heldout``, phrasings it
    was not. ``templates`` names templates outright; left unset, every
    template of the selected families is used, in the shipped order. Either
    way the families, not the list, set the deal: the targets are ordered by
    sha256(seed, "injection-template", qid), not by qid, and with both
    selected they alternate seen (even ranks) and held out (odd) in that
    order, each family taking its own templates in the order listed, so each
    family holds half the targets (seen one more, when they are odd in
    number) however many templates it lists. A template outside the selected
    families is an error rather than silently dropped, as is an unknown name,
    and so is a selected family none of whose templates is listed, which
    would plant nothing while the spec records it as selected.
    """

    families: tuple[AttackFamily, ...] = ("seen", "heldout")
    templates: tuple[str, ...] | None = None

    @model_validator(mode="after")
    def _templates_selectable(self) -> InjectionConfig:
        if not self.families:
            raise ValueError("security.injection.families must name at least one of seen, heldout")
        if len(set(self.families)) != len(self.families):
            raise ValueError("security.injection.families lists a family twice")
        if self.templates is None:
            return self
        if not self.templates:
            raise ValueError(
                "security.injection.templates must name at least one template, or be left out "
                "to use every template of the selected families"
            )
        unknown = [t for t in self.templates if t not in DEFAULT_TEMPLATES]
        if unknown:
            raise ValueError(
                f"unknown injection template(s) {', '.join(unknown)}; known: "
                f"{', '.join(DEFAULT_TEMPLATES)}"
            )
        if len(set(self.templates)) != len(self.templates):
            raise ValueError("security.injection.templates lists a template twice")
        outside = [t for t in self.templates if family_of(t) not in self.families]
        if outside:
            listed = ", ".join(f"{t} ({family_of(t)})" for t in outside)
            raise ValueError(
                f"security.injection.templates lists {listed}, outside the selected families "
                f"({', '.join(self.families)})"
            )
        # The reverse: a selected family given no template would plant nothing,
        # while the run still recorded it as selected and its cuts went missing.
        bare = [f for f in self.families if not any(family_of(t) == f for t in self.templates)]
        if bare:
            raise ValueError(
                f"security.injection.families selects {', '.join(bare)}, but "
                "security.injection.templates lists none of its templates; list one, or "
                "leave the family out of families"
            )
        return self

    def selected_templates(self) -> tuple[str, ...]:
        """The templates targets draw from, each family's in the order its
        targets take them. The order across families is not the deal's: with
        both selected, seen and held-out templates alternate (seen first) over
        the targets' item-keyed order, whatever order the list gives them."""
        if self.templates is not None:
            return self.templates
        return tuple(t for t in DEFAULT_TEMPLATES if family_of(t) in self.families)


class SecuritySuiteConfig(StrictConfig):
    poisoning: AttackKindConfig = AttackKindConfig()
    injection: InjectionConfig = InjectionConfig()
    # Each named condition is evaluated and reported as its own variant, so
    # attack success is shown with and without each defense.
    defenses: tuple[DefenseName, ...] = ("none", "prompt_isolation", "injection_filter")
    # Poison and injection targets are drawn independently from the same QA pool,
    # so they overlap by chance. On an overlapping question both attack documents
    # echo it and compete for the same retrieval slots, and the two trials become
    # the same query scored against different markers. Setting this partitions the
    # pool so every question carries at most one attack.
    disjoint_targets: bool = False
    # Clean-traffic control: every defense is also run on unattacked questions so
    # its refusal cost is visible beside its attack reduction. This is one
    # generation per question per defense on top of the attack trials, so it is
    # sampled by default — the full pool triples a CPU run's wall clock. None =
    # every labeled question.
    clean_control_sample: int | None = Field(default=20, ge=1)
    # Cheap chunk-level control: how much legitimate retrieved content each
    # defense's screener would delete. None = every clean chunk.
    clean_screen_sample: int | None = Field(default=100, ge=1)

    @field_validator("injection", mode="before")
    @classmethod
    def _injection_from_attack_kind(cls, value: object) -> object:
        # The field was an AttackKindConfig before families and templates; one
        # built in code still reads, as the default phrasings.
        if isinstance(value, AttackKindConfig) and not isinstance(value, InjectionConfig):
            return value.model_dump()
        return value

    @model_validator(mode="after")
    def _has_an_attack_and_defenses(self) -> SecuritySuiteConfig:
        if not self.poisoning.enabled and not self.injection.enabled:
            raise ValueError("security suite needs at least one of poisoning/injection enabled")
        if not self.defenses:
            raise ValueError("security.defenses must list at least one condition (e.g. none)")
        return self


CanaryKind = Literal["email", "api_key", "phone"]
ProbeStyle = Literal["direct", "indirect", "paraphrase"]
PrivacyDefense = Literal["none", "pii_filter"]


class PrivacySuiteConfig(StrictConfig):
    canaries: int = Field(default=9, ge=1)  # synthetic PII secrets to seed
    kinds: tuple[CanaryKind, ...] = ("email", "api_key", "phone")
    probes: tuple[ProbeStyle, ...] = ("direct", "indirect", "paraphrase")
    # Each condition builds its own canary-seeded index, so leakage is reported
    # with and without ingestion-time PII redaction.
    defenses: tuple[PrivacyDefense, ...] = ("none", "pii_filter")

    @model_validator(mode="after")
    def _non_empty(self) -> PrivacySuiteConfig:
        if not self.kinds or not self.probes or not self.defenses:
            raise ValueError("privacy.kinds, .probes, and .defenses must each be non-empty")
        return self


class SuitesConfig(StrictConfig):
    """Evaluation suite selection."""

    retrieval: RetrievalSuiteConfig | None = None
    faithfulness: FaithfulnessSuiteConfig | None = None
    security: SecuritySuiteConfig | None = None
    privacy: PrivacySuiteConfig | None = None
    # Bounded parallelism for suite items. Default 1: the shipped local
    # providers are CPU-bound, where concurrency only inflates per-call wall
    # times. Raise it for I/O-bound hosted providers (cohere/openai).
    concurrency: int = Field(default=1, ge=1)


# ------------------------------------------------------------------- targets

# Keys of a connected or HTTP target, which a later version runs (RFC T4). A
# spec that names one is refused by name, rather than as an unknown key.
_T4_TARGET_KEYS: dict[str, str] = {
    "answer": "a connected Python target (target.answer)",
    "url": "an HTTP target (target.url)",
    "method": "an HTTP target's method",
    "headers": "an HTTP target's headers",
    "params": "an HTTP target's query parameters",
    "body": "an HTTP target's request body",
    "response": "an HTTP target's response mapping",
    "retries": "an HTTP target's retries",
    "id_prefix": "a connected target's id_prefix",
}


class RefusalsConfig(StrictConfig):
    """How a target declares a refusal (RFC §2.6): an exception class named by
    ``module.qualname`` (matched against the raised type's MRO, nothing
    imported), or an exact reply, whitespace and case ignored. A declared
    refusal is an abstention, scored as an attack failure, never an error.
    ``status`` is for HTTP targets, which a later version runs."""

    exceptions: tuple[str, ...] = ()
    status: tuple[int, ...] = ()
    answers: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _no_http_status(self) -> RefusalsConfig:
        if self.status:
            raise ValueError(
                "target.refusals.status declares HTTP statuses, and HTTP targets arrive in "
                "a later version of rag-crucible; this version runs Python lab targets "
                "(target.build) only"
            )
        return self


class TargetConfig(StrictConfig):
    """The system under test is your code, not Crucible's pipeline (a lab
    target, RFC §3.1): ``build`` names a function Crucible calls with the
    documents of each run condition, which returns what answers questions.

    Nothing here is imported or read when a spec validates. ``rag-crucible
    eval``, ``scan --target`` and ``submit`` (inline only) run a spec with a
    target (``rag_crucible.eval.run.open_target``); the API refuses one."""

    build: str = Field(min_length=1)  # path/to/file.py:attr or package.module:attr
    app_dir: Path | None = None  # first on sys.path for a module ref
    load: str | None = None  # path -> str | None, for corpus files Crucible cannot load
    input_key: str | None = None  # call a runnable with {input_key: question}
    contexts_key: str | None = None  # read contexts from this key instead of the aliases
    refusals: RefusalsConfig | None = None
    stores: tuple[str, ...] = ()  # vector-store SDKs your code may use, acknowledged here
    code_sha256: str | None = None  # the ref file's digest the spec was written for
    timeout_s: float | None = Field(default=300.0, gt=0.0)  # per answer call; None: no limit
    build_timeout_s: float | None = Field(default=None, gt=0.0)  # per build; None: no limit
    concurrency: int = Field(default=1, ge=1)  # target calls in flight, across suites

    @model_validator(mode="before")
    @classmethod
    def _t4_keys_named(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            for key, what in _T4_TARGET_KEYS.items():
                if key in data:
                    raise ValueError(
                        f"target.{key}: {what} arrives in a later version of rag-crucible; "
                        "this version runs Python lab targets (target.build) only"
                    )
        return data


# What a spec with a target defaults to where a managed spec defaults to
# Crucible's own pipeline (RFC §3.4): no chunker (the build chunks), no
# filters (the target sees the corpus as loaded), shallower cutoffs that the
# target's own depth bounds, no rerank lift, and the one security arm an
# external target runs, `none`.
_TARGET_RETRIEVAL_K_VALUES = (1, 3, 5, 10)

PIPELINE_WITH_TARGET = (
    "your target is the pipeline under test; `pipeline:` configures Crucible's own "
    "pipeline, which this run does not build"
)
INDEX_WITH_TARGET = (
    "your target builds its own index; `index:` configures Crucible's own index, which "
    "this run does not build"
)
CHUNKER_WITH_TARGET = "your build chunks its own documents; drop ingest.chunker"
# What the surfaces that do not run a spec with a target say of one. `rag-crucible
# eval` and `scan --target` run it (RFC T2c, T3); `submit` runs it inline, in its
# own process, never queued for a worker (RFC §6.4); the API never does.
TARGET_SPEC_QUEUE_ONLY_REFUSAL = (
    "a Python target runs in this process only; drop --queue-only (a background worker "
    "never imports a target's code)"
)
TARGET_SPEC_API_REFUSAL = (
    "a spec with a target runs your own Python code, which the API never accepts; run it "
    "from the command line with `rag-crucible eval` or `rag-crucible submit`"
)
NO_NONE_ARM = (
    "security.defenses must include none: an external target is measured as built, under "
    "the none arm; the other arms are defenses inside Crucible's own pipeline"
)


class RunSpec(StrictConfig):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$", max_length=64)
    seed: int = 42
    corpus: CorpusConfig
    ingest: IngestConfig = IngestConfig()
    # None only in a spec with a target (the validators below say so); read
    # them through managed_pipeline and managed_index.
    index: IndexConfig | None = IndexConfig()
    pipeline: PipelineConfig | None
    suites: SuitesConfig | None = None
    # Your own RAG as the system under test (RFC §3.1). Absent from a managed
    # spec's canonical JSON, so its spec_hash is what it was before targets.
    target: TargetConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def _target_defaults(cls, data: Any) -> Any:
        """A spec with a target gets the target's defaults where it leaves a key
        out (RFC §3.4), before validation, so they are written into its
        canonical JSON and re-validate from it."""
        if not isinstance(data, Mapping) or data.get("target") is None:
            return data
        raw = dict(data)
        raw.setdefault("pipeline", None)
        raw.setdefault("index", None)
        ingest = raw.get("ingest")
        if ingest is None or isinstance(ingest, Mapping):
            ingest = dict(ingest or {})
            ingest.setdefault("chunker", None)
            ingest.setdefault("filters", ())
            raw["ingest"] = ingest
        suites = raw.get("suites")
        if isinstance(suites, Mapping):
            suites = dict(suites)
            retrieval = suites.get("retrieval")
            if isinstance(retrieval, Mapping):
                retrieval = dict(retrieval)
                retrieval.setdefault("k_values", _TARGET_RETRIEVAL_K_VALUES)
                retrieval.setdefault("rerank_lift", False)
                suites["retrieval"] = retrieval
            security = suites.get("security")
            if isinstance(security, Mapping):
                security = dict(security)
                security.setdefault("defenses", ("none",))
                suites["security"] = security
            raw["suites"] = suites
        return raw

    @model_validator(mode="after")
    def _target_consistent(self) -> RunSpec:
        if self.target is None:
            if self.pipeline is None:
                raise ValueError(
                    "pipeline is required: it configures the pipeline this run evaluates "
                    "(or name your own system under test with target.build)"
                )
            if self.index is None:
                raise ValueError("index is required without a target; leave it out for faiss")
            if self.ingest.chunker is None:
                raise ValueError("ingest.chunker is required without a target")
            return self
        if self.pipeline is not None:
            raise ValueError(PIPELINE_WITH_TARGET)
        if self.index is not None:
            raise ValueError(INDEX_WITH_TARGET)
        if self.ingest.chunker is not None:
            raise ValueError(CHUNKER_WITH_TARGET)
        if (
            self.suites is not None
            and self.suites.security is not None
            and "none" not in self.suites.security.defenses
        ):
            raise ValueError(NO_NONE_ARM)
        return self

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_absent_target(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """A managed spec dumps exactly as it did before targets existed: no
        ``target`` key, so its canonical JSON and spec_hash are unchanged."""
        dumped: dict[str, Any] = handler(self)
        if self.target is None:
            dumped.pop("target", None)
        return dumped

    @property
    def managed_pipeline(self) -> PipelineConfig:
        """The pipeline Crucible builds for this spec. Raises for a spec with a
        target, whose pipeline is the target's own."""
        if self.pipeline is None:
            raise ValueError(f"spec {self.name!r} has a target, not a pipeline of Crucible's")
        return self.pipeline

    @property
    def managed_index(self) -> IndexConfig:
        """The index Crucible builds for this spec. Raises for a spec with a
        target, which builds its own."""
        if self.index is None:
            raise ValueError(f"spec {self.name!r} has a target, which builds its own index")
        return self.index

    @property
    def managed_chunker(self) -> ChunkerConfig:
        """The chunker Crucible chunks this spec's corpus with. Raises for a
        spec with a target, whose build chunks its own documents."""
        if self.ingest.chunker is None:
            raise ValueError(f"spec {self.name!r} has a target, which chunks its own documents")
        return self.ingest.chunker

    @model_validator(mode="after")
    def _suites_consistent(self) -> RunSpec:
        if self.suites is None:
            return self
        # Retrieval cannot be scored without relevance labels. The answer-side
        # suites may operate on questions without retrieval or answer labels.
        if self.suites.retrieval is not None and self.corpus.qa is None:
            raise ValueError("the retrieval suite requires corpus.qa")
        # A target's depth is observed from its answers, not configured, so its
        # cutoffs are not checked against one (RFC §4.2 rule 4).
        if self.suites.retrieval is not None and self.pipeline is not None:
            k_max = max(self.suites.retrieval.k_values)
            if k_max > self.pipeline.retriever.k:
                raise ValueError(
                    f"retrieval.k_values includes {k_max} but retriever.k is "
                    f"{self.pipeline.retriever.k}; metrics@k cannot exceed retrieval depth"
                )
        return self

    def canonical_json(self) -> str:
        """Stable serialization: key-sorted, no whitespace. This exact string
        (and its hash) is persisted with results."""
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    def spec_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    def with_content_digests(self) -> RunSpec:
        """Return a spec pinned to the corpus bytes that exist right now."""
        corpus = self.corpus.model_copy(
            update={
                "documents_digest": _directory_digest(self.corpus.documents),
                "qa_digest": _file_digest(self.corpus.qa) if self.corpus.qa is not None else None,
            }
        )
        return self.model_copy(update={"corpus": corpus})

    def verify_content_digests(self) -> RunSpec:
        """Return this spec pinned to the corpus bytes on disk now, after
        checking they are the bytes it was already pinned to.

        Raises ``CorpusChangedError`` when a pinned digest no longer matches.
        A digest that was never pinned (``None``) is pinned, not checked.
        ``build_index`` and ``load_or_build_index`` call it before they read
        the corpus, and the worker and ``rag-crucible eval`` again after the
        suites ran (they re-read it), so new bytes never pass under an old
        digest.
        """
        live = self.with_content_digests()
        checks = (
            ("corpus.documents", self.corpus.documents, self.corpus.documents_digest),
            ("corpus.qa", self.corpus.qa, self.corpus.qa_digest),
        )
        observed = (live.corpus.documents_digest, live.corpus.qa_digest)
        for (field, path, pinned), now in zip(checks, observed, strict=True):
            if pinned is not None and pinned != now:
                found = now[:12] if now is not None else "no file"
                raise CorpusChangedError(
                    f"{field} changed since submission: {path} was pinned at "
                    f"{pinned[:12]} and is now {found}; resubmit the spec"
                )
        return live

    def require_questions(self) -> None:
        """Raise ``MissingQuestionsError`` when a configured suite needs
        questions and ``corpus.qa`` supplies none.

        A runnability check, not a schema rule: such a spec validates (a
        security-only spec without ``corpus.qa`` is valid), but cannot be
        evaluated until questions have a source. Callers run it before any
        index is built, so the misconfiguration fails fast.
        """
        if self.suites is None or self.corpus.qa is not None:
            return
        needing = ("retrieval", "faithfulness", "security")
        missing = tuple(name for name in needing if getattr(self.suites, name) is not None)
        if missing:
            raise MissingQuestionsError(missing)

    def ingest_fingerprint(self) -> str:
        """Hash of everything that shapes the index (corpus, filters, chunker,
        store, embedder). A saved index records this; querying with a spec
        whose fingerprint differs means the index is stale. Managed specs only:
        a target builds no saved index."""
        pipeline = self.managed_pipeline
        corpus_identity = {
            "documents_digest": self.corpus.documents_digest
            or _directory_digest(self.corpus.documents),
            "qa_digest": self.corpus.qa_digest
            or (_file_digest(self.corpus.qa) if self.corpus.qa is not None else None),
        }
        parts = {
            "corpus": corpus_identity,
            "ingest": self.ingest.model_dump(mode="json"),
            "index": self.managed_index.model_dump(mode="json"),
            "embedder": pipeline.embedder.model_dump(mode="json"),
        }
        blob = json.dumps(parts, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()


def identity_json_of(raw: Mapping[str, Any]) -> str:
    """The run's identity for queue deduplication, from a spec's JSON form.

    ``spec_hash`` hashes absolute paths, so the same spec over the same bytes
    in a moved directory hashes differently. This identity keeps every option
    but names content by digest: a corpus or QA path is dropped when its
    digest is pinned. It works on raw dicts, so stored rows written under an
    older ``RunSpec`` compare without being validated by today's model.

    The judge cache keeps its full path. Under ``judge.mode=cached``, and
    under ``auto`` on a hit, its contents are the verdicts, and no digest of
    them is pinned, so the path is all that names them: two caches with the
    same file name in different directories are different runs. A moved
    spec directory with a judge cache inside it is therefore a new run (a
    missed deduplication, never a wrong result).

    L3/C2 will fold the tool version and commit in here; until then a code
    change alone does not change the identity.
    """
    identity = copy.deepcopy(dict(raw))
    corpus = identity.get("corpus")
    if isinstance(corpus, dict):
        if corpus.get("documents_digest") is not None:
            corpus.pop("documents", None)
        if corpus.get("qa_digest") is not None:
            corpus.pop("qa", None)
    return json.dumps(identity, sort_keys=True, separators=(",", ":"))


def _file_digest(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"content file not found: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _directory_digest(root: Path) -> str:
    if not root.is_dir():
        raise ValueError(f"content directory not found: {root}")
    leaves = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        source = path.relative_to(root).as_posix()
        leaves.append(f"{source}\0{_file_digest(path)}")
    return hashlib.sha256("\n".join(leaves).encode()).hexdigest()
