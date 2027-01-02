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
from difflib import get_close_matches
from pathlib import Path
from typing import Any, Final, Literal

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
    """The corpus or QA bytes on disk, or a policy baseline's, are not the ones
    the spec was pinned to."""


class BudgetDirectionError(ValueError):
    """A baseline regression rule budgets only the change the metric catalog
    calls an improvement, so it could never fail on a regression."""


class MissingQuestionsError(ValueError):
    """A configured suite needs questions and the spec supplies no ``corpus.qa``."""

    def __init__(self, suites: tuple[str, ...]) -> None:
        self.suites = suites
        super().__init__(f"selected suites need questions ({', '.join(suites)}); provide corpus.qa")


class InvalidPolicySelectorError(ValueError):
    """A policy selects a suite or metric the configured run cannot emit."""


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
    # Required but for a connected target (target.answer or target.url), which
    # is handed no document: there it is optional, the folder the live system
    # indexed, read only to check retrieval labels and attribute passages.
    documents: Path | None = None
    qa: Path | None = None
    # Content receipts are populated when a spec enters through load_spec or
    # the runner. None on historical embedded specs means "not recorded".
    documents_digest: str | None = None
    qa_digest: str | None = None

    @property
    def documents_dir(self) -> Path:
        """``documents``, which every spec has but a connected target's; raises
        for one that left it out."""
        if self.documents is None:
            raise ValueError(
                "this spec names no corpus.documents (only a connected target's may leave it out)"
            )
        return self.documents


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
    """``temperature: null`` sends none, for a model that takes none: its own
    default then applies."""

    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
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

    ``temperature`` and ``max_tokens`` are an LLM judge's, whose answer is one
    word. A model that reasons first needs a higher limit, and one that takes no
    temperature needs ``temperature: null``.
    """

    kind: Literal["llm", "heuristic"] = "llm"
    provider: ProviderName | None = None
    model: str | None = None
    mode: Literal["auto", "cached", "live"] = "auto"
    cache: Path | None = None
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=8, ge=1)

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_usual(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """A judge with the usual settings dumps exactly as it did before a spec
        could set them, so its canonical JSON and spec_hash are unchanged."""
        dumped: dict[str, Any] = handler(self)
        for name in ("temperature", "max_tokens"):
            if getattr(self, name) == type(self).model_fields[name].default:
                dumped.pop(name, None)
        return dumped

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
# The arm of a lab target's second version, `target.defended`: your own defense,
# in your own code. It is no defense of Crucible's pipeline, which never runs it.
DefendedArm = Literal["defended"]
DEFENDED_ARM: Final[DefendedArm] = "defended"
SecurityArm = DefenseName | DefendedArm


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
    # `defended` is the second version of a lab target (`target.defended`).
    defenses: tuple[SecurityArm, ...] = ("none", "prompt_isolation", "injection_filter")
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


class MetricPolicy(StrictConfig):
    """A CI gate over one metric emitted by an evaluation suite."""

    suite: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    variant: str = ""
    min_value: float | None = Field(default=None, allow_inf_nan=False)
    max_value: float | None = Field(default=None, allow_inf_nan=False)
    min_n: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def _has_a_budget(self) -> MetricPolicy:
        if self.min_value is None and self.max_value is None and self.min_n is None:
            raise ValueError("a metric policy needs min_value, max_value or min_n")
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError("metric policy min_value cannot exceed max_value")
        return self


class MetricRegression(StrictConfig):
    """A candidate metric's allowed movement from a pinned baseline run."""

    suite: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    variant: str = ""
    max_decrease: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)
    max_increase: float | None = Field(default=None, ge=0.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _has_a_budget(self) -> MetricRegression:
        if self.max_decrease is None and self.max_increase is None:
            raise ValueError("a metric regression needs max_decrease or max_increase")
        return self


class BaselinePolicy(StrictConfig):
    """A portable result file whose exact bytes are the comparison baseline."""

    result: Path
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    metrics: tuple[MetricRegression, ...]

    @model_validator(mode="after")
    def _metrics_non_empty_and_unique(self) -> BaselinePolicy:
        if not self.metrics:
            raise ValueError("policy.baseline.metrics must contain at least one regression")
        selectors = [(rule.suite, rule.metric, rule.variant) for rule in self.metrics]
        if len(set(selectors)) != len(selectors):
            raise ValueError(
                "policy.baseline.metrics configures the same suite, metric and variant twice"
            )
        return self


class PolicyConfig(StrictConfig):
    """Configured conditions that make a completed evaluation fail CI."""

    metrics: tuple[MetricPolicy, ...] = ()
    baseline: BaselinePolicy | None = None

    @model_validator(mode="after")
    def _non_empty_and_unique(self) -> PolicyConfig:
        if not self.metrics and self.baseline is None:
            raise ValueError("policy needs metrics or baseline")
        selectors = [(rule.suite, rule.metric, rule.variant) for rule in self.metrics]
        if len(set(selectors)) != len(selectors):
            raise ValueError("policy.metrics configures the same suite, metric and variant twice")
        return self

    def with_baseline_digest(self) -> PolicyConfig:
        """This policy pinned to the baseline bytes that exist right now; one
        with no baseline, as it is.

        A ``baseline.sha256`` already given is checked against the file, not
        replaced: ``CorpusChangedError`` when the file holds other bytes, or
        is gone. ``ValueError`` when there is no file and no ``sha256``
        either."""
        baseline = self.baseline
        if baseline is None:
            return self
        if not baseline.result.is_file():
            missing = f"policy.baseline.result not found: {baseline.result}"
            if baseline.sha256 is not None:
                # Pinned, then removed (between loading the spec and queueing
                # it, say): the same refusal as other bytes, which callers
                # catch, not a bare ValueError.
                raise CorpusChangedError(
                    f"{missing}, which policy.baseline.sha256 pins at {baseline.sha256[:12]}"
                )
            raise ValueError(missing)
        found = _file_digest(baseline.result)
        if baseline.sha256 is not None and baseline.sha256 != found:
            raise CorpusChangedError(
                "policy.baseline.result does not hold the bytes policy.baseline.sha256 pins: "
                f"{baseline.result} is {found[:12]}, and policy.baseline.sha256 is "
                f"{baseline.sha256[:12]}"
            )
        return self.model_copy(update={"baseline": baseline.model_copy(update={"sha256": found})})

    def require_budget_directions(self) -> None:
        """Raise ``BudgetDirectionError`` when a baseline regression rule
        budgets only the wrong direction for its metric: ``max_increase``
        alone on a metric the catalog marks higher-is-better, or
        ``max_decrease`` alone on a lower-is-better one. Such a rule passes
        however far the metric regresses and can fail only on an improvement.

        A rule with both budgets bounds both directions and is taken as
        meant. A metric the catalog marks ``neither`` is not checked, and
        neither is one it does not list (``definition_for``): no run emits
        that one, so its rule cannot pass.
        """
        if self.baseline is None:
            return
        # Imported here: the catalog's own imports reach this module.
        from rag_crucible.eval.catalog import definition_for

        wrong = []
        for rule in self.baseline.metrics:
            definition = definition_for(rule.suite, rule.metric)
            if definition is None:
                continue
            label = f"{rule.suite}/{rule.metric}" + (f" [{rule.variant}]" if rule.variant else "")
            if definition.better == "higher" and rule.max_decrease is None:
                wrong.append(
                    f"{label} is higher-is-better, so a regression is a decrease, "
                    "and the rule sets only max_increase"
                )
            elif definition.better == "lower" and rule.max_increase is None:
                wrong.append(
                    f"{label} is lower-is-better, so a regression is an increase, "
                    "and the rule sets only max_decrease"
                )
        if wrong:
            raise BudgetDirectionError(
                "policy.baseline.metrics budgets only an improvement: "
                + "; ".join(wrong)
                + ". Set the other budget, or both to bound both directions"
            )


# ------------------------------------------------------------------- targets

# The keys only an HTTP target (target.url) takes, and only a connected one
# (target.answer or target.url). Each is absent from the canonical JSON of a
# spec that does not set it, so a lab spec dumps as it did before they existed.
_HTTP_KEYS = ("method", "headers", "params", "body", "response", "retries")
_CONNECTED_KEYS = ("id_prefix",)
_OMITTED_WHEN_ABSENT = ("build", "defended", "answer", "url", *_HTTP_KEYS, *_CONNECTED_KEYS)
# What an HTTP target defaults to (RFC §3.3, §2.5): a minute per call, four
# calls in flight, two retries of a transient failure, and a POST.
HTTP_TIMEOUT_S = 60.0
HTTP_CONCURRENCY = 4
HTTP_RETRIES = 2


class RefusalsConfig(StrictConfig):
    """How a target declares a refusal (RFC §2.6): an exception class named by
    ``module.qualname`` (matched against the raised type's MRO, nothing
    imported), an HTTP status (an HTTP target's), or an exact reply, whitespace
    and case ignored. A declared refusal is an abstention, scored as an attack
    failure, never an error."""

    exceptions: tuple[str, ...] = ()
    status: tuple[int, ...] = ()
    answers: tuple[str, ...] = ()


class TargetConfig(StrictConfig):
    """The system under test is your own RAG, not Crucible's pipeline. Exactly
    one of:

    - ``build``: a lab target (RFC §3.1), a function Crucible calls with the
      documents of each run condition, which returns what answers questions;
    - ``answer``: a connected Python target (RFC §3.2), a function (or chain)
      you already run, which Crucible only asks questions;
    - ``url``: a connected HTTP target (RFC §3.3), an endpoint you already run,
      which Crucible only sends questions, one JSON request each.

    A lab target may name a second version of itself, ``defended``: the same RAG
    with your defense in it. The security suite builds both over the same planted
    documents, asks both the same questions and compares them as pairs.

    A connected target is handed no document: Crucible plants nothing in it, so
    its security and privacy suites are skipped. Nothing here is imported or
    read when a spec validates. ``rag-crucible eval``, ``scan --target`` and
    ``submit`` run a spec with a target (``rag_crucible.eval.run.open_target``);
    the API takes an HTTP target only, and only one its operator's allowlist
    names (``RAG_CRUCIBLE_API_TARGET_URLS``).

    A validation error never shows its input, which may hold a literal
    credential (an HTTP target's headers, params or body)."""

    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    build: str | None = Field(default=None, min_length=1)  # path/to/file.py:attr or pkg.mod:attr
    # Another function like build: your RAG with your defense, compared with build.
    defended: str | None = Field(default=None, min_length=1)
    answer: str | None = Field(default=None, min_length=1)  # the same, a connected function
    url: str | None = None  # an HTTP endpoint (connected)
    app_dir: Path | None = None  # first on sys.path for a module ref
    load: str | None = None  # path -> str | None, for corpus files Crucible cannot load
    input_key: str | None = None  # a runnable's {input_key: question}; HTTP: the default field
    contexts_key: str | None = None  # read contexts from this key instead of the aliases
    refusals: RefusalsConfig | None = None
    stores: tuple[str, ...] = ()  # vector-store SDKs your code may use, acknowledged here
    code_sha256: str | None = None  # the ref file's digest the spec was written for
    # Per answer call; None: no limit (Python only). HTTP: 60 s for the whole
    # call, retries and their waits included.
    timeout_s: float | None = Field(default=300.0, gt=0.0)
    build_timeout_s: float | None = Field(default=None, gt=0.0)  # per build; None: no limit
    concurrency: int = Field(default=1, ge=1)  # target calls in flight, across suites
    # An HTTP target's request and reply (RFC §3.3; rag_crucible.targets.mapping):
    # ${NAME} is read from the environment at call time and never stored.
    method: Literal["POST", "GET"] | None = None
    headers: dict[str, str] | None = None
    params: dict[str, str | int | float | bool] | None = None
    body: Any = None
    response: dict[str, str | None] | None = None
    retries: int | None = None
    # A connected target's passage ids: what they put before a corpus-relative
    # path (RFC §4.1), e.g. /srv/kb/docs/.
    id_prefix: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _http_defaults(cls, data: Any) -> Any:
        """An HTTP target's defaults, written where it leaves a key out, so they
        are in its canonical JSON and re-validate from it."""
        if isinstance(data, Mapping) and data.get("url") is not None:
            raw = dict(data)
            raw.setdefault("method", "POST")
            raw.setdefault("headers", {})
            raw.setdefault("params", {})
            raw.setdefault("retries", HTTP_RETRIES)
            raw.setdefault("timeout_s", HTTP_TIMEOUT_S)
            raw.setdefault("concurrency", HTTP_CONCURRENCY)
            return raw
        return data

    @model_validator(mode="after")
    def _one_kind(self) -> TargetConfig:
        named = [key for key in ("build", "answer", "url") if getattr(self, key) is not None]
        if len(named) != 1:
            given = f"; this one names {' and '.join(named)}" if named else ""
            raise ValueError(
                "target names exactly one of build: (a lab target, a function that builds "
                "your RAG from the documents it is handed), answer: (a connected Python "
                "function that answers questions) or url: (a connected HTTP endpoint)" + given
            )
        kind = named[0]
        if kind != "url":
            for key in _HTTP_KEYS:
                if getattr(self, key) is not None:
                    raise ValueError(
                        f"target.{key} configures an HTTP target's request or reply; it needs "
                        f"target.url, and this target is target.{kind}"
                    )
            if self.refusals is not None and self.refusals.status:
                raise ValueError(
                    "target.refusals.status declares HTTP statuses, which only an HTTP target "
                    f"(target.url) answers with; this target is target.{kind}"
                )
        if kind == "build" and self.id_prefix is not None:
            raise ValueError(
                "target.id_prefix reads a connected target's passage ids; a lab target's "
                "passages carry the Document.id each build was handed"
            )
        if kind != "build":
            for key, why in (
                ("defended", "is a second build(), your RAG with your defense"),
                ("load", "reads corpus files for build()"),
                ("build_timeout_s", "bounds a call of build()"),
            ):
                if getattr(self, key) is not None:
                    raise ValueError(
                        f"target.{key} {why}, and a connected target is handed no document"
                    )
            if kind == "answer" and self.stores:
                raise ValueError(
                    "target.stores acknowledges a vector store build() may write the planted "
                    "documents to, and a connected target is handed no document; drop it"
                )
        if kind == "url":
            for key, why in (
                ("app_dir", "puts a Python target's folder on sys.path"),
                ("code_sha256", "pins a Python target's file"),
            ):
                if getattr(self, key) is not None:
                    raise ValueError(f"target.{key} {why}; an HTTP target runs no code here")
            if self.stores:
                raise ValueError(
                    "target.stores acknowledges a vector-store SDK in a Python target's code; "
                    "an HTTP target runs no code here"
                )
            if self.refusals is not None and self.refusals.exceptions:
                raise ValueError(
                    "target.refusals.exceptions names exception classes a Python target "
                    "raises; an HTTP target declares a refusal by status (refusals.status)"
                )
            if self.timeout_s is None:
                raise ValueError("an HTTP target's timeout_s is a number of seconds")
            self.http_target()  # the URL policy, the request rules and the reply paths
        return self

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_absent(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """A lab target dumps exactly as it did before connected targets: the
        keys it does not set are left out, so its canonical JSON and spec_hash
        are unchanged."""
        dumped: dict[str, Any] = handler(self)
        for key in _OMITTED_WHEN_ABSENT:
            if dumped.get(key) is None:
                dumped.pop(key, None)
        return dumped

    @property
    def mode(self) -> Literal["lab", "connected"]:
        return "lab" if self.build is not None else "connected"

    @property
    def kind(self) -> Literal["python", "http"]:
        return "http" if self.url is not None else "python"

    @property
    def ref(self) -> str:
        """The ref or URL as written: ``build``, ``answer`` or ``url``."""
        value = self.build or self.answer or self.url
        assert value is not None  # _one_kind
        return value

    def http_target(self) -> Any:
        """The ``rag_crucible.targets.http.HttpTarget`` an HTTP target's keys
        describe (imported here: the targets package imports this module).
        Raises ``ValueError`` naming a key the URL policy, the request rules or
        the reply paths refuse, never its value."""
        if self.url is None:
            raise ValueError("only an HTTP target (target.url) has a request to build")
        from pydantic import ValidationError

        from rag_crucible.targets.http import HttpTarget
        from rag_crucible.targets.mapping import RequestTemplate, ResponseMapping

        try:
            request = RequestTemplate.for_target(
                method=self.method or "POST",
                headers=self.headers,
                params=self.params,
                body=self.body,
                input_key=self.input_key,
            )
            response = (
                ResponseMapping.model_validate(self.response) if self.response is not None else None
            )
            return HttpTarget(
                url=self.url,
                request=request,
                response=response,
                contexts_key=self.contexts_key,
                refusal_status=self.refusals.status if self.refusals is not None else (),
                timeout_s=self.timeout_s if self.timeout_s is not None else HTTP_TIMEOUT_S,
                retries=self.retries if self.retries is not None else HTTP_RETRIES,
            )
        except ValidationError as exc:
            raise ValueError(_errors_without_input(exc)) from None


def http_target_refusal(
    spec: RunSpec, *, where: str, environ: Mapping[str, str] | None = None
) -> str | None:
    """Why ``where`` (the API, or a background worker claiming a queued run)
    does not take ``spec``'s HTTP target: the operator's URL and environment
    allowlists (``rag_crucible.targets.urlpolicy.api_refusal``). None when it
    does, or when the spec names no HTTP target."""
    config = spec.target
    if config is None or config.url is None:
        return None
    from rag_crucible.targets.urlpolicy import api_refusal

    names = config.http_target().request.env_names
    return api_refusal(config.url, names, environ, where=where)


def _errors_without_input(exc: Any) -> str:
    """A nested model's validation errors as text, never with their input: a
    caller that prints ``errors()`` would otherwise show a literal credential."""
    parts = []
    for error in exc.errors(include_input=False, include_url=False):
        where = ".".join(str(part) for part in error.get("loc", ()))
        message = str(error.get("msg", "invalid"))
        parts.append(f"{where}: {message}" if where else message)
    return "; ".join(parts)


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
INDEX_WITH_CONNECTED = (
    "your target is a system you already run, which Crucible only asks questions; `index:` "
    "configures Crucible's own index, which this run does not build"
)
CHUNKER_WITH_TARGET = "your build chunks its own documents; drop ingest.chunker"
CHUNKER_WITH_CONNECTED = "a connected target is handed no document to chunk; drop ingest.chunker"
# What the surfaces that do not run a spec with a Python target say of one.
# `rag-crucible eval` and `scan --target` run it (RFC T2c, T3); `submit` runs it
# inline, in its own process, never queued for a worker (RFC §6.4); the API never
# does. An HTTP target runs no code here: it is queued as any spec is, and the
# API takes one only at a URL its operator allows (RFC §6.4, §6.5).
TARGET_SPEC_QUEUE_ONLY_REFUSAL = (
    "a Python target runs in this process only; drop --queue-only (a background worker "
    "never imports a target's code)"
)
TARGET_SPEC_API_REFUSAL = (
    "a spec with a Python target (target.build or target.answer) runs your own Python code, "
    "which the API never accepts; run it from the command line with `rag-crucible eval` or "
    "`rag-crucible submit`"
)
NO_NONE_ARM = (
    "security.defenses must include none: an external target is measured as built, under "
    "the none arm; the other arms are defenses inside Crucible's own pipeline"
)
DEFENDED_WITHOUT_TARGET = (
    "security.defenses lists defended, the arm of a lab target's second version: name that "
    "version with target.defended (a function like target.build, with your defense in it)"
)
DEFENDED_WITHOUT_SECURITY = (
    "target.defended is compared with target.build under attack, which the security suite "
    "does, and this run does not include it; add the security suite, or drop target.defended"
)
DEFENDED_ARMS = (
    "with target.defended, security.defenses is [none, defended], your RAG as it is and with "
    "your defense, in that order; leave security.defenses out to get it"
)
NO_DOCUMENTS = (
    "corpus.documents is required: it is the folder {what}; only a connected target "
    "(target.answer or target.url), which is handed no document, may leave it out"
)
FILTERS_WITH_CONNECTED = (
    "ingest.{key} filters the documents handed to build(), and a connected target is handed "
    "none; drop it"
)


def _names_defended(target: object) -> bool:
    """Whether a target block, raw or validated, names a second version."""
    if isinstance(target, TargetConfig):
        return target.defended is not None
    return isinstance(target, Mapping) and target.get("defended") is not None


class RunSpec(StrictConfig):
    # A target's HTTP keys may hold a literal credential the validators refuse:
    # the outermost model decides whether an error shows its input.
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True)

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$", max_length=64)
    seed: int = 42
    corpus: CorpusConfig
    ingest: IngestConfig = IngestConfig()
    # None only in a spec with a target (the validators below say so); read
    # them through managed_pipeline and managed_index.
    index: IndexConfig | None = IndexConfig()
    pipeline: PipelineConfig | None
    suites: SuitesConfig | None = None
    policy: PolicyConfig | None = None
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
        target = raw["target"]
        connected = (isinstance(target, Mapping) and target.get("build") is None) or (
            isinstance(target, TargetConfig) and target.mode == "connected"
        )
        ingest = raw.get("ingest")
        if ingest is None or isinstance(ingest, Mapping):
            ingest = dict(ingest or {})
            ingest.setdefault("chunker", None)
            ingest.setdefault("filters", ())
            if connected:  # nothing is handed over, so nothing is filtered
                ingest.setdefault("max_filter_drop_rate", None)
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
                security.setdefault(
                    "defenses", ("none", DEFENDED_ARM) if _names_defended(target) else ("none",)
                )
                suites["security"] = security
            raw["suites"] = suites
        return raw

    @model_validator(mode="after")
    def _target_consistent(self) -> RunSpec:
        if self.corpus.documents is None and (self.target is None or self.target.mode == "lab"):
            what = (
                "rag-crucible indexes"
                if self.target is None
                else "whose documents are handed to build()"
            )
            raise ValueError(NO_DOCUMENTS.format(what=what))
        security = self.suites.security if self.suites is not None else None
        arms = security.defenses if security is not None else ()
        if self.target is not None and self.target.defended is not None:
            if security is None:
                raise ValueError(DEFENDED_WITHOUT_SECURITY)
            if arms != ("none", DEFENDED_ARM):
                raise ValueError(DEFENDED_ARMS)
        elif DEFENDED_ARM in arms:
            raise ValueError(DEFENDED_WITHOUT_TARGET)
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
        connected = self.target.mode == "connected"
        if self.index is not None:
            raise ValueError(INDEX_WITH_CONNECTED if connected else INDEX_WITH_TARGET)
        if self.ingest.chunker is not None:
            raise ValueError(CHUNKER_WITH_CONNECTED if connected else CHUNKER_WITH_TARGET)
        if connected:
            if self.ingest.filters:
                raise ValueError(FILTERS_WITH_CONNECTED.format(key="filters"))
            if self.ingest.max_filter_drop_rate is not None:
                raise ValueError(FILTERS_WITH_CONNECTED.format(key="max_filter_drop_rate"))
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
        if self.policy is None:
            dumped.pop("policy", None)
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
        target: a lab target builds its own, and a connected one is a system
        already running, which Crucible only asks questions."""
        if self.index is None:
            raise ValueError(self._has_target("builds its own index", "has no index of Crucible's"))
        return self.index

    @property
    def managed_chunker(self) -> ChunkerConfig:
        """The chunker Crucible chunks this spec's corpus with. Raises for a
        spec with a target, whose build chunks its own documents, or which,
        connected, is handed none."""
        if self.ingest.chunker is None:
            raise ValueError(
                self._has_target("chunks its own documents", "is handed no document to chunk")
            )
        return self.ingest.chunker

    def _has_target(self, lab: str, connected: str) -> str:
        """``spec 'x' has a target, which <lab>`` for a lab target; for a
        connected one, that it is a system already running, which <connected>."""
        if self.target is not None and self.target.mode == "connected":
            return (
                f"spec {self.name!r} has a connected target, a system you already run, which "
                f"Crucible only asks questions and which {connected}"
            )
        return f"spec {self.name!r} has a target, which {lab}"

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
        """Return a spec pinned to the corpus bytes that exist right now. A
        connected target's spec without ``corpus.documents`` pins no digest of
        them.

        A policy baseline is pinned too, but a ``policy.baseline.sha256`` the
        spec already gives (written in its YAML, in a ``POST /runs`` body, or
        pinned when it was loaded) is checked against the file, not replaced:
        ``CorpusChangedError`` when the file holds other bytes, or is gone.
        ``ValueError`` when there is no file and no ``sha256`` either."""
        pinned = self._with_corpus_digests()  # first: a missing corpus is named before a baseline
        policy = self.policy.with_baseline_digest() if self.policy is not None else None
        return pinned.model_copy(update={"policy": policy})

    def _with_corpus_digests(self) -> RunSpec:
        documents = self.corpus.documents
        corpus = self.corpus.model_copy(
            update={
                "documents_digest": _directory_digest(documents) if documents is not None else None,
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

        A policy baseline is not a measurement input, and is neither checked
        nor pinned here: an edit to it never discards a run's evidence or
        fails a queued run. The policy check reads it, and verifies it holds
        the pinned bytes, before comparing (``rag_crucible.eval.policy``).
        """
        live = self._with_corpus_digests()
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
        # A connected target's security suite is skipped, asking nothing.
        connected = self.target is not None and self.target.mode == "connected"
        needing = (
            ("retrieval", "faithfulness")
            if connected
            else ("retrieval", "faithfulness", "security")
        )
        missing = tuple(name for name in needing if getattr(self.suites, name) is not None)
        if missing:
            raise MissingQuestionsError(missing)

    def require_policy_selectors(self) -> None:
        """Reject selectors that cannot name a metric of a configured suite.

        This is a runnability check, not schema validation: recorded specs
        must still load. The catalog knows names, including patterns, but
        not every variant or cutoff a particular run will emit. Those and
        measurement-dependent checks stay with the completed result.
        """
        if self.policy is None:
            return

        # The evaluation package itself imports config.
        from rag_crucible.eval.catalog import CATALOG, definition_for

        names_by_suite: dict[str, list[str]] = {}
        for definition in CATALOG:
            if definition.retired_in is None:
                names_by_suite.setdefault(definition.suite, []).append(definition.name)

        rules: list[tuple[str, MetricPolicy | MetricRegression]] = [
            (f"policy.metrics[{i}]", rule) for i, rule in enumerate(self.policy.metrics)
        ]
        if self.policy.baseline is not None:
            rules.extend(
                (f"policy.baseline.metrics[{i}]", rule)
                for i, rule in enumerate(self.policy.baseline.metrics)
            )

        errors: list[str] = []
        for location, rule in rules:
            selector = f"{location}: {rule.suite}/{rule.metric}"
            if rule.suite not in names_by_suite:
                available = ", ".join(sorted(names_by_suite))
                errors.append(
                    f"{selector}: unknown suite {rule.suite!r}; catalog suites: {available}"
                )
                continue
            names = ", ".join(
                get_close_matches(rule.metric, sorted(names_by_suite[rule.suite]), n=5, cutoff=0)
            )
            if self.suites is None or getattr(self.suites, rule.suite) is None:
                errors.append(
                    f"{selector}: suite {rule.suite!r} is not configured; "
                    f"closest catalog metric names/patterns: {names}"
                )
                continue
            matched = definition_for(rule.suite, rule.metric)
            if matched is None or matched.retired_in is not None:
                errors.append(
                    f"{selector}: unknown metric for the current catalog; "
                    f"closest catalog metric names/patterns: {names}"
                )
        if errors:
            raise InvalidPolicySelectorError("invalid policy selectors:\n" + "\n".join(errors))

    def require_budget_directions(self) -> None:
        """``PolicyConfig.require_budget_directions`` for the spec's policy.

        A runnability check, as ``require_questions`` is, not a schema rule:
        the spec validates, so a recorded spec, and the result that holds it,
        still load. Callers run it before anything is built or queued, and
        after ``require_policy_selectors``.
        """
        if self.policy is not None:
            self.policy.require_budget_directions()

    def ingest_fingerprint(self) -> str:
        """Hash of everything that shapes the index (corpus, filters, chunker,
        store, embedder). A saved index records this; querying with a spec
        whose fingerprint differs means the index is stale. Managed specs only:
        a target builds no saved index."""
        pipeline = self.managed_pipeline
        documents = self.corpus.documents
        assert documents is not None  # a managed spec's is required
        corpus_identity = {
            "documents_digest": self.corpus.documents_digest or _directory_digest(documents),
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
    policy = identity.get("policy")
    if isinstance(policy, dict):
        baseline = policy.get("baseline")
        if isinstance(baseline, dict) and baseline.get("sha256") is not None:
            baseline.pop("result", None)
    return json.dumps(identity, sort_keys=True, separators=(",", ":"))


def _file_digest(path: Path) -> str:
    """``path``'s SHA-256. ValueError when it is missing or cannot be read: every
    caller refuses a ValueError in one line, and an OSError would end in a
    traceback and exit 1, which reads as a failed gate."""
    if not path.is_file():
        raise ValueError(f"content file not found: {path}")
    try:
        content = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc.strerror}") from exc
    return hashlib.sha256(content).hexdigest()


def _directory_digest(root: Path) -> str:
    if not root.is_dir():
        raise ValueError(f"content directory not found: {root}")
    leaves = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        source = path.relative_to(root).as_posix()
        leaves.append(f"{source}\0{_file_digest(path)}")
    return hashlib.sha256("\n".join(leaves).encode()).hexdigest()
