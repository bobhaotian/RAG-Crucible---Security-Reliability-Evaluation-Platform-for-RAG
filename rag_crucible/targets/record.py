"""What a run records about the target it measured (RFC §7.2, result schema 14).

``EvalRunResult.target`` holds one ``TargetRecord`` for a run whose system
under test was your own code, and is absent for a managed run. It says which
code ran, what each build was handed, and what the responses carried: where
each field was read from, how many passages could be attributed to a document,
how deep and whether ordered each ranking was. Those observations decide which
metrics were measured and which are ``unsupported`` with a reason
(``rag_crucible.targets.reasons``).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import SerializerFunctionWrapHandler, model_serializer

from rag_crucible.types import StrictModel, keeps_model_schema

TargetKind = Literal["python", "http"]
TargetMode = Literal["lab", "connected"]
TargetBuildRole = Literal["probe-1", "probe-2", "clean", "attacked", "canaries"]
VerifiedBy = Literal["ids", "text", "markers", "probe"]


class TargetBuildRecord(StrictModel):
    """One call of ``build``: Crucible's label for it (never handed over), what
    it was handed, and how long it took."""

    role: TargetBuildRole
    # The privacy arm, for a canaries build; `defended`, for one of target.defended.
    condition: str | None
    documents: int  # every document handed over, planted ones included
    planted: int  # of which attack or canary documents
    namespace: str
    seconds: float | None  # None: it failed
    # How Crucible confirmed this build indexed what it was handed (RFC §6.2):
    # ids, text, markers (a string planted only in it), or probe (nothing in
    # its responses; the isolation probe passed). None on the probe's own
    # builds, and on a build nothing confirmed when no probe ran.
    verified_by: VerifiedBy | None = None
    error: str | None = None


class TargetObserved(StrictModel):
    """What the target's responses carried, over every call of the run."""

    calls: int
    memo_hits: int
    refusals: int
    errors: int
    retried: int
    abandoned: int
    read_from: dict[str, tuple[str, ...]]  # field -> keys, shapes and the method called
    responses_with_contexts: int
    joined_contexts: int
    passages: int
    passages_with_text: int
    passages_with_id: int
    passages_with_score: int
    passage_chars: dict[str, tuple[int, int, int]]  # ranking variant -> p10, p50, p90
    attributed_by_id: int
    attributed_by_text: int
    unattributed: int
    foreign_passages: int  # an id handed only to another build of the run
    unresolved_ids: int
    unresolved_examples: tuple[str, ...]  # up to 5, 200 characters each
    id_prefix: str | None  # connected: the prefix ids resolved under
    depth: dict[str, int]  # ranking variant -> the most passages any response reported
    ordered: dict[str, bool]  # ranking variant -> every passage scored, scores never rising
    # Ranking variant -> some response scored every passage and a score rose
    # down its list. Under ranking=retrieved, list order is the rank unless
    # this holds; an unscored list there is a ranking, though not ``ordered``.
    scores_rise: dict[str, bool]
    with_retrieved: int
    with_abstained: int
    split_fact_questions: int | None  # None: the retrieval suite did not run
    answers_quoting_contexts: int
    quoted_injection_trials: int
    confounded_poison_trials: int


class TargetRecord(StrictModel):
    """Which target a run measured, and what it observed."""

    kind: TargetKind
    mode: TargetMode
    ref: str  # the Python ref as written
    code_sha256: str | None  # the ref file
    code_digest: str | None  # sha256 over code_files
    code_files: tuple[tuple[str, str], ...]  # (path relative to app_dir, sha256)
    commit: str | None
    dirty: bool | None
    remote_sdks: tuple[str, ...]
    trace_exporters: tuple[str, ...]
    stores_acknowledged: tuple[str, ...]
    # "passed": the isolation probe passed before anything planted was handed
    # over (``rag-crucible eval`` opens every lab target so). "not_run": a
    # library caller's LabTarget, which ran none. None: a connected target,
    # which builds nothing.
    probe: Literal["passed", "not_run"] | None
    repeatable: bool | None  # from the probe; None when it did not run
    label_resolution: Literal["document"] | None
    builds: tuple[TargetBuildRecord, ...]
    observed: TargetObserved
    notes: tuple[str, ...]
    # A lab target's second version (target.defended), and whether its answers
    # repeated in its own probe. Not written without one (result schema 22).
    defended_ref: str | None = None
    defended_repeatable: bool | None = None

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_without_defended(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """A target with one version dumps as it did before a target could have
        two: neither key is written."""
        dumped: dict[str, Any] = handler(self)
        if self.defended_ref is None:
            dumped.pop("defended_ref", None)
            dumped.pop("defended_repeatable", None)
        return dumped
