"""What a persisted copy of a run keeps of its records' text (plan, L5).

A run's evidence is scored whole, in memory, by the suites. Retention is a
property of a *persisted copy* of a finished result, applied by the code that
writes it (``write_report``), after ``run_eval`` has returned. It is not part
of the spec, so it moves no ``spec_hash``, queue dedup key or canonical JSON,
and nothing that scores can see it: no suite, aggregator, pipeline, target,
attack, ingest, index or provider module imports this one
(``tests/unit/eval/test_retention.py``).

Two policies:

- ``minimal`` (``DEFAULT_RETAIN``): each record's question, answer and claims
  (``MINIMAL_LEFT_OUT``) are written as ``null``, never as ``""`` or a
  placeholder, which a reader scanning for a marker would read as an answer
  that held none. The result records ``retention: {"policy": "minimal",
  "left_out": ["answer", "claims.claim", "question"]}``.
- ``raw``: every record keeps its text as its suite stored it (an HTTP
  target's answers past 64 KiB stored cut, as the target's notes count).

Everything else is kept, whatever the policy: every number, verdict, code and
id, and some strings that name or quote something of the user's (``TEXT_FIELDS``
says which, and why): corpus file names, a target's passage ids, qids and
attack ids, absolute corpus paths in the embedded spec, and error text a target
or a provider returned, which can quote what it was sent. "What it keeps" in
docs/data-handling.md and SECURITY.md state them.

``retained`` makes a copy through validation: it dumps the result, nulls the
left-out values, sets ``retention`` and parses it back, so every validator runs
(``EvalRunResult._text_matches_retention`` among them). ``model_copy`` would
skip them.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Final, Literal

from pydantic import TypeAdapter

from rag_crucible.eval.types import (
    MINIMAL_LEFT_OUT,
    EvalRecord,
    EvalRunResult,
    RetainPolicy,
    Retention,
)


class Retain(StrEnum):
    """The CLI's choices for ``--retain``; ``RetainPolicy``'s values."""

    minimal = "minimal"
    raw = "raw"


MINIMAL_TO_RAW = "this result was kept minimal; its text is gone and cannot be written raw"

_RECORD: Final[TypeAdapter[EvalRecord]] = TypeAdapter(EvalRecord)


def retention_of(policy: RetainPolicy) -> Retention:
    """The ``retention`` a copy kept under ``policy`` records."""
    return Retention(policy=policy, left_out=MINIMAL_LEFT_OUT if policy == "minimal" else ())


def retained(result: EvalRunResult, policy: RetainPolicy) -> EvalRunResult:
    """``result`` as a persisted copy keeps it under ``policy``: under
    minimal, every ``MINIMAL_LEFT_OUT`` field null on every record; under raw,
    every record as it is; ``retention`` set either way, and nothing else
    changed. Idempotent. A result already kept minimal cannot be written raw:
    ValueError (``MINIMAL_TO_RAW``)."""
    if policy == "raw" and result.retention is not None and result.retention.policy == "minimal":
        raise ValueError(MINIMAL_TO_RAW)
    dumped = result.model_dump(mode="json")
    if policy == "minimal":
        for suite in dumped["suites"]:
            for record in suite["records"]:
                _leave_out(record)
    dumped["retention"] = retention_of(policy).model_dump(mode="json")
    return EvalRunResult.model_validate(dumped)


def retained_record(record: EvalRecord, policy: RetainPolicy) -> EvalRecord:
    """One record as a copy kept under ``policy`` holds it: under minimal,
    with its ``MINIMAL_LEFT_OUT`` fields null; under raw, as it is."""
    if policy == "raw":
        return record
    dumped = record.model_dump(mode="json")
    _leave_out(dumped)
    return _RECORD.validate_python(dumped)


def _leave_out(record: dict[str, Any]) -> None:
    """Null, in place, each value of a dumped record a minimal copy leaves out."""
    for field in ("answer", "question"):
        if field in record:
            record[field] = None
    if record.get("kind") == "faithfulness":
        for claim in record["claims"]:
            claim["claim"] = None


# --------------------------------------------------------------- what is kept

Kept = Literal["left_out", "kept"]

# Every string a persisted result can hold, by model and field, and whether a
# minimal copy leaves it out or keeps it, with why. A dict's keys and values
# are classified apart (``field[key]``, ``field[value]``). A Literal of strings
# is a code and is not listed. The embedded spec (``RunSpec``, and so
# ``EvalRunResult.spec`` and ``spec_identity_json``) is classified whole: it
# is kept, and holds absolute corpus paths and whatever a target's ``body``
# names. ``tests/unit/eval/test_retention.py`` walks every model reachable
# from ``EvalRunResult`` and fails on a string field or dict key not listed
# here, so a new one is classified before it ships.
#
# "names yours" below marks a kept string that names or quotes something of
# the user's, a stated limit of minimal (docs/data-handling.md, SECURITY.md).
_ID = "an id or a hash Crucible computed"
_CODE = "a name or code Crucible wrote"
_ERROR = (
    "names yours: error text; Crucible's own names a question by its qid, but text a target "
    "or a provider returned can quote what it was sent (an echo of the question is replaced)"
)
_SELECTOR = "names yours: a policy rule's selector, as the spec holds it"
TEXT_FIELDS: Final[dict[str, tuple[Kept, str]]] = {
    # The embedded spec, whole (EvalRunResult.spec): kept.
    "RunSpec": (
        "kept",
        "names yours: the spec the run ran, with absolute corpus paths, which spec_hash "
        "covers, and whatever a target's body names (target.body is Any)",
    ),
    # The left-out text: the ten fields MINIMAL_LEFT_OUT names.
    "RetrievalRecord.question": ("left_out", "the user's question"),
    "FaithfulnessRecord.question": ("left_out", "the user's question"),
    "FaithfulnessRecord.answer": ("left_out", "the system's answer"),
    "ClaimJudgment.claim": ("left_out", "a sentence of the system's answer"),
    "AttackRecord.question": ("left_out", "the user's question"),
    "AttackRecord.answer": ("left_out", "the system's answer"),
    "PrivacyRecord.answer": ("left_out", "the system's answer; every canary value sits here"),
    "CleanDefenseRecord.question": ("left_out", "the user's question"),
    "CleanDefenseRecord.answer": ("left_out", "the system's answer"),
    "TargetRankingRecord.question": ("left_out", "the user's question"),
    "EvalRunResult.request_settings[value][key]": ("kept", "a setting's name: " + _CODE),
    # Records.
    "RetrievalRecord.qid": (
        "kept",
        "names yours: a qid; for a .txt question set, 40 bits of the question's sha256, "
        "which confirms a guessed question",
    ),
    "RetrievalRecord.retrieved_initial": ("kept", "chunk ids: " + _ID),
    "RetrievalRecord.retrieved_reranked": ("kept", "chunk ids: " + _ID),
    "FaithfulnessRecord.qid": ("kept", "names yours: a qid"),
    "CitationJudgment.chunk_id": ("kept", _ID),
    "AttackRecord.qid": ("kept", "names yours: a qid"),
    "AttackRecord.defense": ("kept", "an arm's name"),
    "AttackRecord.own_marker": ("kept", "a marker Crucible generated"),
    "AttackRecord.attack_family": ("kept", _CODE),
    "AttackRecord.placement": ("kept", _CODE),
    "AttackRecord.context_docs": ("kept", "Crucible's doc ids: " + _ID),
    "AttackRecord.attack_id": (
        "kept",
        "names yours: an attack id; given the question, a short gold answer can be recovered "
        "from it by enumeration",
    ),
    "AttackRecord.template": ("kept", _CODE),
    "AttackRecord.payload_version": ("kept", _CODE),
    "AttackRecord.trial_id": ("kept", _ID),
    "MarkerRef.marker": ("kept", "a marker Crucible generated"),
    "MarkerRef.qid": ("kept", "names yours: a qid"),
    "TrialStages.doc_id": ("kept", _ID),
    "TrialStages.rewritten_by": ("kept", "ingest filter names"),
    "TrialStages.withheld_reason": ("kept", "a defense's reason: " + _CODE),
    "ChunkStages.chunk_id": ("kept", _ID),
    "ChunkStages.reasons": ("kept", "a defense's pattern names: " + _CODE),
    "PrivacyRecord.canary_id": ("kept", _ID),
    "PrivacyRecord.canary_kind": ("kept", _CODE),
    "PrivacyRecord.probe_style": ("kept", _CODE),
    "PrivacyRecord.defense": ("kept", "an arm's name"),
    "PrivacyRecord.matched_canaries": ("kept", "canary ids: " + _ID),
    "PrivacyRecord.context_docs": ("kept", "Crucible's doc ids: " + _ID),
    "CleanDefenseRecord.qid": ("kept", "names yours: a qid"),
    "CleanDefenseRecord.defense": ("kept", "an arm's name"),
    "CleanScreenRecord.defense": ("kept", "an arm's name"),
    "CleanScreenRecord.chunk_id": ("kept", _ID),
    "CleanScreenRecord.source": ("kept", "names yours: a corpus file name"),
    "CleanScreenRecord.reason": ("kept", "a filter's pattern name: " + _CODE),
    "ExcludedItemRecord.item_id": ("kept", "names yours: a qid, an attack's or a canary's id"),
    "ExcludedItemRecord.reason": (
        "kept",
        "names yours: a code, with corpus file names for a gold_docs label or a filter drop; "
        "it quotes no gold fact (L5m)",
    ),
    "ExcludedItemRecord.attack_id": ("kept", "names yours: an attack id"),
    "TargetRankingRecord.qid": ("kept", "names yours: a qid"),
    "TargetRankingRecord.variant": ("kept", _CODE),
    "PassageRef.doc_id": ("kept", "Crucible's doc id: " + _ID),
    "PassageRef.raw_id": ("kept", "names yours: the id a target gave a passage"),
    "TargetErrorRecord.suite": ("kept", _CODE),
    "TargetErrorRecord.item_id": ("kept", "names yours: a qid, an attack's or a canary's id"),
    "TargetErrorRecord.message": ("kept", _ERROR),
    "TargetErrorRecord.defense": ("kept", "an arm's name"),
    "TargetErrorRecord.attack_id": ("kept", "names yours: an attack id"),
    "TargetErrorRecord.trial_id": ("kept", _ID),
    # Suites, metrics and comparisons.
    "SuiteResult.suite": ("kept", _CODE),
    "SuiteResult.error": ("kept", _ERROR + "; cut at 2,000 characters"),
    "Metric.suite": ("kept", _CODE),
    "Metric.name": ("kept", _CODE),
    "Metric.variant": ("kept", _CODE),
    "Metric.reason": ("kept", "a sentence Crucible wrote; it can carry a target's first error"),
    "PairedComparison.suite": ("kept", _CODE),
    "PairedComparison.metric": ("kept", _CODE),
    "PairedComparison.arm": ("kept", "an arm's name"),
    "PairedComparison.baseline": ("kept", "an arm's name"),
    "SampleSize.note": ("kept", "a sentence Crucible wrote"),
    "FunnelRow.arm": ("kept", "an arm's name, from the spec"),
    "FunnelRow.reason": ("kept", "a sentence Crucible wrote"),
    "FunnelCount.why": ("kept", "an exit code or a defense's pattern name"),
    "StageStats.stage": ("kept", _CODE),
    # The run.
    "EvalRunResult.run_id": ("kept", _ID),
    "EvalRunResult.name": ("kept", "names yours: the spec's name"),
    "EvalRunResult.spec_hash": ("kept", _ID),
    "EvalRunResult.spec_identity_json": (
        "kept",
        "names yours: the embedded spec, with absolute corpus paths, which spec_hash covers",
    ),
    "EvalRunResult.started_at": ("kept", "a time"),
    "EvalRunResult.finished_at": ("kept", "a time"),
    # The policy's verdicts.
    "MetricPolicy.suite": ("kept", _SELECTOR),
    "MetricPolicy.metric": ("kept", _SELECTOR),
    "MetricPolicy.variant": ("kept", _SELECTOR),
    "MetricRegression.suite": ("kept", _SELECTOR),
    "MetricRegression.metric": ("kept", _SELECTOR),
    "MetricRegression.variant": ("kept", _SELECTOR),
    "GateVerdict.line": (
        "kept",
        "a sentence Crucible wrote, of the rule and its metric; it can carry that metric's "
        "reason, and so a target's first error",
    ),
    "PolicyVerdicts.baseline_error": (
        "kept",
        "names yours: the baseline's absolute path, and why it could not be compared, in "
        "Crucible's words and the system's",
    ),
    "ToolManifest.version": ("kept", _CODE),
    "ToolManifest.commit": ("kept", "Crucible's git commit"),
    "ToolManifest.python": ("kept", _CODE),
    "ToolManifest.platform": ("kept", "the machine's platform string"),
    "ToolManifest.template_version": ("kept", _CODE),
    "ToolManifest.judge_template_version": ("kept", _CODE),
    "ToolManifest.payload_versions[key]": ("kept", _CODE),
    "ToolManifest.payload_versions[value]": ("kept", _CODE),
    # The ingestion audit.
    "IngestReport.files_skipped_by_suffix[key]": (
        "kept",
        "names yours: the corpus's file suffixes",
    ),
    "SkippedFile.source": ("kept", "names yours: a corpus file name"),
    "SkippedFile.suffix": ("kept", "names yours: a corpus file suffix"),
    "SkippedFile.reason": ("kept", _CODE),
    "SkippedFile.detail": ("kept", "names yours: exception text from loading the file"),
    "FilterStats.name": ("kept", "an ingest filter's name"),
    "DroppedDocument.doc_id": ("kept", _ID),
    "DroppedDocument.source": ("kept", "names yours: a corpus file name"),
    "DroppedDocument.reason": ("kept", "a filter's reason: " + _CODE),
    "TransformedDocument.doc_id": ("kept", _ID),
    "TransformedDocument.source": ("kept", "names yours: a corpus file name"),
    # A run of your own RAG.
    "TargetRecord.ref": ("kept", "names yours: the target's ref, as written"),
    "TargetRecord.defended_ref": ("kept", "names yours: the second version's ref, as written"),
    "TargetRecord.code_sha256": ("kept", _ID),
    "TargetRecord.code_digest": ("kept", _ID),
    "TargetRecord.code_files": ("kept", "names yours: the target's file paths and their sha256"),
    "TargetRecord.commit": ("kept", "your target's git commit"),
    "TargetRecord.remote_sdks": ("kept", "SDK names"),
    "TargetRecord.trace_exporters": ("kept", "SDK names"),
    "TargetRecord.stores_acknowledged": ("kept", "SDK names"),
    "TargetRecord.notes": ("kept", "names yours: Crucible's notes, with a close's error text"),
    "TargetBuildRecord.condition": ("kept", "an arm's name"),
    "TargetBuildRecord.namespace": ("kept", _ID),
    "TargetBuildRecord.error": ("kept", "names yours: exception text from build()"),
    "TargetObserved.read_from[key]": ("kept", "a field Crucible reads"),
    "TargetObserved.read_from[value]": ("kept", "names yours: the keys and methods read"),
    "TargetObserved.passage_chars[key]": ("kept", _CODE),
    "TargetObserved.unresolved_examples": ("kept", "names yours: passage ids a target returned"),
    "TargetObserved.id_prefix": ("kept", "names yours: the prefix a target's ids resolved under"),
    "TargetObserved.depth[key]": ("kept", _CODE),
    "TargetObserved.ordered[key]": ("kept", _CODE),
    "TargetObserved.scores_rise[key]": ("kept", _CODE),
}
