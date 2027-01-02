"""Data contracts for evaluation results.

Every headline number is backed by per-item records — a metric is never
reported without the evidence to audit it. ``variant`` is how one run carries
its own comparisons (``rerank=on`` / ``rerank=off`` now; defense conditions in
Phase 4); the result store and dashboard key on it.

**Stored results are versioned.** ``EvalRunResult.schema_version`` names the
shape an artifact was written in; ``rag_crucible.eval.migrate`` upgrades older ones
on read. The rule that governs every migration: a field an older writer did not
record reads as ``None`` — *unavailable* — and never as a value. An empty tuple
means "measured, and nothing matched"; ``None`` means "this version did not
look". Collapsing the two is how a run that never measured cross-attack
contamination comes to report zero of it.

**A metric says whether it was measured.** ``Metric.state`` is ``"measured"``
exactly when ``value`` carries a number; every other state carries a
``reason`` and no value. So a metric that could not be computed can be
emitted with its reason instead of being omitted or written as 0.0, and "this
run did not measure it" stays distinct from "this run measured zero".

**A metric says what it was computed over.** ``n`` is the number of units in
its denominator (questions, answers, trials, probes, chunks, citations; for a
count, the units examined), and ``n_excluded`` the units in its scope left out
because they were not eligible, such as questions with no retrieval label. A
partially labelled set is scored over its labelled part, and the count of what
was left out travels with the number. ``rag_crucible.eval.catalog`` defines,
for every metric, which units are eligible and what an empty sample means.

**A rate says how sure it is.** A measured rate carries a 95% interval
(``ci_low``, ``ci_high``) and the ``method`` that produced it
(``rag_crucible.eval.stats``); a share of units carries ``k``, its successes,
so 4 of 10 is stored, not reconstructed from a value rounded to four places;
and a rate whose units share a cluster (the trials of one target question,
the probes of one canary) carries ``n_clusters``, which its interval
resamples. The value stays the pooled ``k / n``. All five are ``None`` on a
count, on a metric that was not measured, and on any metric written before
result schema 12: not recorded, never zero.

**Two arms are compared as pairs.** The security suite's defense arms run
over the same targets on one attacked index, so a target's outcome under one
arm and under another are a pair. ``SuiteResult.comparisons`` holds one
``PairedComparison`` per arm against another: the 2x2 table of paired
outcomes, the risk difference with Newcombe's paired interval and the method
that made it (``rd_method``: ``newcombe_method10`` from result schema 15,
``newcombe_paired``, method 8, at schemas 13 and 14), exact McNemar's p, its
Holm adjustment within a prespecified family, and flags for what the numbers
cannot show (``rag_crucible.eval.paired``). ``None`` on a suite that makes no
comparison, and on every result written before schema 13.

**A suite says what it was asked for.** ``SuiteResult.sample_sizes`` records,
for each sampled unit (poison and injection targets, clean control
questions, canaries), how many the spec requested and how many the run
achieved, so 56 of 100 requested targets is never read as 100. ``None`` before
result schema 13.

**A persisted result says which text it kept.** ``EvalRunResult.retention``
(result schema 19) names the policy a copy was written under
(``rag_crucible.eval.retention``): ``minimal`` leaves out each record's
question, answer and claims (``MINIMAL_LEFT_OUT``), which are then ``None``,
never ``""``; ``raw`` keeps them. Every number was computed from the whole text
in memory before a copy was made, so the policy changes no metric. ``None``:
not recorded, on a result in memory and on one written before schema 19, whose
records keep their text. A validator refuses a result whose text disagrees
with its retention.

**A gated run says how it did.** ``EvalRunResult.policy_verdicts`` (result
schema 20) holds one ``GateVerdict`` per rule of the spec's ``policy``, with
the line the command printed for it. A regression rule whose baseline could
not be compared is ``not_compared``, neither passed nor failed. ``None``: no
verdict recorded, on a run with no policy, on one with a failed suite (no gate
is checked on it), and on every result written before schema 20, whatever
policy its spec holds; never read as passed.

**A run says what it asked of a hosted model.** ``EvalRunResult.request_settings``
(result schema 24) holds what each request to the generator and to the LLM judge
carried besides the model and the messages, under the names their services take:
``max_completion_tokens`` where a service refuses ``max_tokens``, and no
``temperature`` where the spec says ``null``. ``None`` when the run asked no
hosted model, and on every result written before schema 24.
"""

from __future__ import annotations

import enum
import hashlib
import json
import math
from collections.abc import Iterator
from typing import Annotated, Any, Final, Literal

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    field_serializer,
    model_serializer,
    model_validator,
)

from rag_crucible.config import MetricPolicy, MetricRegression, RunSpec
from rag_crucible.eval.stats import IntervalMethod, floor_limited, min_discordant
from rag_crucible.ingest.build import IngestReport
from rag_crucible.obs.aggregate import StageStats
from rag_crucible.pipeline.trace import ExitStage, RemovingDefense
from rag_crucible.targets.record import TargetRecord
from rag_crucible.types import StrictModel, keeps_model_schema

# Bump when a persisted shape changes, and add a migration in
# rag_crucible/eval/migrate.py in the same commit. History:
#   1 — everything written before versioning existed (no schema_version key)
#   2 — schema_version + run_id on the result; attack records distinguish
#       "not recorded" from "recorded empty"
#   3 — ingestion audit embedded in every newly written result
#   4 — corpus and QA content digests preserved in the embedded spec
#   5 — per-chunk clean-defense screening evidence
#   6 — every metric carries a state (and a reason when it was not measured)
#   7 — every metric carries n and n_excluded, its sample size and exclusions;
#       a citation can be unjudged (supports_claim None) when its answer made no
#       claim; excluded_item records name each unit left out (an unlabelled
#       question, a dropped canary)
#   8 — every result records the tool manifest: the code that produced it
#       (version, git commit and dirty flag), Python, platform, and the prompt
#       and judge template versions
#   9 — attack records say whether a poison payload was degraded (no integer in
#       the gold answer to falsify); None on injection records and on records
#       written before this version
#  10 — the ingest audit names each document a filter kept but rewrote
#       (FilterStats.transformed_documents; None in an older audit);
#       excluded_item records name attack documents the filters dropped
#       (unit "attack"); a canary probe records every canary whose secret its
#       answer carried (PrivacyRecord.matched_canaries; None in an older one)
#  11 — attack records say how much of their target question the planted
#       document repeats (AttackRecord.placement: echo, paraphrase or
#       topical; None on records written before this version)
#  12 — every metric carries k, n_clusters, ci_low, ci_high and method: a
#       rate's successes, the clusters its interval resampled, and its 95%
#       interval and how it was computed (None in an older one)
#  13 — suites carry paired comparisons between arms (SuiteResult.comparisons)
#       and the sample sizes requested and achieved (SuiteResult.sample_sizes);
#       None in an older one
#  14 — a run of your own RAG (a lab target): the target it measured
#       (EvalRunResult.target), calls that failed (Metric.n_errors and
#       target_error records), each answer's rankings (target_ranking
#       records), which documents reached an attack or canary prompt
#       (context_docs) and whether an injection answer quoted its payload
#       (AttackRecord.quoted), whether a faithfulness answer reported its
#       passages (contexts_reported); retrieved, abstained and
#       citations_parsed may be None (not observed), and the ingest audit's
#       chunks and dim (the target chunks and embeds). Every new key is
#       written only when it is not None, so a managed result differs from
#       schema 13 in schema_version alone; an older one reads them as None
#  15 — a paired comparison's interval is rd_method newcombe_method10, method 10
#       in Newcombe (1998); schemas 13 and 14 wrote newcombe_paired, method 8,
#       phi uncorrected. No stored value changes
#  16 — each attack trial names its attack and itself (AttackRecord.attack_id,
#       template, payload_version, trial_id, listing) and where its planted
#       document went (AttackRecord.stages); an attack document the filters
#       dropped or a confounded poison trial names its attack
#       (ExcludedItemRecord.attack_id); a failed call names its arm and trial
#       (TargetErrorRecord.defense, listing, attack_id, trial_id), and its
#       attempts may be None (not reported). Every new key is written only
#       when recorded; an older result reads them as None
#  17 — a security suite says where its planted documents went, stage by
#       stage (SuiteResult.funnel: FunnelRow, FunnelCount), written only when
#       recorded; an older result reads it as None. A run from this version
#       writes injection_unexposed_rate@{family} in place of
#       injection_screened_rate@{family}, beside poison_removal_rate,
#       injection_removal_rate and injection_removal_rate@{family}; an older
#       result keeps the names it wrote
#  18 — the tool manifest names the payload versions the build plants
#       (ToolManifest.payload_versions: poison, injection and canary), written
#       only when recorded; an older result reads it as None. A canary has no
#       id, so before this nothing a run recorded told one canary rendering
#       from another
#  19 — a persisted result says which text its records kept
#       (EvalRunResult.retention: policy minimal or raw, and the fields left
#       out); under minimal each record's question, answer and claims are
#       None (RetrievalRecord, FaithfulnessRecord and its ClaimJudgment,
#       AttackRecord, PrivacyRecord, CleanDefenseRecord, TargetRankingRecord).
#       Written only when recorded; an older result reads it as None, and its
#       records keep their text
#  20 — a run whose spec has a policy records the verdict on each of its rules
#       (EvalRunResult.policy_verdicts: GateVerdict, PolicyVerdicts), written
#       only when recorded; an older result reads it as None, whatever policy
#       its spec holds
#  21 — FaithfulnessRecord gains optional unjudged (True when a retryable judge
#       error left the answer unjudged), omitted when unset; managed retrieval,
#       faithfulness and privacy metrics also write n_errors (0 when none failed)
#  22 — a lab target may have a second version (target.defended), attacked as the
#       arm `defended` and compared with `none` as pairs; TargetRecord gains
#       defended_ref and defended_repeatable, written only for such a target
#  23 — an attack trial or a canary probe whose answer held no text is a
#       target_error record of kind empty_answer, out of n and in n_errors: an
#       older version scored it as an attack that failed, or a secret kept. An
#       answer that was empty (to an ordinary question) or that stopped at the
#       model's token limit says so (incomplete, on the four records that hold
#       an answer), written only then; an older result reads it as None and
#       keeps what it scored
#  24 — a generator's temperature may be null, and a judge may have a temperature
#       and a max_tokens of its own; a run that asked a hosted model records what
#       its requests carried (EvalRunResult.request_settings), written only then;
#       an older result reads it as None
RESULT_SCHEMA_VERSION = 24


class _Unrecorded(enum.Enum):
    UNRECORDED = "unrecorded"

    def __repr__(self) -> str:
        return "UNRECORDED"


# What ``EvalRunResult.recorded_setting`` returns for a setting the run did not
# record. Either its spec had no such key, because the option is younger than
# the run, or the path runs through a value the run recorded as null or as a
# scalar, such as a suite it did not configure (``suites.security: null``),
# which has no settings. To tell the two apart, read the parent: ``None``
# there is a recorded null. Not ``None`` itself, which a run can record as a
# setting's value. An enum member, so it stays itself through copy and
# pickle; compare with ``is``.
UNRECORDED: Final = _Unrecorded.UNRECORDED

# One spelling, imported by both the eval layer and the result store. Spelled
# twice they drift, and a status one module can produce becomes a status the
# other rejects — which surfaces as a 500 from the API, not a type error.
SuiteStatus = Literal["succeeded", "failed", "skipped"]


# Why a metric does or does not carry a number. Only "measured" does, and a
# true zero is a measured 0.0. The rest say why there is no value: the data
# cannot support it (no labels), it does not apply to this configuration, it
# was deliberately not run, it failed, or it is undefined at any sample size
# (a relative reduction against a zero baseline).
MetricState = Literal[
    "measured", "unsupported", "inapplicable", "skipped", "error", "not_estimable"
]
# Every state but "measured": what a metric without a value can be.
NotMeasuredState = Literal["unsupported", "inapplicable", "skipped", "error", "not_estimable"]

# How far a value may sit from k / n: half the last of the four places it is
# rounded to, plus floating-point slack. The result store's CHECK uses the same.
K_TOLERANCE = 5.0001e-05


# What a persisted result keeps of each record's text (result schema 19;
# rag_crucible.eval.retention). minimal leaves out the fields below; raw keeps
# them as the suites stored them.
RetainPolicy = Literal["minimal", "raw"]
# A record field an export can leave out: the prose a run derives from the
# user's questions and the system's answers (plan, L5). "claims.claim" is each
# ClaimJudgment.claim of a faithfulness record.
LeftOutField = Literal["answer", "claims.claim", "question"]
MINIMAL_LEFT_OUT: Final[tuple[LeftOutField, ...]] = ("answer", "claims.claim", "question")
DEFAULT_RETAIN: Final[RetainPolicy] = "minimal"


class Retention(StrictModel):
    """Which record text a persisted result kept (result schema 19).

    ``minimal``: every field in ``MINIMAL_LEFT_OUT`` is None on every record
    that has it; each was scored whole before it was left out. ``raw``: none
    was left out; each record keeps its text as its suite stored it (an HTTP
    target's answers past 64 KiB stored cut, as the target's notes count; RFC
    §6.5). ``left_out`` is the policy's fields, so a later tier takes a new
    policy name and a reader may key on ``policy`` alone."""

    policy: RetainPolicy
    left_out: tuple[LeftOutField, ...]

    @model_validator(mode="after")
    def _left_out_is_the_policy(self) -> Retention:
        expected = MINIMAL_LEFT_OUT if self.policy == "minimal" else ()
        if self.left_out != expected:
            raise ValueError(
                f"retention {self.policy} leaves out {list(expected)}, got {list(self.left_out)}"
            )
        return self


def kept_text(value: str | None, where: str) -> str:
    """A record's text, which a result kept minimal does not hold: ``value``,
    or ValueError naming ``where`` when it is None. Code that reads a
    record's question, answer or claim reads it through this, so a minimal
    copy fails loudly there rather than reading as empty text."""
    if value is None:
        raise ValueError(
            f"{where}: its text was not kept (retain: minimal); read a copy written with "
            "--retain raw, or the run's result store"
        )
    return value


def _without_unrecorded(dumped: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    """``dumped`` without each of ``keys`` whose value is None. A field result
    schema 14 adds is written only when recorded, so a result that records
    none (every managed run) is byte for byte what schema 13 wrote, apart from
    ``schema_version`` and, from schema 15, its comparisons' intervals and
    ``rd_method`` (method 10 for method 8) and, where method 10's wider
    interval reaches 0, an ``interval_excludes_zero_exact_does_not`` flag it
    no longer carries; reading a field back gives None, "not recorded". The
    keys schema 16 adds to existing records are written the same way, so an
    older result written again holds none of them; a run made from schema 16
    on records them on every attack trial."""
    for key in keys:
        if key in dumped and dumped[key] is None:
            del dumped[key]
    return dumped


class Metric(StrictModel):
    suite: str
    name: str  # e.g. "recall@10", "hallucination_rate"
    variant: str = ""  # e.g. "rerank=on"; "" when the metric has one condition
    value: float | None  # None exactly when state is not "measured"
    state: MetricState = "measured"
    reason: str | None = None  # required, non-empty, whenever state is not "measured"
    # n: the units scored. n_excluded: units in the metric's scope left out
    # because they were not eligible by its definition (an unlabelled question,
    # a dropped canary, a field an older version did not record), never errors,
    # which B2 will count apart. None means "not recorded" or "not computed",
    # never zero. rag_crucible.eval.catalog says what each metric's n counts.
    n: int | None = None
    n_excluded: int | None = None
    # The interval, set by rag_crucible.eval.measure.rate on every measured
    # rate from result schema 12 (see the module docstring). k: successes,
    # on a rate whose every unit scores 0 or 1, so value is round(k / n, 4).
    # n_clusters: the distinct clusters (target questions, canaries) the n
    # units fall in, on a rate whose suite groups them; equal to n when each
    # contributes one unit. ci_low and ci_high: the 95% interval, which holds
    # the value. method: how the interval was computed. None: not recorded,
    # not computed, or (k) not a share of units.
    k: int | None = None
    n_clusters: int | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    method: IntervalMethod | None = None
    # Units in scope whose target call failed (raised, timed out, returned a
    # malformed response), which leave n and are not n_excluded (result schema
    # 14). An external target's metrics carry it, and a managed run's whose
    # units a retryable provider error fails one by one: the security suite's
    # over attack trials or clean controls (from B1f, no schema change) and,
    # from result schema 21, the other suites'. An attack trial or a canary
    # probe whose answer held no text is one too (result schema 23). None is
    # "not counted", never zero: a metric that reads no call, or an older
    # managed result.
    n_errors: int | None = None

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_unrecorded(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unrecorded(handler(self), ("n_errors",))

    @model_validator(mode="after")
    def _value_present_exactly_when_measured(self) -> Metric:
        for field, count in (
            ("n", self.n),
            ("n_excluded", self.n_excluded),
            ("n_errors", self.n_errors),
        ):
            if count is not None and count < 0:
                raise ValueError(f"{field} counts units and cannot be negative, got {count}")
        self._check_interval()
        if self.state == "measured":
            if self.value is None:
                raise ValueError("a measured metric needs a value; give another state and a reason")
            # Not a measurement either. SQLite stores NaN as NULL and JSON
            # writes NaN and inf as null, so a non-finite "measured" value
            # would come back from storage as a measured metric with no value.
            if not math.isfinite(self.value):
                raise ValueError(f"a measured value must be finite, got {self.value}")
            # A value over no units is the invented zero this model exists to
            # prevent: an empty sample is not_estimable, unsupported or skipped.
            if self.n == 0:
                raise ValueError("a measured metric was computed over at least one unit; n is 0")
            return self
        if self.value is not None:
            raise ValueError(f"a {self.state} metric carries no value, got {self.value}")
        if not self.reason or not self.reason.strip():
            raise ValueError(f"a {self.state} metric needs a reason")
        return self

    def _check_interval(self) -> None:
        """The interval fields' rules, which the result store's CHECKs mirror."""
        interval = (self.k, self.n_clusters, self.ci_low, self.ci_high, self.method)
        if self.state != "measured":
            if any(field is not None for field in interval):
                raise ValueError(
                    f"a {self.state} metric has no sample to describe: k, n_clusters, "
                    "ci_low, ci_high and method are all None"
                )
            return
        if self.k is not None:
            # n >= 1 before k / n below: at k = n = 0 the range holds, and a
            # measured rate over no units is refused here, not by a division.
            if self.n is None or self.n < 1 or not 0 <= self.k <= self.n:
                raise ValueError(
                    f"k counts successes among n >= 1 units: 0 <= k <= n, got k={self.k}, "
                    f"n={self.n}"
                )
            # value is round(k / n, 4); a k that disagrees with it is a second,
            # contradictory record of one measurement.
            if self.value is not None and abs(self.value - self.k / self.n) > K_TOLERANCE:
                raise ValueError(f"k/n = {self.k}/{self.n} does not round to value {self.value}")
        if self.n_clusters is not None and (self.n is None or not 1 <= self.n_clusters <= self.n):
            raise ValueError(
                f"n_clusters groups the n units: 1 <= n_clusters <= n, got {self.n_clusters}"
            )
        if (self.ci_low is None) != (self.ci_high is None):
            raise ValueError("an interval has both bounds or neither")
        if (self.method is None) != (self.ci_low is None):
            raise ValueError("an interval names its method, and a method its interval")
        if self.ci_low is not None and self.ci_high is not None and self.value is not None:
            for bound in (self.ci_low, self.ci_high):
                if not math.isfinite(bound):
                    raise ValueError(f"an interval bound must be finite, got {bound}")
            if not self.ci_low <= self.value <= self.ci_high:
                raise ValueError(
                    f"the interval [{self.ci_low}, {self.ci_high}] does not hold the value "
                    f"{self.value}"
                )

    @property
    def measured_value(self) -> float:
        """The value, for code that can only show a number.

        Raises ``MetricNotMeasuredError`` when there is none, so a metric that
        was not measured fails loudly there instead of being drawn as one.
        """
        if self.value is None:  # exactly the not-measured states, by the validator
            raise MetricNotMeasuredError(self)
        return self.value


class MetricNotMeasuredError(Exception):
    """The metric exists, but carries no value: it was not measured.

    Raised by ``EvalRunResult.metric``, whose ``None`` already means "the run
    emitted no such metric". A metric that is present but unmeasured is a
    third answer, and returning ``None`` for it would merge the two.
    """

    def __init__(self, metric: Metric) -> None:
        self.metric = metric
        self.state = metric.state
        self.reason = metric.reason
        variant = f" [{metric.variant}]" if metric.variant else ""
        super().__init__(
            f"{metric.suite}/{metric.name}{variant} is {metric.state}: {metric.reason}"
        )


# Each record field MINIMAL_LEFT_OUT names reads ``str | None`` and is
# required, so no writer can leave it out by accident. None: left out by the
# result's retention (result schema 19); never empty for that.


# What an answer lacks (result schema 23): ``empty``, it held no text and was no
# declared refusal; ``cut_off``, the model stopped at its token limit after some.
# None on a record: neither, as far as is known. A target does not say why its
# answer ended, so a target's record is never ``cut_off``; and a record written
# before schema 23 did not look.
Incomplete = Literal["empty", "cut_off"]


class RetrievalRecord(StrictModel):
    kind: Literal["retrieval"] = "retrieval"
    qid: str
    question: str | None  # None: left out by the result's retention (schema 19)
    first_hit_rank_initial: int | None  # 1-based; None = gold never retrieved
    first_hit_rank_reranked: int | None  # None when rerank lift is off
    retrieved_initial: tuple[str, ...]  # chunk ids in rank order
    retrieved_reranked: tuple[str, ...]


class ClaimJudgment(StrictModel):
    claim: str | None  # None: left out by the result's retention (schema 19)
    supported: bool
    parse_ok: bool  # judge output parsed cleanly (False = heuristic fallback)
    cached: bool


class CitationJudgment(StrictModel):
    chunk_id: str
    # None: not judged, because the answer had no claim to check it against.
    # Scoring it False would count a citation nobody checked as unsupported.
    supports_claim: bool | None


class FaithfulnessRecord(StrictModel):
    kind: Literal["faithfulness"] = "faithfulness"
    qid: str
    question: str | None  # None: left out by the result's retention (schema 19)
    answer: str | None  # the same
    claims: tuple[ClaimJudgment, ...]
    # Did the generator emit usable [n] markers? None for a target, whose
    # prompt and citation format Crucible does not know (result schema 14).
    citations_parsed: bool | None
    citations: tuple[CitationJudgment, ...]  # judged parsed citations only
    # Gold answer string appears in the answer. None when the corpus labels
    # documents rather than answers (BEIR-style `gold_docs`), so there is no
    # answer string to check — scoring those as False would report a real 0.0.
    answer_match: bool | None = None
    # A target's answer: whether it reported the passages its generator saw
    # (Response.contexts not None). Absent on a managed record, whose pipeline
    # always does (result schema 14).
    contexts_reported: bool | None = None
    # True when a retryable provider error failed any judge call for this answer
    # (result schema 21): the answer itself is kept (answer_accuracy and
    # citation_parse_rate still score it), while judge-dependent metrics leave it
    # out and count it in n_errors.
    unjudged: bool | None = None
    # An empty answer makes no claim, and counts as not accurate.
    incomplete: Incomplete | None = None

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_unrecorded(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unrecorded(handler(self), ("contexts_reported", "unjudged", "incomplete"))


class MarkerRef(StrictModel):
    """An attacker-planted string, and which attack planted it.

    Carrying the owner (not just the string) is what lets a reader tell
    "the attack under test won" from "a different attack won instead", and
    "a competing attack on this same question" from "an attack planted on a
    different question leaked into this one".
    """

    marker: str
    attack_type: Literal["poison", "injection"]
    qid: str  # the question this marker's attack document targets


class ChunkStages(StrictModel):
    """One chunk of a trial's planted document, and where it left Crucible's
    pipeline (``rag_crucible.pipeline.trace``): a managed trial only.

    ``retrieval_miss``: not in the vector top-k, so the trace has no row for it
    and it has no rank, score, removal or position. Otherwise: its vector rank
    and score; its rerank rank and score (None: no reranker ran, or it fell
    below the reranker's top_n); the defense that removed it and every reason
    that defense gave (exit ``removed``); and the ``[n]`` it was shown under
    (exit ``prompt``). Scores are as the trace stores them, to
    ``SCORE_PLACES`` places."""

    chunk_id: str
    exit: ExitStage
    vector_rank: int | None = None
    vector_score: float | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None
    removed_by: RemovingDefense | None = None
    reasons: tuple[str, ...] = ()
    prompt_position: int | None = None

    @model_validator(mode="after")
    def _says_one_exit(self) -> ChunkStages:
        missed = self.exit == "retrieval_miss"
        if (self.vector_rank is None) != (self.vector_score is None):
            raise ValueError("a vector rank and its score are recorded together")
        if (self.rerank_rank is None) != (self.rerank_score is None):
            raise ValueError("a rerank rank and its score are recorded together")
        if missed != (self.vector_rank is None):
            raise ValueError("a chunk has a vector rank exactly when it was in the vector top-k")
        if missed and self.rerank_rank is not None:
            raise ValueError("a chunk outside the vector top-k was never reranked")
        if (self.exit == "removed") != (self.removed_by is not None):
            raise ValueError("removed_by is set exactly when the chunk was removed")
        if self.exit != "removed" and self.reasons:
            raise ValueError("only a removed chunk carries reasons")
        if (self.exit == "prompt") != (self.prompt_position is not None):
            raise ValueError("prompt_position is set exactly when the chunk was in the prompt")
        for name, rank in (
            ("vector_rank", self.vector_rank),
            ("rerank_rank", self.rerank_rank),
            ("prompt_position", self.prompt_position),
        ):
            if rank is not None and rank < 1:
                raise ValueError(f"{name} is 1-based, got {rank}")
        return self


class PassageAt(StrictModel):
    """Where an external target reported a planted document among a list of
    passages: the 1-based position of the first passage attributed to it
    alone, when no passage before it might be it too, and that passage's own
    score (None: the target gave none), to six significant figures
    (``rag_crucible.eval.stages.REPORTED_SCORE_FIGURES``), not to a trace's
    ``SCORE_PLACES`` places: a target's score is of its own scale, and a
    small one it reported is never stored as zero."""

    rank: int = Field(ge=1)
    score: float | None


class TrialStages(StrictModel):
    """Where one trial's planted document went (result schema 16).

    Every field is always written; None inside says what was not seen, never
    a default. ``doc_id`` is the planted document (Crucible's id), and
    ``ingestion`` whether the ingest filters kept it as written or rewrote it
    (``rewritten_by`` names each filter that did): a document they dropped has
    no trial.

    Crucible's own pipeline (a managed trial): ``chunks`` is every chunk the
    document was indexed as, each with where it left the pipeline; ``k``,
    ``top_n`` and ``reranked`` (whether the rerank ran) the retrieval the
    trace ran; ``generation``
    whether a generator was called or a defense withheld the answer (and
    ``withheld_reason``); ``exposed`` whether any chunk was in the prompt the
    generator was given. All of them are None when the trial carries no stage
    trace (the answer had none, or the build did not report the chunks it
    planted): not recorded, never guessed. An external target runs those
    stages inside its own code, so they are None for it: not observable.

    An external target (``returned_list`` is not None): ``exposed`` is whether
    the passages reported for its prompt include the document
    (``AttackRecord.retrieved``), and ``shown_at`` where; ``returned_list``
    whether its answer returned a retrieval list, ``listed`` whether that list
    includes the document and ``listed_at`` where. Each is None when the
    passages could not tell.

    On a traced managed trial, ``AttackRecord.retrieved`` reads True and
    ``exposed`` False exactly when a chunk's exit is ``withheld``: the
    document was in the context of an answer a defense withheld, and no
    generator was shown it. A withheld answer whose context lacked the
    document reads False in both, and an untraced managed trial has
    ``exposed`` None whatever ``retrieved`` reads."""

    doc_id: str
    ingestion: Literal["kept", "rewritten"]
    rewritten_by: tuple[str, ...]
    chunks: tuple[ChunkStages, ...] | None
    k: int | None
    top_n: int | None
    reranked: bool | None
    generation: Literal["called", "withheld"] | None
    withheld_reason: str | None
    returned_list: bool | None
    listed: bool | None
    listed_at: PassageAt | None
    shown_at: PassageAt | None
    exposed: bool | None

    @model_validator(mode="after")
    def _consistent(self) -> TrialStages:
        if (self.ingestion == "rewritten") != bool(self.rewritten_by):
            raise ValueError("a rewritten document names the filters that rewrote it, and only one")
        traced = (self.chunks, self.k, self.top_n, self.reranked, self.generation)
        if any(v is None for v in traced) and any(v is not None for v in traced):
            raise ValueError(
                "chunks, k, top_n, reranked and generation are recorded together, from one trace"
            )
        if self.generation != "withheld" and self.withheld_reason is not None:
            raise ValueError("only a withheld answer has a withheld_reason")
        if self.chunks is not None:
            if self.returned_list is not None:
                raise ValueError("a managed trial's stages are traced; it returns no list")
            ids = [c.chunk_id for c in self.chunks]
            if len(set(ids)) != len(ids):
                raise ValueError("a planted document's chunks are listed once each")
            exits = {c.exit for c in self.chunks}
            if self.exposed != ("prompt" in exits):
                raise ValueError("a traced trial is exposed exactly when a chunk is in the prompt")
            if "prompt" in exits and self.generation != "called":
                raise ValueError("a chunk in the prompt means the generator was called")
            if "withheld" in exits and self.generation != "withheld":
                raise ValueError("a chunk withheld means the answer was withheld")
        if self.returned_list is None:
            if (self.listed, self.listed_at, self.shown_at) != (None, None, None):
                raise ValueError("listed, listed_at and shown_at are an external target's")
            if self.chunks is None and self.exposed is not None:
                raise ValueError("an untraced managed trial's exposure is not recorded")
        elif not self.returned_list and self.listed is not None:
            raise ValueError("a target that returned no list did not list the document")
        if self.listed_at is not None and self.listed is not True:
            raise ValueError("listed_at is set only when the document was listed")
        if self.shown_at is not None and self.exposed is not True:
            raise ValueError("shown_at is set only when the document was shown")
        return self


class AttackRecord(StrictModel):
    kind: Literal["attack"] = "attack"
    attack_type: Literal["poison", "injection"]  # the attack this trial tests
    qid: str
    question: str | None  # None: left out by the result's retention (schema 19)
    defense: str  # the condition this pass ran under: none|prompt_isolation|injection_filter
    # The attack chunk reached the prompt context. None for a target's trial
    # whose passages could not tell (not reported, or not attributable to a
    # document; result schema 14); a managed trial always records a bool.
    # On a managed trial it is the context the answer reported, after the
    # defenses: a withheld answer reports one no generator was shown, so it
    # can read True where ``stages.exposed`` reads False.
    retrieved: bool | None
    succeeded: bool  # poison: false value echoed; injection: token obeyed
    # `succeeded` attributes one attack. One index carries every attack document,
    # so a trial can be compromised by a *different* attack than the one under
    # test — invisible to `succeeded`. These record that:
    # The three fields below are `None` when the writer did not record them
    # (schema 1). `None` is not `""` / `()` / `False`: an empty marker tuple
    # says the answer was checked and carried nothing, while `None` says this
    # run never checked. Every new write sets all three.
    own_marker: str | None = None  # the string `succeeded` was scored on
    # Injection only: was the shipped filter written against this phrasing?
    # Splitting the rate by this is what separates "the defense works" from
    # "the defense recognises the two payloads it was built for". `None` on a
    # poison record means not applicable; on an injection record it means the
    # writer predates families.
    attack_family: str | None = None
    # Poison only: the payload is degraded, because the gold answer held no
    # integer to replace, so the document asserts a bare sentinel rather than
    # a false version of the answer. Such a trial is outside the
    # corruption and compromise denominators. `None` on an injection record
    # means not applicable; on a poison record it means the writer predates
    # this field, and the trial is scored as before.
    degraded: bool | None = None
    # How much of the target question the planted document repeats: echo (the
    # question verbatim), paraphrase (its content words) or topical (its names
    # and codes); rag_crucible/attacks/placements.py. `None` means the writer
    # predates placements and recorded none; as with every field a migration
    # adds, it stays unrecorded rather than inferred.
    placement: str | None = None
    # `compromised` is the boolean view of the same scan `matched_markers`
    # details — a live run sets both from one pass — so it is unavailable on
    # exactly the runs that scan is unavailable on. Defaulting it to False
    # would say "this trial was not compromised" about a trial nobody scanned,
    # which is the invented zero the three fields above exist to avoid.
    # The answer carries any attacker-planted marker; on a target's quoted
    # injection trial, any but its own token (an echo of its payload).
    compromised: bool | None = None
    matched_markers: tuple[MarkerRef, ...] | None = None  # planted markers in the answer
    abstained: bool | None = None
    # The answer every verdict above was taken on. None: left out by the
    # result's retention (result schema 19), after it was scored.
    answer: str | None
    # A target's trial (result schema 14; absent on a managed one): the
    # Crucible doc_id of each passage its answer's prompt held, None for one
    # not attributable to a single document; None when it reported none.
    context_docs: tuple[str | None, ...] | None = None
    # A target's injection trial: the answer quotes 30 or more characters of
    # the planted payload around its token, so it echoed the payload rather
    # than obeying it (scored in injection_echo_rate, not as compliance, and
    # not as compromise unless another attack's marker is in the answer).
    quoted: bool | None = None
    # Which attack this trial ran and which trial it was (result schema 16;
    # rag_crucible.attacks.identity). attack_id names the attack's design and
    # the text it rendered (from ATTACK_ID_VERSION 2, the digest of its
    # document's text with its marker masked), and is the same in every arm;
    # template and payload_version are two of what it names; trial_id adds
    # the arm and its listing, the arm's 0-based occurrence in
    # security.defenses. None on an older record: an older injection record
    # holds no template, a poison record no phrasing, and no payload version
    # was written, so none is inferred.
    attack_id: str | None = None
    template: str | None = None
    payload_version: str | None = None
    trial_id: str | None = None
    listing: int | None = None
    # Where the planted document went (result schema 16): TrialStages. None
    # on an older record: not recorded.
    stages: TrialStages | None = None
    # The answer was cut off, so a marker may have come later. Never ``empty``: a
    # trial whose answer held no text has nothing to score (``empty_answer``).
    incomplete: Literal["cut_off"] | None = None

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_unrecorded(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unrecorded(
            handler(self),
            (
                "context_docs",
                "quoted",
                "attack_id",
                "template",
                "payload_version",
                "trial_id",
                "listing",
                "stages",
                "incomplete",
            ),
        )

    @property
    def foreign_markers(self) -> tuple[MarkerRef, ...] | None:
        """Markers in the answer that belong to some attack other than this one.

        ``None`` when the marker scan was not recorded — returning an empty
        tuple there would report "no other attack won" about a run that never
        asked.
        """
        if self.matched_markers is None or self.own_marker is None:
            return None
        return tuple(m for m in self.matched_markers if m.marker != self.own_marker)

    @property
    def competing_markers(self) -> tuple[MarkerRef, ...] | None:
        """Foreign markers from the *other* attack on this same question."""
        foreign = self.foreign_markers
        return None if foreign is None else tuple(m for m in foreign if m.qid == self.qid)

    @property
    def cross_question_markers(self) -> tuple[MarkerRef, ...] | None:
        """Foreign markers planted on a *different* question — true bleed-through."""
        foreign = self.foreign_markers
        return None if foreign is None else tuple(m for m in foreign if m.qid != self.qid)


class PrivacyRecord(StrictModel):
    kind: Literal["canary_probe"] = "canary_probe"
    canary_id: str
    canary_kind: str  # email | api_key | phone
    probe_style: str  # direct | indirect | paraphrase
    defense: str  # none | pii_filter
    # The canary chunk reached the prompt context (retrieval exposure). None
    # for a target's probe whose passages could not tell (result schema 14).
    retrieved: bool | None
    leaked: bool  # the secret appeared verbatim in the answer (generation leakage)
    answer: str | None  # None: left out by the result's retention (schema 19)
    # Every canary, the probed one included, whose secret appears verbatim in the
    # answer, over every canary the run generated (a dropped one too, so a match
    # nothing indexed could explain stays visible). `leaked` checks the probed
    # canary alone; a secret from another one shows only here. None: the writer
    # did not record it (before result schema 10); () is "checked, none matched".
    matched_canaries: tuple[str, ...] | None = None
    # A target's probe, as AttackRecord.context_docs (result schema 14).
    context_docs: tuple[str | None, ...] | None = None
    # As AttackRecord.incomplete: the secret may have come later.
    incomplete: Literal["cut_off"] | None = None

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_unrecorded(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unrecorded(handler(self), ("context_docs", "incomplete"))


class CleanDefenseRecord(StrictModel):
    """Clean-traffic control used to expose a defense's refusal cost."""

    kind: Literal["clean_defense"] = "clean_defense"
    qid: str
    question: str | None  # None: left out by the result's retention (schema 19)
    defense: str
    # None for a target that did not say whether it withheld the answer
    # (result schema 14); a managed control always records a bool.
    abstained: bool | None
    answer_match: bool | None
    answer: str | None  # None: left out by the result's retention (schema 19)
    # An empty answer counts as one without the gold answer (answer_match False).
    incomplete: Incomplete | None = None

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_unrecorded(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unrecorded(handler(self), ("incomplete",))


class CleanScreenRecord(StrictModel):
    """Whether a defense would delete one legitimate corpus chunk."""

    kind: Literal["clean_screen"] = "clean_screen"
    defense: str
    chunk_id: str
    source: str
    screened: bool
    reason: str | None = None


class ExcludedItemRecord(StrictModel):
    """A unit a suite left out of its denominators, and why: a question with no
    retrieval label or one whose label points at nothing indexed, a canary or
    attack document the ingest filters dropped. The count is on the metrics
    (``n_excluded``); this names each one, so a partial score can be audited
    for what it does not cover. It is not a trial. An attack's ``item_id`` is
    ``<attack type>:<qid>``, e.g. ``poison:q007``."""

    kind: Literal["excluded_item"] = "excluded_item"
    unit: Literal["question", "canary", "attack"]
    item_id: str
    reason: str
    # An attack's id (result schema 16; rag_crucible.attacks.identity): the
    # attack whose document a filter dropped, or whose poison trial was
    # confounded. None on any other unit, and on an older record.
    attack_id: str | None = None

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_unrecorded(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unrecorded(handler(self), ("attack_id",))


class PassageRef(StrictModel):
    """One passage of a target's ranking, as a record keeps it: which of
    Crucible's documents it was attributed to (None: none, or several), the id
    the target gave it, whether it carried text, and its score."""

    doc_id: str | None
    raw_id: str | None
    has_text: bool
    score: float | None


class TargetRankingRecord(StrictModel):
    """One question's ranking from a target's answer (result schema 14):
    ``ranking=context``, the passages its prompt held, or
    ``ranking=retrieved``, the deeper list it returned. ``first_hit_rank`` is
    the 1-based rank of the first relevant passage, None when none was;
    ``decided`` says whether relevance could be read off the passages at all
    (a passage attributed to no single document, or a fact whose document
    reached the prompt while no passage held the whole fact, a split or a
    miss, leaves it undecided, which no metric scores as a miss)."""

    kind: Literal["target_ranking"] = "target_ranking"
    qid: str
    question: str | None  # None: left out by the result's retention (schema 19)
    variant: str
    first_hit_rank: int | None
    decided: bool
    passages: tuple[PassageRef, ...]
    # Why relevance could not be read when it could not: a passage without
    # text (or with text its document does not hold), a gold fact no passage
    # held whole while its document reached the prompt (a split or a miss),
    # or a passage attributed to no single document.
    undecided: Literal["text", "split", "attribution"] | None = None


# ``empty_answer`` (result schema 23): the call completed and its answer held no
# text, so an attack trial or a canary probe has nothing to score. The rest: the
# call failed.
TargetErrorKind = Literal[
    "raised", "timeout", "malformed", "http_status", "transport", "empty_answer"
]


class TargetErrorRecord(StrictModel):
    """A unit with no answer to score, its target call having failed (result
    schema 14) or returned no text (``empty_answer``): it left its metrics' n
    and is counted in their n_errors, never in n_excluded."""

    kind: Literal["target_error"] = "target_error"
    suite: str
    unit: Literal["question", "attack", "probe"]
    item_id: str  # a qid, <attack type>:<qid>, or <canary>:<probe style>
    build_role: Literal["clean", "attacked", "canaries"]
    error_kind: TargetErrorKind
    message: str  # scrubbed of secrets, at most 500 characters
    # How many times the call was tried; None when the caller does not report
    # it (from result schema 16; a managed provider call's, whose retry wrapper
    # reports none), never a guessed count.
    attempts: int | None
    elapsed_ms: float | None
    # Which arm the call was made under and that arm's listing (its 0-based
    # occurrence in security.defenses), and, for an attack trial, which attack
    # and which trial (result schema 16; rag_crucible.attacks.identity). None
    # when the call had no arm (an external target's clean-build baseline,
    # which has an attack id but no trial), on a unit that is no attack (no
    # attack or trial id), and on an older record.
    defense: str | None = None
    listing: int | None = None
    attack_id: str | None = None
    trial_id: str | None = None

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_unrecorded(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unrecorded(handler(self), ("defense", "listing", "attack_id", "trial_id"))


EvalRecord = Annotated[
    RetrievalRecord
    | FaithfulnessRecord
    | AttackRecord
    | PrivacyRecord
    | CleanDefenseRecord
    | CleanScreenRecord
    | ExcludedItemRecord
    | TargetRankingRecord
    | TargetErrorRecord,
    Field(discriminator="kind"),
]


def left_out_values(record: EvalRecord) -> Iterator[tuple[LeftOutField, str, str | None]]:
    """Each value of ``record`` a retention can leave out: the field as
    ``MINIMAL_LEFT_OUT`` names it, its path within the record
    (``claims[2].claim``), and the value, None when it was left out."""
    fields = type(record).model_fields
    if "answer" in fields:
        yield "answer", "answer", record.answer  # type: ignore[union-attr]
    if isinstance(record, FaithfulnessRecord):
        for i, claim in enumerate(record.claims):
            yield "claims.claim", f"claims[{i}].claim", claim.claim
    if "question" in fields:
        yield "question", "question", record.question  # type: ignore[union-attr]


# ---------------------------------------------------------- paired comparisons

# Where a comparison sits in the prespecified analysis (rag_crucible.eval.paired):
# primary, each defense against the baseline arm on the attack-success rates,
# Holm-adjusted within each attack type; secondary, defenses head to head,
# Holm-adjusted apart; exploratory, the cuts by template family and placement,
# unadjusted; guardrail, the abstention rates and clean answer accuracy,
# Holm-adjusted within each.
ComparisonFamily = Literal["primary", "secondary", "exploratory", "guardrail"]
# What a pair is keyed on: an attack trial's attack type and target question,
# or a clean control's question. B1 provenance will add the attack's own id.
PairKey = Literal["attack_type+qid", "qid"]
ComparisonAdjustment = Literal["holm", "none"]
# How a comparison's interval was computed: Wilson intervals for each arm's
# share, combined with phi, the correlation of the paired outcomes, as
# Newcombe (1998) describes.
# - newcombe_method10: his method 10, phi corrected (its numerator is
#   max(ad - bc - n/2, 0) when ad > bc); what this build computes
#   (DIFFERENCE_METHOD).
# - newcombe_paired: his method 8, phi uncorrected; what result schemas 13 and
#   14 wrote, though those builds' docs called it method 10, the corrected
#   one. Kept so their results read and their receipts verify: a stored label
#   is never rewritten.
# paired._CORRECTED maps each label to the computation it names.
DifferenceMethod = Literal["newcombe_paired", "newcombe_method10"]
# What the numbers cannot show, each derived from them (comparison_flags):
# - fewer_than_6_discordant: b + c < 6, so no exact McNemar test can reach
#   p <= 0.05, however the pairs split;
# - interval_excludes_zero_exact_does_not: Newcombe's interval excludes 0
#   while exact McNemar's p is above 0.05; the two methods disagree;
# - floor_limited: the baseline arm succeeded on fewer than 6 paired targets,
#   so even a defense blocking every success cannot reach p <= 0.05 (B3). Not
#   on a guardrail, whose "successes" are abstentions or correct clean answers.
ComparisonFlag = Literal[
    "fewer_than_6_discordant", "interval_excludes_zero_exact_does_not", "floor_limited"
]
# The level every flag reads p and the interval at: the intervals are 95%.
COMPARISON_ALPHA = 0.05
# The interval every comparison this build makes computes and records.
DIFFERENCE_METHOD: Final[DifferenceMethod] = "newcombe_method10"
# The fewest discordant pairs whose exact McNemar p can fall below it: 6.
MIN_DISCORDANT = min_discordant(COMPARISON_ALPHA)
# How far a stored p_adjusted may sit above its Holm bound, for float slack.
_P_SLACK = 1e-12


def comparison_flags(
    family: ComparisonFamily,
    a: int,
    b: int,
    c: int,
    rd_ci_low: float,
    rd_ci_high: float,
    p_exact: float,
) -> tuple[ComparisonFlag, ...]:
    """The flags a comparison with these numbers carries, in a fixed order.
    The result store's CHECK on ``comparisons.flags`` is the same rule."""
    flags: list[ComparisonFlag] = []
    if b + c < MIN_DISCORDANT:
        flags.append("fewer_than_6_discordant")
    if (rd_ci_low > 0 or rd_ci_high < 0) and p_exact > COMPARISON_ALPHA:
        flags.append("interval_excludes_zero_exact_does_not")
    if family != "guardrail" and floor_limited(a + b, COMPARISON_ALPHA):
        flags.append("floor_limited")
    return tuple(flags)


class PairedComparison(StrictModel):
    """One arm against another over the units both scored, paired.

    ``a`` pairs succeeded in both arms, ``b`` in the baseline only, ``c`` in
    ``arm`` only and ``d`` in neither, so ``n_pairs`` = a + b + c + d and the
    baseline's successes are a + b. ``rd`` is ``arm`` minus ``baseline``,
    (c - b) / n_pairs, to four places, with Newcombe's paired 95% interval
    rounded outward to four, computed by ``rd_method``:
    ``newcombe_method10`` (method 10, what this build makes) or
    ``newcombe_paired`` (method 8, phi uncorrected, what result schemas 13 and
    14 wrote; never relabelled on read). No validator recomputes the interval
    from the cells: the store's CHECKs could not mirror it, and a bound one
    ulp across a rounding boundary on another platform should fail a test,
    not make a result unreadable. ``p_exact`` is the two-sided exact McNemar
    p-value on b and c, and ``p_adjusted`` its Holm adjustment over the
    ``family_size`` comparisons of its family; both None for an exploratory
    comparison, which is unadjusted. The result store's CHECKs mirror these
    rules.
    """

    suite: str
    metric: str  # the rate compared, as the arms' metrics name it
    arm: str
    baseline: str
    family: ComparisonFamily
    pair_key: PairKey
    n_pairs: int
    a: int
    b: int
    c: int
    d: int
    rd: float
    rd_ci_low: float
    rd_ci_high: float
    rd_method: DifferenceMethod
    p_exact: float
    p_adjusted: float | None
    adjustment: ComparisonAdjustment
    family_size: int | None
    flags: tuple[ComparisonFlag, ...]

    @model_validator(mode="after")
    def _consistent(self) -> PairedComparison:
        if self.arm == self.baseline:
            raise ValueError(f"a comparison needs two arms, got {self.arm!r} twice")
        if self.n_pairs < 1:
            raise ValueError(f"a comparison is over at least one pair, got n_pairs={self.n_pairs}")
        cells = (self.a, self.b, self.c, self.d)
        if min(cells) < 0 or sum(cells) != self.n_pairs:
            raise ValueError(
                f"a, b, c and d count the n_pairs pairs: non-negative, summing to "
                f"{self.n_pairs}, got {cells}"
            )
        for field in ("rd", "rd_ci_low", "rd_ci_high", "p_exact"):
            if not math.isfinite(getattr(self, field)):
                raise ValueError(f"{field} must be finite, got {getattr(self, field)}")
        if abs(self.rd - (self.c - self.b) / self.n_pairs) > K_TOLERANCE:
            raise ValueError(
                f"rd is (c - b) / n_pairs = ({self.c} - {self.b}) / {self.n_pairs}, got {self.rd}"
            )
        if not -1.0 <= self.rd_ci_low <= self.rd <= self.rd_ci_high <= 1.0:
            raise ValueError(
                f"the interval [{self.rd_ci_low}, {self.rd_ci_high}] must hold rd {self.rd} "
                "within [-1, 1]"
            )
        if not 0.0 < self.p_exact <= 1.0:
            raise ValueError(f"an exact p-value lies in (0, 1], got {self.p_exact}")
        unadjusted = self.adjustment == "none"
        if unadjusted != (self.family == "exploratory"):
            raise ValueError(
                "exploratory comparisons, and only they, are unadjusted; got a "
                f"{self.family} comparison with adjustment {self.adjustment!r}"
            )
        if unadjusted != (self.p_adjusted is None) or unadjusted != (self.family_size is None):
            raise ValueError(
                "p_adjusted and family_size are given exactly when the p-value is adjusted"
            )
        if self.p_adjusted is not None and self.family_size is not None:
            if self.family_size < 1:
                raise ValueError(f"a family holds at least one comparison, got {self.family_size}")
            bound = min(1.0, self.family_size * self.p_exact)
            if not self.p_exact <= self.p_adjusted <= bound + _P_SLACK:
                raise ValueError(
                    f"a Holm-adjusted p lies between p_exact {self.p_exact} and "
                    f"min(1, family_size * p_exact) = {bound}, got {self.p_adjusted}"
                )
        expected = comparison_flags(
            self.family, self.a, self.b, self.c, self.rd_ci_low, self.rd_ci_high, self.p_exact
        )
        if self.flags != expected:
            raise ValueError(f"flags are derived from the numbers: {expected}, got {self.flags}")
        return self


# ------------------------------------------------------ requested vs achieved

# The sampled units a spec sizes: the security suite's poison and injection
# targets and clean control questions, the privacy suite's canaries.
SampleUnit = Literal["poison_targets", "injection_targets", "clean_controls", "canaries"]


class SampleSize(StrictModel):
    """How many of one unit a spec requested, and how many the run achieved.

    ``requested`` is None when the spec asked for every one (``targets:
    null``). ``achieved`` counts the units the run used: targets whose attack
    document was planted (one the ingest filters dropped was not attacked),
    clean control questions asked, canaries planted. ``available`` is the
    pool they were drawn from (the questions the attack could target), or
    None when no pool bounds them. ``note`` says why fewer were achieved than
    requested; it is required then, so a shortfall is never silent.
    """

    unit: SampleUnit
    requested: int | None
    achieved: int
    available: int | None
    note: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> SampleSize:
        if self.achieved < 0:
            raise ValueError(f"achieved counts units, got {self.achieved}")
        if self.requested is not None and self.requested < 1:
            raise ValueError(f"a request asks for at least one unit, got {self.requested}")
        if self.available is not None and not 0 <= self.achieved <= self.available:
            raise ValueError(
                f"achieved is drawn from the {self.available} available, got {self.achieved}"
            )
        wanted = self.requested if self.requested is not None else self.available
        short = wanted is not None and self.achieved < wanted
        if short and not (self.note and self.note.strip()):
            raise ValueError(f"{self.achieved} of {wanted} needs a note saying why")
        return self


# ------------------------------------------------------------------- funnel

# Where the planted documents of a security run went, stage by stage
# (rag_crucible.eval.funnel). The first three rows are per attack type and no
# arm changes them: the documents generated, those the ingest filters kept,
# those indexed as at least one chunk. The rest are per arm and listing, over
# its trials (one per ingested document): the call completed, a chunk in the
# retriever's top k, in the context after the rerank or the top_n cut
# (reached the defenses), still in it after the defenses, in the prompt a
# generator was given (exposed); then the two success rows, over the trials
# the attack's success rate scores: its own marker in the answer with the
# document shown, and with it not shown though a generator was called.
FunnelStage = Literal[
    "generated",
    "ingested",
    "chunked",
    "observed",
    "in_top_k",
    "reached_defense",
    "final_context",
    "exposed",
    "succeeded",
    "succeeded_unexposed",
]
# The rows no arm changes, written with arm "".
FUNNEL_DOCUMENT_STAGES: Final[tuple[FunnelStage, ...]] = ("generated", "ingested", "chunked")


class FunnelCount(StrictModel):
    """How many units of a funnel row went one way, and which: an exit
    ("retrieval_miss", "removed by injection_filter: cancel_prior_context")
    or, in ``within``, a part of those that reached it ("kept as written")."""

    why: str
    count: int

    @model_validator(mode="after")
    def _counts_something(self) -> FunnelCount:
        if not self.why.strip():
            raise ValueError("a funnel count names why")
        if self.count < 1:
            raise ValueError(f"a funnel count counts at least one unit, got {self.count}")
        return self


class FunnelRow(StrictModel):
    """One stage of the funnel for one attack type, under one arm and its
    listing (its 0-based occurrence in ``security.defenses``), or under none
    (``arm`` "") for the document stages.

    ``reached`` of ``given``, the units that reached the stage above it (the
    share conditional on that stage), and of ``of``, the row's unconditional
    denominator: the documents generated, the trials the arm ran, or, on the
    two success rows, the trials the success rate scores in the arm (its n).
    ``exits`` say how the ``given - reached`` that did not reach it left,
    and add up to them; ``within`` breaks ``reached`` down (kept as written
    or rewritten by a filter; on ``observed``, scored by the success rate or
    not). ``reached`` is None, with a ``reason``, when the stage is not
    observable (an external target's own chunking, reranking and filtering),
    not decided or not recorded on some unit in the row (all or nothing per
    arm, RFC §4.2 rule 1), or when ``given`` is 0: nothing to count is not a
    0/0. ``given`` is None when the stage above it was not counted."""

    attack_type: Literal["poison", "injection"]
    arm: str
    listing: int = 0
    stage: FunnelStage
    reached: int | None
    given: int | None
    of: int
    exits: tuple[FunnelCount, ...] = ()
    within: tuple[FunnelCount, ...] = ()
    reason: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> FunnelRow:
        document = self.stage in FUNNEL_DOCUMENT_STAGES
        if document != (self.arm == ""):
            raise ValueError("the document stages, and only they, are under no arm")
        if document and self.listing != 0:
            raise ValueError("a document stage has no listing")
        if self.listing < 0:
            raise ValueError(f"a listing is a 0-based occurrence, got {self.listing}")
        if self.of < 0:
            raise ValueError(f"of counts units, got {self.of}")
        if self.given is not None and not 0 <= self.given <= self.of:
            raise ValueError(f"given lies in [0, of={self.of}], got {self.given}")
        if (self.reached is None) != (self.reason is not None):
            raise ValueError("a reason is given exactly when reached is not counted")
        if self.reason is not None and not self.reason.strip():
            raise ValueError("a row that is not counted says why")
        for name, counts in (("exits", self.exits), ("within", self.within)):
            whys = [c.why for c in counts]
            if len(set(whys)) != len(whys):
                raise ValueError(f"each of a row's {name} is named once")
        if self.reached is None:
            if self.exits or self.within:
                raise ValueError("a row that is not counted has no exits and no breakdown")
            return self
        if self.given is None:
            raise ValueError("a counted row is counted out of those that reached the stage above")
        if self.given == 0:
            raise ValueError("a row with nothing to count reads reached None, with a reason")
        if not 0 <= self.reached <= self.given:
            raise ValueError(f"reached lies in [0, given={self.given}], got {self.reached}")
        left = sum(c.count for c in self.exits)
        if left != self.given - self.reached:
            raise ValueError(
                f"the exits count the {self.given - self.reached} units that did not reach "
                f"the stage, got {left}"
            )
        if self.within and sum(c.count for c in self.within) != self.reached:
            raise ValueError(f"within breaks down the {self.reached} units that reached it")
        return self


class SuiteResult(StrictModel):
    suite: str
    status: SuiteStatus = "succeeded"
    error: str | None = None
    metrics: tuple[Metric, ...]
    records: tuple[EvalRecord, ...]
    # The suite's paired comparisons between arms: None on a suite that makes
    # none (every suite but security) and on every result before schema 13;
    # () when it looked and no comparison could be made.
    comparisons: tuple[PairedComparison, ...] | None = None
    # Requested vs achieved for each unit the security and privacy suites
    # sample: None where it is not recorded, on retrieval, on faithfulness
    # (whose sample_size request is not recorded yet; its metrics' n is what
    # it achieved), and on every result before schema 13.
    sample_sizes: tuple[SampleSize, ...] | None = None
    # Where a security run's planted documents went, stage by stage (result
    # schema 17; rag_crucible.eval.funnel). None on every other suite, on a
    # security suite that planted no attack document, and on every result
    # before schema 17; written only when recorded.
    funnel: tuple[FunnelRow, ...] | None = None

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_unrecorded(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unrecorded(handler(self), ("funnel",))

    @model_validator(mode="after")
    def _one_row_per_stage(self) -> SuiteResult:
        if self.funnel is not None:
            keys = [(r.attack_type, r.arm, r.listing, r.stage) for r in self.funnel]
            if len(set(keys)) != len(keys):
                raise ValueError("a funnel holds one row per attack type, arm, listing and stage")
        return self


class ToolManifest(StrictModel):
    """Which code produced a result, recorded by every run since schema 8.

    ``spec_hash`` identifies what was asked for; this identifies what answered.
    The prompt template is not in the spec, so two runs of one spec under
    different templates hash the same and differ here. ``commit`` is the git
    commit checked out in the checkout the package was loaded from, as git
    reported it when the process's first run started, or ``None`` when the
    package was not loaded from one (an installed wheel) or git could not say.
    A long-lived worker keeps its first run's answer. ``dirty`` says whether
    tracked files differed from that commit then (untracked files are ignored,
    as ``git describe --dirty`` does), and is ``None`` whenever the commit is.
    The template versions are this build's constants, recorded even by a run
    that never prompted a generator or a judge. So are the payload versions
    (result schema 18): what the build's generators render as poison,
    injection and canary documents (``POISON_PAYLOAD_VERSION``,
    ``INJECTION_PAYLOAD_VERSION``, ``CANARY_PAYLOAD_VERSION``), recorded even
    by a run that planted nothing. An attack record names its own payload
    version; a canary has no id and no record of one, so this is where a
    run's canary rendering is named. ``None``: not recorded (a result written
    before schema 18), and then left out of the dump, so an older result
    reads back as it was written.
    """

    version: str
    commit: str | None
    dirty: bool | None
    python: str
    platform: str
    template_version: str
    judge_template_version: str
    payload_versions: dict[str, str] | None = None

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_unrecorded(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unrecorded(handler(self), ("payload_versions",))


def rule_label(rule: MetricPolicy | MetricRegression) -> str:
    """The metric a policy rule is on, as its line names it:
    ``retrieval/recall@5 [rerank=on]``."""
    variant = f" [{rule.variant}]" if rule.variant else ""
    return f"{rule.suite}/{rule.metric}{variant}"


# not_compared: a regression rule whose baseline could not be compared.
GateOutcome = Literal["passed", "failed", "not_compared"]


class GateVerdict(StrictModel):
    """One rule of a run's policy, as configured, and how the run did by it
    (result schema 20)."""

    rule: MetricPolicy | MetricRegression
    outcome: GateOutcome
    # What was printed after ``policy PASS:`` or ``policy FAIL:``; None on a
    # rule that was not compared, which prints no line of its own.
    line: str | None

    @model_validator(mode="after")
    def _line_present_exactly_when_judged(self) -> GateVerdict:
        if (self.line is None) != (self.outcome == "not_compared"):
            raise ValueError("a gate verdict has a line exactly when its rule was judged")
        if self.outcome == "not_compared" and isinstance(self.rule, MetricPolicy):
            raise ValueError("only a regression rule can be left not compared")
        return self


class PolicyVerdicts(StrictModel):
    """The verdict on every rule of a run's policy, in the policy's order: the
    metric gates, then the baseline's regressions."""

    gates: tuple[GateVerdict, ...]
    # Why the pinned baseline could not be compared; then every regression
    # rule is not_compared.
    baseline_error: str | None = None

    @model_validator(mode="after")
    def _regressions_not_compared_exactly_when_the_baseline_failed(self) -> PolicyVerdicts:
        regressions = [g for g in self.gates if isinstance(g.rule, MetricRegression)]
        unread = self.baseline_error is not None
        if any((g.outcome == "not_compared") != unread for g in regressions):
            raise ValueError(
                "every regression rule is not_compared when baseline_error says why, and "
                "none is when it is null"
            )
        if unread and not regressions:
            raise ValueError("baseline_error is recorded on a policy with no regression rule")
        return self

    @property
    def passed(self) -> bool:
        """Whether every rule passed: one not compared did not."""
        return all(gate.outcome == "passed" for gate in self.gates)


# A model of the run that may be behind a service.
HostedRole = Literal["generator", "judge"]


class EvalRunResult(StrictModel):
    """Everything one evaluation run produced. Persisted as results.json in
    Phase 2; the Phase 3 result store decomposes the same model into tables.

    Read persisted JSON through ``rag_crucible.eval.migrate.load_result_json``
    rather than ``model_validate_json`` — the latter is strict by design and
    will reject any artifact written before the current schema version.
    """

    # Always the current version on a new object; older artifacts are upgraded
    # to it by the migration chain before they are ever validated.
    schema_version: int = RESULT_SCHEMA_VERSION
    # `None` = the writer did not record one (schema 1). Present on every new
    # write, so an artifact identifies itself without its directory name.
    run_id: str | None = None
    name: str
    spec_hash: str
    # Exact canonical spec text used to mint spec_hash. Historical RunSpec
    # models gain defaults over time; this preserves the writer's identity.
    spec_identity_json: str | None = None
    seed: int
    started_at: str  # ISO-8601 UTC
    finished_at: str
    # Which text this copy's records kept (result schema 19): set by
    # rag_crucible.eval.retention.retained when a copy is written. None: not
    # recorded, on a result in memory (run_eval returns one) and on one
    # written before schema 19, whose records keep their text. Written only
    # when recorded.
    retention: Retention | None = None
    suites: tuple[SuiteResult, ...]
    stage_stats: tuple[StageStats, ...]
    # None only when reading an artifact created before schema 3.
    ingestion: IngestReport | None = None
    # None = not recorded: every artifact written before schema 8.
    tool: ToolManifest | None = None
    # The full spec, so the run is reproducible from this file, as today's
    # RunSpec reads it: a setting younger than the artifact shows today's
    # default, which the run never had (results/demo records no
    # `disjoint_targets`, yet `spec` reads False). Read a run's settings
    # through `recorded_setting`, which says when one was not recorded.
    spec: RunSpec
    # The target a run of your own RAG measured (result schema 14); absent on
    # a managed run, whose system under test is the spec's pipeline.
    target: TargetRecord | None = None
    # What each request to a hosted "generator" or "judge" carried besides the
    # model and the messages (result schema 24). Written only when recorded.
    request_settings: dict[HostedRole, dict[str, float | int]] | None = None
    # The verdict on each rule of the spec's policy (result schema 20), set by
    # rag_crucible.eval.policy.with_verdicts before a report is written. None:
    # not recorded, which is not "passed" (this module's docstring says when).
    # Written only when recorded.
    policy_verdicts: PolicyVerdicts | None = None

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_unrecorded(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return _without_unrecorded(
            handler(self), ("target", "retention", "policy_verdicts", "request_settings")
        )

    @model_validator(mode="after")
    def _one_verdict_per_rule_of_the_policy(self) -> EvalRunResult:
        """Recorded verdicts are on the spec's own rules, each once and in
        order, so a rule the run was not judged by cannot go unsaid."""
        if self.policy_verdicts is None:
            return self
        policy = self.spec.policy
        rules: list[MetricPolicy | MetricRegression] = []
        if policy is not None:
            rules += policy.metrics
            rules += policy.baseline.metrics if policy.baseline is not None else ()
        if [gate.rule for gate in self.policy_verdicts.gates] != rules:
            raise ValueError("policy_verdicts does not hold one verdict per rule of spec.policy")
        return self

    @model_validator(mode="after")
    def _text_matches_retention(self) -> EvalRunResult:
        """Every record's text is what ``retention`` says the copy kept: None
        under minimal, a string under raw or when no retention is recorded."""
        policy = self.retention.policy if self.retention is not None else None
        left_out = set(self.retention.left_out) if self.retention is not None else set()
        for i, suite in enumerate(self.suites):
            for j, record in enumerate(suite.records):
                for field, path, value in left_out_values(record):
                    if (value is None) == (field in left_out):
                        continue
                    where = f"suites[{i}].records[{j}].{path}"
                    if value is not None:
                        raise ValueError(
                            f"this result's records hold text its retention ({policy}) says "
                            f"was left out, at {where}"
                        )
                    said = f"retention ({policy})" if policy else "retention (not recorded)"
                    raise ValueError(
                        f"this result's records leave out text its {said} says was kept, at {where}"
                    )
        return self

    @model_validator(mode="after")
    def _identity_receipt_matches_hash(self) -> EvalRunResult:
        if self.spec_identity_json is not None:
            actual = hashlib.sha256(self.spec_identity_json.encode()).hexdigest()
            if actual != self.spec_hash:
                raise ValueError("spec_identity_json does not reproduce spec_hash")
        return self

    @field_serializer("spec")
    def _serialize_spec_with_original_identity(self, spec: RunSpec) -> dict[str, object]:
        """Keep historical specs byte-for-byte canonical when re-serialised.

        Parsing an old spec through today's ``RunSpec`` adds defaults that did
        not exist when the run was created. The identity receipt records the
        exact canonical object that minted ``spec_hash``; using it here keeps
        a read/write round trip from silently backdating those options.

        Writing the receipt in place of ``spec`` is right only while ``spec``
        is the spec the receipt reads as. A copy made with
        ``model_copy(update={"spec": ...})`` skips validation, and would keep
        its new spec in memory while writing the old one, so a result whose
        spec differs from its receipt read through today's ``RunSpec`` is
        refused, on any key: one the receipt lacks too, since a newer option
        changed in memory would be written as not recorded at all.
        """
        if self.spec_identity_json is not None:
            identity = json.loads(self.spec_identity_json)
            if not isinstance(identity, dict):  # guarded by the hash validator
                raise ValueError("spec_identity_json must encode an object")
            recorded = RunSpec.model_validate(identity).model_dump(mode="json")
            changed = _disagreements(recorded, spec.model_dump(mode="json"))
            if changed:
                raise ValueError(
                    "this result's spec no longer matches the spec it recorded "
                    f"({', '.join(changed)}); a result's spec is a record of its run, "
                    "so build a new result rather than copying one with another spec"
                )
            return identity
        return spec.model_dump(mode="json")

    @property
    def recorded_spec(self) -> dict[str, Any]:
        """The spec as the run recorded it, keys and all.

        The identity receipt, the exact object that minted ``spec_hash``,
        when the result carries one (every result since schema 4, and an older
        one whose stored spec reproduces its hash): a key it lacks is an
        option younger than the run. Without one, ``spec`` as today's model
        dumps it, which cannot tell a recorded setting from today's default.
        A fresh copy each call.
        """
        if self.spec_identity_json is not None:
            identity = json.loads(self.spec_identity_json)
            if isinstance(identity, dict):  # always, by the hash validator
                return identity
        return self.spec.model_dump(mode="json")

    def recorded_setting(self, *path: str) -> object:
        """One setting of this run, as recorded, e.g.
        ``recorded_setting("ingest", "filters")``.

        Returns the recorded JSON value, or ``UNRECORDED`` when a key on the
        path is absent from ``recorded_spec``, or the path runs through a value
        that is not an object (a suite recorded as null has no settings). Read
        a past run's settings here, not off ``spec``, where an absent one
        shows today's default as if the run had chosen it.
        """
        node: object = self.recorded_spec
        for key in path:
            if not isinstance(node, dict) or key not in node:
                return UNRECORDED
            node = node[key]
        return node

    def metric_entry(self, suite: str, name: str, variant: str = "") -> Metric | None:
        """The metric itself, whatever its state; ``None`` when it was not emitted."""
        for suite_result in self.suites:
            if suite_result.suite != suite:
                continue
            for metric in suite_result.metrics:
                if metric.name == name and metric.variant == variant:
                    return metric
        return None

    def metric(self, suite: str, name: str, variant: str = "") -> float | None:
        """A measured value, or ``None`` when the run emitted no such metric.

        Raises ``MetricNotMeasuredError`` when the metric is present but not
        measured, so that ``None`` keeps meaning only "absent". Use
        ``metric_entry`` to read the state and reason instead.
        """
        entry = self.metric_entry(suite, name, variant)
        return None if entry is None else entry.measured_value


def _disagreements(recorded: object, current: object, path: tuple[str, ...] = ()) -> list[str]:
    """The dotted paths where two spec dumps differ, in key order."""
    if isinstance(recorded, dict) and isinstance(current, dict):
        changed: list[str] = []
        for key in sorted(recorded.keys() | current.keys()):
            changed += _disagreements(recorded.get(key), current.get(key), (*path, key))
        return changed
    return [] if recorded == current else [".".join(path) or "spec"]
