"""Typed rows and views over the result store — no raw dicts cross out of
``rag_crucible.runner``."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import SerializerFunctionWrapHandler, model_serializer

from rag_crucible.eval.types import FunnelRow, Metric, PairedComparison, SampleSize, SuiteStatus
from rag_crucible.obs.aggregate import StageStats
from rag_crucible.targets.record import TargetRecord
from rag_crucible.types import StrictModel, keeps_model_schema

RunStatus = Literal["pending", "running", "succeeded", "failed", "cancelled"]


class RunRow(StrictModel):
    id: str
    name: str
    spec_hash: str
    status: RunStatus
    error: str | None = None
    claimed_by: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    # A Python target's run (store version 5): only the process that submitted
    # it runs it, and no background worker claims it, so one left pending by a
    # submitter that died waits for `rag-crucible cancel`. Written only when
    # True, so a managed run's row reads as it did before targets.
    inline_only: bool = False

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_not_inline(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        dumped: dict[str, Any] = handler(self)
        if not self.inline_only:
            dumped.pop("inline_only", None)
        return dumped


class ClaimedRun(StrictModel):
    id: str
    name: str
    spec_json: str
    inline_only: bool = False  # a Python target's run: execute_run(inline=True) only


class SuiteSummary(StrictModel):
    suite: str
    # Same alias the eval layer writes with. Spelled separately, a status one
    # side can produce becomes one the other rejects, and the API 500s.
    status: SuiteStatus
    error: str | None = None
    metric_count: int  # every metric emitted, measured or not; their states are in metrics
    record_count: int
    # How many paired comparisons the suite made (RunResults.comparisons holds
    # them). None: the suite makes none, or its run was stored before result
    # schema 13; 0 is "compared, and none could be made". The comparisons
    # table alone cannot tell the two apart.
    comparison_count: int | None = None
    # Requested vs achieved for each unit the security and privacy suites
    # sample; None when not recorded (retrieval, faithfulness, whose request
    # is not recorded yet, or a run before result schema 13).
    sample_sizes: list[SampleSize] | None = None
    # Where a security run's planted documents went, stage by stage
    # (SuiteResult.funnel, result schema 17; rag_crucible.eval.funnel), as the
    # suite's summary_json holds it. None on every other suite, on a security
    # suite that planted nothing, and on a run stored before the store kept
    # it: not recorded. Absent (not null) from the API's response then, so a
    # suite summary reads as it did before the funnel.
    funnel: list[FunnelRow] | None = None

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_unrecorded_funnel(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        dumped: dict[str, Any] = handler(self)
        if self.funnel is None:
            dumped.pop("funnel", None)
        return dumped


class RunResults(StrictModel):
    """Everything the API returns for GET /runs/{id}/results."""

    run: RunRow
    suites: list[SuiteSummary]
    metrics: list[Metric]
    stage_stats: list[StageStats]
    # Every suite's paired comparisons, in the order each suite made them.
    # Empty for a run that recorded none; a suite's comparison_count says
    # whether it recorded any at all.
    comparisons: list[PairedComparison]
    # The target a run of your own RAG measured (store version 5): which code
    # ran, what each build was handed and what its answers carried. Absent
    # (not null) for a managed run, whose response reads as it did before.
    target: TargetRecord | None = None
    # Which corpus and question files the run read: ``documents_digest`` and
    # ``qa_digest`` as its spec pinned them, so a saved response can be held
    # to a baseline (`rag-crucible check`). A digest the spec did not record
    # has no key; None is a connected target's folder, which it named none
    # of. None for the whole: the response is an older server's.
    corpus_digests: dict[str, str | None] | None = None

    def metrics_by_suite(self) -> dict[str, list[Metric]]:
        """The metrics each suite of the run emitted, as a policy is checked
        against them: a suite that emitted none has an empty list."""
        emitted: dict[str, list[Metric]] = {suite.suite: [] for suite in self.suites}
        for metric in self.metrics:
            emitted.setdefault(metric.suite, []).append(metric)
        return emitted

    @model_serializer(mode="wrap")
    @keeps_model_schema
    def _omit_absent_target(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        dumped: dict[str, Any] = handler(self)
        if self.target is None:
            dumped.pop("target", None)
        return dumped


class RecordRow(StrictModel):
    id: int
    suite: str
    kind: str
    payload_json: str
    # The result schema the payload was serialised at. None = stored before
    # the store recorded it, by a writer at schema 5 or older; which one is
    # unknown, so it is not guessed.
    payload_schema: int | None = None
