"""What ``rag-crucible check`` judges: a finished run, read back from a file.

The file is a run's ``results.json``, as ``eval``, ``submit``, ``scan`` or a
worker wrote it (any supported result schema), or the JSON the API returned
for ``GET /runs/{id}/results``. Either gives the metrics the run emitted, by
suite, which is what a policy is checked against
(``rag_crucible.eval.policy``); this module checks none itself.

A pinned baseline is compared only with a run over the same corpus and question
files, by digest. A ``results.json`` records them in its run's spec, and the
API's response as ``corpus_digests``; ``corpus`` is None for a response from a
server too old to send them.

A file is described by what is wrong with it and never by what it holds: it
may be named by mistake, and CI logs the line.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_crucible.eval.policy import UnreadableResultError, read_result, why_unreadable
from rag_crucible.eval.types import EvalRunResult, Metric
from rag_crucible.runner import RunResults, RunStatus


@dataclass(frozen=True)
class CheckedRun:
    """What a policy needs of a run that is done."""

    # The metrics each suite emitted, by suite.
    emitted: Mapping[str, Sequence[Metric]]
    # The suites that failed: the run did, whatever the others measured.
    failed_suites: tuple[str, ...]
    # What the run recorded of its corpus, the two digests among it; None from
    # an API that does not say.
    corpus: Mapping[str, Any] | None
    # The API's word on the run; None from a results.json, which records none.
    status: RunStatus | None = None


def read_checked_run(path: Path) -> CheckedRun:
    """The run ``path`` holds. ``UnreadableResultError`` when it cannot be
    read, or holds neither a result nor the API's response for one."""
    try:
        content = path.read_bytes()
    except OSError as exc:
        raise UnreadableResultError(f"cannot read {path}: {exc.strerror}") from exc
    if _is_api_response(content):
        return _from_api(path, content)
    try:
        result = read_result(content)
    except UnreadableResultError as exc:
        why = str(exc)
    else:
        return _from_result(result)
    raise UnreadableResultError(f"{path} is not a result this build reads: {why}")


def _is_api_response(content: bytes) -> bool:
    """Whether the bytes are ``GET /runs/{id}/results``'s JSON and not a
    ``results.json``: only the first has a ``run``. Bytes that are no JSON
    are neither, and ``read_result`` says why."""
    try:
        raw = json.loads(content)
    except (ValueError, RecursionError):
        return False
    return isinstance(raw, dict) and "run" in raw


def _from_result(result: EvalRunResult) -> CheckedRun:
    corpus = result.recorded_setting("corpus")
    return CheckedRun(
        emitted={suite.suite: suite.metrics for suite in result.suites},
        failed_suites=tuple(s.suite for s in result.suites if s.status == "failed"),
        corpus=corpus if isinstance(corpus, Mapping) else {},
    )


def _from_api(path: Path, content: bytes) -> CheckedRun:
    # As ``read_result`` reads a file: whatever a validator raises, and no
    # error's own text, since it can quote the file.
    try:
        results = RunResults.model_validate_json(content)
    except Exception as exc:
        why = why_unreadable(content, exc, RunResults)
    else:
        return CheckedRun(
            emitted=results.metrics_by_suite(),
            failed_suites=tuple(s.suite for s in results.suites if s.status == "failed"),
            corpus=results.corpus_digests,
            status=results.run.status,
        )
    raise UnreadableResultError(
        f"{path} is not a GET /runs/{{id}}/results response this build reads: {why}"
    )
