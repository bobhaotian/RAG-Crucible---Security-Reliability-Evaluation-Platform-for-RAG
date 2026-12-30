"""Reading a finished run back for ``rag-crucible check``: which of the two
files it is, and what is said of one that is neither."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.check import read_checked_run
from rag_crucible.eval.policy import UnreadableResultError
from rag_crucible.eval.types import Metric
from rag_crucible.runner import RunResults, RunRow, SuiteSummary

ROOT = Path(__file__).resolve().parents[2]
SECRET = "sk-live-THIS-IS-SECRET-1234567890"


def _response(**row: Any) -> dict[str, Any]:
    """``GET /runs/{id}/results``'s JSON for a run with one measured suite and
    one that emitted nothing."""
    run = {"id": "01RUN", "name": "r", "spec_hash": "h", "status": "succeeded", "created_at": "t"}
    results = RunResults(
        run=RunRow.model_validate(run | row),
        suites=[
            SuiteSummary(suite=name, status="succeeded", metric_count=n, record_count=0)
            for name, n in (("privacy", 0), ("retrieval", 1))
        ],
        metrics=[Metric(suite="retrieval", name="mrr", value=0.5, n=4)],
        stage_stats=[],
        comparisons=[],
    )
    dumped: dict[str, Any] = results.model_dump(mode="json")
    return dumped


def _file(tmp_path: Path, content: object) -> Path:
    path = tmp_path / "run.json"
    path.write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode())
    return path


@pytest.mark.parametrize(
    "path", sorted((ROOT / "results").rglob("results.json")), ids=lambda p: str(p.parent.name)
)
def test_every_committed_result_can_be_checked(path: Path) -> None:
    """They span the result schemas since the first: an old baseline run is
    as checkable as today's."""
    run = read_checked_run(path)

    assert run.emitted and run.failed_suites == () and run.status is None
    assert run.corpus is not None and "documents" in run.corpus


def test_an_api_response_gives_its_metrics_by_suite_and_its_digests(tmp_path: Path) -> None:
    digests = {"documents_digest": None, "qa_digest": "a" * 64}
    run = read_checked_run(_file(tmp_path, _response() | {"corpus_digests": digests}))

    # A suite that emitted nothing was still in the run.
    assert {suite: [m.name for m in metrics] for suite, metrics in run.emitted.items()} == {
        "privacy": [],
        "retrieval": ["mrr"],
    }
    assert run.corpus == digests and run.status == "succeeded"


def test_an_older_servers_response_names_no_corpus(tmp_path: Path) -> None:
    response = _response()
    del response["corpus_digests"]

    assert read_checked_run(_file(tmp_path, response)).corpus is None


@pytest.mark.parametrize("status", ["pending", "running", "failed", "cancelled"])
def test_an_api_response_says_how_its_run_stands(tmp_path: Path, status: str) -> None:
    assert read_checked_run(_file(tmp_path, _response(status=status))).status == status


@pytest.mark.parametrize(
    ("content", "says"),
    [
        (b"not json", "is not a result this build reads: it is not JSON"),
        (b"\xff\xfe\xfd", "is not a result this build reads: it is not UTF-8 text"),
        (b"[]", "is not a result this build reads: it holds a JSON array, not an object"),
        (b'{"schema_version": 99}', "a newer version wrote it (result schema 99;"),
        # What `curl` saves of a refusal: the API's error, not a run.
        ({"detail": f"no run {SECRET}"}, "is not a result this build reads: "),
        ({"run": SECRET}, "is not a GET /runs/{id}/results response this build reads: "),
        (_response() | {SECRET: SECRET}, "1 validation error (extra_forbidden)"),
        (_response() | {"metrics": [{"value": SECRET}]}, "under metrics"),
    ],
)
def test_a_file_that_holds_no_run_is_described_without_its_contents(
    tmp_path: Path, content: object, says: str
) -> None:
    with pytest.raises(UnreadableResultError) as refused:
        read_checked_run(_file(tmp_path, content))

    message = str(refused.value)
    assert says in message
    assert "\n" not in message and SECRET not in message
    # No reader's error is chained: its text can quote the file.
    assert refused.value.__cause__ is None and refused.value.__context__ is None


def test_a_file_that_is_not_there_is_named(tmp_path: Path) -> None:
    with pytest.raises(UnreadableResultError, match=r"cannot read .*gone\.json: No such file"):
        read_checked_run(tmp_path / "gone.json")
