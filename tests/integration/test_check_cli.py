"""``rag-crucible check``: a finished run gated from its file, with the lines
``eval`` prints (#73). One implementation judges both, so most tests here run
the two and compare."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import Result
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from rag_crucible.api.main import create_app
from rag_crucible.cli import app
from rag_crucible.runner import ResultStore, worker_loop

from .test_eval_e2e import _eval_spec

runner = CliRunner()

RECALL = {"suite": "retrieval", "metric": "recall@5", "variant": "rerank=on"}
# One rule the tiny corpus passes, one no run can (recall is at most 1), one
# on a variant no run emits, and one on a metric of another suite.
RULES: list[dict[str, Any]] = [
    RECALL | {"min_value": 0.5, "min_n": 1},
    {"suite": "retrieval", "metric": "mrr", "variant": "rerank=on", "min_value": 2.0},
    RECALL | {"variant": "rerank=sideways", "min_value": 0.0},
    {"suite": "faithfulness", "metric": "groundedness", "min_value": 0.0},
]


@pytest.fixture(autouse=True)
def _in_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _write(path: Path, content: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(content), encoding="utf-8")
    return path


def _policy(tmp_path: Path, policy: dict[str, Any], name: str = "gates.yaml") -> Path:
    return _write(tmp_path / name, {"policy": policy})


def _gates(stdout: str) -> list[str]:
    return [line for line in stdout.splitlines() if line.startswith("policy ")]


def _check(result: Path | str, policy: Path | str) -> Result:
    return runner.invoke(app, ["check", str(result), "--policy", str(policy)])


Evaluated = Callable[..., tuple[Result, Path]]


@pytest.fixture
def evaluated(tiny_corpus: Path, tmp_path: Path) -> Evaluated:
    """Runs ``eval`` on the tiny corpus with ``policy`` in the spec (None:
    without one) and returns what it printed and the results.json it wrote."""

    def run(policy: dict[str, Any] | None = None, out: str = "out") -> tuple[Result, Path]:
        raw = _eval_spec(tiny_corpus, tmp_path, name="checked").model_dump(mode="json")
        raw["policy"] = policy
        spec = _write(tmp_path / f"{out}.yaml", raw)
        assert runner.invoke(app, ["ingest", str(spec)]).exit_code == 0
        result = runner.invoke(app, ["eval", str(spec), "--out", out])
        return result, tmp_path / out / "results.json"

    return run


def test_check_prints_the_lines_eval_prints_and_exits_as_it_does(
    evaluated: Evaluated, tmp_path: Path
) -> None:
    from_eval, written = evaluated({"metrics": RULES})
    assert from_eval.exit_code == 1, from_eval.output
    before = written.read_bytes()
    files = sorted(tmp_path.rglob("*"))

    checked = _check(written, _policy(tmp_path, {"metrics": RULES}))

    assert checked.exit_code == 1, checked.output
    assert checked.stdout.splitlines() == _gates(from_eval.stdout)
    assert [line.split(":")[0] for line in checked.stdout.splitlines()] == [
        "policy PASS",
        "policy FAIL",
        "policy FAIL",
        "policy PASS",
    ]
    assert checked.stderr.splitlines() == ["error: 2 configured policy gate(s) failed"]
    # Nothing is written but the policy file this test wrote.
    assert written.read_bytes() == before
    assert sorted(tmp_path.rglob("*")) == sorted([*files, tmp_path / "gates.yaml"])


def test_one_result_is_judged_by_several_policies_without_running_again(
    evaluated: Evaluated, tmp_path: Path
) -> None:
    """The run recorded a policy it failed; the one given is what judges it."""
    from_eval, written = evaluated({"metrics": [RECALL | {"min_value": 2.0}]})
    assert from_eval.exit_code == 1

    passed = _check(written, _policy(tmp_path, {"metrics": [RECALL | {"min_value": 0.5}]}))

    assert passed.exit_code == 0, passed.output
    (line,) = passed.stdout.splitlines()
    assert line.startswith("policy PASS: retrieval/recall@5 [rerank=on]: 1.0000 (3/3, ")
    assert passed.stderr == ""
    # The spec is a policy file too: its other keys are not read.
    assert _check(written, "out.yaml").exit_code == 1


def _other_questions(result: Path) -> None:
    """Rewrites a results.json as one that read another question file."""
    raw = json.loads(result.read_text(encoding="utf-8"))
    raw["spec"]["corpus"]["qa_digest"] = "0" * 64
    raw["spec_identity_json"] = None
    result.write_text(json.dumps(raw), encoding="utf-8")


def test_a_workers_run_is_gated_from_its_file_and_from_the_api(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, evaluated: Evaluated
) -> None:
    """The two results nothing gated: the results.json a worker wrote, and
    ``GET /runs/{id}/results``. Both print the same lines, a baseline's
    included. Before the run is done there is no result."""
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))
    _, baseline = evaluated(out="base")
    client = TestClient(create_app(db_path=tmp_path / "runs.db"))
    body = json.loads(_eval_spec(tiny_corpus, tmp_path, name="queued").canonical_json())
    run_id = client.post("/runs", json=body).json()["run_id"]
    regression = {"result": str(baseline), "metrics": [RECALL | {"max_decrease": 0.0}]}
    gates = _policy(tmp_path, {"metrics": RULES, "baseline": regression})
    fetched = tmp_path / "fetched.json"

    fetched.write_bytes(client.get(f"/runs/{run_id}/results").content)
    pending = _check(fetched, gates)
    asyncio.run(worker_loop(ResultStore(tmp_path / "runs.db"), drain=True))
    fetched.write_bytes(client.get(f"/runs/{run_id}/results").content)
    written = tmp_path / "results" / "queued" / run_id / "results.json"
    # The queued spec has no policy: check's verdicts are its own, not the run's.
    assert "policy_verdicts" not in json.loads(written.read_text(encoding="utf-8"))
    from_api, from_file = _check(fetched, gates), _check(written, gates)
    _other_questions(baseline)
    other_api, other_file = _check(fetched, gates), _check(written, gates)

    assert pending.exit_code == 2, pending.output
    assert pending.stdout == "" and "is pending: it has no result to check" in pending.stderr
    assert from_file.exit_code == from_api.exit_code == 1
    assert len(_gates(from_file.stdout)) == len(RULES) + 1
    assert from_file.stdout.splitlines()[-1].endswith(", delta +0.0000")
    assert from_api.stdout == from_file.stdout
    assert from_api.stderr == from_file.stderr == "error: 2 configured policy gate(s) failed\n"
    # The response says which question file the run read, as the file does.
    assert "another sample: corpus.qa_digest is " in other_file.stdout.splitlines()[-1]
    assert other_api.stdout == other_file.stdout
    assert other_api.stderr == other_file.stderr == "error: 3 configured policy gate(s) failed\n"


def test_a_baseline_is_refused_for_a_response_that_names_no_files(
    tmp_path: Path, evaluated: Evaluated
) -> None:
    """An API from before ``corpus_digests``: which questions the run read is
    unknown, so nothing is compared, and the gates that need none still are
    checked by a policy without the baseline."""
    _, written = evaluated()
    result = json.loads(written.read_text(encoding="utf-8"))
    run = {"id": "01RUN", "name": "r", "spec_hash": "h", "status": "succeeded", "created_at": "t"}
    response = {
        "run": run,
        "suites": [
            {"suite": s["suite"], "status": s["status"], "metric_count": 1, "record_count": 1}
            for s in result["suites"]
        ],
        "metrics": [m for s in result["suites"] for m in s["metrics"]],
        "stage_stats": [],
        "comparisons": [],
    }
    fetched = tmp_path / "fetched.json"
    fetched.write_text(json.dumps(response), encoding="utf-8")
    value = {"metrics": [RECALL | {"min_value": 0.5}]}
    regression = {"result": str(written), "metrics": [RECALL | {"max_decrease": 0.0}]}

    refused = _check(fetched, _policy(tmp_path, value | {"baseline": regression}))

    assert refused.exit_code == 2, refused.output
    assert refused.stdout == "" and "is too old to say which corpus" in refused.stderr
    assert _check(fetched, _policy(tmp_path, value)).exit_code == 0


def test_a_baseline_is_compared_as_eval_compares_it(evaluated: Evaluated, tmp_path: Path) -> None:
    """With the corpus digests the result recorded: a baseline that read
    another question file is not compared."""
    _, baseline = evaluated(out="base")
    policy = {
        "metrics": [RECALL | {"min_value": 0.5}],
        "baseline": {
            "result": "base/results.json",  # beside the policy file, as beside a spec
            "metrics": [RECALL | {"max_decrease": 0.0}],
        },
    }
    from_eval, written = evaluated(policy)
    assert from_eval.exit_code == 0, from_eval.output
    gates = _policy(tmp_path, policy)

    same = _check(written, gates)
    _other_questions(baseline)
    other = _check(written, gates)

    assert same.exit_code == 0, same.output
    assert same.stdout.splitlines() == _gates(from_eval.stdout)
    assert same.stdout.splitlines()[1].endswith(", delta +0.0000")
    assert other.exit_code == 1, other.output
    assert "not compared, the baseline measured another sample: corpus.qa_digest" in other.stdout


def test_a_baseline_that_is_not_a_result_fails_after_the_metric_gates(
    evaluated: Evaluated, tmp_path: Path
) -> None:
    _, written = evaluated()
    (tmp_path / "base.json").write_text("not json", encoding="utf-8")
    rules = {
        "metrics": [RECALL | {"min_value": 0.5}],
        "baseline": {"result": "base.json", "metrics": [RECALL | {"max_decrease": 0.0}]},
    }

    checked = _check(written, _policy(tmp_path, rules))

    assert checked.exit_code == 1, checked.output
    assert len(_gates(checked.stdout)) == 1
    assert checked.stderr.startswith("error: invalid policy baseline: ")
    assert checked.stderr.endswith("is not a result this build reads: it is not JSON\n")


def test_baselines_that_could_not_fail_are_refused(evaluated: Evaluated, tmp_path: Path) -> None:
    """Three rules that would pass whatever the run did, or be compared with
    nothing: each is exit 2, before any gate prints."""
    _, written = evaluated()
    link = tmp_path / "link.json"
    link.hardlink_to(written)
    copied = tmp_path / "copied.json"
    copied.write_bytes(written.read_bytes())

    def regression(result: Path, sha256: str | None = None, **budget: float) -> Path:
        pinned = {"result": str(result), "metrics": [RECALL | budget]}
        return _policy(tmp_path, {"baseline": pinned | ({"sha256": sha256} if sha256 else {})})

    refusals = {
        "is the result being checked": _check(written, regression(written, max_decrease=0)),
        "compared with itself": _check(written, regression(link, max_decrease=0)),
        "budgets only an improvement": _check(written, regression(copied, max_increase=0)),
        "does not hold the bytes": _check(
            written, regression(copied, sha256="0" * 64, max_decrease=0)
        ),
        "not found": _check(written, regression(tmp_path / "gone.json", max_decrease=0)),
    }

    for says, refused in refusals.items():
        assert refused.exit_code == 2, (says, refused.output)
        assert refused.stdout == ""
        assert refused.stderr.startswith("error: ") and says in refused.stderr
    assert _check(written, regression(copied, max_decrease=0)).exit_code == 0


def _failed(raw: dict[str, Any], suite: str) -> dict[str, Any]:
    """A results.json's JSON with one suite failed after it had measured."""
    (failed,) = [s for s in raw["suites"] if s["suite"] == suite]
    failed |= {"status": "failed", "error": "ProviderError: quoted-provider-text"}
    return raw


def test_a_run_that_failed_passes_no_gate(evaluated: Evaluated, tmp_path: Path) -> None:
    """The rule is on the suite that succeeded, and passes on its number: a
    run whose other suite failed must not read as passing. ``submit`` checks
    no gate on such a run either. The suite's error is not printed: it can
    quote what a provider sent back."""
    _, written = evaluated()
    gates = _policy(tmp_path, {"metrics": [RECALL | {"min_value": 0.5}]})
    assert _check(written, gates).exit_code == 0
    raw = _failed(json.loads(written.read_text(encoding="utf-8")), "faithfulness")
    written.write_text(json.dumps(raw), encoding="utf-8")

    checked = _check(written, gates)

    assert checked.exit_code == 1, checked.output
    assert checked.stdout == ""
    assert checked.stderr == (
        f"error: the run in {written} failed (failed suites: faithfulness); no gate was checked\n"
    )


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_a_baseline_file_that_cannot_be_read_is_refused_not_a_failed_gate(
    evaluated: Evaluated, tmp_path: Path
) -> None:
    """Exit 1 says a rule failed. A file the user may not read ended there, in
    a traceback, though nothing was judged."""
    _, written = evaluated()
    locked = tmp_path / "locked.json"
    locked.write_bytes(written.read_bytes())
    regression = {"result": str(locked), "metrics": [RECALL | {"max_decrease": 0.0}]}
    gates = _policy(tmp_path, {"baseline": regression})
    locked.chmod(0)
    try:
        refused = _check(written, gates)
    finally:
        locked.chmod(0o644)
    assert refused.exit_code == 2, refused.output
    assert refused.stdout == ""
    assert refused.stderr.startswith("error: ")
    assert f"cannot read {locked}: Permission denied" in refused.stderr


def test_a_policy_that_cannot_be_read_is_refused_by_name(
    evaluated: Evaluated, tmp_path: Path
) -> None:
    _, written = evaluated()
    bare = _write(tmp_path / "bare.yaml", {"metrics": [RECALL | {"min_value": 0.5}]})
    typo = _policy(tmp_path, {"metrics": [RECALL | {"min_vale": 0.5}]}, name="typo.yaml")
    empty = _policy(tmp_path, {}, name="empty.yaml")

    for path, says in (
        (tmp_path / "gone.yaml", "policy file not found: "),
        (bare, "bare.yaml has no `policy:` block"),
        (typo, "min_vale"),
        (empty, "policy needs metrics or baseline"),
    ):
        refused = _check(written, path)
        assert refused.exit_code == 2, refused.output
        assert refused.stdout == ""
        assert refused.stderr.startswith("error: ") and says in refused.stderr
