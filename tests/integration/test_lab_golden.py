"""The lab golden (RFC §8): the shipped template (`init --target`) run as a lab
target on the seeded corpus through `rag-crucible scan --target`, recorded
field by field in tests/golden/lab/template.json.

What it holds: every metric in emission order with all its fields; per suite
its status, error, record count and the sha256 of its records' canonical JSON;
the target's builds (what each was handed and how it was verified), the probe,
and what the answers carried (calls, passages, attribution, depth); the spec
the scan wrote, its paths replaced by placeholders. The scan writes its report
raw (``--retain raw``, result schema 19), so the records keep their text and
their sha256 holds it. Not held: run ids, times,
namespaces (random per build), build seconds, stage latencies and the commit.
The scores an attack record's stages carry (``TrialStages.listed_at`` and
``shown_at``, from result schema 16) are held out of the records' sha256, as
the managed goldens hold theirs (``scripts.parity_snapshot.hold_unstable``), and
kept beside it, each compared within one unit of its sixth significant figure,
the figures a reported score is kept to.

T4 dropped ASGI lab apps (owner amendment A4); its connected targets run the
same template's logic in tests/integration/test_target_connected.py. A change
that moves these metrics on purpose rewrites the golden
(``RAG_CRUCIBLE_UPDATE_GOLDEN=1 uv run pytest tests/integration/test_lab_golden.py``),
says why in its CHANGELOG entry, and the diff shows each moved value.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from rag_crucible.cli import app
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.scaffold import TARGET_TEMPLATE_SOURCE
from scripts.parity_snapshot import held_match, hold_unstable

from ..conftest import _CALLER_RAG_CRUCIBLE_ENV
from .test_target_cli import isolated_imports  # noqa: F401  (an autouse fixture)

REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDED = REPO_ROOT / "datasets" / "seeded"
GOLDEN = REPO_ROOT / "tests" / "golden" / "lab" / "template.json"

# What a target record holds that changes from one run to the next.
_VOLATILE_BUILD_KEYS = ("namespace", "seconds")


def _sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def snapshot(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Scan the template on a copy of the seeded corpus under ``root``, from
    ``root``, and record what the golden holds."""
    project = root / "project"
    project.mkdir()
    shutil.copytree(SEEDED / "corpus", project / "docs")
    shutil.copy(SEEDED / "qa.jsonl", project / "qa.jsonl")
    shutil.copy(REPO_ROOT / TARGET_TEMPLATE_SOURCE, project / "crucible_target.py")
    monkeypatch.chdir(project)
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(root / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(root / "results"))
    out = root / "out"
    # Raw (result schema 19): the records' sha256 holds their text, as before.
    result = CliRunner().invoke(
        app,
        ["scan", "docs", "--questions", "qa.jsonl", "--target", "crucible_target.py:build",
         "--out", str(out), "--retain", "raw"],
    )  # fmt: skip
    if result.exit_code != 0:
        raise AssertionError(f"scan exited {result.exit_code}: {result.output}")
    run = load_result_json((out / "results.json").read_text(encoding="utf-8"))
    assert run.target is not None
    target = run.target.model_dump(mode="json")
    builds = [
        {k: v for k, v in build.items() if k not in _VOLATILE_BUILD_KEYS}
        for build in target["builds"]
    ]
    spec = (out / "spec.yaml").read_text(encoding="utf-8")
    spec = spec.replace(str(project.resolve()), "<project>").replace(str(project), "<project>")
    records = {s.suite: [r.model_dump(mode="json") for r in s.records] for s in run.suites}
    held = {suite: hold_unstable(dumped) for suite, dumped in records.items()}
    recorded: dict[str, Any] = {
        "metrics": [m.model_dump(mode="json") for s in run.suites for m in s.metrics],
        "suites": [
            {
                "suite": s.suite,
                "status": s.status,
                "error": s.error,
                "records": len(s.records),
                "records_sha256": _sha256(records[s.suite]),
                "comparisons": None if s.comparisons is None else len(s.comparisons),
            }
            for s in run.suites
        ],
        "target": {
            "kind": target["kind"],
            "mode": target["mode"],
            "code_sha256": target["code_sha256"],
            "probe": target["probe"],
            "repeatable": target["repeatable"],
            "label_resolution": target["label_resolution"],
            "builds": builds,
            "observed": target["observed"],
        },
        "stages": sorted(
            (s.stage, s.count) for s in run.stage_stats if s.stage in ("target", "target_build")
        ),
        "spec_yaml": spec.splitlines(),
    }
    if any(held.values()):
        recorded["held"] = {suite: values for suite, values in held.items() if values}
    return recorded


def test_the_template_lab_run_matches_its_golden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record = json.loads(json.dumps(snapshot(tmp_path, monkeypatch)))
    if _CALLER_RAG_CRUCIBLE_ENV.get("RAG_CRUCIBLE_UPDATE_GOLDEN") == "1":
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        return
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    # Key by key, so a failure names what moved.
    assert list(record) == list(golden)
    assert [m["name"] + m["variant"] for m in record["metrics"]] == [
        m["name"] + m["variant"] for m in golden["metrics"]
    ]
    for got, want in zip(record["metrics"], golden["metrics"], strict=True):
        assert got == want, (want["suite"], want["name"], want["variant"])
    for key in ("suites", "target", "stages", "spec_yaml"):
        assert record[key] == golden[key], key
    for suite, values in golden.get("held", {}).items():
        assert list(record["held"]) == list(golden["held"])
        assert held_match(record["held"][suite], values), suite


def test_the_golden_is_not_vacuous() -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert {s["suite"]: s["status"] for s in golden["suites"]} == dict.fromkeys(
        ("retrieval", "faithfulness", "security", "privacy"), "succeeded"
    )
    measured = [m for m in golden["metrics"] if m["state"] == "measured"]
    assert len(measured) >= 20
    assert golden["target"]["probe"] == "passed"
    assert [b["role"] for b in golden["target"]["builds"]] == [
        "probe-1",
        "probe-2",
        "clean",
        "attacked",
        "canaries",
        "canaries",
    ]
    spec = yaml.safe_load("\n".join(golden["spec_yaml"]))
    template = (REPO_ROOT / TARGET_TEMPLATE_SOURCE).read_bytes()
    assert spec["target"]["code_sha256"] == hashlib.sha256(template).hexdigest()
    assert golden["target"]["code_sha256"] == spec["target"]["code_sha256"]
