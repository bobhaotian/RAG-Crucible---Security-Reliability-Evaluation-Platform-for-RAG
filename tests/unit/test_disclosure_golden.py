"""The disclosure golden (RFC §8): what every committed spec's flows print for
every command, in a fixed empty environment, recorded in
tests/golden/disclosure.json. A managed spec's lines are the ones it printed
before targets existed; a target spec's say what its code receives and that
where it sends it is not known. A change that moves a line on purpose rewrites
the golden (``RAG_CRUCIBLE_UPDATE_GOLDEN=1 uv run pytest
tests/unit/test_disclosure_golden.py``) and says why in its CHANGELOG entry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, get_args

import yaml

from rag_crucible.config import RunSpec
from rag_crucible.dataflow import Command, describe_flows, render_disclosure

from ..conftest import _CALLER_RAG_CRUCIBLE_ENV

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN = REPO_ROOT / "tests" / "golden" / "disclosure.json"


def disclosures() -> dict[str, dict[str, Any]]:
    """For each committed spec, validated as its YAML stands, and each command:
    the disclosure's lines, or the error that says the command has no flows
    for it."""
    found: dict[str, dict[str, Any]] = {}
    for path in sorted((REPO_ROOT / "specs").glob("*.yaml")):
        spec = RunSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        entry: dict[str, Any] = {}
        for command in get_args(Command):
            try:
                entry[command] = render_disclosure(describe_flows(spec, command, environ={}))
            except ValueError as exc:
                entry[command] = {"error": str(exc)}
        found[path.name] = entry
    return found


def test_every_committed_spec_and_command_discloses_as_recorded() -> None:
    if _CALLER_RAG_CRUCIBLE_ENV.get("RAG_CRUCIBLE_UPDATE_GOLDEN") == "1":
        GOLDEN.write_text(json.dumps(disclosures(), indent=2, sort_keys=True) + "\n", "utf-8")
        return
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert disclosures() == golden
    assert len(golden) == len(list((REPO_ROOT / "specs").glob("*.yaml")))


def test_the_golden_holds_a_target_spec_and_never_says_nothing_leaves() -> None:
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    lab = golden["target-lab.yaml"]
    for command in ("eval", "scan", "submit", "worker"):
        lines = lab[command]
        assert lines[1] == "  target: python template_copy.py:build -> your code, in this process"
        assert "outbound: none (in-process)" not in lines
    for command in ("ingest", "query", "serve"):
        assert "builds its own index" in lab[command]["error"]
