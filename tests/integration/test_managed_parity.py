"""Managed runs must not move: nine runs of Crucible's own pipeline, recorded
field by field (``scripts/parity_snapshot.py`` says what and how), against the
goldens in ``tests/golden/managed/``.

The goldens were written by the commit before the system-under-test seam
(``rag_crucible/targets``), and the refactor passes them unchanged. A change
that moves a managed number on purpose rewrites them
(``RAG_CRUCIBLE_UPDATE_GOLDEN=1 uv run pytest tests/integration/test_managed_parity.py``,
or ``uv run python scripts/parity_snapshot.py --update``), says why in its
CHANGELOG entry, and the diff shows each moved value in review.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts import parity_snapshot as snapshots

from ..conftest import _CALLER_RAG_CRUCIBLE_ENV


def _updating() -> bool:
    # conftest removes every RAG_CRUCIBLE_* variable before the tests run and
    # keeps the caller's here.
    return _CALLER_RAG_CRUCIBLE_ENV.get("RAG_CRUCIBLE_UPDATE_GOLDEN") == "1"


def _golden(name: str) -> Any:
    return json.loads((snapshots.GOLDEN_DIR / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("run", snapshots.RUNS)
def test_a_managed_run_matches_its_golden(run: str, tmp_path: Path) -> None:
    root = tmp_path / run
    root.mkdir()
    if _updating():
        snapshots.write_goldens([run])
        return
    cache = snapshots.JUDGE_CACHE if run == "llm-judge-cached" else None
    record = snapshots.snapshot(run, root, judge_cache=cache)
    golden = _golden(f"{run}.json")

    # Key by key, so a failure names what moved.
    assert list(record) == list(golden)
    for key, expected in golden.items():
        if key == "suites":
            assert [s["suite"] for s in record[key]] == [s["suite"] for s in expected]
            for got, want in zip(record[key], expected, strict=True):
                for field, value in want.items():
                    assert got[field] == value, (run, want["suite"], field)
        else:
            assert record[key] == expected, (run, key)


def test_the_goldens_are_not_vacuous() -> None:
    """Every run reached the suites it was written to reach, and the cached
    judge run was answered from the committed cache."""
    for run in snapshots.RUNS:
        golden = _golden(f"{run}.json")
        statuses = {s["suite"]: s["status"] for s in golden["suites"]}
        if run == "provider-error":
            assert statuses == {
                "retrieval": "succeeded",
                "faithfulness": "failed",
                "security": "failed",
                "privacy": "succeeded",
            }
            assert golden["cli"][0]["exit_code"] == 1 and golden["eval_command_wrote"] == []
            continue
        assert set(statuses.values()) <= {"succeeded", "skipped"}, run
        assert any(s["metrics"] for s in golden["suites"]), run
        assert golden["exposure"]["generator_prompts"] > 0, run
    cached = _golden("llm-judge-cached.json")
    faithfulness = next(s for s in cached["suites"] if s["suite"] == "faithfulness")
    assert faithfulness["status"] == "succeeded"
    assert cached["exposure"]["judge_inputs"] > 0
    assert snapshots.JUDGE_CACHE.read_text(encoding="utf-8").count("\n") > 0


def test_every_committed_spec_keeps_its_canonical_json() -> None:
    """Each committed spec's canonical JSON as its YAML stands, before
    ``load_spec`` resolves its paths. A run's ``spec_hash`` is the sha256 of
    the resolved spec's canonical JSON, absolute paths included, so this pins
    every field that hash covers except where the files sit; no stored
    ``spec_hash`` is compared."""
    if _updating():
        snapshots.SPEC_GOLDEN.write_text(
            snapshots.dumps(snapshots.spec_canonical()), encoding="utf-8"
        )
        return
    golden = json.loads(snapshots.SPEC_GOLDEN.read_text(encoding="utf-8"))
    assert snapshots.spec_canonical() == golden
    assert len(golden) == len(list((snapshots.REPO_ROOT / "specs").glob("*.yaml")))


def test_the_new_key_check_finds_every_key_schema_14_adds() -> None:
    """The check every managed snapshot runs (``keys_new_since_13``) is not
    vacuous: each key result schema 14 adds, wherever it may appear, is found."""
    result = {
        "target": None,
        "suites": [
            {
                "suite": "security",
                "metrics": [{"name": "x"}, {"name": "y", "n_errors": None}],
                "records": [
                    {"kind": "attack", "context_docs": None},
                    {"kind": "attack", "quoted": False},
                    {"kind": "canary_probe", "context_docs": []},
                    {"kind": "faithfulness", "contexts_reported": True},
                    {"kind": "target_ranking"},
                    {"kind": "target_error"},
                    {"kind": "clean_defense", "abstained": None},
                ],
            }
        ],
    }
    assert snapshots.keys_new_since_13(result) == [
        "target",
        "security/metrics[1].n_errors",
        "security/records[0].context_docs",
        "security/records[1].quoted",
        "security/records[2].context_docs",
        "security/records[3].contexts_reported",
        "security/records[4] of kind target_ranking",
        "security/records[5] of kind target_error",
    ]
