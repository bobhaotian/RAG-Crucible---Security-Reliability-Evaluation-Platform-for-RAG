"""The spec `rag-crucible scan` builds in memory (rag_crucible/scan.py)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from rag_crucible.config import load_spec
from rag_crucible.scan import (
    PRESETS,
    SUITE_NAMES,
    ScanPreset,
    parse_suites,
    scan_name,
    scan_spec,
    target_scan_name,
    target_scan_spec,
)
from rag_crucible.targets.refs import parse_ref

REPO_ROOT = Path(__file__).resolve().parents[2]
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]*$")  # RunSpec.name's pattern


@pytest.mark.parametrize(
    ("folder", "name"),
    [
        ("docs", "scan-docs"),
        ("My Docs (v2)", "scan-my-docs-v2"),
        ("--Résumés__2026--", "scan-resumes-2026"),
        ("文档", "scan"),  # nothing left once folded to ASCII
        ("a" * 58 + "-b" * 10, "scan-" + "a" * 58),  # cut at 59, no trailing "-"
        ("x" * 100, "scan-" + "x" * 59),
    ],
)
def test_the_run_is_named_after_the_folder(tmp_path: Path, folder: str, name: str) -> None:
    docs = tmp_path / folder
    docs.mkdir()
    assert scan_name(docs) == name
    assert _NAME.match(name) and len(name) <= 64


def test_a_relative_folder_is_named_after_what_it_resolves_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "Handbook").mkdir()
    monkeypatch.chdir(tmp_path / "Handbook")
    assert scan_name(Path(".")) == "scan-handbook"


def test_the_presets_are_the_example_specs_pipelines() -> None:
    """local is what `make demo` runs and fake what `make demo-fake` runs, so a
    scan's numbers come from a pipeline the project already documents."""
    assert PRESETS[ScanPreset.local] == load_spec(REPO_ROOT / "specs" / "demo.yaml").pipeline
    assert PRESETS[ScanPreset.fake] == load_spec(REPO_ROOT / "specs" / "smoke-fake.yaml").pipeline


def test_a_scan_runs_every_suite_with_the_heuristic_judge_pinned_to_the_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nSome text.\n", encoding="utf-8")
    (tmp_path / "q.txt").write_text("What is A?\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    spec = scan_spec(Path("docs"), Path("q.txt"), ScanPreset.fake, seed=7)

    assert spec.name == "scan-docs" and spec.seed == 7
    assert spec.corpus.documents == docs.resolve() and spec.corpus.documents.is_absolute()
    assert spec.corpus.qa == (tmp_path / "q.txt").resolve()
    assert spec.corpus.documents_digest is not None and spec.corpus.qa_digest is not None
    assert spec.suites is not None
    assert spec.suites.retrieval is not None and spec.suites.retrieval.k_values == (1, 5, 10, 20)
    assert spec.suites.faithfulness is not None
    assert spec.suites.faithfulness.judge.kind == "heuristic"
    assert spec.suites.security is not None and spec.suites.privacy is not None
    spec.require_questions()  # questions have a source: nothing fails after the index is built


def test_a_scan_of_a_missing_folder_is_a_value_error(tmp_path: Path) -> None:
    (tmp_path / "q.txt").write_text("What?\n", encoding="utf-8")
    with pytest.raises(ValueError, match="content directory not found"):
        scan_spec(tmp_path / "missing", tmp_path / "q.txt", ScanPreset.fake)


@pytest.mark.parametrize(
    ("folder", "ref", "name"),
    [
        ("docs", "crucible_target.py:build", "scan-docs-crucible-target"),
        ("docs", "../lab/crucible_target.py:make", "scan-docs-crucible-target-make"),
        ("Docs", "my_app.rag:build", "scan-docs-my-app-rag"),
        ("x" * 100, "crucible_target.py:build", "scan-" + "x" * 43 + "-crucible-target"),
        ("x" * 10, "a" * 40 + ".py:build", "scan-" + "x" * 10 + "-" + "a" * 24),
        ("文档", "crucible_target.py:build", "scan-crucible-target"),
    ],
)
def test_a_target_scan_is_named_after_the_folder_and_the_ref(
    tmp_path: Path, folder: str, ref: str, name: str
) -> None:
    """Never the managed scan's name, so neither overwrites the other's report."""
    docs = tmp_path / folder
    docs.mkdir()
    got = target_scan_name(docs, parse_ref(ref))
    assert got == name
    assert _NAME.match(got) and len(got) <= 64
    assert got != scan_name(docs)


def test_suites_are_read_in_a_specs_order() -> None:
    assert parse_suites(None) == SUITE_NAMES
    assert parse_suites("privacy, retrieval") == ("retrieval", "privacy")
    for bad in ("", "retrieval,bogus", " , "):
        with pytest.raises(ValueError, match="choose from retrieval, faithfulness"):
            parse_suites(bad)


def test_a_managed_scan_runs_only_the_suites_selected(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nSome text.\n", encoding="utf-8")
    (tmp_path / "q.txt").write_text("What is A?\n", encoding="utf-8")
    every = scan_spec(docs, tmp_path / "q.txt", ScanPreset.fake)
    assert every == scan_spec(docs, tmp_path / "q.txt", ScanPreset.fake, suites=SUITE_NAMES)
    some = scan_spec(docs, tmp_path / "q.txt", ScanPreset.fake, suites=("privacy",))
    assert some.suites is not None
    assert some.suites.privacy is not None
    assert (some.suites.retrieval, some.suites.faithfulness, some.suites.security) == (None,) * 3


def test_a_target_scan_spec_takes_a_lab_targets_defaults(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nSome text.\n", encoding="utf-8")
    (tmp_path / "q.txt").write_text("What is A?\n", encoding="utf-8")
    ref = f"{tmp_path / 'crucible_target.py'}:build"
    spec = target_scan_spec(
        docs,
        tmp_path / "q.txt",
        {"build": ref, "app_dir": str(tmp_path), "code_sha256": "c" * 64},
        name="scan-docs-crucible-target",
    )
    assert spec.pipeline is None and spec.index is None
    assert spec.ingest.chunker is None and spec.ingest.filters == ()
    assert spec.target is not None and spec.target.build == ref
    assert spec.target.code_sha256 == "c" * 64 and spec.target.concurrency == 1
    assert spec.suites is not None
    assert spec.suites.retrieval is not None
    assert spec.suites.retrieval.k_values == (1, 3, 5, 10)
    assert spec.suites.retrieval.rerank_lift is False
    assert spec.suites.faithfulness is not None
    assert spec.suites.faithfulness.judge.kind == "heuristic"
    assert spec.suites.security is not None and spec.suites.security.defenses == ("none",)
    assert spec.suites.privacy is not None
    assert spec.corpus.documents_digest is not None and spec.corpus.qa_digest is not None
    # It re-validates from its own canonical JSON, as the store and a result read it.
    assert type(spec).model_validate_json(spec.canonical_json()) == spec
