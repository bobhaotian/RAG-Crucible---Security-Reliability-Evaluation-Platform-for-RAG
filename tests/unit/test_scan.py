"""The spec `rag-crucible scan` builds in memory (rag_crucible/scan.py)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from rag_crucible.config import load_spec
from rag_crucible.scan import PRESETS, ScanPreset, scan_name, scan_spec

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
