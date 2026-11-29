"""scripts/check_wheel.py on synthetic wheels: the package-layout rules, and the
bundled examples `rag-crucible init` needs."""

from __future__ import annotations

import zipfile
from pathlib import Path

from scripts.check_wheel import REQUIRED_EXAMPLES, check, main

DIST_INFO = "rag_crucible-0.1.0.dist-info"
ENTRY_POINTS = "[console_scripts]\nrag-crucible = rag_crucible.cli:app\n"
CORPUS_DOC = "rag_crucible/examples/datasets/seeded/corpus/kb/doc.md"


def _wheel(tmp_path: Path, names: list[str], *, name: str = "w.whl") -> Path:
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as archive:
        for entry in names:
            archive.writestr(entry, "x")
        archive.writestr(f"{DIST_INFO}/entry_points.txt", ENTRY_POINTS)
    return path


def _complete() -> list[str]:
    return ["rag_crucible/__init__.py", *REQUIRED_EXAMPLES, CORPUS_DOC]


def test_a_complete_wheel_passes(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, _complete())
    assert check(wheel) == []
    assert main([str(wheel)]) == 0


def test_a_wheel_without_the_examples_fails(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, ["rag_crucible/__init__.py"])

    errors = check(wheel)

    assert "missing rag_crucible/examples/specs/smoke-fake.yaml" in errors
    assert "missing rag_crucible/examples/datasets/seeded/qa.jsonl" in errors
    assert "no documents under rag_crucible/examples/datasets/seeded/corpus/" in errors
    assert main([str(wheel)]) == 1


def test_each_required_example_is_required(tmp_path: Path) -> None:
    for required in REQUIRED_EXAMPLES:
        names = [n for n in _complete() if n != required]
        assert check(_wheel(tmp_path, names)) == [f"missing {required}"], required


def test_a_hidden_or_cache_file_in_the_examples_fails(tmp_path: Path) -> None:
    hidden = "rag_crucible/examples/datasets/seeded/corpus/.DS_Store"
    cache = "rag_crucible/examples/__pycache__/x.pyc"

    errors = check(_wheel(tmp_path, [*_complete(), hidden, cache]))

    assert errors == [
        f"hidden or cache file {hidden} would be copied out by init",
        f"hidden or cache file {cache} would be copied out by init",
    ]


def test_another_top_level_package_still_fails(tmp_path: Path) -> None:
    errors = check(_wheel(tmp_path, [*_complete(), "crucible/__init__.py"]))
    assert errors == [
        "top-level entries are ['crucible', 'rag_crucible'], expected only 'rag_crucible'"
    ]
