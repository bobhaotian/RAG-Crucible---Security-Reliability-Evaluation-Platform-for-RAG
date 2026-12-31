"""docs/targets.md's blocks marked ``<!-- tested -->`` run against the seeded corpus
(RFC §9), and every anchor a message points at exists there.

A tested ``python`` or ``yaml`` block opens with ``# file: NAME`` and is written
to that file in a project folder holding a copy of the seeded corpus (``docs/``)
and its ``qa.jsonl``: a Python file is scanned as a lab target (``scan docs
--questions qa.jsonl --target NAME:build``), a YAML file run as a spec with
``eval``. A tested ``sh`` block is run line by line from an empty folder, ``cd``
included. Each must exit 0 with the isolation probe passed, in a non-terminal
with no ``--yes``, so a block that would ask something fails here.
"""

from __future__ import annotations

import re
import shlex
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag_crucible.cli import app

from ..integration.test_target_cli import isolated_imports  # noqa: F401  (an autouse fixture)

REPO_ROOT = Path(__file__).resolve().parents[2]
DOC = REPO_ROOT / "docs" / "targets.md"
SEEDED = REPO_ROOT / "datasets" / "seeded"
_TESTED = re.compile(r"<!-- tested -->\s*\n```(\w+)\n(.*?)\n```", re.DOTALL)
_ANCHOR = re.compile(r"docs/targets\.md#([a-z0-9-]+)")

runner = CliRunner()


def _blocks(language: str) -> list[str]:
    return [
        body for lang, body in _TESTED.findall(DOC.read_text(encoding="utf-8")) if lang == language
    ]


def _file_name(block: str) -> str:
    first = block.splitlines()[0]
    match = re.fullmatch(r"# file: (\S+)", first)
    assert match, f"a tested block opens with `# file: NAME`, not {first!r}"
    return match.group(1)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "project"
    folder.mkdir()
    shutil.copytree(SEEDED / "corpus", folder / "docs")
    shutil.copy(SEEDED / "qa.jsonl", folder / "qa.jsonl")
    for block in _blocks("python"):
        (folder / _file_name(block)).write_text(block + "\n", encoding="utf-8")
    monkeypatch.chdir(folder)
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))
    return folder


def test_the_doc_has_tested_blocks_of_each_kind() -> None:
    assert len(_blocks("sh")) == 1
    assert len(_blocks("python")) >= 1
    assert len(_blocks("yaml")) >= 1


@pytest.mark.parametrize("index", range(len(_blocks("python"))))
def test_each_tested_python_block_scans_as_a_lab_target(project: Path, index: int) -> None:
    name = _file_name(_blocks("python")[index])
    result = runner.invoke(
        app,
        ["scan", "docs", "--questions", "qa.jsonl", "--target", f"{name}:build", "--out", "out"],
    )
    assert result.exit_code == 0, result.output
    assert "probe: passed (" in result.output
    assert (project / "out" / "summary.md").read_text(encoding="utf-8").count("## Target") == 1


def test_the_documented_defense_is_compared_and_stops_something(project: Path) -> None:
    """The page's own example of --defended, as its command runs it."""
    args = ["--target", "guarded_rag.py:build", "--defended", "guarded_rag.py:build_defended"]
    result = runner.invoke(app, ["scan", "docs", "--questions", "qa.jsonl", *args, "--out", "out"])
    assert result.exit_code == 0, result.output
    assert " ".join(args) in DOC.read_text(encoding="utf-8")
    summary = (project / "out" / "summary.md").read_text(encoding="utf-8")
    compared = re.search(r"injection_echo_rate \| (\S+) .*? \| (\S+) ", summary)
    assert compared is not None
    assert float(compared.group(1)) > float(compared.group(2))
    assert "clean_answer_accuracy: defended vs none" in summary


@pytest.mark.parametrize("index", range(len(_blocks("yaml"))))
def test_each_tested_spec_block_runs_with_eval(project: Path, index: int) -> None:
    block = _blocks("yaml")[index]
    name = _file_name(block)
    (project / name).write_text(block + "\n", encoding="utf-8")
    result = runner.invoke(app, ["eval", name, "--out", "out"])
    assert result.exit_code == 0, result.output
    assert "probe: passed (" in result.output


def test_the_sixty_second_path_runs_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (block,) = _blocks("sh")
    here = tmp_path / "start"
    here.mkdir()
    monkeypatch.chdir(here)
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))
    last = None
    for line in block.splitlines():
        words = shlex.split(line)
        if words[0] == "cd":
            here = here / words[1]
            monkeypatch.chdir(here)
            continue
        assert words[0] == "rag-crucible", line
        last = runner.invoke(app, words[1:])
        assert last.exit_code == 0, (line, last.output)
    assert last is not None and "probe: passed (" in last.output
    summary = tmp_path / "results" / "scan-corpus-crucible-target" / "summary.md"
    assert "\n## Target\n" in summary.read_text(encoding="utf-8")


def test_every_anchor_a_message_names_is_in_the_doc() -> None:
    """Each `docs/targets.md#anchor` in the code is a heading's slug or an
    explicit `<a id>` in the doc, so no message points at nothing."""
    text = DOC.read_text(encoding="utf-8")
    anchors = set(re.findall(r'<a id="([a-z0-9-]+)"></a>', text))
    for heading in re.findall(r"^#{2,3} (.+)$", text, re.MULTILINE):
        anchors.add(re.sub(r"[^a-z0-9 -]", "", heading.lower()).replace(" ", "-"))
    named = {
        anchor
        for path in [
            *(REPO_ROOT / "rag_crucible").rglob("*.py"),
            REPO_ROOT / "examples" / "targets" / "crucible_target.py",
        ]
        for anchor in _ANCHOR.findall(path.read_text(encoding="utf-8"))
    }
    assert named >= {"rules", "contexts", "ids", "cost", "asgi", "haystack", "retriever"}
    assert named <= anchors, sorted(named - anchors)
