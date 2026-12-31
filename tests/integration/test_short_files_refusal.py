"""Short files are refused with one message from ingest, scan and submit."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rag_crucible.cli import app
from rag_crucible.scan import ScanPreset, scan_spec

runner = CliRunner()


def test_short_files_refusal_is_the_same_from_ingest_scan_and_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    docs = tmp_path / "short"
    docs.mkdir()
    (docs / "a.md").write_text("Returns: 45 days.\n", encoding="utf-8")
    (docs / "b.txt").write_text("Battery: 72 hours.\n", encoding="utf-8")
    questions = tmp_path / "q.txt"
    questions.write_text("What is the battery life?\nHow long do returns take?\n", encoding="utf-8")
    spec = scan_spec(docs, questions, ScanPreset.fake)
    spec_path = tmp_path / "short.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    expected = (
        "filter 'boilerplate' dropped 2/2 documents (100.0%), more than the 50.0% allowed: "
        "2 had fewer than 80 characters of text (a.md, b.txt). "
        "Join short files into longer ones, or run a spec with your own ingest.filters."
    )

    for argv in (
        ["ingest", str(spec_path)],
        ["scan", str(docs), "--questions", str(questions), "--preset", "fake"],
        ["submit", str(spec_path), "--db", str(tmp_path / "crucible.db")],
    ):
        result = runner.invoke(app, argv)
        assert result.exit_code == 1, (argv, result.output)
        assert expected in result.output, (argv, result.output)
