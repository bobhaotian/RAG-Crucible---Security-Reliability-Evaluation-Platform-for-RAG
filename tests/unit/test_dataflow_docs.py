"""What the docs say about where data goes, held to what the code does.

- No doc or spec header says a run is offline once the models are downloaded:
  the local provider's libraries contact the Hugging Face Hub on every run that
  loads a model (SECURITY.md), and nothing enforces offline operation.
- The README, docs/data-handling.md, SECURITY.md and the threat model say the
  outbound disclosure is not enforcement and that nothing classifies content as sensitive.
- docs/data-handling.md names every variable a destination is read from.
- No doc says more targets is the one way, or not a way, to raise a paired
  test's discordant count: both levers work.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS = sorted(
    [REPO_ROOT / "README.md", REPO_ROOT / "SECURITY.md", *(REPO_ROOT / "docs").rglob("*.md")]
)
SPECS = sorted((REPO_ROOT / "specs").glob("*.yaml"))
DATA_HANDLING = "docs/data-handling.md"
DISCLOSURE_DOCS = ("README.md", DATA_HANDLING, "SECURITY.md", "docs/threat-model.md")

_OFFLINE_ONCE_DOWNLOADED = re.compile(
    r"offline after|everything after is offline|after the first[^.]*download[^.]*offline",
    re.IGNORECASE,
)
_ONE_LEVER = re.compile(r"more targets is the (?:only )?way|not more targets", re.IGNORECASE)


def _prose(text: str) -> str:
    return " ".join(text.split())


def _spec_header(path: Path) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    return _prose(" ".join(line.lstrip("# ") for line in lines if line.startswith("#")))


@pytest.mark.parametrize("path", [*DOCS, *SPECS], ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_nothing_says_a_run_is_offline_once_the_models_are_downloaded(path: Path) -> None:
    text = _spec_header(path) if path.suffix == ".yaml" else _prose(path.read_text("utf-8"))
    claims = _OFFLINE_ONCE_DOWNLOADED.findall(text)
    assert not claims, f"{path.name}: {claims}; the Hub is contacted on every run (SECURITY.md)"


@pytest.mark.parametrize("doc", DISCLOSURE_DOCS)
def test_the_disclosure_is_said_to_be_no_enforcement_and_no_classifier(doc: str) -> None:
    text = _prose((REPO_ROOT / doc).read_text(encoding="utf-8"))
    assert "not enforcement" in text or "not enforced" in text, doc
    no_classifier = r"\b(?:no|nothing)\b[^.]*(?:classif[^.]*sensitive|sensitive[^.]*classif)"
    assert re.search(no_classifier, text), doc


@pytest.mark.parametrize("doc", DISCLOSURE_DOCS)
def test_the_disclosure_docs_say_serve_does_not_ask(doc: str) -> None:
    """serve prints its /query spec's flows and sends that spec's run content
    without asking; a doc that says every command asks is wrong about it."""
    text = _prose((REPO_ROOT / doc).read_text(encoding="utf-8"))
    assert re.search(r"`(?:rag-crucible )?serve`[^.]*\bdoes not ask", text), doc


def test_the_data_page_names_every_variable_a_destination_is_read_from() -> None:
    page = (REPO_ROOT / DATA_HANDLING).read_text(encoding="utf-8")
    section = page.split("## What leaves the machine", 1)[1].split("\n## ", 1)[0]
    for variable in (
        "OPENAI_BASE_URL",
        "CO_API_URL",
        "QDRANT_URL",
        "HF_ENDPOINT",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "RAG_CRUCIBLE_ASSUME_YES",
    ):
        assert variable in section, variable
    assert "outbound: none (in-process)" in section


@pytest.mark.parametrize("path", DOCS, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_no_doc_names_a_single_lever_for_the_discordant_count(path: Path) -> None:
    found = _ONE_LEVER.findall(_prose(path.read_text(encoding="utf-8")))
    assert not found, f"{path.name}: {found}; more targets and harder attacks both raise it"
