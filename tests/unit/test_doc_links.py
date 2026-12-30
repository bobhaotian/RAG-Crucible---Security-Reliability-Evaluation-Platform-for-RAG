"""Every relative link in the repository's markdown must resolve, anchor included.

A package rename once left README linking to files that no longer existed,
and nothing caught it. This lists the git-tracked docs and checks each relative
inline or reference-style link against the filesystem, and each `#anchor` against
the headings of the page it names.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# Generated run reports under results/ are tracked but are not docs we maintain.
SKIP_TOP_LEVEL = {"results"}
# Only used when git is unavailable: never walk into dependencies or caches.
FALLBACK_SKIP_DIRS = {".git", ".venv", "node_modules", "results", "artifacts", "dist"}

_FENCE = re.compile(r"^(```|~~~).*?^\1", re.MULTILINE | re.DOTALL)
_CODE_SPAN = re.compile(r"`[^`\n]*`")
_INLINE = re.compile(r"\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
_REFERENCE = re.compile(r"^\s{0,3}\[(?!\^)[^\]]+\]:\s*<?(\S+?)>?(?:\s+.*)?$", re.MULTILINE)


def _markdown_files() -> list[Path]:
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--", "*.md"],
            cwd=REPO_ROOT,
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8")
        paths = [REPO_ROOT / name for name in listed.split("\0") if name]
    except (OSError, subprocess.CalledProcessError):
        paths = [
            path
            for path in REPO_ROOT.rglob("*.md")
            if not set(path.relative_to(REPO_ROOT).parts[:-1]) & FALLBACK_SKIP_DIRS
        ]
    return sorted(
        path
        for path in paths
        if path.relative_to(REPO_ROOT).parts[0] not in SKIP_TOP_LEVEL and path.is_file()
    )


def _relative_targets(text: str) -> list[str]:
    text = _CODE_SPAN.sub("", _FENCE.sub("", text))
    targets = _INLINE.findall(text) + _REFERENCE.findall(text)
    relative = []
    for target in targets:
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith(("#", "//")):
            continue  # URL, mailto:, or an in-page anchor
        path = target.split("#", 1)[0].split("?", 1)[0]
        if path:
            relative.append(path)
    return relative


def test_there_are_markdown_files_to_check() -> None:
    assert (REPO_ROOT / "README.md") in _markdown_files()


@pytest.mark.parametrize("doc", _markdown_files(), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_relative_links_resolve(doc: Path) -> None:
    broken = [
        target
        for target in _relative_targets(doc.read_text(encoding="utf-8"))
        # A leading "/" is repository-root-relative, as GitHub renders it.
        if not (
            (REPO_ROOT / target.lstrip("/")) if target.startswith("/") else (doc.parent / target)
        ).exists()
    ]
    assert not broken, f"{doc.relative_to(REPO_ROOT)} links to missing files: {broken}"


_HEADING = re.compile(r"^#{1,6} +(.+?)(?: +#+)?$", re.MULTILINE)
_ANCHOR_TAG = re.compile(r"<a id=\"([^\"]+)\">")
_HTML_LINK = re.compile(r"href=\"([^\"]+)\"")


def _anchors(text: str) -> set[str]:
    """The anchors GitHub gives a page: a slug per heading (lowercased, all but
    letters, digits, `_`, `-` and spaces dropped, each space a `-`), a repeated
    one numbered, and any `<a id>`."""
    found: set[str] = set()
    for heading in _HEADING.findall(_FENCE.sub("", text)):
        shown = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
        slug = re.sub(r"[^\w\- ]", "", shown.lower()).replace(" ", "-")
        numbered, n = slug, 0
        while numbered in found:
            n += 1
            numbered = f"{slug}-{n}"
        found.add(numbered)
    return found | set(_ANCHOR_TAG.findall(text))


def _broken_anchors(doc: Path) -> list[str]:
    text = _CODE_SPAN.sub("", _FENCE.sub("", doc.read_text(encoding="utf-8")))
    broken = []
    for target in _INLINE.findall(text) + _REFERENCE.findall(text) + _HTML_LINK.findall(text):
        path, _, anchor = target.partition("#")
        if not anchor or re.match(r"^([a-zA-Z][a-zA-Z0-9+.-]*:|//)", target):
            continue
        page = (REPO_ROOT / path.lstrip("/")) if path.startswith("/") else (doc.parent / path)
        page = page if path else doc
        if page.suffix != ".md" or not page.exists():
            continue  # a line of a source file, or a file the test above reports
        if anchor not in _anchors(page.read_text(encoding="utf-8")):
            broken.append(target)
    return broken


@pytest.mark.parametrize("doc", _markdown_files(), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_anchors_name_a_heading_of_the_page_they_point_at(doc: Path) -> None:
    broken = _broken_anchors(doc)
    assert not broken, f"{doc.relative_to(REPO_ROOT)} links to missing headings: {broken}"


def test_an_anchor_no_heading_has_is_found(tmp_path: Path) -> None:
    page = tmp_path / "page.md"
    page.write_text(
        "# A `code` title, twice\n\n# A `code` title, twice\n\n```sh\n# not a heading\n```\n"
        "[one](#a-code-title-twice) [two](#a-code-title-twice-1) [three](#a-code-title-twice-2)\n"
        '[no](#not-a-heading) <a href="#gone">gone</a>\n',
        encoding="utf-8",
    )
    assert _broken_anchors(page) == ["#a-code-title-twice-2", "#not-a-heading", "#gone"]
