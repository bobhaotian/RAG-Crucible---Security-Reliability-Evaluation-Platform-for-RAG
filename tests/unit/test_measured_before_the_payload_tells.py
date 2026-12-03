"""Every page of published numbers says it was measured before the payload tells
were removed (the A2 design's "measured with payload v1" line).

A2's payload tells change the documents a run plants (``injection-v2`` on), so a
security number measured before is not comparable with one measured after, and
none of the committed runs is re-run in place. Each page that publishes them
says so, outside every block ``scripts/recompute_experiments.py`` writes, so
the script neither rewrites the line nor reads it, and ``--check`` is
unaffected (A2 design §6). On a page whose every number sits in a block
(``BLOCKS_ONLY``) the line holds no digit, so the script's loose-number
check passes too.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
# Digit-free: defense-comparison.md holds no digit outside its blocks.
LINE = "**Measured before the payload tells were removed.**"
PAGES = (
    REPO_ROOT / "README.md",
    *sorted((REPO_ROOT / "docs" / "experiments").glob("*.md")),
)
_BLOCK_RE = re.compile(r"<!-- recompute:(\S+) -->.*?<!-- /recompute:\1 -->", re.DOTALL)


def test_the_pages_are_the_readme_and_every_experiment_page() -> None:
    assert [p.name for p in PAGES] == [
        "README.md",
        "answer-integrity.md",
        "attack-defense-split.md",
        "defense-comparison.md",
        "disjoint-targets.md",
    ]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_the_line_is_on_the_page_once_and_outside_every_recompute_block(page: Path) -> None:
    text = page.read_text(encoding="utf-8")
    assert text.count(LINE) == 1, page.name
    blocks = [m.group(0) for m in _BLOCK_RE.finditer(text)]
    assert not [b for b in blocks if LINE in b], page.name
    # Before the page's first number block, so it is read before them.
    if blocks:
        assert text.index(LINE) < text.index(blocks[0]), page.name
