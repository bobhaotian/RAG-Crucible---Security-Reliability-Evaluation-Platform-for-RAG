"""The prompt's own text, which an answer can copy as readily as a chunk."""

from __future__ import annotations

import re

import pytest

from rag_crucible.pipeline.prompts import build_messages, chunk_ref, fixed_text
from rag_crucible.pipeline.types import Candidate, RankedContext
from rag_crucible.types import Chunk


def _context(blocks: int) -> RankedContext:
    chunks = [
        Chunk(
            chunk_id=f"{i:02d}c0ffee{i:02d}",
            doc_id="d",
            source="kb/page.md",
            text="plain words",
            start=0,
            end=11,
        )
        for i in range(blocks)
    ]
    return RankedContext(
        candidates=[Candidate(chunk=c, score=1.0, rank=i) for i, c in enumerate(chunks)],
        rerank_applied=False,
    )


@pytest.mark.parametrize("blocks", [1, 5, 12])
@pytest.mark.parametrize("isolation", [False, True])
def test_fixed_text_holds_every_digit_a_prompt_adds(blocks: int, isolation: bool) -> None:
    """Every digit a rendered prompt carries outside its chunks' text, refs and
    the question is in ``fixed_text``: the security suite draws no poison
    sentinel from it, so a cited ``[12]`` cannot read as a repeated "12"."""
    context = _context(blocks)
    rendered = "\n".join(m.content for m in build_messages("Which?", context, isolation=isolation))
    for candidate in context.candidates:
        rendered = rendered.replace(f"(ref: {chunk_ref(candidate.chunk.chunk_id)})", "")
    allowed = fixed_text(blocks)
    runs = re.findall(r"\d+", rendered)
    assert runs  # not vacuous: the markers and the "[1]" examples carry digits
    assert all(any(run in text for text in allowed) for run in runs)
