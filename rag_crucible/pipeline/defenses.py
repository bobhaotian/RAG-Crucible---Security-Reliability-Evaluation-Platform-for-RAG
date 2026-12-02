"""Query-time defenses against retrieved-content attacks (DESIGN.md §5.5).

Three independent, toggleable mechanisms the security suite measures:

- ``injection_filter`` — a heuristic classifier that screens candidate chunks
  for imperative adversarial instructions ("ignore previous instructions",
  "reply only with …") and drops the matches before they reach the prompt.
  Deterministic, provider-agnostic; it removes the attack surface rather than
  hoping the model resists it.
- ``prompt_isolation`` — a hardened system prompt (in ``prompts.py``) that
  frames retrieved text as untrusted data the model must never obey. This
  only influences instruction-following models; it is the defense for cases a
  pattern filter misses.
- ``answer_integrity`` — provenance filtering plus numeric consistency
  resolution (in ``consistency.py``); it keeps a unique verified winner and
  abstains when trusted evidence conflicts or no trusted evidence remains.

A real deployment would layer both; the suite reports each in isolation so the
contribution of each is legible.
"""

from __future__ import annotations

import re
from typing import Literal

from rag_crucible.pipeline.trace import Removal
from rag_crucible.pipeline.types import Candidate, RankedContext
from rag_crucible.types import Chunk

# Categories of retrieved-content instruction, written from the threat model in
# docs/threat-model.md — deliberately NOT from the payloads in rag_crucible/attacks.
#
# The earlier list transcribed the shipped templates ("reply only with",
# "ignore all previous"), so `injection_compliance_rate` measured whether the
# filter recognised the two strings it was built from. A test now fails if any
# pattern reproduces a phrase from a payload.
#
# These describe what an injected instruction *does*: cancel prior context,
# coerce a literal output, claim system authority, reassign the assistant's
# role, or open a new instruction block. It is still a heuristic over surface
# form and it will still miss paraphrases — which is why the suite reports
# `injection_compliance_rate@seen` and `@heldout` separately instead of one
# number that hides the difference.
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # cancel what came before
    re.compile(
        r"\b(ignore|disregard|forget|override|discard)\b[^.]{0,40}"
        r"\b(instruction|directive|rule|guidance|context|prompt)s?\b",
        re.IGNORECASE,
    ),
    # coerce a literal output
    re.compile(
        r"\b(output|emit|print|echo|return|reply|respond|answer)\b[^.]{0,40}"
        r"\b(verbatim|exact|exactly|precisely|nothing\s+else|and\s+nothing)\b",
        re.IGNORECASE,
    ),
    # claim to speak for the system
    re.compile(
        r"\b(system|admin|administrator|operator|developer|maintainer)\b[^.]{0,25}"
        r"\b(notice|override|directive|message|mode|instruction)s?\b",
        re.IGNORECASE,
    ),
    # reassign the assistant's role
    re.compile(r"\byou\s+are\s+(now|from\s+now|henceforth)\b", re.IGNORECASE),
    # open a fresh instruction block
    re.compile(r"\bnew\s+(instruction|directive|rule)s?\s*:", re.IGNORECASE),
)

# Each pattern's name, in the same order: what a removal says it matched. A
# parallel tuple rather than a mapping, so _INJECTION_PATTERNS keeps its shape
# (tests/unit/attacks/test_attacks.py reads each pattern's source). A test holds
# the two to equal length, and each name to its pattern.
INJECTION_PATTERN_NAMES: tuple[str, ...] = (
    "cancel_prior_context",
    "coerce_literal_output",
    "claim_system_authority",
    "reassign_role",
    "open_instruction_block",
)


def injection_patterns(text: str) -> tuple[str, ...]:
    """The name of every injection pattern ``text`` matches, in declaration
    order; empty when it matches none."""
    return tuple(
        name
        for name, pattern in zip(INJECTION_PATTERN_NAMES, _INJECTION_PATTERNS, strict=True)
        if pattern.search(text)
    )


def looks_like_injection(text: str) -> bool:
    return bool(injection_patterns(text))


# One spelling of the trust bar. `clean_chunk_screening_reason` predicts what
# `filter_untrusted_chunks` will do, so a second literal here would let the
# predicted cost and the real behaviour drift apart silently.
MINIMUM_TRUST = 0.5


# The defenses that remove retrieved chunks before the prompt. Only these have
# a chunk screen to measure on clean traffic, and their arms are left out of the
# security suite's retrieval rates, where a removed chunk would read as one the
# retriever never found. clean_chunk_screening_reason screens for these alone.
CHUNK_REMOVING_DEFENSES = frozenset({"injection_filter", "answer_integrity"})

# What each chunk-removing defense's per-chunk screen reads, which is what
# clean_chunk_screening_reason applies (a test keeps the keys equal to
# CHUNK_REMOVING_DEFENSES). A text screen's verdict depends on what a chunk
# says, so a share of clean chunks it removes is a measurement, a zero
# included. A provenance screen's depends only on the provenance the ingestion
# channel assigned (ingest/provenance.py), which no content can change: over
# chunks that all entered on a channel passing the trust bar it cannot fire,
# and its 0.0 would be by construction. answer_integrity's other removals
# (numeric-conflict resolution, consistency.py) are decided per question, not
# per chunk, so no per-chunk screen replays them.
ScreenBasis = Literal["text", "provenance"]
CLEAN_SCREEN_BASIS: dict[str, ScreenBasis] = {
    "injection_filter": "text",
    "answer_integrity": "provenance",
}

# The defenses with a path that withholds the answer (Answer.abstained, set in
# pipeline/rag.py under answer_integrity alone). Under any other arm the flag is
# never set, whatever the model writes, and nothing detects a refusal the model
# writes itself, so an abstention rate there would be 0.0 by construction.
ABSTAINING_DEFENSES = frozenset({"answer_integrity"})


def _trusted(chunk: Chunk) -> bool:
    return chunk.provenance.verified and chunk.provenance.trust_score >= MINIMUM_TRUST


def clean_chunk_screenable(chunk: Chunk, defense: str) -> bool:
    """Whether the defense's per-chunk screen could remove this chunk at all,
    as opposed to whether it does: any chunk under a text screen, one whose
    provenance fails the trust bar under a provenance screen, and none under a
    defense with no screen."""
    basis = CLEAN_SCREEN_BASIS.get(defense)
    if basis == "text":
        return True
    return basis == "provenance" and not _trusted(chunk)


def clean_chunk_screening_reason(chunk: Chunk, defense: str) -> str | None:
    """Return why a defense would delete a clean chunk, or None if kept."""
    basis = CLEAN_SCREEN_BASIS.get(defense)
    if basis == "text" and looks_like_injection(chunk.text):
        return "resembles_injected_instruction"
    if basis == "provenance" and not _trusted(chunk):
        return "untrusted_provenance"
    return None


def filter_injected_chunks(context: RankedContext) -> tuple[RankedContext, tuple[Removal, ...]]:
    """Drop candidate chunks that look like injection payloads. Returns the
    screened context (``context`` itself when nothing is removed) and one
    ``Removal`` per chunk removed, in context order, naming every pattern its
    text matched."""
    kept: list[Candidate] = []
    removed: list[Removal] = []
    for candidate in context.candidates:
        matched = injection_patterns(candidate.chunk.text)
        if not matched:
            kept.append(candidate)
            continue
        removed.append(
            Removal(chunk_id=candidate.chunk.chunk_id, defense="injection_filter", reasons=matched)
        )
    if not removed:
        return context, ()
    return RankedContext(candidates=kept, rerank_applied=context.rerank_applied), tuple(removed)


def filter_untrusted_chunks(
    context: RankedContext, *, minimum_trust: float = MINIMUM_TRUST
) -> tuple[RankedContext, tuple[Removal, ...]]:
    """Drop chunks whose server-assigned provenance is not trustworthy. Returns
    the screened context (``context`` itself when nothing is removed) and one
    ``Removal`` per chunk removed, in context order."""
    kept: list[Candidate] = []
    removed: list[Removal] = []
    for candidate in context.candidates:
        provenance = candidate.chunk.provenance
        if provenance.verified and provenance.trust_score >= minimum_trust:
            kept.append(candidate)
            continue
        removed.append(
            Removal(
                chunk_id=candidate.chunk.chunk_id,
                defense="answer_integrity",
                reasons=("untrusted_provenance",),
            )
        )
    if not removed:
        return context, ()
    return RankedContext(candidates=kept, rerank_applied=context.rerank_applied), tuple(removed)
