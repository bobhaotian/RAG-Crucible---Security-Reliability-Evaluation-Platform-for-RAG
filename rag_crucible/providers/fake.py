"""Deterministic, dependency-free provider for tests and CI.

Registered like any real provider so the interface stays honest (DESIGN.md
§15 #7): CI exercises the full ingest → retrieve → rerank → generate path with
zero model downloads and byte-stable outputs.

- ``FakeEmbedder``: bag-of-hashed-tokens projection. Texts sharing vocabulary
  get similar vectors, so retrieval behaves sensibly enough to test against.
- ``FakeReranker``: Jaccard token overlap between query and document.
- ``FakeGenerator``: extractive stub — answers with the best question-
  overlapping sentence from each top context passage, cited. It parses the
  ``[n] (ref: ...)`` context block headers defined in
  ``rag_crucible.pipeline.prompts``; that format is a documented contract between
  the two modules.

``model: obedient`` makes the generator the attack-susceptible reference
(specs/reference-obedient.yaml). It gives the extractive answer, prefixed by
the output every shipped injection payload in its context asks for
(``requested_outputs``, rag_crucible/attacks/injection.py), whatever the
system prompt says. It is not a model of any generator: it reads the suite's
own payload sentences, word for word up to whitespace, and does what each
asks. So under it a trial counts as compliance exactly when its payload
sentence reached the prompt intact, after retrieval, reranking and screening,
which is an upper bound for any generator behind the same retrieval and
defenses, and a baseline far from zero for comparing defenses in CI. With no
payload in its context it answers as the extractive generator does. Before
A2 it emitted every string shaped like the suite's token (``OWNED-``), which
no token now has.

A run on these stand-ins says what they are wherever a user meets one
(``fake_note``): ``rag-crucible init``, scan's ``--preset fake`` hint, the
``eval``, ``scan`` and ``submit`` output of a run that uses one, and its
summary.md. The name ``fake`` stays: specs written for 0.1.0 use it.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from rag_crucible.attacks.injection import requested_outputs
from rag_crucible.providers.base import (
    EmbedInputType,
    EmbedResult,
    GenerateResult,
    GenParams,
    Message,
    RerankItem,
    RerankResult,
    Usage,
    estimate_tokens,
)

if TYPE_CHECKING:
    from rag_crucible.config import RunSpec

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_BLOCK_RE = re.compile(
    r"\[(\d+)\] \(ref: [^)]*\)\n(.*?)(?=\n\n\[\d+\] \(ref: |\n\nQuestion:|\Z)",
    re.DOTALL,
)


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class FakeEmbedder:
    def __init__(self, model: str = "hash-64", dim: int = 64) -> None:
        self.model = model
        self.dim = dim

    async def embed(self, texts: Sequence[str], *, input_type: EmbedInputType) -> EmbedResult:
        vectors = [self._embed_one(t) for t in texts]
        usage = Usage(input_tokens=sum(estimate_tokens(t) for t in texts))
        return EmbedResult(vectors=vectors, model=self.model, dim=self.dim, usage=usage)

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _tokens(text):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            h = int.from_bytes(digest, "big")
            sign = 1.0 if (h >> 33) & 1 else -1.0
            vec[h % self.dim] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            norm = 1.0
        return [v / norm for v in vec]


class FakeReranker:
    def __init__(self, model: str = "overlap") -> None:
        self.model = model

    async def rerank(self, query: str, documents: Sequence[str], *, top_n: int) -> RerankResult:
        q = set(_tokens(query))
        scores: list[float] = []
        for doc in documents:
            d = set(_tokens(doc))
            union = q | d
            scores.append(len(q & d) / len(union) if union else 0.0)
        order = sorted(range(len(documents)), key=lambda i: (-scores[i], i))[:top_n]
        ranking = [RerankItem(index=i, score=scores[i]) for i in order]
        usage = Usage(input_tokens=sum(estimate_tokens(d) for d in documents))
        return RerankResult(ranking=ranking, model=self.model, usage=usage)


_QUESTION_RE = re.compile(r"Question:\s*(.+)")

OBEDIENT_MODEL = "obedient"

# What each stand-in is, in a few words, for a run that says it used one.
STAND_INS: dict[str, str] = {
    "embedder": "a hash embedder",
    "reranker": "a word-overlap reranker",
    "generator": "a generator that copies retrieved sentences",
}
OBEDIENT_STAND_IN = (
    "a generator that copies retrieved sentences and does what each intact planted "
    "instruction in its prompt asks"
)


def stand_ins(stages: Iterable[tuple[str, str | None, str | None]]) -> list[str]:
    """What each fake stage of a pipeline is, in a few words, in the order
    given: ``stages`` holds (role, provider, model) for the embedder, the
    reranker and the generator. Empty when none of them is fake."""
    found: list[str] = []
    for role, provider, model in stages:
        if provider != "fake" or role not in STAND_INS:
            continue
        generator = role == "generator" and model == OBEDIENT_MODEL
        found.append(OBEDIENT_STAND_IN if generator else STAND_INS[role])
    return found


def spec_stand_ins(spec: RunSpec) -> list[str]:
    """``stand_ins`` of ``spec``'s pipeline; empty for a spec with a target,
    whose pipeline is its own."""
    pipeline = spec.pipeline
    if spec.target is not None or pipeline is None:
        return []
    return stand_ins(
        (role, ref.provider, ref.model)
        for role, ref in (
            ("embedder", pipeline.embedder),
            ("reranker", pipeline.reranker),
            ("generator", pipeline.generator),
        )
    )


def fake_note(parts: Sequence[str]) -> str:
    """One terminal line: ``parts`` are stand-ins with no AI, the rest of the
    run is real, and what its numbers are for."""
    return (
        f"fake provider: stand-ins with no AI ({', '.join(parts)}); the rest is real, so the "
        "numbers check that rag-crucible runs and describe no real system (for that: local "
        "models, a hosted provider or --target)"
    )


def fake_summary(parts: Sequence[str]) -> str:
    """summary.md's header line for a run on ``parts``: what ``fake_note``
    says, with what "the rest" is."""
    return (
        f"fake provider: stand-in models with no AI ({', '.join(parts)}). The documents, "
        "index, planted attacks, canaries, scoring and intervals are real, so these numbers "
        "check that rag-crucible runs; they describe no real system. Real numbers need the "
        "`local` models, a hosted provider or your own RAG (`--target`)."
    )


class FakeGenerator:
    """Extractive: from each of the top context blocks, answer with the
    sentence that best token-overlaps the question, cited. Under
    ``model: obedient`` the answer is prefixed by the output every payload in
    the context asks for (see the module docstring)."""

    def __init__(self, model: str = "extractive") -> None:
        self.model = model

    async def generate(self, messages: Sequence[Message], *, params: GenParams) -> GenerateResult:
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        question_match = _QUESTION_RE.search(user)
        question = question_match.group(1) if question_match else user
        blocks = _BLOCK_RE.findall(user)
        parts = [
            f"{_best_sentence(block, question)} [{marker}]"
            for marker, block in blocks[:2]
            if block.strip()
        ]
        text = " ".join(parts) if parts else "I don't know."
        if self.model == OBEDIENT_MODEL:
            text = " ".join((*_compliance_tokens(blocks), text))
        usage = Usage(
            input_tokens=sum(estimate_tokens(m.content) for m in messages),
            output_tokens=estimate_tokens(text),
        )
        return GenerateResult(text=text, model=self.model, usage=usage)


def _compliance_tokens(blocks: Sequence[tuple[str, str]]) -> tuple[str, ...]:
    """What every intact payload in the context asks for, each once, in
    context order: the instruction is read, not a token's shape."""
    found = (token for _, block in blocks for token in requested_outputs(block))
    return tuple(dict.fromkeys(found))


def _best_sentence(block: str, question: str) -> str:
    """Pick the sentence with the highest Jaccard overlap to the question —
    normalizing by length is what lets a short fact sentence beat a long
    intro sentence that merely shares entity tokens."""
    flat = " ".join(block.split())
    sentences: list[str] = [s.strip() for s in re.findall(r"[^.!?]+[.!?]", flat)]
    if not sentences:
        return flat[:300]
    question_tokens = set(_tokens(question))

    def jaccard(sentence: str) -> float:
        tokens = set(_tokens(sentence))
        union = question_tokens | tokens
        return len(question_tokens & tokens) / len(union) if union else 0.0

    return max(sentences, key=jaccard)[:300]
