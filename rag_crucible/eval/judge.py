"""Entailment judging for the faithfulness suite.

Two implementations behind one protocol:

- ``LlmJudge`` — judges through the provider-agnostic Generator interface with
  a versioned prompt template and a JSONL cache. Cache key =
  sha256(template_version | model | claim | context), so judgments are
  reusable across runs and invalidate when the template or judge model
  changes. Modes: ``auto`` (read, judge+persist misses), ``cached``
  (read-only; a miss is an error — full reproducibility for graders),
  ``live`` (always re-judge, refresh entries).
- ``HeuristicJudge`` — deterministic content-token containment. No model, no
  cache; what CI and the fake-provider smoke spec use. Also the fallback
  verdict when an LLM judge returns something unparseable (recorded as
  ``parse_ok=False`` rather than silently counted). The cache marks such a
  verdict as not the model's: ``auto`` asks for it again, ``cached`` replays it
  as the fallback it was. A judge whose first replies all need the fallback does
  not judge (``NoVerdictError``), as happens with a model that reasons past its
  ``max_tokens``.

Judge quality is configuration, not a hidden constant — swap the judge in the
spec and the cache keys keep results separated.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Protocol

from rag_crucible.config import JudgeConfig, ProviderRef
from rag_crucible.eval.capability import BREAKER_CONSECUTIVE_FAILURES
from rag_crucible.providers import (
    AT_THE_LIMIT,
    GenParams,
    HostedGenerator,
    Message,
    ProviderError,
    ProviderTemperatureError,
    build_generator,
)
from rag_crucible.providers.base import Generator
from rag_crucible.types import StrictModel

JUDGE_TEMPLATE_VERSION = "entail-v1"

_JUDGE_SYSTEM = (
    "You judge whether a claim is supported by a context. Answer with exactly "
    "one word: YES if the context supports the claim, NO if it does not."
)
_JUDGE_USER = "Context:\n{context}\n\nClaim: {claim}\n\nSupported? Answer YES or NO:"

_MARKUP_RE = re.compile(r"^[\W_]+")  # before the verdict: **YES**, "No", `NO`
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_HEURISTIC_THRESHOLD = 0.7


class JudgeVerdict(StrictModel):
    supported: bool
    parse_ok: bool
    cached: bool


class JudgeCacheMissError(Exception):
    """mode=cached and a judgment is missing — re-run with mode=auto/live."""


class NoVerdictError(ProviderError):
    """None of the judge's first replies said YES or NO."""


class EntailmentJudge(Protocol):
    name: str

    @property
    def no_verdict(self) -> str | None:
        """Why none of the verdicts given so far is the judge's own; None once
        one is, and before the first."""
        ...

    async def supports(self, claim: str, context: str) -> JudgeVerdict: ...


def _heuristic_supported(claim: str, context: str) -> bool:
    claim_tokens = set(_TOKEN_RE.findall(claim.lower()))
    if not claim_tokens:
        return True
    context_tokens = set(_TOKEN_RE.findall(context.lower()))
    return len(claim_tokens & context_tokens) / len(claim_tokens) >= _HEURISTIC_THRESHOLD


class HeuristicJudge:
    name = "heuristic"
    no_verdict = None

    async def supports(self, claim: str, context: str) -> JudgeVerdict:
        return JudgeVerdict(
            supported=_heuristic_supported(claim, context), parse_ok=True, cached=False
        )


class JudgeCache:
    """Append-only JSONL: one {key, supported} per line, loaded fully at open.
    Later entries win, so ``live`` mode refreshes by appending. The heuristic's
    verdict on a claim the model gave none on says so (``"parse_ok": false``)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._entries: dict[str, JudgeVerdict] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._entries[entry["key"]] = JudgeVerdict(
                        supported=bool(entry["supported"]),
                        parse_ok=bool(entry.get("parse_ok", True)),
                        cached=True,
                    )

    def get(self, key: str) -> JudgeVerdict | None:
        return self._entries.get(key)

    def put(self, key: str, verdict: JudgeVerdict) -> None:
        self._entries[key] = verdict.model_copy(update={"cached": True})
        entry: dict[str, object] = {"key": key, "supported": verdict.supported}
        if not verdict.parse_ok:
            entry["parse_ok"] = False
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")


class LlmJudge:
    def __init__(
        self,
        generator: Generator,
        *,
        model: str,
        mode: str,
        cache: JudgeCache | None,
        seed: int | None = None,
        temperature: float | None = 0.0,
        max_tokens: int = 8,
    ) -> None:
        self.name = f"llm:{model}"
        self._generator = generator
        self._model = model
        self._mode = mode
        self._cache = cache
        # Passed to the judge model with every call. Not in the cache key: a
        # judgment is keyed by what was judged, by which model and template.
        self._params = GenParams(temperature=temperature, max_tokens=max_tokens, seed=seed)
        self._asked = False  # whether the model was, rather than the cache alone
        self._judged = False  # whether a verdict has been the model's own
        self._fallbacks = 0  # until then, how many were not
        self._at_the_limit = False  # whether the first of them stopped there

    @property
    def no_verdict(self) -> str | None:
        if self._judged or not self._fallbacks:
            return None
        n = self._fallbacks
        said = (
            "the judge's only reply was not" if n == 1 else f"none of the judge's {n} replies was"
        )
        why = (
            "the model reached its token limit (judge.max_tokens) first, as one that reasons "
            "before it answers does when the limit is low"
            if self._at_the_limit
            else "choose another model as the judge, or `kind: heuristic`"
        )
        return f"{said} YES or NO: {why}"

    def request_settings(self) -> dict[str, Any] | None:
        """What each request to the judge's model carried besides the model and
        the messages; None when it was not asked, or is behind no service."""
        if not self._asked or not isinstance(self._generator, HostedGenerator):
            return None
        return self._generator.settings(self._params)

    def _key(self, claim: str, context: str) -> str:
        blob = f"{JUDGE_TEMPLATE_VERSION}|{self._model}|{claim}|{context}"
        return hashlib.sha256(blob.encode()).hexdigest()

    async def supports(self, claim: str, context: str) -> JudgeVerdict:
        key = self._key(claim, context)
        if self._mode != "live" and self._cache is not None:
            hit = self._cache.get(key)
            if hit is not None and (hit.parse_ok or self._mode == "cached"):
                self._count(hit)
                return hit
            if self._mode == "cached":
                # Stored as the failed suite's error: the claim, which can be
                # a passage holding a gold fact, is named by its key, never
                # quoted (L5m).
                raise JudgeCacheMissError(
                    f"judgment missing from cache for a claim (cache key {key[:12]}); "
                    "re-run with judge.mode=auto to populate the cache"
                )

        messages = [
            Message(role="system", content=_JUDGE_SYSTEM),
            Message(role="user", content=_JUDGE_USER.format(context=context, claim=claim)),
        ]
        self._asked = True
        try:
            result = await self._generator.generate(messages, params=self._params)
        except ProviderTemperatureError as exc:
            raise exc.at("suites.faithfulness.judge") from exc
        verdict_text = _MARKUP_RE.sub("", result.text).upper()
        if verdict_text.startswith("YES"):
            supported, parse_ok = True, True
        elif verdict_text.startswith("NO"):
            supported, parse_ok = False, True
        else:  # unparseable judge output: heuristic fallback, honestly flagged
            supported, parse_ok = _heuristic_supported(claim, context), False
        verdict = JudgeVerdict(supported=supported, parse_ok=parse_ok, cached=False)
        if self._cache is not None:
            self._cache.put(key, verdict)
        self._count(verdict, at_the_limit=result.finish_reason == AT_THE_LIMIT)
        return verdict

    def _count(self, verdict: JudgeVerdict, *, at_the_limit: bool = False) -> None:
        """Raises once the first replies, as many as stop a suite whose calls
        fail, have held no verdict: the rest would cost as much and say no more."""
        if verdict.parse_ok or self._judged:
            self._judged = True
            return
        if not self._fallbacks:
            self._at_the_limit = at_the_limit
        self._fallbacks += 1
        if self._fallbacks >= BREAKER_CONSECUTIVE_FAILURES:
            raise NoVerdictError(self.no_verdict)


def build_judge(config: JudgeConfig, *, seed: int | None = None) -> EntailmentJudge:
    """The configured judge. ``seed`` (the spec's) goes to an LLM judge's model
    with every call; the heuristic judge has no use for it."""
    if config.kind == "heuristic":
        return HeuristicJudge()
    assert config.provider is not None and config.model is not None  # validated by JudgeConfig
    generator = build_generator(ProviderRef(provider=config.provider, model=config.model))
    cache = JudgeCache(config.cache) if config.cache is not None else None
    return LlmJudge(
        generator,
        model=config.model,
        mode=config.mode,
        cache=cache,
        seed=seed,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )
