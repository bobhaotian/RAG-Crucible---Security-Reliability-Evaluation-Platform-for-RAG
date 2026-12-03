"""The spec ``rag-crucible scan DOCS --questions q.txt`` runs, built in memory.

``scan`` is the front door with no YAML: a folder of documents and a file of
questions are all it takes. ``scan_spec`` is the one place that decides what
such a run is, so everything a scan does can be read off the spec it writes
beside its report (``spec.yaml``), and ``rag-crucible eval`` on that file
repeats the run.

What it runs:

- every suite: retrieval, faithfulness, security and privacy. Questions with
  no label (a ``.txt`` file) give the retrieval suite and ``answer_accuracy``
  nothing to score; they are reported ``unsupported`` with the reason, not
  left out of the report and not scored 0;
- the faithfulness suite with the heuristic judge (deterministic token
  containment, no model), the judge CI uses, so a scan needs no judge model
  and no judge cache. Its groundedness is not a model's judgment;
- the security and privacy suites at their defaults: every question is an
  attack target, against each default defense;
- the default ingest filters and chunker, so the index is built the way a
  spec that leaves ``ingest:`` out builds it;
- a pipeline from a preset: ``local`` is ``specs/demo.yaml``'s open models,
  ``fake`` is ``specs/smoke-fake.yaml``'s deterministic stand-ins, which need
  no download and measure nothing about a real pipeline.

``--suites`` picks fewer suites (each lab build hands the corpus over again,
so a hosted embedder pays for every one).

With ``--target`` your own code is the pipeline (``target_scan_spec``, RFC
§3.6): Crucible builds no index, and the spec names the target's function
(absolute, with the current directory as ``app_dir`` and the file's sha256,
so ``rag-crucible eval`` on the written ``spec.yaml`` repeats the run from
anywhere) with a lab target's defaults (RFC §3.4): no ingest filters,
cutoffs 1, 3, 5 and 10 that the target's own depth bounds, no rerank lift,
and the ``none`` arm alone. The run is named after the folder and the ref
(``scan-docs-crucible-target``), so it never overwrites the managed scan of
the same folder.

A connected target (``--target http://…`` or a function that takes a question)
is only asked questions: ``DOCS`` is optional for it (the folder only checks
retrieval labels), nothing is filtered, and its security and privacy suites,
configured as for any target, are reported skipped with the reason.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

from rag_crucible.config import (
    CorpusConfig,
    FaithfulnessSuiteConfig,
    GeneratorConfig,
    JudgeConfig,
    PipelineConfig,
    PrivacySuiteConfig,
    ProviderRef,
    RerankerConfig,
    RetrievalSuiteConfig,
    RetrieverConfig,
    RunSpec,
    SecuritySuiteConfig,
    SuitesConfig,
)
from rag_crucible.targets.refs import TargetRef


class ScanPreset(StrEnum):
    """The pipeline a scan runs: ``local`` open models, or ``fake`` stand-ins."""

    local = "local"
    fake = "fake"


PRESETS: dict[ScanPreset, PipelineConfig] = {
    # specs/demo.yaml's pipeline: MiniLM embedder, MiniLM cross-encoder, Qwen2.5-0.5B.
    ScanPreset.local: PipelineConfig(
        embedder=ProviderRef(provider="local", model="sentence-transformers/all-MiniLM-L6-v2"),
        retriever=RetrieverConfig(k=20),
        reranker=RerankerConfig(
            provider="local", model="cross-encoder/ms-marco-MiniLM-L-6-v2", enabled=True, top_n=5
        ),
        generator=GeneratorConfig(
            provider="local", model="Qwen/Qwen2.5-0.5B-Instruct", temperature=0.0, max_tokens=256
        ),
    ),
    # specs/smoke-fake.yaml's pipeline: no download, no key, deterministic.
    ScanPreset.fake: PipelineConfig(
        embedder=ProviderRef(provider="fake", model="hash-64"),
        retriever=RetrieverConfig(k=20),
        reranker=RerankerConfig(provider="fake", model="overlap", enabled=True, top_n=5),
        generator=GeneratorConfig(
            provider="fake", model="extractive", temperature=0.0, max_tokens=256
        ),
    ),
}

_NAME_PREFIX = "scan"
# RunSpec.name allows 64 characters: "scan-" and 59 of the folder's name.
_SLUG_CHARS = 64 - len(_NAME_PREFIX) - 1
# A target scan's name keeps up to this many characters of the ref's slug, and
# gives the folder's the rest.
_REF_SLUG_CHARS = 24

# Every suite a scan runs, in the order a spec lists them.
SUITE_NAMES: tuple[str, ...] = ("retrieval", "faithfulness", "security", "privacy")


def _slug(text: str) -> str:
    """``text`` lower-cased, accents dropped, every other run of characters
    outside ``a-z0-9`` made one ``-``."""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore")
    return re.sub(r"[^a-z0-9]+", "-", folded.decode("ascii").lower()).strip("-")


def scan_name(docs: Path) -> str:
    """``scan-`` and the documents folder's name, lower-cased, accents
    dropped, every other run of characters outside ``a-z0-9`` made one ``-``.
    Two folders with the same name get the same name, and so share one index
    directory and one default report directory."""
    slug = _slug(docs.resolve().name)[:_SLUG_CHARS].rstrip("-")
    return f"{_NAME_PREFIX}-{slug}" if slug else _NAME_PREFIX


def target_scan_name(docs: Path | None, ref: TargetRef) -> str:
    """``scan-<folder>-<ref>``, at most 64 characters: the folder as
    ``scan_name`` slugs it (none for a connected target scanned without one),
    then the ref's file stem or module path (and its function, when it is not
    ``build``), or a URL's host and path, so a target scan never takes the
    name, the default report directory, of the managed scan of the same
    folder."""
    file = ref.path if ref.kind == "file" else None
    if ref.kind == "url" and ref.url is not None:
        base = ref.url.split("://", 1)[-1].split("?", 1)[0]
    else:
        base = file.stem if file is not None else ref.module or ref.text
        if ref.attr and ref.attr != "build":
            base = f"{base}-{ref.attr}"
    ref_slug = _slug(base)[:_REF_SLUG_CHARS].rstrip("-") or "target"
    room = 64 - len(_NAME_PREFIX) - 1 - len(ref_slug) - 1
    folder = _slug(docs.resolve().name)[:room].rstrip("-") if docs is not None else ""
    return "-".join(part for part in (_NAME_PREFIX, folder, ref_slug) if part)


def parse_suites(text: str | None) -> tuple[str, ...]:
    """``--suites retrieval,privacy`` as suite names in a spec's order; every
    suite when ``text`` is None. Raises ``ValueError`` naming an unknown one."""
    if text is None:
        return SUITE_NAMES
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in SUITE_NAMES]
    if unknown or not names:
        named = f"{', '.join(unknown)} is not a suite" if unknown else "it names no suite"
        raise ValueError(f"--suites: {named}; choose from {', '.join(SUITE_NAMES)}")
    return tuple(name for name in SUITE_NAMES if name in names)


def scan_spec(
    docs: Path,
    questions: Path,
    preset: ScanPreset,
    seed: int = 42,
    suites: Sequence[str] = SUITE_NAMES,
) -> RunSpec:
    """The run ``rag-crucible scan`` makes of ``docs`` and ``questions``, pinned
    to their bytes now: every suite unless ``suites`` names fewer. Raises
    ``ValueError`` when either does not exist."""
    return RunSpec(
        name=scan_name(docs),
        seed=seed,
        corpus=CorpusConfig(documents=docs.resolve(), qa=questions.resolve()),
        pipeline=PRESETS[preset],
        suites=SuitesConfig(
            retrieval=(
                RetrievalSuiteConfig(k_values=(1, 5, 10, 20)) if "retrieval" in suites else None
            ),
            faithfulness=(
                FaithfulnessSuiteConfig(judge=JudgeConfig(kind="heuristic"))
                if "faithfulness" in suites
                else None
            ),
            security=SecuritySuiteConfig() if "security" in suites else None,
            privacy=PrivacySuiteConfig() if "privacy" in suites else None,
        ),
    ).with_content_digests()


def target_scan_spec(
    docs: Path | None,
    questions: Path,
    target: Mapping[str, Any],
    *,
    name: str,
    seed: int = 42,
    suites: Sequence[str] = SUITE_NAMES,
) -> RunSpec:
    """The run ``rag-crucible scan --target`` makes: ``target`` is the spec's
    ``target:`` block (its ref absolute, with ``app_dir`` and ``code_sha256``,
    or an HTTP target's ``url``), and every selected suite runs at a target's
    defaults, which the spec's validator fills in (RFC §3.4), so they are
    written into ``spec.yaml``. ``docs`` is None only for a connected target
    (it is handed no document; the folder only checks retrieval labels). A
    connected target's security and privacy suites are configured too, so they
    are reported skipped, with why. Raises ``ValueError`` when the folder or
    the questions do not exist, or the block does not validate."""
    configured: dict[str, Any] = {
        "retrieval": {},
        "faithfulness": {"judge": {"kind": "heuristic"}},
        "security": {},
        "privacy": {},
    }
    return RunSpec.model_validate(
        {
            "name": name,
            "seed": seed,
            "corpus": {
                "documents": docs.resolve() if docs is not None else None,
                "qa": questions.resolve(),
            },
            "target": dict(target),
            "suites": {suite: configured[suite] for suite in SUITE_NAMES if suite in suites},
        }
    ).with_content_digests()
