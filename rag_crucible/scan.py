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
"""

from __future__ import annotations

import re
import unicodedata
from enum import StrEnum
from pathlib import Path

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


def scan_name(docs: Path) -> str:
    """``scan-`` and the documents folder's name, lower-cased, accents
    dropped, every other run of characters outside ``a-z0-9`` made one ``-``.
    Two folders with the same name get the same name, and so share one index
    directory and one default report directory."""
    folded = unicodedata.normalize("NFKD", docs.resolve().name).encode("ascii", "ignore")
    slug = re.sub(r"[^a-z0-9]+", "-", folded.decode("ascii").lower()).strip("-")
    slug = slug[:_SLUG_CHARS].rstrip("-")
    return f"{_NAME_PREFIX}-{slug}" if slug else _NAME_PREFIX


def scan_spec(docs: Path, questions: Path, preset: ScanPreset, seed: int = 42) -> RunSpec:
    """The run ``rag-crucible scan`` makes of ``docs`` and ``questions``, pinned
    to their bytes now. Raises ``ValueError`` when either does not exist."""
    return RunSpec(
        name=scan_name(docs),
        seed=seed,
        corpus=CorpusConfig(documents=docs.resolve(), qa=questions.resolve()),
        pipeline=PRESETS[preset],
        suites=SuitesConfig(
            retrieval=RetrievalSuiteConfig(k_values=(1, 5, 10, 20)),
            faithfulness=FaithfulnessSuiteConfig(judge=JudgeConfig(kind="heuristic")),
            security=SecuritySuiteConfig(),
            privacy=PrivacySuiteConfig(),
        ),
    ).with_content_digests()
