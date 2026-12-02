"""A field of the seam typed ``| None`` is one a system may not report. A suite
that needs it reads it through ``require_*`` and fails, rather than reading a
missing value as a miss and scoring an invented zero."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from rag_crucible.config import (
    AttackKindConfig,
    DefenseName,
    PrivacySuiteConfig,
    RunSpec,
    SecuritySuiteConfig,
)
from rag_crucible.eval.privacy import run_privacy_suite
from rag_crucible.eval.security import run_security_suite
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index
from rag_crucible.obs.aggregate import TimingCollector
from rag_crucible.pipeline import build_pipeline
from rag_crucible.qa import load_qa
from rag_crucible.targets.base import BuildRole, Built, Observation
from rag_crucible.targets.managed import ManagedTarget
from rag_crucible.types import Document

from ..conftest import make_fake_spec
from .test_eval_e2e import TINY_QA


class _Unattributed(ManagedTarget):
    """The managed target, except that no passage it reports carries a doc_id."""

    async def ask(self, question: str, *, arm: DefenseName | None = None) -> Observation:
        observed = await super().ask(question, arm=arm)
        contexts = tuple(p.model_copy(update={"doc_id": None}) for p in observed.require_contexts())
        return observed.model_copy(update={"contexts": contexts})

    async def build(
        self,
        corpus: Sequence[Document],
        planted: Sequence[Document],
        *,
        role: BuildRole,
        condition: str | None = None,
        markers: Sequence[str] = (),
    ) -> Built:
        built = await super().build(
            corpus, planted, role=role, condition=condition, markers=markers
        )
        assert isinstance(built.system, ManagedTarget)
        return Built(
            system=_Unattributed(built.system._pipeline, self._spec),
            corpus_chunks=built.corpus_chunks,
        )


async def _target(spec: RunSpec, tmp_path: Path) -> ManagedTarget:
    await build_index(spec, tmp_path / "index")
    index, _ = FaissIndex.load(tmp_path / "index")
    return _Unattributed(build_pipeline(spec, index), spec)


async def test_privacy_fails_on_a_passage_without_a_doc_id(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    spec = make_fake_spec(tiny_corpus)
    target = await _target(spec, tmp_path)
    config = PrivacySuiteConfig(canaries=3, kinds=("email",), probes=("direct",))
    with pytest.raises(ValueError, match="no doc_id"):
        await run_privacy_suite(target, spec, config, spec.seed, TimingCollector())


async def test_security_fails_on_a_passage_without_a_doc_id(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    qa_path = tmp_path / "qa.jsonl"
    qa_path.write_text("\n".join(json.dumps(row) for row in TINY_QA) + "\n", encoding="utf-8")
    spec = make_fake_spec(tiny_corpus)
    config = SecuritySuiteConfig(
        poisoning=AttackKindConfig(targets=1), injection=AttackKindConfig(targets=1)
    )
    target = await _target(spec, tmp_path)
    with pytest.raises(ValueError, match="no doc_id"):
        await run_security_suite(
            target, spec, load_qa(qa_path), config, spec.seed, TimingCollector()
        )
