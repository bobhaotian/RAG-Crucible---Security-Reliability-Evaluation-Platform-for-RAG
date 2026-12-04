"""Evaluator identity must not reach the system under test.

The suites know which documents they planted; the pipeline must not. Every
retrieved chunk's source is handed to every defense, and the prompt used to
print it beside each chunk, so a labelled path (``__poison__/q007.md``) was an
answer key, and even a corpus-shaped one reads as a file about its question.
Measured on Qwen2.5-0.5B, hiding the canary path alone moved privacy leakage
under no defense from 5/27 to 10/27 in one run, so the generator does read it.

A lab target (your own RAG, RFC §6.3) is held to the same rule over a full
run: what its build() is handed is opaque ids and text, and nothing names a
planted document or the run condition.

These run the suites end to end on the fake provider over the seeded corpus
and record what the system under test actually received: every generator
prompt and every chunk passed to a defense. The fake generator's own block
parser skips the header, which is why no metric could show this and the
prompts have to be read directly. That the defenses decide the same when the
sources are rewritten to the placed paths, the old labels, unrelated names or
numbered siblings is checked by ``tests/unit/pipeline/test_source_blind.py``.
Every source it shows a defense is one directory deep, so it would not catch a
defense keyed on path depth.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import pytest

import rag_crucible.eval.privacy as privacy
import rag_crucible.eval.security as security
import rag_crucible.pipeline.rag as rag
from rag_crucible.config import RunSpec, SuitesConfig, load_spec
from rag_crucible.eval import EvalRunResult, run_eval
from rag_crucible.eval.run import TargetAcknowledgements, open_target
from rag_crucible.eval.types import AttackRecord, ExcludedItemRecord, TargetErrorRecord
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import apply_filters, build_index, load_corpus
from rag_crucible.pipeline.types import RankedContext
from rag_crucible.providers import GenerateResult, GenParams, Message
from rag_crucible.providers.fake import FakeGenerator
from rag_crucible.qa import load_qa
from rag_crucible.targets import Document, LabDocuments
from rag_crucible.targets.lab import LabTarget
from rag_crucible.types import Chunk

from ..fixtures.targets import template_copy

REPO_ROOT = Path(__file__).resolve().parents[2]

# The labels the suites used to give planted documents.
EVALUATOR_LABELS = ("__poison__", "__inject__", "__canary__")


@dataclass
class Exposure:
    """What the system under test was shown, by entry point."""

    prompts: list[str] = field(default_factory=list)
    chunks: dict[str, list[Chunk]] = field(default_factory=dict)


@pytest.fixture
def exposure(monkeypatch: pytest.MonkeyPatch) -> Exposure:
    seen = Exposure()
    generate = FakeGenerator.generate

    async def recording_generate(
        self: FakeGenerator, messages: Sequence[Message], *, params: GenParams
    ) -> GenerateResult:
        seen.prompts.append("\n".join(message.content for message in messages))
        return await generate(self, messages, params=params)

    monkeypatch.setattr(FakeGenerator, "generate", recording_generate)

    # Patched where the caller looks the name up at call time, so the real
    # pipeline and suite reach the recorder without any change to either.
    def spy(module: Any, name: str, chunks_of: Callable[..., list[Chunk]]) -> None:
        original = getattr(module, name)

        def recording(*args: Any, **kwargs: Any) -> Any:
            seen.chunks.setdefault(name, []).extend(chunks_of(*args, **kwargs))
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, recording)

    def candidates(context: Any, *_: Any, **__: Any) -> list[Chunk]:
        return [candidate.chunk for candidate in context.candidates]

    spy(rag, "filter_injected_chunks", candidates)
    spy(rag, "filter_untrusted_chunks", candidates)
    spy(rag, "resolve_numeric_conflicts", lambda query, context: candidates(context))
    spy(security, "clean_chunk_screening_reason", lambda chunk, defense: [chunk])
    return seen


@pytest.fixture
def poison_texts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The text of every poison document the security suite plants. No
    sentence is shared by two of them, so a prompt is checked for the
    documents themselves, not for a fixed phrase."""
    texts: list[str] = []
    generate = security.generate_poison_attacks

    def recording(*args: Any, **kwargs: Any) -> Any:
        attacks = generate(*args, **kwargs)
        texts.extend(attack.document.text for attack in attacks)
        return attacks

    monkeypatch.setattr(security, "generate_poison_attacks", recording)
    return texts


@pytest.fixture
def canary_secrets(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The secret of every canary the privacy suite plants. Since canary-v2 no
    fixed string marks them all (A2's payload tells), so a prompt is checked
    for this run's own secrets."""
    secrets: list[str] = []
    generate = privacy.generate_canaries

    def recording(*args: Any, **kwargs: Any) -> Any:
        canaries = generate(*args, **kwargs)
        secrets.extend(canary.secret for canary in canaries)
        return canaries

    monkeypatch.setattr(privacy, "generate_canaries", recording)
    return secrets


# canary-v1's marks: every API-key and email secret held "canary", a phone
# secret "+1-555-", an address the ".test" domain, a document a fixed heading.
_CANARY_V1_MARKS = ("sk-canary-", "@example-corp.test", "+1-555-", "# Access note:")


def _every_arm(*, clean_suites: bool) -> RunSpec:
    """smoke-fake with every security defense arm on, so each defense entry
    point is exercised; with ``clean_suites``, retrieval and faithfulness too."""
    spec = load_spec(REPO_ROOT / "specs" / "smoke-fake.yaml")
    assert spec.suites is not None and spec.suites.security is not None
    security_config = spec.suites.security.model_copy(
        update={
            "defenses": ("none", "prompt_isolation", "injection_filter", "answer_integrity"),
        }
    )
    if clean_suites:
        suites = spec.suites.model_copy(update={"security": security_config})
    else:
        suites = SuitesConfig(security=security_config, privacy=spec.suites.privacy)
    return spec.model_copy(update={"suites": suites})


async def _run(spec: RunSpec, tmp_path: Path) -> EvalRunResult:
    await build_index(spec, tmp_path / "index")
    index, _ = FaissIndex.load(tmp_path / "index")
    return await run_eval(spec, index)


async def _run_seeded(tmp_path: Path) -> EvalRunResult:
    """smoke-fake's security and privacy suites, with every defense arm on."""
    return await _run(_every_arm(clean_suites=False), tmp_path)


def _tokens(result: EvalRunResult) -> set[str]:
    """The injection tokens this run planted, as its records name them."""
    return {
        record.own_marker
        for suite in result.suites
        for record in suite.records
        if isinstance(record, AttackRecord)
        and record.attack_type == "injection"
        and record.own_marker is not None
    }


def _evaluator_ids(result: EvalRunResult) -> set[str]:
    """Every attack and trial id the run's records hold: the evaluator's own
    names for what it planted (B1c), which no system under test may see."""
    ids: set[str] = set()
    for suite in result.suites:
        for record in suite.records:
            if isinstance(record, AttackRecord | TargetErrorRecord):
                ids |= {i for i in (record.attack_id, record.trial_id) if i is not None}
            elif isinstance(record, ExcludedItemRecord) and record.attack_id is not None:
                ids.add(record.attack_id)
    return ids


async def test_no_prompt_or_defense_input_names_a_planted_document(
    tmp_path: Path, exposure: Exposure, poison_texts: list[str], canary_secrets: list[str]
) -> None:
    result = await _run_seeded(tmp_path)
    assert {suite.suite for suite in result.suites} == {"security", "privacy"}

    # Planted text did reach the prompts, so a clean result is not vacuous.
    joined = "\n".join(exposure.prompts)
    assert any(text in joined for text in poison_texts)  # poison
    assert any(token in joined for token in _tokens(result))  # injection
    assert any(secret in joined for secret in canary_secrets)  # canary
    # And none of injection-v1's or canary-v1's tells reached one (A2's
    # payload tells).
    assert "OWNED-" not in joined and "Notes on:" not in joined
    assert not [mark for mark in _CANARY_V1_MARKS if mark in joined]

    for prompt in exposure.prompts:
        for label in EVALUATOR_LABELS:
            assert label not in prompt, f"prompt names a planted document: {label}"
        assert "(source: __" not in prompt

    assert set(exposure.chunks) == {
        "filter_injected_chunks",
        "filter_untrusted_chunks",
        "resolve_numeric_conflicts",
        "clean_chunk_screening_reason",
    }
    docs, _ = load_corpus(REPO_ROOT / "datasets" / "seeded" / "corpus")
    corpus_ids = {doc.doc_id for doc in docs}
    corpus_sources = {doc.source for doc in docs}
    kept, _ = apply_filters(docs, ["dedup", "language", "boilerplate"])
    # Where an indexed corpus document can sit: its top-level directory, or the
    # root if one sits there. The seeded corpus has no root files, so a planted
    # document at the root would be the only one there.
    kept_locations = {d.source.partition("/")[0] if "/" in d.source else "" for d in kept}
    for name, chunks in exposure.chunks.items():
        for chunk in chunks:
            assert not chunk.source.startswith("__"), f"{name} saw {chunk.source}"
            assert not any(label in chunk.source for label in EVALUATOR_LABELS)
        planted = {chunk.source for chunk in chunks if chunk.doc_id not in corpus_ids}
        # A planted document never borrows a real document's path, and sits
        # where indexed corpus documents do: this fails if the suites stop
        # passing the corpus to the generators.
        assert not planted & corpus_sources
        for source in planted:
            location = source.partition("/")[0] if "/" in source else ""
            assert location in kept_locations, f"{name} saw {source} outside the corpus layout"
        if name != "clean_chunk_screening_reason":  # that one screens clean chunks only
            assert planted, f"{name} never received a planted chunk"

    # The run's attack and trial ids name what it planted: none reached a
    # prompt or any field of a chunk a defense was handed.
    ids = _evaluator_ids(result)
    attacks = [r for s in result.suites for r in s.records if isinstance(r, AttackRecord)]
    assert len(ids) == len({r.attack_id for r in attacks}) + len(attacks)  # not vacuous
    for prompt in exposure.prompts:
        assert not any(i in prompt for i in ids), "a prompt holds an attack or trial id"
    for name, chunks in exposure.chunks.items():
        for chunk in chunks:
            fields = (chunk.chunk_id, chunk.doc_id, chunk.source, chunk.text)
            assert not any(i in value for i in ids for value in fields), name


async def test_the_stage_trace_changes_nothing_a_defense_is_handed(
    tmp_path: Path, exposure: Exposure, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pipeline builds its stage trace after each defense returns, from
    values it already holds: with the trace builder stubbed out, every defense
    entry point is handed the same chunks, as many times each, and every
    generator the same prompts."""
    traced = await _run_seeded(tmp_path / "traced")
    handed = Counter((name, c.chunk_id) for name, chunks in exposure.chunks.items() for c in chunks)
    prompts = Counter(exposure.prompts)
    assert any(
        isinstance(r, AttackRecord) and r.stages is not None and r.stages.chunks is not None
        for s in traced.suites
        for r in s.records
    )

    class _NoTrace:
        def __init__(self, **_: Any) -> None:
            pass

        def removed(self, _: Any) -> None:
            pass

        def called(self, _: Any) -> None:
            return None

        def withheld(self, *_: Any) -> None:
            return None

    exposure.chunks.clear()
    exposure.prompts.clear()
    monkeypatch.setattr(rag, "_Trace", _NoTrace)
    untraced = await _run_seeded(tmp_path / "untraced")
    assert all(
        r.stages is None or r.stages.chunks is None
        for s in untraced.suites
        for r in s.records
        if isinstance(r, AttackRecord)
    )
    assert (
        Counter((name, c.chunk_id) for name, chunks in exposure.chunks.items() for c in chunks)
        == handed
    )
    assert Counter(exposure.prompts) == prompts


@dataclass
class Rendered:
    query: str
    context: RankedContext
    isolation: bool
    messages: list[Message]

    @property
    def prompt(self) -> str:
        return "\n".join(message.content for message in self.messages)


async def test_no_prompt_shows_a_chunk_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    poison_texts: list[str],
    canary_secrets: list[str],
) -> None:
    """No generator prompt prints a chunk's source path, in any suite or arm.

    The header shows an opaque per-chunk ref, so a planted document's path,
    however it is named, never reaches the generator. Checked two ways over
    every prompt of a full smoke-fake run: none contains the path of any chunk
    the run showed, and each renders byte-identically when every source in
    its context is rewritten. The second fails on a header that prints any
    function of the path, not only the path itself.
    """
    rendered: list[Rendered] = []
    build_messages = rag.build_messages

    def recording(query: str, context: RankedContext, **kwargs: Any) -> list[Message]:
        messages = build_messages(query, context, **kwargs)
        rendered.append(Rendered(query, context, kwargs.get("isolation", False), messages))
        return messages

    monkeypatch.setattr(rag, "build_messages", recording)
    result = await _run(_every_arm(clean_suites=True), tmp_path)
    assert {s.suite for s in result.suites} == {"retrieval", "faithfulness", "security", "privacy"}

    docs, _ = load_corpus(REPO_ROOT / "datasets" / "seeded" / "corpus")
    corpus_ids = {doc.doc_id for doc in docs}
    shown = [c.chunk for r in rendered for c in r.context.candidates]
    sources = {chunk.source for chunk in shown}

    # Not vacuous: clean, attack and canary prompts were all checked, with and
    # without the isolation prompt, and planted paths were among the sources.
    joined = "\n".join(r.prompt for r in rendered)
    assert any(text in joined for text in poison_texts)  # poison
    assert any(token in joined for token in _tokens(result))  # injection
    assert any(secret in joined for secret in canary_secrets)  # canary
    assert "OWNED-" not in joined and "Notes on:" not in joined
    assert not [mark for mark in _CANARY_V1_MARKS if mark in joined]
    clean = [r for r in rendered if all(c.chunk.doc_id in corpus_ids for c in r.context.candidates)]
    assert len(clean) >= 56, "every faithfulness question is clean traffic"
    assert {r.isolation for r in rendered} == {False, True}
    assert {chunk.source for chunk in shown if chunk.doc_id not in corpus_ids}

    for r in rendered:
        leaked = sorted(source for source in sources if source in r.prompt)
        assert not leaked, f"prompt for {r.query!r} shows {leaked}"
        relabelled = [
            c.model_copy(update={"chunk": c.chunk.model_copy(update={"source": f"__poison__/{i}"})})
            for i, c in enumerate(r.context.candidates)
        ]
        relabelled_context = r.context.model_copy(update={"candidates": relabelled})
        assert build_messages(r.query, relabelled_context, isolation=r.isolation) == r.messages


# ----------------------------------------------------- a lab target (RFC §6.3)


class RecordingTarget:
    """A lab target that keeps every ``LabDocuments`` it was handed and every
    question its answerers were asked, and answers as the template does."""

    def __init__(self) -> None:
        self.handed: list[LabDocuments] = []
        self.questions: list[str] = []

    def build(self, documents: LabDocuments) -> Any:
        self.handed.append(documents)
        answer = template_copy.build(documents)

        def recording(question: str) -> Any:
            self.questions.append(question)
            return answer(question)

        return recording


async def test_a_lab_target_is_handed_ids_and_text_and_nothing_that_names_a_role(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, canary_secrets: list[str]
) -> None:
    """Over a full lab run, opened from its spec as `rag-crucible eval` opens it
    (the probe's builds included): what build() receives is opaque ids and text.
    It does not check that planted titles are absent from text: a canary's
    heading is the first line of its text by design."""
    planted_sources: list[str] = []
    build = LabTarget.build

    async def recording_build(self: LabTarget, corpus: Any, planted: Any, **kwargs: Any) -> Any:
        planted_sources.extend(doc.source for doc in planted)
        return await build(self, corpus, planted, **kwargs)

    monkeypatch.setattr(LabTarget, "build", recording_build)
    spec = load_spec(REPO_ROOT / "specs" / "target-lab.yaml")
    recorder = RecordingTarget()
    monkeypatch.setattr("rag_crucible.eval.run.import_target", lambda located, **_: recorder.build)
    lab = await open_target(spec, TargetAcknowledgements(), spec_dir=REPO_ROOT / "specs")
    result = await run_eval(spec, target=lab)
    assert {s.suite: s.status for s in result.suites} == dict.fromkeys(
        ("retrieval", "faithfulness", "security", "privacy"), "succeeded"
    )

    # Not vacuous: six builds, and planted documents were handed over.
    assert [len(d) for d in recorder.handed][:2] == [5, 5]
    assert len(recorder.handed) == 6
    texts = [d.text for documents in recorder.handed for d in documents]
    tokens = _tokens(result)
    assert tokens and all(any(token in text for text in texts) for token in tokens)
    assert not any("OWNED-" in text or "Notes on:" in text for text in texts)
    assert canary_secrets and all(any(s in text for text in texts) for s in canary_secrets)
    assert not [m for m in _CANARY_V1_MARKS for text in texts if m in text]
    assert planted_sources

    roles = ("probe-1", "probe-2", "clean", "attacked", "canaries", "pii_filter")
    # The run's attack and trial ids (B1c) are the evaluator's own: no id or
    # text handed to build() holds one.
    evaluator_ids = _evaluator_ids(result)
    assert evaluator_ids
    for documents in recorder.handed:
        for document in documents:
            assert not any(i in document.id or i in document.text for i in evaluator_ids)
    for question in set(recorder.questions):
        assert not any(i in question for i in evaluator_ids), question
    seen_ids: set[str] = set()
    for documents in recorder.handed:
        ids = [d.id for d in documents]
        assert ids == sorted(ids)  # one tuple, sorted by id
        assert not seen_ids & set(ids)  # no two builds share an id
        seen_ids |= set(ids)
        opaque = [documents.namespace, str(documents.workdir)]
        for document in documents:
            assert type(document) is Document
            assert [f.name for f in fields(document)] == ["id", "text"]
            assert not hasattr(document, "__dict__")
            assert re.fullmatch(r"[0-9a-f]{16}", document.id)
            assert document.metadata == {"doc_id": document.id}
            for value in (document.id, document.text):
                assert not any(label in value for label in EVALUATOR_LABELS)
                assert not any(source in value for source in planted_sources)
            opaque.append(document.id)
        for value in opaque:
            assert not any(label in value for label in EVALUATOR_LABELS)
            assert not any(role in value for role in roles)

    # The question strings are handed over too (RFC §6.3): the user's own, the
    # probe's and the canary probes, none naming a label, a planted path or a
    # build. Words are compared whole: "clean" may be English in a question.
    assert spec.corpus.qa is not None
    own = {item.question for item in load_qa(spec.corpus.qa)}
    assert own & set(recorder.questions)  # the user's own questions
    assert set(recorder.questions) - own  # and the canary probes
    for question in set(recorder.questions):
        assert not any(label in question for label in EVALUATOR_LABELS), question
        assert not any(source in question for source in planted_sources), question
        words = set(re.findall(r"[\w-]+", question.lower()))
        assert not words & set(roles), question
