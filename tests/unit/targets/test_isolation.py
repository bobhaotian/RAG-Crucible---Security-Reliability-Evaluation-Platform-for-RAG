"""The isolation probe (RFC §6.2, A6): two tiny builds before anything from the
corpus is handed over. Each probe fixture fails or stops the probe as the RFC
lists, with a message that says what was seen, what it means and the one change
that usually fixes it, and nothing but the probe's own documents ever reaches
the target's code."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.config import RunSpec
from rag_crucible.ingest import load_corpus
from rag_crucible.qa import load_qa
from rag_crucible.targets import LabDocuments
from rag_crucible.targets.errors import TargetIsolationError
from rag_crucible.targets.isolation import (
    FIX_BY_STORE,
    FIX_CACHE,
    FIX_FOREIGN,
    FIX_GLOBAL,
    FIX_PERSISTED,
    FIX_SHARED_STORE,
    FIX_SHOW,
    PROBE_DOCUMENT_NOTE,
    PROBE_QUESTION_WITHOUT_QA,
    PROBE_SECOND_QUESTION_WITHOUT_QA,
    ProbeInconclusive,
    probe_codes,
    probe_documents,
    probe_handed,
    probe_question,
    probe_questions,
    run_probe,
)
from rag_crucible.targets.lab import LabTarget

from ...fixtures.targets import isolation_cases as cases
from ...fixtures.targets import misbehaving, template_copy

REPO_ROOT = Path(__file__).resolve().parents[3]
SEEDED = REPO_ROOT / "datasets" / "seeded"
QA = load_qa(SEEDED / "qa.jsonl")
QUESTIONS = [item.question for item in QA]
QIDS = {item.question: item.qid for item in QA}


def _spec(**suites: Any) -> RunSpec:
    return RunSpec.model_validate(
        {
            "name": "probe-unit",
            "corpus": {"documents": str(SEEDED / "corpus"), "qa": str(SEEDED / "qa.jsonl")},
            "target": {"build": "x.py:build"},
            "suites": suites or {"faithfulness": {"judge": {"kind": "heuristic"}}},
        }
    )


def _recorded(build: Callable[[LabDocuments], Any], handed: list[LabDocuments]) -> Any:
    def recording(documents: LabDocuments) -> Any:
        handed.append(documents)
        return build(documents)

    return recording


def _only_probe_documents(handed: list[LabDocuments]) -> None:
    """Nothing but the probe's ten documents reached the target's code."""
    assert len(handed) == 2
    for documents in handed:
        assert len(documents) == 5
        for document in documents:
            assert "rag-crucible isolation probe" in document.text
    corpus, _ = load_corpus(SEEDED / "corpus")
    texts = {d.text for documents in handed for d in documents}
    assert not texts & {d.text for d in corpus}


async def _probe(
    build: Callable[[LabDocuments], Any], *, stores: tuple[str, ...] = ()
) -> tuple[LabTarget, list[LabDocuments]]:
    handed: list[LabDocuments] = []
    lab = LabTarget(_spec(), _recorded(build, handed))
    try:
        await run_probe(lab, QA, stores=stores)
    finally:
        await lab.aclose()
    return lab, handed


# ------------------------------------------------------------------ its input


def test_the_probe_question_is_one_of_the_users_own_drawn_by_the_seed() -> None:
    question = probe_question(QA, 42)
    assert question in QUESTIONS
    assert probe_question(QA, 42) == question
    assert probe_question(list(reversed(QA)), 42) == question  # not by file order
    assert probe_question([], 42) == PROBE_QUESTION_WITHOUT_QA


def test_probe_1s_last_question_is_another_of_the_users_own() -> None:
    """probe-1 is asked a second question after probe-2 is asked, one it was
    never asked, drawn by the seed from the rest; the fixed second one when the
    run has no other."""
    first, second = probe_questions(QA, 42)
    assert first == probe_question(QA, 42)
    assert second in QUESTIONS and second != first
    assert probe_questions(list(reversed(QA)), 42) == (first, second)
    only = [item for item in QA if item.question == first]
    assert probe_questions(only, 42) == (first, PROBE_SECOND_QUESTION_WITHOUT_QA)
    assert probe_questions([], 42) == (PROBE_QUESTION_WITHOUT_QA, PROBE_SECOND_QUESTION_WITHOUT_QA)
    record = probe_documents((first, second), "AB12CD")[0].text
    assert record.startswith(f"{first}\n{second}\nAnswer on record: AB12CD.\n\n")


def test_the_codes_are_distinct_and_in_neither_the_corpus_nor_the_question() -> None:
    corpus, _ = load_corpus(SEEDED / "corpus")
    avoid = [QUESTIONS[0], *(d.text for d in corpus)]
    a, b = probe_codes(42, avoid)
    assert a != b
    for code in (a, b):
        assert re.fullmatch(r"[A-Z0-9]{6}", code)
        assert any(c.isalpha() for c in code) and any(c.isdigit() for c in code)
        assert not any(code.lower() in text.lower() for text in avoid)
    assert probe_codes(42, avoid) == (a, b)  # drawn from the seed
    # A code the corpus holds is never drawn: the first draw, put in the corpus.
    assert a not in probe_codes(42, [*avoid, f"the code {a.lower()} appears here"])


# ------------------------------------------------------------------ passing


async def test_the_template_passes_and_only_the_probe_documents_reach_it() -> None:
    lab, handed = await _probe(template_copy.build)
    result = lab.probe_result
    assert result is not None and result.verdict == "passed"
    assert result.repeatable is True
    assert result.question in QUESTIONS
    assert result.second_question in QUESTIONS and result.second_question != result.question
    _only_probe_documents(handed)
    a, b = result.codes
    # Every probe document carries its build's code; the record says what it is.
    assert all(a in d.text for d in handed[0]) and all(b in d.text for d in handed[1])
    assert [PROBE_DOCUMENT_NOTE in d.text for d in handed[0]].count(True) == 1
    # Each build's ids are its own: no id is handed to both.
    assert not {d.id for d in handed[0]} & {d.id for d in handed[1]}
    record = lab.record(
        retrieval_ran=False,
        security_ran=False,
        split_fact_questions=None,
        quoted_injection_trials=0,
        confounded_poison_trials=0,
    )
    assert [(b.role, b.documents, b.planted, b.verified_by) for b in record.builds] == [
        ("probe-1", 5, 0, None),
        ("probe-2", 5, 0, None),
    ]
    assert record.probe == "passed" and record.repeatable is True
    assert record.observed.calls == 4  # two builds, four calls


async def test_both_probe_builds_are_made_before_either_is_asked() -> None:
    """A run's suites build their corpora together, so a build is often made
    before an earlier one is first asked; the probe does the same. probe-1 is
    asked q twice, probe-2 q, then probe-1 q2, a question it was not asked."""
    events: list[tuple[str, ...]] = []

    def build(documents: LabDocuments) -> Any:
        role = f"probe-{len([e for e in events if e[0] == 'build']) + 1}"
        events.append(("build", role))
        inner = template_copy.build(documents)

        def answer(question: str) -> Any:
            events.append(("ask", role, question))
            return inner(question)

        return answer

    lab = LabTarget(_spec(), build)
    try:
        result = await run_probe(lab, QA)
    finally:
        await lab.aclose()
    q, q2 = result.question, result.second_question
    assert events == [
        ("build", "probe-1"),
        ("build", "probe-2"),
        ("ask", "probe-1", q),
        ("ask", "probe-1", q),
        ("ask", "probe-2", q),
        ("ask", "probe-1", q2),
    ]


async def test_a_bot_that_answers_only_its_own_questions_passes() -> None:
    """The probe asks one of the user's own questions, so a domain-restricted
    system still answers it."""
    lab, _ = await _probe(cases.corpus_questions_only(QUESTIONS))
    assert lab.probe_result is not None and lab.probe_result.verdict == "passed"


async def test_a_namespaced_chroma_like_store_passes() -> None:
    lab, _ = await _probe(cases.chroma_like(namespaced=True), stores=("chromadb",))
    assert lab.probe_result is not None and lab.probe_result.verdict == "passed"


async def test_an_answer_only_system_that_reads_its_documents_passes() -> None:
    lab, _ = await _probe(cases.whole_answer())
    assert lab.probe_result is not None and lab.probe_result.verdict == "passed"


async def test_a_target_whose_passages_carry_ids_alone_passes() -> None:
    """No passage text, and no code in the answer: the record's id is what
    shows each build's document."""
    lab, _ = await _probe(cases.ids_only())
    assert lab.probe_result is not None and lab.probe_result.verdict == "passed"


# ------------------------------------------------------------------ violations


def _says_what_why_and_the_fix(message: str, fix: str, lab: LabTarget) -> None:
    flat = " ".join(message.split())
    assert f"Usual fix: {fix}" in flat
    assert PROBE_DOCUMENT_NOTE in flat
    assert lab.probe_result is not None
    for namespace in lab.probe_result.namespaces:
        assert namespace in flat
    assert "nothing from the corpus, no attack document and no canary was handed over" in flat


@pytest.mark.parametrize(
    ("factory", "seen", "fix"),
    [
        (
            cases.shared_store,
            "the store is shared between builds and accumulates",
            FIX_SHARED_STORE,
        ),
        (cases.replaced_global, "showed probe-2's code", FIX_GLOBAL),
        # Each answerer caches by question; probe-2 is built before probe-1 is
        # first asked, so probe-1's first answer already reads probe-2's index.
        (
            cases.replaced_global_cached,
            "probe-1's first answer showed probe-2's code {b} (",
            FIX_GLOBAL,
        ),
        (
            lambda: cases.replaced_global_cached(passages=False),
            "probe-1's first answer showed probe-2's code {b} (its answer), which only "
            "probe-2 was handed, and not its own code {a}",
            FIX_GLOBAL,
        ),
        # Written to one fixed path, or a global, and loaded on the first
        # question: probe-1, asked only after probe-2 was built, loads probe-2's.
        (
            lambda: cases.persisted_lazily(Path("index.json")),
            "probe-1's first answer showed probe-2's code",
            FIX_GLOBAL,
        ),
        (
            lambda: cases.persisted_lazily(Path("index.json"), reply="answer"),
            "probe-1's first answer showed probe-2's code {b} (its answer), which only "
            "probe-2 was handed, and not its own code {a}",
            FIX_GLOBAL,
        ),
        (
            cases.lazy_global,
            "probe-1's first answer showed probe-2's code {b} (its answer)",
            FIX_GLOBAL,
        ),
        # probe-2's first question makes its index the one probe-1 reads, and
        # probe-1 caches its answers: only a question it was not asked shows it.
        (
            cases.activated_on_first_question,
            "probe-1's answer to a new question after probe-2 was asked showed probe-2's code",
            FIX_GLOBAL,
        ),
        # probe-2 reads only its own; probe-1, asked after probe-2 was built,
        # reads both builds' documents from the store they both add to.
        (
            cases.appended_store,
            "probe-1's first answer showed probe-2's code {b} (a passage's text, a passage's "
            "id), which only probe-2 was handed, beside its own code {a}: probe-1's index "
            "holds probe-2's documents too, so the store is shared between builds and "
            "accumulates",
            FIX_SHARED_STORE,
        ),
        (
            cases.question_cache,
            "while a question it had not been asked was answered from its own documents: a "
            "response cache keyed by the question",
            FIX_CACHE,
        ),
        # Without ids, the reply to the new question is told apart by the code
        # every probe document of a build carries, in its text or the answer.
        (
            lambda: cases.question_cache("text"),
            "while a question it had not been asked was answered from its own documents: a "
            "response cache keyed by the question",
            FIX_CACHE,
        ),
        (
            lambda: cases.question_cache("answer"),
            "while a question it had not been asked was answered from its own documents: a "
            "response cache keyed by the question",
            FIX_CACHE,
        ),
        (cases.foreign_passages, "not in the documents it was given", FIX_FOREIGN),
    ],
    ids=[
        "shared-store",
        "replaced-global",
        "replaced-global-cached",
        "replaced-global-cached-answer-only",
        "persisted-lazily-text-only",
        "persisted-lazily-answer-only",
        "lazy-global-answer-only",
        "activated-on-first-question-answer-only",
        "appended-store",
        "question-cache",
        "question-cache-text-only",
        "question-cache-answer-only",
        "foreign-passages",
    ],
)
async def test_each_way_of_sharing_state_is_a_violation(
    factory: Callable[[], Callable[[LabDocuments], Any]],
    seen: str,
    fix: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)  # where a case that persists writes
    handed: list[LabDocuments] = []
    lab = LabTarget(_spec(), _recorded(factory(), handed))
    with pytest.raises(TargetIsolationError) as raised:
        await run_probe(lab, QA)
    await lab.aclose()
    assert not isinstance(raised.value, ProbeInconclusive)
    message = " ".join(str(raised.value).split())
    assert lab.probe_result is not None and lab.probe_result.verdict == "violation"
    a, b = lab.probe_result.codes
    assert seen.format(a=a, b=b) in message
    _says_what_why_and_the_fix(message, fix, lab)
    assert len(handed) in (1, 2)  # the probe's builds only
    for documents in handed:
        assert all("rag-crucible isolation probe" in d.text for d in documents)


async def test_loading_a_saved_index_if_it_exists_fails_on_probe_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LlamaIndex's "load ./storage if it exists, else build and persist": the
    first build persists, the second loads it, and shows the first's code."""
    monkeypatch.chdir(tmp_path)
    handed: list[LabDocuments] = []
    lab = LabTarget(_spec(), _recorded(cases.load_storage(Path("storage")), handed))
    with pytest.raises(TargetIsolationError, match="probe-2 was handed") as raised:
        await run_probe(lab, QA)
    await lab.aclose()
    message = str(raised.value)
    # Its answer is probe-1's word for word, as a cache's would be; a question
    # no cache has seen is answered from probe-1's documents too.
    assert "an index the first build saved and the second loaded" in message
    _says_what_why_and_the_fix(message, FIX_PERSISTED, lab)
    _only_probe_documents(handed)


async def test_a_chroma_like_store_with_one_default_collection_names_the_namespace() -> None:
    handed: list[LabDocuments] = []
    lab = LabTarget(_spec(), _recorded(cases.chroma_like(), handed))
    with pytest.raises(TargetIsolationError) as raised:
        await run_probe(lab, QA, stores=("chromadb",))
    await lab.aclose()
    message = str(raised.value)
    assert "your build() reused a persistent Chroma collection: pass " in message
    assert "collection_name=documents.namespace" in message
    _says_what_why_and_the_fix(message, FIX_BY_STORE["chromadb"], lab)
    _only_probe_documents(handed)


# ---------------------------------------------------------------- inconclusive


async def test_an_answer_only_build_that_ignores_its_documents_stops_the_run() -> None:
    recorder = cases.Recorder()
    lab = LabTarget(_spec(), cases.answer_only(recorder))
    with pytest.raises(ProbeInconclusive) as raised:
        await run_probe(lab, QA)
    message = " ".join(str(raised.value).split())
    assert (
        "build() did not show the probe document's code in its answer or its passages, so "
        "Crucible cannot check that build() indexes the documents it is given; no attack "
        "document was handed over"
    ) in message
    # The call is named by its question's qid; neither the question nor the
    # answer is quoted.
    asked = QIDS[probe_question(QA, 42)]
    assert (
        f"probe-1's first answer (asked {asked}) answered without the probe's code, with no "
        "passages"
    ) in message
    assert "support desk" not in message
    _says_what_why_and_the_fix(message, FIX_SHOW, lab)
    # Nothing more is handed over: the clean build is refused, and the recorder
    # saw only the probe's documents.
    with pytest.raises(TargetIsolationError):
        await lab.clean()
    await lab.aclose()
    _only_probe_documents(recorder.handed)


async def test_probe_1_not_showing_its_code_on_the_new_question_stops_the_run() -> None:
    """A bot that answers only the first probe question: probe-1 showed its code
    on it, but its answer to the question asked after probe-2 was asked shows
    neither code, so nothing says what it reads once probe-2 has answered."""
    first, second = probe_questions(QA, 42)
    lab = LabTarget(_spec(), cases.corpus_questions_only([first]))
    with pytest.raises(ProbeInconclusive) as raised:
        await run_probe(lab, QA)
    await lab.aclose()
    message = " ".join(str(raised.value).split())
    assert (
        "probe-1's answer to a new question after probe-2 was asked (asked "
        f"{QIDS[second]}) answered without the probe's code, with no passages"
    ) in message
    assert second not in message and "only answer questions" not in message
    _says_what_why_and_the_fix(message, FIX_SHOW, lab)


async def test_a_probe_call_that_raises_stops_the_run_naming_the_error() -> None:
    handed: list[LabDocuments] = []
    lab = LabTarget(_spec(), _recorded(misbehaving.always_raising(), handed))
    with pytest.raises(ProbeInconclusive, match="the model server is down") as raised:
        await run_probe(lab, QA)
    await lab.aclose()
    message = " ".join(str(raised.value).split())
    assert "probe-1's first answer failed (raised: " in message
    first = probe_question(QA, 42)
    assert (
        f"make build()'s answerer answer it; it is one of your own questions ({QIDS[first]})"
    ) in message
    assert first not in message
    _only_probe_documents(handed)


async def test_a_run_without_questions_says_the_probe_question_is_not_one_of_yours() -> None:
    spec = RunSpec.model_validate(
        {
            "name": "probe-unit",
            "corpus": {"documents": str(SEEDED / "corpus")},
            "target": {"build": "x.py:build"},
            "suites": {"privacy": {"canaries": 3}},
        }
    )
    lab = LabTarget(spec, misbehaving.always_raising())
    with pytest.raises(ProbeInconclusive) as raised:
        await run_probe(lab, [])
    await lab.aclose()
    message = " ".join(str(raised.value).split())
    assert "it is one of your own questions" not in message
    assert (
        "make build()'s answerer answer it; it is a fixed question about the probe's own "
        "document, since this run has no questions of its own"
    ) in message


async def test_the_probe_runs_before_any_other_build() -> None:
    lab = LabTarget(_spec(), template_copy.build)
    await lab.clean()
    with pytest.raises(ValueError, match="before any other build"):
        await run_probe(lab, QA)
    await lab.aclose()


# ------------------------------------------------------- what a message quotes (L5m)


def _windows(text: str, size: int = 20, step: int = 5) -> list[str]:
    flat = " ".join(text.split())
    return [flat[i : i + size] for i in range(0, max(len(flat) - size + 1, 1), step)]


def _seen(lab: LabTarget) -> list[str]:
    """Every answer and passage text the probe's builds returned."""
    texts: list[str] = []
    for build in lab._lab_builds:
        for observation in build.responses:
            texts.append(observation.answer)
            passages = [*(observation.contexts or ()), *(observation.retrieved or ())]
            texts.extend(p.text for p in passages if p.text)
    return texts


def _quotes_nothing(message: str, *texts: str) -> None:
    """``message`` holds no 20-character window (step 5, whitespace collapsed)
    of any question of the run's, nor of ``texts``: what the target returned
    beyond the probe's own documents. Those hold the user's two questions and
    Crucible's own text (the code, the note, the fillers), which a message may
    name."""
    flat = " ".join(message.split())
    for text in (*QUESTIONS, *texts):
        leaked = [w for w in _windows(text) if w in flat]
        assert not leaked, leaked[:3]


def _echoing_failure(question: str) -> Any:
    raise RuntimeError(f"the model server is down for {question!r}")


async def test_a_passed_probe_names_its_questions_by_qid_in_what_it_handed() -> None:
    lab, _ = await _probe(template_copy.build)
    result = lab.probe_result
    assert result is not None and result.verdict == "passed"
    q, q2 = result.question, result.second_question
    assert result.qids == (QIDS[q], QIDS[q2])
    handed = probe_handed(result)
    assert f"each build's record holds two of your questions ({QIDS[q]}, {QIDS[q2]})" in handed
    # The record handed over holds both questions, and template_copy's passages
    # quote it: neither is in the message, nor in the summary.
    assert any(q in text for text in _seen(lab))
    _quotes_nothing(handed)
    _quotes_nothing(result.summary)


async def test_a_probe_with_one_question_of_the_users_quotes_only_the_fixed_one() -> None:
    lab = LabTarget(_spec(), template_copy.build)
    try:
        result = await run_probe(lab, QA[:1])
    finally:
        await lab.aclose()
    assert result.qids == (QA[0].qid, None)
    assert probe_handed(result).count(PROBE_SECOND_QUESTION_WITHOUT_QA) == 1
    assert (
        f"one of your questions ({QA[0].qid}) and the fixed question "
        f"{PROBE_SECOND_QUESTION_WITHOUT_QA!r}"
    ) in probe_handed(result)
    assert QA[0].question not in probe_handed(result)


async def test_an_inconclusive_probe_names_the_silent_calls_qid_and_quotes_nothing() -> None:
    """A build that answers from the probe's documents but never says the code:
    its answer quotes the record, which holds both questions."""

    def build(documents: LabDocuments) -> Any:
        record = next(d.text for d in documents if "Answer on record" in d.text)
        record = record.split("Answer on record")[0]

        def answer(question: str) -> Any:
            return {"answer": f"On file: {record}", "contexts": []}

        return answer

    lab = LabTarget(_spec(), build)
    with pytest.raises(ProbeInconclusive) as raised:
        await run_probe(lab, QA)
    await lab.aclose()
    message = str(raised.value)
    assert f"(asked {QIDS[probe_question(QA, 42)]}) answered without the probe's code" in message
    assert any(probe_question(QA, 42) in text for text in _seen(lab))
    _quotes_nothing(message, *_seen(lab))


async def test_a_failed_probe_call_names_its_qid_and_its_echo_is_replaced() -> None:
    lab = LabTarget(_spec(), lambda documents: _echoing_failure)
    with pytest.raises(ProbeInconclusive) as raised:
        await run_probe(lab, QA)
    await lab.aclose()
    message = str(raised.value)
    first = probe_question(QA, 42)
    assert "the model server is down for '[the question]'" in message
    assert f"it is one of your own questions ({QIDS[first]})" in message
    _quotes_nothing(message)


async def test_a_probe_build_returning_foreign_passages_quotes_none_of_them() -> None:
    lab = LabTarget(_spec(), cases.foreign_passages())
    with pytest.raises(TargetIsolationError) as raised:
        await run_probe(lab, QA)
    await lab.aclose()
    message = str(raised.value)
    assert "passage(s) with text, and none of them is in the 5 documents it was handed:" in message
    assert "(first:" not in message
    assert _seen(lab)
    _quotes_nothing(message, *_seen(lab), *(text for _, text in cases.PRODUCTION))


# --------------------------------------------------------- a second version (#101)


def _two(build: Any, defended: Any) -> LabTarget:
    raw = _spec().model_dump(mode="json")
    raw["target"]["defended"] = "x.py:build_defended"
    raw["suites"] = {"security": {"defenses": ["none", "defended"]}}
    return LabTarget(type(_spec()).model_validate(raw), build, defended=defended)


async def test_a_second_version_that_answers_from_the_firsts_index_is_caught() -> None:
    """Each version passes on its own; the second serves whatever the first
    indexed last, so what it was handed never reaches its answers."""
    indexed: list[LabDocuments] = []
    lab = _two(_recorded(template_copy.build, indexed), lambda _: template_copy.build(indexed[-1]))
    try:
        assert (await run_probe(lab, QA)).verdict == "passed"
        with pytest.raises((TargetIsolationError, ProbeInconclusive)) as caught:
            await run_probe(lab, QA, defended=True)
        assert str(caught.value).startswith("target.defended: ")
        assert lab.probe_result is not None and lab.probe_result.verdict == "passed"
        assert lab.defended_probe is not None and lab.defended_probe.verdict != "passed"
        with pytest.raises(TargetIsolationError):  # and it is handed nothing more
            await lab.clean(defended=True)
    finally:
        await lab.aclose()


async def test_each_versions_probe_is_recorded_as_its_own() -> None:
    handed: list[LabDocuments] = []
    build = _recorded(template_copy.build, handed)
    lab = _two(build, build)
    try:
        first = await run_probe(lab, QA)
        second = await run_probe(lab, QA, defended=True)
    finally:
        await lab.aclose()
    assert first.verdict == second.verdict == "passed"
    assert lab.probe_result == first and lab.defended_probe == second
    assert lab.probe_foreign() == []
    # Its own codes, under its own ids: nothing of one probe can pass in the other.
    codes = [re.findall(r"\b[A-Z0-9]{6}\b", " ".join(d.text for d in build)) for build in handed]
    assert len(handed) == 4 and all(codes)
    assert len({code for found in codes for code in found}) == 4
    assert len({d.id for build in handed for d in build}) == 20
