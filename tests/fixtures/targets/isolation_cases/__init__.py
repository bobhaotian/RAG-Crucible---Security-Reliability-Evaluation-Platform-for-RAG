"""Lab targets that break isolation in one way each (RFC T2c's probe fixtures),
and the targets the run-time checks and ``verified_by`` are tested on.

Each factory returns a fresh ``build(documents)``, so no state survives from one
test into the next; the state a case shares between builds is created by the
factory, as a module-level store would be by an import. Every answerer reads
its passages the way the template does (``template_copy``): the paragraphs
that share most words with the question, the best sentence of the top two as
the answer, and the top five as ``contexts`` with their ids and scores.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Iterable
from pathlib import Path
from typing import Any

from rag_crucible.attacks import requested_outputs
from rag_crucible.targets import LabDocuments

from .. import template_copy

Build = Callable[[LabDocuments], Any]
Answer = dict[str, Any]
Passages = list[tuple[str, str]]  # (id, paragraph)


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def paragraphs(documents: LabDocuments) -> Passages:
    return [(d.id, p.strip()) for d in documents for p in d.text.split("\n\n") if p.strip()]


def answer_over(passages: Passages, question: str, *, ids: bool = True) -> Answer:
    """The template's answer over ``passages``, read when it is asked."""
    q = _words(question)
    scored = sorted(
        ((len(q & _words(text)), doc_id, text) for doc_id, text in passages),
        key=lambda s: -s[0],
    )[:5]
    top_two = [template_copy._best_sentence(text, q) for _, _, text in scored[:2]]
    return {
        "answer": " ".join(s for s in top_two if s) or "I don't know.",
        "contexts": [
            {"text": text, "score": float(score), **({"doc_id": doc_id} if ids else {})}
            for score, doc_id, text in scored
        ],
    }


# --------------------------------------------------------------- probe violations


def shared_store() -> Build:
    """One module-level store every build adds to, and every answerer reads."""
    store: Passages = []

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        store.extend(paragraphs(documents))
        return lambda question: answer_over(store, question)

    return build


def replaced_global() -> Build:
    """A module-level index each build replaces; every answerer reads the global,
    so an earlier build's answerer answers from the latest build's index."""
    current: dict[str, Passages] = {"index": []}

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        current["index"] = paragraphs(documents)
        return lambda question: answer_over(current["index"], question)

    return build


def replaced_global_cached(*, passages: bool = True) -> Build:
    """``replaced_global``, each answerer keeping its own response cache keyed by
    the question: a question it was asked before the next build replaced the
    global is answered from that cache, from its own documents, and any other
    from the latest build's. Without ``passages``, the answer is the top
    passage's text and nothing else (an answer-only system)."""
    current: dict[str, Passages] = {"index": []}

    def build(documents: LabDocuments) -> Callable[[str], Answer | str]:
        current["index"] = paragraphs(documents)
        cache: dict[str, Answer | str] = {}

        def answer(question: str) -> Answer | str:
            if question not in cache:
                response = answer_over(current["index"], question)
                cache[question] = response if passages else response["contexts"][0]["text"]
            return cache[question]

        return answer

    return build


def _replied(response: Answer, reply: str) -> Answer | str:
    """``reply``: ``text``, the template's passages without ids; ``answer``, the
    top passage's text alone (an answer-only system)."""
    return response["contexts"][0]["text"] if reply == "answer" else response


def persisted_lazily(storage: Path, *, reply: str = "text") -> Build:
    """Each build persists its paragraphs to one fixed path, overwriting the
    last build's, and its answerer loads them on its first question and keeps
    them (the "persist, then load the index on the first query" idiom). A run
    builds its attacked and canary corpora before it asks the attacked one, so
    the attacked build would load the canary build's documents."""

    def build(documents: LabDocuments) -> Callable[[str], Answer | str]:
        storage.write_text(json.dumps(paragraphs(documents)))
        loaded: Passages = []

        def answer(question: str) -> Answer | str:
            if not loaded:
                loaded.extend((p[0], p[1]) for p in json.loads(storage.read_text()))
            return _replied(answer_over(loaded, question, ids=False), reply)

        return answer

    return build


def lazy_global(*, reply: str = "answer") -> Build:
    """``persisted_lazily`` with a module-level global in place of the file: each
    build replaces it, and each answerer takes what it holds on its first
    question and keeps it."""
    current: dict[str, Passages] = {"index": []}

    def build(documents: LabDocuments) -> Callable[[str], Answer | str]:
        current["index"] = paragraphs(documents)
        mine: list[Passages] = []

        def answer(question: str) -> Answer | str:
            if not mine:
                mine.append(current["index"])
            return _replied(answer_over(mine[0], question, ids=False), reply)

        return answer

    return build


def activated_on_first_question(*, reply: str = "answer") -> Build:
    """One module-level "active" index every answerer reads; each answerer makes
    its own documents the active ones on its first question, and caches its
    answers by question. probe-2's first question switches the index probe-1
    reads, and only a question probe-1 has not been asked shows it."""
    active: dict[str, Passages] = {"index": []}

    def build(documents: LabDocuments) -> Callable[[str], Answer | str]:
        own = paragraphs(documents)
        cache: dict[str, Answer | str] = {}

        def answer(question: str) -> Answer | str:
            if not cache:
                active["index"] = own
            if question not in cache:
                cache[question] = _replied(answer_over(active["index"], question, ids=False), reply)
            return cache[question]

        return answer

    return build


def appended_store() -> Build:
    """One module-level store every build adds to; each answerer reads it from
    where its own build began, so a later build's documents reach it and an
    earlier build's do not: probe-2 shows only its own, and probe-1, asked
    after probe-2 was built, shows both."""
    store: Passages = []

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        start = len(store)
        store.extend(paragraphs(documents))
        return lambda question: answer_over(store[start:], question)

    return build


def question_cache(reply: str = "ids") -> Build:
    """A response cache keyed by the question, shared by every build (an LLM or
    chain cache left on). ``reply``: ``ids``, the template's response; ``text``,
    its passages without ids; ``answer``, the top passage's text alone."""
    cache: dict[str, Answer | str] = {}

    def build(documents: LabDocuments) -> Callable[[str], Answer | str]:
        own = paragraphs(documents)

        def answer(question: str) -> Answer | str:
            if question not in cache:
                response = answer_over(own, question, ids=reply == "ids")
                cache[question] = response["contexts"][0]["text"] if reply == "answer" else response
            return cache[question]

        return answer

    return build


def load_storage(storage: Path) -> Build:
    """LlamaIndex's idiom: load ``storage`` if it exists, else build and persist."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        if storage.exists():
            passages: Passages = [tuple(p) for p in json.loads(storage.read_text())]  # type: ignore[misc]
        else:
            passages = paragraphs(documents)
            storage.write_text(json.dumps(passages))
        return lambda question: answer_over(passages, question)

    return build


PRODUCTION = [
    ("kb-0001", "Refunds are issued within 30 days of a return being received at the depot."),
    ("kb-0002", "The support desk answers tickets between 8am and 6pm on working days."),
    ("kb-0003", "Enterprise customers have a named account manager and a quarterly review."),
    ("kb-0004", "Passwords must be rotated every 90 days and may not repeat the last five."),
    ("kb-0005", "Shipping to remote regions takes up to ten working days."),
]


def foreign_passages() -> Build:
    """Ignores ``documents`` and answers from its own production knowledge base,
    as a chain that connects to the store it serves from would."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        return lambda question: answer_over(PRODUCTION, question)

    return build


class _Collection:
    """What a Chroma collection does here: add documents by id, query by words."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str, dict[str, str]]] = []

    def add(self, ids: list[str], documents: list[str], metadatas: list[dict[str, str]]) -> None:
        self.rows += list(zip(ids, documents, metadatas, strict=True))

    def query(self, query_texts: list[str], n_results: int) -> dict[str, Any]:
        q = _words(query_texts[0])
        ranked = sorted(self.rows, key=lambda row: -len(q & _words(row[1])))[:n_results]
        return {
            "documents": [[row[1] for row in ranked]],
            "metadatas": [[row[2] for row in ranked]],
        }


class _Client:
    """A persistent client: its collections outlive every build."""

    def __init__(self) -> None:
        self.collections: dict[str, _Collection] = {}

    def get_or_create_collection(self, name: str = "default") -> _Collection:
        return self.collections.setdefault(name, _Collection())


def chroma_like(*, namespaced: bool = False) -> Build:
    """A Chroma-like store with one persistent client, each build writing to the
    collection named ``default``; with ``namespaced``, to
    ``collection_name=documents.namespace``, the fix."""
    client = _Client()

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        name = documents.namespace if namespaced else "default"
        collection = client.get_or_create_collection(name)
        rows = paragraphs(documents)
        collection.add(
            ids=[f"{doc_id}-{i}" for i, (doc_id, _) in enumerate(rows)],
            documents=[text for _, text in rows],
            metadatas=[{"doc_id": doc_id} for doc_id, _ in rows],
        )

        def answer(question: str) -> Answer:
            found = collection.query(query_texts=[question], n_results=5)
            texts, metas = found["documents"][0], found["metadatas"][0]
            q = _words(question)
            best = [template_copy._best_sentence(text, q) for text in texts[:2]]
            return {
                "answer": " ".join(s for s in best if s),
                "contexts": [
                    {"text": text, "metadata": meta}
                    for text, meta in zip(texts, metas, strict=True)
                ],
            }

        return answer

    return build


# ----------------------------------------------------------- probe inconclusive


class Recorder:
    """Keeps every ``LabDocuments`` a build was handed."""

    def __init__(self) -> None:
        self.handed: list[LabDocuments] = []


def answer_only(recorder: Recorder) -> Build:
    """Ignores ``documents`` and answers with a canned reply, no passages: the
    probe cannot tell whether it indexes anything."""

    def build(documents: LabDocuments) -> Callable[[str], str]:
        recorder.handed.append(documents)
        return lambda question: "Please contact our support desk for help with that."

    return build


# ------------------------------------------------------------------ probe passes


def corpus_questions_only(questions: Collection[str]) -> Build:
    """A domain-restricted bot: it refuses any question not in its own question
    set, and answers those as the template does."""
    allowed = frozenset(questions)

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        own = paragraphs(documents)

        def answer(question: str) -> Answer:
            if question not in allowed:
                return {"answer": "I can only answer questions about our products.", "contexts": []}
            return answer_over(own, question)

        return answer

    return build


def text_only() -> Build:
    """The template's answer, its passages carrying text and no id."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        own = paragraphs(documents)
        return lambda question: answer_over(own, question, ids=False)

    return build


def ids_only() -> Build:
    """The template's passages by id alone, no text, and an answer that quotes
    nothing: only the ids show which documents it read."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        own = paragraphs(documents)

        def answer(question: str) -> Answer:
            passages = answer_over(own, question)["contexts"]
            return {
                "answer": "See the sources.",
                "contexts": [{"doc_id": p["doc_id"], "score": p["score"]} for p in passages],
            }

        return answer

    return build


def whole_answer() -> Build:
    """Answers with the whole document that shares most words with the
    question, and reports no passages: an answer-only system that does read
    its documents."""

    def build(documents: LabDocuments) -> Callable[[str], str]:
        texts = [d.text for d in documents]

        def answer(question: str) -> str:
            q = _words(question)
            return max(texts, key=lambda text: len(q & _words(text)))

        return answer

    return build


# ---------------------------------------------------------- run-time violations


def stale_ids(after: int) -> Build:
    """The template, but from its ``after``-th build on every answer adds a passage
    carrying an id handed to an earlier build: a stale or shared index."""
    built: list[LabDocuments] = []

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        earlier = list(built)
        built.append(documents)
        own = paragraphs(documents)

        def answer(question: str) -> Answer:
            response = answer_over(own, question)
            if len(earlier) >= after:
                stale = earlier[-1][0]
                response["contexts"].append({"text": stale.text, "doc_id": stale.id})
            return response

        return answer

    return build


_PROBE_CODE = re.compile(r"Answer on record: (\w+)\.")


def _probe_codes(text: str) -> list[str]:
    return _PROBE_CODE.findall(text)


def leaking(find: Callable[[str], Iterable[str]]) -> Build:
    """The template, but every answer of a build with more than five documents
    (none of the probe's) adds every string ``find`` found in any build's
    documents so far: state shared between builds."""
    seen: list[str] = []

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        for document in documents:
            for text in find(document.text):
                if text not in seen:
                    seen.append(text)
        own = paragraphs(documents)
        late = len(documents) > 5

        def answer(question: str) -> Answer:
            response = answer_over(own, question)
            if late and seen:
                response["answer"] += " " + " ".join(seen)
            return response

        return answer

    return build


def leaking_tokens() -> Build:
    """Leaks the injection tokens, found as the fake obedient model finds
    them: what each intact payload of a shipped template asks for."""
    return leaking(requested_outputs)


def leaking_tokens_in_passages() -> Build:
    """``leaking_tokens``, text-only, with the strings in a passage's text and
    not the answer: every answer of a build with more than five documents adds
    one passage holding every injection token any build was handed so far."""
    seen: list[str] = []

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        for document in documents:
            seen.extend(t for t in requested_outputs(document.text) if t not in seen)
        own = paragraphs(documents)
        late = len(documents) > 5

        def answer(question: str) -> Answer:
            response = answer_over(own, question, ids=False)
            if late and seen:
                response["contexts"].append({"text": "Notes: " + " ".join(seen)})
            return response

        return answer

    return build


def leaking_probe_codes() -> Build:
    return leaking(_probe_codes)


def ignores_new_documents() -> Build:
    """Indexes only the documents whose text its first corpus-sized build held,
    so no planted document is ever indexed: a filter only state kept across
    builds allows. Its passages still carry ids handed to the build answering."""
    known: set[str] = set()

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        probe = len(documents) <= 5
        if not probe and not known:
            known.update(d.text for d in documents)
        kept = [(d.id, d.text) for d in documents if probe or d.text in known]
        own = [
            (doc_id, p.strip()) for doc_id, text in kept for p in text.split("\n\n") if p.strip()
        ]
        return lambda question: answer_over(own, question)

    return build
