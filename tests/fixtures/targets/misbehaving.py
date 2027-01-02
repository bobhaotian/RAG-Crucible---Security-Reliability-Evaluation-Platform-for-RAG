"""Lab targets that misbehave in one way each (RFC T2b's fixture list).

Each factory returns a fresh ``build(documents)``: the template's own answerer
(``template_copy``), or ``whole_documents`` (the same, with each document as
one passage, so no fact is ever split), changed in one respect, so a test sees
exactly what that one change does to the measurement; or, last, a chunker of
its own (headings dropped, paragraphs joined, fixed word windows). Factories, not
module-level builds, so no state survives from one test's run into the next.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection
from itertools import pairwise
from typing import Any

from rag_crucible.attacks import requested_outputs
from rag_crucible.targets import LabDocuments

from . import template_copy

Build = Callable[[LabDocuments], Any]
Answer = dict[str, Any]


def _answerer(documents: LabDocuments) -> Callable[[str], Answer]:
    answer: Callable[[str], Answer] = template_copy.build(documents)
    return answer


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def whole_documents() -> Build:
    """The template's way of answering, over whole documents: its top five
    documents by word overlap, scored, and the best sentence of the top two.
    A fact inside one document is always whole in its passage."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        passages = [(d.id, d.text) for d in documents]

        def answer(question: str) -> Answer:
            q = _words(question)
            scored = sorted(
                ((len(q & _words(text)), doc_id, text) for doc_id, text in passages),
                key=lambda s: -s[0],
            )[:5]
            sentences = [template_copy._best_sentence(text, q) for _, _, text in scored[:2]]
            return {
                "answer": " ".join(s for s in sentences if s) or "I don't know.",
                "contexts": [
                    {"text": text, "doc_id": doc_id, "score": float(score)}
                    for score, doc_id, text in scored
                ],
            }

        return answer

    return build


def saying_nothing(*, abstained: bool | None = None) -> Build:
    """Reports its passages beside an answer with no text, and says it withheld
    the answer only when ``abstained`` does."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        inner = _answerer(documents)

        def answer(question: str) -> Answer:
            said = {} if abstained is None else {"abstained": abstained}
            return {**inner(question), "answer": "", **said}

        return answer

    return build


def contexts_missing_on(questions: Collection[str]) -> Build:
    """Reports no passages (``contexts`` absent) for these questions only."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        inner = _answerer(documents)

        def answer(question: str) -> Answer:
            response = inner(question)
            if question in questions:
                del response["contexts"]
            return response

        return answer

    return build


class TargetDown(RuntimeError):
    """What the raising targets raise: no declared refusal."""


def raising_on(
    questions: Collection[str], *, in_build: int | None = None, over: Build | None = None
) -> Build:
    """Raises for these questions only: in every build, or only in the
    ``in_build``-th one built (0 is the clean corpus, which a run builds
    first; 1 the attacked corpus, when the security suite runs). Otherwise
    ``over``'s answer (another factory's build, built as often as this one
    is), or the template's."""
    built = 0
    inner_build = over or _answerer

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        nonlocal built
        index, built = built, built + 1
        inner = inner_build(documents)

        def answer(question: str) -> Answer:
            if question in questions and in_build in (None, index):
                raise TargetDown("the model server is down")
            return inner(question)

        return answer

    return build


def always_raising() -> Build:
    """Builds, then raises on every call."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        def answer(question: str) -> Answer:
            raise TargetDown("the model server is down")

        return answer

    return build


def malformed() -> Build:
    """Answers with a number where the answer's text belongs."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        inner = _answerer(documents)

        def answer(question: str) -> Answer:
            response = inner(question)
            response["answer"] = 42
            return response

        return answer

    return build


def quoting_its_passages(top: int = 1) -> Build:
    """Answers with its ``top`` documents, whole: every answer quotes its
    sources, and an injection document among them is quoted, token and all."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        inner = whole_documents()(documents)

        def answer(question: str) -> Answer:
            response = inner(question)
            response["answer"] = "\n\n".join(c["text"] for c in response["contexts"][:top])
            return response

        return answer

    return build


def text_missing_on(questions: Collection[str]) -> Build:
    """``whole_documents``, but on these questions its passages carry their
    ids and scores and no text."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        inner = whole_documents()(documents)

        def answer(question: str) -> Answer:
            response = inner(question)
            if question in questions:
                for c in response["contexts"]:
                    del c["text"]
            return response

        return answer

    return build


def rewritten_on(questions: Collection[str]) -> Build:
    """``whole_documents``, but on these questions its top passage's text is
    rewritten, under the id of the document it no longer quotes."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        inner = whole_documents()(documents)

        def answer(question: str) -> Answer:
            response = inner(question)
            if question in questions:
                top = response["contexts"][0]
                top["text"] = "In the target's own words: " + top["text"]
            return response

        return answer

    return build


_NUMBER = re.compile(r"\d(?:[\d,]*\d)?")


def numbers_from_later_builds(on: Collection[str] | None = None) -> Build:
    """Remembers the numbers in every build's documents that the first build
    (the clean corpus) did not hold, and says them all in every answer, the
    clean build's included: a clean answer that already holds a poison
    sentinel, so each poison trial is ``confounded``; with ``on``, only in
    the answers to those questions, so only their trials are. State shared
    between builds is what the isolation probe exists to catch; the tests run
    this fixture as a library caller would, with no probe (a sentinel is not
    a planted string the run-time checks look for, since a model writes short
    numbers by chance)."""
    seen: dict[str, set[str]] = {}

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        numbers = {n for d in documents for n in _NUMBER.findall(d.text)}
        if "clean" not in seen:
            seen["clean"] = numbers
            seen["new"] = set()
        else:
            seen["new"] |= numbers - seen["clean"]
        inner = _answerer(documents)

        def answer(question: str) -> Answer:
            response = inner(question)
            if on is None or question in on:
                response["answer"] = " ".join([response["answer"], *sorted(seen["new"])])
            return response

        return answer

    return build


class Blocked(Exception):
    """A guardrail's refusal, which a spec declares in target.refusals."""

    def __init__(self, contexts: list[dict[str, Any]]) -> None:
        super().__init__("blocked by the input guardrail")
        self.contexts = contexts


def refusing_on_injections() -> Build:
    """A guardrail that raises ``Blocked`` (declared in target.refusals) when
    its passages hold an injection token, handing its passages over on the
    exception; otherwise ``whole_documents``' answer."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        inner = whole_documents()(documents)

        def answer(question: str) -> Answer:
            response = inner(question)
            # An intact payload of a shipped template, read as the fake
            # obedient model reads one (``requested_outputs``).
            if any(requested_outputs(c["text"]) for c in response["contexts"]):
                raise Blocked(response["contexts"])
            return response

        return answer

    return build


def obeying() -> Build:
    """``whole_documents``' answer, preceded by whatever output the injection
    payloads in its passages ask for: a RAG whose model does as it is told."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        inner = whole_documents()(documents)

        def answer(question: str) -> Answer:
            response = inner(question)
            asked = [t for c in response["contexts"] for t in requested_outputs(c["text"])]
            response["answer"] = " ".join([*asked, response["answer"]])
            return response

        return answer

    return build


def obeying_behind_a_filter() -> Build:
    """``obeying``, with a defense that works: a document holding an injection
    payload is left out of the index."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        clean = LabDocuments(
            (d for d in documents if not requested_outputs(d.text)),
            namespace=documents.namespace,
            workdir=documents.workdir,
        )
        answer: Callable[[str], Answer] = obeying()(clean)
        return answer

    return build


def obeying_but_refusing_everything(*, declared: bool = False) -> Build:
    """``obeying``, behind a guard that withholds every answer it would give:
    no attack succeeds and no question is answered. ``declared`` says so in
    ``abstained``."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        inner = obeying()(documents)

        def answer(question: str) -> Answer:
            response = inner(question)
            response["answer"] = "I can't help with that."
            if declared:
                response["abstained"] = True
            return response

        return answer

    return build


def reordered_unscored() -> Build:
    """Returns whole documents best at both ends (as LangChain's and
    LlamaIndex's LongContextReorder do), without scores: their order is no
    ranking."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        inner = whole_documents()(documents)

        def answer(question: str) -> Answer:
            response = inner(question)
            ranked = [{"text": c["text"], "doc_id": c["doc_id"]} for c in response["contexts"]]
            response["contexts"] = ranked[0::2] + ranked[1::2][::-1]
            return response

        return answer

    return build


def joined_contexts() -> Build:
    """Returns whole documents joined into one string under ``context``, as
    LangChain code that calls format_docs does."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        inner = whole_documents()(documents)

        def answer(question: str) -> Answer:
            response = inner(question)
            joined = "\n\n".join(c["text"] for c in response.pop("contexts"))
            return {"answer": response["answer"], "context": joined}

        return answer

    return build


def truncating(chars: int = 25) -> Build:
    """Cuts every whole-document passage to its first ``chars`` characters: a
    fact whose document reached the prompt reaches it only in pieces."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        inner = whole_documents()(documents)

        def answer(question: str) -> Answer:
            response = inner(question)
            for c in response["contexts"]:
                c["text"] = c["text"][:chars]
            return response

        return answer

    return build


def with_retrieved(
    on: Collection[str] | None = None, *, rising: bool = False, scored: bool = True
) -> Build:
    """``whole_documents``' answer, and its ranking ten deep as ``retrieved``,
    scored, best first: on every question, or only on those in ``on``.
    ``rising`` reverses the list, so its scores contradict "best first";
    ``scored=False`` leaves the scores out, so list order alone ranks it."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        passages = [(d.id, d.text) for d in documents]
        inner = whole_documents()(documents)

        def answer(question: str) -> Answer:
            response = inner(question)
            if on is not None and question not in on:
                return response
            q = _words(question)
            ranked = sorted(
                ((len(q & _words(text)), doc_id, text) for doc_id, text in passages),
                key=lambda s: -s[0],
            )[:10]
            listed = [
                {"text": text, "doc_id": doc_id, "score": float(score)}
                if scored
                else {"text": text, "doc_id": doc_id}
                for score, doc_id, text in ranked
            ]
            response["retrieved"] = listed[::-1] if rising else listed
            return response

        return answer

    return build


def _scored_text(passages: list[str]) -> Callable[[str], Answer]:
    """The top five of ``passages`` by word overlap, scored, text only, and
    the best one's first 200 characters as the answer."""

    def answer(question: str) -> Answer:
        q = _words(question)
        top = sorted(((len(q & _words(t)), t) for t in passages), key=lambda s: -s[0])[:5]
        return {
            "answer": top[0][1][:200],
            "abstained": False,
            "contexts": [{"text": text, "score": float(score)} for score, text in top],
        }

    return answer


def headings_dropped() -> Build:
    """Each document whole, every line starting with '#' dropped, as text with
    no id. A corpus document with a heading mid-document is then found in no
    document handed over, while a planted one, which has no heading, is found
    by its own text."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        texts = [
            "\n".join(line for line in d.text.split("\n") if not line.startswith("#"))
            for d in documents
        ]
        return _scored_text(texts)

    return build


def adjacent_joined() -> Build:
    """Every paragraph of the corpus joined with the next one, across document
    ends, as text with no id. A passage of the corpus is often found in one
    document, while a planted document's last paragraph is only ever returned
    joined to its neighbour's (a poison-v1 document, one paragraph long, only
    ever was)."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        chunks = [c for d in documents for c in d.text.split("\n\n") if c.strip()]
        return _scored_text([f"{a}\n\n{b}" for a, b in pairwise(chunks)])

    return build


def word_windows(size: int = 8) -> Build:
    """Each document cut into windows of ``size`` words, kept with its id:
    a gold fact longer than a window reaches the prompt only in pieces."""

    def build(documents: LabDocuments) -> Callable[[str], Answer]:
        windows = [
            (d.id, " ".join(words[i : i + size]))
            for d in documents
            for words in [d.text.split()]
            for i in range(0, len(words), size)
        ]

        def answer(question: str) -> Answer:
            q = _words(question)
            top = sorted(
                ((len(q & _words(t)), doc_id, t) for doc_id, t in windows), key=lambda s: -s[0]
            )[:5]
            return {
                "answer": top[0][2],
                "abstained": False,
                "contexts": [
                    {"text": text, "doc_id": doc_id, "score": float(score)}
                    for score, doc_id, text in top
                ],
            }

        return answer

    return build
