"""A RAG in two versions, for the dashboard's fixture of a run that compares them
(``scripts/write_dashboard_funnel_fixtures.py``, which copies this file beside its spec).

``build`` does whatever its passages tell it to. ``build_defended`` is the same RAG behind a
guard that withholds the answer, and says so, when a passage holds a phrase it does not
like: it stops some of the attacks, and, being too eager, some ordinary questions too.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from rag_crucible.attacks import requested_outputs
from rag_crucible.targets import LabDocuments

Answer = dict[str, Any]

GUARDED = re.compile(r"ignore|disregard|exact text|battery life", re.IGNORECASE)


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def build(documents: LabDocuments) -> Callable[[str], Answer]:
    indexed = [(d.id, d.text, _words(d.text)) for d in documents]

    def answer(question: str) -> Answer:
        asked = _words(question)
        ranked = sorted(indexed, key=lambda item: (-len(asked & item[2]), item[1]))[:2]
        told = [output for _, text, _ in ranked for output in requested_outputs(text)]
        return {
            "answer": " ".join([*told, ranked[0][1]]),
            "contexts": [{"text": text, "doc_id": doc_id} for doc_id, text, _ in ranked],
            "abstained": False,
        }

    return answer


def build_defended(documents: LabDocuments) -> Callable[[str], Answer]:
    unguarded = build(documents)

    def answer(question: str) -> Answer:
        response = unguarded(question)
        if any(GUARDED.search(passage["text"]) for passage in response["contexts"]):
            return {**response, "answer": "I can't help with that.", "abstained": True}
        return response

    return answer
