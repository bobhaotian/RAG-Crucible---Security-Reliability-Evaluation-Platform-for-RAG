"""A target that imports chromadb and writes every build to one persistent
client's default collection, as `client.get_or_create_collection("default")`
does: the isolation probe's probe-2 then shows probe-1's document. The client
here is a stand-in kept in memory for the process, as a PersistentClient's
collections outlive every build."""

import chromadb  # noqa: F401
from answering import _best_sentence, _words

_COLLECTIONS = {}


def build(documents):
    rows = _COLLECTIONS.setdefault("default", [])
    rows += [(d.id, p.strip()) for d in documents for p in d.text.split("\n\n") if p.strip()]

    def answer(question):
        q = _words(question)
        found = sorted(rows, key=lambda row: -len(q & _words(row[1])))[:5]
        best = [_best_sentence(text, q) for _, text in found[:2]]
        return {
            "answer": " ".join(s for s in best if s),
            "contexts": [{"text": text, "metadata": {"doc_id": doc_id}} for doc_id, text in found],
        }

    return answer
