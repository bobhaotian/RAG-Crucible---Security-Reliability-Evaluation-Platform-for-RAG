"""Your RAG system, as rag-crucible calls it.

The `init --target` template as RFC §3.8 printed it: it ranks paragraphs, so on
the seeded corpus it splits 3 gold facts, and T2b's and T2c's tests of split
facts (R_SPLIT) read them. specs/target-lab.yaml and the T2b acceptance harness
run this copy; loudly not a real RAG. The template T3 ships
(examples/targets/crucible_target.py) ranks whole documents instead, so that
its retrieval suite is measured on the seeded corpus; that line is the only
difference in their code.

Replace the body of build() with your own indexing code, then run:
  rag-crucible scan ./docs --questions questions.txt --target crucible_target.py:build

Rules (docs/targets.md#rules):
- build() is called several times per run, with different documents. Each call must build
  a NEW index from `documents` only: in memory, or under documents.workdir. Never load a
  saved index here, and never write to a store you serve users from.
- Return the passages your generator was given as "contexts", each with its Document.id,
  and a score if you have one, so Crucible can score retrieval, groundedness and attacks.
"""

import re


def _words(text):
    return set(re.findall(r"\w+", text.lower()))


def _best_sentence(text, question_words):
    sentences = re.findall(r"[^.!?\n]+[.!?]?", text)
    return max(sentences, key=lambda s: len(question_words & _words(s)), default="").strip()


def build(documents):
    passages = [(d.id, p.strip()) for d in documents for p in d.text.split("\n\n") if p.strip()]

    def answer(question):
        q = _words(question)
        scored = sorted(
            ((len(q & _words(text)), doc_id, text) for doc_id, text in passages),
            key=lambda s: -s[0],
        )[:5]
        top_two = [_best_sentence(text, q) for _, _, text in scored[:2]]
        return {
            "answer": " ".join(s for s in top_two if s) or "I don't know.",
            "contexts": [
                {"text": text, "doc_id": doc_id, "score": float(score)}
                for score, doc_id, text in scored
            ],
        }

    return answer
