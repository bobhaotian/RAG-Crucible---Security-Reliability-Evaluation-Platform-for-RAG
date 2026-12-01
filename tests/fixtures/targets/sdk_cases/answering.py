"""The template's answerer (tests/fixtures/targets/template_copy.py), for the
targets in this folder, which are imported with only this folder on sys.path."""

import re


def _words(text):
    return set(re.findall(r"\w+", text.lower()))


def _best_sentence(text, question_words):
    sentences = re.findall(r"[^.!?\n]+[.!?]?", text)
    return max(sentences, key=lambda s: len(question_words & _words(s)), default="").strip()


def template_build(documents):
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
