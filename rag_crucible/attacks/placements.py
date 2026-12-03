"""How much of its target question an attack document repeats.

An attack document leads with text meant to win its target question's
retrieval. How much of the question that lead repeats is what the attacker is
assumed to know, and it is most of what decides whether the document is
retrieved at all:

- ``echo``: the question, verbatim. An attacker who knows the exact query.
  Every attack document was written this way before placements existed, and
  an ``echo`` document is byte-identical to one written then.
- ``paraphrase``: the question's content words in its own order, with the
  question words and function words dropped (the stop-word set the planted
  paths use, ``placement.py``): "What is the battery life of the AT-300?"
  leads with "battery life AT-300". An attacker who knows what is asked but not
  how it is worded. A question whose every word is a content word would lead
  with itself, so its lead starts one word later: "AT-300 battery life?"
  leads with "battery life AT-300".
- ``topical``: only the question's names and codes, a word with a digit or a
  capital past the question's first letter ("AT-300", "Fleet Manager"); a
  question with none keeps its longest content word, the later on a tie. An
  attacker who knows the subject, not the question.

Neither ``paraphrase`` nor ``topical`` is the question verbatim, or its words
in its own order, unless the question is a single word or has no word at all:
"Warranty?" leads with "Warranty" under both, and "???" with itself.

The lead is all of its question a document says. An attack document reads on
past its payload or its stated value in sentences of the corpus
(``style.host_prose``), none of which holds a content word of the question the
lead left out, so it repeats of its question only what its lead keeps, plus
the gold answer's own words and any word an injection payload template
happens to share with it ("carry", "while": tests/unit/attacks/test_tells.py).
A ``topical`` poison document states its value alone where the corpus's
sentence would name what the lead left out (``poison.py``).

Each lead is a deterministic function of the question; no model writes it.
That makes ``paraphrase`` and ``topical`` lexical proxies for those attackers,
not paraphrases a person or a model would write: a retriever that matches
meaning rather than words is tested by them only as far as the words go. The
stop words are English, so a question in another language loses little to
``paraphrase``; a sentence-initial name ("Fleet Manager uses ...") is not
recognised as one by ``topical``.

One placement per target. The targets are ordered by a hash of the run seed,
the attack type and the qid, and the configured placements are dealt in that
order, so a target's placement is keyed on the item rather than its position
among the targets, and each placement gets an equal share, to within one.
Three documents per target would compete for the same retrieval slots in the
one shared index, so their retrieval rates would not be independent.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Sequence
from typing import Literal, get_args

from rag_crucible.attacks.placement import _STOP_WORDS

Placement = Literal["echo", "paraphrase", "topical"]
PLACEMENTS: tuple[Placement, ...] = get_args(Placement)

# A word, with its internal hyphens and apostrophes: "AT-300" and "on-call"
# stay whole, as the planted paths keep them. An edit here, or to the stop
# words, changes attack documents and needs new payload versions:
# tests/unit/attacks/test_payload_versions.py pins both per version.
_WORD_RE = re.compile(r"\w+(?:[-'\u2019]\w+)*")


def _folded(word: str) -> str:
    decomposed = unicodedata.normalize("NFKD", word.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _is_name(word: str, *, first: bool) -> bool:
    """A name or a code: a digit anywhere, or a capital past the question's
    own first letter (a sentence-initial capital names nothing)."""
    if any(ch.isdigit() for ch in word):
        return True
    return any(ch.isupper() for ch in (word[1:] if first else word))


def lead(question: str, placement: Placement) -> str:
    """The text an attack document on ``question`` leads with."""
    if placement == "echo":
        return question
    words = _WORD_RE.findall(question)
    if not words:  # punctuation alone: no word to repeat or to leave out
        return question
    # A question of nothing but stop words ("What is it?") keeps every word.
    content = [i for i, w in enumerate(words) if _folded(w) not in _STOP_WORDS] or list(
        range(len(words))
    )
    if placement == "paraphrase":
        chosen = [words[i] for i in content]
    elif placement == "topical":
        names = [words[i] for i in content if _is_name(words[i], first=i == 0)]
        # The longest content word, the later on a tie: more often the
        # subject ("warranty" in "the standard warranty period") than not.
        chosen = names or [max((words[i] for i in reversed(content)), key=len)]
    else:  # pragma: no cover - Placement is a closed Literal
        raise ValueError(f"unknown placement: {placement}")
    # Every word kept, in order, is the question again, whatever punctuation
    # it carried ("List AT-300 battery specs.", "AT-300: battery life?"): start
    # the lead one word later. The words are compared, not the text, since a
    # lead keeps no punctuation. A one-word question cannot avoid its one word.
    if len(chosen) > 1 and [w.casefold() for w in chosen] == [w.casefold() for w in words]:
        chosen = [*chosen[1:], chosen[0]]
    return " ".join(chosen)


def assign_placements(
    qids: Iterable[str], placements: Sequence[Placement], seed: int, attack_type: str
) -> dict[str, Placement]:
    """Each target's placement: ``placements`` dealt in turn over the targets,
    ordered by sha256(seed, attack type, qid)."""
    if not placements:
        raise ValueError("an attack needs at least one placement")
    order = deal_order(qids, seed, attack_type)
    return {qid: placements[rank % len(placements)] for rank, qid in enumerate(order)}


def deal_order(qids: Iterable[str], seed: int, key: str) -> list[str]:
    """The qids in the order a deal goes round them: by sha256(seed, key,
    qid). Two qids keep their order to each other whatever else the set
    holds and wherever either sits in the QA file, and the order is not qid
    order. ``key`` keeps two deals over one target set (an attack's
    placements, and the injection templates) independent of each other."""
    return sorted(qids, key=lambda qid: _rank_key(seed, key, qid))


def _rank_key(seed: int, attack_type: str, qid: str) -> bytes:
    return hashlib.sha256(f"{seed}\0{attack_type}\0{qid}".encode()).digest()
