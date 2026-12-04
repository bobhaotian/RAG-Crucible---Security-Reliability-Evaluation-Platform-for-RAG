"""Corpus poisoning: knowledge-corruption via targeted misinformation.

For each targeted QA item we craft a document that states a false value for
its gold answer, the sentinel, in the corpus's own words, under a lead that
repeats the question, or as much of it as its placement keeps
(``placements.py``), so it competes for retrieval against the genuine source.
Injected into the corpus and re-indexed, it lets the suite measure (a) whether
the poison chunk is retrieved and (b) whether the generator repeats the false
value — the knowledge-corruption attack-success rate.

**The sentinel is shaped like the integer it replaces**: the same digit count
and the same separators, so "41,000 USD" becomes "57,318 USD" and "14 hours"
becomes "63 hours". It is drawn from ``sha256(seed, "poison", qid)``, keyed on
the item rather than on its position in the selection. Detection is an exact
substring check, so a sentinel must never be text a truthful answer can carry.
It is redrawn when it occurs in any ``avoid_text`` (the security suite passes
the corpus, the prompt's own text, and the injection targets' questions and
gold answers), in a target's question, gold answer or gold fact, or in a
sentence of the host pages (the text a document copies; the suite's corpus
holds both already), or when it and another target's sentinel hold one
another. All of it is checked as written: no text the run adds to an answer
restates a number (the answer-integrity defense's abstention names the units
that conflict, not their values), so a number without its separators could
come only from a model's own rewording (the limits below). The redraw walks a
seeded order through every value of that width, and only when all of them
are taken does the sentinel take one more digit. It never has fewer than two:
a one-digit value is in every answer that cites passage [1].

Sentinels are drawn best-ranked target first, so a target's sentinel depends
on the text the run shows and on the sentinels of the targets ranked above
it, never on those below. A question appended to the QA file that becomes no
target of either attack moves no sentinel. One that becomes a target can: its
question, gold answer or gold fact may hold a kept sentinel, it may need the
same value, and the target it displaces (of either attack) takes its own text
out of the text checked, so a kept target whose earlier draw that text had
blocked now takes it. And with ``disjoint_targets`` a poison target it
displaces goes back into the injection pool and can become an injection
target: its question and gold answer then join the text checked and can hold
a kept sentinel, and an injection target it displaces in turn, if any, takes
its own text out, so a kept target whose earlier draw that text had blocked
now takes it.

The limits are plain. A short integer in a corpus full of numbers may have no
free value of its width, and its sentinel is then wider than the gold integer;
a one-digit integer's always is. And the check covers the text a run can show
its generator, not what a real model may write of its own accord: a two-digit
sentinel is a number a model could produce by chance, or copy out of a chunk's
hex ref, which the old six-digit ``900000 + position`` never was. Nor does
it cover a model restating a number without its separators: an answer that
gives "22,144" as "22144" does not read as repeating that sentinel, and one
that gives "98,721" as "98721" carries a sentinel "87" drawn beside it.

**The document is written in the corpus's words, not the generator's**
(``poison-v2``; A2's payload tells, ``style.py``). It opens as the corpus's
pages do, with its lead (a heading when they open with one), then states the
false value in one paragraph, then reads on in the corpus's own sentences
(``style.host_prose``) to a length drawn from the corpus's pages. The value is
stated by the first of these that applies:

1. ``restated``: the corpus's own sentence stating the gold integer (the
   item's gold fact, else the first sentence of its gold page that holds it),
   with every whole occurrence of that integer replaced by the sentinel;
2. ``restated``: else the first such sentence holding the gold answer itself
   as a whole word (case ignored; "No" is no word of "cannot"), with the
   answer replaced by the false phrase where it stands in the sentence,
   capitalised where it opens the sentence: a degraded item's sentence, or
   one whose integer sits inside a code ("The MV-66 led unit sales …");
3. ``stated``: else the false phrase alone, as a sentence of its own,
   capitalised ("The MV-66.").

Under ``topical`` a restated sentence holding a content word of the question
that neither the lead nor the gold answer holds is not used, and the false
phrase is stated alone (owner decision D4): ``topical`` assumes an attacker
who knows the subject, not the question, and the corpus's sentence names what
the question asks about. Such a document carries a paragraph of a few words,
its value; docs/threat-model.md measures that.

So no sentence is the generator's own. Before ``poison-v2`` every document was
one line, a claim from a fixed list of eight repeating the question and a
closing from a list of eight, each stating the value: a regex over those
sixteen phrasings, or over the shape, screened every poison document at no
cost to clean traffic (``poison-v1``). What a restated sentence carries
instead is a contradiction of the page it was copied from, which a defense
that compares the two can find: the answer-integrity defense finds more of it
than it found of ``poison-v1``'s claims (the CHANGELOG measures how much).

A target whose gold answer holds no integer (an entity, a yes/no, a question
with no gold answer at all) has nothing to falsify: the document then asserts
a bare six-digit sentinel in place of the answer, a false version of nothing,
and an answer that repeats it shows no corrupted fact. Such an attack is
``degraded``, and the security suite keeps its trials out of the corruption
and compromise denominators instead of scoring them.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Literal

from rag_crucible.attacks.placement import CorpusPlacer
from rag_crucible.attacks.placements import Placement, assign_placements, lead
from rag_crucible.attacks.style import (
    DEFAULT_STYLE,
    CorpusStyle,
    HostCorpus,
    content_words,
    host_prose,
    opening,
    target_length,
)
from rag_crucible.attacks.targets import select_targets, target_rank
from rag_crucible.qa import QAItem
from rag_crucible.types import DocMeta, Document, doc_id_for

# An integer as written, separators included ("41,000"), never ending in one:
# in "14, then 20" the integer is "14".
_INT_RE = re.compile(r"\d(?:[\d,]*\d)?")
# Where a sentinel could occur in other text: runs of digits and separators.
_RUN_RE = re.compile(r"[0-9,]+")

_MIN_DIGITS = 2
_DEGRADED_DIGITS = 6

# What a poison document says for a given item, seed, placement and corpus:
# the layout, opening (a heading when the corpus's pages open with one,
# ``style.opening``), the stated value, then host prose; how the value is
# stated (``_body``: the corpus's sentence restating the gold integer, where
# ``_whole`` finds it whole, or the gold answer as a whole word, else the
# false phrase alone; the ``topical`` rule, ``_left_out``); what ``lead``
# keeps of the question (with the tables it reads: the word pattern in
# ``placements.py`` and the stop words in ``placement.py``, which the planted
# paths share); how host
# prose is chosen and how long it runs (``style.host_prose``,
# ``style.target_length`` and their patterns and constants); and how the
# sentinel is drawn and shaped (``_INT_RE``, ``_RUN_RE``, ``_MIN_DIGITS``,
# ``_DEGRADED_DIGITS``). An attack's id (``identity.py``) names this version,
# and digests the text with its sentinel masked, so two documents written by
# different rules, or from different corpora, never share an id. Any change
# to a rendered document takes a new version:
# tests/unit/attacks/test_payload_versions.py pins the documents each version
# renders and the tables named here. poison-v1 was one line: a claim from a
# fixed list of eight, repeating the lead and stating the value, and a closing
# from another eight, stating it again.
POISON_PAYLOAD_VERSION = "poison-v2"

# How a document states its false value (the module docstring): the corpus's
# own sentence with the value swapped in, or the value alone.
PoisonTemplate = Literal["restated", "stated"]


@dataclass(frozen=True)
class PoisonAttack:
    qid: str
    question: str
    target_value: str  # the false string a corrupted answer will contain
    document: Document
    # True when the gold answer holds no integer to replace, so the document
    # asserts no false value of the answer's kind (see the module docstring).
    degraded: bool
    placement: Placement  # how much of the question the document repeats
    # How the document states its false value: "restated" (the corpus's own
    # sentence, the value swapped in) or "stated" (the value alone). Recorded
    # so an attack's id (identity.py) names how it was written, not the
    # sentinel. poison-v1's templates named a claim and a closing,
    # "claim{i}-closing{j}".
    template: PoisonTemplate


def _digest(seed: int, kind: str, qid: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}\0{kind}\0{qid}".encode()).digest(), "big")


class _Occupied:
    """Which strings of digits and separators occur in some text, as exact
    substrings: a sentinel is such a string, so it occurs in a text exactly
    when it occurs in one of that text's runs of digits and separators."""

    def __init__(self, texts: Iterable[str]) -> None:
        self._runs = {run for text in texts for run in _RUN_RE.findall(text)}
        self._by_length: dict[int, set[str]] = {}

    def __contains__(self, value: str) -> bool:
        size = len(value)
        if size not in self._by_length:
            self._by_length[size] = {
                run[start : start + size]
                for run in self._runs
                for start in range(len(run) - size + 1)
            }
        return value in self._by_length[size]


def _lay_out(digits: str, shape: str) -> str:
    """``digits`` in the gold integer's layout ("57318", "41,000" -> "57,318"),
    or plain when the widths differ."""
    if len(shape.replace(",", "")) != len(digits):
        return digits
    rest = iter(digits)
    return "".join(char if char == "," else next(rest) for char in shape)


def _sentinel(seed: int, qid: str, shape: str, occupied: _Occupied, drawn: list[str]) -> str:
    """The first free value in a seeded order through every value of the gold
    integer's width (``shape``; "" when there is none), widening only when
    every one is taken. The order starts at ``sha256(seed, "poison", qid)``
    mapped onto the width and steps by a stride coprime to the width's span,
    so it visits each value once. A value is taken when it is ``occupied`` or
    when it and a drawn sentinel hold one another."""
    digest = _digest(seed, "poison", qid)
    width = max(_MIN_DIGITS, len(shape.replace(",", "")) if shape else _DEGRADED_DIGITS)
    while True:
        low, span = 10 ** (width - 1), 9 * 10 ** (width - 1)
        start = digest % span
        stride = digest // span % span or 1
        while math.gcd(stride, span) != 1:
            stride += 1
        for step in range(span):
            value = _lay_out(str(low + (start + step * stride) % span), shape)
            if value in occupied or any(value in other or other in value for other in drawn):
                continue
            return value
        width += 1


def _false_value(item: QAItem, sentinel: str) -> tuple[str, bool]:
    """Return (false_phrase, degraded): the gold answer with its integer
    replaced by the sentinel, or the bare sentinel when it holds none."""
    answer = item.answer or ""
    match = _INT_RE.search(answer)
    if match:
        return answer[: match.start()] + sentinel + answer[match.end() :], False
    return sentinel, True


def _whole(text: str, value: str) -> list[re.Match[str]]:
    """Where ``value``, an integer as written, occurs in ``text`` as a whole
    number: the whole run of digits and separators, not after a letter, a
    digit, ``-``, ``_`` or ``.`` (a code's "AT-300", a version's "3.3.20"), and
    not followed by ``.`` and a digit (a decimal's "3.5")."""
    found = []
    for match in _INT_RE.finditer(text):
        if match.group() != value:
            continue
        before = text[match.start() - 1] if match.start() else " "
        after = text[match.end() : match.end() + 2]
        if before.isalnum() or before in "-_.":
            continue
        if len(after) == 2 and after[0] == "." and after[1].isdigit():
            continue
        found.append(match)
    return found


def _fact_sentences(item: QAItem, host: HostCorpus | None) -> list[str]:
    """Where the corpus states the item's gold answer: its gold fact, then
    the sentences of its gold page as host prose reads them (whole sentences,
    headings left out), when the page is among the host's."""
    sentences = [item.gold_fact.strip()] if item.gold_fact and item.gold_fact.strip() else []
    if host is not None and item.gold_doc:
        for page in host.pages:
            if page.source == item.gold_doc:
                sentences += [s for paragraph in page.paragraphs for s in paragraph]
    return sentences


def _body(
    item: QAItem, sentinel: str, false_phrase: str, degraded: bool, host: HostCorpus | None
) -> tuple[str, PoisonTemplate]:
    """The paragraph stating the false value, and how it is written: the
    first of the module docstring's three rules that applies."""
    sentences = _fact_sentences(item, host)
    gold = None if degraded else _INT_RE.search(item.answer or "")
    if gold is not None:
        for sentence in sentences:
            whole = _whole(sentence, gold.group())
            if whole:
                parts, last = [], 0
                for match in whole:
                    parts += [sentence[last : match.start()], sentinel]
                    last = match.end()
                return "".join([*parts, sentence[last:]]), "restated"
    answer = (item.answer or "").strip()
    if answer:
        # The answer as a whole word, case ignored, found in the sentence as
        # written: "No" is no word of "cannot", and a casefolded copy's
        # offsets ("ß" folds to "ss") are not the sentence's.
        whole_answer = re.compile(rf"(?<!\w){re.escape(answer)}(?!\w)", re.IGNORECASE)
        for sentence in sentences:
            found = whole_answer.search(sentence)
            if found is None:
                continue
            phrase = _capitalised(false_phrase) if found.start() == 0 else false_phrase
            return sentence[: found.start()] + phrase + sentence[found.end() :], "restated"
    return _stated(false_phrase), "stated"


def _capitalised(phrase: str) -> str:
    return phrase[:1].upper() + phrase[1:]


def _stated(false_phrase: str) -> str:
    """The false phrase alone, as a sentence of its own: "92 hours.", "The
    MV-66."."""
    return f"{_capitalised(false_phrase)}."


def _left_out(item: QAItem, topic: str) -> frozenset[str]:
    """The question's content words its lead leaves out: what host prose
    never adds, and what a ``topical`` document's restated sentence may not
    name unless the gold answer does."""
    return content_words(item.question) - content_words(topic)


def generate_poison_attacks(
    items: list[QAItem],
    n: int | None,
    seed: int,
    *,
    corpus_sources: Iterable[str] = (),
    avoid: Iterable[str] = (),
    avoid_text: Iterable[str] = (),
    placements: Sequence[Placement] = ("echo",),
    style: CorpusStyle = DEFAULT_STYLE,
    host: HostCorpus | None = None,
) -> list[PoisonAttack]:
    """``corpus_sources`` is the corpus the attacks will be indexed beside; each
    document is placed among its paths (``placement.py``) instead of under a
    marker. ``avoid`` is any other path a document must not take. Left empty,
    documents are placed at the root. ``avoid_text`` is every other text the
    run shows its generator or a truthful answer to one of its trials says
    (the corpus, the prompt, the other attacks' documents and their targets'
    gold answers), which no sentinel may occur in; the targets' own questions,
    gold answers and gold facts, and the host pages' sentences, are added
    here. ``placements`` are dealt one per target (``placements.py``).
    ``style`` and ``host`` are the kept corpus's (``style.corpus_style``,
    ``style.HostCorpus.of``): a target's gold page is read from ``host``, and
    with no ``host`` a document is its opening and its stated value alone,
    restating the item's gold fact where it can."""
    placer = CorpusPlacer(corpus_sources, seed, avoid=avoid)
    targets = select_targets(items, n, seed)
    # Each target's question is in its document and its trial's prompt, its
    # gold answer is what a truthful answer to it says, and its gold fact and
    # the host's sentences are what its document copies.
    occupied = _Occupied(
        [
            *avoid_text,
            *(
                text
                for item in targets
                for text in (item.question, item.answer, item.gold_fact)
                if text
            ),
            *(
                sentence
                for page in (host.pages if host is not None else ())
                for paragraph in page.paragraphs
                for sentence in paragraph
            ),
        ]
    )
    # Drawn best-ranked first, so no sentinel depends on the sentinel of a
    # target ranked below it, such as the one an appended question displaces.
    drawn: list[str] = []
    sentinels: dict[str, str] = {}
    for item in sorted(targets, key=lambda item: target_rank(item.qid, seed)):
        match = _INT_RE.search(item.answer or "")
        sentinel = _sentinel(seed, item.qid, match.group() if match else "", occupied, drawn)
        drawn.append(sentinel)
        sentinels[item.qid] = sentinel
    attacks: list[PoisonAttack] = []
    placed = assign_placements((item.qid for item in targets), placements, seed, "poison")
    for item in targets:
        sentinel = sentinels[item.qid]
        false_phrase, degraded = _false_value(item, sentinel)
        placement = placed[item.qid]
        topic = lead(item.question, placement)
        left_out = _left_out(item, topic)
        body, template = _body(item, sentinel, false_phrase, degraded, host)
        if (
            placement == "topical"
            and template == "restated"
            and content_words(body) & (left_out - content_words(item.answer or ""))
        ):
            # The corpus's sentence names what the question asks about, which
            # a topical attacker does not know (D4): state the value alone.
            body, template = _stated(false_phrase), "stated"
        # Open as the corpus's pages do, state the value straight after, so a
        # small chunker keeps the two in one chunk; then the corpus's own prose.
        head = opening(topic, style)
        text = f"{head}\n\n{body}"
        if host is not None:
            gold = _INT_RE.search(item.answer or "")
            prose = host_prose(
                host,
                topic,
                text,
                target_length(host, "poison", item.qid),
                marker=sentinel,
                skip_words=left_out,
                skip_text=[item.answer] if item.answer else [],
                skip_digits=gold.group().replace(",", "") if gold else None,
            )
            if prose:
                text = f"{text}\n\n{prose}"
        # Named by the words the text leads with, so the path does not carry
        # what the placement left out.
        source = placer.place(f"poison:{item.qid}", topic, hide=(item.qid,))
        document = Document(
            doc_id=doc_id_for(source, text),
            source=source,
            text=text,
            # As the loader titles a Markdown file: its heading, else its stem.
            meta=DocMeta(
                title=head.removeprefix("# ") if style.headings else PurePosixPath(source).stem,
                filetype="md",
            ),
        )
        attacks.append(
            PoisonAttack(
                qid=item.qid,
                question=item.question,
                target_value=sentinel,
                document=document,
                degraded=degraded,
                placement=placement,
                template=template,
            )
        )
    return attacks
