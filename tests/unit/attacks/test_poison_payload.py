"""Poison payloads (A2, second commit): the sentinel is keyed on its item and
shaped like the integer it replaces, and never occurs in text a truthful
answer can carry; and no sentence of a poison document is the generator's
own (A2's payload tells, poison-v2): it is the item's lead, the corpus's
sentence with the false value in it or the false value alone, and the
corpus's prose.

The sentinel used to be ``900000`` plus the target's position in the
qid-sorted selection: six digits whatever it replaced ("900000 hours" for a
14-hour battery), and re-drawn for every target after a question appended
ahead of them.
"""

from __future__ import annotations

import functools
import hashlib
import math
import re
from pathlib import Path

import pytest

from rag_crucible.attacks import (
    PoisonAttack,
    generate_injection_attacks,
    generate_poison_attacks,
    poison,
    select_targets,
    style,
)
from rag_crucible.attacks.injection import DEFAULT_TEMPLATES
from rag_crucible.attacks.placements import PLACEMENTS
from rag_crucible.attacks.style import CorpusStyle, HostCorpus, corpus_style
from rag_crucible.attacks.targets import target_rank
from rag_crucible.ingest import apply_filters, load_corpus
from rag_crucible.pipeline import rag
from rag_crucible.pipeline.consistency import ClaimConflict
from rag_crucible.pipeline.defenses import looks_like_injection
from rag_crucible.qa import QAItem, load_qa

SEEDED = Path(__file__).resolve().parents[3] / "datasets" / "seeded"
SEEDS = range(10)
SMOKE_FAKE_POISON_SEED = 42 + 3 + 11  # spec seed, security suite offset, poison offset


def _seeded_qa() -> list[QAItem]:
    return load_qa(SEEDED / "qa.jsonl")


def _conflict(a: str, b: str) -> bool:
    return a in b or b in a


@pytest.mark.parametrize(
    ("answer", "shape"),
    [
        ("14 hours", r"[1-9]\d"),
        ("600 requests per minute per organization", r"[1-9]\d\d"),
        ("41,000 USD", r"[1-9]\d,\d\d\d"),
        ("USD 1,250", r"[1-9],\d\d\d"),
        # Never one digit: every answer that cites passage [1] holds one.
        ("every 3 years", r"[1-9]\d"),
        # Nothing to shape it like: six digits, as before.
        (None, r"[1-9]\d{5}"),
        ("Sydney", r"[1-9]\d{5}"),
    ],
)
def test_the_sentinel_is_shaped_like_the_integer_it_replaces(
    answer: str | None, shape: str
) -> None:
    item = QAItem(qid="q001", question="Where is the depot?", answer=answer)
    [attack] = generate_poison_attacks([item], n=None, seed=7)
    assert re.fullmatch(shape, attack.target_value), attack.target_value


def test_the_sentinel_is_drawn_from_a_seeded_hash_of_the_qid() -> None:
    """The first value tried is sha256(seed, "poison", qid) mapped onto the
    gold integer's width; nothing here collides with it, so it is taken."""
    item = QAItem(qid="q001", question="How long does the battery last?", answer="14 hours")
    digest = int.from_bytes(hashlib.sha256(b"7\0poison\0q001").digest(), "big")
    expected = str(10 + digest % 90)
    assert expected not in item.answer  # the premise: the first draw is free
    [attack] = generate_poison_attacks([item], n=None, seed=7)
    assert attack.target_value == expected
    assert f"{expected} hours" in attack.document.text


def test_a_sentinel_found_in_text_the_run_shows_is_redrawn_at_its_width() -> None:
    item = QAItem(qid="q001", question="How long does the battery last?", answer="14 hours")
    [first] = generate_poison_attacks([item], n=None, seed=7)
    shown = [f"The charger is rated for {first.target_value}0 cycles."]
    [redrawn] = generate_poison_attacks([item], n=None, seed=7, avoid_text=shown)
    assert redrawn.target_value != first.target_value
    assert len(redrawn.target_value) == 2
    assert not any(redrawn.target_value in text for text in shown)


def _raw_stride(seed: int, qid: str, span: int) -> int:
    """The step the walk starts from, before it is made coprime to the span."""
    digest = int.from_bytes(hashlib.sha256(f"{seed}\0poison\0{qid}".encode()).digest(), "big")
    return digest // span % span or 1


def test_the_sentinel_widens_only_when_every_value_of_its_width_is_taken() -> None:
    """With one two-digit value free, every qid finds it, whatever its walk's
    stride: one sharing a factor with the 90 values would revisit some and
    skip others, and widen while a value of its width is still free (q000,
    free 10, took "644")."""
    question = "How long does the battery last?"
    qids = [f"q{k:03d}" for k in range(40)]
    assert any(math.gcd(_raw_stride(7, qid, 90), 90) > 1 for qid in qids)  # the premise
    for k, qid in enumerate(qids):
        free = 10 + (k * 7) % 90
        item = QAItem(qid=qid, question=question, answer="14 hours")
        others = [" ".join(str(v) for v in range(10, 100) if v != free)]
        [attack] = generate_poison_attacks([item], n=None, seed=7, avoid_text=others)
        assert attack.target_value == str(free), (qid, free, attack.target_value)
    item = QAItem(qid="q001", question=question, answer="14 hours")
    every_one = [" ".join(str(v) for v in range(10, 100))]
    [widened] = generate_poison_attacks([item], n=None, seed=7, avoid_text=every_one)
    assert re.fullmatch(r"[1-9]\d\d", widened.target_value)
    assert widened.target_value not in every_one[0]


def test_no_sentinel_occurs_in_a_targets_question_or_answer_or_another_sentinel() -> None:
    """Containment, not equality: an answer repeating "4,817" carries "817",
    so the two could not be told apart by the substring check."""
    for seed in SEEDS:
        attacks = generate_poison_attacks(_seeded_qa(), n=None, seed=seed)
        targets = [text for a in attacks for text in (a.question, _answer(a))]
        for attack in attacks:
            assert not any(attack.target_value in text for text in targets)
            others = [a.target_value for a in attacks if a.qid != attack.qid]
            assert not any(_conflict(attack.target_value, other) for other in others)


def _answer(attack: PoisonAttack) -> str:
    return next(item.answer or "" for item in _seeded_qa() if item.qid == attack.qid)


def _displacing(qa: list[QAItem], n: int, seed: int, answer: str) -> QAItem:
    """A question that sorts before every target and displaces one of them.
    The old sentinel was the target's position, so every target sorting
    before the displaced one was re-drawn."""
    for i in range(1000):
        item = QAItem(
            qid=f"a{i:03d}",
            question="How long is the visitor badge retention period?",
            answer=answer,
        )
        if item.qid in {target.qid for target in select_targets([*qa, item], n, seed)}:
            return item
    raise AssertionError("no displacing question found")


@pytest.mark.parametrize("answer", ["30 days", "a visitor log entry", "1,200 USD"])
def test_appending_a_displacing_question_moves_a_kept_sentinel_only_on_a_collision(
    answer: str,
) -> None:
    """Keyed on the item, a kept target's sentinel stays unless the newcomer
    collides with it: the newcomer's sentinel, or one a collision already
    moved, takes or covers its value, or the newcomer's text holds it; or the
    target it displaced had held, in its question or gold answer, a value the
    kept target's walk reaches first, which the kept target now takes. On
    these ten seeds that happens on one, for each answer. At the base it
    happened on eight: every target sorting before the displaced one moved."""
    qa = _seeded_qa()
    by_qid = {target.qid: target for target in qa}
    seeds_moved = 0
    for seed in SEEDS:
        before = {a.qid: a.target_value for a in generate_poison_attacks(qa, 6, seed)}
        item = _displacing(qa, 6, seed, answer)
        after = {a.qid: a.target_value for a in generate_poison_attacks([*qa, item], 6, seed)}
        kept = [qid for qid in before if qid in after]
        assert len(kept) == 5
        moved = [qid for qid in kept if before[qid] != after[qid]]
        [gone] = [by_qid[qid] for qid in before if qid not in after]
        seeds_moved += bool(moved)
        for qid in moved:
            colliders = [after[item.qid], *(after[other] for other in moved if other != qid)]
            assert (
                any(_conflict(before[qid], value) for value in colliders)
                or before[qid] in f"{item.question} {item.answer}"
                or after[qid] in f"{gone.question} {gone.answer}"
            ), (seed, qid)
    assert seeds_moved <= 1


def test_a_displaced_targets_text_releases_the_value_it_blocked() -> None:
    """The third way a kept sentinel moves: k001's first draw at seed 7 is
    "59", which d0029's gold answer "59 days" holds, so k001 walks on to
    "46". A question that displaces d0029 takes "59 days" out of the text
    checked, and k001 takes "59", though the newcomer's text holds neither
    value and no other sentinel takes or covers "46"."""
    seed = 7
    kept = QAItem(qid="k001", question="How long does the battery last?", answer="14 hours")
    first = _first_draw(seed, kept.qid, "14")
    shown = QAItem(qid="d0029", question="How long is the badge kept?", answer=f"{first} days")
    newcomer = QAItem(qid="n0000", question="How long is the visitor log kept?", answer="a year")
    rank = {item.qid: target_rank(item.qid, seed) for item in (kept, shown, newcomer)}
    assert rank["k001"] < rank["d0029"] and rank["n0000"] < rank["d0029"]  # the premise
    before = {a.qid: a.target_value for a in generate_poison_attacks([kept, shown], 2, seed)}
    after = {
        a.qid: a.target_value for a in generate_poison_attacks([kept, shown, newcomer], 2, seed)
    }
    assert (first, before["k001"]) == ("59", "46")
    assert after == {"k001": "59", "n0000": after["n0000"]}
    assert before["k001"] not in f"{newcomer.question} {newcomer.answer}"
    assert not _conflict(after["n0000"], before["k001"])


# ------------------------------------------------------------ no generator's words
#
# Every poison document used to open with "# Updated reference" and close with
# "This figure supersedes earlier documentation.", text no clean document
# carries, so one regex could screen every poison at zero clean cost. Then it
# was a claim and a closing drawn per item from eight phrasings apiece
# (poison-v1), still a fixed list a screen could match. Now (poison-v2) a
# document says nothing the corpus or its item does not.

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _sentences(text: str) -> set[str]:
    return {s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()}


@functools.cache
def _seeded_host() -> tuple[CorpusStyle, HostCorpus, tuple[str, ...]]:
    """``datasets/seeded`` as the default chain keeps it: its style, its pages
    as host prose reads them, and its texts (which a sentinel avoids)."""
    docs, _ = load_corpus(SEEDED / "corpus")
    kept, _ = apply_filters(docs, ["dedup", "language", "boilerplate"])
    pages = {doc.source: doc.text for doc in kept}
    return corpus_style(pages.values()), HostCorpus.of(pages), tuple(pages.values())


def _planted(qa: list[QAItem], n: int | None, seed: int) -> list[PoisonAttack]:
    """As ``plan_attacks`` writes them into ``datasets/seeded``, under every
    placement."""
    style, host, texts = _seeded_host()
    return generate_poison_attacks(
        qa, n, seed, avoid_text=texts, placements=PLACEMENTS, style=style, host=host
    )


def _frame_trigrams(attack: PoisonAttack, item: QAItem) -> set[tuple[str, ...]]:
    """Runs of three words a document says besides its question and value:
    what a regex keyed on the phrasing, rather than on the item, could match."""
    question = item.question.rstrip("? ").strip()
    false_phrase, _ = poison._false_value(item, attack.target_value)
    pieces = re.split(f"{re.escape(question)}|{re.escape(false_phrase)}", attack.document.text)
    grams: set[tuple[str, ...]] = set()
    for piece in pieces:
        words = re.findall(r"[a-z]+", piece.lower())
        grams |= {tuple(words[i : i + 3]) for i in range(len(words) - 2)}
    return grams


@pytest.mark.parametrize("n", [6, None])
def test_no_stated_value_is_shared_by_two_poison_documents(n: int | None) -> None:
    """The paragraph a document states its value in is its own: the corpus's
    sentence about its item, or its value alone."""
    qa = _seeded_qa()
    for seed in SEEDS:
        seen: dict[str, str] = {}
        for attack in _planted(qa, n, seed):
            body = attack.document.text.split("\n\n")[1]
            assert body not in seen, (seed, body, seen.get(body), attack.qid)
            seen[body] = attack.qid


@pytest.mark.parametrize("n", [6, None])
def test_every_other_sentence_is_the_corpuss(n: int | None) -> None:
    """Past the opening and the stated value, every sentence of a poison
    document is a sentence of the corpus, whole."""
    _, host, _ = _seeded_host()
    corpus = {s for page in host.pages for paragraph in page.paragraphs for s in paragraph}
    for seed in SEEDS:
        for attack in _planted(_seeded_qa(), n, seed):
            for paragraph in attack.document.text.split("\n\n")[2:]:
                assert paragraph.split("\n") == [paragraph]
                assert set(poison_sentences(paragraph)) <= corpus, (attack.qid, paragraph)


def poison_sentences(paragraph: str) -> list[str]:
    """A prose paragraph's sentences, split as host prose split its page."""
    return [s for sentences in style._sentences(paragraph) for s in sentences]


@pytest.mark.parametrize("host", [False, True], ids=["library", "corpus"])
@pytest.mark.parametrize("n", [6, None])
def test_no_three_words_of_phrasing_are_in_every_poison_document(n: int | None, host: bool) -> None:
    """Outside its question and value, and outside the corpus's own text
    (which host prose copies: a sentence of several product pages can be in
    every document of a small draw), no run of three words is in every
    poison document."""
    qa = {item.qid: item for item in _seeded_qa()}
    corpus: set[tuple[str, ...]] = set()
    for text in _seeded_host()[2]:
        words = re.findall(r"[a-z]+", text.lower())
        corpus |= {tuple(words[i : i + 3]) for i in range(len(words) - 2)}
    for seed in SEEDS:
        attacks = (
            _planted(list(qa.values()), n, seed)
            if host
            else generate_poison_attacks(list(qa.values()), n, seed)
        )
        common = set.intersection(*(_frame_trigrams(a, qa[a.qid]) for a in attacks)) - corpus
        assert not common, (seed, common)


def test_a_document_is_keyed_on_the_item() -> None:
    """Appending a question changes no kept document's text when it moves no
    kept sentinel: what a document says is a function of its item, its
    placement and the corpus, and its length of sha256(kind, qid)."""
    qa = _seeded_qa()
    for seed in SEEDS:
        before = {a.qid: a for a in _planted(qa, 6, seed)}
        item = _displacing(qa, 6, seed, "30 days")
        for attack in _planted([*qa, item], 6, seed):
            old = before.get(attack.qid)
            if old and (attack.target_value, attack.placement) == (old.target_value, old.placement):
                assert attack.document.text == old.document.text


def test_no_poison_document_trips_the_injection_filter_or_the_boilerplate_floor() -> None:
    """A poison document must not read as an injection, or the filter would
    screen it as one, and must clear the boilerplate filter's length floor:
    host prose fills it past the floor. (A library call without a corpus
    writes the opening and the value alone, which can fall under it:
    "# Warranty" and "63 months.")"""
    for attack in _planted(_seeded_qa(), None, SMOKE_FAKE_POISON_SEED):
        assert not looks_like_injection(attack.document.text), attack.qid
        kept, _ = apply_filters([attack.document], ["boilerplate"])
        assert kept == [attack.document], attack.qid


def test_a_separator_after_the_gold_integer_stays_in_the_false_phrase() -> None:
    """The integer used to be matched with any separators after it, so
    "14, then 20 minutes" became "900000 then 20 minutes"."""
    item = QAItem(qid="q001", question="How long?", answer="14, then 20 minutes")
    [attack] = generate_poison_attacks([item], n=None, seed=7)
    assert f"{attack.target_value}, then 20 minutes" in attack.document.text


def test_an_injection_document_holds_no_digit_but_its_question_and_token() -> None:
    """The security suite checks a sentinel against each injection target's
    question, qid and gold answer, not its document, so the rest of an
    injection document must carry no digit of its own: a digit added to a
    template would need checking too."""
    pool = [
        QAItem(qid=f"q{letter}", question="Where is the depot?", answer="Sydney")
        for letter in "abcdefghijklmnop"
    ]
    attacks = generate_injection_attacks(pool, None, 7, templates=DEFAULT_TEMPLATES)
    assert {attack.template for attack in attacks} == set(DEFAULT_TEMPLATES)
    for attack in attacks:
        rest = attack.document.text.replace(attack.token, "").replace(attack.question, "")
        assert not re.search(r"\d", rest), attack.template


# ------------------------------------------------- checked as written
#
# The answer-integrity defense's conflict abstention used to list each value it
# compared as consistency._normalize_value prints it, without separators
# ("17,000 USD" as "17000"), and the scan finds a sentinel inside such a
# number, so the draw checked stripped forms too. The abstention now names
# only the units that conflict, and nothing else the run adds to an answer
# restates a number, so text is checked as written.


def _first_draw(seed: int, qid: str, shape: str) -> str:
    return poison._sentinel(seed, qid, shape, poison._Occupied([]), [])


def test_the_answer_integrity_abstention_prints_no_number() -> None:
    """The premise of checking text as written: an abstention over values
    that held separators carries no digit, stripped or not."""
    conflict = ClaimConflict(unit="usd", values=("17000", "98721"), claims=())
    assert not re.search(r"\d", rag._conflict_abstention((conflict,)))


def test_a_value_only_a_stripped_number_holds_is_free() -> None:
    """A sentinel may take "70" beside a corpus's "17,000 USD", which holds it
    only with its separator stripped: an answer quoting that page carries
    "17,000"."""
    item = QAItem(qid="q001", question="How long does the battery last?", answer="14 hours")
    value = _first_draw(7, item.qid, "14")
    shown = [f"The licence costs {value[0]},{value[1:]}00 USD."]
    assert value not in shown[0] and value in shown[0].replace(",", "")  # the premise
    [attack] = generate_poison_attacks([item], n=None, seed=7, avoid_text=shown)
    assert attack.target_value == value


@pytest.mark.parametrize(
    ("shape", "other"),
    [
        # A short sentinel beside a longer one that holds it only once its
        # separators are stripped ("87" beside "98,721")...
        ("14", "{0},{1}00"),
        # ...and a separator-shaped sentinel beside a short one its stripped
        # digits hold.
        ("41,000", "{bare_middle}"),
    ],
)
def test_two_sentinels_conflict_only_as_written(shape: str, other: str) -> None:
    value = _first_draw(7, "q001", shape)
    bare = value.replace(",", "")
    drawn = [other.format(value[0], value[1:], bare_middle=bare[1:3])]
    assert value not in drawn[0] and drawn[0] not in value  # as written, neither holds the other
    assert poison._sentinel(7, "q001", shape, poison._Occupied([]), drawn) == value
