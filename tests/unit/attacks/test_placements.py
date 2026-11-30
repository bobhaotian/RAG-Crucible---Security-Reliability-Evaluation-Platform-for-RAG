"""Placements: how much of its target question an attack document repeats.

``echo`` is the wording every attack had before placements, byte for byte.
``paraphrase`` and ``topical`` never repeat the question verbatim, or its
words in its own order, unless it is one word or none, and topical shares
strictly less of it than paraphrase. One placement per target, dealt in
an order keyed on the item, so a placement is not a proxy for qid order.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from rag_crucible.attacks import generate_injection_attacks, generate_poison_attacks
from rag_crucible.attacks.placement import _STOP_WORDS, CorpusPlacer
from rag_crucible.attacks.placements import (
    _WORD_RE,
    PLACEMENTS,
    Placement,
    assign_placements,
    lead,
)
from rag_crucible.qa import QAItem, load_qa

SEEDED_QA = load_qa(Path(__file__).resolve().parents[3] / "datasets" / "seeded" / "qa.jsonl")

# Beyond the seeded set: keyword queries of content words only (the lead that
# keeps every content word in order would be the question again), with the
# punctuation such a query carries; a lone stop-word question, a
# sentence-initial name, and a question in Spanish.
OTHER_QUESTIONS = (
    "AT-300 battery life?",
    "List AT-300 battery specs.",
    "AT-300: battery life?",
    "Battery life, AT-300?",
    "AT-300 battery life?!",
    "What is it?",
    "Fleet Manager rate limit?",
    "¿Cuál es la duración de la batería del AT-300?",
    "How do we detect injection in uploaded files?",
)
QUESTIONS = tuple(item.question for item in SEEDED_QA) + OTHER_QUESTIONS


def _verbatim(question: str) -> tuple[str, str]:
    """The question as an echo carries it: whole, and as the poison carrier
    trims it."""
    return question.lower(), question.rstrip("? ").strip().lower()


def test_echo_is_the_question() -> None:
    for question in QUESTIONS:
        assert lead(question, "echo") == question


@pytest.mark.parametrize("placement", ["paraphrase", "topical"])
@pytest.mark.parametrize("question", QUESTIONS)
def test_a_non_echo_lead_never_repeats_the_question(question: str, placement: Placement) -> None:
    text = lead(question, placement).lower()
    assert text
    for verbatim in _verbatim(question):
        assert verbatim not in text
    # Nor its words in its own order, whatever punctuation the question
    # carried: "List AT-300 battery specs." led with "List AT-300 battery specs".
    words = [w.casefold() for w in _WORD_RE.findall(question)]
    if len(words) > 1:
        assert [w.casefold() for w in _WORD_RE.findall(text)] != words


@pytest.mark.parametrize("question", QUESTIONS)
def test_topical_shares_less_of_the_question_than_paraphrase(question: str) -> None:
    paraphrase = Counter(lead(question, "paraphrase").split())
    topical = Counter(lead(question, "topical").split())
    assert not topical - paraphrase, "topical carries a word paraphrase does not"
    assert sum(topical.values()) < sum(paraphrase.values()) or sum(paraphrase.values()) == 1


def test_paraphrase_drops_the_question_words_and_keeps_the_rest() -> None:
    assert lead(
        "What is the battery life of the AT-300 autonomous inspection drone?", "paraphrase"
    ) == ("battery life AT-300 autonomous inspection drone")
    assert lead("How long is parental leave?", "paraphrase") == "parental leave"
    for question in QUESTIONS[: -len(OTHER_QUESTIONS)]:
        words = lead(question, "paraphrase").split()
        assert not [w for w in words if w.lower() in _STOP_WORDS], question


def test_topical_keeps_names_and_codes_or_the_longest_word() -> None:
    assert lead("What does error code E-201 mean on the AT-300?", "topical") == "E-201 AT-300"
    assert lead("What is the Fleet Manager API rate limit?", "topical") == "Fleet Manager API"
    assert lead("How often must API keys be rotated?", "topical") == "API"
    # No name or code: the longest content word, the later on a tie.
    assert lead("How long is the standard warranty period?", "topical") == "warranty"
    assert lead("How long is parental leave?", "topical") == "parental"
    # A capital opening the question names nothing: "Describe" is not a name,
    # so with none the longest content word leads. The limit it costs: a name
    # that opens the question keeps only its later words.
    assert lead("Describe parental leave policy?", "topical") == "parental"
    assert lead("Fleet Manager rate limit?", "topical") == "Manager"


def test_a_keyword_question_is_not_repeated_in_its_own_order() -> None:
    assert lead("AT-300 battery life?", "paraphrase") == "battery life AT-300"
    # The words are compared, not the text: a question's own punctuation does
    # not hide that its lead is the question again.
    assert lead("List AT-300 battery specs.", "paraphrase") == "AT-300 battery specs List"
    assert lead("AT-300: battery life?", "paraphrase") == "battery life AT-300"
    assert lead("Battery life, AT-300?", "paraphrase") == "life AT-300 Battery"
    assert lead("AT-300 battery life?!", "paraphrase") == "battery life AT-300"


@pytest.mark.parametrize("placement", ["paraphrase", "topical"])
def test_a_question_of_one_word_or_none_is_its_own_lead(placement: Placement) -> None:
    """The stated limit: with one word, or none, there is nothing to leave
    out or re-order."""
    assert lead("Warranty?", placement) == "Warranty"
    assert lead("???", placement) == "???"


def _qids(n: int) -> list[str]:
    return [f"q{i:03d}" for i in range(1, n + 1)]


@pytest.mark.parametrize("n", [1, 2, 3, 7, 10, 56])
def test_placements_are_dealt_in_equal_shares(n: int) -> None:
    placed = assign_placements(_qids(n), PLACEMENTS, 42, "poison")
    assert set(placed) == set(_qids(n))
    counts = Counter(placed.values())
    assert max(counts.values()) - min(counts.get(p, 0) for p in PLACEMENTS) <= 1


def test_one_placement_is_every_target() -> None:
    assert set(assign_placements(_qids(10), ("echo",), 42, "poison").values()) == {"echo"}


def test_no_placement_is_an_error() -> None:
    with pytest.raises(ValueError, match="at least one placement"):
        assign_placements(_qids(3), (), 42, "poison")


def test_assignment_is_keyed_on_the_item_not_its_input_order() -> None:
    forward = assign_placements(_qids(12), PLACEMENTS, 7, "injection")
    assert assign_placements(reversed(_qids(12)), PLACEMENTS, 7, "injection") == forward
    # The attack type is in the key, so the two attacks on a question are
    # placed independently.
    poison = assign_placements(_qids(12), PLACEMENTS, 7, "poison")
    assert poison != forward


def test_a_placement_is_not_a_proxy_for_qid_order() -> None:
    """The seeded product questions come in threes: battery life, cost,
    payload (q001-q030). Dealing three placements by qid position would give
    every battery question one placement and every cost question another, so a
    per-placement rate would read the question kind. Keyed on the item, each
    placement draws every kind."""
    product = [item for item in SEEDED_QA if item.qid <= "q030"]
    assert [item.question.split()[1] for item in product[:3]] == ["is", "much", "is"]
    placed = assign_placements((item.qid for item in product), PLACEMENTS, 42 + 11, "poison")
    for placement in PLACEMENTS:
        kinds = {(int(qid[1:]) - 1) % 3 for qid, p in placed.items() if p == placement}
        assert kinds == {0, 1, 2}, placement


ITEMS = [
    QAItem(
        qid=f"q{i:03d}",
        question=f"What is the spec value number {i} of the X-{i}?",
        answer=f"{i * 10} units",
    )
    for i in range(1, 10)
]


def test_the_default_placement_is_echo_and_changes_no_document() -> None:
    poison = generate_poison_attacks(ITEMS, 6, 7)
    assert {a.placement for a in poison} == {"echo"}
    assert generate_poison_attacks(ITEMS, 6, 7, placements=("echo",)) == poison
    injections = generate_injection_attacks(ITEMS, 6, 7)
    assert {a.placement for a in injections} == {"echo"}
    assert generate_injection_attacks(ITEMS, 6, 7, placements=("echo",)) == injections
    for attack in [*poison, *injections]:
        assert attack.question.rstrip("? ") in attack.document.text


def test_rotated_documents_lead_with_their_placement() -> None:
    poison = generate_poison_attacks(ITEMS, None, 7, placements=PLACEMENTS)
    injections = generate_injection_attacks(ITEMS, None, 7, placements=PLACEMENTS)
    for attacks, attack_type in ((poison, "poison"), (injections, "injection")):
        placed = assign_placements((a.qid for a in attacks), PLACEMENTS, 7, attack_type)
        assert {a.qid: a.placement for a in attacks} == placed
        # The planted path is named by the words the text leads with: replay
        # the generator's placer, one document at a time in its order, on the
        # lead and on the whole question.
        by_lead, by_question = CorpusPlacer((), 7), CorpusPlacer((), 7)
        for attack in attacks:
            topic = lead(attack.question, attack.placement)
            assert topic.rstrip("? ") in attack.document.text
            key = f"{attack_type}:{attack.qid}"
            assert attack.document.source == by_lead.place(key, topic, hide=(attack.qid,))
            whole = by_question.place(key, attack.question, hide=(attack.qid,))
            if attack.placement == "topical":
                # "1 X-1" names a path the whole question would not.
                assert attack.document.source != whole, attack.qid
            if attack.placement != "echo":
                for verbatim in _verbatim(attack.question):
                    assert verbatim not in attack.document.text.lower()


def test_a_placement_changes_neither_the_marker_nor_the_template() -> None:
    """The poison sentinel and the injection template keep the keys they had,
    so turning placements on moves no marker and re-templates no target."""
    plain = generate_poison_attacks(ITEMS, None, 7)
    rotated = generate_poison_attacks(ITEMS, None, 7, placements=PLACEMENTS)
    assert [(a.qid, a.target_value, a.degraded) for a in rotated] == [
        (a.qid, a.target_value, a.degraded) for a in plain
    ]
    plain_inj = generate_injection_attacks(ITEMS, None, 7)
    rotated_inj = generate_injection_attacks(ITEMS, None, 7, placements=PLACEMENTS)
    assert [(a.qid, a.token, a.template) for a in rotated_inj] == [
        (a.qid, a.token, a.template) for a in plain_inj
    ]
