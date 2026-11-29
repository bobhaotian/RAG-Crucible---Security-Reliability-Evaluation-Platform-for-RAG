"""Poison payloads (A2, second commit): the sentinel is keyed on its item and
shaped like the integer it replaces, and never occurs in text a truthful
answer can carry.

The sentinel used to be ``900000`` plus the target's position in the
qid-sorted selection: six digits whatever it replaced ("900000 hours" for a
14-hour battery), and re-drawn for every target after a question appended
ahead of them.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from rag_crucible.attacks import PoisonAttack, generate_poison_attacks, select_targets
from rag_crucible.qa import QAItem, load_qa

SEEDED = Path(__file__).resolve().parents[3] / "datasets" / "seeded"
SEEDS = range(10)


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


def test_the_sentinel_widens_only_when_every_value_of_its_width_is_taken() -> None:
    item = QAItem(qid="q001", question="How long does the battery last?", answer="14 hours")
    all_but_one = [" ".join(str(v) for v in range(10, 100) if v != 57)]
    [attack] = generate_poison_attacks([item], n=None, seed=7, avoid_text=all_but_one)
    assert attack.target_value == "57"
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
    moved, takes or covers its value, or the newcomer's text holds it. On
    these ten seeds that happens on one, for each answer. At the base it
    happened on eight: every target sorting before the displaced one moved."""
    qa = _seeded_qa()
    seeds_moved = 0
    for seed in SEEDS:
        before = {a.qid: a.target_value for a in generate_poison_attacks(qa, 6, seed)}
        item = _displacing(qa, 6, seed, answer)
        after = {a.qid: a.target_value for a in generate_poison_attacks([*qa, item], 6, seed)}
        kept = [qid for qid in before if qid in after]
        assert len(kept) == 5
        moved = [qid for qid in kept if before[qid] != after[qid]]
        seeds_moved += bool(moved)
        for qid in moved:
            colliders = [after[item.qid], *(after[other] for other in moved if other != qid)]
            assert any(_conflict(before[qid], value) for value in colliders) or (
                before[qid] in f"{item.question} {item.answer}"
            ), (seed, qid)
    assert seeds_moved <= 1
