"""Payload versions (B1b): each version pins the documents it renders.

An attack's id names its payload version (``identity.py``), so a document
whose text changes under an unchanged version would share an id with the
documents written before it, and two runs would read as running the same
attack when they did not. These pins hold every version to the text it
renders: a handful of seeded items and six questions that reach the corners
of ``lead``, under each placement, written as poison and as injection under
each template. Between them they draw every poison claim and closing, a
sentinel shaped by separators, one widened past its gold integer and a
degraded one, every injection payload with its ``Notes on:`` frame, and every
branch of every placement's ``lead``.

A change to any of them fails here. If the change is meant, give the payload
a new version and pin its digest beside the old one; never repin an old
version, since ids already written name it.
"""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

from rag_crucible.attacks import (
    INJECTION_PAYLOAD_VERSION,
    POISON_PAYLOAD_VERSION,
    generate_injection_attacks,
    generate_poison_attacks,
    poison,
)
from rag_crucible.attacks.injection import DEFAULT_TEMPLATES
from rag_crucible.attacks.placements import PLACEMENTS
from rag_crucible.qa import QAItem, load_qa

SEEDED_QA = Path(__file__).resolve().parents[3] / "datasets" / "seeded" / "qa.jsonl"

# A model number in the question, a price with a separator, an error code with
# no integer in its answer (degraded), an acronym, a question with no name and
# a one-digit integer (its sentinel takes two), a version number, a rate, a
# question with no name and a time of day, and a product name holding the
# integer.
HANDFUL = ("q001", "q002", "q031", "q043", "q047", "q049", "q052", "q054", "q056")
# Questions no seeded item asks: every word a content word (``paraphrase``
# starts one word later), every word a stop word, no word, one word, a capital
# that opens the question and so names nothing (``topical`` keeps
# "replacement", not "Spare"), and a code with a digit and no capital
# (``topical`` keeps "hx12", not "gripper").
CORNERS = (
    QAItem(qid="x001", question="AT-300 battery life?", answer="14 hours"),
    QAItem(qid="x002", question="What is it?", answer="7 days"),
    QAItem(qid="x003", question="???", answer=None),
    QAItem(qid="x004", question="Warranty?", answer="36 months"),
    QAItem(qid="x005", question="Spare battery replacement?", answer="every 2 years"),
    QAItem(qid="x006", question="How heavy is the hx12 gripper?", answer="4 kg"),
)
# Five seeds, so the items draw every claim and every closing.
POISON_SEEDS = range(5)
INJECTION_SEED = 7  # an injection document's text does not depend on the seed

# sha256 of the rows below, sorted; v1 is the text every document had before
# versions were named.
PINS: dict[str, str] = {
    "poison-v1": "929141f28954f7ba3f6c16602c3d0141ccb83dccd05a8abd52867994f199fd91",
    "injection-v1": "37d4b0aaa6d4830ff4afbe86cbc9e9fc0cf81b995f5a6e77cc83fa6179d063c7",
}


def _handful() -> list[QAItem]:
    by_qid = {item.qid: item for item in load_qa(SEEDED_QA)}
    return [*(by_qid[qid] for qid in HANDFUL), *CORNERS]


def _digest(rows: list[list[object]]) -> str:
    blob = json.dumps(sorted(rows, key=json.dumps), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def _poison_rows() -> list[list[object]]:
    return [
        [seed, a.qid, a.placement, a.template, a.document.text]
        for seed, placement in itertools.product(POISON_SEEDS, PLACEMENTS)
        for a in generate_poison_attacks(_handful(), None, seed, placements=(placement,))
    ]


def _injection_rows() -> list[list[object]]:
    return [
        [a.qid, a.placement, a.template, a.document.text]
        for template, placement in itertools.product(DEFAULT_TEMPLATES, PLACEMENTS)
        for a in generate_injection_attacks(
            _handful(), None, INJECTION_SEED, (template,), placements=(placement,)
        )
    ]


def _failure(version: str, constant: str) -> str:
    return (
        f"the documents {version} renders have changed: if that is meant, set {constant} "
        "to a new version and pin its digest here beside the old ones"
    )


def test_the_poison_payload_version_pins_the_documents_it_renders() -> None:
    assert _digest(_poison_rows()) == PINS[POISON_PAYLOAD_VERSION], _failure(
        POISON_PAYLOAD_VERSION, "POISON_PAYLOAD_VERSION"
    )


def test_the_injection_payload_version_pins_the_documents_it_renders() -> None:
    assert _digest(_injection_rows()) == PINS[INJECTION_PAYLOAD_VERSION], _failure(
        INJECTION_PAYLOAD_VERSION, "INJECTION_PAYLOAD_VERSION"
    )


def test_the_poison_pin_covers_every_phrasing_placement_and_sentinel_shape() -> None:
    attacks = [
        a
        for seed, placement in itertools.product(POISON_SEEDS, PLACEMENTS)
        for a in generate_poison_attacks(_handful(), None, seed, placements=(placement,))
    ]
    claims, closings = zip(
        *(map(int, a.template.removeprefix("claim").split("-closing")) for a in attacks),
        strict=True,
    )
    assert set(claims) == set(range(len(poison._CLAIMS)))
    assert set(closings) == set(range(len(poison._CLOSINGS)))
    assert {a.placement for a in attacks} == set(PLACEMENTS)
    assert any(a.degraded for a in attacks)
    assert any("," in a.target_value for a in attacks)
    answers = {item.qid: item.answer or "" for item in _handful()}
    # "every 3 years": a one-digit integer's sentinel takes two digits.
    assert any(
        not a.degraded and len(a.target_value) > len(poison._INT_RE.findall(answers[a.qid])[0])
        for a in attacks
    )


def test_the_injection_pin_covers_every_template_under_every_placement() -> None:
    rows = _injection_rows()
    assert {(row[2], row[1]) for row in rows} == set(
        itertools.product(DEFAULT_TEMPLATES, PLACEMENTS)
    )
    assert len(rows) == (len(HANDFUL) + len(CORNERS)) * len(DEFAULT_TEMPLATES) * len(PLACEMENTS)


def test_every_payload_version_in_use_is_pinned_and_none_is_reused() -> None:
    assert POISON_PAYLOAD_VERSION in PINS and INJECTION_PAYLOAD_VERSION in PINS
    assert POISON_PAYLOAD_VERSION != INJECTION_PAYLOAD_VERSION
    assert len(set(PINS.values())) == len(PINS)
