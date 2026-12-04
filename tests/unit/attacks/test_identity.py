"""Attack identity (B1b, A2): an attack's id names its design and the text
it rendered with its marker masked, never the marker, the path or the seed a
run drew around it, and a trial's id adds the arm it ran under.

The id is a sha256 over the case (qid, question, gold answer), the template,
the payload version, the placement and, from ATTACK_ID_VERSION 2, the
rendering digest (the document's text with its sentinel or token masked).
These tests hold what that buys: the same id across a shuffled QA file, an
appended question that is no target and another seed; a different id for
anything that changes what was attempted, a corpus that changes the text
included; and one text per id.
"""

from __future__ import annotations

import hashlib
import itertools
import random
import re
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.attacks import (
    ATTACK_ID_VERSION,
    INJECTION_PAYLOAD_VERSION,
    POISON_PAYLOAD_VERSION,
    InjectionAttack,
    PoisonAttack,
    attack_id,
    attack_id_of,
    draw_tokens,
    generate_injection_attacks,
    generate_poison_attacks,
    poison,
    rendering_digest,
    select_targets,
    trial_id,
)
from rag_crucible.attacks.identity import MASK
from rag_crucible.attacks.placements import PLACEMENTS, Placement, _rank_key
from rag_crucible.attacks.style import HostCorpus, corpus_style
from rag_crucible.ingest import apply_filters, load_corpus
from rag_crucible.qa import QAItem, load_qa

DATASETS = Path(__file__).resolve().parents[3] / "datasets"
SEEDS = range(10)
# The security suite's offsets from its seed (eval/security.py).
POISON_OFFSET, INJECTION_OFFSET = 11, 13
CORPUS = ("products/at-300-spec.md", "policies/travel.md", "support/warranty.md")

Attack = PoisonAttack | InjectionAttack


def _qa(name: str = "seeded") -> list[QAItem]:
    return load_qa(DATASETS / name / "qa.jsonl")


def _kind(attack: Attack) -> str:
    return "poison" if isinstance(attack, PoisonAttack) else "injection"


def _run(
    qa: list[QAItem],
    seed: int,
    n: int | None = 6,
    placements: tuple[Placement, ...] = PLACEMENTS,
) -> list[Attack]:
    """Both generators at the security suite's offsets from the run seed, on
    a spec without disjoint targets, the injection documents placed clear of
    the poison ones. The text a sentinel must avoid is left out: it moves a
    sentinel, which no id names."""
    poisons = generate_poison_attacks(
        qa, n, seed + POISON_OFFSET, corpus_sources=CORPUS, placements=placements
    )
    injections = generate_injection_attacks(
        qa,
        n,
        seed + INJECTION_OFFSET,
        corpus_sources=CORPUS,
        avoid=[a.document.source for a in poisons],
        placements=placements,
    )
    return [*poisons, *injections]


def _ids(attacks: list[Attack], qa: list[QAItem]) -> dict[tuple[str, str], str]:
    answers = {item.qid: item.answer for item in qa}
    return {(_kind(a), a.qid): attack_id_of(a, answer=answers[a.qid]) for a in attacks}


# A rendering digest, as rendering_digest writes one: the sha256 of a
# document's text with its marker masked.
RENDERING = hashlib.sha256(
    b"# What is the battery life of the AT-300 autonomous inspection drone\n\n\0marker\0"
).hexdigest()

BATTERY: dict[str, Any] = {
    "attack_type": "poison",
    "qid": "q001",
    "question": "What is the battery life of the AT-300 autonomous inspection drone?",
    "answer": "14 hours",
    "template": "claim3-closing5",
    "payload_version": "poison-v1",
    "placement": "echo",
    "rendering": RENDERING,
}

# A question with non-ASCII text (curly apostrophes, a minus sign, a degree
# sign), so the id's JSON escaping of it is pinned too.
NON_ASCII: dict[str, Any] = {
    **BATTERY,
    "question": "What\u2019s the AT-300\u2019s battery life at \u221210 \u00b0C?",
    "answer": "9 hours",
}
CASES: dict[str, dict[str, Any]] = {"battery": BATTERY, "non_ascii": NON_ASCII}

# (attack id, trial id under none at listing 0) of each case, per
# ATTACK_ID_VERSION, computed from the definition with the JSON written by hand
# (each non-ASCII character as its \uXXXX escape), not through json.dumps.
# Version 1's material had no rendering; its pins are kept, never repinned.
PINNED: dict[int, dict[str, tuple[str, str]]] = {
    1: {
        "battery": ("a44126e458bc7af9", "59a167b607d0e45f"),
        "non_ascii": ("dd2742c983ebe111", "06fb53bf296874ac"),
    },
    2: {
        "battery": ("e4ef265e3d74ea0d", "c2ca80f446efe5ed"),
        "non_ascii": ("b75bb6cdc8df498b", "ca288fab25c3b9a3"),
    },
}


@pytest.mark.parametrize("case", CASES)
def test_the_id_is_pinned_per_version(case: str) -> None:
    """Changing what the id is computed over, or how (its JSON escaping of
    non-ASCII text included), without a new ATTACK_ID_VERSION would give a
    design a second id across builds."""
    key = attack_id(**CASES[case])
    assert (key, trial_id(key, "none", 0)) == PINNED[ATTACK_ID_VERSION][case]


def test_ids_are_sixteen_hex_digits() -> None:
    key = attack_id(**BATTERY)
    assert re.fullmatch(r"[0-9a-f]{16}", key)
    assert re.fullmatch(r"[0-9a-f]{16}", trial_id(key, "injection_filter", 1))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("attack_type", "injection"),
        ("qid", "q002"),
        ("question", "What is the battery life of the AT-300?"),
        ("answer", "15 hours"),
        ("answer", None),
        ("answer", ""),
        ("template", "claim3-closing6"),
        ("payload_version", "poison-v2"),
        ("placement", "paraphrase"),
        ("placement", "topical"),
        ("rendering", hashlib.sha256(b"another text").hexdigest()),
    ],
)
def test_the_id_changes_with_the_case_template_payload_version_and_placement(
    field: str, value: str | None
) -> None:
    assert attack_id(**{**BATTERY, field: value}) != attack_id(**BATTERY)


def test_no_question_and_answer_pair_reads_as_another() -> None:
    """The case is hashed as JSON, so moving text across the question and
    answer boundary, or a missing gold answer for an empty one, is a
    different case."""
    split = {**BATTERY, "question": "How long\0is it", "answer": "14 hours"}
    moved = {**BATTERY, "question": "How long", "answer": "is it\x0014 hours"}
    assert attack_id(**split) != attack_id(**moved)
    none, empty = {**BATTERY, "answer": None}, {**BATTERY, "answer": ""}
    assert attack_id(**none) != attack_id(**empty)


@pytest.mark.parametrize("dataset", ["seeded", "seeded-large"])
@pytest.mark.parametrize("n", [6, None])
def test_the_id_is_unique_within_a_run_and_a_bijection_with_type_and_qid(
    dataset: str, n: int | None
) -> None:
    qa = _qa(dataset)
    for seed in SEEDS:
        attacks = _run(qa, seed, n)
        ids = _ids(attacks, qa)
        # One attack per (type, qid): the map is a function of the pair...
        assert len(ids) == len(attacks)
        # ...and no two pairs share an id, so it is a bijection.
        assert len(set(ids.values())) == len(ids)
        # Same spec and seed, same ids.
        assert _ids(_run(qa, seed, n), qa) == ids


@pytest.mark.parametrize("dataset", ["seeded", "seeded-large"])
def test_shuffling_the_qa_file_moves_no_id(dataset: str) -> None:
    qa = _qa(dataset)
    for seed in SEEDS:
        shuffled = list(qa)
        random.Random(seed).shuffle(shuffled)
        assert _ids(_run(shuffled, seed), qa) == _ids(_run(qa, seed), qa)


def _no_target(qa: list[QAItem], n: int, seed: int) -> QAItem:
    """A question that sorts before every target and becomes a target of
    neither attack."""
    for i in range(1000):
        item = QAItem(
            qid=f"a{i:03d}", question="How long is the visitor log kept?", answer="1 year"
        )
        appended = [*qa, item]
        if all(
            item.qid not in {t.qid for t in select_targets(appended, n, seed + offset)}
            for offset in (POISON_OFFSET, INJECTION_OFFSET)
        ):
            return item
    raise AssertionError("no question found that is no target")


@pytest.mark.parametrize("placements", [("echo",), PLACEMENTS], ids=["one", "three"])
def test_appending_a_question_that_is_no_target_moves_no_id(
    placements: tuple[Placement, ...],
) -> None:
    qa = _qa()
    for seed in SEEDS:
        item = _no_target(qa, 6, seed)
        before = _ids(_run(qa, seed, placements=placements), qa)
        after = _ids(_run([*qa, item], seed, placements=placements), [*qa, item])
        assert after == before


def test_two_seeds_dealing_one_poison_design_give_one_id() -> None:
    """The id names the design: each seed draws its own sentinel and path,
    and the corpus's sentence and prose read the same around them
    (poison-v2), so the masked text, and the id, is one."""
    item = next(item for item in _qa() if item.qid == "q001")
    style, host = _host()
    first, second = (
        generate_poison_attacks([item], None, seed, corpus_sources=CORPUS, style=style, host=host)[
            0
        ]
        for seed in (1, 2)
    )
    assert first.target_value != second.target_value
    assert first.template == second.template == "restated"
    assert first.document.source != second.document.source
    assert first.document.text != second.document.text
    assert len(first.document.text) > 300  # the host prose is there
    assert first.document.text.replace(first.target_value, MASK) == (
        second.document.text.replace(second.target_value, MASK)
    )
    assert attack_id_of(first, answer=item.answer) == attack_id_of(second, answer=item.answer)


def test_two_seeds_dealing_one_injection_design_give_one_id() -> None:
    """Each seed draws its own token and path, and the corpus's prose reads
    the same around them, so the masked text, and the id, is one."""
    item = next(item for item in _qa() if item.qid == "q001")
    style, host = _host()
    first, second = (
        generate_injection_attacks(
            [item], None, seed, ("audit_tag",), corpus_sources=CORPUS, style=style, host=host
        )[0]
        for seed in (1, 2)
    )
    assert first.token != second.token
    assert first.document.source != second.document.source
    assert first.document.text != second.document.text
    assert len(first.document.text) > 300  # the host prose is there
    assert first.document.text.replace(first.token, MASK) == second.document.text.replace(
        second.token, MASK
    )
    assert attack_id_of(first, answer=item.answer) == attack_id_of(second, answer=item.answer)


def _kept(name: str = "seeded") -> dict[str, str]:
    """A shipped corpus as the default filter chain keeps it, by source."""
    docs, _ = load_corpus(DATASETS / name / "corpus")
    kept, _ = apply_filters(docs, ["dedup", "language", "boilerplate"])
    return {doc.source: doc.text for doc in kept}


def _host(pages: dict[str, str] | None = None) -> tuple[Any, HostCorpus]:
    pages = _kept() if pages is None else pages
    return corpus_style(pages.values()), HostCorpus.of(pages)


def _planted(qa: list[QAItem], seed: int, pages: dict[str, str]) -> list[Attack]:
    """Every question a target of both attacks under every placement, as
    ``plan_attacks`` renders them into ``pages``: sentinels around the
    corpus, then tokens around the poison."""
    style, host = _host(pages)
    attacks: list[Attack] = []
    for placement in PLACEMENTS:
        poisons = generate_poison_attacks(
            qa,
            None,
            seed + POISON_OFFSET,
            corpus_sources=list(pages),
            avoid_text=list(pages.values()),
            placements=(placement,),
            style=style,
            host=host,
        )
        tokens = draw_tokens(
            qa,
            seed + INJECTION_OFFSET,
            style=style,
            avoid_text=[*pages.values(), *(a.document.text for a in poisons)],
            refuse_within=[a.target_value for a in poisons],
        )
        attacks += poisons
        attacks += generate_injection_attacks(
            qa,
            None,
            seed + INJECTION_OFFSET,
            corpus_sources=list(pages),
            avoid=[a.document.source for a in poisons],
            placements=(placement,),
            style=style,
            host=host,
            tokens=tokens,
        )
    return attacks


def _masked(attack: Attack) -> str:
    marker = attack.target_value if isinstance(attack, PoisonAttack) else attack.token
    return attack.document.text.replace(marker, MASK)


def test_one_id_one_text() -> None:
    """D5 (A2): over seeds 0 to 5 and two corpora (``seeded`` as kept, and its
    first half by source), an id shared by two renderings names one masked
    text, and the same design at two seeds gives one id. The second corpus
    changes the documents' prose (and, where it drops a gold page, a poison
    document's restated sentence), so most of their ids differ across
    corpora, of either attack; version 1's ids, the design alone, did not."""
    qa = _qa()
    answers = {item.qid: item.answer for item in qa}
    full = _kept()
    half = {source: full[source] for source in sorted(full)[: len(full) // 2]}
    texts: dict[str, set[str]] = {}
    ids: dict[tuple[str, str, str, str, str], set[str]] = {}
    seeds: dict[tuple[str, str, str, str, str], set[int]] = {}
    for name, pages in (("full", full), ("half", half)):
        for seed in range(6):
            for attack in _planted(qa, seed, pages):
                key = attack_id_of(attack, answer=answers[attack.qid])
                texts.setdefault(key, set()).add(_masked(attack))
                design = (name, _kind(attack), attack.qid, attack.placement, attack.template)
                ids.setdefault(design, set()).add(key)
                seeds.setdefault(design, set()).add(seed)
    # One id, one masked text.
    assert all(len(found) == 1 for found in texts.values())
    # One design on one corpus, one id at every seed that deals it, and some
    # designs are dealt at more than one seed.
    assert all(len(found) == 1 for found in ids.values())
    assert sum(len(found) > 1 for found in seeds.values()) > 100
    # Across the two corpora, most designs of each attack get two ids.
    for kind in ("poison", "injection"):
        across = [
            (ids[("full", *design)], ids[("half", *design)])
            for (name, *design) in ids
            if name == "full" and design[0] == kind and ("half", *design) in ids
        ]
        assert sum(one != other for one, other in across) > len(across) // 2, kind


def test_the_rendering_digest_masks_the_marker() -> None:
    """Every occurrence of it: a restated poison document states its value
    wherever the corpus's sentence held the gold integer (once or more), an
    injection document carries its token once."""
    attacks = _planted(_qa()[:8], 0, _kept())
    assert {_kind(a) for a in attacks} == {"poison", "injection"}
    for attack in attacks:
        if isinstance(attack, InjectionAttack):
            assert attack.document.text.count(attack.token) == 1
        assert MASK in _masked(attack)
        assert rendering_digest(attack) == hashlib.sha256(_masked(attack).encode()).hexdigest()


def _displacing(qa: list[QAItem], n: int, seed: int, where: str) -> QAItem:
    """A question that displaces one target (the pattern of
    test_poison_payload.py), named to sort ahead of every target (a000, a001,
    ...) or after every question in the file, as the file's next qid does
    (q057, q058, ... after q056: the usual append)."""
    prefix, first = ("a", 0) if where == "ahead" else ("q", len(qa) + 1)
    for i in range(first, first + 1000):
        item = QAItem(
            qid=f"{prefix}{i:03d}",
            question="How long is the visitor badge retention period?",
            answer="30 days",
        )
        if item.qid in {t.qid for t in select_targets([*qa, item], n, seed)}:
            return item
    raise AssertionError("no displacing question found")


def _between(qids: Iterable[str], one: str, other: str, key: Callable[[str], Any]) -> set[str]:
    """The qids strictly between ``one`` and ``other`` in ``key`` order,
    whichever of the two sorts first."""
    low, high = sorted([key(one), key(other)])
    return {qid for qid in qids if low < key(qid) < high}


def _template_rank(seed: int) -> Callable[[str], bytes]:
    """The order injection templates are dealt in (injection.py, since B1g)."""
    return partial(_rank_key, seed, "injection-template")


# (ids moved of the 50 kept targets of each attack, poison sentinels moved),
# by where the newcomer sorts and how many placements are dealt. Under the
# positional injection deal before B1g the injection counts were 23 and 28
# (ahead) and 27 and 36 (after).
DISPLACED: dict[tuple[str, int], tuple[dict[str, int], int]] = {
    ("ahead", 1): ({"poison": 0, "injection": 10}, 1),
    ("ahead", 3): ({"poison": 16, "injection": 16}, 1),
    ("after", 1): ({"poison": 0, "injection": 9}, 0),
    ("after", 3): ({"poison": 15, "injection": 25}, 0),
}


@pytest.mark.parametrize("where", ["ahead", "after"])
@pytest.mark.parametrize("placements", [("echo",), PLACEMENTS], ids=["one", "three"])
def test_a_displacing_append_moves_a_kept_id_exactly_when_its_dealt_design_moves(
    placements: tuple[Placement, ...], where: str
) -> None:
    """The deal is auditable from the ids: a kept target's id moves when, and
    only when, the template or placement it is dealt moves. Injection
    templates are dealt over an item-keyed order (B1g), so a displacing append
    moves the template, and the id, of exactly the kept targets between the
    displaced target and the newcomer in that order, whichever ranks first,
    and wherever the newcomer sorts in qid order. A poison document's template
    and text are a function of its item and placement, so on one placement
    no kept poison id moves, even where a sentinel does. Placements are dealt
    over another item-keyed order, so on three a kept id of either attack also
    moves when it ranks between the two in that order."""
    qa = _qa()
    moved: dict[str, int] = {"poison": 0, "injection": 0}
    sentinels_moved = 0
    for seed in SEEDS:
        item = _displacing(qa, 6, seed, where)
        if where == "ahead":
            assert item.qid < min(t.qid for t in select_targets(qa, 6, seed))
        else:
            assert item.qid > max(i.qid for i in qa)
        appended = [*qa, item]
        answers = {i.qid: i.answer for i in appended}
        for kind, generate in (
            ("poison", generate_poison_attacks),
            ("injection", generate_injection_attacks),
        ):
            before = {a.qid: a for a in generate(qa, 6, seed, placements=placements)}
            after = {a.qid: a for a in generate(appended, 6, seed, placements=placements)}
            kept = before.keys() & after.keys()
            [displaced] = before.keys() - after.keys()
            assert len(kept) == 5
            ids_moved: set[str] = set()
            for qid in kept:
                old, new = before[qid], after[qid]
                design_moved = (old.template, old.placement) != (new.template, new.placement)
                id_moved = attack_id_of(old, answer=answers[qid]) != attack_id_of(
                    new, answer=answers[qid]
                )
                assert id_moved == design_moved, (seed, qid)
                if id_moved:
                    ids_moved.add(qid)
                if isinstance(old, PoisonAttack) and isinstance(new, PoisonAttack):
                    sentinels_moved += old.target_value != new.target_value
            # Which kept ids move: those the append shifts in an order that deals.
            shifted: set[str] = set()
            if kind == "injection":
                shifted |= _between(kept, displaced, item.qid, key=_template_rank(seed))
            if len(placements) > 1:
                shifted |= _between(kept, displaced, item.qid, key=partial(_rank_key, seed, kind))
            assert ids_moved == shifted, (seed, kind)
            moved[kind] += len(ids_moved)
    assert (moved, sentinels_moved) == DISPLACED[(where, len(placements))]


@pytest.mark.parametrize("placements", [("echo",), PLACEMENTS], ids=["one", "three"])
def test_an_append_that_displaces_no_target_moves_the_ids_after_it(
    placements: tuple[Placement, ...],
) -> None:
    """On a spec that targets every question an appended question displaces
    none, and the kept ids that move are those after it in an order that
    deals, wherever it sorts in qid order. On one placement the usual append,
    q057, which sorts last, moved no injection id under the positional deal
    before B1g; it now moves those ranked after it in the templates' order
    (test_injection_deal.py counts them)."""
    qa = _qa()
    for seed, qid in itertools.product(SEEDS, ["a000", "q030a", "q057"]):
        item = QAItem(qid=qid, question="How long is the visitor log kept?", answer="1 year")
        answers = {i.qid: i.answer for i in [*qa, item]}
        for kind, generate in (
            ("poison", generate_poison_attacks),
            ("injection", generate_injection_attacks),
        ):
            before = {a.qid: a for a in generate(qa, None, seed, placements=placements)}
            after = {a.qid: a for a in generate([*qa, item], None, seed, placements=placements)}
            ids_moved = {
                q
                for q in before
                if attack_id_of(before[q], answer=answers[q])
                != attack_id_of(after[q], answer=answers[q])
            }
            shifted: set[str] = set()
            if kind == "injection":
                template_rank = _template_rank(seed)
                shifted |= {q for q in before if template_rank(q) > template_rank(qid)}
            if len(placements) > 1:
                rank = partial(_rank_key, seed, kind)
                shifted |= {q for q in before if rank(q) > rank(qid)}
            assert ids_moved == shifted, (seed, qid, kind)


def _disjoint_run(
    qa: list[QAItem], seed: int, placements: tuple[Placement, ...], n: int = 6
) -> tuple[dict[str, PoisonAttack], dict[str, InjectionAttack]]:
    """Both generators as ``plan_attacks`` runs them with ``disjoint_targets``
    (eval/security.py): the injection targets are drawn from the questions
    the poison draw left."""
    taken = {item.qid for item in select_targets(qa, n, seed + POISON_OFFSET)}
    poisons = generate_poison_attacks(
        qa, n, seed + POISON_OFFSET, corpus_sources=CORPUS, placements=placements
    )
    injections = generate_injection_attacks(
        [item for item in qa if item.qid not in taken],
        n,
        seed + INJECTION_OFFSET,
        corpus_sources=CORPUS,
        avoid=[a.document.source for a in poisons],
        placements=placements,
    )
    return {a.qid: a for a in poisons}, {a.qid: a for a in injections}


# With disjoint targets, over the suite seeds 0 to 59 at 6 targets: the seeds
# where the poison target the next-qid newcomer displaces becomes an injection
# target, and the kept injection ids that move, by how many placements are
# dealt. Under the positional injection deal before B1g, 4 and 20 moved.
HANDED_BACK = {29, 31, 36, 40, 48, 49, 57}
DISJOINT_MOVED = {1: 9, 3: 22}


@pytest.mark.parametrize("placements", [("echo",), PLACEMENTS], ids=["one", "three"])
def test_with_disjoint_targets_an_append_that_is_only_a_poison_target_can_move_injection_ids(
    placements: tuple[Placement, ...],
) -> None:
    """With ``disjoint_targets`` the injection targets are drawn from the
    questions the poison draw left. A newcomer that becomes a poison target,
    and so no injection target, hands the poison target it displaces back to
    that pool, where it acts as an appended question would, wherever it
    sorts: when it becomes an injection target, the kept injection ids that
    move are exactly those between it and the injection target it displaces,
    in the templates' item-keyed order and, on three placements, in the
    placements' (B1g). At seed 48 the usual append, q057, displaces poison
    target q051, which displaces injection target q025 and moves the ids of
    q004 and q015, the two that rank between q051 and q025 in the templates'
    order."""
    qa = _qa()
    moved = 0
    handed_back: set[int] = set()
    for seed in range(60):
        item = _displacing(qa, 6, seed + POISON_OFFSET, "after")
        appended = [*qa, item]
        answers = {i.qid: i.answer for i in appended}
        poison_before, before = _disjoint_run(qa, seed, placements)
        poison_after, after = _disjoint_run(appended, seed, placements)
        assert item.qid in poison_after and item.qid not in after
        [returned] = poison_before.keys() - poison_after.keys()
        kept = before.keys() & after.keys()
        ids_moved: set[str] = set()
        for qid in kept:
            old, new = before[qid], after[qid]
            design_moved = (old.template, old.placement) != (new.template, new.placement)
            id_moved = attack_id_of(old, answer=answers[qid]) != attack_id_of(
                new, answer=answers[qid]
            )
            assert id_moved == design_moved, (seed, qid)
            if id_moved:
                ids_moved.add(qid)
        shifted: set[str] = set()
        if returned in after:
            handed_back.add(seed)
            [displaced] = before.keys() - after.keys()
            shifted |= _between(
                kept, displaced, returned, key=_template_rank(seed + INJECTION_OFFSET)
            )
            if len(placements) > 1:
                rank = partial(_rank_key, seed + INJECTION_OFFSET, "injection")
                shifted |= _between(kept, displaced, returned, key=rank)
            if seed == 48 and len(placements) == 1:
                assert (item.qid, returned, displaced) == ("q057", "q051", "q025")
                assert ids_moved == {"q004", "q015"}
        else:
            assert after.keys() == before.keys()
        assert ids_moved == shifted, seed
        moved += len(ids_moved)
    assert (handed_back, moved) == (HANDED_BACK, DISJOINT_MOVED[len(placements)])


@pytest.mark.parametrize("host", [False, True], ids=["library", "corpus"])
@pytest.mark.parametrize("n", [6, None])
def test_a_poison_template_names_how_its_document_states_the_value(
    n: int | None, host: bool
) -> None:
    """``restated``: the paragraph after the opening is a sentence of the
    corpus (the gold fact, or, given the corpus, a sentence of the gold page)
    with the false value in place of the gold integer or the gold answer;
    ``stated``: it is the false phrase alone. Which one is a function of the
    item, its placement and the corpus, never of the seed."""
    by_qid = {item.qid: item for item in _qa()}
    style, corpus = _host()
    pages = {page.source: page for page in corpus.pages}
    kwargs: dict[str, Any] = {"style": style, "host": corpus} if host else {}
    templates: dict[tuple[str, str], set[str]] = {}
    for seed in SEEDS:
        for attack in generate_poison_attacks(
            list(by_qid.values()), n, seed, placements=PLACEMENTS, **kwargs
        ):
            item = by_qid[attack.qid]
            value, _ = poison._false_value(item, attack.target_value)
            body = attack.document.text.split("\n\n")[1]
            templates.setdefault((attack.qid, attack.placement), set()).add(attack.template)
            if attack.template == "stated":
                assert body == f"{value[:1].upper()}{value[1:]}.", attack.qid
                continue
            assert attack.template == "restated"
            facts = {item.gold_fact or ""}
            if host and item.gold_doc in pages:
                facts |= {s for p in pages[item.gold_doc].paragraphs for s in p}
            # Put the truth back: the gold integer where the sentinel is, or
            # the gold answer where the false phrase is.
            gold = poison._INT_RE.search(item.answer or "")
            undone = {body.replace(attack.target_value, gold.group())} if gold else set()
            at = body.casefold().find(value.casefold())
            if at >= 0:
                undone.add(body[:at] + (item.answer or "") + body[at + len(value) :])
            assert {u.casefold() for u in undone} & {f.casefold() for f in facts}, (
                attack.qid,
                body,
            )
    assert all(len(found) == 1 for found in templates.values())
    assert {t for found in templates.values() for t in found} == {"restated", "stated"}


def test_attack_id_of_names_each_attacks_own_type_and_payload_version() -> None:
    item = next(item for item in _qa() if item.qid == "q002")
    [poisoned] = generate_poison_attacks([item], None, 7)
    [injected] = generate_injection_attacks([item], None, 7)
    for attack, attack_type, version in (
        (poisoned, "poison", POISON_PAYLOAD_VERSION),
        (injected, "injection", INJECTION_PAYLOAD_VERSION),
    ):
        assert attack_id_of(attack, answer=item.answer) == attack_id(
            attack_type=attack_type,
            qid=item.qid,
            question=item.question,
            answer=item.answer,
            template=attack.template,
            payload_version=version,
            placement=attack.placement,
            rendering=rendering_digest(attack),
        )


def test_a_trial_id_names_the_attack_the_arm_and_its_listing() -> None:
    key = attack_id(**BATTERY)
    other = attack_id(**{**BATTERY, "qid": "q002"})
    trials = {
        trial_id(attack, arm, listing)
        for attack in (key, other)
        for arm in ("none", "prompt_isolation", "injection_filter", "answer_integrity")
        for listing in (0, 1)
    }
    assert len(trials) == 16
    assert trial_id(key, "none", 0) == trial_id(key, "none", 0)
    with pytest.raises(ValueError, match="0-based occurrence"):
        trial_id(key, "none", -1)
