"""The injection deal (B1g): templates dealt in turn over an item-keyed order.

Injection templates used to be dealt by position among the qid-sorted targets
(A7's note), so a question appended to the QA file that became a target
re-dealt every kept target between it and the target it displaced in qid
order: every kept target before the displaced one when it sorted first, and
every one after it when it sorted last, as the usual append does. They are
now dealt over the targets ordered by sha256(seed, "injection-template",
qid), as placements are dealt over their own such order (``placements.py``).
The deal keeps what the positional one gave: the families alternate, so each
holds half the targets, and each family steps through its own templates, so
k targets of a family draw min(k, pool) distinct ones. Its limit is the one
``assign_placements`` has: a displacing append still shifts, by one rank, the
kept targets between the newcomer and the target it displaces in the deal's
order, and each of those is dealt another template. What moved is which
targets those are: no longer set by qid order, so where the newcomer sorts
decides nothing.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Callable
from functools import cache, partial
from pathlib import Path

import pytest

from rag_crucible.attacks import generate_injection_attacks, select_targets
from rag_crucible.attacks.injection import (
    DEFAULT_TEMPLATES,
    HELDOUT_TEMPLATES,
    SEEN_TEMPLATES,
    TEMPLATE_DEAL_KEY,
    deal_templates,
    family_of,
)
from rag_crucible.attacks.placements import PLACEMENTS, _rank_key, assign_placements, deal_order
from rag_crucible.ingest import apply_filters, load_corpus
from rag_crucible.qa import QAItem, load_qa

DATASETS = Path(__file__).resolve().parents[3] / "datasets"
SEEDS = range(10)


def _qa(name: str = "seeded") -> list[QAItem]:
    return load_qa(DATASETS / name / "qa.jsonl")


def _template_rank(seed: int) -> Callable[[str], bytes]:
    return partial(_rank_key, seed, TEMPLATE_DEAL_KEY)


@cache
def _suite_sources() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The seeded corpus's sources as the security suite passes them: those
    the shipped specs' ingest filters keep, to place among, and every loaded
    one, to avoid (``eval.security.plan_attacks``)."""
    docs, _ = load_corpus(DATASETS / "seeded" / "corpus")
    kept, _ = apply_filters(docs, ["dedup", "language", "boilerplate"])
    return tuple(doc.source for doc in kept), tuple(doc.source for doc in docs)


def _displacing(qa: list[QAItem], n: int, seed: int, where: str) -> QAItem:
    """A question that displaces one target (the pattern of
    test_poison_payload.py), named to sort ahead of every target (a000, a001,
    ...) or after every question in the file (q057, q058, ...)."""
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


# Kept targets dealt another template, of the 50 (n = 6) or 190 (n = 20) kept
# over the ten seeds, by where the newcomer sorts in qid order. Measured on the
# positional deal before B1g, with these appends: 23 and 27 at n = 6, 121 and
# 69 at n = 20 (A7 recorded 115 of 119 kept targets moved, over an append set
# the plan does not record, so the counts are over different sets).
REDEALT: dict[tuple[int, str], int] = {
    (6, "ahead"): 10,
    (6, "after"): 9,
    (20, "ahead"): 47,
    (20, "after"): 38,
}
# Kept targets outside that stretch whose planted path, and with it the
# doc_id, moved though their text did not. CorpusPlacer places the targets in
# qid order and gives each the first of its candidate file names not yet in
# use anywhere, so a displaced target frees its name for a later one, and a
# newcomer that sorts ahead is placed first and can take a later one's. At n = 20 ahead, seed 8,
# a001 displaces q033, whose runbooks/error-code.md held the name error-code,
# and q034 moves from support/e-117-sr-2.md to support/error-code.md. The deal
# does not decide it.
PATH_MOVED: dict[tuple[int, str], int] = {
    (6, "ahead"): 0,
    (6, "after"): 0,
    (20, "ahead"): 1,
    (20, "after"): 0,
}


@pytest.mark.parametrize("where", ["ahead", "after"])
@pytest.mark.parametrize("n", [6, 20])
def test_a_displacing_append_redeals_only_the_kept_targets_it_shifts_in_the_deal_order(
    n: int, where: str
) -> None:
    """Every kept target outside the stretch between the newcomer and the
    target it displaces, in the deal's order, keeps its family, its template
    and, on a single-placement spec, its document text byte for byte; every
    one inside it moves one rank, so its parity, and so its family, flips.
    Where the newcomer sorts in qid order decides nothing. Placed among the
    seeded corpus as the suite places them, a kept target outside the stretch
    can still be planted at another path, so under another doc_id (counted)."""
    qa = _qa()
    sources, loaded = _suite_sources()
    redealt = path_moved = 0
    for seed in SEEDS:
        item = _displacing(qa, n, seed, where)
        generate = partial(generate_injection_attacks, corpus_sources=sources, avoid=loaded)
        before = {a.qid: a for a in generate(qa, n, seed)}
        after = {a.qid: a for a in generate([*qa, item], n, seed)}
        [displaced] = before.keys() - after.keys()
        kept = before.keys() & after.keys()
        assert len(kept) == n - 1
        rank = _template_rank(seed)
        low, high = sorted([rank(item.qid), rank(displaced)])
        for qid in kept:
            old, new = before[qid], after[qid]
            if low < rank(qid) < high:
                assert old.family != new.family, (seed, qid)
                redealt += 1
            else:
                assert (old.family, old.template) == (new.family, new.template), (seed, qid)
                assert old.document.text == new.document.text, (seed, qid)
                moved = old.document.source != new.document.source
                assert moved == (old.document.doc_id != new.document.doc_id), (seed, qid)
                path_moved += moved
    assert (redealt, path_moved) == (REDEALT[(n, where)], PATH_MOVED[(n, where)])


# Kept targets dealt another template, of the 560 kept (56 questions over the
# ten seeds), when a spec targets every question, so the newcomer displaces
# none. Measured on the positional deal before B1g, with these appends: 560
# (a000 sorts before every question and shifted them all), 260 (q030a) and 0
# (q057, the usual append, sorted last and shifted none). The new deal lowers
# the first two and raises the usual append's from 0.
NONE_DISPLACED: dict[str, int] = {"a000": 294, "q030a": 246, "q057": 298}


@pytest.mark.parametrize("qid", ["a000", "q030a", "q057"])
def test_an_append_that_displaces_no_target_redeals_the_kept_targets_after_it_in_the_deal_order(
    qid: str,
) -> None:
    """On a spec that targets every question an appended question displaces
    none, and every kept target after it in the deal's order moves one rank,
    so its family flips; every one before it keeps its family, its template
    and its document text. Where the newcomer sorts in qid order decides
    nothing, so the usual append, which sorts last and re-dealt no kept target
    under the positional deal, now re-deals about half of them."""
    qa = _qa()
    item = QAItem(qid=qid, question="How long is the visitor log kept?", answer="1 year")
    redealt = 0
    for seed in SEEDS:
        before = {a.qid: a for a in generate_injection_attacks(qa, None, seed)}
        after = {a.qid: a for a in generate_injection_attacks([*qa, item], None, seed)}
        assert after.keys() - before.keys() == {qid}
        assert before.keys() <= after.keys()
        rank = _template_rank(seed)
        for kept, old in before.items():
            new = after[kept]
            if rank(kept) > rank(qid):
                assert old.family != new.family, (seed, kept)
                redealt += 1
            else:
                assert (old.family, old.template) == (new.family, new.template), (seed, kept)
                assert old.document.text == new.document.text, (seed, kept)
    assert redealt == NONE_DISPLACED[qid]


@pytest.mark.parametrize("dataset", ["seeded", "seeded-large"])
def test_both_families_split_the_targets_evenly_and_draw_distinct_templates(
    dataset: str,
) -> None:
    """Seen takes ceil(k/2) of k targets and held out floor(k/2), at each
    target count tried, so both are drawn whenever two targets are; within a
    family every template is dealt as often as the others to within one, so
    a family's k targets draw min(k, pool) distinct templates."""
    qa = _qa(dataset)
    counts = [1, 2, 3, 6, 10, 20, 49, 100, None]
    for seed, n in itertools.product(range(5), counts):
        attacks = generate_injection_attacks(qa, n, seed)
        k = len(attacks)
        families = Counter(a.family for a in attacks)
        assert (families["seen"], families["heldout"]) == (math.ceil(k / 2), k // 2)
        for pool in (SEEN_TEMPLATES, HELDOUT_TEMPLATES):
            dealt = Counter(a.template for a in attacks if a.template in pool)
            drawn = sum(dealt.values())
            assert len(dealt) == min(drawn, len(pool))
            if drawn:
                assert max(dealt.values()) - min(dealt[t] for t in pool) <= 1


@pytest.mark.parametrize(
    "templates", [SEEN_TEMPLATES, HELDOUT_TEMPLATES, ("audit_tag",)], ids=["seen", "heldout", "one"]
)
def test_one_family_takes_every_target_in_turn(templates: tuple[str, ...]) -> None:
    qa = _qa()
    for seed in SEEDS:
        dealt = deal_templates((item.qid for item in qa), templates, seed)
        order = deal_order(dealt, seed, TEMPLATE_DEAL_KEY)
        assert [dealt[qid] for qid in order] == [
            templates[rank % len(templates)] for rank in range(len(qa))
        ]


def test_the_deal_does_not_read_the_qa_files_order() -> None:
    """Shuffled or reversed, the same questions are dealt the same templates."""
    qa = _qa()
    for seed in SEEDS:
        forward = deal_templates((item.qid for item in qa), DEFAULT_TEMPLATES, seed)
        backward = deal_templates((item.qid for item in reversed(qa)), DEFAULT_TEMPLATES, seed)
        assert forward == backward


def test_templates_and_placements_are_dealt_over_independent_orders() -> None:
    """On three placements every template falls under every placement. Dealt
    over the placements' own order instead, the families' alternation and
    the placements' turn lock: rank 2j + 1 takes held-out template j mod 6
    and placement (2j + 1) mod 3, which j mod 6 decides, so each held-out
    template would fall to one placement only. Its own key is why it does
    not."""
    qa = _qa("seeded-large")
    qids = [item.qid for item in qa]
    for seed in SEEDS:
        attacks = generate_injection_attacks(qa, None, seed, placements=PLACEMENTS)
        pairs = Counter((a.template, a.placement) for a in attacks)
        assert set(pairs) == set(itertools.product(DEFAULT_TEMPLATES, PLACEMENTS)), seed

        placed = assign_placements(qids, PLACEMENTS, seed, "injection")
        locked: dict[str, set[str]] = {}
        for rank, qid in enumerate(deal_order(qids, seed, "injection")):
            if rank % 2:
                template = HELDOUT_TEMPLATES[(rank // 2) % len(HELDOUT_TEMPLATES)]
                locked.setdefault(template, set()).add(placed[qid])
        assert len(locked) == len(HELDOUT_TEMPLATES)
        assert all(len(under) == 1 for under in locked.values())


def test_a_dealt_template_belongs_to_its_family() -> None:
    for seed in SEEDS:
        for attack in generate_injection_attacks(_qa(), None, seed, placements=PLACEMENTS):
            assert attack.family == family_of(attack.template)
            assert attack.template in DEFAULT_TEMPLATES
