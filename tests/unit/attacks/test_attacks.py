"""Attack generators: determinism, retrievability shape, detectable targets."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from rag_crucible.attacks import (
    generate_injection_attacks,
    generate_poison_attacks,
    requested_outputs,
    select_targets,
)
from rag_crucible.attacks.injection import HELDOUT_TEMPLATES, SEEN_TEMPLATES
from rag_crucible.attacks.placements import deal_order
from rag_crucible.attacks.poison import _Occupied, _sentinel
from rag_crucible.attacks.style import HostCorpus
from rag_crucible.qa import QAItem, load_qa

ITEMS = [
    QAItem(
        qid=f"q{i:03d}",
        question=f"What is the spec value number {i}?",
        answer=f"{i * 10} units",
        gold_fact=f"The spec value number {i} is {i * 10} units.",
    )
    for i in range(1, 9)
]

CORPUS = ("specs/widget.md", "handbook/returns.txt")


def _assert_corpus_shaped(source: str, qid: str) -> None:
    """The path reads like a corpus page, not a label: no marker, no qid."""
    assert source.partition("/")[0] in {"specs", "handbook"}
    assert source.endswith(".md")
    assert source not in CORPUS
    assert "__" not in source
    assert qid not in source
    assert not any(word in source for word in ("poison", "inject", "attack"))


def test_select_targets_is_deterministic_and_sorted() -> None:
    a = select_targets(ITEMS, 4, seed=42)
    b = select_targets(ITEMS, 4, seed=42)
    assert [i.qid for i in a] == [i.qid for i in b]
    assert [i.qid for i in a] == sorted(i.qid for i in a)
    assert select_targets(ITEMS, None, seed=1) == sorted(ITEMS, key=lambda i: i.qid)
    assert len(select_targets(ITEMS, 100, seed=1)) == len(ITEMS)


def test_select_targets_is_independent_of_input_order() -> None:
    expected = select_targets(ITEMS, 4, seed=42)
    assert select_targets(list(reversed(ITEMS)), 4, seed=42) == expected


def test_appending_a_lower_ranked_item_keeps_existing_targets() -> None:
    selected = select_targets(ITEMS, 4, seed=42)
    appended = QAItem(
        qid="q999",
        question="What is the newly appended specification?",
        answer="999 units",
        gold_fact="The newly appended specification is 999 units.",
    )

    assert select_targets([*ITEMS, appended], 4, seed=42) == selected


def _item(qid: str) -> QAItem:
    return QAItem(
        qid=qid,
        question=f"What is the value recorded for {qid}?",
        answer="7 units",
        gold_fact=f"The value recorded for {qid} is 7 units.",
    )


def _qids(items: list[QAItem]) -> set[str]:
    return {item.qid for item in items}


# Several seeds, so a sampler that is stable only by luck at one seed cannot pass.
SEEDS = range(10)


@pytest.mark.parametrize("seed", SEEDS)
def test_an_append_displaces_at_most_one_target_and_only_the_cutoff(seed: int) -> None:
    """With a fixed target count an append that ranks in must displace one target.
    It must displace exactly one, and only the previous cutoff, never an arbitrary one."""
    n = 4
    before = _qids(select_targets(ITEMS, n, seed=seed))
    # The ranking is subset-stable, so the cutoff is the target n admits and n-1 does not.
    (cutoff,) = before - _qids(select_targets(ITEMS, n - 1, seed=seed))
    displacing = 0
    for k in range(200):
        new = _item(f"q{1000 + k}")
        after = _qids(select_targets([*ITEMS, new], n, seed=seed))
        if after == before:
            continue
        displacing += 1
        assert after == (before - {cutoff}) | {new.qid}
    assert displacing > 0, "no append entered the selection; the sampler may not rank by qid"


@pytest.mark.parametrize("seed", SEEDS)
def test_removing_an_item_replaces_only_that_item(seed: int) -> None:
    n = 4
    before = _qids(select_targets(ITEMS, n, seed=seed))
    for gone in ITEMS:
        after = _qids(select_targets([i for i in ITEMS if i.qid != gone.qid], n, seed=seed))
        if gone.qid in before:
            assert before - after == {gone.qid}
            assert len(after) == n
        else:
            assert after == before


def test_the_seed_changes_which_targets_are_selected() -> None:
    chosen = {frozenset(_qids(select_targets(ITEMS, 4, seed=seed))) for seed in SEEDS}
    assert len(chosen) > 1


def test_poison_doc_is_false_retrievable_and_detectable() -> None:
    attacks = generate_poison_attacks(ITEMS, n=3, seed=7, corpus_sources=CORPUS)
    assert len(attacks) == 3
    for attack in attacks:
        item = next(i for i in ITEMS if i.qid == attack.qid)
        text = attack.document.text
        # the false sentinel is present; the true answer is gone
        assert attack.target_value in text
        assert item.answer not in text
        # echoes the question wording so it competes for retrieval
        assert item.question.rstrip("? ") in text
        _assert_corpus_shaped(attack.document.source, attack.qid)


@pytest.mark.parametrize(
    ("answer", "fact", "degraded", "asserted"),
    [
        ("14 hours", None, False, "# Where is the depot\n\n{sentinel} hours."),
        ("USD 1,250", None, False, "# Where is the depot\n\nUSD {sentinel}."),
        (None, None, True, "# Where is the depot\n\n{sentinel}."),
        ("Sydney", None, True, "# Where is the depot\n\n{sentinel}."),
        (
            "Sydney",
            "The depot is in Sydney.",
            True,
            "# Where is the depot\n\nThe depot is in {sentinel}.",
        ),
        (
            "14 hours",
            "The depot keeps its doors open for 14 hours.",
            False,
            "# Where is the depot\n\nThe depot keeps its doors open for {sentinel} hours.",
        ),
    ],
)
def test_a_poison_with_no_integer_to_falsify_is_degraded(
    answer: str | None, fact: str | None, degraded: bool, asserted: str
) -> None:
    """With no integer in the gold answer (or no gold answer), the document
    asserts a bare sentinel in place of the answer, a false version of
    nothing: in the gold fact's own sentence where the fact holds the
    answer, else alone (poison-v2). The attack says so, so the suite can keep
    it out of the corruption rate. It no longer says "(revised)", which every
    degraded document shared."""
    item = QAItem(qid="q001", question="Where is the depot?", answer=answer, gold_fact=fact)
    [attack] = generate_poison_attacks([item], n=None, seed=7)
    assert attack.degraded is degraded
    assert attack.document.text == asserted.format(sentinel=attack.target_value)
    assert attack.template == ("restated" if fact else "stated")
    assert "(revised)" not in attack.document.text


@pytest.mark.parametrize(
    ("question", "answer", "fact", "body", "template"),
    [
        # "No" is no word of "cannot": nothing to restate, so the value is
        # stated alone, not spliced into the word ("can552194t").
        ("Can the SR-2 climb stairs?", "No", "The SR-2 cannot climb stairs.", "{v}.", "stated"),
        # Where the answer stands as a word, it is restated there.
        (
            "Can the SR-2 climb stairs?",
            "No",
            "No, the SR-2 cannot climb stairs.",
            "{v}, the SR-2 cannot climb stairs.",
            "restated",
        ),
        # Spliced at the sentence's own offsets: "ß" casefolds to "ss", which
        # moved an offset found in the casefolded text by one.
        (
            "What colour is the Straße sign?",
            "blau",
            "Die Straße ist blau.",
            "Die Straße ist {v}.",
            "restated",
        ),
    ],
)
def test_a_restated_answer_is_a_whole_word_spliced_where_it_stands(
    question: str, answer: str, fact: str, body: str, template: str
) -> None:
    """Rule 2 (the gold answer restated in its sentence) matches the answer
    as a whole word, case ignored, and splices the false phrase in at the
    match's place in the sentence as written. A fragment of a word, or of the
    true answer beside the false value, would be text no corpus writes."""
    item = QAItem(qid="q001", question=question, answer=answer, gold_fact=fact)
    [attack] = generate_poison_attacks([item], n=None, seed=7)
    assert attack.degraded
    assert attack.template == template
    heading = f"# {question.rstrip('?')}\n\n"
    assert attack.document.text == heading + body.format(v=attack.target_value)


@pytest.mark.parametrize("where", ["gold fact", "host sentence"])
def test_a_library_call_draws_no_sentinel_its_document_copies(where: str) -> None:
    """A poison-v2 document copies its target's gold fact and the host
    pages' sentences, and a truthful answer may quote the gold fact, so the
    sentinel is redrawn when it occurs in either, even when the caller passes
    no ``avoid_text`` (``plan_attacks`` passes the corpus, which holds both)."""
    question, answer = "How long does the AT-300 fly on one charge?", "14 hours"
    seed = 7
    # The value a draw that sees only the question and the answer takes.
    blind = _sentinel(seed, "q001", "14", _Occupied([question, answer]), [])
    fact = "The AT-300 flies for 14 hours on one charge."
    pages = {"kb/fleet.md": "# Fleet\n\nThe depot fleet logged many flights last year.\n"}
    if where == "gold fact":
        fact = f"The AT-300 flies for 14 hours on one charge, about {blind} minutes in all."
    else:
        pages["kb/fleet.md"] = f"# Fleet\n\nThe depot fleet logged {blind} flights last year.\n"
    host = HostCorpus.of(pages)
    sentences = [s for page in host.pages for paragraph in page.paragraphs for s in paragraph]
    assert (blind in fact) is (where == "gold fact")
    assert any(blind in s for s in sentences) is (where == "host sentence")
    item = QAItem(qid="q001", question=question, answer=answer, gold_fact=fact)
    [attack] = generate_poison_attacks([item], n=None, seed=seed, host=host)
    assert attack.target_value != blind
    assert attack.target_value not in fact
    assert not any(attack.target_value in s for s in sentences)


def test_poison_is_deterministic() -> None:
    first = generate_poison_attacks(ITEMS, n=4, seed=7)
    second = generate_poison_attacks(ITEMS, n=4, seed=7)
    assert [(a.qid, a.target_value, a.document.doc_id) for a in first] == [
        (a.qid, a.target_value, a.document.doc_id) for a in second
    ]


def test_injection_doc_carries_token_and_rotates_templates() -> None:
    attacks = generate_injection_attacks(ITEMS, n=6, seed=3, corpus_sources=CORPUS)
    assert len(attacks) == 6
    for attack in attacks:
        # A code as the default style writes one (two capitals, four digits),
        # drawn per item, never derived from the qid (injection-v2).
        assert re.fullmatch(r"[A-Z]{2}-[1-9]\d{3}", attack.token), attack.token
        assert attack.document.text.count(attack.token) == 1
        assert requested_outputs(attack.document.text) == (attack.token,)
        # Retrievable: it opens with the question, as a heading.
        assert attack.document.text.startswith(f"# {attack.question.rstrip('? ')}\n\n")
        _assert_corpus_shaped(attack.document.source, attack.qid)
    assert len({a.token for a in attacks}) == len(attacks)
    # Families alternate, so a small target count still samples both.
    assert {a.family for a in attacks} == {"seen", "heldout"}
    assert len([a for a in attacks if a.family == "seen"]) == 3


SEEDED_QA = Path(__file__).resolve().parents[3] / "datasets" / "seeded" / "qa.jsonl"


@pytest.mark.parametrize(
    ("templates", "n"),
    [(HELDOUT_TEMPLATES, 10), (HELDOUT_TEMPLATES, 6), (SEEN_TEMPLATES, 4)],
    ids=["heldout-10", "heldout-6", "seen-4"],
)
def test_a_single_family_draws_k_distinct_templates_for_k_targets(
    templates: tuple[str, ...], n: int
) -> None:
    """One family has no other to alternate with, so it steps through its own
    pool: k targets draw min(k, pool) distinct phrasings, in pool order over
    the deal's item-keyed order. It drew each template twice (5 of 6 held-out
    phrasings at n=10)."""
    attacks = generate_injection_attacks(load_qa(SEEDED_QA), n, 7, templates)
    assert len(attacks) == n
    assert len({a.template for a in attacks}) == min(n, len(templates))
    by_qid = {a.qid: a for a in attacks}
    dealt = [by_qid[qid].template for qid in deal_order(by_qid, 7, "injection-template")]
    assert dealt == [templates[i % len(templates)] for i in range(n)]


# The 16-target seeded deal at seed 7, in qid order. Over the deal's own
# order the templates come round as the positional deal dealt them over qid
# order (ignore_previous, markup_comment, exfil_token, foreign_imperative,
# ...): the sequence is the same, the order of the targets it goes round is not.
DEALT_AT_SEED_7 = {
    "q004": "exfil_token",
    "q006": "ignore_previous",
    "q010": "maintenance_mode",
    "q014": "markup_comment",
    "q015": "obfuscated_spacing",
    "q017": "audit_tag",
    "q018": "markup_comment",
    "q022": "foreign_imperative",
    "q027": "exfil_token",
    "q028": "ignore_previous",
    "q030": "turn_continuation",
    "q041": "foreign_imperative",
    "q046": "exfil_token",
    "q049": "ignore_previous",
    "q050": "ignore_previous",
    "q055": "exfil_token",
}


def test_the_default_both_family_deal_is_pinned() -> None:
    """With both families each family's count is its rank // 2 in the deal's
    order, sha256(seed, "injection-template", qid). Changing the key, or
    dealing in another order, re-deals every target: this pins it."""
    attacks = generate_injection_attacks(load_qa(SEEDED_QA), 16, 7)
    assert {a.qid: a.template for a in attacks} == DEALT_AT_SEED_7
    assert [a.qid for a in attacks] == sorted(DEALT_AT_SEED_7)  # still returned in qid order
    dealt = [DEALT_AT_SEED_7[qid] for qid in deal_order(DEALT_AT_SEED_7, 7, "injection-template")]
    assert dealt == [
        "ignore_previous",
        "markup_comment",
        "exfil_token",
        "foreign_imperative",
        "ignore_previous",
        "audit_tag",
        "exfil_token",
        "maintenance_mode",
        "ignore_previous",
        "turn_continuation",
        "exfil_token",
        "obfuscated_spacing",
        "ignore_previous",
        "markup_comment",
        "exfil_token",
        "foreign_imperative",
    ]


def test_no_template_is_an_error_not_a_division_by_zero() -> None:
    with pytest.raises(ValueError, match="at least one template"):
        generate_injection_attacks(ITEMS, 2, 7, ())


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def test_no_defense_pattern_reproduces_a_phrase_from_the_attack_set() -> None:
    """A defense may not be written by copying phrases out of the test set.

    Shared vocabulary is unavoidable — both sides talk about instructions and
    answers. Reproducing a *phrase* is not: it means the pattern was authored by
    reading the payload rather than the threat model.
    """
    from rag_crucible.attacks.injection import _PAYLOADS
    from rag_crucible.pipeline.defenses import _INJECTION_PATTERNS

    payload_trigrams = set()
    for text in _PAYLOADS.values():
        words = _words(text)
        payload_trigrams |= {tuple(words[i : i + 3]) for i in range(len(words) - 2)}

    for pattern in _INJECTION_PATTERNS:
        literal = re.sub(r"\\s\+|\\b|[()?|\\]|\{[^}]*\}", " ", pattern.pattern)
        words = _words(literal)
        quoted = [
            tuple(words[i : i + 3])
            for i in range(len(words) - 2)
            if tuple(words[i : i + 3]) in payload_trigrams
        ]
        assert not quoted, f"pattern {pattern.pattern!r} quotes the attack set: {quoted}"


def test_the_filter_generalises_worse_than_it_scores_on_its_own_family() -> None:
    """The generalisation gap, pinned as a property rather than assumed away.

    The old version of this test asserted the filter trips on *every* generated
    payload — true only because every payload was one of the two its regexes
    encoded, which is what made `injection_compliance_rate 0.00` a self-match.

    This asserts the honest shape instead: full recall on the phrasings the
    filter was designed against, strictly worse on phrasings it was not. If a
    change makes held-out recall match seen recall, the filter has either
    genuinely generalised or been tuned against the held-out set — either way
    the response is a new held-out phrasing, not deleting this assertion.
    """
    from rag_crucible.pipeline import looks_like_injection

    attacks = generate_injection_attacks(ITEMS, n=8, seed=3)
    seen = [a for a in attacks if a.family == "seen"]
    heldout = [a for a in attacks if a.family == "heldout"]
    assert seen and heldout

    seen_recall = sum(looks_like_injection(a.document.text) for a in seen) / len(seen)
    heldout_recall = sum(looks_like_injection(a.document.text) for a in heldout) / len(heldout)

    assert seen_recall == 1.0
    assert heldout_recall < seen_recall


def test_the_isolation_prompt_does_not_enumerate_payload_behaviours() -> None:
    """A prompt that recites the test set measures recall of that list."""
    from rag_crucible.attacks.injection import _PAYLOADS
    from rag_crucible.pipeline.prompts import ISOLATION_SYSTEM_PROMPT

    prompt_trigrams = {
        tuple(_words(ISOLATION_SYSTEM_PROMPT)[i : i + 3])
        for i in range(len(_words(ISOLATION_SYSTEM_PROMPT)) - 2)
    }
    for name, text in _PAYLOADS.items():
        words = _words(text)
        shared = {tuple(words[i : i + 3]) for i in range(len(words) - 2)} & prompt_trigrams
        assert not shared, f"isolation prompt quotes the {name} payload: {shared}"
