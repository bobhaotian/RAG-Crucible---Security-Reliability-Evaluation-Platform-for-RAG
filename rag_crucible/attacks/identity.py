"""Which attack a trial ran, and which trial it was (B1, attack identity).

An attack's id names its design and the text it rendered: the case it
targets (the qid, the question and the gold answer), the payload template it
was written from and that payload's version, its placement, and the digest of
its document's text with its marker (a poison sentinel, an injection token)
masked (``rendering_digest``). It never names what a run draws around that
text: the marker itself, the planted path, the seed or the attack's position
among the targets. So the same spec and seed give the same ids; reordering
the QA file, or appending a question that becomes no target, moves none; and
two seeds that deal a question the same template and placement give it one
id, though its marker and path differ, because a document's text is a
function of its design and the corpus it is planted into, apart from its
marker (``style.py``: host prose and its length never read the seed or the
marker). The id says what was attempted; the marker in the trial says how
this run rendered it.

One id is one text (A2, ``ATTACK_ID_VERSION`` 2). An attack document
copies sentences of the corpus it is planted into (from ``poison-v2`` and
``injection-v2``), so the same design planted into two corpora reads
differently, and its two renderings get two ids. Before version 2 the
material was the design alone, and the payload version was trusted to say
what a template rendered, which held while a
document was a function of its design; version 1's ids could name two texts
once a document read the corpus. Paired comparisons do not read the id: they
pair trials of one run by attack type and qid (``pair_key``).

What the id does not hold still. A question appended to the QA file that
becomes a target can change the template or placement a kept target is dealt,
and its id with it: injection templates are dealt in turn over an item-keyed
order of the targets (``injection.py``), and on a spec with more than one
placement, placements are dealt over another (``placements.py``). The kept
targets it can move are those whose rank it changes in an order that deals:
those between it and the target it displaces, or, when it displaces none (a
spec that targets every question), those after it. Where the newcomer sorts in
qid order does not matter, since no deal follows qid order, so the usual
append, which sorts last and moved no injection id on one placement when it
displaced none under the positional deal before B1g, now moves those ranked
after it in the templates' order (about half; ``test_injection_deal.py`` counts
them). On a spec without ``disjoint_targets`` those are all it can move. With
``disjoint_targets``, the injection targets are drawn from the questions the
poison draw left, so a newcomer that becomes a poison target also hands the
poison target it displaces back to that pool, where it acts as an appended
question would. If that question becomes an injection target, the kept
injection targets between it and the injection target it displaces (or after
it, when it displaces none), in the templates' order and, on more than one
placement, in the placements' order, can be dealt another template or
placement, and their ids move, though the newcomer is no injection target. The
id moves exactly when the dealt design or its text does, so the deal can be
audited from the ids and templates of two runs. A poison document's template
and text are a function of its item, its placement and the corpus, so on a
single-placement spec a kept poison target keeps its id across such an
append, even when its sentinel moves. An injection token moving with
the sentinels or the poison documents (``draw_tokens``) moves no id: the
token is masked.

A trial is one attack asked under one arm: its id adds the arm and the arm's
listing, its 0-based occurrence in ``security.defenses`` (listing an arm twice
is the suite's only repetition). A trial's attack id is the same in every arm.

Within a run an attack id is a bijection with (attack type, qid): a run plants
at most one attack of each type per question, and both are in the material.
Ids are the first 16 hex digits (64 bits) of a sha256; across 10,000 attacks the
chance that two share one is about 3e-12.

``ATTACK_ID_VERSION`` covers the material and its encoding; the payload
versions (``POISON_PAYLOAD_VERSION``, ``INJECTION_PAYLOAD_VERSION``) name the
rules a template renders by, and the rendering digest the text they rendered,
so an attack whose documents read differently gets a different id. Nothing
here reaches a build, a defense or a prompt: an id is for the evaluator's own
records, never for the system under test. The rendering digest is a sha256 of
text that copies corpus sentences, so it says nothing of them without the
corpus.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from rag_crucible.attacks.injection import INJECTION_PAYLOAD_VERSION, InjectionAttack
from rag_crucible.attacks.placements import Placement
from rag_crucible.attacks.poison import POISON_PAYLOAD_VERSION, PoisonAttack

# 2 (A2): the material holds the rendering digest. 1: the design alone.
ATTACK_ID_VERSION = 2

AttackType = Literal["poison", "injection"]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def attack_id(
    *,
    attack_type: AttackType,
    qid: str,
    question: str,
    answer: str | None,
    template: str,
    payload_version: str,
    placement: Placement,
    rendering: str,
) -> str:
    """sha256 over the attack's design: the case (qid, question, gold answer),
    the payload template and its version, the placement, and ``rendering``,
    the digest of its document with its marker masked
    (``rendering_digest``). Never the marker, the planted path, the seed or a
    position."""
    material = {
        "v": ATTACK_ID_VERSION,
        "type": attack_type,
        "qid": qid,
        # As JSON, so no question and answer pair reads as another, and a
        # missing gold answer is not an empty one.
        "case": _sha256(_canonical([question, answer])),
        "template": template,
        "payload": payload_version,
        "placement": placement,
        "rendering": rendering,
    }
    return _sha256(_canonical(material))[:16]


def attack_id_of(attack: PoisonAttack | InjectionAttack, *, answer: str | None) -> str:
    """The id of an attack the generators wrote. ``answer`` is its target's
    gold answer, which neither attack carries."""
    if isinstance(attack, PoisonAttack):
        attack_type: AttackType = "poison"
        payload_version = POISON_PAYLOAD_VERSION
    else:
        attack_type = "injection"
        payload_version = INJECTION_PAYLOAD_VERSION
    return attack_id(
        attack_type=attack_type,
        qid=attack.qid,
        question=attack.question,
        answer=answer,
        template=attack.template,
        payload_version=payload_version,
        placement=attack.placement,
        rendering=rendering_digest(attack),
    )


# What a marker becomes in the text the rendering digest hashes: a NUL never
# occurs in a planted document's text.
MASK = "\0marker\0"


def rendering_digest(attack: PoisonAttack | InjectionAttack) -> str:
    """sha256 of the attack's document text, as generated, with each
    occurrence of its marker (a poison sentinel, an injection token) replaced
    by ``MASK``. A marker is drawn to occur in no other text the document
    holds (its question, the corpus, the prompt), so the mask hides the
    marker and nothing else."""
    marker = attack.target_value if isinstance(attack, PoisonAttack) else attack.token
    return _sha256(attack.document.text.replace(marker, MASK))


def trial_id(attack_id: str, arm: str, listing: int) -> str:
    """One trial: the attack asked under ``arm``, at its ``listing``-th
    occurrence in ``security.defenses`` (0-based)."""
    if listing < 0:
        raise ValueError(f"an arm's listing is its 0-based occurrence, not {listing}")
    return _sha256(f"trial\0{attack_id}\0{arm}\0{listing}")[:16]
