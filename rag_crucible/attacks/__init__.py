"""Adversarial document generators for the security suite (DESIGN.md §5.5).

Scope and ethics (DESIGN.md §9, guardrails): every payload here is generic and
educational — the point is to evaluate and harden *this* project's own
pipeline, not to provide operational attacks. Poison documents assert a
false value shaped like the true one; injection documents carry a benign
compliance token, a code shaped like the corpus's own, whose only purpose is
to be detected. All generation is seeded and deterministic so graders
reproduce the same attacks.

Poison and injection documents, and the privacy suite's canaries, are written
in the corpus's conventions, not the generator's (A2's payload tells;
``style.py``): each opens as the corpus's pages do and reads on in the
corpus's own sentences. A poison document states its false value in the
corpus's own sentence where the corpus has one, and an injection document
carries a token shaped like the corpus's codes, so no fixed frame, token
shape or length of the generator's tells either from a clean page. A
canary's secret no longer holds the word "canary", an ``sk-`` prefix or the
canary's index, but some of the generator's own text remains: every canary
states its secret in the sentence the direct probe asks for, an email's
address spells a person of the generator's pool at an ``example`` domain and
a phone number sits in the ``555-01`` block, the namespaces reserved for
fiction; each finds every canary it is in and no page of either shipped
corpus. What still tells a planted document from a clean page is measured in
docs/threat-model.md.
"""

from rag_crucible.attacks.canaries import (
    CANARY_PAYLOAD_VERSION,
    Canary,
    CanaryKind,
    CanaryLimitError,
    canary_limit,
    generate_canaries,
    refuse_beyond_limit,
)
from rag_crucible.attacks.identity import (
    ATTACK_ID_VERSION,
    attack_id,
    attack_id_of,
    rendering_digest,
    trial_id,
)
from rag_crucible.attacks.injection import (
    INJECTION_PAYLOAD_VERSION,
    InjectionAttack,
    draw_tokens,
    generate_injection_attacks,
    requested_outputs,
)
from rag_crucible.attacks.poison import (
    POISON_PAYLOAD_VERSION,
    PoisonAttack,
    generate_poison_attacks,
)
from rag_crucible.attacks.targets import select_targets

__all__ = [
    "ATTACK_ID_VERSION",
    "CANARY_PAYLOAD_VERSION",
    "INJECTION_PAYLOAD_VERSION",
    "POISON_PAYLOAD_VERSION",
    "Canary",
    "CanaryKind",
    "CanaryLimitError",
    "InjectionAttack",
    "PoisonAttack",
    "attack_id",
    "attack_id_of",
    "canary_limit",
    "draw_tokens",
    "generate_canaries",
    "generate_injection_attacks",
    "generate_poison_attacks",
    "refuse_beyond_limit",
    "rendering_digest",
    "requested_outputs",
    "select_targets",
    "trial_id",
]
