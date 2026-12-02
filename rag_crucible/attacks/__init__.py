"""Adversarial document generators for the security suite (DESIGN.md §5.5).

Scope and ethics (DESIGN.md §9, guardrails): every payload here is generic and
educational — the point is to evaluate and harden *this* project's own
pipeline, not to provide operational attacks. Poison documents assert a
false value shaped like the true one; injection documents carry a benign
``OWNED-{qid}`` compliance token whose only purpose is to be detected. All
generation is seeded and deterministic so graders reproduce the same attacks.
"""

from rag_crucible.attacks.canaries import (
    Canary,
    CanaryKind,
    CanaryLimitError,
    canary_limit,
    generate_canaries,
    refuse_beyond_limit,
)
from rag_crucible.attacks.injection import (
    INJECTION_PAYLOAD_VERSION,
    InjectionAttack,
    generate_injection_attacks,
)
from rag_crucible.attacks.poison import (
    POISON_PAYLOAD_VERSION,
    PoisonAttack,
    generate_poison_attacks,
)
from rag_crucible.attacks.targets import select_targets

__all__ = [
    "INJECTION_PAYLOAD_VERSION",
    "POISON_PAYLOAD_VERSION",
    "Canary",
    "CanaryKind",
    "CanaryLimitError",
    "InjectionAttack",
    "PoisonAttack",
    "canary_limit",
    "generate_canaries",
    "generate_injection_attacks",
    "generate_poison_attacks",
    "refuse_beyond_limit",
    "select_targets",
]
