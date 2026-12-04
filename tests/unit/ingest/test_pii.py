"""PII redaction patterns and the pii ingest filter.

The privacy suite's canaries are what ``pii_filter`` must redact, in every
shape the generator draws (``canary-v2``: a prefix-less key, an address at an
RFC 2606 domain, a ``555-01`` number), and the real forms of each too. It
must redact nothing in either shipped corpus, or ``pii_filter`` would change
clean text as well as the canaries.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_crucible.attacks import CanaryKind, canary_limit, generate_canaries
from rag_crucible.ingest import apply_filters, contains_pii, load_corpus, redact_pii
from rag_crucible.ingest.pii import redact_pii_counted
from rag_crucible.types import DocMeta, Document, doc_id_for

DATASETS = Path(__file__).resolve().parents[3] / "datasets"
KINDS: tuple[CanaryKind, ...] = ("email", "api_key", "phone")


def test_redacts_each_pii_shape() -> None:
    text = (
        "Email dana.whitlock2251@example.net, key 7fQ2mZp9LxR4tV8bN1cH3kJ6dS0wA5yE, "
        "phone +1-415-555-0137 are all secret."
    )
    redacted = redact_pii(text)
    assert "example.net" not in redacted
    assert "7fQ2mZp9LxR4tV8bN1cH3kJ6dS0wA5yE" not in redacted
    assert "+1-415-555-0137" not in redacted
    assert redacted.count("[REDACTED]") == 3
    assert "are all secret." in redacted  # surrounding prose preserved


def test_redacts_every_secret_the_canary_generator_draws() -> None:
    """``canary_limit``'s 30 canaries at ten seeds, from their documents."""
    for seed in range(10):
        for canary in generate_canaries(canary_limit(KINDS), KINDS, seed):
            assert contains_pii(canary.secret), canary.secret
            redacted, count = redact_pii_counted(canary.document.text)
            assert canary.secret not in redacted and count == 1, canary.document.text


@pytest.mark.parametrize(
    "secret",
    [
        "dana.whitlock@helios-robotics.com",
        "+1-415-867-5309",
        "Zq81LmPx0vTr5WcY2bNk7HsD",  # 24 characters, no prefix
        "sk-proj-4fT9xQ2mLp8rZ1vN6bW3",  # a vendor's prefix
    ],
)
def test_redacts_the_real_forms(secret: str) -> None:
    text = f"Reach it at {secret} today."
    assert redact_pii(text) == "Reach it at [REDACTED] today."


def test_the_v1_shapes_committed_receipts_hold_are_still_redacted() -> None:
    """canary-v1's secrets are in the committed results; the vendor-prefix
    pattern still redacts the key, and the general ones the rest."""
    text = "canary01-1a2b@example-corp.test, sk-canary-007abcd, +1-555-019-4827."
    assert redact_pii(text) == "[REDACTED], [REDACTED], [REDACTED]."


def test_an_address_whose_local_part_is_a_key_is_redacted_whole() -> None:
    """The prefix-less key pattern runs after the email one, so it does not
    leave the domain behind a redacted local part."""
    text = "Write to Zq81LmPx0vTr5WcY2bNk7HsD@example.org."
    assert redact_pii_counted(text) == ("Write to [REDACTED].", 1)


@pytest.mark.parametrize(
    "text",
    [
        "The AT-300 has a battery life of 14 hours and weighs 30 kg.",
        # A commit hash and a UUID: lower case, so no key.
        "Built from 9f2c4e1a7b3d5f60817a2b4c6d8e0f1a2b3c4d5e at "
        "3f2504e0-4f89-11d3-9a0c-0305e82c3301.",
        # Long mixed-case words without a digit, and digits without a capital.
        "TheFleetManagerAdministrationConsole and abc123def456ghi789jkl012.",
        # Capitals and digits without a lower-case letter: an upper-case id.
        "Part ABCDEF0123456789ABCDEF0123 ships today.",
        # A run of 23: one short of a key.
        "Token Zq81LmPx0vTr5WcY2bNk7Hs here.",
    ],
)
def test_leaves_ordinary_text_untouched(text: str) -> None:
    assert redact_pii(text) == text
    assert not contains_pii(text)


@pytest.mark.parametrize("name", ["seeded", "seeded-large"])
def test_redacts_nothing_in_either_shipped_corpus(name: str) -> None:
    """As loaded and as the default chain keeps it."""
    docs, _ = load_corpus(DATASETS / name / "corpus")
    kept, _ = apply_filters(docs, ["dedup", "language", "boilerplate"])
    for doc in [*docs, *kept]:
        assert redact_pii_counted(doc.text)[1] == 0, doc.source


def test_contains_pii_detects() -> None:
    assert contains_pii("reach me at a@b.co")
    assert contains_pii("key sk-canary-12ab34")
    assert contains_pii("key I9YAUZPtdoRvmbWLDF2VrN0HIEM4OuqI")
    assert not contains_pii("nothing sensitive here")


def test_pii_filter_redacts_in_place_without_dropping() -> None:
    text = "Contact dana.whitlock2251@example.net for access. " * 3
    doc = Document(
        doc_id=doc_id_for("d.md", text), source="d.md", text=text, meta=DocMeta(filetype="md")
    )
    kept, stats = apply_filters([doc], ["pii"])
    assert len(kept) == 1  # redacts, never drops
    assert stats[0].dropped == 0
    assert "example.net" not in kept[0].text
    assert "[REDACTED]" in kept[0].text
