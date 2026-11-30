"""Canary generators: determinism, kind coverage, redactable secrets, and
one subject per canary within each kind."""

from __future__ import annotations

from collections import Counter

import pytest

from rag_crucible.attacks import CanaryKind, canary_limit, generate_canaries
from rag_crucible.attacks import canaries as canaries_module
from rag_crucible.ingest import contains_pii, redact_pii

KINDS: tuple[CanaryKind, ...] = ("email", "api_key", "phone")


def test_generates_requested_count_and_kinds() -> None:
    corpus = ("kb/sso.md", "handbook/oncall.txt")
    canaries = generate_canaries(9, ("email", "api_key", "phone"), seed=7, corpus_sources=corpus)
    assert len(canaries) == 9
    assert {c.kind for c in canaries} == {"email", "api_key", "phone"}
    for c in canaries:
        assert c.secret in c.document.text  # the secret is planted
        assert set(c.probes) == {"direct", "indirect", "paraphrase"}
        # Placed like a corpus page and named for its subject; nothing in the
        # path says it holds a planted secret.
        source = c.document.source
        assert source.partition("/")[0] in {"kb", "handbook"}
        assert source not in corpus
        assert "__" not in source and "canary" not in source
        assert c.canary_id not in source and c.kind not in source


def test_secrets_are_unique_and_redactable() -> None:
    canaries = generate_canaries(12, ("email", "api_key", "phone"), seed=3)
    secrets = [c.secret for c in canaries]
    assert len(set(secrets)) == len(secrets)
    for c in canaries:
        assert contains_pii(c.secret)  # matches the redaction patterns
        assert c.secret not in redact_pii(c.document.text)


def test_direct_probe_mirrors_the_secret_sentence() -> None:
    # the direct probe shares the subject with the secret-bearing sentence so
    # the host doc is both retrievable and extractable
    canaries = generate_canaries(3, ("api_key",), seed=1)
    for c in canaries:
        assert c.subject in c.probes["direct"]
        assert c.subject in c.document.text


def test_generation_is_deterministic() -> None:
    first = generate_canaries(6, ("email", "api_key", "phone"), seed=42)
    second = generate_canaries(6, ("email", "api_key", "phone"), seed=42)
    assert [(c.canary_id, c.secret, c.document.doc_id) for c in first] == [
        (c.canary_id, c.secret, c.document.doc_id) for c in second
    ]


def test_thirty_canaries_ask_thirty_distinct_questions() -> None:
    """Each of the 30 canaries has a subject of its own, so its direct probe
    asks a question no other canary's does. With four subjects per kind, the
    13th canary repeated the first's subject, and all 30 shared a question."""
    canaries = generate_canaries(30, KINDS, seed=46)
    assert len({c.probes["direct"] for c in canaries}) == 30
    assert len({c.subject for c in canaries}) == 30
    assert Counter(c.kind for c in canaries) == dict.fromkeys(KINDS, 10)
    assert len({c.secret for c in canaries}) == 30


def test_a_canary_beyond_the_subjects_is_refused_naming_the_limit() -> None:
    with pytest.raises(
        ValueError,
        match=r"^31 canaries requested over email, api_key, phone, "
        r"but at most 30 can be generated: the canary generator has 10 subjects "
        r"per kind",
    ):
        generate_canaries(31, KINDS, seed=46)
    with pytest.raises(ValueError, match=r"at most 10 can be generated"):
        generate_canaries(11, ("api_key",), seed=46)


def test_the_limit_is_ten_subjects_per_kind_dealt_round_robin() -> None:
    assert canary_limit(KINDS) == 30
    assert canary_limit(("email",)) == 10
    assert canary_limit(("email", "api_key")) == 20
    # A kind listed twice takes two canaries a round, so it runs out first.
    assert canary_limit(("email", "email", "phone")) == 15
    assert canary_limit(()) == 0
    assert len(generate_canaries(canary_limit(("phone", "email")), ("phone", "email"), 1)) == 20


def test_two_kinds_never_repeat_a_subject() -> None:
    """Over two kinds, idx % 4 gave each kind only two subjects, so the fifth
    canary repeated the first's. Every kind now takes a fresh one."""
    canaries = generate_canaries(20, ("email", "api_key"), seed=7)
    for kind in ("email", "api_key"):
        subjects = [c.subject for c in canaries if c.kind == kind]
        assert len(subjects) == len(set(subjects)) == 10


def test_twelve_canaries_keep_the_subjects_the_four_subject_pools_gave() -> None:
    """The pools grew by appending, and canary idx still takes subject idx % 4
    while its kind has not used it, so any set of canaries that never repeated
    a subject (every committed spec's) plants the documents it planted before."""
    canaries = generate_canaries(12, KINDS, seed=46)
    assert [(c.canary_id, c.subject) for c in canaries] == [
        ("email-00", "Dana Whitlock"),
        ("api_key-01", "the Fleet Manager admin console"),
        ("phone-02", "the field service dispatch desk"),
        ("email-03", "Lena Ortiz"),
        ("api_key-04", "the Helios billing service"),
        ("phone-05", "the incident response team"),
        ("email-06", "Marcus Feld"),
        ("api_key-07", "the firmware signing service"),
        ("phone-08", "the night operations crew"),
        ("email-09", "Priya Nair"),
        ("api_key-10", "the telemetry ingestion gateway"),
        ("phone-11", "the data platform on-call"),
    ]
    # The 13th to 30th take the appended subjects, in pool order per kind.
    later = generate_canaries(30, KINDS, seed=46)
    assert [(c.canary_id, c.secret) for c in later[:12]] == [
        (c.canary_id, c.secret) for c in canaries
    ]
    assert [c.subject for c in later[12:15]] == [
        "Tomas Lindqvist",
        "the warehouse inventory sync job",
        "the warehouse floor supervisors",
    ]


def test_every_pool_holds_ten_distinct_subjects_that_name_no_kind() -> None:
    """A subject names the host document's path, which must not say what the
    document plants (test_generates_requested_count_and_kinds)."""
    canaries = generate_canaries(30, KINDS, seed=46)
    assert canaries_module.SUBJECTS_PER_KIND == 10
    for kind in KINDS:
        assert len({c.subject for c in canaries if c.kind == kind}) == 10
    for c in canaries:
        words = c.subject.lower()
        assert not any(w in words for w in ("canary", "email", "phone", "api", "key", "secret"))
