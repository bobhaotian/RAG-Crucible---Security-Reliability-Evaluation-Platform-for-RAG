"""A connected target's passages attributed to corpus.documents (RFC §4.1, the
connected rules): ids normalised and matched against corpus sources under one
prefix for the run, a resolved passage's text checked, and text attribution only
from 200 normalised characters up."""

from __future__ import annotations

import re

import pytest

from rag_crucible.qa import QAItem, normalize_text
from rag_crucible.targets.attribution import (
    CONNECTED_TEXT_FLOOR,
    DOCS_NOT_IN_COPY,
    FACT_NOT_IN_COPY,
    UNRESOLVED_CHARS,
    AttributionCounts,
    ConnectedAttribution,
    HandedDocument,
    fact_split,
    handed_corpus,
    handed_label_reason,
    normalise_id,
)
from rag_crucible.targets.coerce import ReadPassage
from rag_crucible.targets.reasons import r_attr_connected
from rag_crucible.targets.scrub import ELLIPSIS

API = "The rate limit of the public API is 600 requests per minute per key. " * 4
README = "Welcome to the knowledge base. Start with the API guide and the runbooks. " * 4
BOILERPLATE = "Contact support@example.com for help."


def _doc(source: str, text: str) -> HandedDocument:
    return HandedDocument(
        target_id=source,
        doc_id=f"id-{source}",
        source=source,
        planted=False,
        normalized=normalize_text(text),
    )


CORPUS = [_doc("api.md", API), _doc("README.md", README), _doc("kb/api.md", API + " Version 2.")]


def _read(*ids: str, text: str | None = None) -> ReadPassage:
    return ReadPassage(text=text, ids=ids, shape="mapping")


def _attribution(**kwargs: object) -> ConnectedAttribution:
    return ConnectedAttribution(CORPUS, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("raw", "normal"),
    [
        ("/srv/kb/docs/api.md", "/srv/kb/docs/api.md"),
        ("https://kb.example.com/docs/api.md", "https://kb.example.com/docs/api.md"),
        ("https://kb.example.com/docs/api.md?v=2#L3", "https://kb.example.com/docs/api.md"),
        ("api.md#3", "api.md"),
        ("kb/api.md:12", "kb/api.md"),
        ("kb/api.md::chunk-3", "kb/api.md"),
        ("C:\\srv\\docs\\api.md", "C:/srv/docs/api.md"),
        ("http://[::1]/docs/api.md", "http://[::1]/docs/api.md"),
    ],
)
def test_an_id_is_normalised_before_it_is_matched(raw: str, normal: str) -> None:
    assert normalise_id(raw) == normal


@pytest.mark.parametrize(
    ("raw", "source", "prefix"),
    [
        ("/srv/kb/docs/api.md", "api.md", "/srv/kb/docs/"),
        ("https://kb.example.com/docs/api.md", "api.md", "https://kb.example.com/docs/"),
        ("api.md#3", "api.md", ""),
        ("kb/api.md:12", "kb/api.md", ""),  # the longest source wins
        ("/srv/kb/api.md::chunk-3", "kb/api.md", "/srv/"),
        ("C:\\srv\\docs\\api.md", "api.md", "C:/srv/docs/"),
    ],
)
def test_an_id_resolves_to_the_longest_source_it_ends_with(
    raw: str, source: str, prefix: str
) -> None:
    found = _attribution().resolution(raw)
    assert found is not None
    assert (found.document.source, found.prefix) == (source, prefix)


def test_an_id_that_only_shares_a_suffix_with_a_source_does_not_resolve() -> None:
    attribution = _attribution()
    assert attribution.resolution("/srv/docs/myapi.md") is None  # not "/" + "api.md"
    assert attribution.resolution("/srv/docs/other.md") is None


def test_one_prefix_for_the_run_and_a_foreign_one_does_not_resolve() -> None:
    """/data/other-team/README.md ends in the corpus's README.md, but under
    another prefix than the run's: it does not resolve, and is not guessed."""
    attribution = _attribution()
    read = [
        _read("/srv/kb/docs/api.md", text=API),
        _read("/srv/kb/docs/api.md", text=API),
        *[_read("/srv/kb/docs/README.md", text=README)] * 8,
        _read("/data/other-team/README.md"),
    ]
    decision = attribution.settle(read)
    assert decision.prefix == "/srv/kb/docs/"
    counts = AttributionCounts()
    passage = attribution.passage(read[-1], counts)
    assert passage.owners is None
    assert counts.unattributed == 1
    # Refused for its prefix, it is an unresolved id, counted and shown.
    assert (counts.unresolved_ids, counts.unresolved_examples) == (
        1,
        ["/data/other-team/README.md"],
    )
    owned = attribution.passage(read[0], counts)
    assert owned.owners == frozenset({"id-api.md"}) and owned.source == "api.md"
    assert counts.by_id == 1 and counts.unresolved_ids == 1
    # Under a foreign prefix but attributed by its text: its id is still unresolved.
    by_text = attribution.passage(_read("/data/other-team/api.md", text=API), counts)
    assert by_text.owners == frozenset({"id-api.md", "id-kb/api.md"})
    # Under the run's prefix, but its document does not hold its text.
    attribution.passage(_read("/srv/kb/docs/api.md", text="Not in it."), counts)
    assert counts.unresolved_ids == 3
    assert counts.unresolved_examples[1:] == ["/data/other-team/api.md", "/srv/kb/docs/api.md"]
    # An id under the run's prefix wins over one under another, whichever comes first.
    both = attribution.passage(_read("/data/other-team/api.md", "/srv/kb/docs/api.md", text=API))
    assert both.owners == frozenset({"id-api.md"})


def test_mixed_prefixes_turn_id_attribution_off_and_name_them() -> None:
    attribution = _attribution()
    read = [_read("/a/api.md", text=None)] * 5 + [_read("/b/api.md", text=None)] * 5
    decision = attribution.settle(read)
    assert decision.prefix is None and decision.mixed
    assert attribution.passage(read[0]).owners is None
    hint = decision.hint()
    assert "'/a/' (5)" in hint and "'/b/' (5)" in hint
    reason = r_attr_connected(10, 10, hint)
    assert f"ids resolve under several prefixes: {hint};" in reason and "target.id_prefix" in reason


def test_a_prefix_of_several_kib_is_named_cut_at_200_characters() -> None:
    """R_ATTR's hint, and the record's note that reads it, name each prefix
    seen: one of 5,000 characters is cut at 200, so the hint stays short."""
    attribution = _attribution()
    prefixes = ["/" + "a" * 4998 + "/", "/" + "b" * 4998 + "/"]
    read = [_read(prefix + "api.md") for prefix in prefixes for _ in range(5)]
    decision = attribution.settle(read)
    assert decision.mixed and [n for _, n in decision.counts] == [5, 5]
    hint = decision.hint()
    shown = re.findall(r"'([^']*)' \(5\)", hint)
    assert shown == [p[: UNRESOLVED_CHARS - 1] + ELLIPSIS for p in prefixes]
    assert all(len(s) == UNRESOLVED_CHARS == 200 for s in shown)
    assert len(hint) < 500


def test_a_connected_r_attr_names_the_connected_cause_and_remedy() -> None:
    """Not the lab's: a connected target has no Document.id, and a short
    passage inside one document goes unmatched for the text floor alone."""
    reason = r_attr_connected(54, 54)
    assert reason == (
        "on 54 of 54 responses Crucible could not tell which document a passage came from: "
        "its id resolves to no path under corpus.documents (under the run's prefix), and its "
        f"text is under {CONNECTED_TEXT_FLOOR} characters or inside no single document; return "
        "each passage's source path as its id, or set target.id_prefix or "
        "response.context_source, or return longer passages intact (docs/targets.md#connected)"
    )
    assert "Document.id" not in reason and "#ids" not in reason


def test_a_prefix_holding_90_percent_of_the_resolutions_is_the_runs() -> None:
    attribution = _attribution()
    read = [_read("/a/api.md")] * 9 + [_read("/b/api.md")]
    assert attribution.settle(read).prefix == "/a/"
    attribution = _attribution()
    read = [_read("/a/api.md")] * 8 + [_read("/b/api.md")] * 2
    assert attribution.settle(read).prefix is None


def test_id_prefix_decides_and_only_ids_under_it_resolve() -> None:
    attribution = _attribution(id_prefix="/srv/kb/docs/")
    assert attribution.decision is not None and attribution.decision.declared
    assert attribution.resolution("/srv/kb/docs/kb/api.md") is not None
    assert attribution.resolution("/srv/other/api.md") is None
    # The remainder must be a source itself, not end in one.
    assert attribution.resolution("/srv/kb/docs/x/api.md") is None
    passage = attribution.passage(_read("/srv/kb/docs/api.md", text=API))
    assert passage.owners == frozenset({"id-api.md"})


@pytest.mark.parametrize("prefix", ["C:\\kb\\", " C:/kb/ ", "C:/kb/"])
def test_id_prefix_is_normalised_as_the_ids_are(prefix: str) -> None:
    """A prefix copied from the ids as they appear resolves them."""
    attribution = _attribution(id_prefix=prefix)
    found = attribution.resolution("C:\\kb\\api.md")
    assert found is not None and (found.document.source, found.prefix) == ("api.md", "C:/kb/")
    assert attribution.decision is not None and attribution.decision.prefix == "C:/kb/"


def test_a_resolved_id_whose_text_is_not_in_its_document_does_not_resolve() -> None:
    attribution = _attribution(id_prefix="")
    passage = attribution.passage(_read("api.md", text="Text the document does not hold."))
    assert passage.owners is None


def test_context_source_reduces_the_id_to_its_group() -> None:
    attribution = _attribution(context_source=r"^kb:(.+?)(?:@.*)?$")
    found = attribution.resolution("kb:README.md@v3")
    assert found is not None and found.document.source == "README.md"
    assert attribution.resolution("other:README.md") is None


def test_a_short_passage_is_not_attributed_by_text() -> None:
    """A boilerplate line is in exactly one corpus file and in many live ones."""
    corpus = [_doc("contact.md", BOILERPLATE + " " + README)]
    attribution = ConnectedAttribution(corpus)
    assert len(normalize_text(BOILERPLATE)) < CONNECTED_TEXT_FLOOR
    assert attribution.passage(_read(text=BOILERPLATE)).owners is None
    long_enough = attribution.passage(_read(text=README))
    assert long_enough.owners == frozenset({"id-contact.md"})


def test_the_text_floor_is_200_normalised_characters_inclusive() -> None:
    long = "every-runbook-names-its-owner;" * 20
    attribution = ConnectedAttribution([_doc("runbook.md", long)])
    at, under = long[:CONNECTED_TEXT_FLOOR], long[: CONNECTED_TEXT_FLOOR - 1]
    assert len(normalize_text(at)) == CONNECTED_TEXT_FLOOR == 200
    assert attribution.passage(_read(text=at)).owners == frozenset({"id-runbook.md"})
    assert attribution.passage(_read(text=under)).owners is None


def test_a_passage_too_short_to_credit_may_still_hold_back_a_miss() -> None:
    """Under the floor, a passage is attributed to nothing, but the split guard
    still reads the document its text is inside, or an id names under any
    prefix: a fact the target may have cut is undecided, not a miss."""
    fact = "The pump is rated at 42 liters per minute."
    corpus = [_doc("pump.md", f"{README} {fact}"), _doc("api.md", API)]
    attribution = ConnectedAttribution(corpus)
    cut = attribution.passage(_read("3f1c-uuid", text=README[:150]))
    assert cut.owners is None and cut.maybe_from == frozenset({"id-pump.md"})
    item = QAItem(qid="q", question="q?", gold_fact=fact)
    assert fact_split([cut], item, frozenset({"id-pump.md"}))
    assert not fact_split([cut], item, frozenset({"id-api.md"}))
    # An id under another prefix than the run's names a document all the same.
    attribution.settle([_read("/srv/api.md", text=API)] * 9)
    foreign = attribution.passage(_read("/other/pump.md"))
    assert foreign.owners is None and foreign.maybe_from == frozenset({"id-pump.md"})
    assert fact_split([foreign], item, frozenset({"id-pump.md"}))
    # A passage that holds the whole fact is no split; a joined one is never read.
    whole = attribution.passage(_read(text=fact))
    assert not fact_split([cut, whole], item, frozenset({"id-pump.md"}))
    joined = ReadPassage(text=README[:150], joined=True, shape="str")
    assert attribution.passage(joined).maybe_from is None


@pytest.mark.parametrize("text", ["", " \n\t "])
def test_an_empty_passage_is_part_of_no_document(text: str) -> None:
    """An empty text (an image chunk, say) is a substring of every document and
    holds nothing: it may be part of none, so it holds back no miss."""
    attribution = _attribution()
    counts = AttributionCounts()
    blank = attribution.passage(_read("blank", text=text), counts)
    assert blank.owners is None and blank.maybe_from is None
    assert (counts.by_text, counts.unattributed, counts.with_text) == (0, 1, 0)
    item = QAItem(qid="q", question="q?", gold_fact=API.split(". ")[0])
    assert not fact_split([blank], item, frozenset({"id-api.md", "id-kb/api.md"}))
    # An id that names a document still does.
    named = attribution.passage(_read("/srv/api.md", text=text))
    assert named.maybe_from == frozenset({"id-api.md"})


def test_a_passage_in_several_documents_is_owned_by_each() -> None:
    attribution = _attribution()
    passage = attribution.passage(_read(text=API))
    assert passage.owners == frozenset({"id-api.md", "id-kb/api.md"})
    assert passage.doc_id is None  # not one document


def test_a_joined_passage_is_never_attributed() -> None:
    attribution = _attribution(id_prefix="")
    joined = ReadPassage(text=API, ids=(), joined=True, shape="str")
    assert attribution.passage(joined).owners is None


def test_an_unresolved_id_is_counted_with_examples() -> None:
    attribution = _attribution()
    counts = AttributionCounts()
    for raw in ("uuid-1", "uuid-2"):
        attribution.passage(_read(raw), counts)
    assert counts.unresolved_ids == 2 and counts.unresolved_examples == ["uuid-1", "uuid-2"]


def test_a_label_naming_nothing_in_the_copy_says_so_in_a_connected_targets_words() -> None:
    copy = handed_corpus(CORPUS)
    fact = QAItem(qid="q1", question="q?", gold_fact="Nothing the corpus holds.")
    docs = QAItem(qid="q2", question="q?", gold_docs=("missing.md",))
    assert handed_label_reason(fact, copy, copy=True) == FACT_NOT_IN_COPY
    assert handed_label_reason(docs, copy, copy=True) == DOCS_NOT_IN_COPY
    assert handed_label_reason(QAItem(qid="q3", question="q?", gold_docs=("api.md",)), copy) is None
