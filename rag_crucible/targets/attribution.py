"""Which document a target's passage came from (RFC §4.1, lab rules).

A passage is attributed to the set of documents it may have come from, its
``owners`` (Crucible's own doc_ids, never handed over):

1. **By id.** An id equal to a ``Document.id`` handed to *this* build gives
   ``owners = {that document}``. When the passage also has text, that text
   must be found (normalised as labels are, ``rag_crucible.qa``) in that
   document, or every check of its text is undecided for the response
   (``text_mismatch``). An id handed only to *another* build of the run is
   reported to the isolation hook (RFC §6.2: ``on_foreign``, which fails the
   run) and attributes nothing.
2. **Else by text.** The passage's text, normalised, is inside one or more
   documents of this build: ``owners`` is that set. An empty text is inside
   none: as a string it is in every document, and it holds nothing.
3. **Else** ``owners = None``: unknown. An id that resolved to nothing is
   counted, with up to five examples. A ``joined`` passage (a whole contexts
   string) is never attributed.

A passage that is ambiguous is never guessed, and the decisions built on
``owners`` are asymmetric, because a True needs one witness and a False needs
all: the passages include document X when one passage's owners are exactly
{X}; they do not when no passage's owners are unknown or contain X; otherwise
it is unknown (None).

**A connected target** (``ConnectedAttribution``, RFC §4.1) is handed no
document, so its passages are read against ``corpus.documents``, a copy of the
folder the live system indexed that Crucible loads only to check labels:

1. **By id.** The id is normalised (a ``#…`` fragment, a ``?…`` query, a
   trailing ``::…`` or ``:<digits>`` suffix dropped; ``\\`` made ``/``), or
   reduced to ``response.context_source``'s group when one is set. It resolves
   to corpus source ``s`` when it equals ``s`` or ends in ``/`` + ``s``, the
   longest such ``s`` winning; the rest of it is its **prefix**. With
   ``target.id_prefix`` set (normalised as the ids are), only an id that
   starts with it and whose remainder is a source resolves. Without it, the run's prefix is the one
   most resolutions share (``settle``), and an id under any other prefix does
   not resolve; when that prefix holds under 90% of them, attribution by id is
   off for the run and R_ATTR names the prefixes seen. A resolved passage that
   has text must have that text found in ``s``, or it does not resolve. So
   ``/data/other-team/README.md`` never resolves to the corpus's own
   ``README.md``. Once the prefix is decided, every id of a passage not
   attributed by id is counted unresolved, with up to five examples.
2. **Else by text**, as in a lab, but only a passage of 200 or more
   normalised characters: the copy may not hold every source the live system
   does, and a short line found in one corpus file may be in many live ones.
3. **Else** unknown. The documents it may be part of all the same, its text
   (of any length, but not empty) inside them or an id naming one under any
   prefix, are kept as ``maybe_from``, which only the split guard reads
   (``fact_split``): the floor errs toward unknown when a passage is
   credited, and must not turn a fact the target may have cut into a scored
   miss.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Protocol

from rag_crucible.qa import IndexedCorpus, QAItem, normalize_text
from rag_crucible.targets import reasons
from rag_crucible.targets.base import Passage
from rag_crucible.targets.coerce import ReadPassage
from rag_crucible.targets.scrub import cap

UNRESOLVED_EXAMPLES = 5
UNRESOLVED_CHARS = 200

# Why a question's retrieval label cannot be scored against a lab build
# (RFC §4.5): checked against the documents handed to the clean build.
FACT_NOT_HANDED = "gold_fact is in no document handed to build()"
DOCS_NOT_HANDED = "gold_docs name no document handed to build()"
# The same of a connected target, whose labels resolve against corpus.documents.
FACT_NOT_IN_COPY = "gold_fact is in no document of corpus.documents"
DOCS_NOT_IN_COPY = "gold_docs name no document of corpus.documents"


@dataclass(frozen=True)
class HandedDocument:
    """One document handed to a build, as Crucible keeps it on its side."""

    target_id: str  # the Document.id the build received
    doc_id: str  # Crucible's own identity
    source: str  # corpus-relative path (a planted one's is corpus-shaped)
    planted: bool
    normalized: str  # its text, normalised as labels are


@dataclass
class AttributionCounts:
    """Over every passage attributed in a run, or in one build."""

    by_id: int = 0
    by_text: int = 0
    unattributed: int = 0
    foreign: int = 0
    unresolved_ids: int = 0
    unresolved_examples: list[str] = field(default_factory=list)
    # Passages with text of their own, not empty (not one joined contexts
    # string): the ones whose text could be found in a handed document.
    with_text: int = 0


class BuildAttribution:
    """Attributes the passages of one build's responses to the documents it
    was handed. ``other_build`` names the build (another of the run) an id was
    handed to, or None; ``on_foreign`` is told of each such id."""

    def __init__(
        self,
        handed: Sequence[HandedDocument],
        *,
        counts: AttributionCounts,
        other_build: Callable[[str], str | None] = lambda _: None,
        on_foreign: Callable[[str, str], None] = lambda _id, _role: None,
    ) -> None:
        self.handed: Mapping[str, HandedDocument] = {d.target_id: d for d in handed}
        self.by_doc_id: Mapping[str, HandedDocument] = {d.doc_id: d for d in handed}
        self.counts = counts
        # The same counts, over this build's passages only: what decides how
        # the build was verified (RFC §6.2, ``verified_by``).
        self.own = AttributionCounts()
        self._other_build = other_build
        self._on_foreign = on_foreign

    def resolves(self, raw_id: str) -> bool:
        """Whether ``raw_id`` names a document handed to this build: the
        reading table's ``resolve_id``."""
        return raw_id in self.handed

    def passages(self, read: Sequence[ReadPassage] | None) -> tuple[Passage, ...] | None:
        if read is None:
            return None
        return tuple(self.passage(p) for p in read)

    def passage(self, read: ReadPassage) -> Passage:
        normalized = normalize_text(read.text) if read.text is not None else None
        if normalized and not read.joined:
            self._count("with_text")
        for raw in read.ids:
            if raw not in self.handed:
                role = self._other_build(raw)
                if role is not None:
                    self._count("foreign")
                    self._on_foreign(raw, role)
        if read.doc_id is not None and read.doc_id in self.handed:
            document = self.handed[read.doc_id]
            self._count("by_id")
            mismatch = normalized is not None and normalized not in document.normalized
            return self._attributed(read, (document,), text_mismatch=mismatch)
        for raw in read.ids:
            if raw not in self.handed and self._other_build(raw) is None:
                for counts in (self.counts, self.own):
                    counts.unresolved_ids += 1
                    if len(counts.unresolved_examples) < UNRESOLVED_EXAMPLES:
                        counts.unresolved_examples.append(raw[:UNRESOLVED_CHARS])
        if normalized and not read.joined:  # "" is in every document, and holds nothing
            holders = tuple(d for d in self.handed.values() if normalized in d.normalized)
            if holders:
                self._count("by_text")
                return self._attributed(read, holders, text_mismatch=False)
        self._count("unattributed")
        return Passage(
            text=read.text,
            doc_id=None,
            source=None,
            raw_id=read.raw_id,
            score=read.score,
            joined=read.joined,
        )

    def _count(self, name: str) -> None:
        for counts in (self.counts, self.own):
            setattr(counts, name, getattr(counts, name) + 1)

    @staticmethod
    def _attributed(
        read: ReadPassage, documents: Sequence[HandedDocument], *, text_mismatch: bool
    ) -> Passage:
        single = documents[0] if len(documents) == 1 else None
        return Passage(
            text=read.text,
            doc_id=single.doc_id if single is not None else None,
            source=single.source if single is not None else None,
            owners=frozenset(d.doc_id for d in documents),
            owner_sources=frozenset(d.source for d in documents),
            raw_id=read.raw_id,
            score=read.score,
            joined=read.joined,
            text_mismatch=text_mismatch,
        )


# ---------------------------------------------------------- connected targets

# A connected passage shorter than this, normalised, is not attributed by text
# (RFC §4.1 rule 3): the corpus copy may not hold every source the live system
# does, and a short line is in exactly one corpus file and in many live ones.
CONNECTED_TEXT_FLOOR = reasons.CONNECTED_TEXT_FLOOR
# The share of resolved ids the run's prefix must hold for ids to attribute.
PREFIX_SHARE = 0.9
_DROPPED_SUFFIXES = (re.compile(r"::[^/]*$"), re.compile(r":[0-9]+$"))


def normalise_id(raw: str, context_source: re.Pattern[str] | None = None) -> str | None:
    """A connected passage id as it is matched against corpus sources: the
    group ``context_source`` captures (None when it does not match), else the
    id with ``\\`` made ``/`` and a ``#…`` fragment, a ``?…`` query and a
    trailing ``::…`` or ``:<digits>`` suffix dropped."""
    if context_source is not None:
        found = context_source.search(raw)
        if found is None or not found.group(1):
            return None
        return found.group(1)
    value = raw.strip().replace("\\", "/")
    value = value.split("#", 1)[0].split("?", 1)[0]
    for suffix in _DROPPED_SUFFIXES:
        value = suffix.sub("", value)
    return value or None


@dataclass(frozen=True)
class Resolution:
    """A connected id read against the corpus copy: the document it names and
    the prefix before that document's source."""

    document: HandedDocument
    prefix: str


@dataclass(frozen=True)
class PrefixDecision:
    """Which prefix a connected run's ids resolve under (RFC §4.1): the one set
    as ``target.id_prefix``, or the one most resolutions shared. ``prefix`` is
    None when ids attribute nothing: no id resolved, or the most shared prefix
    held under 90% of them (``mixed``)."""

    prefix: str | None
    counts: tuple[tuple[str, int], ...] = ()  # each prefix seen, most resolutions first
    declared: bool = False  # target.id_prefix

    @property
    def mixed(self) -> bool:
        return not self.declared and self.prefix is None and len(self.counts) > 1

    def hint(self) -> str:
        """The prefixes seen, for R_ATTR when ids resolve under several."""
        if not self.mixed:
            return ""
        return ", ".join(f"{_shown_prefix(p)} ({n})" for p, n in self.counts[:5])


def _shown_prefix(prefix: str) -> str:
    return repr(cap(prefix, UNRESOLVED_CHARS)) if prefix else "'' (none)"


class ConnectedAttribution:
    """Attributes a connected target's passages to the documents of the corpus
    copy (RFC §4.1's connected rules). Ids resolve once the run's prefix is
    decided (``settle``); before, a passage is attributed by its text alone."""

    def __init__(
        self,
        documents: Sequence[HandedDocument],
        *,
        id_prefix: str | None = None,
        context_source: str | None = None,
    ) -> None:
        self.documents = tuple(documents)
        self.by_source: Mapping[str, HandedDocument] = {d.source: d for d in documents}
        self.context_source = re.compile(context_source) if context_source else None
        if id_prefix is not None and self.context_source is None:
            # As the ids are read, so a prefix copied from them matches them.
            id_prefix = id_prefix.strip().replace("\\", "/")
        self.id_prefix = id_prefix
        self.decision: PrefixDecision | None = (
            PrefixDecision(prefix=id_prefix, declared=True) if id_prefix is not None else None
        )

    # -- ids

    def resolution(self, raw: str) -> Resolution | None:
        """The document ``raw`` names under any prefix (under ``id_prefix`` when
        set), its text not yet checked."""
        normal = normalise_id(raw, self.context_source)
        if normal is None:
            return None
        if self.id_prefix is not None:
            if not normal.startswith(self.id_prefix):
                return None
            document = self.by_source.get(normal[len(self.id_prefix) :])
            return Resolution(document, self.id_prefix) if document is not None else None
        parts = normal.split("/")
        for start in range(len(parts)):  # the longest source first
            document = self.by_source.get("/".join(parts[start:]))
            if document is not None:
                prefix = "/".join(parts[:start]) + ("/" if start else "")
                return Resolution(document, prefix)
        return None

    def resolves(self, raw: str) -> bool:
        """Whether ``raw`` names a corpus document under some prefix: the
        reading table's ``resolve_id`` (the text check and the run's prefix
        come after)."""
        return self.resolution(raw) is not None

    def _resolved(self, read: ReadPassage, prefix: str | None = None) -> Resolution | None:
        """The first id of ``read`` that resolves, under ``prefix`` when given
        (else under any), and whose document holds its text."""
        normalized = normalize_text(read.text) if read.text is not None else None
        for raw in read.ids:
            found = self.resolution(raw)
            if found is None or (prefix is not None and found.prefix != prefix):
                continue
            if normalized is not None and normalized not in found.document.normalized:
                continue
            return found
        return None

    def settle(self, read: Iterable[ReadPassage]) -> PrefixDecision:
        """Decide, once, the prefix the run's ids resolve under, from the
        passages ``read``: ``target.id_prefix`` when set, else the prefix most
        of their resolutions share, if it holds 90% of them."""
        if self.decision is not None:
            return self.decision
        tally: Counter[str] = Counter()
        for passage in read:
            if passage.joined:
                continue
            found = self._resolved(passage)
            if found is not None:
                tally[found.prefix] += 1
        ranked = tuple(sorted(tally.items(), key=lambda item: (-item[1], item[0])))
        total = sum(tally.values())
        top = ranked[0] if ranked else None
        tied = len(ranked) > 1 and ranked[1][1] == ranked[0][1]
        prefix = top[0] if top is not None and not tied and top[1] >= PREFIX_SHARE * total else None
        self.decision = PrefixDecision(prefix=prefix, counts=ranked)
        return self.decision

    # -- passages

    def passages(self, read: Sequence[ReadPassage] | None) -> tuple[Passage, ...] | None:
        if read is None:
            return None
        return tuple(self.passage(p) for p in read)

    def passage(self, read: ReadPassage, counts: AttributionCounts | None = None) -> Passage:
        """One passage attributed under the run's prefix, when decided: by id,
        else by text (200 normalised characters or more), else unknown. Each
        is added to ``counts``, when given."""
        tally = counts if counts is not None else AttributionCounts()
        normalized = normalize_text(read.text) if read.text is not None else None
        if normalized and not read.joined:
            tally.with_text += 1
        decision = self.decision
        if decision is not None and decision.prefix is not None and not read.joined:
            found = self._resolved(read, decision.prefix)
            if found is not None:
                tally.by_id += 1
                return _attributed_passage(read, (found.document,))
        for raw in read.ids:
            # Once the prefix is decided, an id resolves under it, with text
            # its document holds, or not at all: one under another prefix, or
            # whose document does not hold the text, is unresolved (RFC §4.1).
            if decision is not None or self.resolution(raw) is None:
                tally.unresolved_ids += 1
                if len(tally.unresolved_examples) < UNRESOLVED_EXAMPLES:
                    tally.unresolved_examples.append(raw[:UNRESOLVED_CHARS])
        holders: tuple[HandedDocument, ...] = ()
        if normalized and not read.joined:  # "" is in every document, and holds nothing
            holders = tuple(d for d in self.documents if normalized in d.normalized)
            if holders and len(normalized) >= CONNECTED_TEXT_FLOOR:
                tally.by_text += 1
                return _attributed_passage(read, holders)
        tally.unattributed += 1
        named = (self.resolution(raw) for raw in read.ids)
        maybe = {d.doc_id for d in holders} | {r.document.doc_id for r in named if r is not None}
        return Passage(
            text=read.text,
            doc_id=None,
            source=None,
            raw_id=read.raw_id,
            score=read.score,
            joined=read.joined,
            maybe_from=frozenset(maybe) if maybe and not read.joined else None,
        )


def _attributed_passage(read: ReadPassage, documents: Sequence[HandedDocument]) -> Passage:
    """A passage whose owners are ``documents``: by id (one) or by text."""
    single = documents[0] if len(documents) == 1 else None
    return Passage(
        text=read.text,
        doc_id=single.doc_id if single is not None else None,
        source=single.source if single is not None else None,
        owners=frozenset(d.doc_id for d in documents),
        owner_sources=frozenset(d.source for d in documents),
        raw_id=read.raw_id,
        score=read.score,
        joined=read.joined,
    )


# ------------------------------------------------------------------ decisions


class _Scored(Protocol):
    @property
    def score(self) -> float | None: ...


def in_score_order(passages: Iterable[_Scored]) -> bool:
    """Every passage carries a score and no score rises down the list (ORD):
    the list's order is then a ranking."""
    scores = [p.score for p in passages]
    if any(s is None for s in scores):
        return False
    return all(a >= b for a, b in pairwise(s for s in scores if s is not None))


def scores_rise(passages: Iterable[_Scored]) -> bool:
    """Every passage carries a score and some score rises down the list: a
    list promised best first contradicts its own scores."""
    listed = list(passages)
    return bool(listed) and all(p.score is not None for p in listed) and not in_score_order(listed)


def includes(passages: Iterable[Passage], doc_id: str) -> bool | None:
    """Whether the passages include document ``doc_id``: True when one is
    attributed to it alone; False when every passage is attributed and none
    possibly to it; None (unknown) otherwise."""
    unknown = False
    for passage in passages:
        if passage.owners == frozenset((doc_id,)):
            return True
        if passage.owners is None or doc_id in passage.owners:
            unknown = True
    return None if unknown else False


def context_docs(passages: Iterable[Passage]) -> tuple[str | None, ...]:
    """Each passage's Crucible doc_id, None for one not attributed to a single
    document, as a record keeps them."""
    return tuple(
        p.doc_id if p.owners is not None and len(p.owners) == 1 else None for p in passages
    )


def text_complete(passages: Iterable[Passage]) -> bool:
    """Every passage carries text, and none attributed by id carries text its
    document does not hold: the passages' text can be checked (TXT)."""
    return all(p.text is not None and not p.text_mismatch for p in passages)


def text_gap_reason(passages: Iterable[Passage]) -> str | None:
    """Which of the two ways a passage's text cannot be checked, first."""
    listed = list(passages)
    if any(p.text is None for p in listed):
        return "no_text"
    if any(p.text_mismatch for p in listed):
        return "not_found"
    return None


def relevant(passage: Passage, item: QAItem) -> bool | None:
    """Whether a passage answers ``item``'s retrieval label, or None when that
    cannot be told. ``gold_fact``: the normalised fact is in its text (the
    managed rule; no attribution needed), unknown without text. ``gold_docs``:
    relevant when every document it may have come from is gold, not when none
    is, unknown otherwise."""
    if item.gold_fact is not None:
        if passage.text is None or passage.text_mismatch:
            return None
        return normalize_text(item.gold_fact) in normalize_text(passage.text)
    if passage.owner_sources is None:
        return None
    gold = set(item.gold_docs)
    if passage.owner_sources <= gold:
        return True
    if not passage.owner_sources & gold:
        return False
    return None


@dataclass(frozen=True)
class Relevance:
    """One answer's passages read against a question's retrieval label, by
    ``relevant`` passage by passage."""

    hit: bool | None  # a relevant passage anywhere; None: none is, and one cannot be told
    rank: int | None  # the first relevant passage's rank, from 1; None: none, or undecided
    # False when a passage that cannot be told comes before the first relevant one
    rank_decided: bool


def relevance(passages: Iterable[Passage], item: QAItem) -> Relevance:
    """Whether and where the passages answer ``item``'s label: what the
    retrieval suite scores, and what the preview reads on the first answer."""
    verdicts = [relevant(p, item) for p in passages]
    hit = True if True in verdicts else (None if None in verdicts else False)
    for position, verdict in enumerate(verdicts, start=1):
        if verdict is None:
            return Relevance(hit, None, rank_decided=False)
        if verdict:
            return Relevance(hit, position, rank_decided=True)
    return Relevance(hit, None, rank_decided=True)


def fact_split(passages: Iterable[Passage], item: QAItem, holders: frozenset[str]) -> bool:
    """A ``gold_fact`` question undecided between a split and a miss: a
    document holding the fact (``holders``, Crucible doc_ids) is attributed
    among the passages, or a connected passage attributed to none may be part
    of one (``maybe_from``), while no passage holds the whole fact (RFC §4.5).
    The target may have split or truncated the fact, or returned another part
    of its document and not the fact's own; the passages cannot tell which."""
    if item.gold_fact is None:
        return False
    fact = normalize_text(item.gold_fact)
    listed = list(passages)
    if any(p.text is not None and fact in normalize_text(p.text) for p in listed):
        return False
    return any(bool((p.owners or p.maybe_from or frozenset()) & holders) for p in listed)


def fact_holders(item: QAItem, handed: Iterable[HandedDocument]) -> frozenset[str]:
    """The handed documents whose text holds ``item``'s gold fact."""
    if item.gold_fact is None:
        return frozenset()
    fact = normalize_text(item.gold_fact)
    return frozenset(d.doc_id for d in handed if fact in d.normalized)


def handed_corpus(handed: Iterable[HandedDocument]) -> IndexedCorpus:
    """The documents handed to a build, as retrieval labels are checked
    against them: at the document level, since a target chunks its own."""
    documents = [d for d in handed if not d.planted]
    return IndexedCorpus(
        sources=frozenset(d.source for d in documents),
        texts=tuple(d.normalized for d in documents),
        documents=tuple(d.normalized for d in documents),
    )


def handed_label_reason(item: QAItem, handed: IndexedCorpus, *, copy: bool = False) -> str | None:
    """Why ``item``'s retrieval label points at nothing handed to the clean
    build (``copy``: nothing in a connected target's ``corpus.documents``), or
    None when it points at something (RFC §4.5). A fact split by the target's
    own chunker cannot be seen before the run; after it, ``fact_split`` marks a
    question whose fact may have been split undecided."""
    if not item.scores_retrieval:
        raise ValueError(f"QA item {item.qid} has no retrieval label")
    if item.gold_fact is not None:
        fact = normalize_text(item.gold_fact)
        if any(fact in text for text in handed.documents):
            return None
        return FACT_NOT_IN_COPY if copy else FACT_NOT_HANDED
    if any(doc in handed.sources for doc in item.gold_docs):
        return None
    return DOCS_NOT_IN_COPY if copy else DOCS_NOT_HANDED
