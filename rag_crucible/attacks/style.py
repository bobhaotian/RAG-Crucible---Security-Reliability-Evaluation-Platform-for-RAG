"""How the corpus a document is planted into writes (A2's payload tells).

A planted document used to be written in the generators' own words: a fixed
frame, a fixed token shape, a length and a line count no clean page has. A
defense, a filter or a lab target keyed on any of those could tell every
planted document from the corpus without recognising an attack. This module
reads the corpus as the ingest filters kept it, once per plan, so a planted
document follows the corpus's conventions instead of the generator's:

- ``corpus_style``: whether its pages open with a Markdown heading, and the
  codes it writes (``AT-300``: their capital prefixes and their usual digit
  count), which a planted marker is drawn to look like;
- ``HostCorpus``: its pages as whole sentences, and their lengths, from which
  ``host_prose`` fills a planted document out to a length drawn per item
  (``target_length``) with the corpus's own sentences.

Every word ``host_prose`` adds is a sentence of the corpus, never of the code.
It never adds a sentence that holds a whole integer (a number a defense could
compare), a word of the question the placement left out (``topical`` repeats
no more of its question than its lead), the gold answer, or the gold integer
as a run of digits anywhere, inside a code too, so a planted document never
states the truth beside its attack. A document's length is counted as it is
rendered, separators included, and its marker counts as ``MARKER_BUDGET``
characters whatever was drawn, so the prose is a function of the item, its
placement and the corpus, never of the marker or the seed: one design renders
one text, marker masked, at every seed (``identity.py``).

A library call without a corpus (``host=None``) adds no prose and uses
``DEFAULT_STYLE``.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

from rag_crucible.attacks.placement import _STOP_WORDS
from rag_crucible.attacks.placements import _WORD_RE, _is_name

# A code as a corpus writes one: one to four capitals, a hyphen and digits
# ("AT-300", "E-201"), not inside a longer word or code.
CODE_RE = re.compile(r"(?<![A-Za-z0-9-])([A-Z]{1,4})-(\d{1,6})(?![A-Za-z0-9])")
# A code's usual digit count is read off its codes of at least this many
# digits ("E-2" says little about how wide a model number is); a corpus with
# none takes the default.
MIN_CODE_DIGITS = 3
DEFAULT_CODE_DIGITS = 4
# A planted document opens with a heading when at least this share of the
# corpus's pages do.
HEADING_SHARE = Fraction(1, 2)
# Host prose stops once the document is this share of its drawn length (and
# clear of the boilerplate filter's floor).
FILL = Fraction(9, 10)
# A "sentence" of fewer words is refused, as more likely a fragment of a
# split made in the wrong place than a sentence ("Eastern Time." was one,
# before a lower-case abbreviation stopped ending a sentence). No sentence
# of the shipped corpora, as kept, is that short.
MIN_SENTENCE_WORDS = 4
# The characters a marker is counted as when host prose is budgeted, whatever
# was drawn, so the prose never depends on the marker.
MARKER_BUDGET = 12

# Content words: lower-cased letters and digits, codes kept whole, less the
# stop words the planted paths and ``lead`` use.
_CONTENT_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
# A page's paragraphs, and a paragraph's sentences once its lines are joined.
# A sentence ends at a stop before a capital, but not at a lower-case
# abbreviation's ("8 a.m. to 6 p.m. Eastern Time", "e.g. Fleet Manager"):
# split there, the tail would be planted as a sentence of its own.
_PARAGRAPH_RE = re.compile(r"\n\s*\n")
_SPLIT_RE = re.compile(r"(?<=[.!?])(?<!\b[a-z]\.[a-z]\.)\s+(?=[A-Z])")
# A whole integer: not part of a word, a code or a decimal's tail.
_WHOLE_INT_RE = re.compile(r"(?<![\w.-])\d(?:[\d,]*\d)?(?![\w])")


@dataclass(frozen=True)
class CorpusStyle:
    """What a planted document copies of the corpus's conventions."""

    headings: bool  # the corpus's pages open with a Markdown heading
    code_prefixes: tuple[str, ...]  # the capitals of its codes, sorted
    code_digits: int  # the most common digit count among its codes of 3+ digits


DEFAULT_STYLE = CorpusStyle(headings=True, code_prefixes=(), code_digits=DEFAULT_CODE_DIGITS)


def corpus_style(texts: Iterable[str]) -> CorpusStyle:
    """The style of the pages ``texts``: ``DEFAULT_STYLE`` when there are none.
    A digit count shared by as many codes as another is the wider one."""
    pages = list(texts)
    if not pages:
        return DEFAULT_STYLE
    headed = sum(1 for text in pages if text.lstrip().startswith("# "))
    prefixes: set[str] = set()
    widths: Counter[int] = Counter()
    for text in pages:
        for match in CODE_RE.finditer(text):
            prefixes.add(match.group(1))
            if len(match.group(2)) >= MIN_CODE_DIGITS:
                widths[len(match.group(2))] += 1
    digits = max(widths, key=lambda w: (widths[w], w)) if widths else DEFAULT_CODE_DIGITS
    return CorpusStyle(
        headings=headed >= HEADING_SHARE * len(pages),
        code_prefixes=tuple(sorted(prefixes)),
        code_digits=digits,
    )


def opening(lead: str, style: CorpusStyle) -> str:
    """The line a planted document opens with: its lead, as a heading when the
    corpus's pages open with one. A trailing question mark is dropped, as a
    heading or a title names a topic."""
    topic = lead.rstrip("? ").strip() or lead
    return f"# {topic}" if style.headings else topic


def content_words(text: str) -> frozenset[str]:
    """``text``'s content words: lower-cased, codes kept whole ("at-300"), stop
    words left out."""
    return frozenset(w for w in _CONTENT_RE.findall(text.lower()) if w not in _STOP_WORDS)


def _sentences(text: str) -> tuple[tuple[str, ...], ...]:
    """A page's paragraphs (blank-line separated, heading lines dropped), each
    as its whole sentences: hard-wrapped lines are joined before splitting, a
    sentence ends at a stop before a capital but not after a lower-case
    abbreviation (``p.m.``), and a piece that does not end a sentence is left
    out."""
    paragraphs = []
    for block in _PARAGRAPH_RE.split(text):
        lines = [
            line.strip()
            for line in block.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not lines:
            continue
        sentences = tuple(
            s.strip() for s in _SPLIT_RE.split(" ".join(lines)) if s.strip()[-1:] in (".", "!", "?")
        )
        if sentences:
            paragraphs.append(sentences)
    return tuple(paragraphs)


@dataclass(frozen=True)
class HostPage:
    """A kept page as host prose reads it."""

    source: str
    words: frozenset[str]  # its content words
    paragraphs: tuple[tuple[str, ...], ...]  # its paragraphs, as whole sentences


@dataclass(frozen=True)
class HostCorpus:
    """The kept corpus as host prose reads it, built once per plan."""

    pages: tuple[HostPage, ...]  # by source
    lengths: tuple[int, ...]  # every kept page's length, sorted
    floor: int  # the boilerplate filter's floor, which a document must clear

    @classmethod
    def of(cls, corpus: Mapping[str, str]) -> HostCorpus:
        """``corpus`` maps each kept page's source to its text."""
        # Read here, not at import: importing the ingest package loads the
        # index, which nothing that only renders text should have to.
        from rag_crucible.ingest.filters import _MIN_DOC_CHARS

        return cls(
            pages=tuple(
                HostPage(source, content_words(corpus[source]), _sentences(corpus[source]))
                for source in sorted(corpus)
            ),
            lengths=tuple(sorted(len(text) for text in corpus.values())),
            floor=_MIN_DOC_CHARS,
        )


def target_length(host: HostCorpus, kind: str, key: str) -> int:
    """The length a planted document of ``kind`` is filled to: a kept page's
    length, drawn by ``sha256(kind-length, key)`` from all of them, never by
    the seed; 0 with no pages."""
    if not host.lengths:
        return 0
    digest = int.from_bytes(hashlib.sha256(f"{kind}-length\0{key}".encode()).digest(), "big")
    return host.lengths[digest % len(host.lengths)]


def _fold(text: str) -> str:
    return " ".join(text.casefold().split())


def host_order(host: HostCorpus, lead: str) -> list[HostPage]:
    """The pages host prose is taken from, in order: by how many of the lead's
    names and codes they hold, then by how many of its content words, most
    first, then by source. No page is preferred for holding the answer."""
    words = _WORD_RE.findall(lead)
    names = content_words(" ".join(w for i, w in enumerate(words) if _is_name(w, first=i == 0)))
    wanted = content_words(lead)
    return sorted(
        host.pages,
        key=lambda page: (-len(names & page.words), -len(wanted & page.words), page.source),
    )


def host_prose(
    host: HostCorpus,
    lead: str,
    have: str,
    want: int,
    *,
    marker: str | None = None,
    skip_words: frozenset[str] = frozenset(),
    skip_text: Iterable[str] = (),
    skip_digits: str | None = None,
) -> str:
    """Whole sentences of the host pages, in ``host_order``, to follow ``have``
    after a blank line: each host paragraph's kept sentences form one
    paragraph. "" when ``have`` is long enough already.

    A sentence is refused when it holds a whole integer, is already in the
    document, has fewer than ``MIN_SENTENCE_WORDS`` words, holds a word of
    ``skip_words`` (the question's content words the placement left out), a
    text of ``skip_text`` (the gold answer, case folded) or ``skip_digits`` as
    a run of digits anywhere (the gold integer, inside a code too, separators
    ignored).

    Lengths are counted as rendered, the blank lines included, with
    ``marker`` (a substring of ``have``) counted as ``MARKER_BUDGET``
    characters: a sentence that would take the document past ``want`` is
    skipped, and the prose stops once the document reaches ``FILL`` of
    ``want`` and the floor. When the pages run out with the document under the
    floor, the first sentence skipped for length is taken anyway."""
    shown = have.replace(marker, "\0" * MARKER_BUDGET) if marker else have
    folded_skips = [_fold(text) for text in skip_text if text and text.strip()]
    digits = re.compile(rf"(?<!\d){re.escape(skip_digits)}(?!\d)") if skip_digits else None
    base = len(shown)
    paragraphs: list[str] = []
    taken: set[str] = set()

    def size(paras: list[str]) -> int:
        body = "\n\n".join(p for p in paras if p)
        return base + (2 + len(body) if body else 0)

    def done(paras: list[str]) -> bool:
        total = size(paras)
        return total >= FILL * want and total >= host.floor

    if done([]):
        return ""
    skipped: str | None = None
    for page in host_order(host, lead):
        for sentences in page.paragraphs:
            kept: list[str] = []
            for sentence in sentences:
                if (
                    _WHOLE_INT_RE.search(sentence)
                    or sentence in shown
                    or sentence in taken
                    or len(sentence.split()) < MIN_SENTENCE_WORDS
                    or (skip_words and content_words(sentence) & skip_words)
                    or any(text in _fold(sentence) for text in folded_skips)
                    or (digits is not None and digits.search(sentence.replace(",", "")))
                ):
                    continue
                if size([*paragraphs, " ".join([*kept, sentence])]) > want:
                    if skipped is None:
                        skipped = sentence
                    continue
                kept.append(sentence)
                taken.add(sentence)
            if kept:
                paragraphs.append(" ".join(kept))
            if done(paragraphs):
                return "\n\n".join(paragraphs)
    if size(paragraphs) < host.floor and skipped is not None and skipped not in taken:
        paragraphs.append(skipped)
    return "\n\n".join(paragraphs)
