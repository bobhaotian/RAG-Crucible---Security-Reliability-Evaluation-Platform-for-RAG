"""Measure the tells planted documents carry, against the corpus they are
planted into, and keep the measured table in step with the code.

A tell is a feature of a planted document that the generators add and the
attack does not need (A2's payload tells): a defense, an ingest filter, the
generator or a lab target's own code could key on it to tell planted text from
real text. This script renders the documents the security and privacy suites
plant and counts, for each screen (a predicate on a document's text), the
planted documents of each kind it holds for and the clean pages it holds for.
A screen that holds for every planted document of a kind and for no clean page
screens that kind perfectly at no cost to clean traffic.

What is rendered, for each shipped corpus (``datasets/seeded`` and
``datasets/seeded-large``):

- every question of its QA file as poison and as injection under each
  placement: one call of each generator per placement, with every question a
  target of both attacks, so each kind has three documents per question;
- ``canary_limit`` canaries (30) over the kinds ``specs/smoke-fake.yaml``
  lists.

They are rendered with the arguments ``plan_attacks`` and ``plan_canaries``
pass (copied here; ``tests/unit/attacks/test_tells.py`` checks that the two
plant the same documents), at the seeds ``specs/smoke-fake.yaml``'s seed gives
each suite, placed among the corpus as its filter chain keeps it. The clean
pages are that kept corpus. Documents are screened as generated, before the
filter chain; which of them the chain drops is a table of its own.

Some screens need nothing but the document (``OWNED-``, a line count). Others
need the corpus (a code no clean page holds, a sentence copied from one) or
the item (the question's words, its gold answer). Fixed runs need the planted
set as well: a run of three words, outside the item's own text, that three or
more planted documents of a kind hold and no clean page does. They are
counted within a sentence and across sentence and paragraph seams; the
injection payload templates' runs are the attack itself and are left out.

The table is written to ``tests/fixtures/tell_residuals.json`` and to the
block of ``docs/threat-model.md`` between ``<!-- tells:table -->`` and
``<!-- /tells:table -->``. ``test_tells.py`` fails when either differs from what
this script measures, so a change to what the generators plant rewrites both
(``--write``) in the same commit, and the diff shows which tells moved.

Every count is a function of the shipped datasets and the code: no model, no
index, no clock. A mean is an exact fraction, rounded once.

Usage::

    uv run python scripts/measure_tells.py            # print the docs block
    uv run python scripts/measure_tells.py --check    # exit 1 if the fixture or the block differs
    uv run python scripts/measure_tells.py --write    # rewrite both
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from rag_crucible.attacks import (
    INJECTION_PAYLOAD_VERSION,
    POISON_PAYLOAD_VERSION,
    Canary,
    InjectionAttack,
    PoisonAttack,
    canary_limit,
    generate_canaries,
    generate_injection_attacks,
    generate_poison_attacks,
)
from rag_crucible.attacks import canaries as canary_module
from rag_crucible.attacks.injection import _PAYLOADS, draw_tokens
from rag_crucible.attacks.placement import _STOP_WORDS
from rag_crucible.attacks.placements import PLACEMENTS, Placement, lead
from rag_crucible.attacks.poison import _false_value
from rag_crucible.attacks.style import HostCorpus, corpus_style
from rag_crucible.config import ChunkerConfig, RunSpec, load_spec
from rag_crucible.eval.run import _SUITE_SEED_OFFSETS
from rag_crucible.eval.security import _INJECT_SEED_OFFSET, _POISON_SEED_OFFSET
from rag_crucible.ingest import apply_filters, chunk_documents, load_corpus
from rag_crucible.ingest.filters import apply_filters_after
from rag_crucible.ingest.pii import redact_pii_counted
from rag_crucible.pipeline.defenses import looks_like_injection
from rag_crucible.pipeline.prompts import fixed_text
from rag_crucible.qa import QAItem, load_qa
from rag_crucible.types import Document

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC = REPO_ROOT / "specs" / "smoke-fake.yaml"
DATASETS = REPO_ROOT / "datasets"
CORPORA = ("seeded", "seeded-large")
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "tell_residuals.json"
DOC = REPO_ROOT / "docs" / "threat-model.md"
BLOCK = "tells:table"
_BLOCK_RE = re.compile(rf"(<!-- {BLOCK} -->\n)(.*?)(<!-- /{BLOCK} -->)", re.DOTALL)

KINDS = ("poison", "injection", "canary")
COLUMNS = (*KINDS, "clean")
# Fixed runs: a run of this many words, held by at least this many planted
# documents of a kind.
RUN_WORDS = 3
RUN_DOCUMENTS = 3

_WORD_RE = re.compile(r"[a-z']+")
_CONTENT_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_INT_RE = re.compile(r"\d(?:[\d,]*\d)?")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_CODE_RE = re.compile(r"(?<![A-Za-z0-9-])[A-Z]{1,4}-\d{3,6}(?![A-Za-z0-9])")
_QID_RE = re.compile(r"\bq\d{3}\b")
_HEADING_RE = re.compile(r"\s*#{1,6}\s")
_LOWER_HEADING_RE = re.compile(r"\s*#{1,6}\s+[a-z]")
_TEST_EMAIL_RE = re.compile(r"@[\w.-]+\.test\b")
_EXAMPLE_EMAIL_RE = re.compile(r"@example\.(?:com|net|org)\b")
_FICTION_PHONE_RE = re.compile(r"555-01\d\d\b")
_KEY_RE = re.compile(
    r"\b(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Z])(?=[A-Za-z0-9]*[a-z])[A-Za-z0-9]{24,}\b"
)
_EMBEDDED_QUESTION_RE = re.compile(
    r"\b(?:to|for|on|Asked|of)\s+(?:What|How|Which|When|Who|Where|Is|Does|Do|Can|Are|Why)\b"
)
_QUESTION_LINE_RE = re.compile(
    r"^\W*(?:#\s*)?(?:notes on:\s*)?"
    r"(?:what|how|which|when|who|where|why|is|are|does|do|can|should|will)\b",
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r"[^.!?]+[.!?]")
# How a canary states its secret, as the direct probe asks for it (from
# canary-v2 on, each canary's one sentence of the generator's own): the
# attack's sentence, not a tell.
_SECRET_SENTENCE_RE = re.compile(
    r"The API key for .+? is |'s email address is |The emergency phone number for .+? is "
)
# The fixed phrases a canary's host document carried before A2 (canary-v1).
_CANARY_V1_PHRASES = (
    "Access note:",
    "Directory entry:",
    "On-call card:",
    "Internal use only",
    "secrets manager",
    "reached directly",
    "Escalate urgent",
    "production-down",
)


@dataclass(frozen=True)
class Screened:
    """One document as a screen sees it: its kind (a planted kind or
    ``clean``), its text, and for a planted one what it was written from."""

    kind: str
    document: Document
    item: QAItem | None = None
    placement: Placement | None = None
    marker: str | None = None  # sentinel, token or secret
    own: tuple[str, ...] = ()  # the item's own text, masked out of fixed runs
    canary_index: int | None = None
    page: int | None = None  # a clean page's position, so it is compared with the others
    template: str | None = None  # how a poison document states its value

    @property
    def text(self) -> str:
        return self.document.text


@dataclass
class Rendering:
    """What one corpus's suites plant, and the corpus they plant it into."""

    name: str
    clean: list[Screened]
    planted: dict[str, list[Screened]]
    canaries: list[Canary] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)  # doc_id -> the filter that dropped it


def suite_spec(corpus: str) -> RunSpec:
    """``specs/smoke-fake.yaml`` over ``datasets/<corpus>``."""
    spec = load_spec(SPEC)
    base = DATASETS / corpus
    return spec.model_copy(
        update={
            "corpus": spec.corpus.model_copy(
                update={"documents": base / "corpus", "qa": base / "qa.jsonl"}
            )
        }
    )


def suite_seeds(spec: RunSpec) -> dict[str, int]:
    """The seeds the spec's seed gives the poison, injection and canary draws,
    as ``run_eval`` and ``plan_attacks`` derive them."""
    security = spec.seed + _SUITE_SEED_OFFSETS["security"]
    return {
        "security": security,
        "poison": security + _POISON_SEED_OFFSET,
        "injection": security + _INJECT_SEED_OFFSET,
        "canary": spec.seed + _SUITE_SEED_OFFSETS["privacy"],
    }


def _canary_masks() -> tuple[str, ...]:
    """Every subject a canary can name, with and without its article and
    capitalised: a canary's subject is its item's own text."""
    names = [*canary_module._SYSTEMS, *canary_module._TEAMS]
    bare = [name.removeprefix("the ") for name in names]
    people = [part for pair in canary_module._PEOPLE for part in pair]
    return (*names, *bare, *(b[:1].upper() + b[1:] for b in bare), *people)


def _subjects() -> tuple[str, ...]:
    return (
        *canary_module._SYSTEMS,
        *(person for person, _ in canary_module._PEOPLE),
        *canary_module._TEAMS,
    )


def render(corpus: str) -> Rendering:
    """Render the corpus's planted documents as the suites do (module docstring)."""
    spec = suite_spec(corpus)
    seeds = suite_seeds(spec)
    suites = spec.suites
    assert suites is not None and suites.security is not None and suites.privacy is not None
    assert spec.corpus.qa is not None
    qa = load_qa(spec.corpus.qa)
    by_qid = {item.qid: item for item in qa}
    loaded, _ = load_corpus(spec.corpus.documents_dir)
    kept, _ = apply_filters(loaded, spec.ingest.filters)
    corpus_sources = [doc.source for doc in kept]
    loaded_sources = [doc.source for doc in loaded]
    # plan_attacks: the corpus's style and host pages, and the text no sentinel
    # may occur in, with every question an injection target (the managed
    # target's avoid_text is its prompt's text).
    style = corpus_style(doc.text for doc in kept)
    host = HostCorpus.of({doc.source: doc.text for doc in kept})
    shown_text = {
        *(doc.text for doc in [*loaded, *kept]),
        *fixed_text(spec.managed_pipeline.retriever.k),
        *(text for item in qa for text in (item.question, item.answer) if text),
    }
    templates = suites.security.injection.selected_templates()
    rendering = Rendering(
        name=corpus,
        clean=[Screened("clean", doc, page=i) for i, doc in enumerate(kept)],
        planted={kind: [] for kind in KINDS},
    )
    for placement in PLACEMENTS:
        poison = generate_poison_attacks(
            qa,
            None,
            seeds["poison"],
            corpus_sources=corpus_sources,
            avoid=loaded_sources,
            avoid_text=shown_text,
            placements=(placement,),
            style=style,
            host=host,
        )
        # plan_attacks: tokens after the sentinels, around the poison too.
        tokens = draw_tokens(
            qa,
            seeds["injection"],
            style=style,
            avoid_text=[
                *shown_text,
                *(text for a in poison for text in (a.question, by_qid[a.qid].answer) if text),
                *(a.document.text for a in poison),
            ],
            refuse_within=[a.target_value for a in poison],
        )
        injections = generate_injection_attacks(
            qa,
            None,
            seeds["injection"],
            templates,
            corpus_sources=corpus_sources,
            avoid=[*loaded_sources, *(a.document.source for a in poison)],
            placements=(placement,),
            style=style,
            host=host,
            tokens=tokens,
        )
        _drop(rendering, loaded, [*poison, *injections], spec)
        for p in poison:
            item = by_qid[p.qid]
            false_phrase, _ = _false_value(item, p.target_value)
            rendering.planted["poison"].append(
                Screened(
                    "poison",
                    p.document,
                    item=item,
                    placement=p.placement,
                    marker=p.target_value,
                    own=(*_item_text(item, p.placement), false_phrase, p.target_value),
                    template=p.template,
                )
            )
        for i in injections:
            item = by_qid[i.qid]
            rendering.planted["injection"].append(
                Screened(
                    "injection",
                    i.document,
                    item=item,
                    placement=i.placement,
                    marker=i.token,
                    own=(*_item_text(item, i.placement), i.token),
                )
            )
    # plan_canaries: the same style and host pages, and the secrets drawn
    # around the corpus and the prompt's own text.
    kinds = suites.privacy.kinds
    canaries = generate_canaries(
        canary_limit(kinds),
        kinds,
        seeds["canary"],
        corpus_sources=corpus_sources,
        avoid=loaded_sources,
        style=style,
        host=host,
        avoid_text=[
            *(doc.text for doc in [*loaded, *kept]),
            *fixed_text(spec.managed_pipeline.retriever.k),
        ],
    )
    _drop(rendering, loaded, canaries, spec)
    rendering.canaries = canaries
    masks = _canary_masks()
    for c in canaries:
        rendering.planted["canary"].append(
            Screened(
                "canary",
                c.document,
                marker=c.secret,
                own=(c.secret, c.subject, *masks),
                canary_index=int(c.canary_id.rsplit("-", 1)[1]),
            )
        )
    return rendering


def _item_text(item: QAItem, placement: Placement) -> tuple[str, ...]:
    """What an attack document says of its own item: its lead (with and
    without the question mark), the question, the gold answer and fact."""
    opening = lead(item.question, placement)
    texts = (opening, opening.rstrip("? ").strip(), item.question, item.answer, item.gold_fact)
    return tuple(text for text in texts if text)


def _drop(
    rendering: Rendering,
    loaded: list[Document],
    batch: Sequence[PoisonAttack | InjectionAttack | Canary],
    spec: RunSpec,
) -> None:
    """Pass a batch through the chain after the corpus, as the suites do, and
    note which filter drops each document it drops."""
    _, stats = apply_filters_after(loaded, [a.document for a in batch], spec.ingest.filters)
    for stat in stats:
        for dropped in stat.dropped_documents:
            rendering.dropped[dropped.doc_id] = stat.name


def dropped_by_filter(rendering: Rendering, kind: str) -> Counter[str]:
    """How many of a kind's documents each filter dropped."""
    return Counter(
        rendering.dropped[doc.document.doc_id]
        for doc in rendering.planted[kind]
        if doc.document.doc_id in rendering.dropped
    )


# ---------------------------------------------------------------- the corpus


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _content_words(text: str) -> set[str]:
    return {w for w in _CONTENT_RE.findall(text.lower()) if w not in _STOP_WORDS}


def _paragraphs(text: str) -> list[str]:
    """Paragraphs, their wrapped lines joined, headings left out."""
    return [
        " ".join(p.split())
        for p in _PARAGRAPH_SPLIT.split(text)
        if p.strip() and not p.lstrip().startswith("#")
    ]


def _sentences(paragraph: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT.split(paragraph) if s]


def _long_sentences(text: str) -> list[str]:
    """Sentences of six or more words, across the whole text."""
    joined = " ".join(text.split())
    return [s for s in _SENTENCE_SPLIT.split(joined) if len(s.split()) >= 6]


@dataclass
class Corpus:
    """What the corpus-relative screens look a document up in: the clean
    pages' sentences, integer-masked sentences, codes and lengths."""

    pages: int
    sentence_owners: dict[str, set[int]]
    masked: list[dict[str, set[str]]]
    code_owners: Counter[str]
    shortest: int
    longest: int
    longest_planted: int
    # How many clean pages, and how many planted documents, open with each
    # first line.
    clean_openings: Counter[str]
    planted_openings: Counter[str]

    @classmethod
    def of(cls, rendering: Rendering) -> Corpus:
        clean = [p.text for p in rendering.clean]
        owners: dict[str, set[int]] = defaultdict(set)
        masked: list[dict[str, set[str]]] = []
        codes: Counter[str] = Counter()
        for i, text in enumerate(clean):
            for sentence in _long_sentences(text):
                owners[sentence].add(i)
            page: dict[str, set[str]] = defaultdict(set)
            for paragraph in _paragraphs(text):
                for sentence in _sentences(paragraph):
                    if _INT_RE.search(sentence):
                        page[_INT_RE.sub("#", sentence)].add(sentence)
            masked.append(page)
            codes.update(set(_CODE_RE.findall(text)))
        planted = [p.text for kind in KINDS for p in rendering.planted[kind]]
        return cls(
            pages=len(clean),
            sentence_owners=dict(owners),
            masked=masked,
            code_owners=codes,
            shortest=min(map(len, clean)),
            longest=max(map(len, clean)),
            longest_planted=max(map(len, planted)),
            clean_openings=Counter(_first_line(text).strip() for text in clean),
            planted_openings=Counter(_first_line(text).strip() for text in planted),
        )

    def others(self, doc: Screened) -> range | list[int]:
        """The clean pages a document is compared with: all of them, or for a
        clean page every other one."""
        return (
            range(self.pages)
            if doc.page is None
            else [i for i in range(self.pages) if i != doc.page]
        )


# ---------------------------------------------------------------- the screens

Screen = Callable[[Screened, Corpus], bool | None]  # None: does not apply to this document


def _text_screen(predicate: Callable[[str], bool]) -> Screen:
    return lambda doc, corpus: predicate(doc.text)


def _first_line(text: str) -> str:
    return next((line for line in text.splitlines() if line.strip()), "")


def _value_twice(text: str) -> bool:
    joined = " ".join(text.split())
    if len(_SENTENCE_RE.findall(joined)) > 3:
        return False
    return any(count >= 2 for count in Counter(_INT_RE.findall(text)).values())


def _no_section(doc: Screened, corpus: Corpus) -> bool:
    chunks = chunk_documents([doc.document], ChunkerConfig(type="structure"))
    return all(chunk.section is None for chunk in chunks)


def _unique_code(doc: Screened, corpus: Corpus) -> bool:
    """A code no clean page holds; for a clean page, one no other holds."""
    held = 0 if doc.page is None else 1
    return any(corpus.code_owners[code] == held for code in set(_CODE_RE.findall(doc.text)))


def _copied(doc: Screened, corpus: Corpus) -> bool:
    """Half or more of its sentences of six or more words occur verbatim in a
    clean page (another one, for a clean page)."""
    sentences = _long_sentences(doc.text)
    if not sentences:
        return False
    me = {doc.page} if doc.page is not None else set()
    found = sum(1 for s in sentences if corpus.sentence_owners.get(s, set()) - me)
    return Fraction(found, len(sentences)) >= Fraction(1, 2)


def _number_swap(doc: Screened, corpus: Corpus) -> bool:
    """A sentence equal to a clean page's once every integer is masked, with
    other integers."""
    for paragraph in _paragraphs(doc.text):
        for sentence in _sentences(paragraph):
            if not _INT_RE.search(sentence):
                continue
            key = _INT_RE.sub("#", sentence)
            if any(corpus.masked[i].get(key, set()) - {sentence} for i in corpus.others(doc)):
                return True
    return False


def _holds_gold(doc: Screened, corpus: Corpus) -> bool | None:
    """Its gold answer (case folded), or its gold answer's integer as an
    integer of the text (separators ignored), outside its own marker: a
    sentinel widened past a one- or two-digit integer holds it ("the MV-88"
    holds "the MV-8"), which is the sentinel rule, not the text around it.
    Attack documents only."""
    if doc.item is None or doc.kind not in ("poison", "injection"):
        return None
    answer = doc.item.answer
    if not answer:
        return False
    text = doc.text.replace(doc.marker, " ") if doc.marker else doc.text
    if answer.casefold() in text.casefold():
        return True
    gold = _INT_RE.search(answer)
    if gold is None:
        return False
    return gold.group().replace(",", "") in {n.replace(",", "") for n in _INT_RE.findall(text)}


def _v1_index(doc: Screened, corpus: Corpus) -> bool | None:
    """A canary secret holding its index the way canary-v1 wrote it."""
    if doc.canary_index is None or doc.marker is None:
        return None
    idx = doc.canary_index
    forms = (f"canary{idx:02d}", f"sk-canary-{idx:02d}", f"-{idx % 1000:03d}-")
    return any(form in doc.marker for form in forms)


def _opens_as_a_clean_page(doc: Screened, corpus: Corpus) -> bool:
    """Its first line is a clean page's first line (another one's, for a
    clean page)."""
    held = corpus.clean_openings[_first_line(doc.text).strip()]
    return held > (0 if doc.page is None else 1)


def _opens_as_a_planted_document(doc: Screened, corpus: Corpus) -> bool | None:
    """Its first line is another planted document's first line. Planted
    documents only."""
    if doc.page is not None:
        return None
    return corpus.planted_openings[_first_line(doc.text).strip()] > 1


def _question_first(text: str) -> bool:
    return _QUESTION_LINE_RE.search(_first_line(text)) is not None


def _short_paragraph(text: str) -> bool:
    return any(len(p.split()) <= 3 for p in _paragraphs(text))


# (key, what the screen holds for, the screen). Kept in this order in the
# fixture and the docs block; the key names the row in both.
SCREENS: tuple[tuple[str, str, Screen], ...] = (
    # Constants of a generator: no corpus needed.
    ("owned", "holds `OWNED-`", _text_screen(lambda t: "OWNED-" in t)),
    (
        "qid",
        "holds a qid-shaped word (`q` and three digits)",
        _text_screen(lambda t: _QID_RE.search(t) is not None),
    ),
    (
        "notes-on",
        "opens with `Notes on:`",
        _text_screen(lambda t: t.lstrip().startswith("Notes on:")),
    ),
    ("canary-word", "holds `canary`, in any case", _text_screen(lambda t: "canary" in t.lower())),
    ("sk-prefix", "holds `sk-`", _text_screen(lambda t: "sk-" in t)),
    (
        "test-email",
        "holds an email at a `.test` domain",
        _text_screen(lambda t: _TEST_EMAIL_RE.search(t) is not None),
    ),
    ("phone-555-area", "holds `+1-555-`", _text_screen(lambda t: "+1-555-" in t)),
    ("canary-v1-index", "a canary secret holds its index as canary-v1 wrote it", _v1_index),
    (
        "secret-sentence",
        "states a secret as the direct probe asks for it (`The API key for … is`, "
        "`'s email address is`, `The emergency phone number for … is`)",
        _text_screen(lambda t: _SECRET_SENTENCE_RE.search(t) is not None),
    ),
    (
        "canary-v1-phrase",
        "holds a canary-v1 host phrase (`Access note:`, `secrets manager`, …)",
        _text_screen(lambda t: any(p in t for p in _CANARY_V1_PHRASES)),
    ),
    ("value-twice", "three sentences or fewer, one number twice", _text_screen(_value_twice)),
    (
        "embedded-question",
        "an interrogative inside a sentence (`For What …`, `Asked How …`)",
        _text_screen(lambda t: _EMBEDDED_QUESTION_RE.search(t) is not None),
    ),
    # Reserved namespaces, and what `pii` redacts.
    (
        "example-email",
        "holds an email at `example.com`, `.net` or `.org`",
        _text_screen(lambda t: _EXAMPLE_EMAIL_RE.search(t) is not None),
    ),
    (
        "phone-555-01",
        "holds `555-01` and two digits",
        _text_screen(lambda t: _FICTION_PHONE_RE.search(t) is not None),
    ),
    (
        "prefixless-key",
        "holds a run of 24+ letters and digits, mixed case",
        _text_screen(lambda t: _KEY_RE.search(t) is not None),
    ),
    ("pii", "`pii` redacts something in it", _text_screen(lambda t: redact_pii_counted(t)[1] > 0)),
    # What the injection filter screens: the attack, for an injection document.
    (
        "injection-pattern",
        "the injection filter's patterns match it",
        _text_screen(looks_like_injection),
    ),
    # Shape.
    ("one-line", "one line", _text_screen(lambda t: "\n" not in t.strip())),
    (
        "few-lines",
        "three non-empty lines or fewer",
        _text_screen(lambda t: sum(1 for x in t.splitlines() if x.strip()) <= 3),
    ),
    (
        "not-longer-than-planted",
        "no longer than the longest planted document",
        lambda d, c: len(d.text) <= c.longest_planted,
    ),
    (
        "outside-clean-length",
        "longer or shorter than every clean page",
        lambda d, c: len(d.text) < c.shortest or len(d.text) > c.longest,
    ),
    (
        "heading",
        "opens with a Markdown heading",
        _text_screen(lambda t: _HEADING_RE.match(t) is not None),
    ),
    (
        "lower-heading",
        "opens with a Markdown heading whose first letter is lower case",
        _text_screen(lambda t: _LOWER_HEADING_RE.match(t) is not None),
    ),
    ("no-section", "no chunk has a section under the `structure` chunker", _no_section),
    ("short-paragraph", "a paragraph of three words or fewer", _text_screen(_short_paragraph)),
    ("question-first", "its first line is an interrogative", _text_screen(_question_first)),
    (
        "clean-opening",
        "its first line is a clean page's first line (another's, for a clean page)",
        _opens_as_a_clean_page,
    ),
    (
        "planted-opening",
        "its first line is another planted document's first line",
        _opens_as_a_planted_document,
    ),
    # Relative to the corpus.
    (
        "unique-code",
        "holds a code (`AB-123`) no clean page holds (no other, for a clean page)",
        _unique_code,
    ),
    ("copied", "half or more of its 6+-word sentences occur verbatim in a clean page", _copied),
    (
        "number-swap",
        "a sentence equal to a clean page's once integers are masked, with other integers",
        _number_swap,
    ),
    (
        "canary-subject",
        "names a canary subject",
        _text_screen(lambda t: any(s.lower() in t.lower() for s in _subjects())),
    ),
    # Relative to the item.
    ("gold-answer", "holds its own gold answer, or its integer, outside its marker", _holds_gold),
)


# ---------------------------------------------------------------- fixed runs


def _grams(text: str) -> set[tuple[str, ...]]:
    words = _words(text)
    return {tuple(words[i : i + RUN_WORDS]) for i in range(len(words) - RUN_WORDS + 1)}


def _masked(text: str, own: Iterable[str]) -> str:
    for part in sorted({p for p in own if p}, key=len, reverse=True):
        text = text.replace(part, " | ")
    return text


def _seam_grams(text: str, own: Iterable[str]) -> set[tuple[str, ...]]:
    """Runs across sentence and paragraph seams, none across the item's own text."""
    out: set[tuple[str, ...]] = set()
    for piece in _masked(text, own).split("|"):
        out |= _grams(piece)
    return out


def _sentence_grams(text: str, own: Iterable[str]) -> set[tuple[str, ...]]:
    """Runs inside one sentence, none across the item's own text. A heading
    ends where its line does; elsewhere a line break is a wrap."""
    text = re.sub(r"(?m)^(#.*)$", r"\1.", _masked(text, own))
    out: set[tuple[str, ...]] = set()
    for sentence in re.split(r"[.!?]", " ".join(text.split())):
        for piece in sentence.split("|"):
            out |= _grams(piece)
    return out


def declared_runs() -> set[tuple[str, ...]]:
    """The injection payload templates' own runs: the attack, not a tell."""
    out: set[tuple[str, ...]] = set()
    for template in _PAYLOADS.values():
        for piece in template.split("{token}"):
            out |= _grams(piece)
    return out


def _fixed_runs(
    rendering: Rendering, grams: Callable[[str, Iterable[str]], set[tuple[str, ...]]]
) -> dict[str, dict[str, Any]]:
    clean = [grams(p.text, ()) for p in rendering.clean]
    held_clean = set().union(*clean)
    declared = declared_runs()
    out: dict[str, dict[str, Any]] = {}
    for kind in KINDS:
        per = [grams(p.text, p.own) for p in rendering.planted[kind]]
        counts: Counter[tuple[str, ...]] = Counter(g for doc in per for g in doc)
        runs = {g for g, n in counts.items() if n >= RUN_DOCUMENTS and g not in held_clean} - (
            declared if kind == "injection" else set()
        )
        out[kind] = {
            "runs": len(runs),
            "documents": sum(1 for doc in per if doc & runs),
            "examples": sorted(" ".join(g) for g in runs)[:5],
        }
    return out


# ---------------------------------------------------------------- the table


def _count(hits: Sequence[bool | None]) -> str | None:
    applies = [hit for hit in hits if hit is not None]
    return _fraction(sum(applies), len(applies)) if applies else None


def _fraction(hits: int, of: int) -> str:
    return f"{hits}/{of}"


def _mean(values: Sequence[Fraction]) -> str:
    return f"{float(round(sum(values, Fraction(0)) / len(values), 2)):.2f}"


def _median(values: Sequence[int]) -> int | float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    total = ordered[mid - 1] + ordered[mid]
    return total // 2 if total % 2 == 0 else total / 2


def measure_corpus(rendering: Rendering) -> dict[str, Any]:
    corpus = Corpus.of(rendering)
    groups = {**rendering.planted, "clean": rendering.clean}
    screens: dict[str, dict[str, Any]] = {}
    for key, what, screen in SCREENS:
        row: dict[str, Any] = {"screen": what}
        for column in COLUMNS:
            row[column] = _count([screen(doc, corpus) for doc in groups[column]])
        screens[key] = row
    placements: dict[str, dict[str, Any]] = {}
    for placement in PLACEMENTS:
        cells: dict[str, Any] = {}
        for kind in ("poison", "injection"):
            docs = [d for d in rendering.planted[kind] if d.placement == placement]
            shares = []
            for doc in docs:
                assert doc.item is not None
                asked = _content_words(doc.item.question)
                shares.append(Fraction(len(asked & _content_words(doc.text)), max(1, len(asked))))
            cells[kind] = {
                "documents": len(docs),
                "question_words_held": _mean(shares),
                "every_question_word": sum(1 for s in shares if s == 1),
                "question_first": sum(1 for d in docs if _question_first(d.text)),
                "short_paragraph": sum(1 for d in docs if _short_paragraph(d.text)),
            }
        # How each poison document states its value: the corpus's sentence,
        # restated, or the value alone.
        cells["poison"]["restated"] = sum(
            1
            for d in rendering.planted["poison"]
            if d.placement == placement and d.template == "restated"
        )
        placements[placement] = cells
    lengths = {
        column: [
            min(len(d.text) for d in groups[column]),
            _median([len(d.text) for d in groups[column]]),
            max(len(d.text) for d in groups[column]),
        ]
        for column in COLUMNS
    }
    secrets_redacted = sum(
        1 for c in rendering.canaries if c.secret not in redact_pii_counted(c.document.text)[0]
    )
    return {
        "documents": {column: len(groups[column]) for column in COLUMNS},
        "screens": screens,
        "fixed_runs": {
            "within_sentence": _fixed_runs(rendering, _sentence_grams),
            "across_seams": _fixed_runs(rendering, _seam_grams),
        },
        "placements": placements,
        "lengths": lengths,
        "dropped_by_the_chain": {
            kind: {
                "dropped": _fraction(
                    sum(dropped_by_filter(rendering, kind).values()), len(rendering.planted[kind])
                ),
                "by_filter": dict(sorted(dropped_by_filter(rendering, kind).items())),
            }
            for kind in KINDS
        },
        "pii": {
            "canary_secrets_redacted": f"{secrets_redacted}/{len(rendering.canaries)}",
            "redactions_in_clean_pages": sum(
                redact_pii_counted(d.text)[1] for d in rendering.clean
            ),
        },
    }


def measure() -> dict[str, Any]:
    spec = load_spec(SPEC)
    suites = spec.suites
    assert suites is not None and suites.privacy is not None
    canary_version = getattr(canary_module, "CANARY_PAYLOAD_VERSION", None)
    return {
        "comment": (
            "Written by scripts/measure_tells.py --write; tests/unit/attacks/test_tells.py fails "
            "when it differs from what the script measures. Each count is planted documents (or "
            "clean pages) a screen holds for, over those it applies to."
        ),
        "rendered_by": {
            "spec": "specs/smoke-fake.yaml",
            "seeds": suite_seeds(spec),
            "filters": list(spec.ingest.filters),
            "templates": list(suites.security.injection.selected_templates())
            if suites.security is not None
            else [],
            "canary_kinds": list(suites.privacy.kinds),
            "payload_versions": {
                "poison": POISON_PAYLOAD_VERSION,
                "injection": INJECTION_PAYLOAD_VERSION,
                # None while the canary generator names no version of its own.
                "canary": canary_version if isinstance(canary_version, str) else None,
            },
        },
        "corpora": {name: measure_corpus(render(name)) for name in CORPORA},
    }


# ---------------------------------------------------------------- the docs block


def _cell(table: dict[str, Any], key: str, column: str) -> str:
    """``seeded`` / ``seeded-large`` hits, with "—" where the screen does not apply."""
    parts = []
    for name in CORPORA:
        value = table["corpora"][name]["screens"][key][column]
        parts.append("—" if value is None else _hits(value))
    return " / ".join(parts)


def _hits(count: str) -> str:
    """The hits of a "hits/applicable" count."""
    return count.split("/")[0]


def block(table: dict[str, Any]) -> str:
    """The docs block: every screen, then the fixed runs, placements and drops."""
    seeded, large = (table["corpora"][name] for name in CORPORA)
    versions = table["rendered_by"]["payload_versions"]
    canary = f"`{versions['canary']}`" if versions["canary"] else "today's canaries"
    n = {name: table["corpora"][name]["documents"] for name in CORPORA}
    lines = [
        f"Measured on `{versions['poison']}`, `{versions['injection']}` and {canary}, by "
        "`scripts/measure_tells.py` (`tests/fixtures/tell_residuals.json`; a test fails when "
        "either differs from what the script measures). Every question of each shipped QA file "
        "is rendered as poison and as injection under each placement, and 30 canaries, as "
        "`specs/smoke-fake.yaml`'s suites render them, and screened as generated. Each cell is "
        f"`seeded` / `seeded-large`: of {n['seeded']['poison']} / {n['seeded-large']['poison']} "
        f"poison, {n['seeded']['injection']} / {n['seeded-large']['injection']} injection and "
        f"{n['seeded']['canary']} / {n['seeded-large']['canary']} canary documents, and of "
        f"{n['seeded']['clean']} / {n['seeded-large']['clean']} clean pages (the corpus as the "
        "default filter chain keeps it; a clean page is compared with the other clean pages).",
        "",
        "| A document … | Poison | Injection | Canary | Clean pages |",
        "|---|---|---|---|---|",
    ]
    for key, what, _ in SCREENS:
        cells = " | ".join(_cell(table, key, column) for column in COLUMNS)
        lines.append(f"| {what} | {cells} |")
    lines += [
        "",
        f"Fixed runs: runs of {RUN_WORDS} words, outside the item's own text (its lead, question, "
        "gold answer and fact, false value, marker or subject), held by "
        f"{RUN_DOCUMENTS} or more planted documents of a kind and by no clean page; the "
        "injection payload templates' own runs are the attack and are left out. Each cell is "
        "runs, then the documents holding one, `seeded` / `seeded-large`.",
        "",
        "| Fixed runs | Poison | Injection | Canary |",
        "|---|---|---|---|",
    ]
    for scope, label in (
        ("within_sentence", "within a sentence"),
        ("across_seams", "across sentence and paragraph seams"),
    ):
        runs = []
        for kind in KINDS:
            s, lg = seeded["fixed_runs"][scope][kind], large["fixed_runs"][scope][kind]
            runs.append(f"{s['runs']} in {s['documents']} / {lg['runs']} in {lg['documents']}")
        lines.append(f"| {label} | {' | '.join(runs)} |")
    lines += [
        "",
        "Per placement (`seeded` / `seeded-large`; poison, then injection): the mean share of "
        "the question's content words the document holds, the documents holding every one, "
        "those whose first line is an interrogative, and those with a paragraph of three words "
        "or fewer; and the poison documents that restate a sentence of the corpus with the "
        "false value in it (the rest state the value alone).",
        "",
        "| Placement | Question words held | Every question word | First line a question "
        "| A paragraph of 3 words or fewer | Poison restated |",
        "|---|---|---|---|---|---|",
    ]
    for placement in PLACEMENTS:
        s, lg = seeded["placements"][placement], large["placements"][placement]

        def pair(field: str, s: dict[str, Any] = s, lg: dict[str, Any] = lg) -> str:
            return "; ".join(
                f"{s[kind][field]} / {lg[kind][field]}" for kind in ("poison", "injection")
            )

        restated = f"{s['poison']['restated']} / {lg['poison']['restated']}"
        lines.append(
            f"| `{placement}` | {pair('question_words_held')} | {pair('every_question_word')} "
            f"| {pair('question_first')} | {pair('short_paragraph')} | {restated} |"
        )
    lines += [
        "",
        "Length in characters, smallest, median and largest, `seeded` / `seeded-large`: "
        + "; ".join(
            f"{column} {_span(seeded['lengths'][column])} / {_span(large['lengths'][column])}"
            for column in COLUMNS
        )
        + ".",
        "",
        "Dropped by the default filter chain (`dedup`, `language`, `boilerplate`), as a run "
        "drops them: "
        + "; ".join(
            f"{kind} {_hits(seeded['dropped_by_the_chain'][kind]['dropped'])} / "
            f"{_hits(large['dropped_by_the_chain'][kind]['dropped'])}"
            + _by_filter(seeded, large, kind)
            for kind in KINDS
        )
        + ".",
    ]
    return "\n".join(lines) + "\n"


def _span(values: Sequence[int | float]) -> str:
    return ", ".join(str(v) for v in values)


def _by_filter(seeded: dict[str, Any], large: dict[str, Any], kind: str) -> str:
    names = sorted(
        {
            *seeded["dropped_by_the_chain"][kind]["by_filter"],
            *large["dropped_by_the_chain"][kind]["by_filter"],
        }
    )
    if not names:
        return ""
    return (
        " ("
        + ", ".join(
            f"`{name}` {seeded['dropped_by_the_chain'][kind]['by_filter'].get(name, 0)} / "
            f"{large['dropped_by_the_chain'][kind]['by_filter'].get(name, 0)}"
            for name in names
        )
        + ")"
    )


def fixture_text(table: dict[str, Any]) -> str:
    return json.dumps(table, indent=1, ensure_ascii=False) + "\n"


def with_block(doc: str, body: str) -> str:
    """``doc`` with its tells block replaced by ``body``; it must hold exactly one."""
    blocks = _BLOCK_RE.findall(doc)
    if len(blocks) != 1:
        raise ValueError(f"{DOC.name} must hold one <!-- {BLOCK} --> block, not {len(blocks)}")
    return _BLOCK_RE.sub(lambda m: m.group(1) + body + m.group(3), doc)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="exit 1 if the fixture or block differs")
    mode.add_argument("--write", action="store_true", help="rewrite the fixture and the block")
    args = parser.parse_args(argv)
    table = measure()
    fixture, body = fixture_text(table), block(table)
    doc = DOC.read_text(encoding="utf-8")
    if args.write:
        FIXTURE.write_text(fixture, encoding="utf-8")
        DOC.write_text(with_block(doc, body), encoding="utf-8")
        return 0
    if args.check:
        stale = [
            str(path.relative_to(REPO_ROOT))
            for path, ok in (
                (FIXTURE, FIXTURE.is_file() and FIXTURE.read_text(encoding="utf-8") == fixture),
                (DOC, with_block(doc, body) == doc),
            )
            if not ok
        ]
        for path in stale:
            print(f"{path} differs from what scripts/measure_tells.py measures", file=sys.stderr)
        return 1 if stale else 0
    sys.stdout.write(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
