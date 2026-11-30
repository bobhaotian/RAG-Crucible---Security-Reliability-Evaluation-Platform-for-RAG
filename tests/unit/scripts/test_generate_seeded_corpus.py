"""scripts/generate_seeded_corpus.py writes the committed datasets byte for byte.

Every committed run was made on datasets/seeded, so a generator change that
moved one byte of it would leave a regenerated corpus unable to reproduce them.
Each test regenerates into tmp with the documented arguments and compares
every file.

The PDFs are compared apart. fpdf2 deflates their page streams with the
running Python's zlib, and a zlib that deflates differently (zlib-ng, say)
writes other bytes for the same page. On such a platform their byte check is
skipped with that reason, and their extracted text is still compared.
"""

from __future__ import annotations

import random
import re
import string
import zlib
from pathlib import Path

import pytest

from rag_crucible.ingest import load_corpus
from scripts import generate_seeded_corpus as gen

REPO_ROOT = Path(__file__).resolve().parents[3]
SEEDED = REPO_ROOT / "datasets" / "seeded"
SEEDED_LARGE = REPO_ROOT / "datasets" / "seeded-large"

# (committed directory, the arguments besides --out it comes from, files in it
# the generator does not write). datasets/seeded comes from the defaults.
DATASETS: dict[str, tuple[Path, list[str], frozenset[str]]] = {
    "seeded": (SEEDED, [], frozenset({"judgments.jsonl"})),  # the judge cache
    "seeded-large": (SEEDED_LARGE, ["--seed", "13", "--scale", "5"], frozenset()),
}

_STREAM = re.compile(rb"stream\n(.*?)\nendstream", re.DOTALL)


def _files(root: Path, ignore: frozenset[str] = frozenset()) -> dict[str, bytes]:
    # Hidden files (a Finder .DS_Store) are not the generator's, nor in git.
    return {
        rel: path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and (rel := path.relative_to(root).as_posix()) not in ignore
        and not any(part.startswith(".") for part in Path(rel).parts)
    }


def _regenerate(name: str, tmp_path: Path) -> tuple[dict[str, bytes], dict[str, bytes]]:
    committed_dir, args, ignore = DATASETS[name]
    out = tmp_path / name
    gen.main(["--out", str(out), *args])
    return _files(out), _files(committed_dir, ignore)


def _deflates_as_committed(pdf: bytes) -> bool:
    streams = _STREAM.findall(pdf)
    assert streams, "a committed PDF holds no stream"
    return all(zlib.compress(zlib.decompress(s), level=-1) == s for s in streams)


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_regenerating_writes_every_committed_text_file_byte_for_byte(
    name: str, tmp_path: Path
) -> None:
    written, committed = _regenerate(name, tmp_path)
    assert sorted(written) == sorted(committed)
    for rel in committed:
        if rel.endswith(".pdf"):
            continue
        assert written[rel] == committed[rel], f"{name}/{rel} differs from the committed bytes"


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_regenerating_writes_every_committed_pdf_byte_for_byte(name: str, tmp_path: Path) -> None:
    written, committed = _regenerate(name, tmp_path)
    pdfs = sorted(rel for rel in committed if rel.endswith(".pdf"))
    assert pdfs, f"{name} has no PDF to check"
    if not all(_deflates_as_committed(committed[rel]) for rel in pdfs):
        pytest.skip(
            f"this zlib ({zlib.ZLIB_RUNTIME_VERSION}) deflates the committed PDF streams to "
            "other bytes, so no regeneration here can match them; their text is still compared"
        )
    for rel in pdfs:
        assert written[rel] == committed[rel], f"{name}/{rel} differs from the committed bytes"


@pytest.mark.parametrize("name", sorted(DATASETS))
def test_regenerated_pdfs_load_to_the_committed_text(name: str, tmp_path: Path) -> None:
    gen.main(["--out", str(tmp_path / name), *DATASETS[name][1]])
    written, _ = load_corpus(tmp_path / name / "corpus")
    committed, _ = load_corpus(DATASETS[name][0] / "corpus")
    pdf_text = {d.source: d.text for d in committed if d.meta.filetype == "pdf"}
    assert pdf_text
    assert {d.source: d.text for d in written if d.meta.filetype == "pdf"} == pdf_text


def test_the_make_targets_pass_the_arguments_tested_here() -> None:
    recipes = [
        line.split("generate_seeded_corpus.py", 1)[1].split()
        for line in (REPO_ROOT / "Makefile").read_text(encoding="utf-8").splitlines()
        if line.startswith("\t") and "generate_seeded_corpus.py" in line
    ]
    # `make corpus` spells out --seed 13; the tests above run it on the defaults,
    # so they also fail if the default seed moves off 13.
    assert ["--out", "datasets/seeded", "--seed", "13"] in recipes
    assert ["--out", "datasets/seeded-large", *DATASETS["seeded-large"][1]] in recipes


def test_a_larger_scale_refuses_to_write_over_the_seeded_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Point the guard at a stand-in, so a broken guard cannot touch the real one.
    stand_in = tmp_path / "seeded"
    monkeypatch.setattr(gen, "SEEDED", stand_in)
    with pytest.raises(SystemExit):
        gen.main(["--out", str(stand_in), "--scale", "2"])
    assert not stand_in.exists()


@pytest.mark.parametrize("scale", [0, gen.MAX_SCALE + 1])
def test_a_scale_outside_the_catalog_is_refused(scale: int, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        gen.main(["--out", str(tmp_path / "out"), "--scale", str(scale)])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("scale", [2, 5, gen.MAX_SCALE])
def test_each_larger_scale_asks_fifty_questions_per_step_plus_the_handbook(scale: int) -> None:
    corpus = gen.build(scale, 13)
    assert len(corpus.qa) == 50 * scale + 8
    # One question per document, so no two targets name the same product.
    assert len({pair.gold_doc for pair in corpus.qa}) == len(corpus.qa)


def test_the_larger_scale_is_a_function_of_its_seed() -> None:
    first, again, other = gen.build(5, 13), gen.build(5, 13), gen.build(5, 14)
    assert first.files == again.files and first.qa == again.qa
    assert first.files != other.files


@pytest.mark.parametrize("scale", [2, 5, gen.MAX_SCALE])
@pytest.mark.parametrize("seed", [13, 14])
def test_every_gold_answer_is_in_its_gold_fact_and_nowhere_else(scale: int, seed: int) -> None:
    # answer_matches is a substring check: a gold answer on another document
    # would credit an answer read off it. build() asserts this; the test pins
    # that it holds at every scale, not only the committed one.
    corpus = gen.build(scale, seed)
    assert gen._misplaced_answers(corpus) == []
    models = gen.catalog(scale)
    products = zip(corpus.qa[: len(models)], models, strict=True)
    # Siblings (one line, one figure) take different phrasings.
    assert len({gen.wording(pair.question, model) for pair, model in products}) == len(models)


def _fact_pattern(template: str, sku: str) -> re.Pattern[str]:
    """A fact template as it reads on ``sku``'s sheet, whatever its value."""
    parts = []
    for literal, field, _, _ in string.Formatter().parse(template):
        parts.append(re.escape(literal))
        if field == "sku":
            parts.append(re.escape(sku))
        elif field is not None:
            parts.append(r"[\d,]+")
    return re.compile("".join(parts))


def test_siblings_differ_in_series_sku_and_phrasing_and_share_line_and_figure() -> None:
    # datasets/README.md and the CHANGELOG say so. Each sheet states every
    # figure in its own question's phrasing, so the phrasing is a retrieval cue
    # between siblings, not only the series and SKU.
    models = gen.catalog(5)
    corpus = gen.build(5, 13)
    siblings: dict[tuple[str, int], list[gen.Model]] = {}
    for model in models:
        siblings.setdefault((model.sku.split("-")[0], model.asked), []).append(model)
    assert sorted(len(group) for group in siblings.values()) == [2] * 50 + [3] * 50
    for group in siblings.values():
        assert len({model.series for model in group}) == len(group)
        assert len({model.variant for model in group}) == len(group)
    for model in models:
        sheet = corpus.files[f"products/{model.sku.lower()}-sheet.{model.filetype}"]
        for figure in gen.FIGURES:
            phrasings = [
                v
                for v, fact in enumerate(figure.facts)
                if _fact_pattern(fact, model.sku).search(sheet)
            ]
            assert phrasings == [model.variant], (model.sku, figure.key, phrasings)


# Every unit word a sheet's figure could be asked or answered in, spelled out
# or abbreviated.
_UNIT = re.compile(
    r"\b(?:hours?|minutes?|days?|weeks?|months?|years?|kg|kilograms?|degrees?|celsius"
    r"|db|decibels?|met(?:er|re)s?|usd|dollars?)\b"
)


def test_no_question_names_a_unit_its_gold_answer_does_not_use() -> None:
    # answer_matches is a substring check, so a question that asks in another
    # unit than the gold answer's ("How many decibels", gold "77 dB") invites
    # a correct answer ("77 decibels") that scores as wrong.
    def units(text: str) -> set[str]:
        return set(_UNIT.findall(text.lower()))

    named = {
        question: units(question) - units(figure.answer)
        for figure in gen.FIGURES
        for question in figure.questions
    }
    assert {question: extra for question, extra in named.items() if extra} == {}
    assert any(units(question) for question in named)  # not vacuous: some name one


def test_the_answer_check_catches_an_answer_on_another_document() -> None:
    corpus = gen.build(2, 13)
    first = corpus.qa[0]
    # The same value on another sheet, and the value inside a longer number.
    for planted in (first.answer, f"1{first.answer}"):
        corpus.files["products/zz-planted.md"] = f"A planted line of {planted}.\n"
        assert [w.split(":")[0] for w in gen._misplaced_answers(corpus)] == [first.qid]


def test_the_large_handbook_is_redrawn_until_its_answers_are_apart() -> None:
    # The scale-1 handbook draws, unchecked, can put one answer inside another
    # document (the 4-day remote allowance in a 14-day on-call rotation).
    collided = 0
    for seed in range(40):
        handbook = gen.Corpus()
        gen.handbook_docs(handbook, random.Random(seed))
        collided += bool(gen._misplaced_answers(handbook))
        assert gen._misplaced_answers(gen.large_handbook(random.Random(seed))) == []
    assert collided  # the redraw is not vacuous
