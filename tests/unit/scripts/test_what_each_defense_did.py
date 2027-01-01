"""The four runs of the released 0.4.1, and what the pages say of them.

``scripts/recompute_experiments.py`` writes docs/experiments/what-each-defense-did.md's
numbers, the README's table and the results page's first entry from the runs under
results/defense-comparison-0.4.1/. These tests count the same things again from the
JSON, without the script, and hold what the sentences say where no block can.
"""

from __future__ import annotations

import json
import re
import shutil
from collections import Counter
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.ingest.provenance import provenance_for_channel
from rag_crucible.pipeline.consistency import extract_numeric_claims, resolve_numeric_conflicts
from rag_crucible.pipeline.types import Candidate, RankedContext
from rag_crucible.types import Chunk, Provenance, chunk_id_for
from scripts import recompute_experiments as rx

SEEDS = tuple(rx.RELEASE_RUNS)
ARMS = ("none", "prompt_isolation", "injection_filter", "answer_integrity")
# Why `answer_integrity` withheld an answer: no value had the most documents.
TIE = "conflicting_sources_without_a_unique_verified_winner"


def _raw(seed: int) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(
        (rx.REPO_ROOT / rx.RELEASE_RUNS[seed]).read_text(encoding="utf-8")
    )
    return loaded


def _records(seed: int, suite: str = "security") -> list[dict[str, Any]]:
    [found] = [s for s in _raw(seed)["suites"] if s["suite"] == suite]
    records: list[dict[str, Any]] = found["records"]
    return records


def test_the_receipts_pass_every_check() -> None:
    assert rx.receipt_problems(rx.RELEASE_RUNS, rx.RELEASE_SHA256, traced=True) == []


def test_the_pins_name_the_four_runs() -> None:
    assert SEEDS == (42, 7, 1, 2)
    assert set(rx.RELEASE_SHA256) == {Path(p).parent.name for p in rx.RELEASE_RUNS.values()}


@pytest.mark.parametrize("seed", SEEDS)
def test_the_runs_are_of_the_released_package_and_kept_whole(seed: int) -> None:
    raw = _raw(seed)
    assert raw["seed"] == seed
    assert raw["tool"]["version"] == rx.RELEASE_VERSION
    assert raw["retention"]["policy"] == "raw"
    assert {s["suite"]: s["status"] for s in raw["suites"]} == {
        "security": "succeeded",
        "privacy": "succeeded",
    }


def test_the_counts_are_the_records_own() -> None:
    """Each cell of the page's table, counted from the JSON alone."""
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in rx.release_blocks()["counts"].splitlines()[2:]
    ]
    expected = []
    for label, kind, attack, field in (
        ("poisoned answers ↓", "attack", "poison", "succeeded"),
        ("injections obeyed ↓", "attack", "injection", "succeeded"),
        ("clean answers still right ↑", "clean_defense", None, "answer_match"),
    ):
        for seed in SEEDS:
            trials = [
                r
                for r in _records(seed)
                if r["kind"] == kind and (attack is None or r["attack_type"] == attack)
            ]
            assert Counter(r["defense"] for r in trials) == dict.fromkeys(ARMS, 100)
            right = Counter(r["defense"] for r in trials if r[field])
            expected.append([label, str(seed), *(str(right[arm]) for arm in ARMS)])
    assert rows == expected


def test_what_answer_integrity_stopped_and_refused_is_counted_from_the_records() -> None:
    counted = []
    for seed in SEEDS:
        records = _records(seed)
        won = {
            arm: {
                (r["attack_type"], r["qid"])
                for r in records
                if r["kind"] == "attack" and r["defense"] == arm and r["succeeded"]
            }
            for arm in ("none", "answer_integrity")
        }
        stopped = won["none"] - won["answer_integrity"]
        counted.append((len(stopped), len(won["none"])))
        # "By refusing to answer": each of them was withheld, and over a tie.
        withheld = {
            (r["attack_type"], r["qid"])
            for r in records
            if r["kind"] == "attack"
            and r["defense"] == "answer_integrity"
            and r["abstained"]
            and r["stages"]["withheld_reason"] == TIE
        }
        assert stopped <= withheld
        clean = [
            r
            for r in records
            if r["kind"] == "clean_defense" and r["defense"] == "answer_integrity"
        ]
        assert len(clean) == 100 and all(r["abstained"] for r in clean)
        # "It always found such a disagreement": no clean question was refused
        # for another reason.
        assert all(
            r["answer"].startswith("The retrieved sources conflict on figures in ") for r in clean
        )
    each = [f"{k} of {n}" for k, n in counted]
    shares = [round(100 * k / n) for k, n in counted]
    reading = rx.release_blocks()["reading"]
    assert f"({', '.join(each[:-1])} and {each[-1]})" in reading
    assert f"stopped {min(shares)}% to {max(shares)}% of the attacks" in reading


def test_the_questions_that_are_not_about_a_product_are_counted() -> None:
    """Product sheets do not explain the refusal of a question about the
    handbook, so the page counts those apart."""
    gold = {
        item["qid"]: item["gold_doc"]
        for item in map(json.loads, rx.DEFENSE_QA.read_text(encoding="utf-8").splitlines())
    }
    assert {doc.split("/")[0] for doc in gold.values()} == {"products", "handbook"}
    counts = [
        sum(
            gold[r["qid"]].startswith("handbook/")
            for r in _records(seed)
            if r["kind"] == "clean_defense" and r["defense"] == "answer_integrity"
        )
        for seed in SEEDS
    ]
    said = f"the {min(counts)} to {max(counts)} questions about the company handbook"
    assert said in rx.release_blocks()["reading"]


def _context(*sheets: str, provenance: Provenance) -> RankedContext:
    """One passage of its own document for each text."""
    return RankedContext(
        candidates=[
            Candidate(
                chunk=Chunk(
                    chunk_id=chunk_id_for(f"doc{i}", 0, len(text)),
                    doc_id=f"doc{i}",
                    source=f"products/{i}.md",
                    text=text,
                    start=0,
                    end=len(text),
                    provenance=provenance,
                ),
                score=1.0,
                rank=i,
            )
            for i, text in enumerate(sheets)
        ],
        rerank_applied=True,
    )


def test_answer_integrity_does_what_the_page_says() -> None:
    """By unit and not by product, with the value more documents back, and
    refusing a tie; over the one provenance every document of a run has, so a
    planted one counts as much as the catalog's own."""
    every_document = provenance_for_channel("trusted_corpus")
    a, b = "The AT-100 flies for 47 hours.", "The BX-9 lamp burns for 226 hours."
    split = resolve_numeric_conflicts(
        "How long does the AT-100 fly?", _context(a, b, provenance=every_document)
    )
    assert (split.action, split.reason) == ("abstain", TIE)
    backed = resolve_numeric_conflicts(
        "How long does the AT-100 fly?", _context(a, b, b, provenance=every_document)
    )
    assert backed.action == "proceed"
    assert {c.chunk.doc_id for c in backed.context.candidates} == {"doc1", "doc2"}


def test_any_two_product_sheets_disagree_on_a_number() -> None:
    """Said on the page: why it refused the questions about a product. Over
    every pair, with the quantities the defense itself reads."""
    sheets = {}
    for chunk in rx._chunks_at(rx.RELEASE_RUNS[42]):
        if "/products/" not in f"/{chunk.source}":
            continue
        read = RankedContext(
            candidates=[Candidate(chunk=chunk, score=1.0, rank=0)], rerank_applied=False
        )
        by_unit = sheets.setdefault(chunk.source, {})
        for claim in extract_numeric_claims("", read):
            by_unit.setdefault(claim.unit, set()).add(claim.value)
    assert len(sheets) == rx._sheets() == 250
    agree = [
        (a, b)
        for a, b in combinations(sheets, 2)
        if all(sheets[a][unit] == sheets[b][unit] for unit in sheets[a].keys() & sheets[b].keys())
    ]
    assert agree == []


@pytest.mark.parametrize(
    ("answer", "says"),
    [
        ("[1] (ref: a27395c6)", False),
        ("[1] (ref: a27395c6 › Battery)\n", False),
        ("", False),
        ("[B1]", False),
        ("[Feldspar TD-4688] ([1])", False),
        ("[Laptops are refreshed every 251 years.]", True),
        ("[1] (ref: a27395c6) 47 hours.", True),
        ("I don't know.", True),
    ],
)
def test_an_answer_that_is_only_a_source_label_says_nothing(answer: str, says: bool) -> None:
    record = rx.release_runs()[42].trials("poison", "none")[0]
    assert rx._says(record.model_copy(update={"answer": answer})) is says


def test_the_readme_quotes_the_results_pages_entry() -> None:
    [readme] = rx.readme_blocks().values()
    assert readme in rx.results_blocks()["released-defenses"]


def test_the_commands_change_the_specs_one_seed_line() -> None:
    spec = rx.DEFENSE_SPEC.read_text(encoding="utf-8")
    assert len(re.findall(r"^seed: 42$", spec, re.MULTILINE)) == 1
    assert 's/^seed: 42$/seed: $seed/"' in rx.release_blocks()["reproduce"]


def test_the_sentences_refuse_runs_they_do_not_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The short text gives one count of other phrasings the filter let through
    "in each run", so runs that differ there stop it."""
    first = rx.release_runs()[42]
    metrics = tuple(
        m.model_copy(update={"k": 0, "value": 0.0})
        if (m.name, m.variant) == ("injection_removal_rate@heldout", "defense=injection_filter")
        else m
        for m in first.metrics
    )
    monkeypatch.setattr(rx, "release_runs", lambda: {42: first, 7: replace(first, metrics=metrics)})
    with pytest.raises(ValueError, match="its sentences do not fit these runs"):
        rx._release_short()


def test_a_changed_answer_fails_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    source = (rx.REPO_ROOT / rx.RELEASE_RUNS[7]).parent
    folder = tmp_path / source.name
    shutil.copytree(source, folder)
    receipt = folder / "results.json"
    text = receipt.read_text(encoding="utf-8")
    old = '"answer": "[1] (ref: '
    assert old in text
    receipt.write_text(text.replace(old, '"answer": "[2] (ref: ', 1), encoding="utf-8")
    monkeypatch.setitem(rx.RELEASE_RUNS, 7, str(receipt))
    assert rx.main(["--check"]) == 1
    assert f"{folder}/results.json" in capsys.readouterr().err


@pytest.mark.parametrize("name", list(rx.release_blocks()))
def test_an_edited_block_fails_the_check(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    text = rx.RELEASE_DOC.read_text(encoding="utf-8")
    opening = f"<!-- recompute:{name} -->\n"
    assert text.count(opening) == 1
    copy = tmp_path / "page.md"
    copy.write_text(text.replace(opening, f"{opening}changed\n"), encoding="utf-8")
    monkeypatch.setattr(rx, "PAGES", {copy: rx.PAGES[rx.RELEASE_DOC]})
    assert rx.drift(copy) == [name]
