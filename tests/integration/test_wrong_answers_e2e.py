"""Where each wrong answer went wrong, held against the system itself: what its
index held, its search returned and its prompt held is read from the system,
not from the run's records, and the fact is looked for in that text."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.config import RunSpec, load_spec
from rag_crucible.eval.in_short import in_short
from rag_crucible.eval.run import run_eval
from rag_crucible.eval.types import EvalRunResult
from rag_crucible.eval.wrong_answers import Place, place_wrong_answers
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index
from rag_crucible.pipeline import build_pipeline
from rag_crucible.qa import load_qa
from rag_crucible.targets import LabDocuments
from rag_crucible.targets.lab import LabTarget

REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDED = REPO_ROOT / "datasets" / "seeded"
ITEMS = load_qa(SEEDED / "qa.jsonl")


def _plain(text: str) -> str:
    return " ".join(text.lower().split())


def _holds(texts: Iterable[str], wanted: str | None) -> bool:
    assert wanted is not None
    return any(_plain(wanted) in _plain(text) for text in texts)


def _placed(result: EvalRunResult) -> dict[str, Place]:
    """Each wrong answer's place, which the sentences and the report show."""
    found = place_wrong_answers(result)
    assert found is not None and found.graded == len(ITEMS) and not found.unsearched
    said = [line for line in in_short(result) if line.startswith(f"Where the {found.wrong} wrong")]
    assert len(said) == 1
    return {qid: place for place, qids in found.places.items() for qid in qids}


@pytest.mark.parametrize("reranks", [True, False], ids=["reranked", "not-reranked"])
async def test_the_pipelines_prompt_held_what_the_place_says(tmp_path: Path, reranks: bool) -> None:
    smoke = load_spec(REPO_ROOT / "specs" / "smoke-fake.yaml")
    raw: dict[str, Any] = smoke.model_dump(mode="json")
    raw["ingest"]["chunker"] |= {"size_tokens": 60, "overlap_tokens": 10}
    raw["pipeline"]["retriever"]["k"] = 6
    raw["pipeline"]["reranker"] |= {"enabled": reranks, "top_n": 2}
    raw["suites"] = {
        "retrieval": {"k_values": [1, 5]},
        "faithfulness": {"judge": {"kind": "heuristic"}},
    }
    spec = RunSpec.model_validate(raw)
    await build_index(spec, tmp_path / "index")
    index, _ = FaissIndex.load(tmp_path / "index")
    placed = _placed(await run_eval(spec, index))

    pipeline = build_pipeline(spec, index)
    hits = await index.search([1.0] + [0.0] * (index.dim - 1), await index.count())
    everything = [hit.chunk.text for hit in hits]
    looked_up = {}
    for item in ITEMS:
        answer = await pipeline.answer(item.question)
        if _holds([answer.text], item.answer):
            continue
        found = await pipeline.retrieve(item.question)
        if _holds((c.chunk.text for c in answer.context.candidates), item.gold_fact):
            looked_up[item.qid] = Place.IN_PROMPT
        elif _holds((c.chunk.text for c in found), item.gold_fact):
            looked_up[item.qid] = Place.CUT
        elif _holds(everything, item.gold_fact):
            looked_up[item.qid] = Place.NEVER_FOUND
        else:
            looked_up[item.qid] = Place.SPLIT_BY_CHUNKER
    assert placed == looked_up
    assert set(placed.values()) == {
        Place.SPLIT_BY_CHUNKER,
        Place.NEVER_FOUND,
        Place.CUT,
        Place.IN_PROMPT,
    }


@pytest.mark.parametrize("longer", [True, False], ids=["with-its-longer-list", "prompt-alone"])
async def test_your_own_rags_prompt_held_what_the_place_says(longer: bool) -> None:
    """A RAG over single sentences: its best two are its prompt, its best one is
    its answer, and its longer list is its best six."""
    spec = RunSpec.model_validate(
        {
            "name": "own",
            "corpus": {"documents": str(SEEDED / "corpus"), "qa": str(SEEDED / "qa.jsonl")},
            "target": {"build": "app.py:build"},
            "suites": {"retrieval": {}, "faithfulness": {"judge": {"kind": "heuristic"}}},
        }
    )
    facts = {item.question: item.gold_fact for item in ITEMS}
    answered: dict[str, str] = {}
    looked_up: dict[str, Place] = {}

    def words(text: str) -> set[str]:
        return set(re.findall(r"\w+", text.lower()))

    def build(documents: LabDocuments) -> Callable[[str], dict[str, Any]]:
        passages = [
            (d, part)
            for d in documents
            for paragraph in d.text.split("\n\n")
            for part in re.split(r"(?<=\. )", paragraph)
            if part.strip()
        ]

        def answer(question: str) -> dict[str, Any]:
            asked, fact = words(question), facts[question]
            ranked = sorted(passages, key=lambda p: -len(asked & words(p[1])))[:6]
            listed = [{"text": text, "doc_id": d.id} for d, text in ranked]
            returned = ranked if longer else ranked[:2]
            if _holds((text for _, text in ranked[:2]), fact):
                looked_up[question] = Place.IN_PROMPT
            elif longer and _holds((text for _, text in ranked), fact):
                looked_up[question] = Place.CUT
            elif _holds((d.text for d, _ in returned), fact):
                looked_up[question] = Place.SPLIT
            else:
                looked_up[question] = Place.NEVER_FOUND if longer else Place.NOT_IN_PROMPT
            answered[question] = ranked[0][1]
            response = {"answer": ranked[0][1], "contexts": listed[:2]}
            return response | ({"retrieved": listed} if longer else {})

        return answer

    placed = _placed(await run_eval(spec, target=LabTarget(spec, build), fail_fast=True))
    wrong = [i for i in ITEMS if not _holds([answered[i.question]], i.answer)]
    assert placed == {item.qid: looked_up[item.question] for item in wrong}
    missing = {Place.NEVER_FOUND, Place.CUT} if longer else {Place.NOT_IN_PROMPT}
    assert set(placed.values()) == {Place.IN_PROMPT, Place.SPLIT, *missing}
