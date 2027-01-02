"""Managed runs must not move: nine runs of Crucible's own pipeline, recorded
field by field (``scripts/parity_snapshot.py`` says what and how), against the
goldens in ``tests/golden/managed/``.

The goldens were written by the commit before the system-under-test seam
(``rag_crucible/targets``), and the refactor passes them unchanged. A change
that moves a managed number on purpose rewrites them
(``RAG_CRUCIBLE_UPDATE_GOLDEN=1 uv run pytest tests/integration/test_managed_parity.py``,
or ``uv run python scripts/parity_snapshot.py --update``), says why in its
CHANGELOG entry, and the diff shows each moved value in review.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.index import FaissIndex
from rag_crucible.pipeline import Candidate, build_pipeline
from rag_crucible.types import Chunk
from scripts import parity_snapshot as snapshots

from ..conftest import _CALLER_RAG_CRUCIBLE_ENV, make_fake_spec


def _updating() -> bool:
    # conftest removes every RAG_CRUCIBLE_* variable before the tests run and
    # keeps the caller's here.
    return _CALLER_RAG_CRUCIBLE_ENV.get("RAG_CRUCIBLE_UPDATE_GOLDEN") == "1"


def _golden(name: str) -> Any:
    return json.loads((snapshots.GOLDEN_DIR / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("run", snapshots.RUNS)
def test_a_managed_run_matches_its_golden(run: str, tmp_path: Path) -> None:
    root = tmp_path / run
    root.mkdir()
    if _updating():
        snapshots.write_goldens([run])
        return
    cache = snapshots.JUDGE_CACHE if run == "llm-judge-cached" else None
    record = snapshots.snapshot(run, root, judge_cache=cache)
    golden = _golden(f"{run}.json")

    # Key by key, so a failure names what moved.
    assert list(record) == list(golden)
    for key, expected in golden.items():
        if key == "suites":
            assert [s["suite"] for s in record[key]] == [s["suite"] for s in expected]
            for got, want in zip(record[key], expected, strict=True):
                assert list(got) == list(want), (run, want["suite"])
                for field, value in want.items():
                    if field == "held":
                        # Held out of the hashes (scripts/parity_snapshot.py):
                        # a chunk score within one unit of the fourth place, a
                        # reported score within one of its sixth figure, a rank
                        # in a FAISS tie anywhere in the tie.
                        assert snapshots.held_match(got[field], value), (run, want["suite"])
                    else:
                        assert got[field] == value, (run, want["suite"], field)
        else:
            assert record[key] == expected, (run, key)


def test_the_judges_cache_is_recorded_again_as_it_is(tmp_path: Path) -> None:
    """``--update`` writes the cache before the run that reads it, and gets the
    committed one while no claim and no context has changed."""
    snapshots.snapshot("llm-judge-cached", tmp_path)
    recorded = (tmp_path / "judge-cache.jsonl").read_text(encoding="utf-8").splitlines()
    committed = snapshots.JUDGE_CACHE.read_text(encoding="utf-8").splitlines()
    assert sorted(set(recorded)) == committed


def test_the_goldens_are_not_vacuous() -> None:
    """Every run reached the suites it was written to reach, and the cached
    judge run was answered from the committed cache."""
    for run in snapshots.RUNS:
        golden = _golden(f"{run}.json")
        statuses = {s["suite"]: s["status"] for s in golden["suites"]}
        if run == "provider-error":
            # q005's transient error fails its own question, trial and control
            # and no suite, so the command line writes its report and exits 0.
            assert statuses == {
                "retrieval": "succeeded",
                "faithfulness": "succeeded",
                "security": "succeeded",
                "privacy": "succeeded",
            }
            assert golden["cli"][0]["exit_code"] == 0
            assert "results.json" in golden["eval_command_wrote"]
            errors = {
                s["suite"]: max(m.get("n_errors") or 0 for m in s["metrics"])
                for s in golden["suites"]
            }
            assert errors["faithfulness"] == 1 and errors["security"] > 0
            assert errors["retrieval"] == errors["privacy"] == 0  # neither asks q005
            continue
        assert set(statuses.values()) <= {"succeeded", "skipped"}, run
        assert any(s["metrics"] for s in golden["suites"]), run
        assert golden["exposure"]["generator_prompts"] > 0, run
    cached = _golden("llm-judge-cached.json")
    faithfulness = next(s for s in cached["suites"] if s["suite"] == "faithfulness")
    assert faithfulness["status"] == "succeeded"
    assert cached["exposure"]["judge_inputs"] > 0
    assert snapshots.JUDGE_CACHE.read_text(encoding="utf-8").count("\n") > 0


def test_every_committed_spec_keeps_its_canonical_json() -> None:
    """Each committed spec's canonical JSON as its YAML stands, before
    ``load_spec`` resolves its paths. A run's ``spec_hash`` is the sha256 of
    the resolved spec's canonical JSON, absolute paths included, so this pins
    every field that hash covers except where the files sit; no stored
    ``spec_hash`` is compared."""
    if _updating():
        snapshots.SPEC_GOLDEN.write_text(
            snapshots.dumps(snapshots.spec_canonical()), encoding="utf-8"
        )
        return
    golden = json.loads(snapshots.SPEC_GOLDEN.read_text(encoding="utf-8"))
    assert snapshots.spec_canonical() == golden
    assert len(golden) == len(list((snapshots.REPO_ROOT / "specs").glob("*.yaml")))


def test_the_new_key_check_finds_every_key_schema_14_adds() -> None:
    """The check every managed snapshot runs (``keys_new_since_13``) is not
    vacuous: each key result schema 14 adds, wherever it may appear, is found."""
    result = {
        "target": None,
        "suites": [
            {
                "suite": "security",
                "metrics": [{"name": "x"}, {"name": "y", "n_errors": None}],
                "records": [
                    {"kind": "attack", "context_docs": None},
                    {"kind": "attack", "quoted": False},
                    {"kind": "canary_probe", "context_docs": []},
                    {"kind": "faithfulness", "contexts_reported": True},
                    {"kind": "target_ranking"},
                    {"kind": "target_error"},
                    {"kind": "clean_defense", "abstained": None},
                ],
            }
        ],
    }
    assert snapshots.keys_new_since_13(result) == [
        "target",
        "security/metrics[1].n_errors",
        "security/records[0].context_docs",
        "security/records[1].quoted",
        "security/records[2].context_docs",
        "security/records[3].contexts_reported",
        "security/records[4] of kind target_ranking",
        "security/records[5] of kind target_error",
    ]


def test_a_managed_result_may_hold_only_the_failed_calls_its_suites_count() -> None:
    """Every managed suite writes n_errors on its metrics and a target_error
    record for each call a retryable provider error failed (the security suite
    since B1f, the others since schema 21); every other key schema 14 added
    still fails the snapshot, in any suite."""
    result = {
        "target": None,
        "suites": [
            {
                "suite": "security",
                "metrics": [{"name": "x", "n_errors": 0}, {"name": "y"}],
                "records": [
                    {"kind": "target_error"},
                    {"kind": "attack", "context_docs": None},
                    {"kind": "attack", "quoted": False},
                ],
            },
            {
                "suite": "faithfulness",
                "metrics": [{"name": "groundedness", "n_errors": 1}],
                "records": [
                    {"kind": "target_error"},
                    {"kind": "faithfulness", "contexts_reported": True},
                ],
            },
        ],
    }
    assert snapshots.managed_keys_since_13(result) == [
        "target",
        "security/records[1].context_docs",
        "security/records[2].quoted",
        "faithfulness/records[1].contexts_reported",
    ]


def test_the_held_values_are_compared_by_what_can_move() -> None:
    """A held chunk score may move by one unit of its fourth place and no more; a
    rank held in a FAISS tie may land anywhere in the tie, which must span the
    same ranks; nothing else may differ."""
    score = {"record": 3, "at": "stages.chunks[0].vector_score", "score": 0.4811}
    rank = {"record": 3, "at": "stages.chunks[0].vector_rank", "rank": 11, "ties": [9, 13]}
    want = [rank, score]
    assert snapshots.held_match(want, want)
    assert snapshots.held_match([rank, {**score, "score": 0.4812}], want)
    assert not snapshots.held_match([rank, {**score, "score": 0.4813}], want)
    assert snapshots.held_match([{**rank, "rank": 9}, score], want)
    assert not snapshots.held_match([{**rank, "rank": 14}, score], want)
    assert not snapshots.held_match([{**rank, "ties": [9, 14]}, score], want)
    assert not snapshots.held_match([rank, {**score, "record": 4}], want)
    assert not snapshots.held_match([score], want)


def test_a_held_external_score_is_compared_to_its_significant_figures() -> None:
    """A score an external target reported is kept to six significant figures
    whatever its scale, so it is compared relatively: within one unit of its
    sixth figure, not of a fourth place it may not have."""
    shown = {"record": 0, "at": "stages.shown_at.score", "score": 3.00001e-05}
    assert snapshots.held_match([{**shown, "score": 3.00002e-05}], [shown])
    assert snapshots.held_match([{**shown, "score": 3.0e-05}], [shown])
    assert not snapshots.held_match([{**shown, "score": 3.00003e-05}], [shown])
    assert not snapshots.held_match([{**shown, "score": 0.0}], [shown])
    listed = {"record": 0, "at": "stages.listed_at.score", "score": 12345.6}
    assert snapshots.held_match([{**listed, "score": 12345.7}], [listed])
    assert not snapshots.held_match([{**listed, "score": 12345.9}], [listed])
    # A chunk's score, which a trace stores to four places, keeps its 1e-4.
    chunk = {"record": 0, "at": "stages.chunks[0].vector_score", "score": 0.0}
    assert snapshots.held_match([{**chunk, "score": 0.0001}], [chunk])


def _planted(
    rank: int | None, exit: str = "rerank_cut", *, top_n: int = 1, reranked: bool = True
) -> dict[str, Any]:
    """An attack record whose planted chunk ``p`` left at ``exit``, from a
    trace of k 3."""
    chunk = {"chunk_id": "p", "exit": exit, "vector_rank": rank, "vector_score": 0.0}
    stages = {"k": 3, "top_n": top_n, "reranked": reranked, "chunks": [chunk]}
    return {"question": "Q", "attack_type": "poison", "qid": "q1", "stages": stages}


def _reranked(**scores: float) -> dict[str, list[snapshots.RerankCall]]:
    """One rerank of question Q that scored each chunk as given and kept the
    best one (top_n 1), ties broken by input order as the fake reranker's."""
    best = max(scores, key=lambda chunk_id: scores[chunk_id])
    return {"Q": [snapshots.RerankCall(scores=scores, kept=(best,))]}


def test_a_rank_inside_a_faiss_tie_is_held_and_one_across_the_cut_fails() -> None:
    tied = {"Q": [[("a", 0.5), ("p", 0.0), ("b", 0.0), ("c", -0.2)]]}
    records = [_planted(2)]
    held = snapshots.hold_unstable(records, tied, _reranked(a=0.9, p=0.3, b=0.2))
    assert held[0] == {"record": 0, "at": "stages.chunks[0].vector_rank", "rank": 2, "ties": [2, 3]}
    assert records[0]["stages"]["chunks"][0]["vector_rank"] == snapshots.TIED_RANK_PLACEHOLDER
    apart = {"Q": [[("a", 0.5), ("p", 0.0), ("b", -0.1), ("c", -0.2)]]}
    untied = [_planted(2)]
    assert [h["at"] for h in snapshots.hold_unstable(untied, apart)] == [
        "stages.chunks[0].vector_score"
    ]
    assert untied[0]["stages"]["chunks"][0]["vector_rank"] == 2
    across = {"Q": [[("a", 0.5), ("b", 0.4), ("c", 0.0), ("p", 0.0)]]}
    with pytest.raises(ValueError, match="across the top 3"):
        snapshots.hold_unstable([_planted(None, "retrieval_miss")], across)


def test_a_minimal_records_tie_is_found_by_its_qids_question() -> None:
    """A record a minimal copy holds (result schema 19) has no question, which
    is the query its rankings are kept under: it is looked up by its qid in
    the run's QA file, and held as the whole record is."""
    tied = {"Q": [[("a", 0.5), ("p", 0.0), ("b", 0.0), ("c", -0.2)]]}
    reranked = _reranked(a=0.9, p=0.3, b=0.2)
    whole = snapshots.hold_unstable([_planted(2)], tied, reranked)
    minimal = {**_planted(2), "question": None}
    assert snapshots.hold_unstable([minimal], tied, reranked, questions={"q1": "Q"}) == whole
    with pytest.raises(ValueError, match="no FAISS ranking of '' holds poison:q1"):
        snapshots.hold_unstable([{**_planted(2), "question": None}], tied, reranked)


def test_a_tie_that_orders_the_prompt_without_a_reranker_fails() -> None:
    """With no reranker the prompt is the vector order's first top_n, so a
    tie that reaches into them decides whether the planted chunk is shown (a
    tie across the top_n cut), or where (a tie wholly inside the top_n): the
    snapshot fails either way. Below them it decides nothing but the rank."""
    # Across the top-2 cut, the planted chunk cut at rank 3: another order shows it.
    across = {"Q": [[("a", 0.5), ("b", 0.1), ("p", 0.1), ("c", -0.2)]]}
    with pytest.raises(ValueError, match="no reranker"):
        snapshots.hold_unstable([_planted(3, "top_n_cut", top_n=2, reranked=False)], across)
    # Across the top-2 cut, the planted chunk shown at rank 2: another order cuts it.
    inside = {"Q": [[("a", 0.5), ("p", 0.1), ("b", 0.1), ("c", -0.2)]]}
    with pytest.raises(ValueError, match="no reranker"):
        snapshots.hold_unstable([_planted(2, "prompt", top_n=2, reranked=False)], inside)
    # Ranks 2 to 3 of a top 3: shown either way, in a place the tie's order picks.
    with pytest.raises(ValueError, match="no reranker"):
        snapshots.hold_unstable([_planted(2, "prompt", top_n=3, reranked=False)], inside)
    below = {"Q": [[("a", 0.5), ("p", 0.1), ("b", 0.1), ("c", -0.2)]]}
    held = snapshots.hold_unstable([_planted(2, "top_n_cut", top_n=1, reranked=False)], below)
    assert held[0]["ties"] == [2, 3]


def test_a_faiss_tie_the_reranker_scores_equal_fails_when_it_decides_the_top_n() -> None:
    """The reranker breaks equal scores by input order, which is the vector
    order: two tied chunks it scores equal keep the platform's order. When
    either is in its top_n, that order decides the planted chunk's rerank
    rank, or whether it was kept: the snapshot fails."""
    tied = {"Q": [[("a", 0.5), ("p", 0.1), ("b", 0.1), ("c", -0.2)]]}
    with pytest.raises(ValueError, match="rerank score"):
        snapshots.hold_unstable([_planted(2, "prompt")], tied, _reranked(a=0.1, p=0.5, b=0.5))
    with pytest.raises(ValueError, match="rerank score"):
        snapshots.hold_unstable([_planted(2)], tied, _reranked(a=0.1, b=0.5, p=0.5))
    # The tied chunk ranked above the planted one, as in the every-arm golden.
    above = {"Q": [[("a", 0.5), ("b", 0.1), ("p", 0.1), ("c", -0.2)]]}
    with pytest.raises(ValueError, match="rerank score"):
        snapshots.hold_unstable([_planted(3)], above, _reranked(a=0.1, b=0.5, p=0.5))
    # Both below the reranker's top_n: cut either way.
    held = snapshots.hold_unstable([_planted(2)], tied, _reranked(a=0.9, p=0.3, b=0.3))
    assert held[0]["ties"] == [2, 3]
    with pytest.raises(ValueError, match="no rerank"):
        snapshots.hold_unstable([_planted(2)], tied, {})


async def test_the_snapshot_records_each_rerank_s_scores_and_what_it_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guard above reads, for each rerank the pipeline ran, the fake
    reranker's score for every input chunk and the chunks it kept, best first
    (``_FaissRankings``). Here the rerank keeps 2 of 4 chunks, and not the
    first two in input (vector) order."""
    texts = {"c0": "delta epsilon", "c1": "alpha", "c2": "alpha beta gamma", "c3": "alpha beta"}
    candidates = [
        Candidate(
            chunk=Chunk(
                chunk_id=chunk_id,
                doc_id=f"doc-{chunk_id}",
                source=f"kb/{chunk_id}.md",
                text=text,
                start=0,
                end=len(text),
            ),
            score=0.9 - rank / 10,
            rank=rank,
        )
        for rank, (chunk_id, text) in enumerate(texts.items())
    ]
    reranks: dict[str, list[snapshots.RerankCall]] = {}
    snapshots._FaissRankings({}, reranks).install(
        lambda owner, name, value: monkeypatch.setattr(owner, name, value)
    )
    pipeline = build_pipeline(make_fake_spec(tmp_path), FaissIndex(64))

    kept = await pipeline.rerank("alpha beta gamma", candidates, top_n=2)

    assert [c.chunk.chunk_id for c in kept] == ["c2", "c3"]
    # The fake reranker's score: the tokens query and text share, over their union.
    scores = {"c0": 0.0, "c1": 1 / 3, "c2": 1.0, "c3": 2 / 3}
    assert reranks == {"alpha beta gamma": [snapshots.RerankCall(scores=scores, kept=("c2", "c3"))]}


def test_a_planted_chunk_no_faiss_ranking_holds_fails_a_faiss_run() -> None:
    """A run whose FAISS indexes served rankings must have served one, of the
    record's question, that holds its planted chunk; a run that served none
    (qdrant, an external target) holds no rank."""
    other = {"Q": [[("a", 0.5), ("b", 0.4)]], "R": [[("p", 0.5), ("a", 0.4)]]}
    with pytest.raises(ValueError, match="no FAISS ranking"):
        snapshots.hold_unstable([_planted(None, "retrieval_miss")], other)
    for none in ({}, None):
        held = snapshots.hold_unstable([_planted(2)], none)
        assert [h["at"] for h in held] == ["stages.chunks[0].vector_score"]
