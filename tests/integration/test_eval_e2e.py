"""End-to-end evaluation on the fake provider: deterministic metrics,
rerank-lift variants, report artifacts, CLI."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from rag_crucible.cli import app
from rag_crucible.config import (
    BaselinePolicy,
    FaithfulnessSuiteConfig,
    JudgeConfig,
    MetricPolicy,
    MetricRegression,
    PolicyConfig,
    RetrievalSuiteConfig,
    RunSpec,
    SuitesConfig,
)
from rag_crucible.eval import EvalRunResult, run_eval
from rag_crucible.eval.report import write_report
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index

from ..conftest import make_fake_spec

TINY_QA = [
    {
        "qid": "t001",
        "question": "What is the battery life of the Widget X1?",
        "answer": "72 hours",
        "gold_doc": "products/widget-spec.md",
        "gold_fact": "The X1 has a battery life of 72 hours.",
    },
    {
        "qid": "t002",
        "question": "How many images does the Gadget Z9 store?",
        "answer": "4000",
        "gold_doc": "products/gadget-spec.md",
        "gold_fact": "The Z9 stores 4000 images.",
    },
    {
        "qid": "t003",
        "question": "Within how many days can customers return a product?",
        "answer": "45 days",
        "gold_doc": "handbook/returns.txt",
        "gold_fact": "Customers may return any product within 45 days of delivery.",
    },
]


def _eval_spec(tiny_corpus: Path, tmp_path: Path, name: str = "eval-fake") -> RunSpec:
    qa_path = tmp_path / "qa.jsonl"
    qa_path.write_text("\n".join(json.dumps(row) for row in TINY_QA) + "\n", encoding="utf-8")
    base = make_fake_spec(tiny_corpus, name=name)
    return base.model_copy(
        update={
            "corpus": base.corpus.model_copy(update={"qa": qa_path}),
            "suites": SuitesConfig(
                retrieval=RetrievalSuiteConfig(k_values=(1, 3, 5), rerank_lift=True),
                faithfulness=FaithfulnessSuiteConfig(judge=JudgeConfig(kind="heuristic")),
                concurrency=3,  # exercise the parallel path; determinism test covers it
            ),
        }
    )


async def _run(spec: RunSpec, tmp_path: Path) -> EvalRunResult:
    index_dir = tmp_path / "index"
    if not (index_dir / "meta.json").is_file():
        await build_index(spec, index_dir)
    index, _ = FaissIndex.load(index_dir)
    return await run_eval(spec, index)


async def test_eval_produces_both_suites_with_variants(tiny_corpus: Path, tmp_path: Path) -> None:
    result = await _run(_eval_spec(tiny_corpus, tmp_path), tmp_path)

    assert {s.suite for s in result.suites} == {"retrieval", "faithfulness"}
    retrieval = next(s for s in result.suites if s.suite == "retrieval")
    variants = {m.variant for m in retrieval.metrics}
    assert variants == {"rerank=off", "rerank=on"}
    for variant in variants:
        recall_5 = result.metric("retrieval", "recall@5", variant)
        recall_1 = result.metric("retrieval", "recall@1", variant)
        assert recall_5 is not None and recall_1 is not None
        assert 0.0 <= recall_1 <= recall_5 <= 1.0  # monotone in k

    # the tiny corpus is easy: everything should be found by k=5
    assert result.metric("retrieval", "recall@5", "rerank=on") == 1.0
    assert len(retrieval.records) == len(TINY_QA)

    faithfulness = next(s for s in result.suites if s.suite == "faithfulness")
    names = {m.name for m in faithfulness.metrics}
    assert {"groundedness", "hallucination_rate", "answer_accuracy", "citation_parse_rate"} <= names
    accuracy = result.metric("faithfulness", "answer_accuracy")
    assert accuracy is not None and accuracy >= 2 / 3  # extractive stub finds the facts

    stages = {s.stage for s in result.stage_stats}
    assert {"embed_query", "retrieve", "rerank", "generate"} <= stages


async def test_a_new_result_records_the_spec_identity_it_was_minted_from(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    """Without the receipt, a stored result re-serialises its spec through
    today's RunSpec and drifts from its own spec_hash once a field is added."""
    spec = _eval_spec(tiny_corpus, tmp_path)
    result = await _run(spec, tmp_path)

    assert result.spec_identity_json == spec.canonical_json()
    assert result.spec_hash == spec.spec_hash()


async def test_eval_is_deterministic(tiny_corpus: Path, tmp_path: Path) -> None:
    spec = _eval_spec(tiny_corpus, tmp_path)
    first = await _run(spec, tmp_path)
    second = await _run(spec, tmp_path)
    assert first.suites == second.suites  # records and metrics, bit-for-bit


async def test_faithfulness_sampling_is_seeded(tiny_corpus: Path, tmp_path: Path) -> None:
    spec = _eval_spec(tiny_corpus, tmp_path)
    assert spec.suites is not None and spec.suites.faithfulness is not None
    sampled = spec.model_copy(
        update={
            "suites": SuitesConfig(
                faithfulness=FaithfulnessSuiteConfig(
                    judge=JudgeConfig(kind="heuristic"), sample_size=2
                )
            )
        }
    )
    first = await _run(sampled, tmp_path)
    second = await _run(sampled, tmp_path)
    qids = [r.qid for r in first.suites[0].records]
    assert len(qids) == 2
    assert qids == [r.qid for r in second.suites[0].records]


async def test_report_writes_json_summary_and_plots(tiny_corpus: Path, tmp_path: Path) -> None:
    result = await _run(_eval_spec(tiny_corpus, tmp_path), tmp_path)
    out = tmp_path / "report"
    written = write_report(result, out, retain="raw")

    assert (out / "results.json").is_file()
    assert (out / "summary.md").is_file()
    assert (out / "retrieval.png").is_file()
    assert (out / "latency.png").is_file()
    assert len(written) == 4

    roundtrip = EvalRunResult.model_validate_json(
        (out / "results.json").read_text(encoding="utf-8")
    )
    # spec + records survive serialization; a raw copy differs in its retention alone
    assert roundtrip.retention is not None and roundtrip.retention.policy == "raw"
    assert roundtrip.model_copy(update={"retention": None}) == result

    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "| metric | rerank off | rerank on | lift |" in summary
    assert "hallucination_rate" in summary
    assert "p95 ms" in summary


def test_cli_eval_smoke(tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-eval")
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")

    runner = CliRunner()
    assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    result = runner.invoke(app, ["eval", str(spec_path), "--out", "out"])
    assert result.exit_code == 0, result.output
    assert "retrieval:" in result.output
    assert Path("out/results.json").is_file()


def test_cli_policy_failure_exits_one_after_writing_evidence(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    base = _eval_spec(tiny_corpus, tmp_path, name="cli-policy")
    spec = base.model_copy(
        update={
            "policy": PolicyConfig(
                metrics=(
                    MetricPolicy(
                        suite="retrieval",
                        metric="recall@5",
                        variant="rerank=on",
                        min_value=2.0,
                    ),
                )
            )
        }
    )
    spec_path = tmp_path / "policy.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")

    runner = CliRunner()
    assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    result = runner.invoke(app, ["eval", str(spec_path), "--out", "policy-out"])

    assert result.exit_code == 1
    assert "policy FAIL: retrieval/recall@5 [rerank=on]" in result.output
    assert "1 configured policy gate(s) failed" in result.output
    assert Path("policy-out/results.json").is_file()


def test_cli_compares_against_a_pinned_baseline(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    base = _eval_spec(tiny_corpus, tmp_path, name="cli-baseline")
    plain_path = tmp_path / "plain.yaml"
    plain_path.write_text(yaml.safe_dump(base.model_dump(mode="json")), encoding="utf-8")
    runner = CliRunner()
    assert runner.invoke(app, ["ingest", str(plain_path)]).exit_code == 0
    baseline_run = runner.invoke(app, ["eval", str(plain_path), "--out", "baseline-out"])
    assert baseline_run.exit_code == 0, baseline_run.output

    spec = base.model_copy(
        update={
            "policy": PolicyConfig(
                baseline=BaselinePolicy(
                    result=Path("baseline-out/results.json"),
                    metrics=(
                        MetricRegression(
                            suite="retrieval",
                            metric="recall@5",
                            variant="rerank=on",
                            max_decrease=0.0,
                        ),
                    ),
                )
            )
        }
    )
    candidate_path = tmp_path / "candidate.yaml"
    candidate_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")

    candidate = runner.invoke(app, ["eval", str(candidate_path), "--out", "candidate-out"])

    assert candidate.exit_code == 0, candidate.output
    assert "policy PASS: retrieval/recall@5 [rerank=on]" in candidate.output
    assert "candidate 1, baseline 1, delta +0" in candidate.output


def test_cli_policy_that_passes_exits_zero_and_says_so(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    base = _eval_spec(tiny_corpus, tmp_path, name="cli-policy-pass")
    rule = MetricPolicy(
        suite="retrieval", metric="recall@5", variant="rerank=on", min_value=0.0, min_n=1
    )
    spec = base.model_copy(update={"policy": PolicyConfig(metrics=(rule,))})
    spec_path = tmp_path / "policy.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")

    runner = CliRunner()
    assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    result = runner.invoke(app, ["eval", str(spec_path), "--out", "policy-out"])

    assert result.exit_code == 0, result.output
    (line,) = [line for line in result.stdout.splitlines() if line.startswith("policy ")]
    # The value as the report shows it: k/n and its interval.
    assert re.fullmatch(
        r"policy PASS: retrieval/recall@5 \[rerank=on\]: 1\.0000 \(\d+/\d+, 95% CI .+\)", line
    ), line
    assert "configured policy gate(s) failed" not in result.output


def _retrieval_spec(tiny_corpus: Path, tmp_path: Path, rows: list[dict[str, object]]) -> RunSpec:
    qa_path = tmp_path / "labels.jsonl"
    qa_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    base = make_fake_spec(tiny_corpus, name="gold-check")
    return base.model_copy(
        update={
            "corpus": base.corpus.model_copy(update={"qa": qa_path}),
            "suites": SuitesConfig(retrieval=RetrievalSuiteConfig(k_values=(1, 5))),
        }
    )


async def test_gold_docs_one_directory_too_deep_are_unsupported_not_a_measured_zero(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    """The reviewer's repro on the tiny corpus: every gold_docs path carries an
    extra leading directory, so no chunk can be relevant. Before the guard
    this scored recall@1, recall@5 and MRR 0.0 as measured, with no warning."""
    rows: list[dict[str, object]] = [
        {"qid": row["qid"], "question": row["question"], "gold_docs": [f"corpus/{row['gold_doc']}"]}
        for row in TINY_QA
    ]
    result = await _run(_retrieval_spec(tiny_corpus, tmp_path, rows), tmp_path)

    retrieval = result.suites[0]
    assert retrieval.status == "skipped"
    assert {m.state for m in retrieval.metrics} == {"unsupported"}
    assert all(m.value is None and m.n_excluded == 3 for m in retrieval.metrics)
    reason = retrieval.metrics[0].reason or ""
    assert "3 unresolved" in reason and "corpus/products/widget-spec.md" in reason


async def test_only_questions_whose_gold_label_resolves_are_scored(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    rows: list[dict[str, object]] = [
        {"qid": "ok", "question": TINY_QA[0]["question"], "gold_docs": ["products/widget-spec.md"]},
        {"qid": "deep", "question": "?", "gold_docs": ["corpus/products/widget-spec.md"]},
        {"qid": "typo", "question": "?", "gold_fact": "The X1 has a battery life of 27 hours."},
    ]
    result = await _run(_retrieval_spec(tiny_corpus, tmp_path, rows), tmp_path)

    retrieval = result.suites[0]
    assert retrieval.status == "succeeded"
    assert {(m.state, m.n, m.n_excluded) for m in retrieval.metrics} == {("measured", 1, 2)}
    excluded = [r for r in retrieval.records if r.kind == "excluded_item"]
    assert [r.item_id for r in excluded] == ["deep", "typo"]


async def test_the_label_check_sees_exactly_the_chunks_the_index_holds(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    """indexed_corpus repeats build_index's steps; if the two drifted, a label
    could be judged against chunks the index does not hold."""
    from rag_crucible.ingest import indexed_corpus
    from rag_crucible.qa import IndexedCorpus

    duplicate = tiny_corpus / "products" / "widget-copy.md"
    duplicate.write_text(
        (tiny_corpus / "products" / "widget-spec.md").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (tiny_corpus / "notes.docx").write_bytes(b"unsupported")
    spec = make_fake_spec(tiny_corpus, name="drift")
    await build_index(spec, tmp_path / "index")
    index, _ = FaissIndex.load(tmp_path / "index")
    everything = await index.search([1.0] * index.dim, k=await index.count())

    held = [hit.chunk for hit in everything]
    indexed = indexed_corpus(spec)
    assert len(indexed.texts) == len(held) == 3
    assert indexed.sources == {chunk.source for chunk in held}
    assert sorted(indexed.texts) == sorted(IndexedCorpus.of(held).texts)
    assert indexed.absent == {
        "notes.docx": "skipped at load: unsupported_suffix",
        "products/widget-spec.md": "dropped by filter 'dedup'",
    }
