"""End-to-end evaluation on the fake provider: deterministic metrics,
rerank-lift variants, report artifacts, CLI."""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

import rag_crucible.cli as cli_module
from rag_crucible.cli import _print_suites, app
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
    load_spec,
)
from rag_crucible.eval import EvalRunResult, run_eval
from rag_crucible.eval.report import render_summary, write_report
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index
from rag_crucible.providers import (
    EmbedInputType,
    EmbedResult,
    GenerateResult,
    GenParams,
    Message,
)
from rag_crucible.providers.errors import ProviderTransientError
from rag_crucible.providers.fake import FakeEmbedder, FakeGenerator

from ..conftest import make_fake_spec
from ..fixtures.pages import assert_nothing_is_lost, in_view

REPO_ROOT = Path(__file__).resolve().parents[2]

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


def _recorded(out: Path) -> dict[str, Any]:
    """The verdicts ``out``'s results.json holds."""
    recorded: dict[str, Any] = json.loads((out / "results.json").read_text(encoding="utf-8"))[
        "policy_verdicts"
    ]
    return recorded


def _as_printed(verdicts: dict[str, Any]) -> list[str]:
    """The ``policy`` lines a command prints for the verdicts a file holds."""
    said = {"passed": "PASS", "failed": "FAIL"}
    return [
        f"policy {said[gate['outcome']]}: {gate['line']}"
        for gate in verdicts["gates"]
        if gate["outcome"] != "not_compared"
    ]


def _printed(stdout: str) -> list[str]:
    return [line for line in stdout.splitlines() if line.startswith("policy ")]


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
    recorded = _recorded(Path("policy-out"))
    assert _as_printed(recorded) == _printed(result.stdout) and len(recorded["gates"]) == 1
    summary = Path("policy-out/summary.md").read_text(encoding="utf-8")
    assert "The run fails its `policy`: 1 failed." in summary


@pytest.mark.parametrize("gated", [True, False], ids=["policy", "no-policy"])
def test_cli_a_suite_an_outage_failed_exits_one_after_the_report(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gated: bool
) -> None:
    """A suite whose every call failed ends ``failed`` rather than raising, so
    the report is written with what the others measured. The command still
    exits 1, and says that no gate was checked: the rule here would pass."""
    monkeypatch.chdir(tmp_path)
    spec = _eval_spec(tiny_corpus, tmp_path, name="cli-outage")
    if gated:
        rule = MetricPolicy(suite="retrieval", metric="recall@5", variant="rerank=on", min_value=0)
        spec = spec.model_copy(update={"policy": PolicyConfig(metrics=(rule,))})
    spec_path = tmp_path / "outage.yaml"
    spec_path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")

    generate = FakeGenerator.generate

    async def down(
        self: FakeGenerator, messages: Sequence[Message], *, params: GenParams
    ) -> GenerateResult:
        asked = [r["question"] for r in TINY_QA if str(r["question"]) in messages[-1].content]
        if not asked:  # the warmup: the outage starts after it
            return await generate(self, messages, params=params)
        raise ProviderTransientError(f"503 for {asked[0]!r}")

    runner = CliRunner()
    assert runner.invoke(app, ["ingest", str(spec_path)]).exit_code == 0
    monkeypatch.setattr(FakeGenerator, "generate", down)
    result = runner.invoke(app, ["eval", str(spec_path), "--out", "out"])

    assert result.exit_code == 1, result.output
    said = "error: the run failed (failed suites: faithfulness)"
    assert result.stderr.splitlines()[-1] == said + ("; no gate was checked" if gated else "")
    assert "policy PASS" not in result.output
    recorded = json.loads(Path("out/results.json").read_text(encoding="utf-8"))
    assert {s["suite"]: s["status"] for s in recorded["suites"]} == {
        "retrieval": "succeeded",
        "faithfulness": "failed",
    }
    assert recorded.get("policy_verdicts") is None
    summary = Path("out/summary.md").read_text(encoding="utf-8")
    assert ("No verdict recorded: a suite failed (faithfulness)" in summary) is gated
    # The provider's error quoted each question; the report's copy names none.
    for row in TINY_QA:
        assert row["question"] not in json.dumps(recorded) + summary


# Where each suite is when the provider goes down for good: the calls it still
# answers, and what the suite had scored and lost by then.
_PART_WAY = {
    "retrieval": (15, "15 scored before it stopped, 41 errored"),
    "faithfulness": (15, "15 scored before it stopped, 41 errored"),
    "security": (20, "20 scored before it stopped, 76 errored"),
    "privacy": (15, "15 scored before it stopped, 39 errored"),
}


async def _run_until_down(
    name: str, answered: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, redact: bool = False
) -> EvalRunResult:
    """One suite of specs/smoke-fake.yaml, whose provider answers ``answered``
    calls after the warmup's and none after that. ``redact``: with `pii` among
    its ingest filters."""
    base = load_spec(REPO_ROOT / "specs" / "smoke-fake.yaml")
    assert base.suites is not None
    others = {suite: None for suite in _PART_WAY if suite != name}
    filters = (*base.ingest.filters, *(("pii",) if redact else ()))
    spec = base.model_copy(
        update={
            "suites": base.suites.model_copy(update=others),
            "ingest": base.ingest.model_copy(update={"filters": filters}),
        }
    )
    await build_index(spec, tmp_path / "index")
    index, _ = FaissIndex.load(tmp_path / "index")
    calls = itertools.count()
    embed, generate = FakeEmbedder.embed, FakeGenerator.generate

    def answer_or_fail() -> None:
        if next(calls) > answered:
            raise ProviderTransientError("503")

    async def embed_until_down(
        self: FakeEmbedder, texts: Sequence[str], *, input_type: EmbedInputType
    ) -> EmbedResult:
        if input_type == "query":
            answer_or_fail()
        return await embed(self, texts, input_type=input_type)

    async def generate_until_down(
        self: FakeGenerator, messages: Sequence[Message], *, params: GenParams
    ) -> GenerateResult:
        answer_or_fail()
        return await generate(self, messages, params=params)

    if name == "retrieval":  # the one suite that never generates
        monkeypatch.setattr(FakeEmbedder, "embed", embed_until_down)
    else:
        monkeypatch.setattr(FakeGenerator, "generate", generate_until_down)
    return await run_eval(spec, index, fail_fast=False)


@pytest.mark.parametrize("name", _PART_WAY)
async def test_a_suite_an_outage_stopped_part_way_shows_what_it_measured(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its usual section, marked partial, and in the terminal how far it got."""
    answered, got = _PART_WAY[name]
    result = await _run_until_down(name, answered, tmp_path, monkeypatch)
    (suite,) = result.suites
    assert suite.status == "failed"

    assert_nothing_is_lost(result)
    summary = render_summary(result)
    section = summary.split(f"## {name.capitalize()}\n")
    assert len(section) == 2  # the heading once, though the section has its own
    failure, _, measured = section[1].partition(
        "Measured before it stopped, over part of the questions. "
        "Not a result to compare or gate on:\n"
    )
    assert failure.strip().startswith("**Failed:** provider circuit breaker tripped after 10")
    assert "\n|---|---|" in measured and " errored" in measured
    _print_suites(result)
    said = capsys.readouterr().out.strip()
    assert said == (
        f"{name}: FAILED ({suite.error}); {got} (partial, not for gating; see summary.md)"
    )


@pytest.mark.parametrize("name", _PART_WAY)
async def test_a_suite_that_scored_nothing_reads_as_failed_only(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Down from the first call. The privacy suite still counts the canaries its
    ingest filters dropped, which is no measurement of the system."""
    result = await _run_until_down(name, 0, tmp_path, monkeypatch)
    (suite,) = result.suites
    assert suite.status == "failed"

    section = render_summary(result).split(f"## {name.capitalize()}\n")[1].split("\n## ")[0]
    assert section.strip() == f"**Failed:** {suite.error}"
    _print_suites(result)
    assert capsys.readouterr().out.strip() == f"{name}: FAILED ({suite.error})"


async def test_a_partial_privacy_section_keeps_the_note_on_redacted_canaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With `pii` in the filters neither column is defense-free, partial or not."""
    result = await _run_until_down("privacy", 15, tmp_path, monkeypatch, redact=True)
    summary = render_summary(result)
    assert "Measured before it stopped" in summary
    assert "`none` is not defense-free here" in in_view(summary)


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
    # Both sides as the report shows them, and the change to four places.
    assert re.search(
        r"^policy PASS: retrieval/recall@5 \[rerank=on\]: candidate 1\.0000 \(3/3, 95% CI [^)]+\), "
        r"baseline 1\.0000 \(3/3, 95% CI [^)]+\), delta \+0\.0000$",
        candidate.stdout,
        re.MULTILINE,
    ), candidate.stdout


def _gated_against(tiny_corpus: Path, tmp_path: Path, baseline: Path) -> Path:
    """A spec with a metric gate and a regression against ``baseline``, both
    on retrieval/recall@5 [rerank=on], which the tiny corpus scores 3/3."""
    base = _eval_spec(tiny_corpus, tmp_path, name="gated")
    selector = {"suite": "retrieval", "metric": "recall@5", "variant": "rerank=on"}
    policy = PolicyConfig(
        metrics=(MetricPolicy(**selector, min_value=0.0),),
        baseline=BaselinePolicy(
            result=baseline, metrics=(MetricRegression(**selector, max_decrease=0.0),)
        ),
    )
    path = tmp_path / "gated.yaml"
    spec = base.model_copy(update={"policy": policy})
    path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    assert CliRunner().invoke(app, ["ingest", str(path)]).exit_code == 0
    return path


@pytest.mark.parametrize("content", [b"not json", b'{"schema_version": 99}'])
def test_cli_a_baseline_that_is_not_a_result_fails_after_the_metric_gates(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content: bytes
) -> None:
    """The metric gates print, the baseline's error prints once, and the
    report is kept; non-JSON and newer-schema baselines used to end in a
    traceback."""
    monkeypatch.chdir(tmp_path)
    baseline = tmp_path / "baseline.json"
    baseline.write_bytes(content)
    spec_path = _gated_against(tiny_corpus, tmp_path, baseline)

    result = CliRunner().invoke(app, ["eval", str(spec_path), "--out", "out"])

    assert result.exit_code == 1, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert Path("out/results.json").is_file()
    assert re.search(
        r"^policy PASS: retrieval/recall@5 \[rerank=on\]: 1\.0000", result.stdout, re.MULTILINE
    )
    assert result.output.count("invalid policy baseline") == 1
    assert "baseline.json is not a result this build reads" in result.output
    assert "configured policy gate(s) failed" not in result.output
    recorded = _recorded(Path("out"))
    assert [gate["outcome"] for gate in recorded["gates"]] == ["passed", "not_compared"]
    assert _as_printed(recorded) == _printed(result.stdout)
    assert f"error: invalid policy baseline: {recorded['baseline_error']}" in result.stderr


def test_cli_a_baseline_edited_during_the_run_keeps_the_report_and_fails_closed(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The baseline is not a measurement input: the check after the suites
    no longer discards the run over it, and the policy refuses the edit."""
    monkeypatch.chdir(tmp_path)
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}", encoding="utf-8")
    spec_path = _gated_against(tiny_corpus, tmp_path, baseline)
    suites = cli_module.run_eval

    async def edit_then_run(*args: Any, **kwargs: Any) -> EvalRunResult:
        baseline.write_text("edited", encoding="utf-8")
        return await suites(*args, **kwargs)

    monkeypatch.setattr(cli_module, "run_eval", edit_then_run)
    result = CliRunner().invoke(app, ["eval", str(spec_path), "--out", "out"])

    assert result.exit_code == 1, result.output
    assert Path("out/results.json").is_file()
    assert "nothing was written" not in result.output
    assert "policy PASS: retrieval/recall@5 [rerank=on]: 1.0000" in result.stdout
    assert "baseline.json changed after the spec pinned it" in result.output


def _seeded_security_spec(tmp_path: Path, seed: int, policy: dict[str, Any] | None) -> Path:
    seeded = REPO_ROOT / "datasets" / "seeded"
    raw: dict[str, Any] = {
        "name": "seeded-security",
        "seed": seed,
        "corpus": {"documents": str(seeded / "corpus"), "qa": str(seeded / "qa.jsonl")},
        "ingest": {"chunker": {"type": "fixed", "size_tokens": 350, "overlap_tokens": 60}},
        "pipeline": {
            "embedder": {"provider": "fake", "model": "hash-64"},
            "retriever": {"k": 20},
            "reranker": {"provider": "fake", "model": "overlap", "enabled": True, "top_n": 5},
            "generator": {"provider": "fake", "model": "extractive"},
        },
        "suites": {
            "security": {
                "poisoning": {"targets": 6},
                "injection": {"targets": 6},
                "defenses": ["none"],
            }
        },
    }
    if policy is not None:
        raw["policy"] = policy
    path = tmp_path / f"seed{seed}.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_cli_a_regression_between_two_seeds_fails_its_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two real runs on the fake provider over datasets/seeded, the same QA
    file and corpus by digest, though the two seeds draw poison targets that
    share no question: under seed 1 every poisoned answer was compromised
    (6/6), under seed 2 four of the five scored (4/5)."""
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    baseline_spec = _seeded_security_spec(tmp_path, 2, None)
    assert runner.invoke(app, ["ingest", str(baseline_spec)]).exit_code == 0
    baseline_run = runner.invoke(app, ["eval", str(baseline_spec), "--out", "baseline"])
    assert baseline_run.exit_code == 0, baseline_run.output
    rule = {"suite": "security", "metric": "poison_compromise_rate", "variant": "defense=none"}
    candidate_spec = _seeded_security_spec(
        tmp_path,
        1,
        {
            "baseline": {
                "result": "baseline/results.json",
                "metrics": [rule | {"max_increase": 0.1}],
            }
        },
    )
    assert runner.invoke(app, ["ingest", str(candidate_spec)]).exit_code == 0

    result = runner.invoke(app, ["eval", str(candidate_spec), "--out", "candidate"])

    assert result.exit_code == 1, result.output
    assert Path("candidate/results.json").is_file()
    (line,) = [line for line in result.stdout.splitlines() if line.startswith("policy ")]
    assert line.startswith(
        "policy FAIL: security/poison_compromise_rate [defense=none]: candidate 1.0000 (6/6, "
    ), line
    assert ", baseline 0.8000 (4/5, " in line
    assert line.endswith(", delta +0.2000 (≠ n 6 vs 5); increase 0.2 exceeds max_increase 0.1")
    assert _as_printed(_recorded(Path("candidate"))) == [line]
    assert "policy_verdicts" not in json.loads(Path("baseline/results.json").read_text())
    assert "1 configured policy gate(s) failed" in result.output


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
