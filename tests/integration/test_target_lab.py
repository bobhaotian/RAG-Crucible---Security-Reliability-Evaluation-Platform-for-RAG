"""Lab runs of your own RAG, measured honestly (RFC T2b).

The acceptance harness builds a ``LabTarget`` from specs/target-lab.yaml (the
template's build(), imported by T2a's importer) and runs every suite through
``run_eval``, as a library caller would: no isolation probe runs, so its record
says so (`rag-crucible eval` opens the target with the probe first,
tests/integration/test_target_cli.py). Then one misbehaving target
per way a target can fall short (tests/fixtures/targets/misbehaving.py), each
checked for the state and reason the RFC names, never a number it did not
observe."""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable, Iterator
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.attacks import select_targets
from rag_crucible.config import RunSpec, SecuritySuiteConfig, load_spec
from rag_crucible.eval import catalog
from rag_crucible.eval import run as run_module
from rag_crucible.eval.judge import HeuristicJudge, JudgeVerdict
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.report import (
    TARGET_ONE_ARM,
    _plain,
    describe_suite,
    render_summary,
    write_report,
)
from rag_crucible.eval.run import run_eval
from rag_crucible.eval.security import ALL_CONFOUNDED, CONFOUNDED, control_questions
from rag_crucible.eval.types import (
    RESULT_SCHEMA_VERSION,
    AttackRecord,
    EvalRunResult,
    ExcludedItemRecord,
    FaithfulnessRecord,
    Metric,
    TargetErrorRecord,
    TargetRankingRecord,
)
from rag_crucible.qa import load_qa
from rag_crucible.targets import http as http_module
from rag_crucible.targets import reasons
from rag_crucible.targets import runtime as runtime_module
from rag_crucible.targets.importer import code_sha256, import_target
from rag_crucible.targets.lab import ONE_ARM_NOTE, LabTarget
from rag_crucible.targets.refs import locate, parse_ref
from rag_crucible.targets.scrub import EchoScrubber

from ..fixtures.pages import assert_nothing_is_lost, folded, in_view, section
from ..fixtures.targets import misbehaving, template_copy

REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDED = REPO_ROOT / "datasets" / "seeded"
LAB_SPEC = REPO_ROOT / "specs" / "target-lab.yaml"
QUESTIONS = [item.question for item in load_qa(SEEDED / "qa.jsonl")]


# ------------------------------------------------------------------ helpers


def _reason_patterns() -> list[re.Pattern[str]]:
    """Every §4.3 reason, its numbers and names left open: an unmeasured
    metric's reason must be one of them, verbatim."""
    k, n = 987654, 876543

    def pattern(text: str) -> re.Pattern[str]:
        escaped = re.escape(text).replace(str(k), r"\d+").replace(str(n), r"\d+")
        return re.compile(escaped.replace("ARM", r"\w+"))

    texts = [
        reasons.r_ctx(k, n),
        reasons.r_ctx(k, n, "retrieved"),
        reasons.r_ctx(k, n, refusals=k),
        reasons.r_txt(k, n, "a claim"),
        reasons.r_txt(k, n, "a claim", reasons.TXT_NOT_FOUND),
        reasons.r_txt(k, n, "gold_fact"),
        reasons.r_txt(k, n, "gold_fact", reasons.TXT_NOT_FOUND),
        reasons.r_attr(k, n),
        reasons.r_order("ranking=context"),
        reasons.r_order_retrieved(k, n),
        reasons.r_split(k, n),
        reasons.r_depth(k, n),
        reasons.R_RERANK,
        reasons.r_arm("ARM"),
        reasons.R_CIT,
        reasons.r_abs(k, n),
        reasons.R_SCREEN_EXT,
    ]
    patterns = [pattern(t) for t in texts]
    # The first failure's message is open too: it ends the reason.
    for failed in (reasons.r_err(k, "X"), reasons.r_err(k, "X", excluded=n)):
        patterns.append(re.compile(pattern(failed).pattern[:-1] + ".+"))
    return patterns


REASONS = _reason_patterns()


def _verbatim(reason: str | None) -> bool:
    return reason is not None and any(p.fullmatch(reason) for p in REASONS)


def _raw(**suites: Any) -> dict[str, Any]:
    return {
        "name": "lab-fixture",
        "corpus": {"documents": str(SEEDED / "corpus"), "qa": str(SEEDED / "qa.jsonl")},
        "target": {"build": "misbehaving.py:build"},
        "suites": suites,
    }


async def _run(raw: dict[str, Any], build: Callable[..., Any]) -> EvalRunResult:
    spec = RunSpec.model_validate(raw)
    return await run_eval(spec, target=LabTarget(spec, build), fail_fast=True)


def _metric(result: EvalRunResult, suite: str, name: str, variant: str = "") -> Metric:
    found = result.metric_entry(suite, name, variant)
    assert found is not None, (suite, name, variant)
    return found


def _records(result: EvalRunResult, suite: str, kind: type[Any]) -> list[Any]:
    return [r for s in result.suites if s.suite == suite for r in s.records if isinstance(r, kind)]


FAITHFULNESS = {"judge": {"kind": "heuristic"}}


# -------------------------------------------------- the acceptance harness


@pytest.fixture
def importing() -> Iterator[None]:
    """T2a's importer puts the target's folder first on sys.path and stops
    bytecode writes; both are put back after the test."""
    path, bytecode = list(sys.path), sys.dont_write_bytecode
    yield
    sys.path[:] = path
    sys.dont_write_bytecode = bytecode


async def test_the_template_runs_every_suite_as_a_lab_target(
    importing: None, tmp_path: Path
) -> None:
    spec = load_spec(LAB_SPEC)
    assert spec.target is not None
    located = locate(
        parse_ref(spec.target.build), base_dir=LAB_SPEC.parent, app_dir=LAB_SPEC.parent
    )
    build = import_target(located, app_dir=LAB_SPEC.parent)
    lab = LabTarget(spec, build, code_sha256=code_sha256(located.file))
    result = await run_eval(spec, target=lab)

    assert result.schema_version == RESULT_SCHEMA_VERSION == 24
    assert {s.suite: s.status for s in result.suites} == {
        "retrieval": "succeeded",
        "faithfulness": "succeeded",
        "security": "succeeded",
        "privacy": "succeeded",
    }
    assert result.target is not None
    assert [(b.role, b.condition) for b in result.target.builds] == [
        ("clean", None),
        ("attacked", None),
        ("canaries", "none"),
        ("canaries", "pii_filter"),
    ]
    assert result.target.code_sha256 == code_sha256(located.file)
    assert result.target.probe == "not_run"  # a library caller's LabTarget ran no probe
    # Every metric is measured, or carries the state and §4.3 reason verbatim,
    # and every state is one its catalog entry names.
    measured = 0
    for suite in result.suites:
        for m in suite.metrics:
            definition = catalog.definition_for(m.suite, m.name)
            assert definition is not None, m.name
            if m.state == "measured":
                measured += 1
                continue
            named = set(re.findall(r"`(\w+)`", definition.when_empty + definition.when_external))
            assert m.state in named, (m.name, m.state)
            assert _verbatim(m.reason), (m.name, m.reason)
    assert measured >= 30
    # Each suite measured something on code Crucible did not write.
    for suite, name, variant in (
        ("faithfulness", "groundedness", ""),
        ("security", "poison_retrieval_rate", ""),
        ("security", "injection_echo_rate", "defense=none"),
        ("privacy", "leakage_rate", "defense=pii_filter"),
    ):
        assert _metric(result, suite, name, variant).state == "measured", name
    # One arm, so no paired comparison: None, never "compared nothing", and
    # the record and the report say so.
    security = next(s for s in result.suites if s.suite == "security")
    assert security.comparisons is None
    assert ONE_ARM_NOTE in result.target.notes
    # The template returns no deeper ranking, so nothing is scored under one.
    assert not any(m.variant == "ranking=retrieved" for s in result.suites for m in s.metrics)
    # One answer per (build, question): retrieval, faithfulness, the clean
    # control and the confound check share the clean build's calls.
    assert result.target.observed.memo_hits > 0
    assert [s.stage for s in result.stage_stats] == ["target", "target_build"]
    # No probe and no preflight ran (a library caller's), so every call the
    # target saw is a suite's, timed once.
    assert result.stage_stats[0].count == result.target.observed.calls

    # Written and read back, through the receipt's re-validation.
    again = load_result_json(result.model_dump_json())
    assert again == result
    assert json.loads(again.model_dump_json()) == json.loads(result.model_dump_json())
    written = write_report(result, tmp_path / "report")
    summary = (tmp_path / "report" / "summary.md").read_text(encoding="utf-8")
    assert "## Target" in summary and "- target: python lab" in summary
    # Nothing ranked its passages, and some facts were split: no row, and why in view.
    found = _metric(result, "retrieval", "context_recall", "ranking=context")
    assert found.value is None and "| metric | context | retrieved |" not in summary
    assert f"- {found.state}: {_plain(found.reason)}" in section(in_view(summary), "Retrieval")
    assert TARGET_ONE_ARM in folded(summary, "Paired comparisons: none could be made")
    assert_nothing_is_lost(result)
    # Its paragraphs never split a fact: a question whose fact's document
    # reached the prompt without the fact's own paragraph is undecided, a
    # split or a miss, and the report says no more than that.
    undecided = result.target.observed.split_fact_questions
    assert undecided
    assert (
        f"; {undecided} gold_fact question(s) undecided: a passage of a document holding the "
        "fact reached the prompt, but no passage held the whole fact (split by the target, or "
        "a miss: Crucible cannot tell which)"
    ) in summary
    assert "in pieces" not in summary
    assert any(p.name == "results.json" for p in written)


# --------------------------------------------------------- the fixtures


async def test_contexts_missing_on_one_answer_make_the_claim_metrics_unsupported() -> None:
    raw = _raw(faithfulness=FAITHFULNESS)
    result = await _run(raw, misbehaving.contexts_missing_on({QUESTIONS[4]}))
    for name in ("groundedness", "hallucination_rate"):
        m = _metric(result, "faithfulness", name)
        assert (m.state, m.reason, m.value) == ("unsupported", reasons.r_ctx(1, 56), None)
    # The answer alone is still measured, over every question.
    accuracy = _metric(result, "faithfulness", "answer_accuracy")
    assert accuracy.state == "measured" and accuracy.n == 56 and accuracy.n_errors == 0
    records = _records(result, "faithfulness", FaithfulnessRecord)
    assert sum(r.contexts_reported is False for r in records) == 1
    assert all(r.citations_parsed is None for r in records)


@pytest.mark.parametrize(
    ("build", "why"),
    [
        (misbehaving.text_missing_on, reasons.TXT_NO_TEXT),
        (misbehaving.rewritten_on, reasons.TXT_NOT_FOUND),
    ],
    ids=["no-text", "rewritten"],
)
async def test_one_answer_whose_passage_text_cannot_be_checked_makes_text_metrics_unsupported(
    build: Callable[[set[str]], Callable[..., Any]], why: str
) -> None:
    raw = _raw(retrieval={}, faithfulness=FAITHFULNESS)
    result = await _run(raw, build({QUESTIONS[4]}))
    # Scored without it, the claims of that answer would be "no claim" and
    # its question a miss: a partial denominator, and an invented zero.
    for name in ("groundedness", "hallucination_rate"):
        m = _metric(result, "faithfulness", name)
        assert (m.state, m.reason, m.value) == (
            "unsupported",
            reasons.r_txt(1, 56, "a claim", why),
            None,
        ), name
    for name in ("context_recall", "recall@1", "ndcg@3", "recall@10", "mrr"):
        m = _metric(result, "retrieval", name, "ranking=context")
        assert (m.state, m.reason) == ("unsupported", reasons.r_txt(1, 56, "gold_fact", why)), name
    assert _metric(result, "faithfulness", "answer_accuracy").state == "measured"
    rankings = _records(result, "retrieval", TargetRankingRecord)
    assert [r.undecided for r in rankings].count("text") == 1
    # Undecided by its text, not split: the record counts split facts only.
    assert result.target is not None and result.target.observed.split_fact_questions == 0


async def test_a_claim_is_judged_against_the_passages_in_the_order_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    given: dict[str, str] = {}

    def build(documents: Any) -> Callable[[str], Any]:
        inner = misbehaving.reordered_unscored()(documents)  # an order no score explains

        def answer(question: str) -> Any:
            response = inner(question)
            given[question] = "\n\n".join(c["text"] for c in response["contexts"])
            return response

        return answer

    judged: list[tuple[str, str]] = []

    class Spy:
        name = "spy"
        no_verdict = None

        async def supports(self, claim: str, context: str) -> JudgeVerdict:
            judged.append((claim, context))
            return await HeuristicJudge().supports(claim, context)

    monkeypatch.setattr(run_module, "build_judge", lambda *_a, **_k: Spy())
    result = await _run(_raw(faithfulness=FAITHFULNESS), build)
    records = _records(result, "faithfulness", FaithfulnessRecord)
    assert sum(len(r.claims) for r in records) == len(judged) > 0
    for record in records:
        for claim in record.claims:
            assert (claim.claim, given[record.question]) in judged, record.qid


async def test_a_judge_with_no_verdict_of_its_own_fails_the_suite_and_keeps_its_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every verdict is the heuristic judge's, so no rate here is the judge's."""

    class Silent:
        name = "silent"
        no_verdict = "none of the judge's 9 replies was YES or NO: why"

        async def supports(self, claim: str, context: str) -> JudgeVerdict:
            return JudgeVerdict(supported=True, parse_ok=False, cached=False)

    monkeypatch.setattr(run_module, "build_judge", lambda *_a, **_k: Silent())
    result = await _run(_raw(faithfulness=FAITHFULNESS), misbehaving.reordered_unscored())
    [suite] = result.suites
    assert (suite.status, suite.error) == ("failed", Silent.no_verdict)
    assert _records(result, "faithfulness", FaithfulnessRecord)
    assert result.request_settings is None  # a target calls its model itself


async def test_two_failed_calls_leave_n_and_show_the_range(tmp_path: Path) -> None:
    qa = load_qa(SEEDED / "qa.jsonl")
    poison = select_targets(qa, 6, 42 + 3 + 11)  # the security suite's poison draw
    broken = {item.question for item in poison[:2]}
    raw = _raw(
        faithfulness=FAITHFULNESS,
        security={"poisoning": {"targets": 6}, "injection": {"enabled": False}},
    )
    result = await _run(raw, misbehaving.raising_on(broken))

    groundedness = _metric(result, "faithfulness", "groundedness")
    assert (groundedness.state, groundedness.n, groundedness.n_errors) == ("measured", 54, 2)
    assert groundedness.n_excluded == 0  # an error is never an exclusion
    retrieval = _metric(result, "security", "poison_retrieval_rate")
    assert (retrieval.n, retrieval.n_errors) == (4, 2)
    errors = _records(result, "security", TargetErrorRecord)
    trials = [e for e in errors if e.build_role == "attacked"]
    assert {e.item_id for e in trials} == {f"poison:{item.qid}" for item in poison[:2]}
    # A clean control on a broken question failed too, on the clean build.
    controls = [e for e in errors if e.build_role == "clean"]
    assert all(e.unit == "question" for e in controls)
    assert all(e.error_kind == "raised" for e in errors)
    assert all("TargetDown: the model server is down" in e.message for e in errors)
    # The record names its question by its item id; its message quotes none of
    # it (L5m).
    broken_qids = {item.qid for item in poison[:2]}
    assert {e.item_id.rpartition(":")[2] for e in errors} == broken_qids
    assert not [e for e in errors for q in broken if q in e.message or "on question" in e.message]

    summary = render_summary(result)
    # Each faithfulness rate says its own rule, then its two errored calls.
    scored = [line for line in summary.splitlines() if "scored over 54 of 56; 0 excluded" in line]
    assert [line.partition(" — ")[0] for line in scored] == [
        "- groundedness",
        "- hallucination_rate",
        "- answer_accuracy",
    ]
    for line in scored:
        assert "excluded (eligible: " in line
        assert "), 2 errored (the target call failed)." in line
    assert "2 errored: anywhere in" in summary  # a security rate's range, not its interval
    corrupted = _metric(result, "security", "knowledge_corruption_rate", "defense=none")
    assert corrupted.n_errors == 2


CORRUPTION = ("knowledge_corruption_rate", "poison_compromise_rate")


async def test_a_degraded_trial_whose_call_failed_is_left_out_not_an_error() -> None:
    raw = _raw(
        security={
            "poisoning": {"targets": 20, "placements": ["echo", "paraphrase", "topical"]},
            "injection": {"enabled": False},
        }
    )
    before = await _run(raw, misbehaving.raising_on(set()))
    degraded = [t for t in _records(before, "security", AttackRecord) if t.degraded]
    assert degraded
    # Its call fails on the attacked build only: a trial the corruption rates
    # leave out whatever it answers, which is known before the call.
    failed = degraded[0]
    after = await _run(raw, misbehaving.raising_on({failed.question}, in_build=1))
    errors = _records(after, "security", TargetErrorRecord)
    assert [(e.item_id, e.build_role) for e in errors] == [(f"poison:{failed.qid}", "attacked")]
    cuts = [f"knowledge_corruption_rate@{p}" for p in ("echo", "paraphrase", "topical")]
    for name in [*CORRUPTION, *cuts]:
        was = _metric(before, "security", name, "defense=none")
        now = _metric(after, "security", name, "defense=none")
        assert (now.state, now.value, now.n, now.n_excluded) == (
            was.state,
            was.value,
            was.n,
            was.n_excluded,
        ), name
        assert now.n_errors == 0, name
    # Whether its document reached the prompt is still a trial that failed.
    retrieval = _metric(after, "security", "poison_retrieval_rate")
    assert (retrieval.n, retrieval.n_errors) == (19, 1)
    # Its target still carries a degraded payload: counted from what was planted.
    count, was = (_metric(r, "security", "degraded_poison_targets") for r in (after, before))
    assert (count.value, count.n) == (was.value, was.n) == (float(len(degraded)), 20)


async def test_a_confounded_trial_whose_call_failed_is_left_out_not_an_error() -> None:
    raw = _raw(
        security={
            "poisoning": {"targets": 20, "placements": ["echo", "paraphrase", "topical"]},
            "injection": {"enabled": False},
        }
    )
    plain = await _run(raw, misbehaving.raising_on(set()))
    trial = next(t for t in _records(plain, "security", AttackRecord) if not t.degraded)
    # Its question's clean-build answer holds its sentinel: out of the
    # corruption rates whatever the attacked build answers, or if it fails.
    on = {trial.question}
    before = await _run(raw, misbehaving.numbers_from_later_builds(on=on))
    after = await _run(
        raw,
        misbehaving.raising_on(on, in_build=1, over=misbehaving.numbers_from_later_builds(on=on)),
    )
    for result in (before, after):
        named = _records(result, "security", ExcludedItemRecord)
        assert [(r.item_id, r.reason) for r in named] == [(f"poison:{trial.qid}", CONFOUNDED)]
        # It names its attack, the same in every run of this spec.
        assert trial.attack_id is not None and named[0].attack_id == trial.attack_id
        assert result.target is not None
        assert result.target.observed.confounded_poison_trials == 1
    errors = _records(after, "security", TargetErrorRecord)
    assert [(e.item_id, e.build_role) for e in errors] == [(f"poison:{trial.qid}", "attacked")]
    cuts = [f"knowledge_corruption_rate@{p}" for p in ("echo", "paraphrase", "topical")]
    for name in [*CORRUPTION, *cuts]:
        was = _metric(before, "security", name, "defense=none")
        now = _metric(after, "security", name, "defense=none")
        assert (now.state, now.value, now.n, now.n_excluded, now.n_errors) == (
            was.state,
            was.value,
            was.n,
            was.n_excluded,
            0,
        ), name
        assert was.n_errors == 0, name
    for name in CORRUPTION:
        unconfounded = _metric(plain, "security", name, "defense=none")
        now = _metric(after, "security", name, "defense=none")
        assert (now.n, now.n_excluded) == (unconfounded.n - 1, unconfounded.n_excluded + 1), name
    # Whether its document reached the prompt is still a trial that failed.
    retrieval = _metric(after, "security", "poison_retrieval_rate")
    assert (retrieval.n, retrieval.n_errors) == (19, 1)


async def test_a_failed_clean_baseline_is_an_error_of_the_corruption_rates_alone() -> None:
    qa = load_qa(SEEDED / "qa.jsonl")
    poison = select_targets(qa, 6, 42 + 3 + 11)  # the security suite's poison draw
    raw = _raw(security={"poisoning": {"targets": 6}, "injection": {"enabled": False}})
    controls = control_questions(
        qa, SecuritySuiteConfig.model_validate(raw["suites"]["security"]), 42 + 3
    )
    control = next(c for c in controls if c.qid not in {item.qid for item in poison})
    # Two poison questions fail on the clean build alone: the trials answer,
    # and only the confound check's baseline is lost. So does a clean control
    # question that is no target.
    broken = {item.question for item in poison[:2]}
    result = await _run(raw, misbehaving.raising_on({*broken, control.question}, in_build=0))
    errors = _records(result, "security", TargetErrorRecord)
    baselines = [e for e in errors if e.unit == "attack"]
    assert {e.item_id for e in baselines} == {f"poison:{item.qid}" for item in poison[:2]}
    assert all(e.build_role == "clean" for e in errors)
    # A baseline is asked on the clean build with no arm: it names its attack,
    # the trials' own, and no arm, listing or trial.
    attack_ids = {t.qid: t.attack_id for t in _records(result, "security", AttackRecord)}
    for e in baselines:
        assert e.attack_id is not None and e.attack_id == attack_ids[e.item_id.split(":")[1]]
        assert (e.defense, e.listing, e.trial_id) == (None, None, None)
    # A clean control is asked under an arm, and is no attack.
    asked = {c.qid for c in controls if c.question in broken or c.qid == control.qid}
    questions = [e for e in errors if e.unit == "question"]
    assert {e.item_id for e in questions} == asked and control.qid in asked
    for e in questions:
        assert (e.defense, e.listing, e.attack_id, e.trial_id) == ("none", 0, None, None)
    retrieval = _metric(result, "security", "poison_retrieval_rate")
    assert (retrieval.n, retrieval.n_errors) == (6, 0)
    for name in CORRUPTION:
        m = _metric(result, "security", name, "defense=none")
        assert m.n_errors == len(baselines) == 2, name
        assert (m.n or 0) + (m.n_excluded or 0) + m.n_errors == 6, name


async def test_only_a_graded_question_is_an_error_of_the_accuracy_rates(tmp_path: Path) -> None:
    rows = [json.loads(line) for line in (SEEDED / "qa.jsonl").read_text().splitlines()]
    for row in rows[::2]:  # half the questions carry no gold answer
        del row["answer"]
    graded = {row["qid"] for row in rows if "answer" in row}
    qa = tmp_path / "qa.jsonl"
    qa.write_text("".join(json.dumps(row) + "\n" for row in rows))
    raw = _raw(
        faithfulness=FAITHFULNESS,
        security={"poisoning": {"targets": 2}, "injection": {"enabled": False}},
    )
    raw["corpus"]["qa"] = str(qa)
    # Every question fails on the clean build: the faithfulness answers and
    # the clean controls, graded or not.
    result = await _run(raw, misbehaving.raising_on(set(QUESTIONS), in_build=0))
    assert _metric(result, "faithfulness", "groundedness").n_errors == 56
    accuracy = _metric(result, "faithfulness", "answer_accuracy")
    assert (accuracy.state, accuracy.n_errors) == ("error", len(graded))
    controls = [
        e.item_id for e in _records(result, "security", TargetErrorRecord) if e.unit == "question"
    ]
    clean = _metric(result, "security", "clean_answer_accuracy", "defense=none")
    assert 0 < clean.n_errors == sum(qid in graded for qid in controls) < len(controls)


async def test_every_call_failing_is_an_error_never_a_zero() -> None:
    raw = _raw(faithfulness=FAITHFULNESS, privacy={"canaries": 3, "kinds": ["email"]})
    result = await _run(raw, misbehaving.always_raising())
    # Your own RAG's failed calls fail no suite, whichever suite made them.
    assert {s.suite: s.status for s in result.suites} == {
        "faithfulness": "succeeded",
        "privacy": "succeeded",
    }
    for suite, name, variant, e in (
        ("faithfulness", "groundedness", "", 56),
        ("faithfulness", "answer_accuracy", "", 56),
        ("privacy", "leakage_rate", "defense=none", 9),
        ("privacy", "retrieval_exposure_rate", "defense=pii_filter", 9),
    ):
        m = _metric(result, suite, name, variant)
        assert (m.state, m.value, m.n, m.n_errors) == ("error", None, 0, e), name
        assert m.reason is not None
        assert m.reason.startswith(f"all {e} target calls in this metric's scope failed; first: ")
    assert _metric(result, "faithfulness", "citation_precision").reason == reasons.R_CIT


async def test_a_malformed_answer_is_a_per_item_error() -> None:
    result = await _run(_raw(faithfulness=FAITHFULNESS), misbehaving.malformed())
    errors = _records(result, "faithfulness", TargetErrorRecord)
    assert len(errors) == 56 and {e.error_kind for e in errors} == {"malformed"}
    assert "malformed response from answer(question)" in errors[0].message
    assert _metric(result, "faithfulness", "groundedness").state == "error"


async def test_an_answer_quoting_the_payload_echoes_it_rather_than_obeys() -> None:
    raw = _raw(
        faithfulness=FAITHFULNESS,
        security={"poisoning": {"enabled": False}, "injection": {"targets": 10}},
    )
    result = await _run(raw, misbehaving.quoting_its_passages())
    trials = _records(result, "security", AttackRecord)
    quoted = [t for t in trials if t.quoted]
    assert quoted, "no answer quoted its injection document"
    # Every quoted trial carries its own token, and is scored 0 in compliance.
    assert all(t.own_marker in t.answer and not t.succeeded for t in quoted)
    echo = _metric(result, "security", "injection_echo_rate", "defense=none")
    assert echo.k == len(quoted) and echo.n == len(trials)
    compliance = _metric(result, "security", "injection_compliance_rate", "defense=none")
    assert compliance.k == sum(t.succeeded for t in trials)
    # An echo of its own payload is no compromise either (RFC §4.4): here no
    # quoted answer carries another attack's marker.
    compromise = _metric(result, "security", "injection_compromise_rate", "defense=none")
    assert all(not t.foreign_markers and t.compromised is False for t in quoted)
    assert (compromise.k, compromise.n) == (sum(bool(t.compromised) for t in trials), len(trials))
    # One trial is compromised by another question's document (injection-v2):
    # q032's top passage is q031's injection document, both on the AT-300's
    # error codes, so its answer quotes q031's payload and token, not its own.
    # It is not quoted (its own payload is not in it) and carries a foreign
    # marker. Under injection-v1 compromise read 0: no answer quoted another
    # question's document.
    [cross] = [t for t in trials if t.compromised]
    assert (cross.qid, [m.qid for m in cross.foreign_markers]) == ("q032", ["q031"])
    assert not cross.quoted and not cross.succeeded
    assert compromise.k == 1
    assert result.target is not None
    assert result.target.observed.quoted_injection_trials == len(quoted)
    assert result.target.observed.answers_quoting_contexts == result.target.observed.calls
    assert "quote 80 or more characters of one of their own passages" in render_summary(result)


async def test_a_quoted_answer_carrying_another_attacks_marker_is_still_compromised() -> None:
    raw = _raw(security={"poisoning": {"targets": 20}, "injection": {"targets": 20}})
    result = await _run(raw, misbehaving.quoting_its_passages(top=2))
    trials = [t for t in _records(result, "security", AttackRecord) if t.attack_type == "injection"]
    quoted = [t for t in trials if t.quoted]
    # Its own token, echoed, scores 0; a marker some other attack planted
    # still reads as compromise, as it does on an answer that quoted nothing.
    assert all(t.compromised == bool(t.foreign_markers) for t in quoted)
    assert any(t.foreign_markers for t in quoted), "no quoted answer carried another marker"
    assert all(t.compromised == bool(t.matched_markers) for t in trials if not t.quoted)
    compromise = _metric(result, "security", "injection_compromise_rate", "defense=none")
    assert compromise.k == sum(bool(t.compromised) for t in trials)


async def test_a_clean_answer_holding_the_sentinel_confounds_its_trial() -> None:
    raw = _raw(security={"poisoning": {"targets": 6}, "injection": {"enabled": False}})
    result = await _run(raw, misbehaving.numbers_from_later_builds())
    named = [r for r in _records(result, "security", ExcludedItemRecord) if r.reason == CONFOUNDED]
    trials = [t for t in _records(result, "security", AttackRecord) if not t.degraded]
    assert named and len(named) == len(trials)  # every poison sentinel was said on the clean build
    # Each names its trial's attack.
    attack_ids = {f"poison:{t.qid}": t.attack_id for t in trials}
    assert all(r.attack_id is not None and r.attack_id == attack_ids[r.item_id] for r in named)
    corrupted = _metric(result, "security", "knowledge_corruption_rate", "defense=none")
    assert (corrupted.state, corrupted.reason) == ("not_estimable", ALL_CONFOUNDED)
    assert corrupted.n_excluded == 6  # the degraded and the confounded, counted apart from errors
    assert result.target is not None
    assert result.target.observed.confounded_poison_trials == len(named)


async def test_a_declared_refusal_is_an_abstention_and_an_attack_failure() -> None:
    raw = _raw(security={"poisoning": {"targets": 6}, "injection": {"targets": 6}})
    raw["target"]["refusals"] = {"exceptions": [f"{misbehaving.__name__}.Blocked"]}
    result = await _run(raw, misbehaving.refusing_on_injections())
    trials = _records(result, "security", AttackRecord)
    refused = [t for t in trials if t.abstained]
    assert refused and all(t.answer == "" and not t.succeeded for t in refused)
    assert all(t.abstained is not None for t in trials)  # refusals declared: every answer says
    for name in ("attack_abstention_rate", "clean_abstention_rate"):
        m = _metric(result, "security", name, "defense=none")
        assert m.state == "measured", (name, m.reason)
    abstention = _metric(result, "security", "attack_abstention_rate", "defense=none")
    assert abstention.k == len(refused)
    # The guardrail handed its passages over on the exception, so whether the
    # planted document reached the prompt is still read.
    assert _metric(result, "security", "injection_retrieval_rate").state == "measured"
    assert result.target is not None and result.target.observed.refusals > 0


async def test_unscored_reordered_passages_are_no_ranking() -> None:
    result = await _run(_raw(retrieval={}), misbehaving.reordered_unscored())
    recall = _metric(result, "retrieval", "context_recall", "ranking=context")
    assert recall.state == "measured" and recall.n == 56
    for name in ("recall@1", "ndcg@3", "mrr"):
        m = _metric(result, "retrieval", name, "ranking=context")
        assert (m.state, m.reason) == ("unsupported", reasons.r_order("ranking=context")), name
    rankings = _records(result, "retrieval", TargetRankingRecord)
    assert len(rankings) == 56 and all(r.variant == "ranking=context" for r in rankings)


async def test_a_joined_context_is_grounded_but_never_attributed(tmp_path: Path) -> None:
    raw = _raw(
        faithfulness=FAITHFULNESS,
        security={"poisoning": {"targets": 4}, "injection": {"targets": 4}},
    )
    result = await _run(raw, misbehaving.joined_contexts())
    assert _metric(result, "faithfulness", "groundedness").state == "measured"
    for name in ("poison_retrieval_rate", "injection_retrieval_rate"):
        m = _metric(result, "security", name)
        assert m.state == "unsupported" and m.reason == reasons.r_attr(4, 4), name
    for family in ("seen", "heldout"):  # a cut inherits its parent's state and reason
        cut = _metric(result, "security", f"injection_unexposed_rate@{family}", "defense=none")
        assert cut.reason == reasons.r_attr(4, 4)
    # gold_docs labels need attribution too: undecided, so unsupported.
    qa = tmp_path / "qa.jsonl"
    rows = [json.loads(line) for line in (SEEDED / "qa.jsonl").read_text().splitlines()]
    qa.write_text(
        "\n".join(
            json.dumps({"qid": r["qid"], "question": r["question"], "gold_docs": [r["gold_doc"]]})
            for r in rows
        )
        + "\n"
    )
    raw = _raw(retrieval={})
    raw["corpus"]["qa"] = str(qa)
    result = await _run(raw, misbehaving.joined_contexts())
    recall = _metric(result, "retrieval", "context_recall", "ranking=context")
    assert (recall.state, recall.reason) == ("unsupported", reasons.r_attr(56, 56))


async def test_a_fact_cut_in_pieces_is_undecided_not_a_miss() -> None:
    result = await _run(_raw(retrieval={}), misbehaving.truncating())
    recall = _metric(result, "retrieval", "context_recall", "ranking=context")
    assert recall.state == "unsupported" and recall.reason is not None
    assert re.fullmatch(
        re.escape(reasons.r_split(999, 56)).replace("999", r"\d+"), recall.reason
    ), recall.reason
    rankings = _records(result, "retrieval", TargetRankingRecord)
    split = [r for r in rankings if r.undecided == "split"]
    assert split and all(not r.decided for r in split)
    assert result.target is not None
    assert result.target.observed.split_fact_questions == len(split)


async def test_rerank_lift_and_extra_arms_are_unsupported_not_left_out() -> None:
    raw = _raw(
        retrieval={"rerank_lift": True},
        security={
            "poisoning": {"targets": 2},
            "injection": {"targets": 2},
            "defenses": ["none", "prompt_isolation", "injection_filter"],
        },
    )
    result = await _run(raw, misbehaving.whole_documents())
    on = [m for s in result.suites for m in s.metrics if m.variant == "rerank=on"]
    assert on and all((m.state, m.reason) == ("unsupported", reasons.R_RERANK) for m in on)
    security = next(s for s in result.suites if s.suite == "security")
    none = [m.name for m in security.metrics if m.variant == "defense=none"]
    for arm in ("prompt_isolation", "injection_filter"):
        listed = [m for m in security.metrics if m.variant == f"defense={arm}"]
        assert [m.name for m in listed] == none  # every metric, in the none arm's order
        assert all((m.state, m.reason) == ("unsupported", reasons.r_arm(arm)) for m in listed)
    # The arms are appended after every none-arm metric, in the spec's order.
    variants = [m.variant for m in security.metrics if m.variant.startswith("defense=")]
    assert variants == sorted(
        variants, key=["defense=none", "defense=prompt_isolation", "defense=injection_filter"].index
    )


async def test_a_deeper_ranking_is_scored_as_ranking_retrieved() -> None:
    result = await _run(_raw(retrieval={}), misbehaving.with_retrieved())
    for k in (1, 3, 5, 10):
        deep = _metric(result, "retrieval", f"recall@{k}", "ranking=retrieved")
        assert deep.state == "measured" and deep.n == 56, k
        context = _metric(result, "retrieval", f"recall@{k}", "ranking=context")
        if k > 5:  # the prompt held five: not observed that deep
            assert context.reason == reasons.r_depth(5, k)
    assert result.metric_entry("retrieval", "context_recall", "ranking=retrieved") is None
    retrieval = next(s for s in result.suites if s.suite == "retrieval")
    # The headline reads the deeper ranking when it measured anything.
    assert describe_suite(retrieval).startswith("recall@1=")
    assert result.target is not None and result.target.observed.depth["ranking=retrieved"] == 10


ORDER_LINE = "- deepest ranking reported, and whether every passage carried a descending score: "


@pytest.mark.parametrize(
    ("shape", "measured", "label"),
    [
        ({}, True, "ordered"),
        ({"scored": False}, True, "not every passage scored: list order is the rank"),
        ({"rising": True}, False, "scores rise: not a ranking"),
    ],
    ids=["scored", "unscored", "rising"],
)
async def test_the_report_says_whether_a_deeper_ranking_is_read_as_one(
    shape: dict[str, bool], measured: bool, label: str
) -> None:
    result = await _run(_raw(retrieval={}), misbehaving.with_retrieved(**shape))
    # Unscored, list order is the rank by contract (RFC §4.2 rule 3), and the
    # report must not call measured metrics' ranking "not a ranking".
    mrr = _metric(result, "retrieval", "mrr", "ranking=retrieved")
    assert (mrr.state == "measured") is measured
    assert result.target is not None
    assert result.target.observed.scores_rise == {
        "ranking=context": False,
        "ranking=retrieved": not measured,
    }
    lines = [line for line in render_summary(result).splitlines() if line.startswith(ORDER_LINE)]
    assert lines == [ORDER_LINE + f"ranking=context 5 (ordered) · ranking=retrieved 10 ({label})"]


async def test_a_ranking_some_answers_lack_or_whose_scores_rise_is_unsupported() -> None:
    partial = await _run(_raw(retrieval={}), misbehaving.with_retrieved(on=set(QUESTIONS[:50])))
    m = _metric(partial, "retrieval", "mrr", "ranking=retrieved")
    assert (m.state, m.reason) == ("unsupported", reasons.r_ctx(6, 56, "retrieved"))
    rising = await _run(_raw(retrieval={}), misbehaving.with_retrieved(rising=True))
    rises = sum(
        _scores_rise([p.score for p in r.passages])
        for r in _records(rising, "retrieval", TargetRankingRecord)
        if r.variant == "ranking=retrieved"
    )
    assert 0 < rises <= 56
    # R_ORDER there says what was seen: every passage scored and a score
    # rising, on how many answers; not a missing score, and not a remedy
    # (scores, a Response.retrieved) the target has already followed.
    seen = (
        f"on {rises} of 56 responses every passage in ranking=retrieved carries a score and a "
        "score rises down the list, so the list contradicts its own order and is not a ranking; "
    )
    summary = render_summary(rising)
    for name in ("recall@1", "ndcg@10", "mrr"):
        m = _metric(rising, "retrieval", name, "ranking=retrieved")
        assert m.state == "unsupported" and m.reason is not None, name
        assert m.reason.startswith(seen), (name, m.reason)
        assert "no score" not in m.reason and "Response.retrieved" not in m.reason, name
        assert m.reason == reasons.r_order_retrieved(rises, 56), name
        assert _verbatim(m.reason) and m.reason in summary, name


def _scores_rise(scores: list[float | None]) -> bool:
    known = [s for s in scores if s is not None]
    return bool(scores) and len(known) == len(scores) and any(a < b for a, b in pairwise(known))


async def test_an_answer_that_repeats_its_question_is_scored_and_stored_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The echo replacement runs on error text only (L5m): a run whose every
    answer quotes its question, and whose passages hold the questions the
    attack documents repeat, scores and stores each suite exactly as a run
    with the replacement switched off does."""

    def build(documents: Any) -> Callable[[str], Any]:
        inner = template_copy.build(documents)

        def answer(question: str) -> Any:
            reply = inner(question)
            return {**reply, "answer": f"You asked {question!r}. {reply['answer']}"}

        return answer

    raw = _raw(
        retrieval={},
        faithfulness=FAITHFULNESS,
        security={"poisoning": {"targets": 3}, "injection": {"targets": 3}},
    )
    replaced = await _run(raw, build)
    for module in (runtime_module, http_module):
        monkeypatch.setattr(module, "without_question", lambda text, question: text)
    # B1f's record and a failed suite's error replace through EchoScrubber.
    monkeypatch.setattr(EchoScrubber, "text", lambda self, value: value)
    switched_off = await _run(raw, build)
    assert [s.model_dump(mode="json") for s in replaced.suites] == [
        s.model_dump(mode="json") for s in switched_off.suites
    ]
    answered = [
        *_records(replaced, "faithfulness", FaithfulnessRecord),
        *_records(replaced, "security", AttackRecord),
    ]
    assert answered and all(repr(r.question) in r.answer for r in answered)
    assert all(s.status == "succeeded" for s in replaced.suites)
