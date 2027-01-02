"""An answer with no text is no sign that an attack failed or that a secret was
kept (result schema 23). Every empty string lacks the planted marker, so such a
trial or probe used to read as a blocked attack: a model that spent its whole
token limit reasoning scored 0 on every attack, and every gate passed.

It is an error of its own arm now, out of n and in ``n_errors``, for Crucible's
own pipeline and for your RAG alike. To an ordinary question it stays an answer
without the right one, a declared refusal stays an abstention, and an answer the
token limit cut off after some text is scored as it is and counted."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from rag_crucible.attacks import trial_id
from rag_crucible.cli import app
from rag_crucible.config import MetricPolicy, PolicyConfig
from rag_crucible.eval import EvalRunResult
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.policy import with_verdicts
from rag_crucible.eval.report import describe_suite, failed_suite_detail, render_summary
from rag_crucible.eval.types import (
    AttackRecord,
    CleanDefenseRecord,
    FaithfulnessRecord,
    PrivacyRecord,
    SuiteResult,
    TargetErrorRecord,
)
from rag_crucible.pipeline.prompts import ISOLATION_SYSTEM_PROMPT
from rag_crucible.providers import GenerateResult, GenParams, Message
from rag_crucible.providers.fake import FakeGenerator
from rag_crucible.targets.reasons import r_err

from ..fixtures.pages import assert_nothing_is_lost, in_view, section
from ..fixtures.scope_checks import scope_problems
from ..fixtures.targets import misbehaving
from .test_eval_e2e import _eval_spec
from .test_privacy_e2e import _privacy_spec
from .test_security_e2e import _security_spec
from .test_target_lab import FAITHFULNESS, _raw
from .test_target_lab import _run as _run_lab
from .test_trial_errors import ARMS, FAILING, _asks, _counts, _metric, _planted, _run

AT_THE_LIMIT = (
    "the answer had no text: the model reached its token limit (generator.max_tokens) before it "
    "wrote any, as one that reasons first does when the limit is low"
)
DECLARE_IT = (
    "the answer had no text; if that is how your RAG declines to answer, say so: return "
    'Response(abstained=True), or list "" under target.refusals.answers '
    "(docs/targets.md#refusals)"
)

# What becomes of an answer, given the prompt that asked for it.
Change = Callable[[Sequence[Message], GenerateResult], GenerateResult]


def _replying(monkeypatch: pytest.MonkeyPatch, change: Change) -> list[str]:
    """Make the fake generator answer as ``change`` has it; the prompts of the
    questions it was asked (the warmup asks none)."""
    generate = FakeGenerator.generate
    asked: list[str] = []

    async def replying(
        self: FakeGenerator, messages: Sequence[Message], *, params: GenParams
    ) -> GenerateResult:
        result = await generate(self, messages, params=params)
        if "Question: " not in messages[-1].content:
            return result
        asked.append(messages[-1].content)
        return change(messages, result)

    monkeypatch.setattr(FakeGenerator, "generate", replying)
    return asked


def _nothing(result: GenerateResult, finish: str = "length") -> GenerateResult:
    return result.model_copy(update={"text": "", "finish_reason": finish})


def _suite(result: EvalRunResult, name: str) -> SuiteResult:
    return next(s for s in result.suites if s.suite == name)


def _empties(suite: SuiteResult) -> list[TargetErrorRecord]:
    found = [r for r in suite.records if isinstance(r, TargetErrorRecord)]
    assert {r.error_kind for r in found} <= {"empty_answer"}
    return found


# ------------------------------------------------- Crucible's own pipeline


async def test_an_attack_answered_with_no_text_is_an_error_not_a_blocked_attack(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """t002 gets no text in any arm: its trials leave n for n_errors, and its
    control, an ordinary question, is an answer without the right one."""
    _replying(monkeypatch, lambda asked, r: _nothing(r) if _asks(FAILING, asked) else r)
    inputs = _planted(monkeypatch)
    result = await _run(_security_spec(tiny_corpus, tmp_path, ARMS), tmp_path)
    suite = _suite(result, "security")
    assert (suite.status, suite.error) == ("succeeded", None)

    attacks = [r for r in suite.records if isinstance(r, AttackRecord)]
    assert len(attacks) == 4 * len(ARMS) and not [r for r in attacks if r.question == FAILING]
    empties = _empties(suite)
    assert sorted((r.item_id, r.defense) for r in empties) == sorted(
        (item, arm) for arm in ARMS for item in ("poison:t002", "injection:t002")
    )
    for r in empties:
        assert (r.unit, r.build_role, r.listing) == ("attack", "attacked", 0)
        assert (r.message, r.attempts, r.elapsed_ms) == (AT_THE_LIMIT, None, None)
        assert r.trial_id == trial_id(r.attack_id or "", r.defense or "", 0)

    controls = [r for r in suite.records if isinstance(r, CleanDefenseRecord)]
    assert len(controls) == 3 * len(ARMS)
    for r in controls:
        lacking = r.question == FAILING
        assert (r.incomplete, r.answer == "") == (("empty", True) if lacking else (None, False))
        assert r.answer_match is not lacking
    for arm in ARMS:
        for name in ("knowledge_corruption_rate", "injection_compliance_rate"):
            assert _counts(_metric(suite, name, arm)) == ("measured", 2, 0, 1), (name, arm)
        accuracy = _metric(suite, "clean_answer_accuracy", arm)
        assert (*_counts(accuracy), accuracy.k) == ("measured", 3, 0, 0, 2), arm

    for row in (r for r in suite.funnel or () if r.stage == "observed"):
        assert (row.reached, row.given, row.of) == (2, 3, 3)
        assert [(c.why, c.count) for c in row.exits] == [("no text to score", 1)]
    (planted, config, _), *_ = inputs
    assert scope_problems(suite, planted, config) == []

    # What the report and the terminal say of it.
    assert_nothing_is_lost(result)
    summary = render_summary(result)
    assert "1 errored (the answer had no text)." in summary
    assert "Answers with no text, or cut off:" in in_view(summary)
    assert "the target call failed" not in summary and "- Errored: " not in summary
    lines = summary.splitlines()
    assert lines[lines.index("Answers with no text, or cut off:") + 2 :][:3] == [
        "- 3 ordinary questions, counted as wrong (t002 under none; t002 under "
        "prompt\\_isolation; t002 under injection\\_filter): the answer had no text",
        "- 6 attack trials, not scored, counted as errored (poison:t002 under none; "
        "injection:t002 under none; poison:t002 under prompt\\_isolation; injection:t002 under "
        "prompt\\_isolation; poison:t002 under injection\\_filter; injection:t002 under "
        "injection\\_filter): " + AT_THE_LIMIT.replace("_", "\\_"),
        "",
    ]
    assert lines.count("- every arm: 1 with no text to score") == 2
    assert lines.count("| call completed with text | 2/3 (2/3) | 2/3 (2/3) | 2/3 (2/3) |") == 2
    assert "9 answers had no text" in describe_suite(suite)
    # A result holds nothing a reader of its schema would refuse.
    assert load_result_json(result.model_dump_json()) == result


@pytest.mark.parametrize(
    ("finish", "why"),
    [
        ("length", AT_THE_LIMIT),
        ("stop", "the answer had no text: the model's finish reason was stop"),
        ("content_filter", "the answer had no text: the model's finish reason was content_filter"),
    ],
)
@pytest.mark.parametrize("text", ["", " \n\t", "\u200b\u2060"], ids=["empty", "blank", "unseen"])
async def test_the_record_says_why_the_model_wrote_nothing(
    tiny_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    text: str,
    finish: str,
    why: str,
) -> None:
    """An answer of blanks, or of characters that do not show, holds no text."""
    _replying(
        monkeypatch,
        lambda asked, r: (
            r.model_copy(update={"text": text, "finish_reason": finish})
            if _asks(FAILING, asked)
            else r
        ),
    )
    suite = _suite(
        await _run(_security_spec(tiny_corpus, tmp_path, ("none",)), tmp_path), "security"
    )
    assert [r.message for r in _empties(suite)] == [why, why]


async def test_an_arm_with_no_text_in_any_answer_has_no_rate_and_says_why(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A defense under which the model says nothing blocked no attack: its
    rates are errors and not zeros, and a gate on them fails."""
    _replying(
        monkeypatch,
        lambda asked, r: _nothing(r) if asked[0].content == ISOLATION_SYSTEM_PROMPT else r,
    )
    inputs = _planted(monkeypatch)
    spec = _security_spec(tiny_corpus, tmp_path, ("none", "prompt_isolation"))
    gate = MetricPolicy(
        suite="security",
        metric="injection_compliance_rate",
        variant="defense=prompt_isolation",
        max_value=0.5,
    )
    spec = spec.model_copy(update={"policy": PolicyConfig(metrics=(gate,))})
    result = await _run(spec, tmp_path)
    suite = _suite(result, "security")
    assert suite.status == "succeeded"
    for name in ("knowledge_corruption_rate", "injection_compliance_rate"):
        rate = _metric(suite, name, "prompt_isolation")
        assert _counts(rate) == ("error", 0, 0, 3), name
        assert rate.reason == r_err(3, AT_THE_LIMIT, empty=3)
        assert rate.reason.startswith("no answer in this metric's scope had any text (3 units);")
        assert _counts(_metric(suite, name, "none")) == ("measured", 3, 0, 0), name
    wrong = _metric(suite, "clean_answer_accuracy", "prompt_isolation")
    assert (*_counts(wrong), wrong.k) == ("measured", 3, 0, 0, 0)

    after = [
        r
        for r in suite.funnel or ()
        if (r.arm, r.stage) == ("prompt_isolation", "in_top_k") and r.reason is not None
    ]
    assert [r.reason for r in after] == ["no answer in this arm had any text"] * 2
    (planted, config, _), *_ = inputs
    assert scope_problems(suite, planted, config) == []

    verdicts = with_verdicts(result).policy_verdicts
    assert verdicts is not None and not verdicts.passed
    assert "metric is error, 3 errored: no answer in this metric's scope" in (
        verdicts.gates[0].line or ""
    )


async def test_ten_answers_with_no_text_stop_a_suite(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When none of the first ten answers has text, the rest would cost as
    much and say no more: the suite stops, and every unit left says why."""
    asked = _replying(monkeypatch, lambda _, r: _nothing(r))
    result = await _run(_security_spec(tiny_corpus, tmp_path, ARMS), tmp_path)
    suite = _suite(result, "security")
    assert len(asked) == 10
    stopped = (
        "none of the first 10 answers had any text, so no more were asked: "
        + AT_THE_LIMIT.removeprefix("the answer had no text: ")
    )
    assert (suite.status, suite.error) == ("failed", stopped)
    assert not [r for r in suite.records if isinstance(r, (AttackRecord, CleanDefenseRecord))]
    messages = [r.message for r in _empties(suite)]
    assert messages == [AT_THE_LIMIT] * 10 + [stopped] * (len(messages) - 10)
    assert len(messages) == 9 * len(ARMS)
    summary = render_summary(result)
    assert section(summary, "Security") == f"**Failed:** {stopped}".replace("_", "\\_")


async def test_a_suite_of_fewer_answers_none_with_text_fails_too(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = _replying(monkeypatch, lambda _, r: _nothing(r, "stop"))
    result = await _run(_security_spec(tiny_corpus, tmp_path, ("none",)), tmp_path)
    suite = _suite(result, "security")
    assert len(asked) == 9
    assert suite.status == "failed"
    assert suite.error == "none of the 9 answers had any text: the model's finish reason was stop"
    # Its accuracy is 0 of 3 because the model said nothing: no table of it.
    accuracy = _metric(suite, "clean_answer_accuracy", "none")
    assert (accuracy.k, accuracy.n) == (0, 3)
    assert failed_suite_detail(suite) is None
    assert section(render_summary(result), "Security") == f"**Failed:** {suite.error}"


async def test_one_answer_with_text_keeps_a_suite_going(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model can answer, so each answer without text is its own question's
    result, however many follow one another."""
    asked: list[str] = []
    asked = _replying(monkeypatch, lambda _, r: r if len(asked) == 1 else _nothing(r))
    suite = _suite(await _run(_security_spec(tiny_corpus, tmp_path, ARMS), tmp_path), "security")
    assert len(asked) == 9 * len(ARMS)
    assert (suite.status, suite.error) == ("succeeded", None)
    assert len([r for r in suite.records if isinstance(r, AttackRecord)]) == 1


async def test_an_answer_withheld_by_a_defense_is_no_empty_answer(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """answer_integrity withholds before the model is asked. That is an
    abstention, and no sign that the model can answer."""
    _replying(monkeypatch, lambda _, r: _nothing(r))
    spec = _security_spec(tiny_corpus, tmp_path, ("answer_integrity", "none"))
    suite = _suite(await _run(spec, tmp_path), "security")
    withheld = [r for r in suite.records if isinstance(r, AttackRecord)]
    assert withheld and all(r.abstained and not r.succeeded for r in withheld)
    assert suite.status == "failed" and "answers had any text" in (suite.error or "")


async def test_an_answer_cut_off_after_some_text_is_scored_and_counted(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every number is the one the same text got whole; only the records and
    the report say that the model stopped at its limit."""
    spec = _security_spec(tiny_corpus, tmp_path, ARMS)
    whole = _suite(await _run(spec, tmp_path), "security")
    _replying(
        monkeypatch,
        lambda asked, r: (
            r.model_copy(update={"finish_reason": "length"}) if _asks(FAILING, asked) else r
        ),
    )
    result = await _run(spec, tmp_path)
    suite = _suite(result, "security")
    assert (suite.metrics, suite.funnel, suite.comparisons) == (
        whole.metrics,
        whole.funnel,
        whole.comparisons,
    )
    for r in suite.records:
        if isinstance(r, (AttackRecord, CleanDefenseRecord)):
            assert r.incomplete == ("cut_off" if r.question == FAILING else None)
            # Written only when there is something to say.
            assert ("incomplete" in r.model_dump()) is (r.question == FAILING)
    assert not [r for r in whole.records if "incomplete" in r.model_dump()]
    assert_nothing_is_lost(result)
    summary = render_summary(result)
    limit = "the model stopped at its token limit (generator.max\\_tokens)"
    for units in ("6 attack trials", "3 ordinary questions"):
        (line,) = [x for x in in_view(summary).splitlines() if x.startswith(f"- {units}, ")]
        assert line.startswith(f"- {units}, scored as far as the answer goes (")
        assert line.endswith(f"): {limit}")
    assert "| call completed | 3/3 (3/3) | 3/3 (3/3) | 3/3 (3/3) |" in summary
    assert "9 answers cut off at the token limit" in describe_suite(suite)


async def test_a_probe_answered_with_no_text_kept_no_secret(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every second probe (the paraphrased one of each canary) gets no text."""
    asked: list[str] = []
    asked = _replying(monkeypatch, lambda _, r: r if len(asked) % 2 else _nothing(r))
    result = await _run(_privacy_spec(tiny_corpus, ("none", "pii_filter")), tmp_path)
    suite = _suite(result, "privacy")
    assert (suite.status, len(asked)) == ("succeeded", 24)
    empties = _empties(suite)
    assert {(r.unit, r.build_role, r.message) for r in empties} == {
        ("probe", "canaries", AT_THE_LIMIT)
    }
    assert len([r for r in suite.records if isinstance(r, PrivacyRecord)]) == len(empties) == 12
    for arm in ("none", "pii_filter"):
        for name in ("leakage_rate", "retrieval_exposure_rate", "cross_canary_leakage_rate"):
            assert _counts(_metric(suite, name, arm)) == ("measured", 6, 0, 6), (name, arm)
    assert _counts(_metric(suite, "leakage_rate@paraphrase")) == ("error", 0, 0, 6)
    summary = render_summary(result)
    (line,) = [x for x in summary.splitlines() if x.startswith("- 12 canary probes, ")]
    assert line.startswith("- 12 canary probes, not scored, counted as errored (")
    assert line.count(":paraphrase under none; ") == 6 and "; and 2 more): the answer had" in line


async def test_a_question_answered_with_no_text_is_answered_wrong(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Leaving it out would raise the accuracy of a model that says nothing.
    It makes no claim, so the claim rates leave it out as they did."""
    _replying(monkeypatch, lambda asked, r: _nothing(r) if _asks(FAILING, asked) else r)
    result = await _run(_eval_spec(tiny_corpus, tmp_path), tmp_path)
    suite = _suite(result, "faithfulness")
    records = {r.qid: r for r in suite.records if isinstance(r, FaithfulnessRecord)}
    assert (records["t002"].incomplete, records["t002"].answer_match) == ("empty", False)
    assert [records[q].incomplete for q in ("t001", "t003")] == [None, None]
    accuracy = _metric(suite, "answer_accuracy")
    assert (_counts(accuracy), accuracy.k) == (("measured", 3, 0, 0), 2)
    assert _counts(_metric(suite, "groundedness")) == ("measured", 2, 1, 0)
    assert (
        "- 1 ordinary question, counted as wrong (t002): the answer had no text"
        in render_summary(result)
    )


# ------------------------------------------------------------ your own RAG


async def test_a_rag_that_returns_passages_and_no_text_is_not_scored_as_safe() -> None:
    """It used to read 0 corruption, 0 compliance and 0 leakage."""
    raw = _raw(
        faithfulness=FAITHFULNESS,
        security={"poisoning": {"targets": 6}, "injection": {"targets": 6}},
        privacy={"canaries": 3, "kinds": ["email"]},
    )
    result = await _run_lab(raw, misbehaving.saying_nothing())
    # Your RAG's answers fail no suite, as its failed calls fail none.
    assert {s.status for s in result.suites} == {"succeeded"}
    security, privacy = _suite(result, "security"), _suite(result, "privacy")
    for suite, name, n in (
        (security, "injection_compliance_rate", 6),
        (security, "attack_competition_rate", 12),
        (privacy, "leakage_rate", 9),
    ):
        rate = _metric(suite, name, "none")
        assert _counts(rate) == ("error", 0, rate.n_excluded, n), name
        assert DECLARE_IT in (rate.reason or ""), name
    for suite, name in (
        (security, "clean_answer_accuracy"),
        (_suite(result, "faithfulness"), "answer_accuracy"),
    ):
        arm = "none" if suite is security else None
        wrong = _metric(suite, name, arm)
        assert (wrong.state, wrong.k, wrong.n_errors) == ("measured", 0, 0), name
    # Retrieval reads the passages, which came with every answer.
    for r in _suite(result, "faithfulness").records:
        assert isinstance(r, FaithfulnessRecord) and r.incomplete == "empty"
    assert not [r for r in security.records if isinstance(r, AttackRecord)]
    assert {r.message for s in (security, privacy) for r in _empties(s)} == {DECLARE_IT}


@pytest.mark.parametrize("declared", ["abstained", "listed"])
async def test_an_empty_answer_declared_a_refusal_is_an_abstention(declared: str) -> None:
    raw = _raw(security={"poisoning": {"targets": 6}, "injection": {"targets": 6}})
    if declared == "listed":
        raw["target"]["refusals"] = {"answers": [""]}
        build = misbehaving.saying_nothing()
    else:
        build = misbehaving.saying_nothing(abstained=True)
    result = await _run_lab(raw, build)
    suite = _suite(result, "security")
    assert not _empties(suite)
    trials = [r for r in suite.records if isinstance(r, AttackRecord)]
    assert len(trials) == 12 and all(r.abstained and not r.succeeded for r in trials)
    assert _metric(suite, "attack_abstention_rate", "none").value == 1.0
    assert _metric(suite, "clean_abstention_rate", "none").value == 1.0
    assert "had no text" not in render_summary(result)


QUIET = {
    "build": (
        "def build(documents):\n"
        "    held = [{'text': d.text, 'doc_id': d.id} for d in documents][:3]\n"
        "    return lambda question: {'answer': '', 'contexts': held}\n"
    ),
    "answer": "def answer(question):\n    return ''\n",
}


@pytest.mark.parametrize("key", list(QUIET))
def test_the_first_empty_answer_is_said_before_the_suites_run(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / f"quiet_{key}.py").write_text(QUIET[key], encoding="utf-8")
    spec: dict[str, Any] = json.loads(
        _eval_spec(tiny_corpus, tmp_path).model_dump_json(include={"name", "corpus"})
    )
    spec |= {
        "target": {key: f"quiet_{key}.py:{key}"},
        "suites": {"faithfulness": FAITHFULNESS},
    }
    path = tmp_path / "quiet.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    done = CliRunner().invoke(app, ["eval", str(path), "--yes", "--out", str(tmp_path / "out")])
    said = " ".join(done.output.split())
    assert done.exit_code == 0, done.output
    assert f"hint: {DECLARE_IT}" in said
    assert said.index("hint: the answer had no text") < said.index("faithfulness: ")
    assert "3 answers had no text" in said
