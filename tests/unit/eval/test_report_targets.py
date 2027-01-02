"""How the report shows a lab target's run (RFC §7.4): what it was scored
over, the failed calls counted beside it, the range an errored rate could
take, its two rankings, and the target itself. A managed metric that records
no errors reads exactly as before; a managed security suite's failed calls
(B1f) read as a target's, each named with its arm."""

from __future__ import annotations

from pathlib import Path

from rag_crucible.eval.report import (
    TARGET_NONE_NOTE,
    _partial,
    _plain,
    _short_answers,
    _target_header,
    describe_suite,
    error_range,
    format_value,
    render_summary,
    scored_over,
    target_line,
)
from rag_crucible.eval.types import EvalRunResult, Metric, SuiteResult, TargetErrorRecord
from rag_crucible.targets.lab import (
    NEVER_RETRIEVED_NOTE,
    ONE_ARM_NOTE,
    ROUTINE_NOTES,
    TORCH_NOTE,
    UNCONFIRMED_NOTE,
)
from rag_crucible.targets.reasons import empty_answer, none_so_far
from rag_crucible.targets.record import TargetBuildRecord, TargetObserved, TargetRecord

from ...conftest import make_fake_spec
from ...fixtures.pages import assert_nothing_is_lost, folded, in_view, section


def _rate(suite: str, **fields: object) -> Metric:
    base: dict[str, object] = {
        "suite": suite,
        "name": "leakage_rate" if suite == "privacy" else "groundedness",
        "variant": "defense=none" if suite == "privacy" else "",
        "value": 0.5,
        "n": 4,
        "n_excluded": 0,
        "k": 2,
        "ci_low": 0.15,
        "ci_high": 0.85,
        "method": "wilson",
    }
    return Metric.model_validate(base | fields)


def test_a_managed_metric_reads_as_before() -> None:
    metric = _rate("privacy")
    assert metric.n_errors is None
    assert format_value(metric) == "0.5000 (2/4, 95% CI 0.15–0.85)"
    assert scored_over(metric) is None and error_range(metric) is None
    excluded = _rate("privacy", n_excluded=2)
    assert scored_over(excluded) == "scored over 4 of 6"


def test_a_security_or_privacy_rate_with_errors_shows_its_range_not_its_interval() -> None:
    """S = 2 of n = 4 with e = 2 errored: anywhere in [2/6, 4/6]."""
    metric = _rate("privacy", n_errors=2)
    assert error_range(metric) == "2 errored: anywhere in 0.33–0.67 had they gone either way"
    assert format_value(metric) == (
        "0.5000 (2/4, 2 errored: anywhere in 0.33–0.67 had they gone either way)"
    )
    suite = SuiteResult(suite="privacy", metrics=(metric,), records=())
    assert describe_suite(suite) == (
        "leakage_rate=0.500 (scored over 4 of 6; 2 errored: anywhere in 0.33–0.67 had they gone "
        "either way)"
    )
    assert error_range(_rate("privacy", n_errors=0)) is None  # counted, and none failed


def test_citation_precision_keeps_its_interval_and_counts_its_errors() -> None:
    metric = _rate("faithfulness", n_errors=2).model_copy(update={"name": "citation_precision"})
    assert error_range(metric) is None
    assert format_value(metric) == "0.5000 (2/4, 95% CI 0.15–0.85, 2 errored)"
    suite = SuiteResult(suite="faithfulness", metrics=(metric,), records=())
    assert describe_suite(suite) == (
        "citation_precision=0.500 (scored over 4 of 6; 95% CI 0.15–0.85)"
    )


def test_scored_over_part_of_the_set_says_how_many_errored_and_names_them() -> None:
    metric = _rate("faithfulness", n_errors=2)
    failed = TargetErrorRecord(
        suite="faithfulness",
        unit="question",
        item_id="q005",
        build_role="clean",
        error_kind="raised",
        message="TargetDown: down",
        attempts=1,
        elapsed_ms=1.0,
    )
    lines = _partial(SuiteResult(suite="faithfulness", metrics=(metric,), records=(failed,)))
    assert any("scored over 4 of 6; 0 excluded" in line and "2 errored" in line for line in lines)
    assert "- Errored: q005 (raised: TargetDown: down)" in lines


def _failed(item_id: str, defense: str | None, listing: int | None = 0) -> TargetErrorRecord:
    return TargetErrorRecord(
        suite="security",
        unit="attack" if ":" in item_id else "question",
        item_id=item_id,
        build_role="attacked" if ":" in item_id else "clean",
        error_kind="raised",
        message="ProviderTransientError: down",
        attempts=None,
        elapsed_ms=None,
        defense=defense,
        listing=None if defense is None else listing,
    )


def test_a_failed_call_is_named_with_its_arm_when_the_suite_ran_more_than_one() -> None:
    """A managed security suite records a failed call per arm (B1f): the same
    question fails under each, so each is named with the arm it was made
    under, and an arm listed twice with its listing, even when that arm is
    the suite's only one. A suite of one arm listed once (an external
    target's) and a call made under no arm read as before."""
    metric = _rate("privacy", n_errors=1)
    calls = (
        _failed("injection:q005", "none"),
        _failed("injection:q005", "injection_filter"),
        _failed("q005", "none", listing=1),
        _failed("poison:q007", None),
    )
    lines = _partial(SuiteResult(suite="security", metrics=(metric,), records=calls))
    assert (
        "- Errored: injection:q005 under none (raised: ProviderTransientError: down); "
        "injection:q005 under injection\\_filter (raised: ProviderTransientError: down); "
        "q005 under none, listing 1 (raised: ProviderTransientError: down); "
        "poison:q007 (raised: ProviderTransientError: down)"
    ) in lines
    one_arm = (_failed("injection:q005", "none"), _failed("q005", "none"))
    lines = _partial(SuiteResult(suite="security", metrics=(metric,), records=one_arm))
    assert (
        "- Errored: injection:q005 (raised: ProviderTransientError: down); "
        "q005 (raised: ProviderTransientError: down)"
    ) in lines
    # defenses: (none, none): one arm, listed twice.
    twice = (
        _failed("injection:q005", "none"),
        _failed("injection:q005", "none", listing=1),
        _failed("q005", "none"),
        _failed("q005", "none", listing=1),
    )
    lines = _partial(SuiteResult(suite="security", metrics=(metric,), records=twice))
    assert (
        "- Errored: injection:q005 under none (raised: ProviderTransientError: down); "
        "injection:q005 under none, listing 1 (raised: ProviderTransientError: down); "
        "q005 under none (raised: ProviderTransientError: down); "
        "q005 under none, listing 1 (raised: ProviderTransientError: down)"
    ) in lines


def test_answers_with_no_text_are_listed_apart_from_the_calls_that_failed() -> None:
    def empty(item_id: str, message: str) -> TargetErrorRecord:
        return _failed(item_id, "none").model_copy(
            update={"error_kind": "empty_answer", "message": message}
        )

    metric = _rate("privacy", n_errors=14)
    why = empty_answer(None, external=True)
    nothing = [empty(f"poison:q{n:03}", why) for n in range(12)]
    stopped = empty("poison:q013", none_so_far(10, "why"))
    down = _failed("poison:q014", "none")
    suite = SuiteResult(suite="security", metrics=(metric,), records=(*nothing, stopped, down))
    partial = _partial(suite)
    assert any(
        "14 errored (the target call failed, or the answer had no text)" in x for x in partial
    )
    assert "- Errored: poison:q014 (raised: ProviderTransientError: down)" in partial
    named = "; ".join(f"poison:q{n:03}" for n in range(10))
    assert _short_answers(suite) == [
        "Answers with no text, or cut off:",
        "",
        f"- 12 attack trials, not scored, counted as errored ({named}; and 2 more): {why}",
        "- 1 attack trial, not asked, counted as errored (poison:q013): none of the first 10 "
        "answers had any text, so no more were asked: why",
        "",
    ]
    assert _short_answers(suite.model_copy(update={"records": (down,)})) == []


def _target() -> TargetRecord:
    observed = TargetObserved(
        calls=170,
        memo_hits=40,
        refusals=0,
        errors=2,
        retried=0,
        abandoned=0,
        read_from={},
        responses_with_contexts=168,
        joined_contexts=0,
        passages=840,
        passages_with_text=840,
        passages_with_id=840,
        passages_with_score=840,
        passage_chars={},
        attributed_by_id=840,
        attributed_by_text=0,
        unattributed=0,
        foreign_passages=0,
        unresolved_ids=0,
        unresolved_examples=(),
        id_prefix=None,
        depth={},
        ordered={},
        scores_rise={},
        with_retrieved=0,
        with_abstained=0,
        split_fact_questions=None,
        answers_quoting_contexts=0,
        quoted_injection_trials=0,
        confounded_poison_trials=0,
    )
    return TargetRecord(
        kind="python",
        mode="lab",
        ref="crucible_target.py:build",
        code_sha256="1a2b3c4d5e6f" + "0" * 52,
        code_digest=None,
        code_files=(("crucible_target.py", "x"), ("prompts.py", "y")),
        commit="9f8e7d6c5b4a",
        dirty=True,
        remote_sdks=(),
        trace_exporters=(),
        stores_acknowledged=(),
        probe="not_run",
        repeatable=None,
        label_resolution="document",
        builds=(
            TargetBuildRecord(
                role="clean",
                condition=None,
                documents=35,
                planted=0,
                namespace="crucible-3f9a00000000",
                seconds=4.1,
            ),
        ),
        observed=observed,
        notes=(),
    )


def test_the_header_names_the_target_its_code_and_its_commit() -> None:
    assert _target_header(None) == []
    assert _target_header(_target()) == [
        "- target: python lab · `crucible_target.py:build` · code 1a2b3c4d5e6f (2 files) · "
        "commit 9f8e7d6 with uncommitted changes"
    ]


def test_the_command_line_ends_with_the_targets_calls() -> None:
    assert target_line(_target()) == (
        "target: 170 calls, 0 refused, 2 errors, 0 retried · builds 4.1 s · namespaces used: "
        "crucible-3f9a00000000"
    )


def test_a_note_on_your_rag_folds_only_if_it_is_a_routine_one(tmp_path: Path) -> None:
    """Any other may say that a number is worth less than it looks, so it is in
    view, and so is one that nobody has written yet."""
    unseen = "a note that nobody has written yet"
    assert {TORCH_NOTE, ONE_ARM_NOTE} <= set(ROUTINE_NOTES)
    assert NEVER_RETRIEVED_NOTE not in ROUTINE_NOTES
    attacked = TargetBuildRecord(
        role="attacked",
        condition=None,
        documents=40,
        planted=5,
        namespace="crucible-5b1c00000000",
        seconds=4.2,
        verified_by="probe",
    )
    target = _target().model_copy(
        update={
            "builds": (*_target().builds, attacked),
            "notes": (TORCH_NOTE, NEVER_RETRIEVED_NOTE, ONE_ARM_NOTE, unseen),
        }
    )
    spec = make_fake_spec(tmp_path)
    rate = Metric(suite="security", name="clean_answer_accuracy", variant="defense=none", value=0.5)
    result = EvalRunResult(
        name=spec.name,
        spec_hash=spec.spec_hash(),
        seed=spec.seed,
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:00:01+00:00",
        suites=(SuiteResult(suite="security", metrics=(rate,), records=()),),
        stage_stats=(),
        spec=spec,
        target=target,
    )
    assert_nothing_is_lost(result)
    page = render_summary(result)
    shown = section(in_view(page), "Target")
    fold = folded(page, "Its builds, and what its answers carried")
    for said in (NEVER_RETRIEVED_NOTE, unseen):
        assert f"- note: {_plain(said)}" in shown and _plain(said) not in fold
    for said in (TORCH_NOTE, ONE_ARM_NOTE):
        assert f"- note: {_plain(said)}" in fold and _plain(said) not in shown
    assert f"- attacked: {UNCONFIRMED_NOTE}" in shown
    assert "- calls: 170 " in shown and "errors: 2" in shown
    assert "| attacked | 40 | 5 |" in fold
    # That it ran one arm stands beside the rates, in other words.
    assert TARGET_NONE_NOTE in section(in_view(page), "Security")
