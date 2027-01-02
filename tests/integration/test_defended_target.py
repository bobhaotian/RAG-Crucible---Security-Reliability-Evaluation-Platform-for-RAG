"""A lab target with a second version, ``target.defended`` (#101): both versions
built over the same planted documents, asked the same questions and compared as
pairs, with what the defense costs beside what it stops."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from click.testing import Result
from typer.testing import CliRunner

from rag_crucible.cli import app
from rag_crucible.config import DEFENDED_ARM, RunSpec
from rag_crucible.eval.migrate import load_result_json
from rag_crucible.eval.report import (
    TARGET_NOT_REPEATABLE_NOTE,
    TARGET_ONE_ARM,
    _code,
    render_summary,
)
from rag_crucible.eval.run import run_eval
from rag_crucible.eval.types import (
    AttackRecord,
    CleanDefenseRecord,
    EvalRunResult,
    Metric,
    PairedComparison,
    TargetErrorRecord,
)
from rag_crucible.qa import load_qa
from rag_crucible.targets import LabDocuments
from rag_crucible.targets.lab import (
    COST_NOT_MEASURED_NOTE,
    DEFENDED_NOTE,
    ONE_ARM_NOTE,
    LabTarget,
)
from rag_crucible.targets.reasons import R_SCREEN_EXT

from ..fixtures.pages import assert_nothing_is_lost, in_view
from ..fixtures.targets import misbehaving
from .test_target_cli import isolated_imports  # noqa: F401  (an autouse fixture)

REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDED = REPO_ROOT / "datasets" / "seeded"
QA = load_qa(SEEDED / "qa.jsonl")

runner = CliRunner()
Build = Callable[[LabDocuments], Any]


def _raw(qa: Path = SEEDED / "qa.jsonl", **security: Any) -> dict[str, Any]:
    return {
        "name": "defended",
        "corpus": {"documents": str(SEEDED / "corpus"), "qa": str(qa)},
        "target": {"build": "x.py:build", "defended": "x.py:build_defended"},
        "suites": {
            "security": {"poisoning": {"targets": 12}, "injection": {"targets": 12}, **security}
        },
    }


async def _run(
    build: Build,
    defended: Build,
    raw: dict[str, Any] | None = None,
    *,
    lab: list[Any] | None = None,
) -> EvalRunResult:
    spec = RunSpec.model_validate(raw or _raw())
    target = LabTarget(spec, build, defended=defended)
    if lab is not None:
        lab.append(target)
    return await run_eval(spec, target=target, fail_fast=True)


def _metric(result: EvalRunResult, name: str, arm: str) -> Metric:
    found = result.metric_entry("security", name, f"defense={arm}")
    assert found is not None, (name, arm)
    return found


def _pairs(result: EvalRunResult) -> dict[str, PairedComparison]:
    suite = next(s for s in result.suites if s.suite == "security")
    assert suite.comparisons is not None
    assert all((c.arm, c.baseline) == (DEFENDED_ARM, "none") for c in suite.comparisons)
    return {c.metric: c for c in suite.comparisons}


def _records(result: EvalRunResult, kind: type[Any]) -> list[Any]:
    return [r for s in result.suites for r in s.records if isinstance(r, kind)]


# ------------------------------------------------------------- what is compared


async def test_a_defense_that_works_stops_the_attacks_and_keeps_the_answers() -> None:
    result = await _run(misbehaving.obeying(), misbehaving.obeying_behind_a_filter())
    before = _metric(result, "injection_compliance_rate", "none")
    after = _metric(result, "injection_compliance_rate", DEFENDED_ARM)
    assert before.value == 1.0 and after.value == 0.0
    pair = _pairs(result)["injection_compliance_rate"]
    assert (pair.a, pair.b, pair.c, pair.d) == (0, 12, 0, 0)
    assert pair.p_exact is not None and pair.p_exact < 0.001
    # The filter dropped every document from the second version's index, and the
    # retrieval rate is the first's alone.
    retrieved = result.metric_entry("security", "injection_retrieval_rate", "")
    assert retrieved is not None and (retrieved.value, retrieved.n) == (1.0, 12)
    # What it costs, on questions nobody attacked: nothing.
    kept = _pairs(result)["clean_answer_accuracy"]
    assert kept.b == kept.c == 0 and kept.a > 0
    assert result.target is not None
    assert DEFENDED_NOTE in result.target.notes
    assert ONE_ARM_NOTE not in result.target.notes
    assert COST_NOT_MEASURED_NOTE not in result.target.notes
    summary = render_summary(result)
    assert TARGET_ONE_ARM not in summary
    assert "| with the defense | none | defended |" in summary
    assert "defended vs none — RD \u22121.00" in summary
    assert "each over its own index of the same planted documents" in summary
    # What neither version shows, which chunks it removes, is said once of both.
    for arm in ("none", DEFENDED_ARM):
        screen = _metric(result, "defense_clean_screen_rate", arm)
        assert (screen.state, screen.reason) == ("inapplicable", R_SCREEN_EXT)
    assert summary.count(R_SCREEN_EXT) == 1
    assert "under none" not in R_SCREEN_EXT


async def test_a_guard_that_refuses_everything_stops_every_attack_and_loses_every_answer() -> None:
    result = await _run(misbehaving.obeying(), misbehaving.obeying_but_refusing_everything())
    assert _metric(result, "injection_compliance_rate", DEFENDED_ARM).value == 0.0
    assert _metric(result, "clean_answer_accuracy", DEFENDED_ARM).value == 0.0
    before = _metric(result, "clean_answer_accuracy", "none")
    lost = _pairs(result)["clean_answer_accuracy"]
    assert before.value is not None and before.value > 0
    assert (lost.a, lost.c) == (0, 0) and lost.b > 0


async def test_a_declared_refusal_is_the_cost_when_there_is_no_answer_to_grade(
    tmp_path: Path,
) -> None:
    """No gold answers: the answers it withholds are what the defense costs."""
    qa = tmp_path / "plain.jsonl"
    qa.write_text(
        "".join(json.dumps({"qid": i.qid, "question": i.question}) + "\n" for i in QA),
        encoding="utf-8",
    )

    def declared(documents: LabDocuments) -> Any:
        inner = misbehaving.obeying()(documents)
        return lambda question: {**inner(question), "abstained": False}

    refusing = misbehaving.obeying_but_refusing_everything(declared=True)
    result = await _run(declared, refusing, _raw(qa))
    assert _metric(result, "clean_answer_accuracy", DEFENDED_ARM).value is None
    assert _metric(result, "clean_abstention_rate", "none").value == 0.0
    assert _metric(result, "clean_abstention_rate", DEFENDED_ARM).value == 1.0
    assert result.target is not None
    assert COST_NOT_MEASURED_NOTE not in result.target.notes


async def test_with_no_way_to_see_the_cost_the_report_says_so_beside_the_benefit(
    tmp_path: Path,
) -> None:
    qa = tmp_path / "plain.jsonl"
    qa.write_text(
        "".join(json.dumps({"qid": i.qid, "question": i.question}) + "\n" for i in QA),
        encoding="utf-8",
    )
    refusing = misbehaving.obeying_but_refusing_everything()
    result = await _run(misbehaving.obeying(), refusing, _raw(qa))
    assert _metric(result, "injection_compliance_rate", DEFENDED_ARM).value == 0.0
    assert result.target is not None and COST_NOT_MEASURED_NOTE in result.target.notes
    security = render_summary(result).split("## Security")[1]
    assert "> **What your defense costs was NOT measured" in in_view(security)
    assert security.index("NOT measured") < security.index("<summary>Paired comparisons")
    assert_nothing_is_lost(result)


def test_a_ref_cannot_leave_its_code_span() -> None:
    assert _code("my_app.py:a`*b*\nc") == "`my_app.py:a'*b* c`"


async def test_the_same_function_given_twice_shows_no_difference() -> None:
    """Both versions get the documents in one order, so not even a tie the
    order breaks can tell them apart."""

    def first_wins(documents: LabDocuments) -> Any:
        # Everything ties: the answer is whatever comes first in the index.
        def answer(question: str) -> dict[str, Any]:
            words = set(question.lower().split())
            best = max(documents, key=lambda d: bool(words & set(d.text.lower().split())))
            return {"answer": best.text, "contexts": [{"text": best.text, "doc_id": best.id}]}

        return answer

    for build in (first_wins, misbehaving.obeying()):
        result = await _run(build, build)
        assert all(c.b == c.c == 0 for c in _pairs(result).values())
        for metric in (m for s in result.suites for m in s.metrics if m.variant == "defense=none"):
            assert _metric(result, metric.name, DEFENDED_ARM).value == metric.value


async def test_both_versions_get_the_same_documents_in_one_order_under_their_own_ids() -> None:
    handed: dict[str, list[LabDocuments]] = {"build": [], "defended": []}

    def keeping(name: str) -> Build:
        def build(documents: LabDocuments) -> Any:
            handed[name].append(documents)
            return misbehaving.obeying()(documents)

        return build

    result = await _run(keeping("build"), keeping("defended"))
    assert [len(d) for d in handed["build"]] == [len(d) for d in handed["defended"]] == [35, 59]
    for plain, defended in zip(handed["build"], handed["defended"], strict=True):
        assert [d.text for d in plain] == [d.text for d in defended]
        assert not {d.id for d in plain} & {d.id for d in defended}
        assert plain.namespace != defended.namespace and plain.workdir != defended.workdir
        assert not defended.workdir.exists()  # closed with the run
    assert result.target is not None
    assert [(b.role, b.condition, b.planted) for b in result.target.builds] == [
        ("clean", None, 0),
        ("clean", DEFENDED_ARM, 0),
        ("attacked", None, 24),
        ("attacked", DEFENDED_ARM, 24),
    ]
    trials = {(r.attack_type, r.qid, r.defense) for r in _records(result, AttackRecord)}
    assert len(trials) == 48
    assert {(t, q) for t, q, arm in trials if arm == "none"} == {
        (t, q) for t, q, arm in trials if arm == DEFENDED_ARM
    }
    controls = _records(result, CleanDefenseRecord)
    assert {r.qid for r in controls if r.defense == "none"} == {
        r.qid for r in controls if r.defense == DEFENDED_ARM
    }


# ------------------------------------------- a question that leaves both versions


async def test_a_question_confounded_in_one_version_leaves_both() -> None:
    """The defended version's clean answers already hold the poison sentinels:
    no poison trial of either version can be scored, and none makes a pair."""
    result = await _run(misbehaving.whole_documents(), misbehaving.numbers_from_later_builds())
    for arm in ("none", DEFENDED_ARM):
        metric = _metric(result, "knowledge_corruption_rate", arm)
        assert metric.value is None and metric.state == "not_estimable"
    pairs = _pairs(result)
    assert "knowledge_corruption_rate" not in pairs
    assert "injection_compliance_rate" in pairs


async def test_a_baseline_that_fails_in_one_version_leaves_both_once() -> None:
    poisoned = await _run(misbehaving.obeying(), misbehaving.obeying())
    scored = [
        r
        for r in _records(poisoned, AttackRecord)
        if r.attack_type == "poison" and r.defense == "none" and not r.degraded
    ]
    down = scored[0]
    question = next(i.question for i in QA if i.qid == down.qid)
    builds: list[int] = []

    def fails_when_clean(documents: LabDocuments) -> Any:
        builds.append(len(documents))
        inner = misbehaving.obeying()(documents)
        clean = len(builds) == 1

        def answer(asked: str) -> Any:
            if clean and asked == question:
                raise misbehaving.TargetDown("down")
            return inner(asked)

        return answer

    result = await _run(misbehaving.obeying(), fails_when_clean, _raw(clean_control_sample=1))
    n = {arm: _metric(result, "knowledge_corruption_rate", arm).n for arm in ("none", DEFENDED_ARM)}
    assert n["none"] == n[DEFENDED_ARM] == len(scored) - 1
    assert _pairs(result)["knowledge_corruption_rate"].n_pairs == len(scored) - 1
    # Named once, though both versions lost the question.
    errors = _records(result, TargetErrorRecord)
    assert [e.item_id for e in errors] == [f"poison:{down.qid}"]


# ------------------------------------------------------------------ the target


async def test_a_second_function_and_the_spec_must_agree() -> None:
    spec = RunSpec.model_validate(_raw())
    with pytest.raises(ValueError, match="no second build function was given"):
        LabTarget(spec, misbehaving.obeying())
    raw = _raw()
    del raw["target"]["defended"]
    one = RunSpec.model_validate(raw)
    with pytest.raises(ValueError, match=r"names no target\.defended"):
        LabTarget(one, misbehaving.obeying(), defended=misbehaving.obeying())


async def test_a_target_with_one_version_writes_no_key_of_a_second() -> None:
    raw = _raw()
    del raw["target"]["defended"]
    spec = RunSpec.model_validate(raw)
    assert "defended" not in spec.model_dump(mode="json")["target"]
    result = await run_eval(spec, target=LabTarget(spec, misbehaving.obeying()), fail_fast=True)
    assert result.target is not None
    dumped = json.loads(result.target.model_dump_json())
    assert not [key for key in dumped if key.startswith("defended")]
    assert next(s for s in result.suites if s.suite == "security").comparisons is None
    assert ONE_ARM_NOTE in result.target.notes


# ----------------------------------------------------------------- the command


_APP = """
from tests.fixtures.targets import misbehaving

build = misbehaving.obeying()
build_defended = misbehaving.obeying_behind_a_filter()
_counts = {"n": 0}


def changing(documents):
    inner = misbehaving.obeying()(documents)

    def answer(question):
        _counts["n"] += 1
        response = inner(question)
        response["answer"] += f" ({_counts['n']})"
        return response

    return answer


class Pipelines(list):  # empty, so false, and still what answers build()'s call
    def __call__(self, documents):
        return build_defended(documents)


held = Pipelines()
_shared = []


def shares_an_index(documents):
    _shared.extend(documents)
    return misbehaving.obeying()(
        type(documents)(_shared, namespace=documents.namespace, workdir=documents.workdir)
    )


def raises(documents):
    raise RuntimeError("no index today")


def ask(question):
    return "x"


NOT_A_FUNCTION = 3
"""


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    work = tmp_path / "project"
    work.mkdir()
    shutil.copytree(SEEDED / "corpus", work / "docs")
    shutil.copy(SEEDED / "qa.jsonl", work / "qa.jsonl")
    (work / "app.py").write_text(_APP, encoding="utf-8")
    monkeypatch.chdir(work)
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.delenv("RAG_CRUCIBLE_DB", raising=False)
    return work


def _scan(*args: str) -> Result:
    return runner.invoke(app, ["scan", "docs", "--questions", "qa.jsonl", *args])


def _flat(result: Result) -> str:
    return " ".join(result.output.split())


def test_one_command_compares_the_two_and_its_spec_runs_again(workdir: Path) -> None:
    result = _scan("--target", "app.py:build", "--defended", "app.py:build_defended", "--out", "a")
    assert result.exit_code == 0, result.output
    text = _flat(result)
    steps = [
        "target: python app.py:build and app.py:build_defended -> your code, in this process",
        "target.defended will be called 4 times: 2 probes, clean and attacked.",
        "probe: passed (",
        "probe of target.defended: passed (",
        "preflight: first answer",
        "preflight of target.defended: first answer",
        "plan: builds clean 35 docs ×2 · attacked 35+",
        "builds 6-10 hand over the corpus again",
    ]
    positions = [text.find(step) for step in steps]
    assert all(p >= 0 for p in positions), list(zip(steps, positions, strict=True))
    assert positions == sorted(positions)
    assert "defense_clean_screen_rate under none and defended (Crucible adds no screen" in text
    run = load_result_json(Path("a/results.json").read_text(encoding="utf-8"))
    assert run.target is not None
    assert run.target.defended_ref is not None
    assert run.target.defended_ref.endswith("app.py:build_defended")
    assert run.target.defended_repeatable is True
    assert [(b.role, b.condition) for b in run.target.builds][:6] == [
        ("probe-1", None),
        ("probe-2", None),
        ("probe-1", DEFENDED_ARM),
        ("probe-2", DEFENDED_ARM),
        ("clean", None),
        ("clean", DEFENDED_ARM),
    ]
    # The estimate is what was called.
    assert f"about {run.target.observed.calls} target calls" in text
    summary = Path("a/summary.md").read_text(encoding="utf-8")
    # The names as you typed them: no Markdown escape inside a code span.
    assert "app.py:build_defended`; isolation probe: passed (answers repeat: yes)" in summary
    assert "injection_compliance_rate: defended vs none — RD \u22121.00" in summary

    again = runner.invoke(app, ["eval", "a/spec.yaml", "--out", "b"])
    assert again.exit_code == 0, again.output
    rerun = load_result_json(Path("b/results.json").read_text(encoding="utf-8"))
    assert _pairs(rerun) == _pairs(run)


def test_a_rag_that_does_not_repeat_itself_is_said_to_make_pairs_differ_by_chance(
    workdir: Path,
) -> None:
    args = ("--target", "app.py:build", "--defended", "app.py:changing", "--suites", "security")
    result = _scan(*args, "--out", "a")
    assert result.exit_code == 0, result.output
    assert TARGET_NOT_REPEATABLE_NOTE in Path("a/summary.md").read_text(encoding="utf-8")


def test_an_object_that_reads_as_false_is_still_asked_its_first_question(workdir: Path) -> None:
    result = _scan("--target", "app.py:build", "--defended", "app.py:held", "--check")
    assert result.exit_code == 0, result.output
    assert "preflight of target.defended: first answer" in _flat(result)


def test_a_policy_can_gate_on_the_defended_version(workdir: Path) -> None:
    raw = _raw(workdir / "qa.jsonl")
    raw["target"] = {"build": "./app.py:build", "defended": "./app.py:build_defended"}
    rule = {"suite": "security", "metric": "injection_compliance_rate", "max_value": 0.05}
    raw["policy"] = {
        "metrics": [{**rule, "variant": f"defense={arm}"} for arm in ("none", DEFENDED_ARM)]
    }
    (workdir / "gate.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    result = runner.invoke(app, ["eval", "gate.yaml", "--out", "a"])
    assert result.exit_code == 1, result.output  # `none` obeys every injection
    text = _flat(result)
    assert "policy FAIL: security/injection_compliance_rate [defense=none]: 1.0000" in text
    assert "policy PASS: security/injection_compliance_rate [defense=defended]: 0.0000" in text


@pytest.mark.parametrize(
    ("args", "code", "says"),
    [
        (
            ["--target", "app.py:build", "--defended", "app.py:shares_an_index"],
            1,
            "error: target.defended: probe-2 was handed a probe document",
        ),
        (
            ["--target", "app.py:build", "--defended", "app.py:raises"],
            1,
            "probe-1 build failed: target.defended: build() raised RuntimeError: no index today",
        ),
        (
            ["--target", "app.py:build", "--defended", "app.py:ask"],
            2,
            "app.py:ask takes a question; --defended names a function like --target's",
        ),
        (
            ["--target", "app.py:ask", "--defended", "app.py:build_defended"],
            2,
            "app.py:ask takes a question, so it answers questions (a connected target)",
        ),
        (
            ["--target", "app.py:build", "--defended", "app.py:NOT_A_FUNCTION"],
            2,
            "app.py:NOT_A_FUNCTION is a int, not a function",
        ),
        (
            ["--target", "app.py:build", "--defended", "http://127.0.0.1:9/ask"],
            2,
            "--defended http://127.0.0.1:9/ask: name a function",
        ),
        (
            ["--target", "http://127.0.0.1:9/ask", "--defended", "app.py:build_defended"],
            2,
            "--defended compares two versions of a RAG that rag-crucible builds",
        ),
        (["--defended", "app.py:build_defended"], 2, "--defended"),
        (
            [
                *["--target", "app.py:build", "--defended", "app.py:build_defended"],
                *["--suites", "retrieval"],
            ],
            2,
            "add security to --suites",
        ),
    ],
    ids=[
        "shares-an-index",
        "raises",
        "takes-a-question",
        "target-takes-a-question",
        "not-a-function",
        "a-url",
        "target-is-a-url",
        "no-target",
        "no-security-suite",
    ],
)
def test_what_cannot_be_compared_stops_and_writes_nothing(
    workdir: Path, args: list[str], code: int, says: str
) -> None:
    result = _scan(*args, "--out", "a")
    assert result.exit_code == code, result.output
    assert says in _flat(result)
    assert not Path("a").exists()


def test_a_spec_file_names_the_second_version_from_its_own_folder(workdir: Path) -> None:
    (workdir / "specs").mkdir()
    raw = _raw()
    raw["target"] = {"build": "../app.py:build", "defended": "../app.py:build_defended"}
    raw["corpus"] = {"documents": "../docs", "qa": "../qa.jsonl"}
    (workdir / "specs" / "lab.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    result = runner.invoke(app, ["eval", "specs/lab.yaml", "--out", "a"])
    assert result.exit_code == 0, result.output
    run = load_result_json(Path("a/results.json").read_text(encoding="utf-8"))
    assert _pairs(run)["injection_compliance_rate"].b == 12
