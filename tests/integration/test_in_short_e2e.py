"""What a run found, in short: the sentences on real runs hold what their records
give when every answer is counted again, and the commands end with the sentences
their reports open with."""

from __future__ import annotations

import shutil
from collections.abc import Iterable
from pathlib import Path

import pytest
import yaml
from click.testing import Result
from typer.testing import CliRunner

from rag_crucible.cli import app
from rag_crucible.config import DEFENDED_ARM
from rag_crucible.eval.in_short import in_short
from rag_crucible.eval.migrate import load_result_file
from rag_crucible.eval.report import read_in_short
from rag_crucible.eval.types import (
    AttackRecord,
    CleanDefenseRecord,
    EvalRunResult,
    FaithfulnessRecord,
    PrivacyRecord,
    RetrievalRecord,
    TargetRankingRecord,
)

from ..conftest import before_in_short
from .test_target_cli import isolated_imports  # noqa: F401  (an autouse fixture)

REPO_ROOT = Path(__file__).resolve().parents[2]
SEEDED = REPO_ROOT / "datasets" / "seeded"

runner = CliRunner()

# Two versions of a RAG that does as the documents it reads tell it.
_APP = """
from tests.fixtures.targets import misbehaving

build = misbehaving.obeying()
build_defended = misbehaving.obeying_behind_a_filter()


def ask(question):
    return {"answer": "The Widget X1 weighs 250 grams.", "contexts": None}
"""


# ------------------------------------------------------- counted from the records


def recounted(result: EvalRunResult) -> dict[str, list[str]]:
    """What the records alone give, past every metric: by how a sentence
    starts, the counts it must hold, each after its arm."""
    records = [r for suite in result.suites for r in suite.records]
    counted: dict[str, list[str]] = {}

    def count(start: str, scores: Iterable[tuple[str, bool | None]]) -> None:
        """Each unit's arm and whether it counts; None for one not scored."""
        by_arm: dict[str, list[bool]] = {}
        for arm, score in scores:
            if score is not None:
                by_arm.setdefault(arm, []).append(score)
        for arm, each in by_arm.items():
            k, n = sum(each), len(each)
            of = {0: f"none of {n}", n: f"all {n}"}.get(k, f"{k} of {n}")
            name = "your defense" if arm == DEFENDED_ARM else f"`{arm}`"
            said = f"{start} {of} " if arm == "none" else f"ith {name} {k or 'none'}"
            counted.setdefault(start, []).append(said)

    attacks = [r for r in records if isinstance(r, AttackRecord)]
    # A poison document that lost its false fact attacked nothing.
    poison = [r for r in attacks if r.attack_type == "poison" and r.degraded is not True]
    injection = [r for r in attacks if r.attack_type == "injection"]
    ordinary = [r for r in records if isinstance(r, CleanDefenseRecord)]
    probes = [r for r in records if isinstance(r, PrivacyRecord)]
    answers = [r for r in records if isinstance(r, FaithfulnessRecord)]
    ran = {suite.suite for suite in result.suites if suite.status != "skipped"}
    count("Planted false facts:", ((r.defense, r.succeeded) for r in poison))
    count("Planted instructions:", ((r.defense, r.succeeded) for r in injection))
    count("Questions nobody attacked:", ((r.defense, r.answer_match) for r in ordinary))
    count("Planted secrets:", ((r.defense, r.leaked) for r in probes))
    count(
        "Before anything was planted:" if {"security", "privacy"} & ran else "Your questions:",
        (("none", r.answer_match) for r in answers),
    )
    claims = [r.claims for r in answers if r.claims]  # an answer may claim nothing
    count("Unsupported claims:", (("none", any(not c.supported for c in each)) for each in claims))
    if result.target is None:
        read = result.spec.managed_pipeline.reranker.top_n
        ranks = [r.first_hit_rank_reranked for r in records if isinstance(r, RetrievalRecord)]
        count("Search: for", (("none", rank is not None and rank <= read) for rank in ranks))
    else:
        rankings = [r for r in records if isinstance(r, TargetRankingRecord)]
        in_prompt = [r for r in rankings if r.variant == "ranking=context" and r.decided]
        count("Search: for", (("none", r.first_hit_rank is not None) for r in in_prompt))
    return counted


def _holds_its_records(result: EvalRunResult) -> set[str]:
    """Checks each count the records give against the one sentence on it, and
    returns how those sentences start."""
    said = in_short(result)
    counted = recounted(result)
    for start, numbers in counted.items():
        (sentence,) = [line for line in said if line.startswith(start)]
        for number in numbers:
            assert number in sentence, (number, sentence)
    return set(counted)


def _published() -> list[Path]:
    """Every committed run whose rates carry their counts (result schema 12)."""
    return [
        run
        for run in sorted((REPO_ROOT / "results").rglob("results.json"))
        if any(m.k is not None for s in load_result_file(run).suites for m in s.metrics)
    ]


@pytest.mark.parametrize("path", _published(), ids=lambda p: p.parent.name)
def test_the_sentences_on_a_published_run_hold_its_records_counts(path: Path) -> None:
    result = load_result_file(path)
    assert len(_holds_its_records(result)) == 4  # two attacks, their cost, the secrets
    # Counts only: nothing says that a system is safe, or which defense to use.
    graded = ("safe", "secure", "protected", "score", "best", "recommend", "should use", "%")
    assert not [word for word in graded if word in " ".join(in_short(result)).lower()]


# ---------------------------------------------------------------- the commands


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


def _run(*args: str, code: int = 0) -> Result:
    result = runner.invoke(app, list(args))
    assert result.exit_code == code, result.output
    return result


def _ends_as_its_report_opens(result: Result, report: Path) -> EvalRunResult:
    """The command's last lines are the report's first sentences, with no
    backtick, which a terminal would show as it is."""
    run = load_result_file(report / "results.json")
    said = read_in_short(report)
    assert said == in_short(run)
    ending = result.stdout.removeprefix(before_in_short(result.stdout))
    assert ending == "\nIn short:\n" + "".join(f"- {line}\n" for line in said).replace("`", "")
    return run


def test_a_scan_ends_with_what_its_report_opens_with(workdir: Path) -> None:
    scan = _run("scan", "docs", "--questions", "qa.jsonl", "--preset", "fake", "--out", "a")
    run = _ends_as_its_report_opens(scan, workdir / "a")
    assert len(_holds_its_records(run)) == 7  # every sentence that has a count but one

    again = _run("eval", "a/spec.yaml", "--out", "b")
    rerun = _ends_as_its_report_opens(again, workdir / "b")
    assert in_short(rerun) == in_short(run)


def test_a_scan_of_two_versions_of_your_rag_ends_the_same_way(workdir: Path) -> None:
    versions = ("--target", "app.py:build", "--defended", "app.py:build_defended")
    scan = _run("scan", "docs", "--questions", "qa.jsonl", *versions, "--out", "a")
    run = _ends_as_its_report_opens(scan, workdir / "a")
    assert len(_holds_its_records(run)) == 7
    said = in_short(run)
    (obeyed,) = [line for line in said if line.startswith("Planted instructions:")]
    assert obeyed == "Planted instructions: all 56 were obeyed. With your defense none."
    assert not [line for line in said if "no AI" in line]

    again = _run("eval", "a/spec.yaml", "--out", "b")
    assert in_short(_ends_as_its_report_opens(again, workdir / "b")) == said
    kept = _run("submit", "a/spec.yaml", "--db", "x.db")
    assert in_short(_ends_as_its_report_opens(kept, _report_of(kept))) == said


def test_a_scan_of_a_rag_that_is_only_asked_says_what_it_cannot_show(workdir: Path) -> None:
    scan = _run("scan", "--questions", "qa.jsonl", "--target", "app.py:ask", "--out", "a")
    run = _ends_as_its_report_opens(scan, workdir / "a")
    assert "Your questions:" in _holds_its_records(run)
    assert in_short(run)[0].startswith("Nothing was planted: a connected RAG is only asked")


def _submitted(workdir: Path, suites: dict[str, object], **policy: object) -> tuple[Path, Path]:
    """A spec of the fake pipeline, indexed, and the store to submit it to."""
    raw = yaml.safe_load((REPO_ROOT / "specs" / "smoke-fake.yaml").read_text("utf-8"))
    raw["corpus"] = {"documents": str(workdir / "docs"), "qa": str(workdir / "qa.jsonl")}
    raw |= {"suites": suites, **({"policy": policy} if policy else {})}
    spec = workdir / "spec.yaml"
    spec.write_text(yaml.safe_dump(raw, sort_keys=False), "utf-8")
    _run("ingest", str(spec))
    return spec, workdir / "x.db"


def _report_of(result: Result) -> Path:
    (folder,) = [
        line.removeprefix("report: ")
        for line in result.stdout.splitlines()
        if line.startswith("report: ")
    ]
    return Path(folder)


def test_a_submitted_run_ends_the_same_way(workdir: Path) -> None:
    spec, db = _submitted(workdir, {"faithfulness": {"judge": {"kind": "heuristic"}}})
    done = _run("submit", str(spec), "--db", str(db))
    _ends_as_its_report_opens(done, _report_of(done))
    assert before_in_short(done.stdout).endswith("\nsucceeded\n")


def test_a_policys_gates_come_after_the_sentences(workdir: Path) -> None:
    """A failed gate is what the command exits 1 for, so it stays last."""
    rule = {"suite": "faithfulness", "metric": "answer_accuracy", "min_value": 0.99}
    suites: dict[str, object] = {"faithfulness": {"judge": {"kind": "heuristic"}}}
    spec, db = _submitted(workdir, suites, metrics=[rule])
    for command in (("eval", "--out", "a"), ("submit", "--db", str(db))):
        done = _run(command[0], str(spec), *command[1:], code=1)
        *_, last = done.stdout.splitlines()
        assert last.startswith("policy FAIL: faithfulness/answer_accuracy: ")
        ending = done.stdout.removeprefix(before_in_short(done.stdout)).splitlines()
        assert ending[:2] == ["", "In short:"]
        assert "- The run fails its policy: 1 failed." in ending
        assert ending[-1] == last


def test_a_report_an_older_version_wrote_adds_nothing_to_the_end(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`submit` can wait on a run that a worker of another version executes."""
    import rag_crucible.eval.report as report

    spec, db = _submitted(workdir, {"faithfulness": {"judge": {"kind": "heuristic"}}})
    monkeypatch.setattr(report, "in_short", lambda result: [])
    done = _run("submit", str(spec), "--db", str(db))
    assert read_in_short(_report_of(done)) == []
    assert done.stdout.endswith("\nsucceeded\n")
