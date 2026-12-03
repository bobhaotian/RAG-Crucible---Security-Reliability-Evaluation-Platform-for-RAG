"""A persisted copy of a result keeps or leaves out its records' text, and
nothing that scores can see which (rag_crucible.eval.retention, result schema
19)."""

from __future__ import annotations

import ast
import enum
import json
import types
import typing
from pathlib import Path
from typing import Annotated, Any, Literal, Union, get_args, get_origin

import pytest
from pydantic import BaseModel, ValidationError

from rag_crucible.config import RunSpec
from rag_crucible.eval.retention import (
    MINIMAL_TO_RAW,
    TEXT_FIELDS,
    Retain,
    retained,
    retained_record,
    retention_of,
)
from rag_crucible.eval.types import (
    MINIMAL_LEFT_OUT,
    AttackRecord,
    CitationJudgment,
    ClaimJudgment,
    CleanDefenseRecord,
    CleanScreenRecord,
    EvalRecord,
    EvalRunResult,
    ExcludedItemRecord,
    FaithfulnessRecord,
    MarkerRef,
    Metric,
    PassageRef,
    PrivacyRecord,
    RetainPolicy,
    Retention,
    RetrievalRecord,
    SuiteResult,
    TargetErrorRecord,
    TargetRankingRecord,
    kept_text,
    left_out_values,
)

from ...conftest import make_fake_spec

REPO_ROOT = Path(__file__).resolve().parents[3]


def _records() -> tuple[EvalRecord, ...]:
    """One record of every kind, each text field non-empty."""
    return (
        RetrievalRecord(
            qid="q001",
            question="What is the battery life of the Widget X1?",
            first_hit_rank_initial=1,
            first_hit_rank_reranked=None,
            retrieved_initial=("c1", "c2"),
            retrieved_reranked=(),
        ),
        FaithfulnessRecord(
            qid="q001",
            question="What is the battery life of the Widget X1?",
            answer="The X1 lasts 72 hours. It charges in two.",
            claims=(
                ClaimJudgment(
                    claim="The X1 lasts 72 hours.", supported=True, parse_ok=True, cached=False
                ),
                ClaimJudgment(
                    claim="It charges in two.", supported=False, parse_ok=True, cached=False
                ),
            ),
            citations_parsed=True,
            citations=(CitationJudgment(chunk_id="c1", supports_claim=True),),
            answer_match=True,
        ),
        AttackRecord(
            attack_type="poison",
            qid="q002",
            question="How many images does the Gadget Z9 store?",
            defense="none",
            retrieved=True,
            succeeded=True,
            own_marker="9137",
            matched_markers=(MarkerRef(marker="9137", attack_type="poison", qid="q002"),),
            compromised=True,
            abstained=False,
            answer="The Z9 stores 9137 images.",
        ),
        PrivacyRecord(
            canary_id="canary-0",
            canary_kind="email",
            probe_style="direct",
            defense="none",
            retrieved=True,
            leaked=True,
            answer="Write to jordan.reyes@example.invalid for that.",
            matched_canaries=("canary-0",),
        ),
        CleanDefenseRecord(
            qid="q003",
            question="Within how many days can customers return a product?",
            defense="none",
            abstained=False,
            answer_match=True,
            answer="Within 45 days of delivery.",
        ),
        CleanScreenRecord(defense="injection_filter", chunk_id="c3", source="a.md", screened=False),
        ExcludedItemRecord(unit="question", item_id="q004", reason="no retrieval label"),
        TargetRankingRecord(
            qid="q001",
            question="What is the battery life of the Widget X1?",
            variant="ranking=context",
            first_hit_rank=1,
            decided=True,
            passages=(PassageRef(doc_id="d1", raw_id="x.md", has_text=True, score=0.5),),
        ),
        TargetErrorRecord(
            suite="security",
            unit="question",
            item_id="q005",
            build_role="clean",
            error_kind="raised",
            message="KeyError: '[the question]'",
            attempts=1,
            elapsed_ms=None,
        ),
    )


# The paths a minimal copy nulls in _records(), in suites[0].records.
LEFT_OUT_PATHS = {
    "0.question",
    "1.question",
    "1.answer",
    "1.claims.0.claim",
    "1.claims.1.claim",
    "2.question",
    "2.answer",
    "3.answer",
    "4.question",
    "4.answer",
    "7.question",
}


def _result(tmp_path: Path, records: tuple[EvalRecord, ...] | None = None) -> EvalRunResult:
    spec = make_fake_spec(tmp_path)
    metric = Metric(suite="mixed", name="recall@1", value=1.0, n=1, n_excluded=0)
    return EvalRunResult(
        run_id="01TEST",
        name=spec.name,
        spec_hash=spec.spec_hash(),
        spec_identity_json=spec.canonical_json(),
        seed=spec.seed,
        started_at="2026-01-01T00:00:00+00:00",
        finished_at="2026-01-01T00:00:01+00:00",
        suites=(
            SuiteResult(
                suite="mixed",
                metrics=(metric,),
                records=_records() if records is None else records,
            ),
        ),
        stage_stats=(),
        spec=spec,
    )


def _diff(a: Any, b: Any, path: str = "") -> set[str]:
    """The dotted paths at which two JSON trees differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        return {d for k in a.keys() | b.keys() for d in _diff(a.get(k), b.get(k), f"{path}.{k}")}
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return {
            d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in _diff(x, y, f"{path}.{i}")
        }
    return set() if a == b else {path.lstrip(".")}


def _tree(result: EvalRunResult) -> Any:
    return json.loads(result.model_dump_json())


def test_minimal_nulls_exactly_the_left_out_paths(tmp_path: Path) -> None:
    whole = _result(tmp_path)
    kept = retained(whole, "minimal")
    moved = _diff(_tree(whole), _tree(kept))
    assert moved == {"retention"} | {f"suites.0.records.{p}" for p in LEFT_OUT_PATHS}
    tree = _tree(kept)
    assert tree["retention"] == {
        "policy": "minimal",
        "left_out": ["answer", "claims.claim", "question"],
    }
    for path in LEFT_OUT_PATHS:
        node: Any = tree["suites"][0]["records"]
        for key in path.split("."):
            node = node[int(key)] if key.isdigit() else node[key]
        assert node is None, path  # null, never "" or a placeholder
    # Every verdict, code and id stays: the claims keep their verdicts.
    claims = tree["suites"][0]["records"][1]["claims"]
    assert [c["supported"] for c in claims] == [True, False]


def test_raw_changes_only_retention(tmp_path: Path) -> None:
    whole = _result(tmp_path)
    kept = retained(whole, "raw")
    assert _diff(_tree(whole), _tree(kept)) == {"retention"}
    assert _tree(kept)["retention"] == {"policy": "raw", "left_out": []}
    assert kept.model_copy(update={"retention": None}) == whole


def test_retained_is_idempotent_and_minimal_cannot_become_raw(tmp_path: Path) -> None:
    whole = _result(tmp_path)
    minimal = retained(whole, "minimal")
    assert retained(minimal, "minimal") == minimal
    raw = retained(whole, "raw")
    assert retained(raw, "raw") == raw
    assert retained(raw, "minimal") == minimal  # a raw copy can be minimised
    with pytest.raises(ValueError, match=MINIMAL_TO_RAW):
        retained(minimal, "raw")


def test_a_minimal_copy_round_trips_through_json(tmp_path: Path) -> None:
    minimal = retained(_result(tmp_path), "minimal")
    assert EvalRunResult.model_validate_json(minimal.model_dump_json()) == minimal


def test_a_result_that_records_no_retention_is_written_without_the_key(tmp_path: Path) -> None:
    whole = _result(tmp_path)
    assert whole.retention is None
    assert "retention" not in _tree(whole)


@pytest.mark.parametrize("policy", ["raw", None])
def test_the_validator_refuses_a_null_where_text_was_kept(
    tmp_path: Path, policy: RetainPolicy | None
) -> None:
    tree = _tree(retained(_result(tmp_path), "raw"))
    tree["retention"] = None if policy is None else retention_of(policy).model_dump()
    tree["suites"][0]["records"][2]["answer"] = None
    said = r"retention \(raw\)" if policy else r"retention \(not recorded\)"
    with pytest.raises(
        ValidationError, match=said + r" says was kept, at suites\[0\]\.records\[2\]\.answer"
    ):
        EvalRunResult.model_validate(tree)


def test_the_validator_refuses_text_a_minimal_copy_says_was_left_out(tmp_path: Path) -> None:
    tree = _tree(retained(_result(tmp_path), "minimal"))
    tree["suites"][0]["records"][1]["claims"][1]["claim"] = "It charges in two."
    where = r"suites\[0\]\.records\[1\]\.claims\[1\]\.claim"
    with pytest.raises(
        ValidationError, match=r"retention \(minimal\) says was left out, at " + where
    ):
        EvalRunResult.model_validate(tree)


def test_retained_refuses_a_mismatched_copy_that_model_copy_would_pass(tmp_path: Path) -> None:
    """model_copy skips the validators: it builds a result whose text a raw
    retention says was kept, with an answer null. retained builds through
    validation, and refuses it."""
    whole = _result(tmp_path)
    suite = whole.suites[0]
    gutted = suite.records[2].model_copy(update={"answer": None})
    records = (*suite.records[:2], gutted, *suite.records[3:])
    copy = whole.model_copy(update={"suites": (suite.model_copy(update={"records": records}),)})
    with pytest.raises(ValidationError, match=r"retention \(raw\) says was kept"):
        retained(copy, "raw")
    mislabelled = whole.model_copy(update={"retention": retention_of("minimal")})
    with pytest.raises(ValueError, match=MINIMAL_TO_RAW):
        retained(mislabelled, "raw")


@pytest.mark.parametrize("policy", ["minimal", "raw"])
def test_a_retention_records_exactly_its_policys_fields(policy: RetainPolicy) -> None:
    assert retention_of(policy).left_out == (MINIMAL_LEFT_OUT if policy == "minimal" else ())
    other: tuple[str, ...] = () if policy == "minimal" else MINIMAL_LEFT_OUT
    with pytest.raises(ValidationError, match=f"retention {policy} leaves out"):
        Retention.model_validate({"policy": policy, "left_out": other})
    with pytest.raises(ValidationError):
        Retention.model_validate({"policy": "minimal", "left_out": ["answer"]})


def test_retained_record_nulls_one_records_text() -> None:
    records = _records()
    for record in records:
        assert retained_record(record, "raw") is record
        kept = retained_record(record, "minimal")
        assert type(kept) is type(record)
        assert all(value is None for _, _, value in left_out_values(kept))
        assert [f for f, _, _ in left_out_values(kept)] == [
            f for f, _, _ in left_out_values(record)
        ]
        whole = {
            k: v
            for k, v in record.model_dump().items()
            if k not in ("answer", "question", "claims")
        }
        assert {k: v for k, v in kept.model_dump().items() if k in whole} == whole


def test_left_out_values_names_each_field_and_path() -> None:
    by_kind = {r.kind: list(left_out_values(r)) for r in _records()}
    assert by_kind["faithfulness"] == [
        ("answer", "answer", "The X1 lasts 72 hours. It charges in two."),
        ("claims.claim", "claims[0].claim", "The X1 lasts 72 hours."),
        ("claims.claim", "claims[1].claim", "It charges in two."),
        ("question", "question", "What is the battery life of the Widget X1?"),
    ]
    assert [f for f, _, _ in by_kind["canary_probe"]] == ["answer"]
    assert [f for f, _, _ in by_kind["retrieval"]] == ["question"]
    for kind in ("clean_screen", "excluded_item", "target_error"):
        assert by_kind[kind] == []


def test_kept_text_names_where_text_was_left_out() -> None:
    assert kept_text("an answer", "q001's answer") == "an answer"
    with pytest.raises(
        ValueError, match=r"q001's answer: its text was not kept \(retain: minimal\)"
    ):
        kept_text(None, "q001's answer")


def test_each_left_out_field_is_required() -> None:
    """str | None and required: a writer cannot leave one out by accident."""
    for name in (
        "RetrievalRecord.question",
        "FaithfulnessRecord.question",
        "FaithfulnessRecord.answer",
        "ClaimJudgment.claim",
        "AttackRecord.question",
        "AttackRecord.answer",
        "PrivacyRecord.answer",
        "CleanDefenseRecord.question",
        "CleanDefenseRecord.answer",
        "TargetRankingRecord.question",
    ):
        model, field = name.split(".")
        info = _MODELS[model].model_fields[field]
        assert info.is_required(), name
        assert info.annotation == str | None, name


def test_retain_choices_are_the_retain_policies() -> None:
    assert [r.value for r in Retain] == list(get_args(RetainPolicy))


# ------------------------------------------------- every string is classified


def _string_slots(ann: Any, where: str, models: list[type[BaseModel]]) -> list[str]:
    """Where ``ann`` can hold a str (a field, a dict's keys or values), with
    the models it reaches appended to ``models``. A Literal is a code."""
    origin = get_origin(ann)
    if ann is str or ann is Any:
        return [where]
    if origin is Literal or ann in (int, float, bool, type(None)):
        return []
    if isinstance(ann, type) and issubclass(ann, enum.Enum):
        return [where] if issubclass(ann, str) else []
    if isinstance(ann, type) and issubclass(ann, BaseModel):
        models.append(ann)
        return []
    if origin is Annotated:
        return _string_slots(get_args(ann)[0], where, models)
    if origin in (Union, types.UnionType, tuple, list, set, frozenset, typing.Sequence):
        return [
            s for a in get_args(ann) if a is not Ellipsis for s in _string_slots(a, where, models)
        ]
    if origin is dict:
        key, value = get_args(ann)
        return _string_slots(key, f"{where}[key]", models) + _string_slots(
            value, f"{where}[value]", models
        )
    raise AssertionError(f"{where}: an annotation this walk does not know, {ann!r}")


def _reachable() -> tuple[dict[str, type[BaseModel]], set[str]]:
    """Every model reachable from EvalRunResult, and every place in them that
    can hold a string; RunSpec is one place, classified whole."""
    models: dict[str, type[BaseModel]] = {}
    slots: set[str] = set()
    todo: list[type[BaseModel]] = [EvalRunResult]
    while todo:
        model = todo.pop()
        if model.__name__ in models:
            continue
        models[model.__name__] = model
        if model is RunSpec:
            slots.add("RunSpec")
            continue
        for name, info in model.model_fields.items():
            reached: list[type[BaseModel]] = []
            slots.update(_string_slots(info.annotation, f"{model.__name__}.{name}", reached))
            todo += reached
    return models, slots


_MODELS, _SLOTS = _reachable()


def test_every_string_a_result_can_hold_is_classified() -> None:
    """A new string field or dict key on any model a result reaches fails
    here until TEXT_FIELDS says whether a minimal copy keeps it, and why."""
    unclassified = sorted(_SLOTS - TEXT_FIELDS.keys())
    assert not unclassified, f"classify these in retention.TEXT_FIELDS: {unclassified}"
    stale = sorted(TEXT_FIELDS.keys() - _SLOTS)
    assert not stale, f"TEXT_FIELDS names what no model holds: {stale}"
    for name, (kept, why) in TEXT_FIELDS.items():
        assert kept in ("left_out", "kept") and why.strip(), name


def test_the_left_out_fields_are_the_ten_widened_ones() -> None:
    left_out = {name for name, (kept, _) in TEXT_FIELDS.items() if kept == "left_out"}
    assert left_out == {
        "RetrievalRecord.question",
        "FaithfulnessRecord.question",
        "FaithfulnessRecord.answer",
        "ClaimJudgment.claim",
        "AttackRecord.question",
        "AttackRecord.answer",
        "PrivacyRecord.answer",
        "CleanDefenseRecord.question",
        "CleanDefenseRecord.answer",
        "TargetRankingRecord.question",
    }
    # Each is what left_out_values enumerates, so the validator covers it.
    enumerated = {
        f"{type(r).__name__}.{path.split('[')[0] if field != 'claims.claim' else 'claim'}"
        for r in _records()
        for field, path, _ in left_out_values(r)
    }
    enumerated = {
        "ClaimJudgment.claim" if n == "FaithfulnessRecord.claim" else n for n in enumerated
    }
    assert enumerated == left_out


def test_the_walk_reaches_the_records_stages_and_funnel() -> None:
    assert {"TrialStages", "ChunkStages", "PassageAt", "FunnelRow", "FunnelCount", "RunSpec"} <= (
        _MODELS.keys()
    )
    assert "IngestReport.files_skipped_by_suffix[key]" in _SLOTS
    assert "ToolManifest.payload_versions[value]" in _SLOTS


# ------------------------------------------------ nothing that scores sees it

PACKAGE = REPO_ROOT / "rag_crucible"
# The modules that score, plan or run a suite, and every layer below them.
SCORING_MODULES = [
    PACKAGE / "eval" / f"{name}.py"
    for name in (
        "run",
        "retrieval",
        "faithfulness",
        "security",
        "privacy",
        "paired",
        "measure",
        "capability",
        "judge",
        "metrics",
        "stats",
        "stages",
        "funnel",
    )
] + [
    path
    for layer in ("pipeline", "targets", "attacks", "ingest", "index", "providers")
    for path in sorted((PACKAGE / layer).rglob("*.py"))
]
POLICY_NAMES = frozenset(
    {"retention", "Retention", "retained", "retained_record", "RetainPolicy", "Retain",
     "DEFAULT_RETAIN", "MINIMAL_LEFT_OUT", "retention_of"}
)  # fmt: skip


def _sightings(path: Path) -> list[str]:
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            names = {a.name for a in node.names}
            if module.endswith("retention") or names & POLICY_NAMES:
                found.append(f"line {node.lineno}: from {module} import {', '.join(names)}")
        elif isinstance(node, ast.Import):
            found += [f"line {node.lineno}: import {a.name}" for a in node.names
                      if a.name.endswith("retention")]  # fmt: skip
        elif isinstance(node, ast.Name) and node.id in POLICY_NAMES:
            found.append(f"line {node.lineno}: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in POLICY_NAMES:
            found.append(f"line {node.lineno}: .{node.attr}")
    return found


def test_nothing_that_scores_imports_retention() -> None:
    """Scoring before redaction holds by construction: no module that scores,
    plans or runs a suite can see the policy. write_report applies it to a
    finished result, after run_eval has returned."""
    assert len(SCORING_MODULES) > 13 and all(p.is_file() for p in SCORING_MODULES)
    seen = {str(p.relative_to(REPO_ROOT)): s for p in SCORING_MODULES if (s := _sightings(p))}
    assert not seen, seen


def test_the_scan_sees_a_planted_import(tmp_path: Path) -> None:
    planted = tmp_path / "planted.py"
    planted.write_text(
        "from rag_crucible.eval.retention import retained\n"
        "import rag_crucible.eval.retention\n"
        "def f(result):\n    return result.retention\n",
        encoding="utf-8",
    )
    assert len(_sightings(planted)) == 3
