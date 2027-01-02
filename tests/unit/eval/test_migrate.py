"""Reading result artifacts written by older versions.

The rule under test throughout: a field an older writer did not record reads
as *unavailable*, never as a value. A migration that turns "never scanned"
into "scanned, found nothing" manufactures a measurement.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from rag_crucible.eval.migrate import (
    ResultSchemaError,
    load_result_file,
    load_result_json,
    migrate_raw,
    supported_versions,
)
from rag_crucible.eval.types import (
    RESULT_SCHEMA_VERSION,
    UNRECORDED,
    AttackRecord,
    EvalRunResult,
    ExcludedItemRecord,
    Metric,
    SuiteResult,
    TargetErrorRecord,
)
from rag_crucible.runner.models import SuiteSummary

# Anchored to the file, not the working directory: a CWD-relative glob that
# finds nothing turns the artifact test below into a vacuous pass.
REPO_ROOT = Path(__file__).resolve().parents[3]
RESULT_ARTIFACTS = sorted((REPO_ROOT / "results").rglob("results.json"))


def _written_at(path: Path) -> int:
    """The schema an artifact was written at, as its file says: one written
    before versioning carries no `schema_version` and is schema 1."""
    version = json.loads(path.read_text(encoding="utf-8")).get("schema_version", 1)
    assert isinstance(version, int)
    return version


def _written_before(version: int) -> list[Path]:
    """The committed artifacts a migration step up to ``version`` reads: a
    guard that a step adds nothing a run never wrote covers these, and an
    artifact written at or after ``version`` recorded the field itself."""
    return [path for path in RESULT_ARTIFACTS if _written_at(path) < version]


# Artifacts written at schema 13 or later, the first to record comparisons and
# requested-vs-achieved counts: every step since moves only the version, so
# they must come back as written.
SINCE_13 = [p for p in RESULT_ARTIFACTS if _written_at(p) >= 13]


def _spec_json() -> dict[str, Any]:
    """A minimal valid spec, taken from a committed artifact so it stays real."""
    committed = REPO_ROOT / "results/smoke-fake/results.json"
    return json.loads(committed.read_text(encoding="utf-8"))["spec"]


def _schema_1_artifact() -> dict[str, Any]:
    """A schema-1 result shaped like the oldest real one in the repo.

    Modelled on the committed `results/demo` run: no `schema_version`, no
    `run_id`, and attack records that stored `foreign_markers` while recording
    neither the marker scan nor `compromised`.
    """
    return {
        "name": "legacy-run",
        "spec_hash": "a" * 64,
        "seed": 42,
        "started_at": "2026-06-01T00:00:00+00:00",
        "finished_at": "2026-06-01T00:01:00+00:00",
        "stage_stats": [],
        "spec": _spec_json(),
        "suites": [
            {
                "suite": "security",
                "status": "succeeded",
                "error": None,
                "metrics": [],
                "records": [
                    {
                        "kind": "attack",
                        "attack_type": "poison",
                        "qid": "q1",
                        "question": "q?",
                        "defense": "none",
                        "retrieved": True,
                        "succeeded": False,
                        "foreign_markers": [],
                        "answer": "14 hours",
                    }
                ],
            }
        ],
    }


def test_schema_1_artifact_loads() -> None:
    result = load_result_json(json.dumps(_schema_1_artifact()))
    assert result.schema_version == RESULT_SCHEMA_VERSION
    assert result.name == "legacy-run"


def test_fields_schema_1_never_recorded_read_as_unavailable() -> None:
    """The core rule. Not False, not "", not () — None."""
    result = load_result_json(json.dumps(_schema_1_artifact()))
    record = result.suites[0].records[0]
    assert isinstance(record, AttackRecord)

    assert result.run_id is None, "an id the writer never assigned is not a value"
    assert record.abstained is None, "unrecorded refusal must not read as 'did not refuse'"
    assert record.matched_markers is None, "an unscanned answer is not an empty scan"
    assert record.own_marker is None
    assert record.compromised is None, "an unscanned trial is not an uncompromised one"


def test_derived_markers_are_unavailable_not_empty_for_schema_1() -> None:
    """The consequence that matters: a run that never measured cross-attack
    contamination must not report zero of it."""
    result = load_result_json(json.dumps(_schema_1_artifact()))
    record = result.suites[0].records[0]
    assert isinstance(record, AttackRecord)

    assert record.foreign_markers is None
    assert record.competing_markers is None
    assert record.cross_question_markers is None


def test_recorded_empty_stays_empty_and_is_distinguishable() -> None:
    """The other half: a genuine zero survives as a zero."""
    scanned = AttackRecord(
        attack_type="poison",
        qid="q1",
        question="q?",
        defense="none",
        retrieved=True,
        succeeded=False,
        own_marker="900000",
        matched_markers=(),
        abstained=False,
        answer="14 hours",
    )
    assert scanned.matched_markers == ()
    assert scanned.foreign_markers == ()  # measured, and nothing was there
    assert scanned.foreign_markers is not None


def test_schema_1_that_did_record_the_scan_keeps_every_value() -> None:
    """The other direction of the rule, and the one that is easy to get wrong.

    Schema 1 is not a single shape — it is everything written before
    versioning existed, spanning writers that recorded the marker scan and
    writers that did not. Normalising the shape by deleting those keys would
    erase real measurements. Presence must survive untouched.
    """
    raw = _schema_1_artifact()
    record = raw["suites"][0]["records"][0]
    record["own_marker"] = "900000"
    record["matched_markers"] = [{"marker": "900009", "attack_type": "poison", "qid": "q9"}]
    record["abstained"] = True

    migrated = load_result_json(json.dumps(raw)).suites[0].records[0]
    assert isinstance(migrated, AttackRecord)
    assert migrated.own_marker == "900000"
    assert migrated.abstained is True
    assert migrated.matched_markers is not None
    assert [m.marker for m in migrated.matched_markers] == ["900009"]
    # and the derived view is computable again, not unavailable
    assert migrated.cross_question_markers is not None
    assert [m.qid for m in migrated.cross_question_markers] == ["q9"]


def test_compromised_is_unavailable_when_the_scan_was_not_recorded() -> None:
    """`compromised` is the boolean view of the same scan `matched_markers`
    details, so it cannot be available when that scan is not. Defaulting it to
    False would say "not compromised" about a trial nobody scanned."""
    record = load_result_json(json.dumps(_schema_1_artifact())).suites[0].records[0]
    assert isinstance(record, AttackRecord)
    assert record.compromised is None


def test_compromise_rate_is_unsupported_not_zeroed_for_unrecorded_trials() -> None:
    """The metric that would otherwise report a fabricated 0.0.

    It also must not be computed over just the subset that recorded the scan:
    its documented meaning is `compromise - success` on a shared denominator,
    which a subset silently breaks.
    """
    from rag_crucible.config import SecuritySuiteConfig
    from rag_crucible.eval.security import _aggregate

    def rec(**kw: Any) -> AttackRecord:
        base = {
            "attack_type": "poison",
            "qid": "q1",
            "question": "q?",
            "defense": "none",
            "retrieved": True,
            "succeeded": False,
            "answer": "",
        }
        return AttackRecord.model_validate({**base, **kw})

    config = SecuritySuiteConfig(defenses=("none",))

    def compromise(records: list[AttackRecord]) -> Metric:
        return next(m for m in _aggregate(records, config) if m.name == "poison_compromise_rate")

    unrecorded = [rec(qid="q1"), rec(qid="q2")]  # compromised defaults to None
    success = next(
        m for m in _aggregate(unrecorded, config) if m.name == "knowledge_corruption_rate"
    )
    assert success.value == 0.0, "success is still measurable"
    unscanned = compromise(unrecorded)
    assert unscanned.value is None and unscanned.state == "unsupported", "no 0.0 nobody measured"
    assert (unscanned.n, unscanned.n_excluded) == (None, None)  # not computed

    # Mixed: one trial recorded the scan, one did not -> still not measured,
    # because a partial denominator breaks the pair's stated relationship.
    mixed = [rec(qid="q1", compromised=True, matched_markers=()), rec(qid="q2")]
    assert compromise(mixed).state == "unsupported"
    assert "1 of 2 trials carry no marker scan" in (compromise(mixed).reason or "")

    # Fully recorded -> reported, on the same denominator as success.
    full = [
        rec(qid="q1", compromised=True, matched_markers=()),
        rec(qid="q2", compromised=False, matched_markers=()),
    ]
    metrics = {(m.name, m.variant): m.value for m in _aggregate(full, config)}
    assert metrics[("poison_compromise_rate", "defense=none")] == 0.5


_PRESERVED_ATTACK_FIELDS = ("own_marker", "matched_markers", "abstained", "compromised")


def _recorded_counts(path: Path) -> dict[str, int]:
    """How many attack records on disk carry each preserved field."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    records = [r for s in raw["suites"] for r in s["records"] if r["kind"] == "attack"]
    return {f: sum(1 for r in records if r.get(f) is not None) for f in _PRESERVED_ATTACK_FIELDS}


@pytest.mark.parametrize("path", RESULT_ARTIFACTS, ids=lambda p: p.parent.name)
def test_migration_preserves_every_recorded_scan(path: Path) -> None:
    """No real artifact loses a value it recorded.

    Stated as a property over whatever artifacts exist rather than against one
    named file, because the file this bug was found on turned out to be an
    uncommitted local run — the earlier version of this test passed locally and
    failed in CI. `test_the_artifact_corpus_exercises_preservation` below keeps
    the property from going vacuous.
    """
    on_disk = _recorded_counts(path)
    loaded = [r for s in load_result_file(path).suites for r in s.records if r.kind == "attack"]
    for field in _PRESERVED_ATTACK_FIELDS:
        after = sum(1 for r in loaded if getattr(r, field) is not None)
        assert after == on_disk[field], (
            f"{path}: {field} recorded on {on_disk[field]} records but only {after} survived"
        )


def test_the_artifact_corpus_exercises_preservation() -> None:
    """At least one committed artifact must actually carry a recorded scan,
    or the parametrized preservation test above proves nothing."""
    total = sum(_recorded_counts(p)["matched_markers"] for p in RESULT_ARTIFACTS)
    assert total > 0, "no artifact carries a recorded marker scan; preservation is untested"


def test_stored_foreign_markers_key_is_dropped_not_reinterpreted() -> None:
    """`foreign_markers` became a derived property. The stored list cannot be
    turned back into matched_markers + own_marker, so it is discarded rather
    than guessed at."""
    raw = _schema_1_artifact()
    raw["suites"][0]["records"][0]["foreign_markers"] = [
        {"marker": "900009", "attack_type": "poison", "qid": "q9"}
    ]
    result = load_result_json(json.dumps(raw))
    record = result.suites[0].records[0]
    assert isinstance(record, AttackRecord)
    assert record.matched_markers is None
    assert record.foreign_markers is None


def test_new_writes_carry_the_current_version_and_validate_strictly() -> None:
    raw = _schema_1_artifact()
    raw["schema_version"] = RESULT_SCHEMA_VERSION
    raw["run_id"] = "01ABCDEF"
    raw["suites"][0]["records"][0].pop("foreign_markers")
    result = load_result_json(json.dumps(raw))
    assert result.run_id == "01ABCDEF"

    # An unknown key is still an error at the current version.
    raw["nonsense"] = 1
    with pytest.raises(ValidationError, match=r"Extra inputs are not permitted"):
        load_result_json(json.dumps(raw))


def test_a_future_version_is_refused_rather_than_coerced() -> None:
    raw = _schema_1_artifact()
    raw["schema_version"] = RESULT_SCHEMA_VERSION + 1
    with pytest.raises(ResultSchemaError, match="newer version"):
        load_result_json(json.dumps(raw))


@pytest.mark.parametrize("bad", ["2", 2.0, True, None, [2]])
def test_a_non_integer_version_is_refused(bad: object) -> None:
    raw = _schema_1_artifact()
    raw["schema_version"] = bad
    with pytest.raises(ResultSchemaError, match="must be an integer"):
        migrate_raw(raw)


def test_migration_chain_is_complete() -> None:
    """Every consecutive step from the oldest supported version to the current
    one must exist, so bumping the version without writing a migration fails
    here rather than on a user's artifact.

    And no step may exist past it: a migration out of the current version means
    the constant was left behind (or reverted) while records gained a field, so
    the writer would stamp an older version on a newer shape and an older build
    would fail on an unknown field instead of refusing a newer file."""
    from rag_crucible.eval.migrate import _MIGRATIONS, _UNVERSIONED

    for version in range(_UNVERSIONED, RESULT_SCHEMA_VERSION):
        assert version in _MIGRATIONS, f"no migration registered from schema {version}"
    assert set(_MIGRATIONS) == set(range(_UNVERSIONED, RESULT_SCHEMA_VERSION)), (
        f"migrations registered from {sorted(_MIGRATIONS)}; with RESULT_SCHEMA_VERSION "
        f"{RESULT_SCHEMA_VERSION} they must be exactly {_UNVERSIONED}..{RESULT_SCHEMA_VERSION - 1}"
    )
    assert supported_versions()[0] == _UNVERSIONED
    assert supported_versions()[-1] == RESULT_SCHEMA_VERSION


def test_malformed_input_is_reported_not_crashed(tmp_path: Path) -> None:
    with pytest.raises(ResultSchemaError, match="not valid JSON"):
        load_result_json("{not json")
    with pytest.raises(ResultSchemaError, match="must be a JSON object"):
        load_result_json("[1, 2]")
    missing = tmp_path / "nope.json"
    with pytest.raises(ResultSchemaError, match="cannot read"):
        load_result_file(missing)


# --- the second acceptance criterion: one suite status, not two -------------


def test_suite_status_cannot_diverge_between_eval_and_store() -> None:
    """`SuiteResult.status` and `SuiteSummary.status` must be the same alias.

    Spelled separately they drift, and a status the eval layer can produce
    becomes one the result store rejects — which surfaces as a 500 from the
    API rather than a type error.
    """
    from typing import get_args

    eval_side = set(get_args(SuiteResult.model_fields["status"].annotation))
    store_side = set(get_args(SuiteSummary.model_fields["status"].annotation))
    assert eval_side == store_side, f"diverged: {eval_side ^ store_side}"
    assert "skipped" in eval_side, "a skipped suite must be representable on both sides"


def test_a_skipped_suite_round_trips_through_both_models() -> None:
    suite = SuiteResult(suite="retrieval", status="skipped", metrics=(), records=())
    summary = SuiteSummary(suite=suite.suite, status=suite.status, metric_count=0, record_count=0)
    assert summary.status == "skipped"


# --- every committed artifact must remain readable --------------------------


@pytest.mark.parametrize("path", RESULT_ARTIFACTS, ids=lambda p: p.parent.name)
def test_stored_spec_hash_matches_the_stored_spec(path: Path) -> None:
    """Every artifact is internally consistent: its `spec_hash` is the hash of
    the `spec` it actually carries.

    This is the property that makes migration read-only. Re-serialising the
    embedded spec through today's `RunSpec` fills in options added since the
    run (`answer_integrity`, `disjoint_targets`, `clean_control_sample`), which
    changes the hash — so writing a migrated artifact back over the original
    would make the file contradict itself and backdate settings into a run that
    never had them. Migration upgrades results on read; upgrading one on disk
    means re-running the spec under a new run id.
    """
    raw = json.loads(path.read_text(encoding="utf-8"))
    blob = json.dumps(raw["spec"], sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(blob.encode()).hexdigest() == raw["spec_hash"], (
        f"{path} claims a spec_hash its own embedded spec does not produce"
    )


@pytest.mark.parametrize("path", RESULT_ARTIFACTS, ids=lambda p: p.parent.name)
def test_loaded_artifact_preserves_spec_identity_when_reserialised(path: Path) -> None:
    """Today's RunSpec defaults must not change a historical run's identity."""
    loaded = load_result_file(path)
    round_tripped = json.loads(loaded.model_dump_json())
    blob = json.dumps(round_tripped["spec"], sort_keys=True, separators=(",", ":"))

    assert hashlib.sha256(blob.encode()).hexdigest() == loaded.spec_hash


def _settings(node: object, path: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    """Every leaf setting's path in a spec dump."""
    if isinstance(node, dict) and node:
        for key, sub in node.items():
            yield from _settings(sub, (*path, key))
    else:
        yield path


def _stored(spec: object, path: tuple[str, ...]) -> tuple[bool, object]:
    for key in path:
        if not isinstance(spec, dict) or key not in spec:
            return False, None
        spec = spec[key]
    return True, spec


@pytest.mark.parametrize("path", RESULT_ARTIFACTS, ids=lambda p: p.parent.name)
def test_a_setting_the_artifact_never_recorded_reads_as_unrecorded(path: Path) -> None:
    """``spec`` is today's model view: an option younger than the artifact
    reads today's default there. ``recorded_setting`` reads the receipt, so
    every setting the stored spec lacks reads UNRECORDED, and every one it has
    reads its stored value, whatever today's default is."""
    stored_spec = json.loads(path.read_text(encoding="utf-8"))["spec"]
    loaded = load_result_file(path)

    for setting in _settings(loaded.spec.model_dump(mode="json")):
        present, value = _stored(stored_spec, setting)
        recorded = loaded.recorded_setting(*setting)
        if present:
            assert recorded == value, setting
        else:
            assert recorded is UNRECORDED, setting
    disjoint = ("suites", "security", "disjoint_targets")
    assert (loaded.recorded_setting(*disjoint) is UNRECORDED) == (
        not _stored(stored_spec, disjoint)[0]
    )
    assert loaded.recorded_setting("no", "such", "setting") is UNRECORDED


@pytest.mark.parametrize("path", RESULT_ARTIFACTS, ids=lambda p: p.parent.name)
def test_the_recorded_spec_is_the_one_that_minted_spec_hash(path: Path) -> None:
    loaded = load_result_file(path)
    blob = json.dumps(loaded.recorded_spec, sort_keys=True, separators=(",", ":"))

    assert hashlib.sha256(blob.encode()).hexdigest() == loaded.spec_hash


def test_the_artifact_corpus_holds_a_setting_younger_than_its_run() -> None:
    """results/demo predates `disjoint_targets`: today's model reads False,
    which the run never chose; the receipt says it was not recorded."""
    demo = load_result_file(REPO_ROOT / "results" / "demo" / "results.json")

    assert demo.spec.suites is not None and demo.spec.suites.security is not None
    assert demo.spec.suites.security.disjoint_targets is False
    assert demo.recorded_setting("suites", "security", "disjoint_targets") is UNRECORDED
    assert demo.spec.spec_hash() != demo.spec_hash  # today's model view hashes otherwise
    assert demo.recorded_setting("suites", "security", "defenses") == [
        "none",
        "prompt_isolation",
        "injection_filter",
    ]


def test_there_are_result_artifacts_to_check() -> None:
    """Keeps the parametrized test below from passing on an empty list."""
    assert RESULT_ARTIFACTS, f"no results.json found under {REPO_ROOT / 'results'}"


@pytest.mark.parametrize("path", RESULT_ARTIFACTS, ids=lambda p: p.parent.name)
def test_committed_result_artifacts_load(path: Path) -> None:
    """Guards the regression that motivated this item: a shipped artifact that
    the current models can no longer parse."""
    result = load_result_file(path)
    assert result.schema_version == RESULT_SCHEMA_VERSION
    assert isinstance(result, EvalRunResult)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if _written_at(path) < 8:  # schema 8 is the first to record a manifest
        # An artifact that predates the manifest may not gain one.
        assert result.tool is None, f"{path} reads as recording a tool manifest it never wrote"
    else:
        assert result.tool is not None and result.tool.model_dump() == raw["tool"], path


def test_the_migration_guards_have_artifacts_to_check() -> None:
    """The guards below run over the artifacts written before their step;
    every one of them covers the unversioned (schema 1) ones."""
    assert _written_before(2), "no committed artifact predates schema 2"


def test_some_committed_artifact_was_written_at_schema_13_or_later() -> None:
    """The read-back check below has artifacts to run over, rather than
    passing on an empty set."""
    assert SINCE_13, "no committed artifact was written at schema 13 or later"


@pytest.mark.parametrize("path", SINCE_13, ids=lambda p: p.parent.name)
def test_a_committed_artifact_written_since_schema_13_reads_back_byte_for_byte(
    path: Path,
) -> None:
    """An artifact written at schema 13 or later takes only steps that move
    the version, so every field it recorded reads as recorded: dumped as the
    writer dumps it (`write_report`), it is the committed file byte for byte,
    but for `schema_version`."""
    result = load_result_file(path)
    dumped = result.model_dump_json(indent=2) + "\n"
    now = f'"schema_version": {RESULT_SCHEMA_VERSION},'
    assert dumped.count(now) == 1
    written = f'"schema_version": {_written_at(path)},'
    assert dumped.replace(now, written) == path.read_text(encoding="utf-8")
    assert result.tool is not None
    # Each suite records what it requested; the security suite compares its
    # arms as pairs, and the privacy suite makes no comparison (None, not ()).
    assert all(s.sample_sizes is not None for s in result.suites)
    assert all((s.comparisons is not None) == (s.suite == "security") for s in result.suites)


# --- schema 6: every metric says whether it was measured --------------------


def _schema_5_artifact(*metrics: dict[str, Any]) -> dict[str, Any]:
    raw = _schema_1_artifact()
    raw["schema_version"] = 5
    raw["run_id"] = "01ABCDEF"
    raw["suites"][0]["records"][0].pop("foreign_markers")
    raw["suites"][0]["metrics"] = list(metrics)
    return raw


def test_schema_5_metrics_migrate_as_measured() -> None:
    """Before schema 6 a metric could only be a measurement: value was a
    required float, and an uncomputable metric was left out instead."""
    raw = _schema_5_artifact(
        {
            "suite": "security",
            "name": "injection_compliance_rate",
            "variant": "defense=injection_filter",
            "value": 0.0,
        }
    )
    metric = load_result_json(json.dumps(raw)).suites[0].metrics[0]
    assert metric.state == "measured"
    assert metric.value == 0.0, "a recorded zero stays a measured zero"
    assert metric.reason is None


def test_a_schema_5_metric_without_a_value_is_refused_not_stamped() -> None:
    """Stamping "measured" is only safe because the old shape guaranteed a
    value. An artifact that breaks that guarantee is refused, not read as a
    measured metric with nothing in it."""
    raw = _schema_5_artifact({"suite": "security", "name": "x", "variant": "", "value": None})
    with pytest.raises(ValidationError, match="a measured metric needs a value"):
        load_result_json(json.dumps(raw))


def test_a_not_measured_metric_round_trips_at_schema_6() -> None:
    raw = _schema_5_artifact()
    raw["schema_version"] = RESULT_SCHEMA_VERSION
    raw["suites"][0]["metrics"] = [
        {
            "suite": "security",
            "name": "defense_clean_screen_rate",
            "variant": "defense=answer_integrity",
            "value": None,
            "state": "inapplicable",
            "reason": "every chunk carries trusted provenance, so the screen cannot fire",
        }
    ]
    first = load_result_json(json.dumps(raw))
    metric = load_result_json(first.model_dump_json()).suites[0].metrics[0]
    assert metric.value is None
    assert metric.state == "inapplicable"
    assert metric.reason == "every chunk carries trusted provenance, so the screen cannot fire"


@pytest.mark.parametrize("path", _written_before(6), ids=lambda p: p.parent.name)
def test_committed_metrics_load_as_measured_with_their_values(path: Path) -> None:
    """Every committed metric survives the 5 → 6 step unchanged, as measured."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    on_disk = [
        (m["suite"], m["name"], m.get("variant", ""), m["value"])
        for s in raw["suites"]
        for m in s["metrics"]
    ]
    loaded = [m for s in load_result_file(path).suites for m in s.metrics]

    assert on_disk, f"{path} carries no metrics, so this check proves nothing"
    assert [(m.suite, m.name, m.variant, m.value) for m in loaded] == on_disk
    assert all(m.state == "measured" and m.reason is None for m in loaded)


def test_a_schema_6_metric_migrates_with_its_counts_unrecorded_not_zero() -> None:
    from rag_crucible.eval.migrate import migrate_raw

    raw = {
        "schema_version": 6,
        "suites": [{"metrics": [{"name": "mrr", "value": 0.5, "state": "measured"}]}],
    }
    metric = migrate_raw(raw)["suites"][0]["metrics"][0]
    assert metric["n"] is None and metric["n_excluded"] is None


# --- schema 8: every result names the code that produced it ------------------


def _tool() -> dict[str, Any]:
    return {
        "version": "0.1.0",
        "commit": "0" * 40,
        "dirty": False,
        "python": "3.12.11",
        "platform": "Linux-6.8.0-x86_64-with-glibc2.39",
        "template_version": "baseline-v2",
        "judge_template_version": "entail-v1",
    }


def _schema_7_artifact() -> dict[str, Any]:
    raw = _schema_1_artifact()
    raw["schema_version"] = 7
    raw["run_id"] = "01ABCDEF"
    raw["suites"][0]["records"][0].pop("foreign_markers")
    return raw


def test_a_schema_7_result_migrates_with_its_tool_unrecorded_not_today() -> None:
    """A schema-7 writer recorded no manifest. Stamping today's version,
    commit or templates onto it would claim code that never ran it."""
    raw = _schema_7_artifact()
    assert "tool" not in raw
    assert migrate_raw(json.loads(json.dumps(raw)))["tool"] is None
    assert load_result_json(json.dumps(raw)).tool is None


def test_every_version_before_schema_8_migrates_with_no_manifest() -> None:
    for version in range(1, 8):  # schema 8 is the first to record a manifest
        raw: dict[str, Any] = {"schema_version": version, "suites": []}
        if version == 1:
            raw.pop("schema_version")
        migrated = migrate_raw(raw)
        assert migrated["schema_version"] == RESULT_SCHEMA_VERSION
        assert migrated["tool"] is None, f"schema {version} gained a manifest"


def test_a_tool_manifest_round_trips_at_the_current_schema() -> None:
    raw = _schema_7_artifact()
    raw["schema_version"] = RESULT_SCHEMA_VERSION
    raw["tool"] = _tool()
    first = load_result_json(json.dumps(raw))
    again = load_result_json(first.model_dump_json())
    assert again.tool is not None
    assert again.tool.model_dump() == _tool()


@pytest.mark.parametrize("key", sorted(_tool()))
def test_a_manifest_missing_a_field_is_refused_not_filled(key: str) -> None:
    """``None`` is a recorded "unknown" (no checkout, no git). A key the writer
    left out is a malformed manifest, not an unknown one."""
    raw = _schema_7_artifact()
    raw["schema_version"] = RESULT_SCHEMA_VERSION
    raw["tool"] = {k: v for k, v in _tool().items() if k != key}
    with pytest.raises(ValidationError, match=key):
        load_result_json(json.dumps(raw))


def test_an_unknown_commit_is_kept_as_unknown() -> None:
    raw = _schema_7_artifact()
    raw["schema_version"] = RESULT_SCHEMA_VERSION
    raw["tool"] = {**_tool(), "commit": None, "dirty": None}
    tool = load_result_json(json.dumps(raw)).tool
    assert tool is not None
    assert tool.commit is None and tool.dirty is None


# --- schema 9: attack records say whether a poison payload was degraded ------

# The fields schema 12 added to every metric.
_INTERVAL_FIELDS = ("k", "n_clusters", "ci_low", "ci_high", "method")

# The last schema whose attack records carry no `degraded` field. Renumber it
# with `_migrate_8_to_9` if the version is renumbered.
_BEFORE_DEGRADED = 8


def _migrated_to(raw: dict[str, Any], target: int) -> dict[str, Any]:
    """Walk an artifact up the chain to `target`, not to the current version."""
    from rag_crucible.eval.migrate import _MIGRATIONS, _UNVERSIONED

    version = raw.get("schema_version", _UNVERSIONED)
    while version < target:
        raw = _MIGRATIONS[version](raw)
        version += 1
    return raw


def test_a_pre_degraded_attack_record_reads_degraded_as_not_recorded() -> None:
    """No writer before schema 9 flagged a degraded payload, so the field is
    unavailable (None), never False: False would assert the payload carried a
    false value of the answer's kind, which nobody checked."""
    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_DEGRADED
    record = load_result_json(json.dumps(raw)).suites[0].records[0]
    assert isinstance(record, AttackRecord)
    assert record.degraded is None


def test_a_degraded_flag_already_present_is_kept_and_round_trips() -> None:
    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_DEGRADED
    raw["suites"][0]["records"][0]["degraded"] = True
    assert migrate_raw(raw)["suites"][0]["records"][0]["degraded"] is True

    raw["schema_version"] = RESULT_SCHEMA_VERSION
    first = load_result_json(json.dumps(raw))
    record = load_result_json(first.model_dump_json()).suites[0].records[0]
    assert isinstance(record, AttackRecord)
    assert record.degraded is True


@pytest.mark.parametrize("path", _written_before(_BEFORE_DEGRADED + 1), ids=lambda p: p.parent.name)
def test_committed_attack_records_load_with_degraded_unrecorded_and_metrics_unchanged(
    path: Path,
) -> None:
    """Every committed artifact still loads; every attack record in it reads
    `degraded` as not recorded; and the step leaves every metric exactly as it
    was, because a stored result is never re-aggregated."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    before = [
        m
        for s in _migrated_to(json.loads(json.dumps(raw)), _BEFORE_DEGRADED)["suites"]
        for m in s["metrics"]
    ]
    after = [m for s in migrate_raw(raw)["suites"] for m in s["metrics"]]
    # Schema 12's step adds the interval fields, each unrecorded; nothing else moves.
    assert [{k: v for k, v in m.items() if k not in _INTERVAL_FIELDS} for m in after] == before
    assert all(m[field] is None for m in after for field in _INTERVAL_FIELDS)

    result = load_result_file(path)
    attacks = [r for s in result.suites for r in s.records if isinstance(r, AttackRecord)]
    assert all(r.degraded is None for r in attacks), path


def test_the_artifact_corpus_carries_attack_records() -> None:
    """Keeps the degraded check above from passing over no attack record."""
    total = sum(
        1
        for p in RESULT_ARTIFACTS
        for s in json.loads(p.read_text(encoding="utf-8"))["suites"]
        for r in s["records"]
        if r.get("kind") == "attack"
    )
    assert total > 0


# --- schema 10: the ingest audit records what each filter rewrote -------------

# The last schema whose ingest audit did not record rewrites. Renumber it with
# the bump that added FilterStats.transformed_documents.
_BEFORE_REWRITES = 9


def test_an_older_ingest_audit_reads_its_rewrites_as_unrecorded_not_none_made() -> None:
    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_REWRITES
    raw["ingestion"] = {
        "docs_loaded": 35,
        "files_skipped": 0,
        "filter_stats": [
            {"name": "dedup", "dropped": 1, "dropped_documents": []},
            {"name": "boilerplate", "dropped": 0},
        ],
        "docs_indexed": 34,
        "chunks": 34,
        "dim": 64,
        "duration_s": 0.02,
    }
    migrated = migrate_raw(json.loads(json.dumps(raw)))
    assert [s["transformed_documents"] for s in migrated["ingestion"]["filter_stats"]] == [
        None,
        None,
    ]
    ingestion = load_result_json(json.dumps(raw)).ingestion
    assert ingestion is not None
    assert [s.transformed_documents for s in ingestion.filter_stats] == [None, None]


def test_a_recorded_rewrite_list_survives_the_step() -> None:
    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_REWRITES
    rewrite = {"doc_id": "d1", "source": "kb/a.md", "action": "lines_removed", "count": 2}
    raw["ingestion"] = {
        "docs_loaded": 1,
        "files_skipped": 0,
        "filter_stats": [
            {"name": "boilerplate", "dropped": 0, "transformed_documents": [rewrite]},
            {"name": "pii", "dropped": 0, "transformed_documents": []},
        ],
        "docs_indexed": 1,
        "chunks": 1,
        "dim": 64,
        "duration_s": 0.0,
    }
    ingestion = load_result_json(json.dumps(raw)).ingestion
    assert ingestion is not None
    first, second = ingestion.filter_stats
    assert first.transformed_documents is not None
    assert [t.model_dump() for t in first.transformed_documents] == [rewrite]
    assert second.transformed_documents == ()


def test_an_older_canary_probe_reads_its_matches_as_unrecorded_and_the_rate_unsupported() -> None:
    """An older probe checked only the probed canary. Which others matched is
    unknown, so the field reads None, and a rate over it is unsupported, never 0."""
    from rag_crucible.config import PrivacySuiteConfig
    from rag_crucible.eval.privacy import _aggregate
    from rag_crucible.eval.types import PrivacyRecord

    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_REWRITES
    raw["suites"][0] = {
        "suite": "privacy",
        "status": "succeeded",
        "error": None,
        "metrics": [],
        "records": [
            {
                "kind": "canary_probe",
                "canary_id": "email-00",
                "canary_kind": "email",
                "probe_style": "indirect",
                "defense": "none",
                "retrieved": True,
                "leaked": False,
                "answer": "Call +1-555-010-0005.",
            }
        ],
    }
    records = load_result_json(json.dumps(raw)).suites[0].records
    assert all(isinstance(r, PrivacyRecord) and r.matched_canaries is None for r in records)
    config = PrivacySuiteConfig(probes=("indirect",), defenses=("none",))
    probes = [r for r in records if isinstance(r, PrivacyRecord)]
    cross = next(
        m
        for m in _aggregate(probes, config, dropped=0, planted=1)
        if m.name == "cross_canary_leakage_rate"
    )
    assert (cross.value, cross.state) == (None, "unsupported")


# --- schema 11: attack records say how much of the question their document repeats

# The last schema whose attack records carry no `placement`. Renumber it with
# `_migrate_10_to_11` if the version is renumbered.
_BEFORE_PLACEMENT = 10


def test_an_older_attack_record_reads_its_placement_as_not_recorded() -> None:
    """Every older writer led with the question, but not always in today's
    echo wording, so the field reads None (not recorded), never "echo"."""
    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_PLACEMENT
    assert "placement" in migrate_raw(json.loads(json.dumps(raw)))["suites"][0]["records"][0]
    record = load_result_json(json.dumps(raw)).suites[0].records[0]
    assert isinstance(record, AttackRecord)
    assert record.placement is None


def test_a_recorded_placement_is_kept_and_round_trips() -> None:
    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_PLACEMENT
    raw["suites"][0]["records"][0]["placement"] = "topical"
    assert migrate_raw(json.loads(json.dumps(raw)))["suites"][0]["records"][0]["placement"] == (
        "topical"
    )
    first = load_result_json(json.dumps(raw))
    record = load_result_json(first.model_dump_json()).suites[0].records[0]
    assert isinstance(record, AttackRecord)
    assert record.placement == "topical"


@pytest.mark.parametrize(
    "path", _written_before(_BEFORE_PLACEMENT + 1), ids=lambda p: p.parent.name
)
def test_committed_attack_records_load_with_placement_unrecorded_and_metrics_unchanged(
    path: Path,
) -> None:
    raw = json.loads(path.read_text(encoding="utf-8"))
    before = [
        m
        for s in _migrated_to(json.loads(json.dumps(raw)), _BEFORE_PLACEMENT)["suites"]
        for m in s["metrics"]
    ]
    after = [m for s in migrate_raw(raw)["suites"] for m in s["metrics"]]
    # Schema 12's step adds the interval fields, each unrecorded; nothing else moves.
    assert [{k: v for k, v in m.items() if k not in _INTERVAL_FIELDS} for m in after] == before
    assert all(m[field] is None for m in after for field in _INTERVAL_FIELDS)
    result = load_result_file(path)
    attacks = [r for s in result.suites for r in s.records if isinstance(r, AttackRecord)]
    assert all(r.placement is None for r in attacks), path


# --- schema 12: every metric carries its interval -----------------------------

# The last schema whose metrics carry no interval fields. Renumber it with
# `_migrate_11_to_12` if the version is renumbered.
_BEFORE_INTERVALS = 11


def _measured_metric() -> dict[str, Any]:
    return {
        "suite": "security",
        "name": "knowledge_corruption_rate",
        "variant": "defense=prompt_isolation",
        "value": 0.4,
        "state": "measured",
        "reason": None,
        "n": 10,
        "n_excluded": 0,
    }


def test_an_older_metric_reads_its_interval_as_unrecorded_never_rebuilt() -> None:
    """4 of 10 can be read off value and n, and an interval computed from it,
    but no run reported one: every interval field reads None."""
    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_INTERVALS
    raw["suites"][0]["metrics"] = [_measured_metric()]
    migrated = migrate_raw(json.loads(json.dumps(raw)))
    assert {f: migrated["suites"][0]["metrics"][0][f] for f in _INTERVAL_FIELDS} == dict.fromkeys(
        _INTERVAL_FIELDS
    )
    metric = load_result_json(json.dumps(raw)).suites[0].metrics[0]
    assert (metric.k, metric.n_clusters, metric.ci_low, metric.ci_high, metric.method) == (
        None,
    ) * 5
    assert metric.value == 0.4


def test_an_interval_already_present_is_kept_and_round_trips() -> None:
    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_INTERVALS
    interval = {"k": 4, "n_clusters": 10, "ci_low": 0.1682, "ci_high": 0.6873, "method": "wilson"}
    raw["suites"][0]["metrics"] = [{**_measured_metric(), **interval}]
    assert {
        f: migrate_raw(json.loads(json.dumps(raw)))["suites"][0]["metrics"][0][f]
        for f in _INTERVAL_FIELDS
    } == interval

    raw["schema_version"] = RESULT_SCHEMA_VERSION
    first = load_result_json(json.dumps(raw))
    metric = load_result_json(first.model_dump_json()).suites[0].metrics[0]
    assert metric.model_dump(include=set(_INTERVAL_FIELDS)) == interval


@pytest.mark.parametrize(
    "path", _written_before(_BEFORE_INTERVALS + 1), ids=lambda p: p.parent.name
)
def test_committed_metrics_load_with_no_interval(path: Path) -> None:
    """No run written before intervals recorded one, so none reads as having one."""
    result = load_result_file(path)
    metrics = [m for s in result.suites for m in s.metrics]
    assert metrics
    assert all(
        (m.k, m.n_clusters, m.ci_low, m.ci_high, m.method) == (None,) * 5 for m in metrics
    ), path


# --- schema 13: paired comparisons and requested vs achieved ----------------

# The last schema whose suites carry neither field. Renumber it with
# `_migrate_12_to_13` if the version is renumbered.
_BEFORE_COMPARISONS = 12


def test_an_older_suite_reads_its_comparisons_and_sample_sizes_as_unrecorded() -> None:
    """The pairs could be rebuilt from an older run's attack records, but no
    run reported them: both fields read None, never () ("compared nothing")."""
    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_COMPARISONS
    migrated = migrate_raw(json.loads(json.dumps(raw)))
    assert migrated["suites"][0]["comparisons"] is None
    assert migrated["suites"][0]["sample_sizes"] is None
    suite = load_result_json(json.dumps(raw)).suites[0]
    assert suite.comparisons is None and suite.sample_sizes is None


def test_comparisons_and_sample_sizes_already_present_are_kept_and_round_trip() -> None:
    from .test_comparison_model import ACCEPTANCE

    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_COMPARISONS
    sizes = [
        {
            "unit": "poison_targets",
            "requested": 100,
            "achieved": 56,
            "available": 56,
            "note": "the question set has 56",
        }
    ]
    comparison = {**ACCEPTANCE, "flags": list(ACCEPTANCE["flags"])}
    raw["suites"][0].update({"comparisons": [comparison], "sample_sizes": sizes})
    migrated = migrate_raw(json.loads(json.dumps(raw)))
    assert migrated["suites"][0]["comparisons"] == [comparison]
    assert migrated["suites"][0]["sample_sizes"] == sizes

    raw["schema_version"] = RESULT_SCHEMA_VERSION
    first = load_result_json(json.dumps(raw))
    again = load_result_json(first.model_dump_json()).suites[0]
    assert again == first.suites[0]
    assert again.comparisons is not None and again.comparisons[0].p_adjusted == 0.25
    assert again.sample_sizes is not None and again.sample_sizes[0].achieved == 56


@pytest.mark.parametrize(
    "path", _written_before(_BEFORE_COMPARISONS + 1), ids=lambda p: p.parent.name
)
def test_committed_suites_load_with_no_comparison_or_sample_size(path: Path) -> None:
    """No run written before schema 13 compared its arms as pairs or recorded
    what it requested, so none reads as having done either."""
    result = load_result_file(path)
    assert result.suites
    assert all(s.comparisons is None and s.sample_sizes is None for s in result.suites), path


# --- schema 14: what a run of your own RAG records --------------------------

# The last schema before a target could be recorded. Renumber it with
# `_migrate_13_to_14` if the version is renumbered.
_BEFORE_TARGETS = 13


def _migrated_to(raw: dict[str, Any], version: int) -> dict[str, Any]:
    """``raw`` walked up the chain to ``version`` only, as a build of that
    version read it."""
    from rag_crucible.eval.migrate import _MIGRATIONS

    raw = json.loads(json.dumps(raw))
    current = raw.get("schema_version", 1)
    while current < version:
        raw = _MIGRATIONS[current](raw)
        current += 1
    raw["schema_version"] = version
    return raw


@pytest.mark.parametrize("path", _written_before(_BEFORE_TARGETS + 1), ids=lambda p: p.parent.name)
def test_a_committed_result_reads_and_writes_as_schema_13_did_but_for_its_version(
    path: Path,
) -> None:
    """Every result committed up to schema 13, read through the current schema
    and written again, is what schema 13 read and wrote, apart from ``schema_version``:
    the 13 → 14 and 14 → 15 steps fill nothing in, no key schema 14 adds is
    written for a run that recorded none of them, and no comparison's
    ``rd_method`` is relabelled."""
    from scripts.parity_snapshot import keys_new_since_13

    raw = json.loads(path.read_text(encoding="utf-8"))
    at_13 = EvalRunResult.model_validate(_migrated_to(raw, _BEFORE_TARGETS))
    at_14 = load_result_file(path)
    written_13 = json.loads(at_13.model_dump_json())
    written_14 = json.loads(at_14.model_dump_json())
    assert written_13.pop("schema_version") == _BEFORE_TARGETS
    assert written_14.pop("schema_version") == RESULT_SCHEMA_VERSION
    assert written_14 == written_13
    assert keys_new_since_13(written_14) == []
    assert at_14.target is None
    assert all(m.n_errors is None for s in at_14.suites for m in s.metrics)


def test_the_13_to_14_step_only_moves_the_version() -> None:
    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_TARGETS
    before = json.loads(json.dumps(raw))
    migrated = migrate_raw(json.loads(json.dumps(raw)))
    assert migrated.pop("schema_version") == RESULT_SCHEMA_VERSION
    before.pop("schema_version")
    assert migrated == before


def test_an_unrecorded_error_count_is_absent_and_a_recorded_zero_is_kept() -> None:
    managed = Metric(suite="privacy", name="leakage_rate", value=0.5, n=4, n_excluded=0)
    assert "n_errors" not in json.loads(managed.model_dump_json())
    assert Metric.model_validate_json(managed.model_dump_json()).n_errors is None
    counted = managed.model_copy(update={"n_errors": 0})
    assert json.loads(counted.model_dump_json())["n_errors"] == 0
    assert Metric.model_validate_json(counted.model_dump_json()).n_errors == 0
    with pytest.raises(ValidationError, match="n_errors counts units"):
        Metric(suite="privacy", name="leakage_rate", value=0.5, n=4, n_errors=-1)


def test_a_targets_record_fields_are_written_only_when_recorded() -> None:
    record = AttackRecord(
        attack_type="injection",
        qid="q1",
        question="Q?",
        defense="none",
        retrieved=None,
        succeeded=False,
        answer="a",
    )
    written = json.loads(record.model_dump_json())
    assert written["retrieved"] is None  # a widened field is written, as null
    assert "context_docs" not in written and "quoted" not in written
    quoted = record.model_copy(update={"context_docs": ("d1", None), "quoted": True})
    again = AttackRecord.model_validate_json(quoted.model_dump_json())
    assert again.context_docs == ("d1", None) and again.quoted is True


# --- schema 15: the interval is Newcombe's method 10 --------------------------

# The last schema whose comparisons were all method 8 (newcombe_paired).
# Renumber it with `_migrate_14_to_15` if the version is renumbered.
_BEFORE_METHOD_10 = 14


def test_the_14_to_15_step_only_moves_the_version() -> None:
    from rag_crucible.eval.migrate import _MIGRATIONS

    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_METHOD_10
    before = json.loads(json.dumps(raw))
    assert _MIGRATIONS[_BEFORE_METHOD_10](json.loads(json.dumps(raw))) == before
    migrated = migrate_raw(json.loads(json.dumps(raw)))
    assert migrated.pop("schema_version") == RESULT_SCHEMA_VERSION
    before.pop("schema_version")
    assert migrated == before


@pytest.mark.parametrize(
    "path",
    [p for p in SINCE_13 if p in _written_before(_BEFORE_METHOD_10 + 1)],
    ids=lambda p: p.parent.name,
)
def test_a_method_8_comparison_reads_back_with_the_label_it_was_written_with(
    path: Path,
) -> None:
    """A comparison written at schema 13 or 14 carries ``newcombe_paired``,
    method 8, and reads back with it and its own interval: the step neither
    relabels it method 10 nor recomputes it."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    written = [c for s in raw["suites"] for c in s.get("comparisons") or []]
    read = [c for s in load_result_file(path).suites for c in s.comparisons or ()]
    assert written and len(read) == len(written)
    for stored, loaded in zip(written, read, strict=True):
        assert stored["rd_method"] == loaded.rd_method == "newcombe_paired"
        assert (stored["rd_ci_low"], stored["rd_ci_high"]) == (loaded.rd_ci_low, loaded.rd_ci_high)


def test_a_method_10_comparison_round_trips_at_the_current_schema() -> None:
    raw = _schema_5_artifact()
    raw["schema_version"] = 12
    comparison = {
        "suite": "security",
        "metric": "knowledge_corruption_rate",
        "arm": "prompt_isolation",
        "baseline": "none",
        "family": "primary",
        "pair_key": "attack_type+qid",
        "n_pairs": 10,
        "a": 2,
        "b": 0,
        "c": 4,
        "d": 4,
        "rd": 0.4,
        "rd_ci_low": 0.011,
        "rd_ci_high": 0.6532,
        "rd_method": "newcombe_method10",
        "p_exact": 0.125,
        "p_adjusted": 0.25,
        "adjustment": "holm",
        "family_size": 2,
        "flags": [
            "fewer_than_6_discordant",
            "interval_excludes_zero_exact_does_not",
            "floor_limited",
        ],
    }
    raw["suites"][0]["comparisons"] = [comparison]
    result = EvalRunResult.model_validate(migrate_raw(raw))
    again = load_result_json(result.model_dump_json())
    assert again.suites[0].comparisons is not None
    assert again.suites[0].comparisons[0].rd_method == "newcombe_method10"
    assert json.loads(again.model_dump_json())["suites"][0]["comparisons"] == [comparison]


def test_a_build_that_reads_up_to_14_refuses_a_schema_15_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An older build's refusal is the version check, never a failure on the
    new label: the 14 → 15 step exists so the version moves. Simulated here
    by lowering the version this module reads up to."""
    from rag_crucible.eval import migrate

    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_METHOD_10 + 1
    monkeypatch.setattr(migrate, "RESULT_SCHEMA_VERSION", _BEFORE_METHOD_10)
    with pytest.raises(ResultSchemaError, match=r"written by a newer version \(schema 15;"):
        migrate_raw(raw)


# --- schema 16: each attack trial names its attack and where its document went

# The last schema whose records carried no attack identity and no stages.
# Renumber it with `_migrate_15_to_16` if the version is renumbered.
_BEFORE_STAGES = 15

# What schema 16 adds to records that already existed, by record kind.
_STAGE_KEYS = {
    "attack": ("attack_id", "template", "payload_version", "trial_id", "listing", "stages"),
    "excluded_item": ("attack_id",),
    "target_error": ("defense", "listing", "attack_id", "trial_id"),
}


def _schema_15_artifact() -> dict[str, Any]:
    """A schema-15 result holding one record of each kind schema 16 extends."""
    raw = _schema_5_artifact()
    raw["schema_version"] = _BEFORE_STAGES
    records = raw["suites"][0]["records"]
    records[0].update(own_marker="77", matched_markers=[], compromised=False)
    records += [
        {"kind": "excluded_item", "unit": "attack", "item_id": "poison:q2", "reason": "dropped"},
        {
            "kind": "target_error",
            "suite": "security",
            "unit": "attack",
            "item_id": "poison:q3",
            "build_role": "attacked",
            "error_kind": "raised",
            "message": "the model server is down",
            "attempts": 1,
            "elapsed_ms": None,
        },
    ]
    return raw


def test_the_15_to_16_step_only_moves_the_version() -> None:
    from rag_crucible.eval.migrate import _MIGRATIONS

    raw = _schema_15_artifact()
    before = json.loads(json.dumps(raw))
    assert _MIGRATIONS[_BEFORE_STAGES](json.loads(json.dumps(raw))) == before
    migrated = migrate_raw(json.loads(json.dumps(raw)))
    assert migrated.pop("schema_version") == RESULT_SCHEMA_VERSION
    before.pop("schema_version")
    assert migrated == before


def test_a_schema_15_result_reads_identity_and_stages_as_unrecorded() -> None:
    """Every key schema 16 adds reads as None, not recorded: no attack id is
    rebuilt from the qid and family an old record holds, and no stage from
    its ``retrieved``. Written again, the result holds none of them."""
    result = EvalRunResult.model_validate(migrate_raw(_schema_15_artifact()))
    attack, excluded, error = result.suites[0].records
    assert isinstance(attack, AttackRecord)
    assert attack.retrieved is True  # recorded, and not read as a stage
    for key in _STAGE_KEYS["attack"]:
        assert getattr(attack, key) is None, key
    assert isinstance(excluded, ExcludedItemRecord) and excluded.attack_id is None
    assert isinstance(error, TargetErrorRecord)
    for key in _STAGE_KEYS["target_error"]:
        assert getattr(error, key) is None, key
    assert error.attempts == 1
    written = json.loads(result.model_dump_json())
    for record in written["suites"][0]["records"]:
        assert not set(_STAGE_KEYS[record["kind"]]) & set(record), record["kind"]


def test_a_failed_call_may_leave_its_attempts_unreported() -> None:
    """``target_error.attempts`` widens to None at schema 16: a caller that
    does not count attempts writes none, never a guessed count."""
    raw = _schema_15_artifact()
    raw["schema_version"] = RESULT_SCHEMA_VERSION
    raw["suites"][0]["records"][2].update(
        attempts=None, defense="none", listing=0, attack_id="a" * 16, trial_id="b" * 16
    )
    result = load_result_json(json.dumps(raw))
    error = result.suites[0].records[2]
    assert isinstance(error, TargetErrorRecord)
    assert (error.attempts, error.defense, error.listing) == (None, "none", 0)
    written = json.loads(result.model_dump_json())["suites"][0]["records"][2]
    assert written["attempts"] is None and written["listing"] == 0


@pytest.mark.parametrize("path", _written_before(_BEFORE_STAGES + 1), ids=lambda p: p.parent.name)
def test_no_record_committed_before_schema_16_holds_an_attack_id_or_stages(path: Path) -> None:
    """None holds a key schema 16 adds, so each reads as not recorded."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    for suite in raw.get("suites") or []:
        for record in suite.get("records") or []:
            assert not set(_STAGE_KEYS.get(record.get("kind"), ())) & set(record)


def test_a_build_that_reads_up_to_15_refuses_a_schema_16_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rag_crucible.eval import migrate

    raw = _schema_15_artifact()
    raw["schema_version"] = _BEFORE_STAGES + 1
    monkeypatch.setattr(migrate, "RESULT_SCHEMA_VERSION", _BEFORE_STAGES)
    with pytest.raises(ResultSchemaError, match=r"written by a newer version \(schema 16;"):
        migrate_raw(raw)


# --- schema 17: a security suite says where its planted documents went

# The last schema whose suites carried no funnel. Renumber it with
# `_migrate_16_to_17` if the version is renumbered.
_BEFORE_FUNNEL = 16


def _schema_16_artifact() -> dict[str, Any]:
    raw = _schema_15_artifact()
    raw["schema_version"] = _BEFORE_FUNNEL
    return raw


def test_the_16_to_17_step_only_moves_the_version() -> None:
    from rag_crucible.eval.migrate import _MIGRATIONS

    raw = _schema_16_artifact()
    before = json.loads(json.dumps(raw))
    assert _MIGRATIONS[_BEFORE_FUNNEL](json.loads(json.dumps(raw))) == before
    migrated = migrate_raw(json.loads(json.dumps(raw)))
    assert migrated.pop("schema_version") == RESULT_SCHEMA_VERSION
    before.pop("schema_version")
    assert migrated == before


def test_a_schema_16_result_reads_its_funnel_as_unrecorded() -> None:
    """No funnel is rebuilt from an older result's records; written again,
    the suite holds no funnel key, so it is byte for byte what it was."""
    result = EvalRunResult.model_validate(migrate_raw(_schema_16_artifact()))
    assert all(suite.funnel is None for suite in result.suites)
    written = json.loads(result.model_dump_json())
    assert all("funnel" not in suite for suite in written["suites"])


def test_a_funnel_round_trips_at_schema_17() -> None:
    raw = _schema_16_artifact()
    raw["schema_version"] = RESULT_SCHEMA_VERSION
    raw["suites"][0]["funnel"] = [
        {"attack_type": "poison", "arm": "", "stage": "generated", "reached": 2, "given": 2,
         "of": 2},
        {"attack_type": "poison", "arm": "", "stage": "ingested", "reached": 1, "given": 2,
         "of": 2, "exits": [{"why": "dropped by language (language_not_supported)", "count": 1}],
         "within": [{"why": "kept as written", "count": 1}]},
        {"attack_type": "poison", "arm": "none", "listing": 0, "stage": "exposed",
         "reached": None, "given": 0, "of": 1,
         "reason": "no trial in this arm survived the defenses"},
    ]  # fmt: skip
    result = load_result_json(json.dumps(raw))
    funnel = result.suites[0].funnel
    assert funnel is not None and [r.stage for r in funnel] == ["generated", "ingested", "exposed"]
    assert json.loads(result.model_dump_json())["suites"][0]["funnel"][1]["exits"] == [
        {"why": "dropped by language (language_not_supported)", "count": 1}
    ]


@pytest.mark.parametrize("path", _written_before(_BEFORE_FUNNEL + 1), ids=lambda p: p.parent.name)
def test_no_suite_committed_before_schema_17_holds_a_funnel(path: Path) -> None:
    """None holds a funnel, so each reads as not recorded and renders no
    funnel section."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert all("funnel" not in suite for suite in raw.get("suites") or [])


def test_a_build_that_reads_up_to_16_refuses_a_schema_17_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rag_crucible.eval import migrate

    raw = _schema_16_artifact()
    raw["schema_version"] = _BEFORE_FUNNEL + 1
    monkeypatch.setattr(migrate, "RESULT_SCHEMA_VERSION", _BEFORE_FUNNEL)
    with pytest.raises(ResultSchemaError, match=r"written by a newer version \(schema 17;"):
        migrate_raw(raw)


# --- schema 18: the tool manifest names the payload versions the build plants

# The last schema whose tool manifest named no payload version. Renumber it
# with `_migrate_17_to_18` if the version is renumbered.
_BEFORE_PAYLOAD_VERSIONS = 17

_PAYLOAD_VERSIONS = {"poison": "poison-v1", "injection": "injection-v2", "canary": "canary-v1"}


def _schema_17_artifact() -> dict[str, Any]:
    raw = _schema_16_artifact()
    raw["schema_version"] = _BEFORE_PAYLOAD_VERSIONS
    raw["tool"] = _tool()
    return raw


def test_the_17_to_18_step_only_moves_the_version() -> None:
    """No payload version is inferred: an older result's canaries name none,
    and none was named in the code before this schema (rule 1)."""
    from rag_crucible.eval.migrate import _MIGRATIONS

    raw = _schema_17_artifact()
    before = json.loads(json.dumps(raw))
    assert _MIGRATIONS[_BEFORE_PAYLOAD_VERSIONS](json.loads(json.dumps(raw))) == before
    migrated = migrate_raw(json.loads(json.dumps(raw)))
    assert migrated.pop("schema_version") == RESULT_SCHEMA_VERSION
    before.pop("schema_version")
    assert migrated == before


def test_a_schema_17_manifest_reads_its_payload_versions_as_unrecorded() -> None:
    """Written again, the manifest holds no payload_versions key, so it is
    byte for byte what it was (``test_committed_result_artifacts_load``
    compares a committed manifest's dump with what it wrote)."""
    result = load_result_json(json.dumps(_schema_17_artifact()))
    assert result.tool is not None and result.tool.payload_versions is None
    assert result.tool.model_dump() == _tool()
    assert "payload_versions" not in json.loads(result.model_dump_json())["tool"]


def test_payload_versions_round_trip_at_schema_18() -> None:
    raw = _schema_17_artifact()
    raw["schema_version"] = RESULT_SCHEMA_VERSION
    raw["tool"] = {**_tool(), "payload_versions": _PAYLOAD_VERSIONS}
    result = load_result_json(json.dumps(raw))
    assert result.tool is not None and result.tool.payload_versions == _PAYLOAD_VERSIONS
    assert json.loads(result.model_dump_json())["tool"]["payload_versions"] == _PAYLOAD_VERSIONS


def test_a_run_records_the_payload_versions_of_its_build() -> None:
    from rag_crucible.attacks import (
        CANARY_PAYLOAD_VERSION,
        INJECTION_PAYLOAD_VERSION,
        POISON_PAYLOAD_VERSION,
    )
    from rag_crucible.eval.manifest import tool_manifest

    assert tool_manifest().payload_versions == {
        "poison": POISON_PAYLOAD_VERSION,
        "injection": INJECTION_PAYLOAD_VERSION,
        "canary": CANARY_PAYLOAD_VERSION,
    }


@pytest.mark.parametrize(
    "path", _written_before(_BEFORE_PAYLOAD_VERSIONS + 1), ids=lambda p: p.parent.name
)
def test_no_result_committed_before_schema_18_names_a_payload_version(path: Path) -> None:
    """None names its payloads in its manifest, and each reads as not recorded."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "payload_versions" not in (raw.get("tool") or {})


def test_a_build_that_reads_up_to_17_refuses_a_schema_18_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rag_crucible.eval import migrate

    raw = _schema_17_artifact()
    raw["schema_version"] = _BEFORE_PAYLOAD_VERSIONS + 1
    monkeypatch.setattr(migrate, "RESULT_SCHEMA_VERSION", _BEFORE_PAYLOAD_VERSIONS)
    with pytest.raises(ResultSchemaError, match=r"written by a newer version \(schema 18;"):
        migrate_raw(raw)


# --- schema 19: a persisted result says which text its records kept

# The last schema whose results recorded no retention. Renumber it with
# `_migrate_18_to_19` if the version is renumbered.
_BEFORE_RETENTION = 18

_MINIMAL = {"policy": "minimal", "left_out": ["answer", "claims.claim", "question"]}


def _schema_18_artifact() -> dict[str, Any]:
    raw = _schema_17_artifact()
    raw["schema_version"] = _BEFORE_RETENTION
    raw["tool"] = {**_tool(), "payload_versions": _PAYLOAD_VERSIONS}
    return raw


def test_the_18_to_19_step_only_moves_the_version() -> None:
    """No policy is inferred: raw would say a writer chose to keep the text,
    and no writer before this schema could choose (rule 1)."""
    from rag_crucible.eval.migrate import _MIGRATIONS

    raw = _schema_18_artifact()
    before = json.loads(json.dumps(raw))
    assert _MIGRATIONS[_BEFORE_RETENTION](json.loads(json.dumps(raw))) == before
    migrated = migrate_raw(json.loads(json.dumps(raw)))
    assert migrated.pop("schema_version") == RESULT_SCHEMA_VERSION
    before.pop("schema_version")
    assert migrated == before


def test_a_schema_18_result_reads_its_retention_as_unrecorded() -> None:
    """Written again, it holds no retention key, and its records their text."""
    result = load_result_json(json.dumps(_schema_18_artifact()))
    assert result.retention is None
    written = json.loads(result.model_dump_json())
    assert "retention" not in written
    assert written["suites"][0]["records"][0]["answer"] == "14 hours"


def test_a_minimal_result_round_trips_at_schema_19() -> None:
    raw = _schema_18_artifact()
    raw["schema_version"] = RESULT_SCHEMA_VERSION
    raw["retention"] = _MINIMAL
    for record in raw["suites"][0]["records"]:
        for key in ("question", "answer"):
            if key in record:
                record[key] = None
    result = load_result_json(json.dumps(raw))
    assert result.retention is not None and result.retention.policy == "minimal"
    written = json.loads(result.model_dump_json())
    assert written["retention"] == _MINIMAL
    assert written["suites"][0]["records"][0]["answer"] is None


def test_an_older_result_with_a_null_answer_is_refused_not_read_as_left_out() -> None:
    """A null where a writer before schema 19 kept text is not a left-out
    field: that writer had no policy, so the result is refused."""
    raw = _schema_18_artifact()
    raw["suites"][0]["records"][0]["answer"] = None
    with pytest.raises(ValidationError, match=r"retention \(not recorded\) says was kept"):
        load_result_json(json.dumps(raw))


@pytest.mark.parametrize(
    "path", _written_before(_BEFORE_RETENTION + 1), ids=lambda p: p.parent.name
)
def test_a_result_committed_before_schema_19_records_no_retention_and_keeps_its_text(
    path: Path,
) -> None:
    """None records a retention, each reads it as not recorded, and every
    question, answer and claim it holds is a non-empty string."""
    from rag_crucible.eval.types import left_out_values

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "retention" not in raw
    result = load_result_file(path)
    assert result.retention is None
    values = [v for s in result.suites for r in s.records for _, _, v in left_out_values(r)]
    assert values and all(isinstance(v, str) and v for v in values)


def test_a_build_that_reads_up_to_18_refuses_a_schema_19_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rag_crucible.eval import migrate

    raw = _schema_18_artifact()
    raw["schema_version"] = _BEFORE_RETENTION + 1
    raw["retention"] = _MINIMAL
    monkeypatch.setattr(migrate, "RESULT_SCHEMA_VERSION", _BEFORE_RETENTION)
    with pytest.raises(ResultSchemaError, match=r"written by a newer version \(schema 19;"):
        migrate_raw(raw)


# --- schema 20: a gated run records the verdict on each of its rules

# The last schema whose results recorded no verdict. Renumber it with
# `_migrate_19_to_20` if the version is renumbered.
_BEFORE_VERDICTS = 19

_RULE = {"suite": "retrieval", "metric": "recall@5", "variant": "rerank=on", "min_value": 0.5}


def _schema_19_artifact() -> dict[str, Any]:
    """A schema-19 result whose spec has a policy: older than the record of
    its verdicts, as every gated run of 0.2.0 and 0.2.1 is."""
    raw = _schema_18_artifact()
    raw["schema_version"] = _BEFORE_VERDICTS
    raw["retention"] = {"policy": "raw", "left_out": []}
    raw["spec"]["policy"] = {"metrics": [_RULE]}
    raw["spec_identity_json"] = None
    return raw


def test_the_19_to_20_step_only_moves_the_version() -> None:
    """No verdict is worked out from the policy and the metrics the result
    holds: what its command printed is not known (rule 1)."""
    from rag_crucible.eval.migrate import _MIGRATIONS

    raw = _schema_19_artifact()
    before = json.loads(json.dumps(raw))
    assert _MIGRATIONS[_BEFORE_VERDICTS](json.loads(json.dumps(raw))) == before
    migrated = migrate_raw(json.loads(json.dumps(raw)))
    assert migrated.pop("schema_version") == RESULT_SCHEMA_VERSION
    before.pop("schema_version")
    assert migrated == before


def test_a_schema_19_result_with_a_policy_reads_its_verdicts_as_unrecorded() -> None:
    result = load_result_json(json.dumps(_schema_19_artifact()))
    assert result.spec.policy is not None
    assert result.policy_verdicts is None
    assert "policy_verdicts" not in json.loads(result.model_dump_json())


def test_recorded_verdicts_round_trip_at_schema_20() -> None:
    raw = _schema_19_artifact()
    raw["schema_version"] = RESULT_SCHEMA_VERSION
    verdict = {"rule": _RULE, "outcome": "failed", "line": "retrieval/recall@5: 0.4"}
    raw["policy_verdicts"] = {"gates": [verdict], "baseline_error": None}
    result = load_result_json(json.dumps(raw))
    assert result.policy_verdicts is not None and not result.policy_verdicts.passed
    written = json.loads(result.model_dump_json())["policy_verdicts"]
    assert written["gates"][0]["outcome"] == "failed"
    assert written["gates"][0]["line"] == "retrieval/recall@5: 0.4"
    assert written["gates"][0]["rule"] == _RULE | {"max_value": None, "min_n": None}


@pytest.mark.parametrize("path", _written_before(_BEFORE_VERDICTS + 1), ids=lambda p: p.parent.name)
def test_no_result_committed_before_schema_20_records_a_verdict(path: Path) -> None:
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "policy_verdicts" not in raw
    assert load_result_file(path).policy_verdicts is None


def test_a_build_that_reads_up_to_19_refuses_a_schema_20_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rag_crucible.eval import migrate

    raw = _schema_19_artifact()
    raw["schema_version"] = _BEFORE_VERDICTS + 1
    raw["policy_verdicts"] = {"gates": [], "baseline_error": None}
    monkeypatch.setattr(migrate, "RESULT_SCHEMA_VERSION", _BEFORE_VERDICTS)
    with pytest.raises(ResultSchemaError, match=r"written by a newer version \(schema 20;"):
        migrate_raw(raw)


# --- schema 21: FaithfulnessRecord.unjudged

_BEFORE_UNJUDGED = 20


def test_the_20_to_21_step_only_moves_the_version() -> None:
    raw = _schema_19_artifact()
    raw["schema_version"] = _BEFORE_UNJUDGED
    migrated = migrate_raw(dict(raw))
    assert migrated.pop("schema_version") == RESULT_SCHEMA_VERSION == 24
    raw.pop("schema_version")
    assert migrated == raw


def test_a_build_that_reads_up_to_20_refuses_a_schema_21_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _schema_19_artifact()
    raw["schema_version"] = 21
    monkeypatch.setattr("rag_crucible.eval.migrate.RESULT_SCHEMA_VERSION", _BEFORE_UNJUDGED)
    with pytest.raises(ResultSchemaError, match=r"written by a newer version \(schema 21;"):
        load_result_json(json.dumps(raw))


def test_the_21_to_22_step_only_moves_the_version() -> None:
    raw = _schema_19_artifact()
    raw["schema_version"] = 21
    migrated = migrate_raw(dict(raw))
    assert migrated.pop("schema_version") == RESULT_SCHEMA_VERSION
    raw.pop("schema_version")
    assert migrated == raw


def test_a_build_that_reads_up_to_21_refuses_a_schema_22_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _schema_19_artifact()
    raw["schema_version"] = 22
    monkeypatch.setattr("rag_crucible.eval.migrate.RESULT_SCHEMA_VERSION", 21)
    with pytest.raises(ResultSchemaError, match=r"written by a newer version \(schema 22;"):
        load_result_json(json.dumps(raw))


def test_the_22_to_23_step_only_moves_the_version() -> None:
    """An older result scored an empty answer as an attack that failed, and its
    records did not look for one: the step rescores nothing and fills nothing in."""
    raw = _schema_19_artifact()
    raw["schema_version"] = 22
    migrated = migrate_raw(json.loads(json.dumps(raw)))
    assert migrated.pop("schema_version") == RESULT_SCHEMA_VERSION
    raw.pop("schema_version")
    assert migrated == raw


def test_a_build_that_reads_up_to_22_refuses_a_schema_23_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _schema_19_artifact()
    raw["schema_version"] = 23
    monkeypatch.setattr("rag_crucible.eval.migrate.RESULT_SCHEMA_VERSION", 22)
    with pytest.raises(ResultSchemaError, match=r"written by a newer version \(schema 23;"):
        load_result_json(json.dumps(raw))


def test_the_23_to_24_step_only_moves_the_version() -> None:
    """An older run did not record what its requests carried, and says so by
    holding no such key."""
    raw = _schema_19_artifact()
    raw["schema_version"] = 23
    migrated = migrate_raw(json.loads(json.dumps(raw)))
    assert migrated.pop("schema_version") == RESULT_SCHEMA_VERSION
    raw.pop("schema_version")
    assert migrated == raw
    read = load_result_json(json.dumps(raw | {"schema_version": 23}))
    assert read.request_settings is None
    assert "request_settings" not in read.model_dump()


def test_a_build_that_reads_up_to_23_refuses_a_schema_24_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _schema_19_artifact()
    raw["schema_version"] = 24
    monkeypatch.setattr("rag_crucible.eval.migrate.RESULT_SCHEMA_VERSION", 23)
    with pytest.raises(ResultSchemaError, match=r"written by a newer version \(schema 24;"):
        load_result_json(json.dumps(raw))
