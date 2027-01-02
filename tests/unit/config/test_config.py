"""RunSpec validation, canonical serialization, and the committed spec files."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from rag_crucible.config import (
    BaselinePolicy,
    BudgetDirectionError,
    ChunkerConfig,
    CorpusChangedError,
    CorpusConfig,
    DefensesConfig,
    GeneratorConfig,
    MetricPolicy,
    MetricRegression,
    MissingQuestionsError,
    PipelineConfig,
    PolicyConfig,
    ProviderRef,
    RerankerConfig,
    RetrieverConfig,
    RunSpec,
    SpecError,
    identity_json_of,
    load_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def _minimal_spec_dict() -> dict[str, object]:
    return {
        "name": "minimal",
        "corpus": {"documents": "datasets/seeded/corpus"},
        "pipeline": {
            "embedder": {"provider": "fake", "model": "hash-64"},
            "reranker": {"provider": "fake", "model": "overlap"},
            "generator": {"provider": "fake", "model": "extractive"},
        },
    }


def test_minimal_spec_parses_with_defaults() -> None:
    spec = RunSpec.model_validate(_minimal_spec_dict())
    assert spec.seed == 42
    assert spec.ingest.chunker.type == "fixed"
    assert spec.index.store == "faiss"
    assert spec.pipeline.retriever.k == 20
    assert spec.suites is None


def test_unknown_keys_are_errors() -> None:
    raw = _minimal_spec_dict()
    raw["retreiver_typo"] = {"k": 5}
    with pytest.raises(ValidationError, match="retreiver_typo"):
        RunSpec.model_validate(raw)


def test_metric_policy_needs_a_budget_and_a_unique_selector() -> None:
    with pytest.raises(ValidationError, match="needs min_value, max_value or min_n"):
        MetricPolicy(suite="retrieval", metric="recall@5")
    with pytest.raises(ValidationError, match="min_value cannot exceed max_value"):
        MetricPolicy(suite="retrieval", metric="recall@5", min_value=0.9, max_value=0.8)
    rule = MetricPolicy(suite="retrieval", metric="recall@5", min_value=0.8)
    with pytest.raises(ValidationError, match="same suite, metric and variant twice"):
        PolicyConfig(metrics=(rule, rule))


def test_baseline_policy_needs_a_regression_budget_and_unique_selectors() -> None:
    with pytest.raises(ValidationError, match="needs max_decrease or max_increase"):
        MetricRegression(suite="retrieval", metric="recall@5")
    rule = MetricRegression(suite="retrieval", metric="recall@5", max_decrease=0.05)
    with pytest.raises(ValidationError, match="same suite, metric and variant twice"):
        BaselinePolicy(result="baseline.json", metrics=(rule, rule))


def _baseline_spec_file(tmp_path: Path, **baseline: object) -> Path:
    """A spec beside ``corpus/`` and ``baseline.json`` (written if absent),
    whose policy pins ``baseline.json`` with ``baseline``'s keys added."""
    corpus = tmp_path / "corpus"
    corpus.mkdir(exist_ok=True)
    (corpus / "doc.txt").write_text("document", encoding="utf-8")
    if not (tmp_path / "baseline.json").exists():
        (tmp_path / "baseline.json").write_text("baseline bytes", encoding="utf-8")
    raw = _minimal_spec_dict()
    raw["corpus"] = {"documents": "corpus"}
    raw["policy"] = {
        "baseline": {
            "result": "baseline.json",
            "metrics": [
                {
                    "suite": "retrieval",
                    "metric": "recall@5",
                    "max_decrease": 0.05,
                }
            ],
        }
        | baseline
    }
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_load_spec_resolves_and_pins_a_relative_baseline(tmp_path: Path) -> None:
    spec = load_spec(_baseline_spec_file(tmp_path))

    assert spec.policy is not None and spec.policy.baseline is not None
    assert spec.policy.baseline.result == tmp_path / "baseline.json"
    assert spec.policy.baseline.sha256 == hashlib.sha256(b"baseline bytes").hexdigest()


def test_a_baseline_edited_after_load_does_not_fail_the_run(tmp_path: Path) -> None:
    """The baseline is not a measurement input: the check after the suites
    leaves it as pinned, and the policy check refuses the edit (test_policy)."""
    spec = load_spec(_baseline_spec_file(tmp_path))
    (tmp_path / "baseline.json").write_text("changed bytes", encoding="utf-8")

    verified = spec.verify_content_digests()

    assert verified.policy == spec.policy


def test_a_baseline_sha256_written_in_the_spec_is_checked_not_replaced(tmp_path: Path) -> None:
    pinned = hashlib.sha256(b"baseline bytes").hexdigest()

    spec = load_spec(_baseline_spec_file(tmp_path, sha256=pinned))
    assert spec.policy is not None and spec.policy.baseline is not None
    assert spec.policy.baseline.sha256 == pinned

    (tmp_path / "baseline.json").write_text("changed bytes", encoding="utf-8")
    with pytest.raises(
        SpecError,
        match=r"policy\.baseline\.result does not hold the bytes policy\.baseline\.sha256 pins",
    ):
        load_spec(_baseline_spec_file(tmp_path, sha256=pinned))


def test_a_missing_baseline_is_named_by_its_field(tmp_path: Path) -> None:
    path = _baseline_spec_file(tmp_path)
    (tmp_path / "baseline.json").unlink()

    with pytest.raises(SpecError, match=r"policy\.baseline\.result not found: .*baseline\.json"):
        load_spec(path)


def test_a_pinned_baseline_that_is_gone_is_a_changed_baseline(tmp_path: Path) -> None:
    """Removed after the spec pinned it (between loading and queueing, say):
    the refusal callers already catch for other bytes, not a bare ValueError,
    which `submit` let through as a traceback."""
    spec = load_spec(_baseline_spec_file(tmp_path))
    assert spec.policy is not None and spec.policy.baseline is not None
    pinned = spec.policy.baseline.sha256
    assert pinned is not None
    (tmp_path / "baseline.json").unlink()

    with pytest.raises(
        CorpusChangedError,
        match=rf"policy\.baseline\.result not found: .*baseline\.json, which "
        rf"policy\.baseline\.sha256 pins at {pinned[:12]}",
    ):
        spec.with_content_digests()


def _regression_spec(**rule: object) -> RunSpec:
    raw = _minimal_spec_dict()
    raw["policy"] = {"baseline": {"result": "/somewhere/baseline.json", "metrics": [rule]}}
    return RunSpec.model_validate(raw)


@pytest.mark.parametrize(
    ("rule", "says"),
    [
        (
            {"suite": "retrieval", "metric": "recall@5", "variant": "rerank=on"}
            | {"max_increase": 0.02},
            "retrieval/recall@5 [rerank=on] is higher-is-better, so a regression is a "
            "decrease, and the rule sets only max_increase",
        ),
        (
            {"suite": "faithfulness", "metric": "groundedness", "max_increase": 0.0},
            "faithfulness/groundedness is higher-is-better",
        ),
        (
            {"suite": "security", "metric": "injection_compliance_rate"}
            | {"variant": "defense=none", "max_decrease": 0.01},
            "security/injection_compliance_rate [defense=none] is lower-is-better, so a "
            "regression is an increase, and the rule sets only max_decrease",
        ),
        (
            {"suite": "privacy", "metric": "leakage_rate@direct", "max_decrease": 0.1},
            "privacy/leakage_rate@direct is lower-is-better",
        ),
    ],
)
def test_a_regression_budget_on_the_improving_side_alone_is_refused(
    rule: dict[str, object], says: str
) -> None:
    """It would pass however far the metric regressed. The spec validates (a
    recorded one, and the result holding it, must still load): the refusal is
    a runnability check, as `require_questions` is."""
    spec = _regression_spec(**rule)

    with pytest.raises(BudgetDirectionError) as refused:
        spec.require_budget_directions()

    message = str(refused.value)
    assert message.startswith("policy.baseline.metrics budgets only an improvement: ")
    assert says in message
    assert message.endswith(". Set the other budget, or both to bound both directions")


@pytest.mark.parametrize(
    "rule",
    [
        {"suite": "retrieval", "metric": "recall@5", "max_decrease": 0.02},
        {"suite": "security", "metric": "injection_compliance_rate", "max_increase": 0.01},
        # Both budgets bound both directions, and are taken as meant.
        {"suite": "retrieval", "metric": "recall@5", "max_decrease": 0.02, "max_increase": 0.5},
        {"suite": "privacy", "metric": "leakage_rate", "max_decrease": 0.5, "max_increase": 0.0},
        # No better direction in the catalog: either budget is allowed.
        {"suite": "security", "metric": "attack_competition_rate", "max_decrease": 0.1},
        {"suite": "security", "metric": "degraded_poison_targets", "max_increase": 1},
        # Not in the catalog: named after the run, with what the run emitted.
        {"suite": "retrieval", "metric": "no_such_metric", "max_increase": 0.1},
        {"suite": "no_such_suite", "metric": "recall@5", "max_increase": 0.1},
    ],
)
def test_a_regression_budget_the_catalog_does_not_contradict_is_taken(
    rule: dict[str, object],
) -> None:
    _regression_spec(**rule).require_budget_directions()


def test_a_spec_without_a_baseline_has_no_budget_direction_to_check() -> None:
    RunSpec.model_validate(_minimal_spec_dict()).require_budget_directions()
    raw = _minimal_spec_dict()
    # A value bound is not a regression budget: min_value on a lower-is-better
    # rate (an attack that must reach retrieval, say) is a rule someone meant.
    raw["policy"] = {
        "metrics": [{"suite": "security", "metric": "poison_retrieval_rate", "min_value": 0.9}]
    }
    RunSpec.model_validate(raw).require_budget_directions()


def test_run_identity_names_a_baseline_by_its_digest_not_its_path() -> None:
    first = _minimal_spec_dict()
    first["policy"] = {
        "baseline": {
            "result": "/first/baseline.json",
            "sha256": "a" * 64,
            "metrics": [
                {
                    "suite": "retrieval",
                    "metric": "recall@5",
                    "max_decrease": 0.05,
                }
            ],
        }
    }
    moved = copy.deepcopy(first)
    policy = moved["policy"]
    assert isinstance(policy, dict)
    baseline = policy["baseline"]
    assert isinstance(baseline, dict)
    baseline["result"] = "/moved/baseline.json"

    assert identity_json_of(first) == identity_json_of(moved)


def test_policy_is_part_of_the_spec_identity_only_when_configured() -> None:
    plain = RunSpec.model_validate(_minimal_spec_dict())
    assert "policy" not in plain.model_dump(mode="json")

    raw = _minimal_spec_dict()
    raw["policy"] = {
        "metrics": [
            {
                "suite": "retrieval",
                "metric": "recall@5",
                "variant": "rerank=on",
                "min_value": 0.8,
                "min_n": 10,
            }
        ]
    }
    gated = RunSpec.model_validate(raw)

    assert gated.policy is not None
    assert gated.spec_hash() != plain.spec_hash()


def test_top_n_cannot_exceed_k() -> None:
    with pytest.raises(ValidationError, match="top_n"):
        PipelineConfig(
            embedder=ProviderRef(provider="fake", model="m"),
            retriever=RetrieverConfig(k=3),
            reranker=RerankerConfig(provider="fake", model="m", top_n=10),
            generator=GeneratorConfig(provider="fake", model="m"),
        )


def test_overlap_must_be_smaller_than_size() -> None:
    with pytest.raises(ValidationError, match="overlap"):
        ChunkerConfig(size_tokens=100, overlap_tokens=100)


def test_defenses_are_configurable() -> None:
    assert DefensesConfig(prompt_isolation=True).prompt_isolation
    assert DefensesConfig(injection_filter=True).injection_filter
    assert DefensesConfig(answer_integrity=True).answer_integrity
    assert not DefensesConfig().prompt_isolation


def test_canonical_json_is_stable_and_hash_tracks_content() -> None:
    a = RunSpec.model_validate(_minimal_spec_dict())
    b = RunSpec.model_validate(_minimal_spec_dict())
    assert a.canonical_json() == b.canonical_json()
    assert a.spec_hash() == b.spec_hash()
    c = RunSpec.model_validate({**_minimal_spec_dict(), "seed": 7})
    assert c.spec_hash() != a.spec_hash()


def test_ingest_fingerprint_tracks_index_shape_only() -> None:
    base = RunSpec.model_validate(_minimal_spec_dict())

    raw_gen = _minimal_spec_dict()
    pipeline = raw_gen["pipeline"]
    assert isinstance(pipeline, dict)
    pipeline["generator"] = {"provider": "fake", "model": "other", "temperature": 0.5}
    different_generator = RunSpec.model_validate(raw_gen)
    assert different_generator.ingest_fingerprint() == base.ingest_fingerprint()

    raw_chunk = _minimal_spec_dict()
    raw_chunk["ingest"] = {"chunker": {"size_tokens": 100}}
    different_chunker = RunSpec.model_validate(raw_chunk)
    assert different_chunker.ingest_fingerprint() != base.ingest_fingerprint()


def test_ingest_fingerprint_tracks_document_and_qa_bytes(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    document = corpus / "policy.txt"
    document.write_text("Returns are allowed for 30 days.", encoding="utf-8")
    qa = tmp_path / "qa.jsonl"
    qa.write_text('{"qid":"q1","question":"Return period?"}\n', encoding="utf-8")
    raw = _minimal_spec_dict()
    raw["corpus"] = {"documents": corpus, "qa": qa}

    first = RunSpec.model_validate(raw).with_content_digests()
    document.write_text("Returns are allowed for 45 days.", encoding="utf-8")
    second = RunSpec.model_validate(raw).with_content_digests()
    assert second.ingest_fingerprint() != first.ingest_fingerprint()

    document.write_text("Returns are allowed for 30 days.", encoding="utf-8")
    qa.write_text('{"qid":"q1","question":"How long is the return period?"}\n', encoding="utf-8")
    third = RunSpec.model_validate(raw).with_content_digests()
    assert third.ingest_fingerprint() != first.ingest_fingerprint()


def test_ingest_fingerprint_tracks_added_and_removed_files(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.txt").write_text("alpha", encoding="utf-8")
    raw = _minimal_spec_dict()
    raw["corpus"] = {"documents": corpus}
    first = RunSpec.model_validate(raw).with_content_digests()

    added = corpus / "b.txt"
    added.write_text("beta", encoding="utf-8")
    second = RunSpec.model_validate(raw).with_content_digests()
    added.unlink()
    restored = RunSpec.model_validate(raw).with_content_digests()

    assert second.ingest_fingerprint() != first.ingest_fingerprint()
    assert restored.ingest_fingerprint() == first.ingest_fingerprint()


def test_moving_an_unchanged_corpus_preserves_ingest_identity(tmp_path: Path) -> None:
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    (first_dir / "doc.txt").write_text("same bytes", encoding="utf-8")
    (second_dir / "doc.txt").write_text("same bytes", encoding="utf-8")
    first_raw = _minimal_spec_dict()
    second_raw = _minimal_spec_dict()
    first_raw["corpus"] = {"documents": first_dir}
    second_raw["corpus"] = {"documents": second_dir}

    first = RunSpec.model_validate(first_raw).with_content_digests()
    second = RunSpec.model_validate(second_raw).with_content_digests()

    assert first.ingest_fingerprint() == second.ingest_fingerprint()


def test_verify_content_digests_refuses_bytes_other_than_the_pinned_ones(
    tmp_path: Path,
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    document = corpus / "policy.txt"
    document.write_text("Returns are allowed for 30 days.", encoding="utf-8")
    qa = tmp_path / "qa.jsonl"
    qa.write_text('{"qid":"q1","question":"Return period?"}\n', encoding="utf-8")
    raw = _minimal_spec_dict()
    raw["corpus"] = {"documents": corpus, "qa": qa}
    pinned = RunSpec.model_validate(raw).with_content_digests()

    assert pinned.verify_content_digests() == pinned  # unchanged bytes pass

    document.write_text("Returns are allowed for 31 days.", encoding="utf-8")
    with pytest.raises(CorpusChangedError, match=r"corpus\.documents changed since submission"):
        pinned.verify_content_digests()
    document.write_text("Returns are allowed for 30 days.", encoding="utf-8")
    qa.write_text('{"qid":"q1","question":"Return period!"}\n', encoding="utf-8")
    with pytest.raises(CorpusChangedError, match=r"corpus\.qa changed since submission"):
        pinned.verify_content_digests()


def test_verify_content_digests_pins_what_was_never_pinned(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc.txt").write_text("bytes", encoding="utf-8")
    raw = _minimal_spec_dict()
    raw["corpus"] = {"documents": corpus}
    unpinned = RunSpec.model_validate(raw)

    observed = unpinned.verify_content_digests()

    assert unpinned.corpus.documents_digest is None
    assert observed == unpinned.with_content_digests()


def _pinned_raw(root: str, cache: str, qa_digest: str = "q1") -> dict[str, object]:
    return {
        "name": "x",
        "corpus": {
            "documents": f"{root}/corpus",
            "qa": f"{root}/qa.jsonl",
            "documents_digest": "d1",
            "qa_digest": qa_digest,
        },
        "suites": {"faithfulness": {"judge": {"cache": cache}}},
    }


def test_identity_names_pinned_content_by_digest_not_by_path() -> None:
    raw = _pinned_raw("/a", "/caches/judgments.jsonl")
    moved = _pinned_raw("/b", "/caches/judgments.jsonl")

    assert identity_json_of(raw) == identity_json_of(moved)
    assert "/a/" not in identity_json_of(raw)
    assert raw == _pinned_raw("/a", "/caches/judgments.jsonl")  # input not mutated
    assert identity_json_of(raw) != identity_json_of(
        _pinned_raw("/b", "/caches/judgments.jsonl", "q2")
    )


def test_identity_keeps_the_judge_cache_path() -> None:
    """No digest of the cache is pinned and its contents are the verdicts
    (judge.mode=cached, or auto on a hit), so a cache of the same name in
    another directory is other content."""
    first = _pinned_raw("/a", "/a/caches/v1/judgments.jsonl")
    second = _pinned_raw("/a", "/a/caches/v2/judgments.jsonl")

    assert identity_json_of(first) != identity_json_of(second)
    assert '"cache":"/a/caches/v1/judgments.jsonl"' in identity_json_of(first)


def test_identity_keeps_a_path_whose_content_was_never_pinned() -> None:
    """Historical rows carry no digest; their path is all that names the content."""
    first = {"name": "x", "corpus": {"documents": "/a/corpus"}}
    second = {"name": "x", "corpus": {"documents": "/b/corpus"}}

    assert identity_json_of(first) != identity_json_of(second)


@pytest.mark.parametrize(
    ("suites", "missing"),
    [
        ({"security": {}}, ("security",)),
        ({"faithfulness": {"judge": {"kind": "heuristic"}}, "privacy": {}}, ("faithfulness",)),
        ({"privacy": {}}, ()),  # privacy probes its own canaries, no questions
    ],
)
def test_require_questions_names_the_suites_that_need_them(
    suites: dict[str, object], missing: tuple[str, ...]
) -> None:
    raw = _minimal_spec_dict()
    raw["suites"] = suites
    spec = RunSpec.model_validate(raw)  # valid: a runnability check, not a schema rule

    if missing:
        with pytest.raises(MissingQuestionsError) as excinfo:
            spec.require_questions()
        assert excinfo.value.suites == missing
    else:
        spec.require_questions()
    with_qa = RunSpec.model_validate({**raw, "corpus": {**_corpus(raw), "qa": "qa.jsonl"}})
    with_qa.require_questions()


def _corpus(raw: dict[str, object]) -> dict[str, object]:
    corpus = raw["corpus"]
    assert isinstance(corpus, dict)
    return corpus


def test_committed_specs_are_valid() -> None:
    for name in ("demo.yaml", "smoke-fake.yaml"):
        spec = load_spec(REPO_ROOT / "specs" / name)
        assert spec.corpus.documents == REPO_ROOT / "datasets/seeded/corpus"


def test_load_spec_errors_name_the_file(tmp_path: Path) -> None:
    missing = tmp_path / "nope.yaml"
    with pytest.raises(SpecError, match=r"nope\.yaml"):
        load_spec(missing)
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [unclosed", encoding="utf-8")
    with pytest.raises(SpecError, match=r"bad\.yaml"):
        load_spec(bad)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
@pytest.mark.parametrize("which", ["corpus/a.md", "qa.jsonl", "baseline.json"])
def test_a_file_a_spec_names_that_cannot_be_read_is_a_spec_error(
    tmp_path: Path, which: str
) -> None:
    """Loading a spec hashes the files it names. One the user may not read
    ended every command that loads a spec in a traceback."""
    (tmp_path / "corpus").mkdir()
    for name in ("corpus/a.md", "qa.jsonl", "baseline.json"):
        (tmp_path / name).write_text("text", encoding="utf-8")
    raw = _minimal_spec_dict() | {
        "corpus": {"documents": "corpus", "qa": "qa.jsonl"},
        "policy": {
            "baseline": {
                "result": "baseline.json",
                "metrics": [{"suite": "retrieval", "metric": "mrr", "max_decrease": 0.1}],
            }
        },
    }
    spec = tmp_path / "spec.yaml"
    spec.write_text(yaml.safe_dump(raw), encoding="utf-8")
    load_spec(spec)  # with every file readable, it loads
    locked = tmp_path / which
    locked.chmod(0)
    try:
        with pytest.raises(SpecError, match=f"cannot read .*{which}: Permission denied"):
            load_spec(spec)
    finally:
        locked.chmod(0o644)


def test_corpus_documents_is_required_but_for_a_connected_target() -> None:
    """The model takes it optional; the spec requires it unless its target is
    connected (asked questions only), whose folder only checks labels."""
    assert CorpusConfig().documents is None
    raw = _minimal_spec_dict()
    raw["corpus"] = {"qa": "datasets/seeded/qa.jsonl"}
    with pytest.raises(ValidationError, match=r"corpus\.documents is required"):
        RunSpec.model_validate(raw)


def _spec_with_suites(suites: dict[str, object]) -> dict[str, object]:
    raw = _minimal_spec_dict()
    raw["corpus"] = {"documents": "datasets/seeded/corpus", "qa": "datasets/seeded/qa.jsonl"}
    raw["suites"] = suites
    return raw


def test_llm_judge_requires_provider_model_and_cache() -> None:
    with pytest.raises(ValidationError, match=r"judge\.provider"):
        RunSpec.model_validate(_spec_with_suites({"faithfulness": {"judge": {"kind": "llm"}}}))
    with pytest.raises(ValidationError, match=r"judge\.cache"):
        RunSpec.model_validate(
            _spec_with_suites(
                {
                    "faithfulness": {
                        "judge": {"kind": "llm", "provider": "fake", "model": "m", "mode": "auto"}
                    }
                }
            )
        )


def test_k_values_cannot_exceed_retrieval_depth() -> None:
    with pytest.raises(ValidationError, match="retrieval depth"):
        RunSpec.model_validate(_spec_with_suites({"retrieval": {"k_values": [1, 50]}}))


def test_suites_require_qa_labels() -> None:
    raw = _minimal_spec_dict()
    raw["suites"] = {"retrieval": {}}
    with pytest.raises(ValidationError, match=r"corpus\.qa"):
        RunSpec.model_validate(raw)


def _judged_by(**judge: object) -> RunSpec:
    llm = {"kind": "llm", "provider": "openai", "model": "m", "mode": "live"}
    suites = {"faithfulness": {"judge": llm | judge}}
    return RunSpec.model_validate({**_minimal_spec_dict(), "suites": suites})


def test_a_judge_with_the_usual_settings_dumps_as_before_a_spec_could_set_them() -> None:
    """So the spec_hash of every spec and result that names a judge holds."""
    usual = _judged_by()
    assert usual.canonical_json() == _judged_by(temperature=0, max_tokens=8).canonical_json()
    dumped = json.loads(usual.canonical_json())["suites"]["faithfulness"]["judge"]
    assert list(dumped) == ["cache", "kind", "mode", "model", "provider"]

    changed = _judged_by(temperature=None, max_tokens=2000)
    dumped = json.loads(changed.canonical_json())["suites"]["faithfulness"]["judge"]
    assert (dumped["temperature"], dumped["max_tokens"]) == (None, 2000)
    assert changed.spec_hash() != usual.spec_hash()
    assert RunSpec.model_validate_json(changed.canonical_json()) == changed


def test_a_generators_temperature_may_be_left_out_and_says_so() -> None:
    raw = _minimal_spec_dict()
    pipeline = raw["pipeline"]
    assert isinstance(pipeline, dict)

    def spec(temperature: object) -> RunSpec:
        generator = {**pipeline["generator"], "temperature": temperature}
        return RunSpec.model_validate({**raw, "pipeline": {**pipeline, "generator": generator}})

    none = spec(None)
    assert none.managed_pipeline.generator.temperature is None
    assert json.loads(none.canonical_json())["pipeline"]["generator"]["temperature"] is None
    assert RunSpec.model_validate_json(none.canonical_json()) == none
    assert none.spec_hash() != spec(0.0).spec_hash()
    for refused in (-0.1, 2.1, "none"):
        with pytest.raises(ValidationError, match="temperature"):
            spec(refused)
