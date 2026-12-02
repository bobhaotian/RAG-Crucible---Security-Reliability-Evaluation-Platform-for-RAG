"""A spec may name your own RAG as the system under test (RFC §3.1, §3.4): the
validation rules of a target spec, its defaults, its canonical JSON, and the
refusals that keep every command, the API and the store from running one."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from rag_crucible.config import RunSpec, SpecError, load_spec
from rag_crucible.config.models import (
    CHUNKER_WITH_TARGET,
    INDEX_WITH_TARGET,
    NO_NONE_ARM,
    PIPELINE_WITH_TARGET,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SEEDED = REPO_ROOT / "datasets" / "seeded"


def _lab(**overrides: Any) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "name": "lab",
        "corpus": {"documents": str(SEEDED / "corpus"), "qa": str(SEEDED / "qa.jsonl")},
        "target": {"build": "/abs/crucible_target.py:build"},
        "suites": {
            "retrieval": {},
            "faithfulness": {"judge": {"kind": "heuristic"}},
            "security": {},
            "privacy": {},
        },
    }
    raw.update(overrides)
    return raw


def _managed() -> dict[str, Any]:
    raw = yaml.safe_load((REPO_ROOT / "specs" / "smoke-fake.yaml").read_text(encoding="utf-8"))
    raw["corpus"] = {"documents": str(SEEDED / "corpus"), "qa": str(SEEDED / "qa.jsonl")}
    return dict(raw)


# ------------------------------------------------------------ the §3.4 cells


def test_a_lab_spec_takes_the_target_defaults() -> None:
    spec = RunSpec.model_validate(_lab())
    assert spec.pipeline is None and spec.index is None
    assert spec.ingest.chunker is None
    assert spec.ingest.filters == ()  # the target sees the corpus as loaded
    assert spec.ingest.max_filter_drop_rate == 0.5  # as today, applied when filters are set
    assert spec.suites is not None
    assert spec.suites.retrieval is not None
    assert spec.suites.retrieval.k_values == (1, 3, 5, 10)
    assert spec.suites.retrieval.rerank_lift is False
    assert spec.suites.security is not None
    assert spec.suites.security.defenses == ("none",)
    assert spec.suites.privacy is not None
    assert spec.suites.privacy.defenses == ("none", "pii_filter")  # both arms run
    assert spec.target is not None and spec.target.concurrency == 1
    assert spec.target.timeout_s == 300.0 and spec.target.build_timeout_s is None


def test_a_lab_spec_keeps_what_it_lists() -> None:
    raw = _lab(ingest={"filters": ["dedup"], "max_filter_drop_rate": 0.9})
    raw["suites"]["retrieval"] = {"k_values": [1, 2], "rerank_lift": True}
    raw["suites"]["security"] = {"defenses": ["none", "prompt_isolation"]}
    spec = RunSpec.model_validate(raw)
    assert spec.ingest.filters == ("dedup",) and spec.ingest.max_filter_drop_rate == 0.9
    assert spec.suites is not None and spec.suites.retrieval is not None
    assert spec.suites.retrieval.k_values == (1, 2) and spec.suites.retrieval.rerank_lift
    assert spec.suites.security is not None
    assert spec.suites.security.defenses == ("none", "prompt_isolation")


def test_k_values_are_not_checked_against_a_retriever_a_target_does_not_have() -> None:
    raw = _lab()
    raw["suites"]["retrieval"] = {"k_values": [50]}
    assert RunSpec.model_validate(raw).suites is not None


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("pipeline", _managed()["pipeline"], PIPELINE_WITH_TARGET),
        ("index", {"store": "faiss"}, INDEX_WITH_TARGET),
        ("ingest", {"chunker": {"type": "fixed"}}, CHUNKER_WITH_TARGET),
    ],
)
def test_crucibles_own_pipeline_keys_are_refused_with_a_target(
    key: str, value: Any, message: str
) -> None:
    with pytest.raises(ValidationError) as caught:
        RunSpec.model_validate(_lab(**{key: value}))
    assert message in str(caught.value)


def test_a_target_spec_must_keep_the_none_arm() -> None:
    raw = _lab()
    raw["suites"]["security"] = {"defenses": ["prompt_isolation"]}
    with pytest.raises(ValidationError) as caught:
        RunSpec.model_validate(raw)
    assert NO_NONE_ARM in str(caught.value)


@pytest.mark.parametrize(
    "key", ["answer", "url", "method", "headers", "params", "body", "response", "retries"]
)
def test_t4_keys_are_refused_by_name(key: str) -> None:
    raw = _lab()
    raw["target"] = {"build": "x.py:build", key: "x"}
    with pytest.raises(
        ValidationError, match=f"target.{key}: .* arrives in a later version of rag-crucible"
    ):
        RunSpec.model_validate(raw)


def test_an_answer_only_target_is_refused_as_t4s() -> None:
    raw = _lab()
    raw["target"] = {"answer": "my_app.service:answer"}
    with pytest.raises(ValidationError, match="arrives in a later version of rag-crucible"):
        RunSpec.model_validate(raw)


def test_allow_installed_is_no_key_any_more() -> None:
    """A3 dropped it: a spec naming it is refused as any unknown key is."""
    raw = _lab()
    raw["target"] = {"build": "x.py:build", "allow_installed": True}
    with pytest.raises(ValidationError, match="allow_installed"):
        RunSpec.model_validate(raw)


def test_declared_http_statuses_are_refused_until_http_targets() -> None:
    raw = _lab()
    raw["target"] = {"build": "x.py:build", "refusals": {"status": [403]}}
    with pytest.raises(
        ValidationError, match="HTTP targets arrive in a later version of rag-crucible"
    ):
        RunSpec.model_validate(raw)
    raw["target"] = {
        "build": "x.py:build",
        "refusals": {"exceptions": ["my_app.Blocked"], "answers": ["No."]},
    }
    target = RunSpec.model_validate(raw).target
    assert target is not None and target.refusals is not None
    assert target.refusals.exceptions == ("my_app.Blocked",)


def test_target_kind_managed_is_not_a_spelling() -> None:
    """Absence is the only spelling of a managed run, so one run has one hash."""
    raw = _managed()
    raw["target"] = {"kind": "managed"}
    with pytest.raises(ValidationError):
        RunSpec.model_validate(raw)


def test_a_managed_spec_still_requires_its_pipeline() -> None:
    raw = _managed()
    del raw["pipeline"]
    with pytest.raises(ValidationError, match="pipeline\n  Field required"):
        RunSpec.model_validate(raw)
    raw = _managed()
    raw["pipeline"] = None
    with pytest.raises(ValidationError, match="pipeline is required"):
        RunSpec.model_validate(raw)
    raw = _managed()
    raw["index"] = None
    with pytest.raises(ValidationError, match="index is required"):
        RunSpec.model_validate(raw)


def test_the_managed_accessors_raise_for_a_target_spec() -> None:
    spec = RunSpec.model_validate(_lab())
    for accessor in ("managed_pipeline", "managed_index", "managed_chunker"):
        with pytest.raises(ValueError, match="target"):
            getattr(spec, accessor)
    with pytest.raises(ValueError, match="target"):
        spec.ingest_fingerprint()
    managed = RunSpec.model_validate(_managed())
    assert managed.managed_pipeline is managed.pipeline
    assert managed.managed_index is managed.index
    assert managed.managed_chunker is managed.ingest.chunker


# --------------------------------------------------------- canonical identity


def test_a_managed_specs_canonical_json_has_no_target_key() -> None:
    spec = RunSpec.model_validate(_managed())
    assert "target" not in json.loads(spec.canonical_json())
    assert "target" not in spec.model_dump(mode="json")


def test_a_lab_spec_round_trips_through_its_canonical_json() -> None:
    spec = RunSpec.model_validate(_lab())
    canonical = json.loads(spec.canonical_json())
    # Target defaults are resolved before validation, so they are written out.
    assert canonical["pipeline"] is None and canonical["index"] is None
    assert canonical["ingest"]["chunker"] is None and canonical["ingest"]["filters"] == []
    assert canonical["target"]["build"] == "/abs/crucible_target.py:build"
    again = RunSpec.model_validate_json(spec.canonical_json())
    assert again == spec
    assert again.spec_hash() == spec.spec_hash()


def test_code_sha256_is_part_of_the_spec_hash() -> None:
    raw = _lab()
    raw["target"] = {"build": "x.py:build", "code_sha256": "a" * 64}
    other = _lab()
    other["target"] = {"build": "x.py:build", "code_sha256": "b" * 64}
    assert RunSpec.model_validate(raw).spec_hash() != RunSpec.model_validate(other).spec_hash()


def test_a_lab_spec_written_as_yaml_reads_back_with_load_spec(tmp_path: Path) -> None:
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "rag.py").write_text("raise SystemExit('never imported')\n")
    raw = _lab()
    raw["target"] = {
        "build": "app/rag.py:build",
        "app_dir": "app",
        "load": "app/rag.py:read_file",
    }
    path = tmp_path / "lab.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    spec = load_spec(path)
    assert spec.target is not None
    rag = (tmp_path / "app" / "rag.py").resolve()
    assert spec.target.build == f"{rag}:build"
    assert spec.target.load == f"{rag}:read_file"
    assert spec.target.app_dir == (tmp_path / "app").resolve()
    # A module ref is left as written: it is looked up, never resolved here.
    raw["target"] = {"build": "my_app.rag:build"}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    spec = load_spec(path)
    assert spec.target is not None and spec.target.build == "my_app.rag:build"
    # And the stored spec re-validates from its own canonical JSON.
    assert RunSpec.model_validate_json(spec.canonical_json()) == spec


def test_validation_reads_nothing_of_the_target(tmp_path: Path) -> None:
    sentinel = tmp_path / "imported"
    target = tmp_path / "evil.py"
    target.write_text(f"open({str(sentinel)!r}, 'w').write('x')\n", encoding="utf-8")
    raw = _lab()
    raw["target"] = {"build": f"{target}:build", "load": f"{target}:load"}
    path = tmp_path / "lab.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    load_spec(path)
    RunSpec.model_validate(raw)
    assert not sentinel.exists()


def test_a_relative_corpus_still_resolves_beside_a_target(tmp_path: Path) -> None:
    raw = _lab()
    raw["corpus"] = {"documents": "missing-folder", "qa": "qa.jsonl"}
    path = tmp_path / "lab.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(SpecError, match="missing-folder"):
        load_spec(path)
