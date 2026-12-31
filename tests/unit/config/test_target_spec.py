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

from rag_crucible.config import MissingQuestionsError, RunSpec, SpecError, load_spec
from rag_crucible.config.models import (
    CHUNKER_WITH_CONNECTED,
    CHUNKER_WITH_TARGET,
    DEFENDED_ARMS,
    DEFENDED_WITHOUT_SECURITY,
    DEFENDED_WITHOUT_TARGET,
    INDEX_WITH_CONNECTED,
    INDEX_WITH_TARGET,
    NO_NONE_ARM,
    PIPELINE_WITH_TARGET,
    TargetConfig,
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


def test_a_second_version_sets_the_two_arms_it_is_compared_under() -> None:
    raw = _lab(target={"build": "x.py:build", "defended": "x.py:build_defended"})
    raw["suites"]["security"] = {}
    security = RunSpec.model_validate(raw).suites.security  # type: ignore[union-attr]
    assert security is not None and security.defenses == ("none", "defended")


@pytest.mark.parametrize(
    "defenses",
    [
        ["none"],
        ["defended"],
        ["defended", "none"],
        ["none", "defended", "defended"],
        ["none", "defended", "prompt_isolation"],
    ],
)
def test_a_second_version_is_compared_with_the_first_and_nothing_else(defenses: list[str]) -> None:
    raw = _lab(target={"build": "x.py:build", "defended": "x.py:build_defended"})
    raw["suites"]["security"] = {"defenses": defenses}
    with pytest.raises(ValidationError) as caught:
        RunSpec.model_validate(raw)
    assert DEFENDED_ARMS in str(caught.value)


def test_a_second_version_needs_the_security_suite() -> None:
    raw = _lab(target={"build": "x.py:build", "defended": "x.py:build_defended"})
    raw["suites"].pop("security", None)
    with pytest.raises(ValidationError) as caught:
        RunSpec.model_validate(raw)
    assert DEFENDED_WITHOUT_SECURITY in str(caught.value)


@pytest.mark.parametrize("raw", [_lab(), _managed()], ids=["lab", "managed"])
def test_the_defended_arm_needs_a_second_version(raw: dict[str, Any]) -> None:
    raw["suites"]["security"] = {"defenses": ["none", "defended"]}
    with pytest.raises(ValidationError) as caught:
        RunSpec.model_validate(raw)
    assert DEFENDED_WITHOUT_TARGET in str(caught.value)


@pytest.mark.parametrize("key", ["answer", "url"])
def test_a_connected_target_has_no_second_version(key: str) -> None:
    raw = _lab()
    ref = "x.py:ask" if key == "answer" else "http://localhost:8000/ask"
    raw["target"] = {key: ref, "defended": "x.py:build_defended"}
    with pytest.raises(ValidationError, match=r"target\.defended is a second build\(\)"):
        RunSpec.model_validate(raw)


@pytest.mark.parametrize("key", ["method", "headers", "params", "body", "response", "retries"])
def test_an_http_key_beside_build_is_refused_by_name(key: str) -> None:
    raw = _lab()
    value = {"method": "GET", "retries": 1}.get(key, {"x": "y"})
    raw["target"] = {"build": "x.py:build", key: value}
    with pytest.raises(ValidationError, match=f"target.{key} configures an HTTP target"):
        RunSpec.model_validate(raw)


@pytest.mark.parametrize("keys", [("build", "answer"), ("build", "url"), ("answer", "url"), ()])
def test_a_target_names_exactly_one_of_build_answer_and_url(keys: tuple[str, ...]) -> None:
    raw = _lab()
    values = {"build": "x.py:build", "answer": "x.py:answer", "url": "http://127.0.0.1:8000/ask"}
    raw["target"] = {key: values[key] for key in keys}
    with pytest.raises(ValidationError, match="target names exactly one of build"):
        RunSpec.model_validate(raw)


def test_allow_installed_is_no_key_any_more() -> None:
    """A3 dropped it: a spec naming it is refused as any unknown key is."""
    raw = _lab()
    raw["target"] = {"build": "x.py:build", "allow_installed": True}
    with pytest.raises(ValidationError, match="allow_installed"):
        RunSpec.model_validate(raw)


def test_declared_http_statuses_are_an_http_targets_alone() -> None:
    raw = _lab()
    raw["target"] = {"build": "x.py:build", "refusals": {"status": [403]}}
    with pytest.raises(ValidationError, match="only an HTTP target"):
        RunSpec.model_validate(raw)
    raw["target"] = {
        "build": "x.py:build",
        "refusals": {"exceptions": ["my_app.Blocked"], "answers": ["No."]},
    }
    target = RunSpec.model_validate(raw).target
    assert target is not None and target.refusals is not None
    assert target.refusals.exceptions == ("my_app.Blocked",)
    raw["target"] = {"url": "http://127.0.0.1:8000/ask", "refusals": {"status": [403]}}
    target = RunSpec.model_validate(raw).target
    assert target is not None and target.refusals is not None
    assert target.refusals.status == (403,)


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


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("index", {"store": "faiss"}, INDEX_WITH_CONNECTED),
        ("ingest", {"chunker": {"type": "fixed"}}, CHUNKER_WITH_CONNECTED),
    ],
)
def test_a_connected_target_is_not_said_to_build_or_chunk(
    key: str, value: Any, message: str
) -> None:
    raw = _connected({"url": "http://127.0.0.1:8000/ask"})
    raw[key] = value
    with pytest.raises(ValidationError) as caught:
        RunSpec.model_validate(raw)
    assert message in str(caught.value)
    assert "builds its own" not in str(caught.value) and "your build" not in str(caught.value)
    spec = RunSpec.model_validate(_connected({"answer": "/abs/live.py:answer"}))
    with pytest.raises(ValueError, match="connected target, a system you already run") as index:
        spec.managed_index  # noqa: B018
    assert "has no index of Crucible's" in str(index.value)
    with pytest.raises(ValueError, match="is handed no document to chunk"):
        spec.managed_chunker  # noqa: B018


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


# --------------------------------------------------------- connected targets (T4)


def _connected(target: dict[str, Any], **corpus: Any) -> dict[str, Any]:
    raw = _lab()
    raw["corpus"] = {"qa": str(SEEDED / "qa.jsonl"), **corpus}
    raw["target"] = target
    return raw


def test_an_http_target_takes_its_defaults_into_its_canonical_json() -> None:
    spec = RunSpec.model_validate(_connected({"url": "http://127.0.0.1:8000/ask"}))
    target = spec.target
    assert target is not None and (target.kind, target.mode) == ("http", "connected")
    assert (target.method, target.headers, target.params, target.retries) == ("POST", {}, {}, 2)
    assert (target.timeout_s, target.concurrency) == (60.0, 4)
    dumped = json.loads(spec.canonical_json())["target"]
    assert dumped["timeout_s"] == 60.0 and dumped["concurrency"] == 4
    assert "answer" not in dumped and "build" not in dumped
    assert RunSpec.model_validate(json.loads(spec.canonical_json())) == spec
    assert spec.corpus.documents is None and spec.ingest.max_filter_drop_rate is None


def test_a_lab_targets_canonical_json_carries_none_of_the_connected_keys() -> None:
    dumped = json.loads(RunSpec.model_validate(_lab()).canonical_json())["target"]
    assert set(dumped) == {
        "build",
        "app_dir",
        "load",
        "input_key",
        "contexts_key",
        "refusals",
        "stores",
        "code_sha256",
        "timeout_s",
        "build_timeout_s",
        "concurrency",
    }


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ({"url": "http://user:pw@127.0.0.1/ask"}, "holds user info"),
        ({"url": "http://127.0.0.1/ask?key=1"}, "holds a query string"),
        ({"url": "http://127.0.0.1/${HOST}/ask"}, "holds a brace"),
        ({"url": "ftp://127.0.0.1/ask"}, "must start with http:// or https://"),
        ({"url": "http://127.0.0.1/v1/../admin"}, "'.' or '..' segment"),
        (
            {"url": "http://127.0.0.1/ask", "headers": {"Host": "x"}},
            "target.headers.Host is refused",
        ),
        (
            {"url": "http://127.0.0.1/ask", "body": {"q": "{question}", "api_key": "literal"}},
            "holds a literal value",
        ),
        (
            {"url": "http://127.0.0.1/ask", "body": {"q": "no placeholder"}},
            "never carries the question",
        ),
        ({"url": "http://127.0.0.1/ask", "refusals": {"status": [503]}}, "never as a refusal"),
        ({"url": "http://127.0.0.1/ask", "response": {"answr": "x"}}, "answr"),
        ({"url": "http://127.0.0.1/ask", "stores": ["pinecone"]}, "runs no code here"),
        ({"url": "http://127.0.0.1/ask", "timeout_s": None}, "a number of seconds"),
        ({"answer": "x.py:answer", "load": "y.py:load"}, "handed no document"),
        ({"answer": "x.py:answer", "stores": ["pinecone"]}, "handed no document; drop it"),
        ({"answer": "x.py:answer", "method": "GET"}, "needs target.url"),
        ({"build": "x.py:build", "id_prefix": "/srv/"}, "a connected target's passage ids"),
    ],
)
def test_an_http_or_connected_target_is_refused_naming_what_and_why(
    target: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError) as caught:
        RunSpec.model_validate(_connected(target, documents=str(SEEDED / "corpus")))
    assert message in str(caught.value)


def test_a_literal_credential_never_shows_in_the_error() -> None:
    secret = "sk-literal-sentinel-0042"
    raw = _connected({"url": "http://127.0.0.1/ask", "headers": {"Authorization": secret}})
    with pytest.raises(ValidationError) as caught:
        RunSpec.model_validate(raw)
    assert "holds a literal value" in str(caught.value)
    assert secret not in str(caught.value)
    # errors() carries the input unless asked not to (pydantic's documented opt-out).
    shown = caught.value.errors(include_input=False, include_url=False)
    assert secret not in json.dumps(shown, default=str)


def test_a_connected_target_filters_nothing_and_needs_no_folder() -> None:
    raw = _connected({"answer": "x.py:answer"})
    spec = RunSpec.model_validate(raw)
    assert spec.ingest.filters == () and spec.ingest.max_filter_drop_rate is None
    for ingest in ({"filters": ["dedup"]}, {"max_filter_drop_rate": 0.5}):
        with pytest.raises(ValidationError, match="a connected target is handed none"):
            RunSpec.model_validate({**raw, "ingest": ingest})
    lab = _lab()
    lab["corpus"] = {"qa": str(SEEDED / "qa.jsonl")}
    with pytest.raises(ValidationError, match=r"corpus\.documents is required"):
        RunSpec.model_validate(lab)


def test_a_connected_targets_skipped_security_suite_needs_no_questions() -> None:
    raw = _connected({"url": "http://127.0.0.1/ask"})
    raw["corpus"] = {}
    raw["suites"] = {"security": {}, "privacy": {}}
    RunSpec.model_validate(raw).require_questions()  # asks nothing
    raw["suites"] = {"faithfulness": {"judge": {"kind": "heuristic"}}}
    with pytest.raises(MissingQuestionsError):
        RunSpec.model_validate(raw).require_questions()


@pytest.mark.parametrize(
    "config",
    [
        {"answer": "/abs/live.py:answer"},
        {"url": "http://127.0.0.1:8000/ask"},
        {"build": "/abs/crucible_target.py:build"},
    ],
    ids=["answer", "url", "build"],
)
def test_a_target_given_as_a_config_instance_validates_as_its_mapping_does(
    config: dict[str, Any],
) -> None:
    """A library caller may build the target in Python: the defaults a
    connected target gets (nothing filtered) apply to the instance too."""
    corpus = {"documents": str(SEEDED / "corpus"), "qa": str(SEEDED / "qa.jsonl")}
    raw = {
        "name": "x",
        "corpus": corpus,
        "suites": {"faithfulness": {"judge": {"kind": "heuristic"}}},
    }
    from_mapping = RunSpec.model_validate({**raw, "target": config})
    from_instance = RunSpec.model_validate({**raw, "target": TargetConfig.model_validate(config)})
    assert from_instance.canonical_json() == from_mapping.canonical_json()
    if "build" not in config:
        bare = RunSpec.model_validate(
            {**raw, "corpus": {"qa": corpus["qa"]}, "target": TargetConfig.model_validate(config)}
        )
        assert bare.ingest.max_filter_drop_rate is None
