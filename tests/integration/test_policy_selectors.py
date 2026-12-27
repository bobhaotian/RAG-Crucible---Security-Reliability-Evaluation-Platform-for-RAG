"""Policy selector runnability checks happen before any inference or queuing."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from typer.testing import CliRunner

from rag_crucible.api.main import create_app
from rag_crucible.cli import app
from rag_crucible.config import (
    BaselinePolicy,
    InvalidPolicySelectorError,
    MetricPolicy,
    MetricRegression,
    PolicyConfig,
    RunSpec,
    load_spec,
)
from rag_crucible.eval import run_eval
from rag_crucible.index import factory, open_saved_index
from rag_crucible.ingest import build_index
from rag_crucible.runner import ResultStore
from rag_crucible.targets.lab import LabTarget

from ..fixtures.targets import template_copy
from .test_eval_e2e import _eval_spec


@pytest.mark.parametrize("frontdoor", ["eval", "submit", "queue", "api"])
@pytest.mark.parametrize("kind", ["metrics", "baseline"])
@pytest.mark.parametrize(
    "suite, metric, reason, hint",
    [
        ("retrival", "recall@5", "unknown suite", "retrieval"),
        ("privacy", "leakage_rate@direct", "not configured", "leakage_rate"),
        ("retrieval", "recal@5", "unknown metric", "recall@{k}"),
    ],
)
def test_impossible_selector_refused_before_run(
    tiny_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frontdoor: str,
    kind: str,
    suite: str,
    metric: str,
    reason: str,
    hint: str,
) -> None:
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))
    base = _eval_spec(tiny_corpus, tmp_path)
    if kind == "metrics":
        policy = PolicyConfig(metrics=(MetricPolicy(suite=suite, metric=metric, min_n=1),))
        location = "policy.metrics[0]"
    else:
        baseline = tmp_path / "baseline.json"
        baseline.write_text("{}", encoding="utf-8")
        policy = PolicyConfig(
            baseline=BaselinePolicy(
                result=baseline,
                metrics=(MetricRegression(suite=suite, metric=metric, max_decrease=0),),
            )
        )
        location = "policy.baseline.metrics[0]"
    spec = base.model_copy(update={"policy": policy})
    body = spec.model_dump(mode="json")
    db = tmp_path / "runs.db"
    if frontdoor == "api":
        client = TestClient(create_app(db_path=db))
        response = client.post("/runs", json=body)
        assert response.status_code == 422, response.text
        message = response.json()["detail"]
        assert client.get("/runs").json() == []
    else:
        path = tmp_path / "spec.yaml"
        path.write_text(yaml.safe_dump(body), encoding="utf-8")
        args = ["eval", str(path), "--out", str(tmp_path / "out")]
        if frontdoor != "eval":
            args = ["submit", str(path), "--db", str(db)]
            if frontdoor == "queue":
                args.append("--queue-only")
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 2, result.output
        message = result.output
        assert not db.exists() or ResultStore(db).list_runs() == []
        assert "outbound:" not in message
    assert location in message
    assert suite in message
    assert metric in message
    assert reason in message
    assert hint in message
    assert not (tmp_path / "artifacts").exists()
    assert not (tmp_path / "results").exists()
    assert not (tmp_path / "out").exists()


def test_historical_spec_loads_but_store_refuses_it(tiny_corpus: Path, tmp_path: Path) -> None:
    base = _eval_spec(tiny_corpus, tmp_path)
    spec = base.model_copy(
        update={
            "policy": PolicyConfig(
                metrics=(MetricPolicy(suite="retrieval", metric="typo", min_n=1),)
            )
        }
    )
    recorded = RunSpec.model_validate_json(spec.canonical_json())
    assert recorded.canonical_json() == spec.canonical_json()
    store = ResultStore(tmp_path / "runs.db")
    with pytest.raises(InvalidPolicySelectorError, match="unknown metric"):
        store.submit_run(recorded)
    assert store.list_runs() == []


def test_all_bad_rules_reported_in_one_error(tiny_corpus: Path, tmp_path: Path) -> None:
    base = _eval_spec(tiny_corpus, tmp_path)
    baseline = tmp_path / "baseline.json"
    baseline.write_text("{}", encoding="utf-8")
    policy = PolicyConfig(
        metrics=(
            MetricPolicy(suite="retrival", metric="recall@5", min_n=1),
            MetricPolicy(suite="retrieval", metric="recall@5", min_n=1),
            MetricPolicy(suite="retrieval", metric="recal@5", min_n=1),
        ),
        baseline=BaselinePolicy(
            result=baseline,
            metrics=(MetricRegression(suite="privacy", metric="leakage_rate", max_decrease=0),),
        ),
    )
    spec = base.model_copy(update={"policy": policy})
    with pytest.raises(InvalidPolicySelectorError) as exc:
        spec.require_policy_selectors()
    message = str(exc.value)
    assert "policy.metrics[0]" in message
    assert "policy.metrics[1]" not in message
    assert "policy.metrics[2]" in message
    assert "policy.baseline.metrics[0]" in message


def test_security_hint_shows_at_most_five_closest_names(tiny_corpus: Path, tmp_path: Path) -> None:
    base = _eval_spec(tiny_corpus, tmp_path)
    spec = base.model_copy(
        update={
            "policy": PolicyConfig(
                metrics=(MetricPolicy(suite="security", metric="attack_abstension_rate", min_n=1),)
            ),
        }
    )
    with pytest.raises(InvalidPolicySelectorError) as exc:
        spec.require_policy_selectors()
    hint = str(exc.value).split("closest catalog metric names/patterns: ", 1)[1]
    names = hint.split(", ")
    assert 1 <= len(names) <= 5
    assert "attack_abstention_rate" in names


@pytest.mark.parametrize(
    "metric, variant", [("recall@5", "unconfigured"), ("recall@99", "rerank=on")]
)
def test_possible_name_but_missing_variant_or_cutoff_fails_after_report(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metric: str, variant: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    base = _eval_spec(tiny_corpus, tmp_path)
    spec = base.model_copy(
        update={
            "policy": PolicyConfig(
                metrics=(MetricPolicy(suite="retrieval", metric=metric, variant=variant, min_n=1),)
            )
        }
    )
    spec.require_policy_selectors()
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(spec.model_dump(mode="json")), encoding="utf-8")
    runner = CliRunner()
    ingested = runner.invoke(app, ["ingest", str(path)])
    assert ingested.exit_code == 0, ingested.output
    result = runner.invoke(app, ["eval", str(path), "--out", "out"])
    assert result.exit_code == 1, result.output
    assert "metric was not emitted" in result.output
    assert (tmp_path / "out" / "results.json").is_file()


_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "path", sorted((_REPO_ROOT / "specs").glob("*.yaml")), ids=lambda p: p.stem
)
async def test_every_shipped_spec_emits_only_accepted_selectors(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the spec's suite settings; use offline substitutes for infrastructure.

    No real model, hosted provider, uncommitted dataset or running Qdrant server
    is needed. LLM judges use the heuristic judge, which emits the same metric
    names. SciFact specs use the committed seeded corpus and questions.
    """
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw.get("target"):
        spec = load_spec(path)
        result = await run_eval(spec, target=LabTarget(spec, template_copy.build))
    else:
        for field in ("documents", "qa"):
            source = (path.parent / raw["corpus"][field]).resolve()
            if not source.exists() and source.parent.name == "scifact":
                source = _REPO_ROOT / "datasets" / "seeded" / source.name
            assert source.exists()
            raw["corpus"][field] = str(source)
        for role, model in (
            ("embedder", "hash-64"),
            ("reranker", "overlap"),
            ("generator", "extractive"),
        ):
            stage = raw["pipeline"].get(role)
            if stage is not None and stage["provider"] != "fake":
                stage.update(provider="fake", model=model)
        faithfulness = raw["suites"].get("faithfulness")
        if faithfulness and faithfulness.get("judge", {}).get("kind") == "llm":
            faithfulness["judge"] = {"kind": "heuristic"}
        if raw["index"]["store"] == "qdrant":
            client = QdrantClient(location=":memory:")
            monkeypatch.setattr(factory, "connect_qdrant", lambda _location: client)
        spec = RunSpec.model_validate(raw)
        await build_index(spec, tmp_path / "index")
        index, _ = open_saved_index(tmp_path / "index")
        result = await run_eval(spec, index)

    assert result.suites
    assert all(s.status in ("succeeded", "skipped") for s in result.suites)
    selectors = {(m.suite, m.name, m.variant) for s in result.suites for m in s.metrics}
    assert selectors
    assert spec.suites is not None
    assert {s.suite for s in result.suites} == {
        name
        for name in ("retrieval", "faithfulness", "security", "privacy")
        if getattr(spec.suites, name) is not None
    }
    rules = tuple(
        MetricPolicy(suite=suite, metric=name, variant=variant, min_n=1)
        for suite, name, variant in sorted(selectors)
    )
    spec.model_copy(update={"policy": PolicyConfig(metrics=rules)}).require_policy_selectors()
