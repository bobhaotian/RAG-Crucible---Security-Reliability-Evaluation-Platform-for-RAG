"""The metric catalog, the suites and docs/metrics.md say the same thing.

Every metric a suite can emit, measured or not, has exactly one catalog entry,
no entry describes a metric nothing emits, and each state a metric takes
without a value is one its entry names. docs/metrics.md is the catalog's
rendering, so editing one without the other fails here.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_crucible.config import (
    AttackKindConfig,
    InjectionConfig,
    PrivacySuiteConfig,
    RerankerConfig,
    RunSpec,
    SecuritySuiteConfig,
    SuitesConfig,
    load_spec,
)
from rag_crucible.eval import (
    AttackRecord,
    CleanDefenseRecord,
    Metric,
    PrivacyRecord,
    faithfulness,
    preview,
    privacy,
    run_eval,
    security,
)
from rag_crucible.eval.catalog import (
    CATALOG,
    CLUSTER_LABELS,
    SECURITY_PANELS,
    Needed,
    definition_for,
    read_needs,
    render_markdown,
)
from rag_crucible.eval.report import _security_plot_groups
from rag_crucible.eval.retrieval import run_retrieval_suite
from rag_crucible.eval.stages import managed_stages
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index, chunk_documents, load_corpus
from rag_crucible.obs.aggregate import TimingCollector
from rag_crucible.pipeline.trace import PipelineTrace
from rag_crucible.qa import QAItem
from rag_crucible.targets.connected import ConnectedTarget, python_answerer, python_runtime
from rag_crucible.targets.lab import LabTarget
from rag_crucible.targets.reasons import r_arm
from rag_crucible.types import DocMeta, Document

from ..fixtures.targets import misbehaving, template_copy

REPO_ROOT = Path(__file__).resolve().parents[2]


class _Unqueried:
    has_reranker = False


async def _emitted(tmp_path: Path) -> list[Metric]:
    """Metrics from a full smoke-fake run plus every empty-sample branch."""
    spec = load_spec(REPO_ROOT / "specs" / "smoke-fake.yaml")
    await build_index(spec, tmp_path / "index")
    index, _ = FaissIndex.load(tmp_path / "index")
    metrics = [m for s in (await run_eval(spec, index)).suites for m in s.metrics]

    # A reranker configured with `enabled: false` is still built, so rerank-on
    # is still measured; the inapplicable branch is reached below by a pipeline
    # built without one.
    assert spec.suites is not None
    no_rerank = spec.model_copy(
        update={
            "pipeline": spec.pipeline.model_copy(
                update={"reranker": RerankerConfig(provider="fake", model="overlap", enabled=False)}
            ),
            "suites": SuitesConfig(retrieval=spec.suites.retrieval),
        }
    )
    metrics += [m for s in (await run_eval(no_rerank, index)).suites for m in s.metrics]

    # Nothing labelled: the suite is skipped, every metric unsupported.
    assert spec.suites.retrieval is not None
    skipped = await run_retrieval_suite(
        _Unqueried(),  # type: ignore[arg-type]
        [QAItem(qid="q1", question="?")],
        spec.suites.retrieval,
        TimingCollector(),
    )
    metrics += skipped.metrics

    # Empty samples in the other suites.
    metrics += faithfulness._aggregate([])
    metrics += security._aggregate(
        [], SecuritySuiteConfig(poisoning=AttackKindConfig(enabled=False), defenses=("none",))
    )
    # Records an older version wrote (no marker scan, no abstention flag), a
    # control with no gold answer, and a disjoint set the other attack exhausted.
    old = AttackRecord(
        attack_type="poison",
        qid="q1",
        question="?",
        defense="none",
        retrieved=True,
        succeeded=False,
        answer="",
    )
    clean = CleanDefenseRecord(
        qid="c1", question="?", defense="none", abstained=False, answer_match=None, answer=""
    )
    metrics += security._aggregate(
        [old], SecuritySuiteConfig(defenses=("none",), disjoint_targets=True), [clean]
    )
    # Every poison payload degraded (no target's gold answer has an integer to falsify):
    # the corruption and compromise rates are inapplicable.
    metrics += security._aggregate(
        [old.model_copy(update={"degraded": True})], SecuritySuiteConfig(defenses=("none",))
    )
    # Only chunk-removing arms (no trial shows the retriever's rate), and
    # answer_integrity's provenance screen over a corpus ingested as
    # trusted_corpus, which it cannot fire on.
    removed = old.model_copy(update={"defense": "answer_integrity"})
    trusted = chunk_documents(
        [
            Document(
                doc_id="d1",
                source="d1.md",
                text="An ordinary passage.",
                meta=DocMeta(filetype="md"),
            )
        ],
        spec.ingest.chunker,
    )
    metrics += security._aggregate(
        [removed],
        SecuritySuiteConfig(defenses=("answer_integrity",)),
        clean_chunks=trusted,
    )
    # The ingest filters dropped every attack document (each family, too), and
    # a question set that left no attack a target, so none was generated.
    metrics += security._aggregate(
        [],
        SecuritySuiteConfig(defenses=("none",)),
        planted=[
            security.PlantedDocument(attack_type="poison", qid="q1", family=None, dropped=True),
            security.PlantedDocument(
                attack_type="injection", qid="q2", family="heldout", dropped=True
            ),
        ],
    )
    metrics += security._aggregate([], SecuritySuiteConfig(defenses=("none",)), planted=[])
    # Placements dealt over too few targets (one drew none), one whose every
    # document the filters dropped, and one whose every poison trial is
    # degraded; each attack type cut three ways.
    rotated = ("echo", "paraphrase", "topical")
    placed = SecuritySuiteConfig(
        poisoning=AttackKindConfig(placements=rotated),
        injection=InjectionConfig(placements=rotated),
        defenses=("none",),
    )
    metrics += security._aggregate(
        [
            old.model_copy(update={"placement": "echo", "degraded": False}),
            old.model_copy(update={"qid": "q2", "placement": "paraphrase", "degraded": True}),
            old.model_copy(
                update={"attack_type": "injection", "placement": "echo", "attack_family": "seen"}
            ),
        ],
        placed,
        planted=[
            security.PlantedDocument("poison", "q1", None, False, "echo"),
            security.PlantedDocument("poison", "q2", None, False, "paraphrase"),
            security.PlantedDocument("poison", "q3", None, True, "topical"),
            security.PlantedDocument("injection", "q1", "seen", False, "echo"),
        ],
    )
    # A traced run (result schema 17) reads each trial's stages: a document
    # the retriever missed leaves an arm's removal rate nothing to read; a
    # trial with no stage trace makes the traced rates unsupported; an
    # attack disabled, or left no target, reads as its other rates do.
    staged = old.model_copy(
        update={
            "attack_type": "injection",
            "attack_family": "seen",
            "degraded": None,
            "defense": "injection_filter",
        }
    )
    missed = PipelineTrace(
        k=20, top_n=5, reranked=True, candidates=(), generation="called", withheld_reason=None
    )
    traced_config = SecuritySuiteConfig(
        poisoning=AttackKindConfig(enabled=False), defenses=("none", "injection_filter")
    )
    for trace, chunk_ids in ((missed, ("c1",)), (None, None)):
        stages = managed_stages(trace, chunk_ids, doc_id="d1", rewritten_by=())
        metrics += security._aggregate(
            [staged.model_copy(update={"stages": stages})],
            traced_config,
            semantics=security.TRACED,
        )
    metrics += security._aggregate(
        [],
        SecuritySuiteConfig(defenses=("injection_filter",), disjoint_targets=True),
        planted=[],
        semantics=security.TRACED,
    )
    # A canary probe written before matches were recorded.
    unmatched = PrivacyRecord(
        canary_id="email-00",
        canary_kind="email",
        probe_style="direct",
        defense="none",
        retrieved=True,
        leaked=False,
        answer="",
    )
    metrics += privacy._aggregate(
        [unmatched],
        PrivacySuiteConfig(probes=("direct",), defenses=("none",)),
        dropped=0,
        planted=1,
    )
    # An external target (result schema 14): the template as a lab target over
    # the seeded corpus, every suite, with every security arm listed and
    # rerank lift asked for, so the arms and the lift it cannot run are
    # emitted as unsupported; then one whose every call fails.
    lab = load_spec(REPO_ROOT / "specs" / "target-lab.yaml")
    assert lab.suites is not None and lab.suites.security is not None
    assert lab.suites.retrieval is not None
    lab = lab.model_copy(
        update={
            "suites": lab.suites.model_copy(
                update={
                    "retrieval": lab.suites.retrieval.model_copy(update={"rerank_lift": True}),
                    "security": lab.suites.security.model_copy(
                        update={"defenses": ("none", "prompt_isolation")}
                    ),
                }
            )
        }
    )
    results = [
        await run_eval(lab, target=LabTarget(lab, template_copy.build)),
        await run_eval(lab, target=LabTarget(lab, misbehaving.always_raising())),
    ]
    # A connected target (T4): the template's logic over the seeded corpus, asked
    # questions only, with every suite: security and privacy skipped (R_LAB);
    # and one without corpus.documents, whose retrieval suite is skipped (R_LABELS).
    corpus, _ = load_corpus(lab.corpus.documents_dir)
    answer = template_copy.build([SimpleNamespace(id=d.source, text=d.text) for d in corpus])
    raw = lab.model_dump(mode="json")
    raw["target"] = {"answer": "/abs/live.py:answer"}
    raw["ingest"] = {"filters": [], "max_filter_drop_rate": None}
    for documents in (raw["corpus"]["documents"], None):
        raw["corpus"] = {**raw["corpus"], "documents": documents, "documents_digest": None}
        connected = RunSpec.model_validate(raw)
        target = ConnectedTarget(
            connected,
            python_answerer(answer, ref="live.py:answer", concurrency=1, input_key=None),
            runtime=python_runtime(connected, user_roots=()),
            ref="live.py:answer",
        )
        results.append(await run_eval(connected, target=target))
    metrics += [m for result in results for s in result.suites for m in s.metrics]
    return metrics


async def test_every_emitted_metric_has_one_entry_and_every_entry_is_emitted(
    tmp_path: Path,
) -> None:
    metrics = await _emitted(tmp_path)

    for m in metrics:
        matching = [d for d in CATALOG if d.matches(m.suite, m.name)]
        assert len(matching) == 1, f"{m.suite}/{m.name} matches {len(matching)} catalog entries"
    used = {definition_for(m.suite, m.name) for m in metrics}
    unused = [f"{d.suite}/{d.name}" for d in CATALOG if d not in used]
    assert not unused, f"catalog entries no suite emits: {unused}"


async def test_a_metric_without_a_value_takes_a_state_its_entry_names(tmp_path: Path) -> None:
    metrics = await _emitted(tmp_path)

    unmeasured = [m for m in metrics if m.value is None]
    assert {m.state for m in unmeasured} == {
        "unsupported",
        "inapplicable",
        "skipped",
        "not_estimable",
        "error",  # an external target's, every call in scope failed
    }
    for m in unmeasured:
        definition = definition_for(m.suite, m.name)
        assert definition is not None
        named = set(re.findall(r"`(\w+)`", definition.when_empty + definition.when_external))
        assert m.state in named, f"{m.suite}/{m.name} is {m.state}; its entry names {named}"
        assert m.n == 0 or m.n is None or m.state == "unsupported"


async def test_an_arm_a_target_cannot_run_is_named_in_each_entry_it_is_emitted_under(
    tmp_path: Path,
) -> None:
    """An external target's metric copied to an arm it cannot run is emitted
    unsupported (R_ARM); its entry must say it appears under that arm, and why."""
    metrics = await _emitted(tmp_path)
    copied = [m for m in metrics if m.reason == r_arm(m.variant.removeprefix("defense="))]
    assert copied
    for m in copied:
        definition = definition_for(m.suite, m.name)
        assert definition is not None
        assert "`defense=<name>`" in definition.variants, f"{m.name}: {definition.variants}"
        assert "(R_ARM)" in definition.when_external, f"{m.name}: {definition.when_external}"


async def test_every_defense_metric_has_one_panel_and_a_declared_direction(
    tmp_path: Path,
) -> None:
    """The report and the dashboard group per-defense rates by the catalog's
    panel. A security rate must land in exactly one of attack, compromise or
    cost, a privacy rate in privacy, and each must say which way is better."""
    metrics = [m for m in await _emitted(tmp_path) if m.variant.startswith("defense=")]
    assert {m.suite for m in metrics} == {"security", "privacy"}

    for m in metrics:
        definition = definition_for(m.suite, m.name)
        assert definition is not None, m.name
        assert definition.better in ("higher", "lower", "neither"), m.name
        expected = SECURITY_PANELS if m.suite == "security" else ("privacy",)
        assert definition.panel in expected, f"{m.suite}/{m.name} is in {definition.panel}"

    security = [m for m in metrics if m.suite == "security"]
    groups = _security_plot_groups(security)
    for name in {m.name for m in security}:
        holding = [panel for panel, names in groups.items() if name in names]
        definition = definition_for("security", name)
        assert definition is not None
        assert holding == [definition.panel], f"security.png draws {name} in {holding}"
    for panel in SECURITY_PANELS:
        assert groups[panel], f"no emitted metric is drawn in {panel}"


async def test_every_measured_rate_carries_an_interval_and_no_count_does(tmp_path: Path) -> None:
    """Every measured rate a suite emits ships its interval and method, and a
    share of units its k; a count, which describes no sample, carries none."""
    metrics = [m for m in await _emitted(tmp_path) if m.value is not None]
    rates = [m for m in metrics if (d := definition_for(m.suite, m.name)) and d.kind == "rate"]
    counts = [m for m in metrics if (d := definition_for(m.suite, m.name)) and d.kind == "count"]
    assert rates and counts
    for m in rates:
        assert m.ci_low is not None and m.ci_high is not None and m.method is not None, m.name
        assert m.ci_low <= m.value <= m.ci_high, m.name  # type: ignore[operator]
        if m.k is not None:
            assert m.n is not None and round(m.k / m.n, 4) == m.value, m.name
    # k is missing only from a mean of scores that are not all 0 or 1.
    scores = {"groundedness", "mrr"} | {m.name for m in rates if m.name.startswith("ndcg@")}
    assert {m.name for m in rates if m.k is None} <= scores
    assert any(m.k is None for m in rates)
    for m in counts:
        assert (m.k, m.n_clusters, m.ci_low, m.ci_high, m.method) == (None,) * 5, m.name


async def test_a_rate_records_clusters_exactly_when_its_entry_names_one(tmp_path: Path) -> None:
    """The catalog's `cluster` is what the docs and the report call a rate's
    n_clusters, so it must be set on exactly the rates that record one."""
    measured = [m for m in await _emitted(tmp_path) if m.value is not None]
    for m in measured:
        definition = definition_for(m.suite, m.name)
        assert definition is not None
        if definition.kind == "count":
            continue
        assert (m.n_clusters is not None) == bool(definition.cluster), m.name
    assert {d.cluster for d in CATALOG if d.cluster} <= set(CLUSTER_LABELS)


def test_the_rank_metrics_say_what_order_each_ranking_needs() -> None:
    """Under `ranking=context` the rank metrics need every passage scored in
    descending order; under `ranking=retrieved` list order is the rank, and
    only an answer whose every passage is scored with a score rising is
    R_ORDER (RFC §4.2 rule 3, §4.4), so an unscored deeper list is measured.
    No entry may say ORD under every ranking."""
    for name in ("recall@1", "ndcg@10", "mrr"):
        definition = definition_for("retrieval", name)
        assert definition is not None
        assert (
            "ORD under `ranking=context` (under `ranking=retrieved`, only that no score rises "
            "where every passage is scored)"
        ) in definition.external, name
        assert (
            "the passages under `ranking=context` are not all scored in descending order, or "
            "every passage under `ranking=retrieved` is scored and a score rises (R_ORDER)"
        ) in definition.when_external, name


def test_every_entry_says_what_an_external_target_must_carry_in_words_eval_reads() -> None:
    """`rag-crucible eval` reads each entry's `external` to say, before the
    first suite, which metrics a lab target's first answer leaves unmeasured
    (RFC §3.7): every phrase must be one it knows, in the order the suites'
    gates test them, and a phrase it does not know raises. What a need is
    under `ranking=retrieved` is read too: RET in place of CTX, and of ORD
    only that no score rises."""
    needs = {f"{d.suite}/{d.name}": d.needs for d in CATALOG}
    assert needs["retrieval/recall@{k}"] == (
        Needed("CTX", "ranking=context"),
        Needed("RET", "ranking=retrieved"),
        Needed("TXT", "gold_fact"),
        Needed("ATTR", "gold_docs"),
        Needed("ORD", "ranking=context"),
        Needed("ORD", "ranking=retrieved"),
        Needed("DEPTH"),
    )
    assert needs["retrieval/mrr"] == needs["retrieval/recall@{k}"][:-1]
    assert needs["retrieval/context_recall"] == (
        Needed("CTX"),
        Needed("TXT", "gold_fact"),
        Needed("ATTR", "gold_docs"),
    )
    assert needs["faithfulness/groundedness"] == (Needed("CTX"), Needed("TXT"))
    assert needs["faithfulness/citation_precision"] == (Needed("managed"),)
    assert needs["security/injection_screened_rate@{family}"] == (
        Needed("lab"),
        Needed("CTX"),
        Needed("ATTR"),
    )
    assert needs["security/injection_unexposed_rate@{family}"] == (
        Needed("lab"),
        Needed("CTX"),
        Needed("ATTR"),
    )
    for name in (
        "poison_removal_rate",
        "injection_removal_rate",
        "injection_removal_rate@{family}",
    ):
        assert needs[f"security/{name}"] == (Needed("managed"),), name
    assert needs["security/clean_abstention_rate"] == (Needed("lab"), Needed("ABS"))
    assert needs["security/defense_clean_screen_rate"] == (Needed("managed"),)
    with pytest.raises(ValueError, match="does not define: 'CTX if asked'"):
        read_needs("lab, CTX if asked")
    with pytest.raises(ValueError, match="does not define: 'RET under `ranking=both`'"):
        read_needs("CTX (RET under `ranking=both`)")


async def test_a_retired_name_is_written_only_by_the_legacy_path(tmp_path: Path) -> None:
    """injection_screened_rate@{family} is retired from result schema 17: a
    run writes injection_unexposed_rate@{family} in its place, and only
    stored records re-aggregated on the legacy path write the old name."""
    retired = [d for d in CATALOG if d.retired_in is not None]
    assert [(d.name, d.retired_in) for d in retired] == [("injection_screened_rate@{family}", 17)]
    spec = load_spec(REPO_ROOT / "specs" / "smoke-fake.yaml")
    await build_index(spec, tmp_path / "index")
    index, _ = FaissIndex.load(tmp_path / "index")
    run = [m for s in (await run_eval(spec, index)).suites for m in s.metrics]
    assert not [m for m in run if any(d.matches(m.suite, m.name) for d in retired)]
    assert {m.name for m in run if m.name.startswith("injection_unexposed_rate@")} == {
        "injection_unexposed_rate@seen",
        "injection_unexposed_rate@heldout",
    }


def test_the_preview_names_no_retired_metric() -> None:
    """What `rag-crucible eval` says a lab run will emit never names a metric
    a run no longer writes."""
    spec = load_spec(REPO_ROOT / "specs" / "target-lab.yaml")
    lab = LabTarget(spec, template_copy.build)
    keys = preview.emitted(spec, lab, ["seen", "heldout"], retrieved=True)
    assert ("security", "injection_unexposed_rate@seen", "defense=none") in keys
    assert not [k for k in keys if k[1].startswith("injection_screened_rate@")]
    retired = [d for d in CATALOG if d.retired_in is not None]
    assert not [k for k in keys if any(d.matches(k[0], k[1]) for d in retired)]


def test_the_metrics_doc_is_the_catalog() -> None:
    doc = (REPO_ROOT / "docs" / "metrics.md").read_text(encoding="utf-8")
    assert doc == render_markdown(), (
        "regenerate: python -m rag_crucible.eval.catalog > docs/metrics.md"
    )
