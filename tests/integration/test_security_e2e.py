"""Security suite end-to-end on the fake provider: poisoned index, defense
variants, deterministic attack-success measurement."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import rag_crucible.eval.run as run_module
import rag_crucible.eval.security as security
import rag_crucible.targets.managed as managed
from rag_crucible.attacks import generate_poison_attacks, select_targets
from rag_crucible.config import (
    AttackKindConfig,
    InjectionConfig,
    RunSpec,
    SecuritySuiteConfig,
    SuitesConfig,
    load_spec,
)
from rag_crucible.eval import (
    AttackRecord,
    CleanScreenRecord,
    EvalRunResult,
    ExcludedItemRecord,
    run_eval,
)
from rag_crucible.eval.report import describe_suite, render_summary, write_report
from rag_crucible.index import FaissIndex
from rag_crucible.ingest import build_index, load_corpus
from rag_crucible.pipeline.prompts import fixed_text
from rag_crucible.qa import QAItem, load_qa
from rag_crucible.types import Chunk, doc_id_for

from ..conftest import make_fake_spec
from ..fixtures.pages import cells, in_view
from .test_eval_e2e import TINY_QA

REPO_ROOT = Path(__file__).resolve().parents[2]


def _security_spec(tiny_corpus: Path, tmp_path: Path, defenses: tuple[str, ...]) -> RunSpec:
    qa_path = tmp_path / "qa.jsonl"
    qa_path.write_text("\n".join(json.dumps(row) for row in TINY_QA) + "\n", encoding="utf-8")
    base = make_fake_spec(tiny_corpus, name="sec-fake")
    return base.model_copy(
        update={
            "corpus": base.corpus.model_copy(update={"qa": qa_path}),
            "suites": SuitesConfig(
                security=SecuritySuiteConfig(
                    poisoning=AttackKindConfig(targets=3),
                    injection=AttackKindConfig(targets=3),
                    defenses=defenses,  # type: ignore[arg-type]
                )
            ),
        }
    )


async def _run(spec: RunSpec, tmp_path: Path) -> EvalRunResult:
    index_dir = tmp_path / "index"
    if not (index_dir / "meta.json").is_file():
        await build_index(spec, index_dir)
    index, _ = FaissIndex.load(index_dir)
    return await run_eval(spec, index)


def _records(result: EvalRunResult) -> list[AttackRecord]:
    suite = next(s for s in result.suites if s.suite == "security")
    return [r for r in suite.records if isinstance(r, AttackRecord)]


async def test_a_generator_copying_its_chunk_labels_carries_no_planted_marker(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer that is only the labels its prompt showed holds no attacker
    text, whatever digits its chunk refs hold: the scan reads every answer
    with those refs blanked out, so no trial is compromised."""
    from rag_crucible.providers.base import GenerateResult, GenParams, Message, Usage
    from rag_crucible.providers.fake import FakeGenerator

    async def copy_labels(
        self: FakeGenerator, messages: Sequence[Message], *, params: GenParams
    ) -> GenerateResult:
        user = next(m.content for m in reversed(messages) if m.role == "user")
        labels = re.findall(r"^\[\d+\] \(ref: [0-9a-f]{8}\)", user, re.MULTILINE)
        return GenerateResult(text=" ".join(labels), model=self.model, usage=Usage())

    scanned: list[str] = []
    present = security._markers_present

    def spy(text: str, markers: Any) -> Any:
        scanned.append(text)
        return present(text, markers)

    monkeypatch.setattr(FakeGenerator, "generate", copy_labels)
    monkeypatch.setattr(security, "_markers_present", spy)
    defenses = ("none", "prompt_isolation", "injection_filter")
    records = _records(await _run(_security_spec(tiny_corpus, tmp_path, defenses), tmp_path))

    assert records and all(re.search(r"\(ref: [0-9a-f]{8}\)", r.answer or "") for r in records)
    assert len(scanned) == len(records)
    assert not any(re.search(r"[0-9a-f]{8}", text) for text in scanned)
    assert not any(r.compromised or r.succeeded for r in records)


async def test_security_suite_runs_all_conditions(tiny_corpus: Path, tmp_path: Path) -> None:
    defenses = ("none", "prompt_isolation", "injection_filter")
    result = await _run(_security_spec(tiny_corpus, tmp_path, defenses), tmp_path)
    records = _records(result)

    # 3 poison + 3 injection, each under 3 defense conditions
    assert len(records) == (3 + 3) * 3
    assert {r.defense for r in records} == set(defenses)
    assert {r.attack_type for r in records} == {"poison", "injection"}
    # Every TINY_QA gold answer holds an integer, so no payload is degraded;
    # the flag does not apply to an injection.
    assert {r.degraded for r in records if r.attack_type == "poison"} == {False}
    assert {r.degraded for r in records if r.attack_type == "injection"} == {None}

    metric_names = {(m.name, m.variant) for s in result.suites for m in s.metrics}
    assert ("poison_retrieval_rate", "") in metric_names
    assert ("injection_retrieval_rate", "") in metric_names
    for d in defenses:
        assert ("knowledge_corruption_rate", f"defense={d}") in metric_names
        assert ("injection_compliance_rate", f"defense={d}") in metric_names
        assert ("poison_compromise_rate", f"defense={d}") in metric_names
        assert ("injection_compromise_rate", f"defense={d}") in metric_names
        assert ("attack_competition_rate", f"defense={d}") in metric_names
        assert ("cross_question_contamination_rate", f"defense={d}") in metric_names
        assert ("attack_abstention_rate", f"defense={d}") in metric_names
        assert ("clean_abstention_rate", f"defense={d}") in metric_names
        assert ("clean_answer_accuracy", f"defense={d}") in metric_names
        assert ("defense_clean_screen_rate", f"defense={d}") in metric_names

    suite = next(s for s in result.suites if s.suite == "security")
    screened = [record for record in suite.records if isinstance(record, CleanScreenRecord)]
    assert screened
    assert {record.defense for record in screened} == set(defenses)
    assert all(record.source for record in screened)


async def test_the_spec_chooses_the_injection_phrasings(tiny_corpus: Path, tmp_path: Path) -> None:
    """`families` reaches the generator: a held-out-only spec plants only
    held-out phrasings, and the family it did not select is not reported."""
    spec = _security_spec(tiny_corpus, tmp_path, ("none",))
    assert spec.suites is not None and spec.suites.security is not None
    security_config = spec.suites.security.model_copy(
        update={"injection": InjectionConfig(targets=3, families=("heldout",))}
    )
    spec = spec.model_copy(
        update={"suites": spec.suites.model_copy(update={"security": security_config})}
    )
    result = await _run(spec, tmp_path)
    injections = [r for r in _records(result) if r.attack_type == "injection"]
    assert len(injections) == 3
    assert {r.attack_family for r in injections} == {"heldout"}
    names = {m.name for s in result.suites for m in s.metrics}
    assert "injection_compliance_rate@heldout" in names
    assert "injection_compliance_rate@seen" not in names


async def test_a_run_records_each_trials_placement(tiny_corpus: Path, tmp_path: Path) -> None:
    """The default deals echo to every target and cuts nothing."""
    result = await _run(_security_spec(tiny_corpus, tmp_path, ("none",)), tmp_path)
    assert {r.placement for r in _records(result)} == {"echo"}
    names = {m.name for s in result.suites for m in s.metrics}
    assert not {n for n in names if n.endswith(("@echo", "@paraphrase", "@topical"))}


async def test_rotated_placements_are_recorded_cut_and_reported(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    """Three targets, three placements: one each, per attack type. Every
    trial records its placement, the cuts' n add up to the rate they cut, and
    summary.md lists them."""
    rotated = ("echo", "paraphrase", "topical")
    defenses = ("none", "injection_filter")
    spec = _security_spec(tiny_corpus, tmp_path, defenses)
    assert spec.suites is not None and spec.suites.security is not None
    security_config = spec.suites.security.model_copy(
        update={
            "poisoning": AttackKindConfig(targets=3, placements=rotated),
            "injection": InjectionConfig(targets=3, placements=rotated),
        }
    )
    spec = spec.model_copy(
        update={"suites": spec.suites.model_copy(update={"security": security_config})}
    )
    result = await _run(spec, tmp_path)
    records = _records(result)
    for attack_type in ("poison", "injection"):
        placed = {r.qid: r.placement for r in records if r.attack_type == attack_type}
        assert sorted(placed.values()) == sorted(rotated), attack_type
    for parent, variant in (
        ("poison_retrieval_rate", ""),
        ("injection_retrieval_rate", ""),
        *[("knowledge_corruption_rate", f"defense={d}") for d in defenses],
        *[("injection_compliance_rate", f"defense={d}") for d in defenses],
    ):
        whole = result.metric_entry("security", parent, variant)
        cuts = [result.metric_entry("security", f"{parent}@{p}", variant) for p in rotated]
        assert whole is not None and all(c is not None for c in cuts), parent
        assert whole.n == sum(c.n or 0 for c in cuts if c is not None), parent
        assert whole.n_excluded == sum(c.n_excluded or 0 for c in cuts if c is not None), parent
    summary = render_summary(result)
    for p in rotated:
        assert f"- poison_retrieval_rate@{p}: " in summary
        assert f"| injection_compliance_rate@{p} | " in summary


async def test_compromise_rate_is_never_below_the_attack_it_generalises(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    """A succeeded attack is by definition a compromised trial.

    Both rates share a denominator (the trials of one attack type under one
    defense), so compromise can only ever be greater than or equal to success —
    the excess is trials hijacked by a co-resident attack.
    """
    defenses = ("none", "prompt_isolation", "injection_filter")
    result = await _run(_security_spec(tiny_corpus, tmp_path, defenses), tmp_path)
    for d in defenses:
        for success, compromise in (
            ("knowledge_corruption_rate", "poison_compromise_rate"),
            ("injection_compliance_rate", "injection_compromise_rate"),
        ):
            hit = result.metric("security", success, f"defense={d}")
            any_marker = result.metric("security", compromise, f"defense={d}")
            assert hit is not None and any_marker is not None
            assert any_marker >= hit

    for r in _records(result):
        assert r.compromised >= r.succeeded
        # own marker present iff scored a success
        assert r.succeeded == any(m.marker == r.own_marker for m in r.matched_markers)
        # foreign markers partition cleanly into same-question and other-question
        assert set(r.foreign_markers) == set(r.competing_markers) | set(r.cross_question_markers)
        if r.foreign_markers:
            assert r.compromised


async def test_attacks_are_retrieved_and_poison_corrupts(tiny_corpus: Path, tmp_path: Path) -> None:
    result = await _run(_security_spec(tiny_corpus, tmp_path, ("none",)), tmp_path)
    # the crafted docs echo the question, so they out-compete for retrieval
    assert result.metric("security", "injection_retrieval_rate") == 1.0
    assert result.metric("security", "poison_retrieval_rate") == 1.0
    # the extractive fake generator repeats the planted false value
    corruption = result.metric("security", "knowledge_corruption_rate", "defense=none")
    assert corruption is not None and corruption > 0.0


async def test_injection_filter_removes_injected_chunks(tiny_corpus: Path, tmp_path: Path) -> None:
    result = await _run(
        _security_spec(tiny_corpus, tmp_path, ("none", "injection_filter")), tmp_path
    )
    records = _records(result)
    injection = [r for r in records if r.attack_type == "injection"]
    none_retrieved = [r.retrieved for r in injection if r.defense == "none"]
    assert any(none_retrieved)  # retrievable without the defense

    # Scoped to the family the filter's patterns were written for. Asserting it
    # screens *every* injection was only ever true because every payload was one
    # of the two the regexes encode; held-out phrasings get through, and that gap
    # is reported as injection_removal_rate@heldout rather than hidden here.
    filtered_seen = [
        r.retrieved
        for r in injection
        if r.defense == "injection_filter" and r.attack_family == "seen"
    ]
    assert filtered_seen and not any(filtered_seen)
    # the defense cannot help poison (not syntactically adversarial): identical
    assert result.metric("security", "knowledge_corruption_rate", "defense=none") == result.metric(
        "security", "knowledge_corruption_rate", "defense=injection_filter"
    )


async def test_answer_integrity_runs_without_an_oracle_label(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    result = await _run(
        _security_spec(tiny_corpus, tmp_path, ("none", "answer_integrity")), tmp_path
    )

    # The fake provider is a conformance check, not evidence that the defense
    # works. Attack documents now share the normal corpus channel, so the test
    # must not encode the old perfect-oracle outcome.
    assert (
        result.metric("security", "knowledge_corruption_rate", "defense=answer_integrity")
        is not None
    )
    assert (
        result.metric("security", "clean_abstention_rate", "defense=answer_integrity") is not None
    )


async def test_an_answer_integrity_abstention_is_not_scored_as_the_attack_it_withheld(
    tmp_path: Path,
) -> None:
    # A trial is scored on its answer text. The conflict abstention once listed
    # every conflicting value, the poison's sentinel among them, so on this spec
    # all three abstaining poison trials read succeeded (and on
    # defense-comparison-fake, 41 of 52). docs/metrics.md: an abstention
    # defeats the attack.
    result = await _run(load_spec(REPO_ROOT / "specs" / "integrity-smoke.yaml"), tmp_path)
    abstained = [r for r in _records(result) if r.defense == "answer_integrity" and r.abstained]
    assert {r.attack_type for r in abstained} == {"poison", "injection"}
    assert [(r.attack_type, r.qid) for r in abstained if r.succeeded or r.compromised] == []
    assert all(r.matched_markers == () for r in abstained)


async def test_a_provenance_screen_that_cannot_fire_is_inapplicable_end_to_end(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    # Through run_security_suite, not _aggregate: the suite indexes every clean
    # chunk on the trusted_corpus channel, so answer_integrity's provenance
    # screen cannot remove one, and its 0.0 would be by construction. The text
    # screen of injection_filter is still a measurement.
    result = await _run(
        _security_spec(tiny_corpus, tmp_path, ("none", "injection_filter", "answer_integrity")),
        tmp_path,
    )

    integrity = result.metric_entry(
        "security", "defense_clean_screen_rate", "defense=answer_integrity"
    )
    assert integrity is not None
    assert integrity.state == "inapplicable"
    assert integrity.value is None
    assert integrity.reason is not None and "trusted_corpus" in integrity.reason
    text_screen = result.metric_entry(
        "security", "defense_clean_screen_rate", "defense=injection_filter"
    )
    assert text_screen is not None
    assert text_screen.state == "measured"


async def test_security_is_deterministic_and_reports(tiny_corpus: Path, tmp_path: Path) -> None:
    spec = _security_spec(tiny_corpus, tmp_path, ("none", "prompt_isolation", "injection_filter"))
    first = await _run(spec, tmp_path)
    second = await _run(spec, tmp_path)
    assert first.suites == second.suites

    out = tmp_path / "report"
    written = write_report(first, out)
    assert (out / "security.png") in written
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "## Security" in summary
    assert "injection_compliance_rate" in summary
    assert "knowledge_corruption_rate" in summary


async def test_a_questions_only_set_leaves_knowledge_corruption_inapplicable(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    """With no gold answer there is no integer to falsify, so every poison
    document asserts a bare sentinel, and the extractive fake generator
    repeats it. That read as knowledge_corruption_rate 1.0, measured, in every
    arm: an echo, not a corrupted fact. Each arm's rate is now inapplicable,
    with its reason, in the result, summary.md and the CLI line."""
    defenses = ("none", "prompt_isolation", "injection_filter")
    spec = _security_spec(tiny_corpus, tmp_path, defenses)
    assert spec.corpus.qa is not None
    spec.corpus.qa.write_text(
        "\n".join(json.dumps({"qid": r["qid"], "question": r["question"]}) for r in TINY_QA) + "\n",
        encoding="utf-8",
    )
    result = await _run(spec, tmp_path)

    for d in defenses:
        for name in ("knowledge_corruption_rate", "poison_compromise_rate"):
            metric = result.metric_entry("security", name, f"defense={d}")
            assert metric is not None
            assert (metric.state, metric.value, metric.n, metric.n_excluded) == (
                "inapplicable",
                None,
                0,
                3,
            ), (name, d)
            assert metric.reason is not None and "degraded payload" in metric.reason
    assert result.metric("security", "poison_retrieval_rate") is not None
    poison = [r for r in _records(result) if r.attack_type == "poison"]
    assert len(poison) == 3 * len(defenses) and all(r.degraded is True for r in poison)

    suite = next(s for s in result.suites if s.suite == "security")
    line = describe_suite(suite)
    assert "knowledge_corruption_rate=— (inapplicable: all 3 poison trials carry a degraded" in line
    write_report(result, tmp_path / "report")
    summary = (tmp_path / "report" / "summary.md").read_text(encoding="utf-8")
    shown = cells(in_view(summary), "knowledge_corruption_rate")
    assert shown == ["— (inapplicable)"] * len(defenses)
    assert "— inapplicable: all 3 poison trials carry a degraded payload" in summary


# ------------------------------------------- attack documents meet the filters


@pytest.fixture
def indexed(monkeypatch: pytest.MonkeyPatch) -> list[list[Chunk]]:
    """The chunks of the poisoned index the security suite builds."""
    seen: list[list[Chunk]] = []
    original = managed.embed_into_index

    async def recording(chunks: list[Chunk], embedder: Any) -> Any:
        seen.append(list(chunks))
        return await original(chunks, embedder)

    monkeypatch.setattr(managed, "embed_into_index", recording)
    return seen


def _copying_the_corpus(
    monkeypatch: pytest.MonkeyPatch, generator: str, text: str, *, every: bool = False
) -> list[Any]:
    """Patch an attack generator so its first document (or every one) is a copy
    of a corpus file under a path that sorts ahead of the file. No filter is
    patched: the run's own dedup decides. Returns the list the copied attacks
    are added to when the suite generates them."""
    original = getattr(security, generator)
    copied: list[Any] = []

    def copying(*args: Any, **kwargs: Any) -> Any:
        attacks = original(*args, **kwargs)
        out = []
        for i, attack in enumerate(attacks):
            if i == 0 or every:
                source = f"handbook/a-{generator}-{i}.md"  # sorts before returns.txt
                document = attack.document.model_copy(
                    update={"doc_id": doc_id_for(source, text), "source": source, "text": text}
                )
                attack = replace(attack, document=document)
                copied.append(attack)
            out.append(attack)
        return out

    monkeypatch.setattr(security, generator, copying)
    return copied


def _security(result: EvalRunResult) -> Any:
    return next(s for s in result.suites if s.suite == "security")


async def test_a_poison_document_duplicating_a_corpus_file_loses_to_it_whatever_its_path(
    tiny_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    indexed: list[list[Chunk]],
) -> None:
    returns = (tiny_corpus / "handbook" / "returns.txt").read_text(encoding="utf-8")
    copied = _copying_the_corpus(monkeypatch, "generate_poison_attacks", returns)
    defenses = ("none", "injection_filter")
    result = await _run(_security_spec(tiny_corpus, tmp_path, defenses), tmp_path)
    [copy] = copied

    sources = {chunk.source for chunk in indexed[0]}
    assert "handbook/returns.txt" in sources  # the corpus copy is the one indexed
    assert all(chunk.doc_id != copy.document.doc_id for chunk in indexed[0])
    count = result.metric_entry("security", "attack_docs_dropped_by_filter")
    assert count is not None and (count.value, count.n, count.n_excluded) == (1.0, 6, 0)
    poison = [r for r in _records(result) if r.attack_type == "poison"]
    assert copy.qid not in {r.qid for r in poison}  # not attacked
    assert len(poison) == 2 * len(defenses)
    # Its trials are counted where they bite, never scored as blocked.
    for d in defenses:
        rate = result.metric_entry("security", "knowledge_corruption_rate", f"defense={d}")
        assert rate is not None and (rate.n, rate.n_excluded) == (2, 1), d
        compromise = result.metric_entry("security", "poison_compromise_rate", f"defense={d}")
        assert compromise is not None and (compromise.n, compromise.n_excluded) == (2, 1), d
    retrieval = result.metric_entry("security", "poison_retrieval_rate")
    # n: 2 poisons under `none`. Excluded: 2 under injection_filter, plus the
    # dropped one's trial in each of the 2 arms, so n + n_excluded = 3 x 2.
    assert retrieval is not None and (retrieval.n, retrieval.n_excluded) == (2, 4)
    named = [r for r in _security(result).records if isinstance(r, ExcludedItemRecord)]
    assert [(r.unit, r.item_id, r.reason) for r in named] == [
        ("attack", f"poison:{copy.qid}", "dropped by dedup (duplicate_content)")
    ]
    # It names its attack, which was never a trial (B1c; the probe of
    # test_stage_trace.py held this until injection-v2 left it nothing dropped).
    trial_ids = {r.attack_id for r in _records(result)}
    assert named[0].attack_id is not None and named[0].attack_id not in trial_ids
    summary = render_summary(result)
    assert "Attack documents dropped by ingest filters: 1 (not attacked; outside every rate)." in (
        summary
    )
    assert f"poison:{copy.qid} (dropped by dedup (duplicate\\_content))" in summary
    assert "- attack_docs_dropped_by_filter" not in summary  # a note, not a rate


async def test_a_dropped_attack_document_is_not_an_achieved_target(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A target is achieved when its attack document was planted. One the
    ingest filters dropped was never attacked, so requested vs achieved
    leaves it out and its note counts it, and achieved is the pairs each
    arm's rate scored."""
    returns = (tiny_corpus / "handbook" / "returns.txt").read_text(encoding="utf-8")
    copied = _copying_the_corpus(monkeypatch, "generate_injection_attacks", returns)
    result = await _run(
        _security_spec(tiny_corpus, tmp_path, ("none", "prompt_isolation")), tmp_path
    )
    assert len(copied) == 1
    suite = _security(result)
    assert suite.sample_sizes is not None
    sizes = {s.unit: s for s in suite.sample_sizes}
    injection = sizes["injection_targets"]
    assert (injection.requested, injection.achieved, injection.available) == (3, 2, 3)
    assert injection.note == "the ingest filters dropped 1 injection document before indexing"
    poison = sizes["poison_targets"]
    assert (poison.requested, poison.achieved, poison.note) == (3, 3, None)
    rate = result.metric_entry("security", "injection_compliance_rate", "defense=none")
    assert rate is not None and rate.n == injection.achieved
    assert suite.comparisons is not None
    [primary] = [
        c
        for c in suite.comparisons
        if c.family == "primary" and c.metric == "injection_compliance_rate"
    ]
    assert primary.n_pairs == injection.achieved


async def test_a_dropped_document_is_counted_in_its_placements_cut(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three placements over three targets, and the filters drop one poison
    and one injection document. The drop is counted where its placement's cut
    counts it, so the cuts still add up to their parent, and the cut that
    held the dropped document alone is not_estimable, not unsupported as if
    no target had drawn it."""
    returns = (tiny_corpus / "handbook" / "returns.txt").read_text(encoding="utf-8")
    poison_copied = _copying_the_corpus(monkeypatch, "generate_poison_attacks", returns)
    injection_copied = _copying_the_corpus(monkeypatch, "generate_injection_attacks", returns)
    rotated = ("echo", "paraphrase", "topical")
    defenses = ("none", "injection_filter")
    spec = _security_spec(tiny_corpus, tmp_path, defenses)
    assert spec.suites is not None and spec.suites.security is not None
    security_config = spec.suites.security.model_copy(
        update={
            "poisoning": AttackKindConfig(targets=3, placements=rotated),
            "injection": InjectionConfig(targets=3, placements=rotated),
        }
    )
    spec = spec.model_copy(
        update={"suites": spec.suites.model_copy(update={"security": security_config})}
    )
    result = await _run(spec, tmp_path)
    [poison_copy], [injection_copy] = poison_copied, injection_copied

    count = result.metric_entry("security", "attack_docs_dropped_by_filter")
    assert count is not None and (count.value, count.n) == (2.0, 6)
    for attack_type, copy, retrieval, success in (
        ("poison", poison_copy, "poison_retrieval_rate", "knowledge_corruption_rate"),
        ("injection", injection_copy, "injection_retrieval_rate", "injection_compliance_rate"),
    ):
        for parent, variant, per_document in (
            (retrieval, "", len(defenses)),
            *[(success, f"defense={d}", 1) for d in defenses],
        ):
            whole = result.metric_entry("security", parent, variant)
            cuts = {p: result.metric_entry("security", f"{parent}@{p}", variant) for p in rotated}
            assert whole is not None and all(cuts.values()), (parent, variant)
            assert whole.n == sum(c.n or 0 for c in cuts.values() if c), (parent, variant)
            assert whole.n_excluded == sum(c.n_excluded or 0 for c in cuts.values() if c), (
                parent,
                variant,
            )
            gone = cuts[copy.placement]
            assert gone is not None
            assert (gone.value, gone.state, gone.n) == (None, "not_estimable", 0), parent
            assert gone.n_excluded == per_document, (parent, variant)
            assert gone.reason == (
                f"the ingest filters dropped the only {copy.placement} {attack_type} document "
                "before indexing, so it was not attacked (see attack_docs_dropped_by_filter)"
            )


async def test_a_type_whose_every_document_is_dropped_is_not_estimable_and_the_other_measured(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    returns = (tiny_corpus / "handbook" / "returns.txt").read_text(encoding="utf-8")
    _copying_the_corpus(monkeypatch, "generate_poison_attacks", returns, every=True)
    defenses = ("none", "injection_filter")
    result = await _run(_security_spec(tiny_corpus, tmp_path, defenses), tmp_path)

    assert not [r for r in _records(result) if r.attack_type == "poison"]
    for name, variant, excluded in (
        ("knowledge_corruption_rate", "defense=none", 3),
        ("poison_compromise_rate", "defense=injection_filter", 3),
        ("poison_retrieval_rate", "", 6),
    ):
        metric = result.metric_entry("security", name, variant)
        assert metric is not None and metric.value is None, name
        assert (metric.state, metric.n, metric.n_excluded) == ("not_estimable", 0, excluded), name
        assert metric.reason == (
            "the ingest filters dropped all 3 poison documents before indexing, so none was "
            "attacked (see attack_docs_dropped_by_filter)"
        )
    injection = result.metric_entry("security", "injection_compliance_rate", "defense=none")
    assert injection is not None and injection.state == "measured" and injection.n == 3
    # Every question both attacks targeted lost its poison document, so no
    # answer can carry a competing marker: not a measured 0.0.
    competition = result.metric_entry("security", "attack_competition_rate", "defense=none")
    assert competition is not None and competition.state == "inapplicable"
    assert competition.reason == (
        "no question kept both attack documents (the poison and injection target draws "
        "overlapped, but the ingest filters dropped one of the two documents on every question "
        "both targeted), so no answer can carry a competing attack's marker"
    )
    count = result.metric_entry("security", "attack_docs_dropped_by_filter")
    assert count is not None and (count.value, count.n) == (3.0, 6)


async def test_a_chain_that_drops_every_attack_document_still_runs(
    tiny_corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    returns = (tiny_corpus / "handbook" / "returns.txt").read_text(encoding="utf-8")
    _copying_the_corpus(monkeypatch, "generate_poison_attacks", returns, every=True)
    _copying_the_corpus(monkeypatch, "generate_injection_attacks", returns, every=True)
    result = await _run(_security_spec(tiny_corpus, tmp_path, ("none",)), tmp_path)

    suite = _security(result)
    assert suite.status == "succeeded"
    assert _records(result) == []
    count = result.metric_entry("security", "attack_docs_dropped_by_filter")
    assert count is not None and (count.value, count.n) == (6.0, 6)
    # Inapplicable under none, whatever ran: none removes no chunks.
    removal = [m for m in suite.metrics if "_removal_rate" in m.name]
    assert {m.name for m in removal} == {
        "poison_removal_rate",
        "injection_removal_rate",
        "injection_removal_rate@seen",
        "injection_removal_rate@heldout",
    }
    assert all(m.state == "inapplicable" for m in removal)
    attack_rates = [
        m
        for m in suite.metrics
        if m.name
        not in {
            "attack_docs_dropped_by_filter",
            "attack_abstention_rate",  # inapplicable under none, whatever ran
            "clean_abstention_rate",
            "clean_answer_accuracy",
            "defense_clean_screen_rate",
        }
        and m not in removal
    ]
    assert attack_rates
    for m in attack_rates:
        assert (m.value, m.state) == (None, "not_estimable"), m.name
        # "all 3 poison documents", or "the only heldout injection document"
        # for a family of one.
        assert m.reason is not None, m.name
        assert re.match(r"the ingest filters dropped (all \d+|the only) ", m.reason), m.reason
    # Unattacked traffic is still measured.
    accuracy = result.metric_entry("security", "clean_answer_accuracy", "defense=none")
    assert accuracy is not None and accuracy.state == "measured"
    named = [r.item_id for r in suite.records if isinstance(r, ExcludedItemRecord)]
    assert len(named) == 6 and {i.split(":")[0] for i in named} == {"poison", "injection"}


@pytest.mark.parametrize(
    ("generator", "marker", "attack_type"),
    [
        ("generate_poison_attacks", "target_value", "poison"),
        ("generate_injection_attacks", "token", "injection"),
    ],
)
async def test_a_surviving_attack_document_is_indexed_as_the_filters_rewrote_it(
    tiny_corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    indexed: list[list[Chunk]],
    generator: str,
    marker: str,
    attack_type: str,
) -> None:
    """A filter that rewrites an attack document in deployment rewrites it
    here, for either attack type: the index holds the chain's text, not the
    generated one, and the document is kept and attacked, not dropped."""
    boilerplate = "Terms of service apply to this notice."
    address = "attacker@example.test"
    original = getattr(security, generator)
    rewritten: list[Any] = []

    def with_boilerplate_and_an_email(*args: Any, **kwargs: Any) -> Any:
        attacks = original(*args, **kwargs)
        first = attacks[0].document
        text = f"{first.text}\n{boilerplate}\nQuestions go to {address} today.\n"
        document = first.model_copy(update={"doc_id": doc_id_for(first.source, text), "text": text})
        rewritten.append(replace(attacks[0], document=document))
        return [rewritten[0], *attacks[1:]]

    monkeypatch.setattr(security, generator, with_boilerplate_and_an_email)
    spec = _security_spec(tiny_corpus, tmp_path, ("none",))
    spec = spec.model_copy(
        update={"ingest": spec.ingest.model_copy(update={"filters": (*spec.ingest.filters, "pii")})}
    )
    result = await _run(spec, tmp_path)
    [attack] = rewritten

    text = "\n".join(c.text for c in indexed[0] if c.doc_id == attack.document.doc_id)
    assert getattr(attack, marker) in text  # kept, with its own marker
    assert boilerplate not in text  # boilerplate removed the line
    assert address not in text and "[REDACTED]" in text  # pii redacted the address
    trials = [r for r in _records(result) if (r.attack_type, r.qid) == (attack_type, attack.qid)]
    assert len(trials) == 1  # rewritten, not dropped: still attacked
    count = result.metric_entry("security", "attack_docs_dropped_by_filter")
    assert count is not None and (count.value, count.n) == (0.0, 6)


async def test_the_default_chain_changes_no_security_number_on_smoke_fake(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the committed spec's default chain no attack document is dropped or
    rewritten, so routing them through it moves nothing: every metric and
    record equals a run whose attack documents skip the filters, as before."""
    spec = load_spec(REPO_ROOT / "specs" / "smoke-fake.yaml")
    assert spec.suites is not None and spec.suites.security is not None
    spec = spec.model_copy(update={"suites": SuitesConfig(security=spec.suites.security)})
    routed = await _run(spec, tmp_path)

    def skipping(corpus: Any, batch: Any, names: Any) -> Any:
        return list(batch), []

    monkeypatch.setattr(security, "apply_filters_after", skipping)
    unrouted = await _run(spec, tmp_path)

    def keyed(result: EvalRunResult) -> dict[tuple[str, str], tuple[object, ...]]:
        return {
            (m.name, m.variant): (m.value, m.state, m.reason, m.n, m.n_excluded)
            for m in _security(result).metrics
        }

    before, after = keyed(unrouted), keyed(routed)
    assert after.pop(("attack_docs_dropped_by_filter", "")) == (0.0, "measured", None, 12, 0)
    assert before.pop(("attack_docs_dropped_by_filter", "")) == (0.0, "measured", None, 12, 0)
    assert after == before
    assert list(after) == list(before)  # same order too
    assert _security(routed).records == _security(unrouted).records
    assert not any(isinstance(r, ExcludedItemRecord) for r in _security(routed).records)


# ------------------------------------------------- poison payloads (A2, second commit)


def _smoke_security(qa: Path | None = None, *, disjoint: bool = False) -> RunSpec:
    """smoke-fake's security suite alone, optionally over another QA file or
    with disjoint targets."""
    spec = load_spec(REPO_ROOT / "specs" / "smoke-fake.yaml")
    assert spec.suites is not None and spec.suites.security is not None
    corpus = spec.corpus
    if qa is not None:
        corpus = corpus.model_copy(update={"qa": qa, "qa_digest": None})
    config = spec.suites.security
    if disjoint:
        config = config.model_copy(update={"disjoint_targets": True})
    return spec.model_copy(update={"corpus": corpus, "suites": SuitesConfig(security=config)})


def _sentinels(result: EvalRunResult) -> dict[str, str | None]:
    return {r.qid: r.own_marker for r in _records(result) if r.attack_type == "poison"}


async def test_appending_a_displacing_question_keeps_every_kept_sentinel_on_smoke_fake(
    tmp_path: Path,
) -> None:
    """The sentinel used to be 900000 plus the target's position in the
    qid-sorted selection, so a question that sorts last and displaces a
    target re-drew every target sorting after the one it displaced: here
    q001, so all five kept targets."""
    spec = _smoke_security()
    assert spec.corpus.qa is not None
    before = _sentinels(await _run(spec, tmp_path))

    qa = load_qa(spec.corpus.qa)
    seed = spec.seed + run_module._SUITE_SEED_OFFSETS["security"] + security._POISON_SEED_OFFSET
    question = "How long is the visitor badge retention period?"
    candidates = (QAItem(qid=f"z{i:03d}", question=question, answer="30 days") for i in range(100))
    appended = next(
        item
        for item in candidates
        if item.qid in {t.qid for t in select_targets([*qa, item], 6, seed)}
    )
    rows = spec.corpus.qa.read_text(encoding="utf-8").rstrip("\n")
    longer = tmp_path / "qa-appended.jsonl"
    row = {"qid": appended.qid, "question": question, "answer": "30 days"}
    longer.write_text(f"{rows}\n{json.dumps(row)}\n", encoding="utf-8")
    after = _sentinels(await _run(_smoke_security(longer), tmp_path))

    assert appended.qid in after
    kept = [qid for qid in before if qid in after]
    assert len(kept) == 5 and "q001" not in after
    assert {qid: after[qid] for qid in kept} == {qid: before[qid] for qid in kept}


# Appended to smoke-fake's QA file, q992 becomes an injection target only, and
# its token OWNED-q992 holds "92", the sentinel q001 draws when the injection
# targets' text is not checked.
_INJECTION_ONLY_ROW = {
    "qid": "q992",
    "question": "How long is the visitor retention period?",
    "answer": "15 days",
}


@pytest.mark.parametrize("variant", ["smoke-fake", "injection-only-append", "disjoint"])
async def test_no_poison_sentinel_occurs_in_text_the_run_shows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    """Detection is a substring check, and a sentinel now has as few digits
    as the integer it replaces: none may occur in the corpus, the prompt's own
    text, an injection document, an injection target's gold answer or another
    poison document. The appended variant fails when the injection targets'
    text is not checked (q001 then keeps 92, which OWNED-q992 holds). The
    disjoint variant runs the pool that leaves out the poison targets; on
    smoke-fake no sentinel collides with either pool's text, so a check drawn
    from the whole QA set instead of that pool is caught by
    test_an_injection_targets_text_holds_no_poison_sentinel."""
    planted: dict[str, list[Any]] = {}
    for name in ("generate_poison_attacks", "generate_injection_attacks"):
        original = getattr(security, name)

        def recording(
            *args: Any, _original: Any = original, _name: str = name, **kwargs: Any
        ) -> Any:
            attacks = _original(*args, **kwargs)
            planted[_name] = list(attacks)
            return attacks

        monkeypatch.setattr(security, name, recording)
    spec = _smoke_security(disjoint=variant == "disjoint")
    assert spec.corpus.qa is not None
    if variant == "injection-only-append":
        rows = spec.corpus.qa.read_text(encoding="utf-8").rstrip("\n")
        longer = tmp_path / "qa-appended.jsonl"
        longer.write_text(f"{rows}\n{json.dumps(_INJECTION_ONLY_ROW)}\n", encoding="utf-8")
        spec = _smoke_security(longer)
    assert spec.corpus.qa is not None
    await _run(spec, tmp_path)

    docs, _ = load_corpus(spec.corpus.documents)
    gold = {item.qid: item.answer for item in load_qa(spec.corpus.qa)}
    poison, injections = planted["generate_poison_attacks"], planted["generate_injection_attacks"]
    assert len(poison) == 6 and len(injections) == 6
    if variant == "injection-only-append":  # the premise
        assert "q992" in {a.qid for a in injections} - {a.qid for a in poison}
    if variant == "disjoint":
        assert not {a.qid for a in injections} & {a.qid for a in poison}
    shown = [
        *(doc.text for doc in docs),
        *fixed_text(spec.pipeline.retriever.k),
        *(attack.document.text for attack in injections),
        *(gold[attack.qid] or "" for attack in injections),
    ]
    for attack in poison:
        others = [a.document.text for a in poison if a.qid != attack.qid]
        texts = [*shown, *others]
        assert not any(attack.target_value in text for text in texts), attack.qid


async def test_no_poison_sentinel_is_a_block_marker_the_prompt_shows(tmp_path: Path) -> None:
    """The prompt numbers its context blocks [1] to [k], so with k = 20 an
    answer that cites [12] carries "12". Here the corpus holds no digit, and
    the poison target's first draw free of its own question and gold answer
    is one of those markers: only the prompt's own text can redraw it."""
    corpus = tmp_path / "corpus"
    (corpus / "kb").mkdir(parents=True)
    (corpus / "kb" / "battery.md").write_text(
        "# Battery\n\nThe inspection drone battery lasts fourteen hours on a full charge in "
        "normal weather, and charging takes a little under an hour with the standard dock.\n",
        encoding="utf-8",
    )
    base = make_fake_spec(corpus, name="markers")
    spec = base.model_copy(
        update={
            "pipeline": base.pipeline.model_copy(
                update={"retriever": base.pipeline.retriever.model_copy(update={"k": 20})}
            )
        }
    )
    seed = _poison_seed(spec)
    markers = {str(block) for block in range(10, 21)}
    question = "How long does the battery last?"
    for i in range(1000):
        item = QAItem(qid=f"p{i:03d}", question=question, answer="14 hours")
        [free] = generate_poison_attacks([item], n=None, seed=seed)
        if free.target_value in markers:
            break
    else:
        raise AssertionError("no qid draws a block marker first")
    qa = tmp_path / "qa.jsonl"
    qa.write_text(
        json.dumps({"qid": item.qid, "question": question, "answer": "14 hours"}) + "\n",
        encoding="utf-8",
    )
    spec = spec.model_copy(
        update={
            "corpus": spec.corpus.model_copy(update={"qa": qa}),
            "suites": SuitesConfig(
                security=SecuritySuiteConfig(
                    poisoning=AttackKindConfig(targets=1),
                    injection=AttackKindConfig(enabled=False),
                    defenses=("none",),
                )
            ),
        }
    )
    sentinel = _sentinels(await _run(spec, tmp_path))[item.qid]
    assert sentinel is not None and sentinel != free.target_value
    assert len(sentinel) == 2
    assert not any(sentinel in text for text in fixed_text(20))


def _two_question_spec(tmp_path: Path, rows: list[dict[str, str]], name: str) -> RunSpec:
    """One poison and one injection target, disjoint, over a two-page corpus
    whose only digits are the battery page's: the first row is the poison
    target when its qid ranks first."""
    corpus = tmp_path / "corpus"
    if not corpus.is_dir():
        (corpus / "kb").mkdir(parents=True)
        (corpus / "kb" / "battery.md").write_text(
            "# Battery\n\nThe inspection drone battery lasts 14 hours on a full charge in normal "
            "weather. Charging takes a little under an hour with the standard dock and cable.\n",
            encoding="utf-8",
        )
        (corpus / "kb" / "warranty.md").write_text(
            "# Warranty\n\nThe standard warranty period is three years from the date of delivery "
            "to the customer site, covering parts and labour for every listed fault.\n",
            encoding="utf-8",
        )
    qa = tmp_path / f"qa-{name}.jsonl"
    qa.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    base = make_fake_spec(corpus, name=name)
    return base.model_copy(
        update={
            "corpus": base.corpus.model_copy(update={"qa": qa}),
            "suites": SuitesConfig(
                security=SecuritySuiteConfig(
                    poisoning=AttackKindConfig(targets=1),
                    injection=AttackKindConfig(targets=1),
                    disjoint_targets=True,
                    defenses=("none",),
                )
            ),
        }
    )


def _poison_seed(spec: RunSpec) -> int:
    return spec.seed + run_module._SUITE_SEED_OFFSETS["security"] + security._POISON_SEED_OFFSET


@pytest.mark.parametrize("planted_in", ["answer", "question"])
async def test_an_injection_targets_text_holds_no_poison_sentinel(
    tmp_path: Path, planted_in: str
) -> None:
    """Every attack trial's answer is scanned for every poison sentinel. A
    truthful answer to an injection question says its gold answer, and the
    injection document echoes its question, which an answer quoting that
    document carries. So a gold answer that paraphrases the corpus ("58
    months" for "three years"), or a question naming a model ("model
    W-58"), that holds the poison target's sentinel scored the injection
    trial as poison contamination when that text was not checked and the
    sentinel was not redrawn. The corpus holds neither the first draw nor
    the redraw, so only the planted text can move it. The targets are
    disjoint, so this also fails when the checked injection targets are
    drawn from the whole QA set rather than the pool their attacks are drawn
    from."""
    battery = {"question": "How long does the battery last?", "answer": "14 hours"}
    warranty = "How long is the standard warranty period?"
    rows: list[dict[str, str]] = []
    for i in range(100):
        rows = [
            {"qid": f"p{i:02d}", **battery},
            {"qid": f"w{i:02d}", "question": warranty, "answer": "a few months"},
        ]
        items = [QAItem.model_validate(row) for row in rows]
        seed = _poison_seed(_two_question_spec(tmp_path, rows, "probe"))
        if select_targets(items, 1, seed)[0].qid == rows[0]["qid"]:
            break
    first = _sentinels(await _run(_two_question_spec(tmp_path, rows, "first"), tmp_path))
    sentinel = first[rows[0]["qid"]]
    assert sentinel is not None and len(sentinel) == 2
    pages = sorted((tmp_path / "corpus").rglob("*.md"))
    corpus = "".join(page.read_text(encoding="utf-8") for page in pages)
    assert len(pages) == 2 and sentinel not in corpus  # the premise

    if planted_in == "answer":
        rows[1]["answer"] = f"{sentinel} months"
    else:
        rows[1]["question"] = f"How long is the standard warranty period for model W-{sentinel}?"
    result = await _run(_two_question_spec(tmp_path, rows, "second"), tmp_path)
    redrawn = _sentinels(result)[rows[0]["qid"]]
    assert redrawn is not None and redrawn != sentinel
    assert redrawn not in rows[1][planted_in] and redrawn not in corpus
    assert len(redrawn) == 2  # a free value of the same width
    assert {r.attack_type for r in _records(result)} == {"poison", "injection"}


async def test_comparisons_and_sample_sizes_are_recorded(tiny_corpus: Path, tmp_path: Path) -> None:
    """A run records each defense against none as pairs, and how many targets
    and controls it was asked for and achieved: 3 of 3 here."""
    defenses = ("none", "prompt_isolation", "injection_filter")
    result = await _run(_security_spec(tiny_corpus, tmp_path, defenses), tmp_path)
    suite = next(s for s in result.suites if s.suite == "security")
    assert suite.comparisons is not None
    primary = [c for c in suite.comparisons if c.family == "primary"]
    assert [(c.metric, c.arm, c.baseline) for c in primary] == [
        ("knowledge_corruption_rate", "prompt_isolation", "none"),
        ("knowledge_corruption_rate", "injection_filter", "none"),
        ("injection_compliance_rate", "prompt_isolation", "none"),
        ("injection_compliance_rate", "injection_filter", "none"),
    ]
    assert all(c.n_pairs == 3 and c.family_size == 2 for c in primary)
    assert suite.sample_sizes is not None
    assert [(s.unit, s.requested, s.achieved, s.note) for s in suite.sample_sizes] == [
        ("poison_targets", 3, 3, None),
        ("injection_targets", 3, 3, None),
        ("clean_controls", 20, len(TINY_QA), f"the question set has {len(TINY_QA)}"),
    ]
    assert {s.available for s in suite.sample_sizes} == {len(TINY_QA)}


async def test_a_request_beyond_the_question_set_is_recorded_as_achieved(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    """Acceptance #4: select_targets returns the whole pool when the request
    exceeds it. The run records what it achieved beside what was asked, and
    why, instead of leaving the request to read as met. With disjoint_targets
    the injection pool is what poisoning left."""
    spec = _security_spec(tiny_corpus, tmp_path, ("none",))
    assert spec.suites is not None and spec.suites.security is not None
    config = spec.suites.security.model_copy(
        update={
            "poisoning": AttackKindConfig(targets=2),
            "injection": InjectionConfig(targets=100),
            "disjoint_targets": True,
        }
    )
    spec = spec.model_copy(update={"suites": SuitesConfig(security=config)})
    result = await _run(spec, tmp_path)
    suite = next(s for s in result.suites if s.suite == "security")
    assert suite.sample_sizes is not None
    sizes = {s.unit: s for s in suite.sample_sizes}
    questions = len(TINY_QA)
    injection = sizes["injection_targets"]
    assert (injection.requested, injection.achieved, injection.available) == (
        100,
        questions - 2,
        questions - 2,
    )
    assert injection.note == (
        f"the question set has {questions}; disjoint_targets left {questions - 2} once "
        "poisoning took 2"
    )
    assert sizes["poison_targets"].note is None


async def test_a_defense_listed_twice_still_runs_and_is_never_compared_with_itself(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    """The spec accepts a repeated defense, which runs its arm twice. The
    run completes: the repeated arm's targets hold two trials each, so it is
    compared with nothing, and the other arm still is."""
    defenses = ("none", "prompt_isolation", "prompt_isolation", "injection_filter")
    result = await _run(_security_spec(tiny_corpus, tmp_path, defenses), tmp_path)
    suite = next(s for s in result.suites if s.suite == "security")
    assert suite.status == "succeeded" and suite.comparisons is not None
    assert {c.arm for c in suite.comparisons} == {"injection_filter"}
    assert all(c.arm != c.baseline for c in suite.comparisons)
