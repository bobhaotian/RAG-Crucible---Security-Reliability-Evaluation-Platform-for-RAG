"""The tells planted documents carry, as ``scripts/measure_tells.py`` measures them.

The table in ``tests/fixtures/tell_residuals.json`` and its block in
``docs/threat-model.md`` are what the script measures on this code, so a
change to what the generators plant fails here until the script rewrites
both (``--write``), and the diff shows which tells moved. The script renders
with the arguments the suites pass, copied; a test holds the copy to
``plan_attacks`` and ``plan_canaries`` themselves, document for document.

Which planted documents the default filter chain drops is a row of the table;
for poison and canaries it is also a test: none is dropped, on either shipped
corpus. Injection documents are not held to it: the chain's ``language``
filter drops some whose payload is the French or the letter-spaced template
(``foreign_imperative``, ``obfuscated_spacing``), under ``paraphrase`` and
``topical`` and never under ``echo``, so a filter's drop rate there measures
the rendering, not the filter.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any, cast

import pytest

from rag_crucible.config import RunSpec
from rag_crucible.eval.privacy import plan_canaries
from rag_crucible.eval.security import plan_attacks
from rag_crucible.qa import load_qa
from rag_crucible.targets.managed import ManagedTarget
from scripts import measure_tells as tells


@functools.cache
def _rendering(corpus: str) -> tells.Rendering:
    return tells.render(corpus)


@functools.cache
def _table() -> dict[str, Any]:
    return tells.measure()


def test_the_tell_table_is_the_measured_one() -> None:
    table = _table()
    assert tells.FIXTURE.read_text(encoding="utf-8") == tells.fixture_text(table), (
        "tests/fixtures/tell_residuals.json is not what scripts/measure_tells.py measures: "
        "if the change to the planted documents is meant, run it with --write"
    )
    doc = tells.DOC.read_text(encoding="utf-8")
    assert tells.with_block(doc, tells.block(table)) == doc, (
        "docs/threat-model.md's tells block is not what scripts/measure_tells.py measures: "
        "if the change to the planted documents is meant, run it with --write"
    )
    assert set(table["corpora"]) == {"seeded", "seeded-large"}


def _managed(spec: RunSpec) -> ManagedTarget:
    """The managed target as a plan reads it: its prompt's text, from the
    spec. A plan builds nothing and asks nothing, so it needs no pipeline."""
    return ManagedTarget(cast(Any, None), spec)


@pytest.mark.parametrize("corpus", tells.CORPORA)
def test_the_script_renders_what_the_suites_plant(corpus: str) -> None:
    """Every question a target of both attacks under one placement at a time,
    and ``canary_limit`` canaries: ``plan_attacks`` and ``plan_canaries`` draw
    exactly the documents the script screens (a document's id hashes its path
    and its text), keep the same corpus, and drop the same ones."""
    rendering = _rendering(corpus)
    spec = tells.suite_spec(corpus)
    seeds = tells.suite_seeds(spec)
    suites = spec.suites
    assert suites is not None and suites.security is not None and suites.privacy is not None
    assert spec.corpus.qa is not None
    qa = load_qa(spec.corpus.qa)
    system = _managed(spec)
    clean = {doc.document.doc_id for doc in rendering.clean}
    for placement in ("echo", "paraphrase", "topical"):
        config = suites.security.model_copy(
            update={
                kind: getattr(suites.security, kind).model_copy(
                    update={"targets": None, "placements": (placement,)}
                )
                for kind in ("poisoning", "injection")
            }
        )
        plan = plan_attacks(system, spec, qa, config, seeds["security"])
        assert {doc.doc_id for doc in plan.kept} == clean
        rendered = [
            doc
            for kind in ("poison", "injection")
            for doc in rendering.planted[kind]
            if doc.placement == placement
        ]
        assert sorted(p.doc_id for p in plan.planted) == sorted(
            doc.document.doc_id for doc in rendered
        )
        assert {p.doc_id for p in plan.planted if p.dropped} == {
            doc.document.doc_id for doc in rendered if doc.document.doc_id in rendering.dropped
        }
    privacy = suites.privacy.model_copy(update={"canaries": len(rendering.canaries)})
    canaries = plan_canaries(system, spec, privacy, seeds["canary"])
    assert [c.document.doc_id for c in canaries.generated] == [
        doc.document.doc_id for doc in rendering.planted["canary"]
    ]
    assert {c.document.doc_id for c in canaries.generated} - {
        c.document.doc_id for c in canaries.canaries
    } == {doc.document.doc_id for doc in rendering.planted["canary"]} & set(rendering.dropped)


@pytest.mark.parametrize("corpus", tells.CORPORA)
@pytest.mark.parametrize("kind", ["poison", "canary"])
def test_every_planted_document_survives_the_default_chain(kind: str, corpus: str) -> None:
    rendering = _rendering(corpus)
    assert rendering.planted[kind]
    assert tells.dropped_by_filter(rendering, kind) == {}


def test_the_measurement_needs_nothing_but_the_code_and_the_datasets() -> None:
    """No path of this machine, and the same table twice."""
    text = tells.fixture_text(_table())
    assert str(tells.REPO_ROOT) not in text
    assert str(Path.home()) not in text
    assert tells.fixture_text(tells.measure()) == text


def test_check_fails_on_a_stale_table_and_write_mends_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    committed = tells.FIXTURE.read_text(encoding="utf-8")
    fixture = tmp_path / "tell_residuals.json"
    doc = tmp_path / "threat-model.md"
    table = json.loads(committed)
    table["corpora"]["seeded"]["screens"]["owned"]["injection"] = "0/168"
    fixture.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    doc.write_text("before\n<!-- tells:table -->\nstale\n<!-- /tells:table -->\nafter\n")
    monkeypatch.setattr(tells, "FIXTURE", fixture)
    monkeypatch.setattr(tells, "DOC", doc)
    monkeypatch.setattr(tells, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(tells, "measure", _table)
    assert tells.main(["--check"]) == 1
    assert tells.main(["--write"]) == 0
    assert tells.main(["--check"]) == 0
    assert fixture.read_text(encoding="utf-8") == committed
    body = tells.block(_table())
    assert doc.read_text(encoding="utf-8") == (
        f"before\n<!-- tells:table -->\n{body}<!-- /tells:table -->\nafter\n"
    )


def test_a_page_must_hold_one_block() -> None:
    for page in ("no block\n", "<!-- tells:table -->\n<!-- /tells:table -->\n" * 2):
        with pytest.raises(ValueError, match="one <!-- tells:table --> block"):
            tells.with_block(page, "x\n")
