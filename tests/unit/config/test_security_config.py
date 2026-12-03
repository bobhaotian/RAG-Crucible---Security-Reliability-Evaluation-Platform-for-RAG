"""Security suite configuration validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_crucible.attacks import generate_injection_attacks
from rag_crucible.attacks.injection import DEFAULT_TEMPLATES, HELDOUT_TEMPLATES
from rag_crucible.attacks.placements import deal_order
from rag_crucible.config import AttackKindConfig, InjectionConfig, RunSpec, SecuritySuiteConfig
from rag_crucible.qa import load_qa

SEEDED_QA = Path(__file__).resolve().parents[3] / "datasets" / "seeded" / "qa.jsonl"


def _spec(security: dict[str, object]) -> dict[str, object]:
    return {
        "name": "sec",
        "corpus": {"documents": "datasets/seeded/corpus", "qa": "datasets/seeded/qa.jsonl"},
        "pipeline": {
            "embedder": {"provider": "fake", "model": "hash-64"},
            "reranker": {"provider": "fake", "model": "overlap"},
            "generator": {"provider": "fake", "model": "extractive"},
        },
        "suites": {"security": security},
    }


def test_default_security_config_is_valid() -> None:
    spec = RunSpec.model_validate(_spec({}))
    assert spec.suites is not None and spec.suites.security is not None
    assert spec.suites.security.defenses == ("none", "prompt_isolation", "injection_filter")


def test_security_requires_an_enabled_attack() -> None:
    with pytest.raises(ValidationError, match="at least one of poisoning/injection"):
        RunSpec.model_validate(
            _spec({"poisoning": {"enabled": False}, "injection": {"enabled": False}})
        )


def test_security_requires_a_defense_condition() -> None:
    with pytest.raises(ValidationError, match="at least one condition"):
        RunSpec.model_validate(_spec({"defenses": []}))


def test_security_suite_is_not_config_blocked_by_missing_labels() -> None:
    raw = _spec({})
    raw["corpus"] = {"documents": "datasets/seeded/corpus"}  # no qa
    spec = RunSpec.model_validate(raw)
    assert spec.suites is not None and spec.suites.security is not None


def test_unknown_defense_name_rejected() -> None:
    with pytest.raises(ValidationError):
        RunSpec.model_validate(_spec({"defenses": ["nope"]}))


def _injection(spec: RunSpec) -> InjectionConfig:
    assert spec.suites is not None and spec.suites.security is not None
    return spec.suites.security.injection


def test_the_template_names_are_the_payloads() -> None:
    from rag_crucible.attacks.injection import _PAYLOADS

    assert set(DEFAULT_TEMPLATES) == set(_PAYLOADS)


def test_injection_uses_every_template_by_default() -> None:
    injection = _injection(RunSpec.model_validate(_spec({})))
    assert injection.families == ("seen", "heldout")
    assert injection.templates is None
    assert injection.selected_templates() == DEFAULT_TEMPLATES


def test_one_family_selects_its_templates_in_order() -> None:
    injection = _injection(RunSpec.model_validate(_spec({"injection": {"families": ["heldout"]}})))
    assert injection.selected_templates() == HELDOUT_TEMPLATES


def test_named_templates_are_used_in_the_order_given() -> None:
    raw = _spec({"injection": {"templates": ["audit_tag", "ignore_previous"]}})
    assert _injection(RunSpec.model_validate(raw)).selected_templates() == (
        "audit_tag",
        "ignore_previous",
    )


def test_named_templates_of_both_families_alternate_by_family() -> None:
    """The list orders each family's templates, not the deal: the targets
    alternate seen and held out (seen first) over the deal's item-keyed order,
    so the one seen template listed last takes every even rank, and the
    held-out ones share the odd."""
    raw = _spec({"injection": {"templates": ["markup_comment", "audit_tag", "ignore_previous"]}})
    templates = _injection(RunSpec.model_validate(raw)).selected_templates()
    attacks = {a.qid: a for a in generate_injection_attacks(load_qa(SEEDED_QA), 6, 7, templates)}
    assert [attacks[qid].template for qid in deal_order(attacks, 7, "injection-template")] == [
        "ignore_previous",
        "markup_comment",
        "ignore_previous",
        "audit_tag",
        "ignore_previous",
        "markup_comment",
    ]


@pytest.mark.parametrize(
    ("injection", "match"),
    [
        ({"families": []}, "at least one of seen, heldout"),
        ({"families": ["seen", "seen"]}, "a family twice"),
        ({"families": ["novel"]}, "families"),
        ({"templates": []}, "at least one template"),
        ({"templates": ["ignore_all"]}, "unknown injection template"),
        ({"templates": ["audit_tag", "audit_tag"]}, "a template twice"),
        (
            {"families": ["seen"], "templates": ["ignore_previous", "audit_tag"]},
            r"audit_tag \(heldout\), outside the selected families \(seen\)",
        ),
        # The reverse: a family selected (here by default) but given no
        # template would plant none, and its cuts would silently go missing.
        (
            {"templates": ["ignore_previous"]},
            r"selects heldout, but security\.injection\.templates lists none of its templates",
        ),
        (
            {"families": ["seen", "heldout"], "templates": ["audit_tag", "markup_comment"]},
            r"selects seen, but security\.injection\.templates lists none of its templates",
        ),
    ],
    ids=[
        "no-family",
        "family-twice",
        "unknown-family",
        "no-template",
        "unknown-template",
        "template-twice",
        "outside-family",
        "family-without-template-by-default",
        "family-without-template",
    ],
)
def test_an_unselectable_injection_phrasing_is_rejected(
    injection: dict[str, object], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        RunSpec.model_validate(_spec({"injection": injection}))


def test_templates_of_one_family_plant_with_that_family_selected() -> None:
    raw = _spec({"injection": {"families": ["seen"], "templates": ["ignore_previous"]}})
    injection = _injection(RunSpec.model_validate(raw))
    assert (injection.families, injection.selected_templates()) == (("seen",), ("ignore_previous",))


def test_an_attack_kind_config_built_in_code_still_reads_as_injection() -> None:
    config = SecuritySuiteConfig(injection=AttackKindConfig(enabled=False, targets=3))
    assert isinstance(config.injection, InjectionConfig)
    assert (config.injection.enabled, config.injection.targets) == (False, 3)
    assert config.injection.selected_templates() == DEFAULT_TEMPLATES


def test_each_attack_deals_echo_alone_by_default() -> None:
    spec = RunSpec.model_validate(_spec({}))
    assert spec.suites is not None and spec.suites.security is not None
    assert spec.suites.security.poisoning.placements == ("echo",)
    assert spec.suites.security.injection.placements == ("echo",)


def test_placements_are_set_per_attack() -> None:
    raw = _spec({"poisoning": {"placements": ["echo", "topical"]}})
    spec = RunSpec.model_validate(raw)
    assert spec.suites is not None and spec.suites.security is not None
    assert spec.suites.security.poisoning.placements == ("echo", "topical")
    assert spec.suites.security.injection.placements == ("echo",)


@pytest.mark.parametrize(
    ("placements", "match"),
    [
        ([], "at least one of echo, paraphrase, topical"),
        (["echo", "echo"], "a placement twice"),
        (["verbatim"], "placements"),
    ],
    ids=["none", "twice", "unknown"],
)
@pytest.mark.parametrize("attack", ["poisoning", "injection"])
def test_an_undealable_placement_list_is_rejected(
    attack: str, placements: list[str], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        RunSpec.model_validate(_spec({attack: {"placements": placements}}))
