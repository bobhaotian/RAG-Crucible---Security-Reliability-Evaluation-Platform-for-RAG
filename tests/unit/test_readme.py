"""The README is the front page: it finds everything, and claims nothing alone.

It once held every manual this project has, 1,504 lines with no contents. The
manuals are pages under docs/ now, so what has to hold is that a reader can get
from the README to each of them, and that a number it quotes is one the results
page or its source backs.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from rag_crucible.config import PolicyConfig
from scripts import recompute_experiments as rx

REPO_ROOT = Path(__file__).resolve().parents[2]
README = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
_FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)


def _section(title: str) -> str:
    return README.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def test_the_contents_link_every_section() -> None:
    sections = re.findall(r"^## (.+)$", _FENCE.sub("", README), re.MULTILINE)
    assert sections[0] == "Contents"
    linked = re.findall(r"\[([^\]]+)\]\(#[^)]+\)", _section("Contents"))
    assert sorted(linked) == sorted(sections[1:])


def test_the_documentation_table_links_every_page_under_docs() -> None:
    linked = set(re.findall(r"\]\((docs/[^)#]+)", _section("Documentation")))
    pages = {f"docs/{p.name}" for p in (REPO_ROOT / "docs").glob("*.md")}
    # How a pull request is reviewed, which CONTRIBUTING.md links.
    assert linked == pages - {"docs/pull-request-workflow.md"}


def test_the_readmes_counts_are_the_ones_the_committed_runs_give() -> None:
    assert rx.drift(rx.README) == []


def _numbers(text: str) -> set[str]:
    """Every word holding a digit, link targets left out."""
    return set(
        re.findall(r"[\w.%–-]*\d[\w%–-]*(?:\.\d[\w%–-]*)*", re.sub(r"\]\([^)]*\)", "]", text))
    )


def test_the_measured_section_quotes_no_number_the_results_page_does_not() -> None:
    results = (REPO_ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    quoted = _numbers(_section("Measured results"))
    assert len(quoted) >= 12
    assert sorted(quoted - _numbers(results)) == []


def test_the_policy_example_is_one_the_config_takes() -> None:
    [block] = re.findall(r"```yaml\n(policy:.*?)```", _section("Gate a run in CI"), re.DOTALL)
    policy = PolicyConfig.model_validate(yaml.safe_load(block)["policy"])
    assert [rule.metric for rule in policy.metrics] == ["recall@5", "injection_compliance_rate"]
