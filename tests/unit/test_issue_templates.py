"""The issue forms parse, and security reports are routed away from public issues.

GitHub silently drops an issue form whose YAML it cannot read, so a broken
template would fall back to nothing without anyone noticing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = REPO_ROOT / ".github" / "ISSUE_TEMPLATE"
FORMS = sorted(p for p in TEMPLATES.glob("*.yml") if p.name != "config.yml")
FIELD_TYPES = {"markdown", "textarea", "input", "dropdown", "checkboxes"}


def _load(path: Path) -> Any:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_the_three_forms_exist() -> None:
    assert [p.name for p in FORMS] == [
        "bug_report.yml",
        "feature_request.yml",
        "measurement_question.yml",
    ]


@pytest.mark.parametrize("form", FORMS, ids=lambda p: p.name)
def test_each_form_is_a_valid_issue_form(form: Path) -> None:
    data = _load(form)
    assert isinstance(data.get("name"), str) and data["name"]
    assert isinstance(data.get("description"), str) and data["description"]
    assert isinstance(data.get("labels", []), list)
    body = data.get("body")
    assert isinstance(body, list) and body
    ids = [field["id"] for field in body if "id" in field]
    assert len(ids) == len(set(ids)), f"duplicate field ids in {form.name}"
    for field in body:
        assert field["type"] in FIELD_TYPES
        assert isinstance(field.get("attributes"), dict)
        if field["type"] != "markdown":
            assert "id" in field and field["attributes"].get("label")
        if field["type"] == "dropdown":
            assert field["attributes"].get("options")
    assert any(f["type"] != "markdown" and f.get("validations", {}).get("required") for f in body)


def test_blank_issues_are_off_and_security_goes_private() -> None:
    config = _load(TEMPLATES / "config.yml")
    assert config["blank_issues_enabled"] is False
    urls = [link["url"] for link in config["contact_links"]]
    assert any(url.endswith("/security/advisories/new") for url in urls)
    assert all(link.get("name") and link.get("about") for link in config["contact_links"])


def test_the_bug_form_routes_vulnerabilities_to_security_md() -> None:
    intro = _load(TEMPLATES / "bug_report.yml")["body"][0]["attributes"]["value"]
    assert "SECURITY.md" in intro


def test_security_md_has_a_route_that_works_while_private_reporting_is_off() -> None:
    # Private vulnerability reporting is a repository setting, and it was off
    # when SECURITY.md first pointed every report at it (the API answered
    # {"enabled": false}). With blank issues off, a reporter then had no private
    # route at all. The fallback asks for a private channel without details.
    text = (REPO_ROOT / "SECURITY.md").read_text(encoding="utf-8")
    start = text.index("## Reporting a vulnerability in rag-crucible")
    section = " ".join(text[start : text.index("\n## ", start + 1)].split())
    assert "/security/advisories/new" in section
    assert "/discussions/new" in section and "Security contact request" in section
    assert "no details" in section
    config = _load(TEMPLATES / "config.yml")
    security = next(
        link for link in config["contact_links"] if link["url"].endswith("/advisories/new")
    )
    assert "SECURITY.md" in security["about"]
