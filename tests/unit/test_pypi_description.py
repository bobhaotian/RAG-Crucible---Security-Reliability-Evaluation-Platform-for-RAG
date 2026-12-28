"""The README as PyPI shows it: every relative link pointed at GitHub.

PyPI renders the package's description on pypi.org, where README.md's relative
links (`docs/metrics.md`, `CHANGELOG.md`) lead nowhere. `pyproject.toml` has
hatch-fancy-pypi-readme rewrite them when the package is built. This applies
the same substitutions to README.md without building anything, so a link form
they miss, or a moved repository, fails here; `scripts/check_wheel.py` checks
the description a built wheel really carries.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Any

from scripts.check_wheel import relative_links

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"


def _project() -> dict[str, Any]:
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        loaded: dict[str, Any] = tomllib.load(handle)
    return loaded


def _hook(project: dict[str, Any]) -> dict[str, Any]:
    hook: dict[str, Any] = project["tool"]["hatch"]["metadata"]["hooks"]["fancy-pypi-readme"]
    return hook


def _as_pypi_shows(project: dict[str, Any]) -> str:
    """README.md after the hook's substitutions, applied as the plugin applies
    them: in order, each a `re.sub`, with `$HFPR_VERSION` the version built."""
    text = README.read_text(encoding="utf-8")
    version = project["project"]["version"]
    for substitution in _hook(project)["substitutions"]:
        replacement = substitution["replacement"].replace("$HFPR_VERSION", version)
        text = re.sub(substitution["pattern"], replacement, text)
    return text


def test_the_readme_is_the_only_fragment_and_is_markdown() -> None:
    project = _project()
    assert "readme" in project["project"]["dynamic"]
    assert "readme" not in project["project"]
    hook = _hook(project)
    assert hook["content-type"] == "text/markdown"
    assert hook["fragments"] == [{"path": "README.md"}]


def test_the_readme_has_relative_links_to_rewrite() -> None:
    # The test below would pass on a README with none; this one says it has some.
    assert len(relative_links(README.read_text(encoding="utf-8"))) >= 20


def test_no_relative_link_is_left_for_pypi() -> None:
    assert relative_links(_as_pypi_shows(_project())) == []


def test_each_rewritten_link_names_a_path_in_this_repository_at_the_versions_tag() -> None:
    project = _project()
    repository = project["project"]["urls"]["Repository"]
    prefix = f"{repository}/blob/v{project['project']['version']}/"
    for substitution in _hook(project)["substitutions"]:
        assert f"{repository}/blob/v$HFPR_VERSION/" in substitution["replacement"]

    before = set(re.findall(re.escape(prefix) + r"[^)\s\"]+", README.read_text(encoding="utf-8")))
    after = set(re.findall(re.escape(prefix) + r"[^)\s\"]+", _as_pypi_shows(project)))
    rewritten = sorted(after - before)

    assert len(rewritten) >= 15
    for url in rewritten:
        path = url.removeprefix(prefix).partition("#")[0]
        assert (REPO_ROOT / path).exists(), url


def test_the_rewrite_changes_nothing_but_the_links() -> None:
    project = _project()
    repository = project["project"]["urls"]["Repository"]
    prefix = f"{repository}/blob/v{project['project']['version']}/"
    original = README.read_text(encoding="utf-8")

    assert _as_pypi_shows(project).replace(prefix, "") == original
