"""scripts/check_wheel.py on synthetic wheels: the package-layout rules, the
bundled examples `rag-crucible init` needs, the dashboard build `serve`
serves at /, with its third-party notices, and the description PyPI shows,
which may hold no relative link."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from scripts.check_wheel import (
    DASHBOARD_INDEX,
    DASHBOARD_NOTICES,
    REQUIRED_EXAMPLES,
    check,
    main,
    relative_links,
)

DIST_INFO = "rag_crucible-0.1.0.dist-info"
ENTRY_POINTS = "[console_scripts]\nrag-crucible = rag_crucible.cli:app\n"
CORPUS_DOC = "rag_crucible/examples/datasets/seeded/corpus/kb/doc.md"
METADATA_HEADERS = (
    "Metadata-Version: 2.4\nName: rag-crucible\nVersion: 0.1.0\n"
    "Description-Content-Type: text/markdown"
)
GITHUB = "https://github.com/example/rag-crucible/blob/v0.1.0"


# A page as `vite build` writes it: its script and stylesheet hashed under /assets/.
BUILT_PAGE = (
    '<!doctype html><html><head><link rel="icon" href="/favicon.svg" />'
    '<script type="module" crossorigin src="/assets/index-a1.js"></script>'
    '<link rel="stylesheet" href="/assets/index-b2.css"></head>'
    '<body><div id="root"></div></body></html>'
)
DASHBOARD_FILES = [
    "rag_crucible/api/dashboard/favicon.svg",
    "rag_crucible/api/dashboard/assets/index-a1.js",
    "rag_crucible/api/dashboard/assets/index-b2.css",
]


def _wheel(
    tmp_path: Path,
    names: list[str],
    *,
    name: str = "w.whl",
    page: str | None = None,
    description: str | None = None,
) -> Path:
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as archive:
        for entry in names:
            archive.writestr(entry, "x")
        if page is not None:
            archive.writestr(DASHBOARD_INDEX, page)
        archive.writestr(f"{DIST_INFO}/entry_points.txt", ENTRY_POINTS)
        if description is not None:
            archive.writestr(f"{DIST_INFO}/METADATA", f"{METADATA_HEADERS}\n\n{description}")
    return path


def _complete() -> list[str]:
    return ["rag_crucible/__init__.py", *REQUIRED_EXAMPLES, CORPUS_DOC]


def test_a_complete_wheel_passes(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, _complete())
    assert check(wheel) == []
    assert main([str(wheel)]) == 0


def test_a_wheel_without_the_examples_fails(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, ["rag_crucible/__init__.py"])

    errors = check(wheel)

    assert "missing rag_crucible/examples/specs/smoke-fake.yaml" in errors
    assert "missing rag_crucible/examples/datasets/seeded/qa.jsonl" in errors
    assert "no documents under rag_crucible/examples/datasets/seeded/corpus/" in errors
    assert main([str(wheel)]) == 1


def test_each_required_example_is_required(tmp_path: Path) -> None:
    for required in REQUIRED_EXAMPLES:
        names = [n for n in _complete() if n != required]
        assert check(_wheel(tmp_path, names)) == [f"missing {required}"], required


def test_a_hidden_or_cache_file_in_the_examples_fails(tmp_path: Path) -> None:
    hidden = "rag_crucible/examples/datasets/seeded/corpus/.DS_Store"
    cache = "rag_crucible/examples/__pycache__/x.pyc"

    errors = check(_wheel(tmp_path, [*_complete(), hidden, cache]))

    assert errors == [
        f"hidden or cache file {hidden} would be copied out by init",
        f"hidden or cache file {cache} would be copied out by init",
    ]


def test_another_top_level_package_still_fails(tmp_path: Path) -> None:
    errors = check(_wheel(tmp_path, [*_complete(), "crucible/__init__.py"]))
    assert errors == [
        "top-level entries are ['crucible', 'rag_crucible'], expected only 'rag_crucible'"
    ]


def test_a_wheel_without_the_dashboard_fails_only_when_it_is_required(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _wheel(tmp_path, _complete())

    assert check(wheel) == []
    assert main([str(wheel)]) == 0
    assert "no dashboard" in capsys.readouterr().out
    assert check(wheel, require_dashboard=True) == [
        f"missing {DASHBOARD_INDEX}: run `make dashboard-build` before building"
    ]
    assert main(["--require-dashboard", str(wheel)]) == 1


def test_a_built_dashboard_passes_when_required(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wheel = _wheel(tmp_path, [*_complete(), *DASHBOARD_FILES, DASHBOARD_NOTICES], page=BUILT_PAGE)

    assert check(wheel, require_dashboard=True) == []
    assert main(["--require-dashboard", str(wheel)]) == 0
    assert "the dashboard)" in capsys.readouterr().out


def test_every_file_the_page_loads_must_ship(tmp_path: Path) -> None:
    for missing in DASHBOARD_FILES:
        names = [*_complete(), *(n for n in DASHBOARD_FILES if n != missing), DASHBOARD_NOTICES]
        loaded = "/" + missing.removeprefix("rag_crucible/api/dashboard/")

        errors = check(_wheel(tmp_path, names, page=BUILT_PAGE))

        assert errors == [f"{DASHBOARD_INDEX} loads {loaded}, which the wheel does not carry"]


def test_the_unbuilt_source_page_fails(tmp_path: Path) -> None:
    # dashboard/index.html before `vite build`: the wheel never carries its source.
    source = '<script type="module" src="/src/main.tsx"></script>'

    errors = check(_wheel(tmp_path, [*_complete(), DASHBOARD_NOTICES], page=source))

    assert errors == [f"{DASHBOARD_INDEX} loads /src/main.tsx, which the wheel does not carry"]


def test_a_built_dashboard_without_its_notices_fails(tmp_path: Path) -> None:
    # The page's minified script keeps only React's license comments; the
    # notices file carries the rest, so a wheel with the build must carry it.
    wheel = _wheel(tmp_path, [*_complete(), *DASHBOARD_FILES], page=BUILT_PAGE)
    missing = f"dashboard without {DASHBOARD_NOTICES}: build it with `make dashboard-build`"

    assert check(wheel) == [missing]
    assert check(wheel, require_dashboard=True) == [missing]
    assert main(["--require-dashboard", str(wheel)]) == 1


def test_dashboard_files_without_the_page_fail(tmp_path: Path) -> None:
    errors = check(_wheel(tmp_path, [*_complete(), *DASHBOARD_FILES]))

    assert errors == [f"dashboard files without {DASHBOARD_INDEX}"]


def test_a_description_whose_links_are_absolute_passes(tmp_path: Path) -> None:
    description = (
        "# rag-crucible\n\n"
        f"See [the changelog]({GITHUB}/CHANGELOG.md), [install](#install) and "
        f'<a href="{GITHUB}/docs/threat-model.md">the threat model</a>.\n\n'
        '<img src="https://raw.githubusercontent.com/example/rag-crucible/main/banner.png">\n\n'
        "Write to [us](mailto:someone@example.com).\n\n"
        # A link shown as an example, in a code span and in a fenced block, is not a link.
        "A relative link is written `[text](docs/metrics.md)`:\n\n"
        "```md\n[text](docs/metrics.md)\n```\n"
    )
    wheel = _wheel(tmp_path, _complete(), description=description)

    assert check(wheel) == []
    assert main([str(wheel)]) == 0


def test_a_description_with_a_relative_link_fails(tmp_path: Path) -> None:
    description = (
        f"See [the changelog](CHANGELOG.md) and [metrics]({GITHUB}/docs/metrics.md).\n"
        '<a href="docs/threat-model.md">Threat model</a> <img src="docs/assets/a.png">\n'
    )
    wheel = _wheel(tmp_path, _complete(), description=description)

    errors = check(wheel)

    assert len(errors) == 1
    assert "3 relative link(s)" in errors[0]
    assert "(first: CHANGELOG.md)" in errors[0]
    assert "fancy-pypi-readme" in errors[0]
    assert main([str(wheel)]) == 1
    assert relative_links(description) == [
        "CHANGELOG.md",
        "docs/threat-model.md",
        "docs/assets/a.png",
    ]


def test_metadata_without_a_description_fails(tmp_path: Path) -> None:
    wheel = _wheel(tmp_path, _complete(), description="  \n")

    assert check(wheel) == [
        "METADATA has no description: this version's page on PyPI would be empty"
    ]
