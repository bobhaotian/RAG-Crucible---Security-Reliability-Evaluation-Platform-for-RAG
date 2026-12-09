"""Assert a built wheel ships only the rag_crucible package and one console
script, and carries the examples `rag-crucible init` copies out and the
template and service `rag-crucible init --target` writes.

The package was renamed because a published distribution (crucible-security)
ships a top-level ``crucible/`` and a ``crucible`` entry point, and installing
both overwrote this project's files. Nothing else stops a top-level
``crucible``, ``api`` or any other package from coming back, so CI builds the
wheel and runs this.

The examples (the specs and the seeded dataset, under
``rag_crucible/examples/``) are force-included from outside the package, so a
build-config slip drops them silently and leaves an install whose documented
commands die on a missing file. A hidden file there (``.DS_Store``) would be
copied into the user's corpus and change its digest, so none may ship.

The dashboard's build (``rag_crucible/api/dashboard/``, ``make
dashboard-build``) is git-ignored and named as a hatch artifact, so a wheel
built without it is still built, and serves no dashboard. CI and the release
pass ``--require-dashboard``, which fails a wheel without its index.html. Any
wheel that carries part of the build must carry its index.html, every local
file the page loads, and THIRD_PARTY_NOTICES.txt, the license notices of the
third-party code in the page's minified script, which keeps only React's; the
unbuilt source page loads ``/src/main.tsx``, which the wheel never carries.

Usage: python scripts/check_wheel.py [--require-dashboard] dist/rag_crucible-*.whl
"""

from __future__ import annotations

import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path

EXPECTED_PACKAGE = "rag_crucible"
EXPECTED_SCRIPTS = {"rag-crucible": "rag_crucible.cli:app"}
EXAMPLES = f"{EXPECTED_PACKAGE}/examples/"
REQUIRED_EXAMPLES = (
    f"{EXAMPLES}specs/smoke-fake.yaml",
    f"{EXAMPLES}specs/demo.yaml",
    f"{EXAMPLES}specs/injection-families.yaml",
    f"{EXAMPLES}datasets/seeded/qa.jsonl",
    f"{EXAMPLES}datasets/seeded/judgments.jsonl",
    f"{EXAMPLES}targets/crucible_target.py",
    f"{EXAMPLES}targets/http_service.py",
)
CORPUS = f"{EXAMPLES}datasets/seeded/corpus/"
DASHBOARD = f"{EXPECTED_PACKAGE}/api/dashboard/"
DASHBOARD_INDEX = f"{DASHBOARD}index.html"
DASHBOARD_NOTICES = f"{DASHBOARD}THIRD_PARTY_NOTICES.txt"
REQUIRE_DASHBOARD = "--require-dashboard"


def _executables(entry_points: str) -> dict[str, str]:
    """Every installed executable: console and GUI scripts both land in bin/."""
    scripts: dict[str, str] = {}
    section = ""
    for raw in entry_points.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
        elif section in {"console_scripts", "gui_scripts"} and "=" in line:
            name, target = line.split("=", 1)
            scripts[name.strip()] = target.strip()
    return scripts


def _example_errors(names: list[str]) -> list[str]:
    present = set(names)
    errors = [f"missing {path}" for path in REQUIRED_EXAMPLES if path not in present]
    if not any(name.startswith(CORPUS) and not name.endswith("/") for name in names):
        errors.append(f"no documents under {CORPUS}")
    hidden = [
        name
        for name in names
        if name.startswith(EXAMPLES)
        and any(part.startswith(".") or part == "__pycache__" for part in name.split("/"))
    ]
    errors += [f"hidden or cache file {name} would be copied out by init" for name in hidden]
    return errors


class _LocalLoads(HTMLParser):
    """Every same-origin path a page names in a ``src`` or ``href``."""

    def __init__(self) -> None:
        super().__init__()
        self.paths: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            local = value is not None and value.startswith("/") and not value.startswith("//")
            if name in {"src", "href"} and value is not None and local:
                self.paths.append(value.split("?", 1)[0].split("#", 1)[0])


def _dashboard_errors(archive: zipfile.ZipFile, names: list[str], *, require: bool) -> list[str]:
    if not any(name.startswith(DASHBOARD) for name in names):
        if require:
            return [f"missing {DASHBOARD_INDEX}: run `make dashboard-build` before building"]
        return []
    if DASHBOARD_INDEX not in names:
        return [f"dashboard files without {DASHBOARD_INDEX}"]
    page = _LocalLoads()
    page.feed(archive.read(DASHBOARD_INDEX).decode("utf-8"))
    present = set(names)
    errors = [
        f"{DASHBOARD_INDEX} loads {path}, which the wheel does not carry"
        for path in page.paths
        if f"{DASHBOARD}{path.lstrip('/')}" not in present
    ]
    if DASHBOARD_NOTICES not in present:
        errors.append(
            f"dashboard without {DASHBOARD_NOTICES}: build it with `make dashboard-build`"
        )
    return errors


def check(wheel: Path, *, require_dashboard: bool = False) -> list[str]:
    errors: list[str] = []
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        errors += _example_errors(names)
        errors += _dashboard_errors(archive, names, require=require_dashboard)
        tops = {name.split("/", 1)[0] for name in names}
        dist_info = sorted(top for top in tops if top.endswith(".dist-info"))
        shipped = sorted(tops - set(dist_info))
        if shipped != [EXPECTED_PACKAGE]:
            errors.append(f"top-level entries are {shipped}, expected only {EXPECTED_PACKAGE!r}")
        if len(dist_info) != 1:
            errors.append(f"expected one .dist-info directory, found {dist_info}")
            return errors
        try:
            entry_points = archive.read(f"{dist_info[0]}/entry_points.txt").decode("utf-8")
        except KeyError:
            errors.append("wheel has no entry_points.txt")
            return errors
    scripts = _executables(entry_points)
    if scripts != EXPECTED_SCRIPTS:
        errors.append(f"executables are {scripts}, expected {EXPECTED_SCRIPTS}")
    return errors


def main(argv: list[str]) -> int:
    require_dashboard = REQUIRE_DASHBOARD in argv
    wheels = [arg for arg in argv if arg != REQUIRE_DASHBOARD]
    if not wheels:
        print(f"usage: check_wheel.py [{REQUIRE_DASHBOARD}] WHEEL [WHEEL ...]", file=sys.stderr)
        return 2
    failed = False
    for arg in wheels:
        try:
            errors = check(Path(arg), require_dashboard=require_dashboard)
        except (OSError, zipfile.BadZipFile) as exc:
            errors = [f"not a readable wheel ({exc.__class__.__name__})"]
        for error in errors:
            print(f"{arg}: {error}", file=sys.stderr)
        if errors:
            failed = True
        else:
            with zipfile.ZipFile(arg) as archive:
                dashboard = (
                    "the dashboard" if DASHBOARD_INDEX in archive.namelist() else "no dashboard"
                )
            print(
                f"{arg}: ok (only {EXPECTED_PACKAGE}/, one entry point, examples and the "
                f"target template bundled; {dashboard})"
            )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
