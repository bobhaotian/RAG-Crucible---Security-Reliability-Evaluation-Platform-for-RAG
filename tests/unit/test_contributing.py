"""CONTRIBUTING.md's "Check your change" must list every check CI runs.

It said "Run what CI runs" and listed lint, type-check, the tests and the
dashboard. CI also builds the wheel and runs scripts/check_wheel.py, and builds
the Docker image and runs it. A second console script in pyproject.toml passed
every listed check, `pytest -q` included, and failed CI's wheel check.

The limit: this compares command text and runs nothing. A CI command counts as
listed when, whitespace collapsed, it is one of the shell commands in that
section's code blocks, or a recipe line of a make target they run. Installing
(`uv sync --frozen --extra serve --extra plots`, `npm install`) belongs to "Set up",
so it is not compared. Leading `NAME=value` assignments are cut on both sides: CI
gives the wheel smoke test its matrix interpreter that way, which a contributor
cannot copy.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CI = REPO_ROOT / ".github" / "workflows" / "ci.yml"

_INSTALL = {"uv sync --frozen --extra serve --extra plots", "npm install"}
_FENCE = re.compile(r"^```[A-Za-z]*\n(.*?)^```", re.MULTILINE | re.DOTALL)
_ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\?=|:=|::=|=)\s*(.*?)\s*$")
_TARGET = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*):(?!=)")
_REF = re.compile(r"\$[({]([A-Za-z_][A-Za-z0-9_]*)[)}]")
_ENV_PREFIX = re.compile(r"""^(?:[A-Za-z_][A-Za-z0-9_]*=(?:"[^"]*"|'[^']*'|\S+)\s+)+""")


def _collapse(command: str) -> str:
    return " ".join(command.split())


def _command(line: str) -> str:
    """The command a line runs, whitespace collapsed and leading assignments cut."""
    return _ENV_PREFIX.sub("", _collapse(line))


def _ci_commands() -> list[tuple[str, str]]:
    """(job, command) for every command a CI step runs, installs left out."""
    workflow = yaml.safe_load(CI.read_text(encoding="utf-8"))
    commands = []
    for job_name, job in workflow["jobs"].items():
        for step in job.get("steps", []):
            for line in str(step.get("run", "")).splitlines():
                command = _command(line)
                if command and not command.startswith("#") and command not in _INSTALL:
                    commands.append((job_name, command))
    return commands


def _check_section(text: str) -> str:
    match = re.search(r"^## Check your change\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    assert match, "CONTRIBUTING.md has no '## Check your change' section"
    return match.group(1)


def _section_commands(section: str) -> set[str]:
    """Each shell command in the section's code blocks: comments cut, `&&` split, `cd` dropped."""
    commands = set()
    for block in _FENCE.findall(section):
        for line in block.splitlines():
            for part in re.sub(r"(^|\s)#.*$", "", line).split("&&"):
                command = _command(part)
                if command and not command.startswith("cd "):
                    commands.add(command)
    return commands


def _make_recipes() -> dict[str, list[str]]:
    """Each Makefile target's recipe lines, with the file's variables expanded."""
    lines = (REPO_ROOT / "Makefile").read_text(encoding="utf-8").replace("\\\n", " ").splitlines()
    variables = {m.group(1): m.group(2) for m in map(_ASSIGN.match, lines) if m}
    recipes: dict[str, list[str]] = {}
    target = None
    for line in lines:
        if line.startswith("\t") and target is not None:
            expanded = _REF.sub(lambda ref: variables.get(ref.group(1), ref.group(0)), line)
            recipes[target].append(_collapse(expanded))
        else:
            match = _TARGET.match(line)
            target = match.group(1) if match else None
            if target is not None:
                recipes[target] = []
    return recipes


def _listed(section: str) -> set[str]:
    recipes = _make_recipes()
    listed = set()
    for command in _section_commands(section):
        listed.add(command)
        argv = shlex.split(command)
        if argv[0] == "make":
            for target in (arg for arg in argv[1:] if not arg.startswith("-") and "=" not in arg):
                assert target in recipes, f"CONTRIBUTING.md runs `make {target}`; no such target"
                listed.update(recipes[target])
    return listed


def test_contributing_lists_every_check_ci_runs() -> None:
    commands = _ci_commands()
    assert commands, "found no commands in ci.yml; the parser is broken"
    listed = _listed(_check_section((REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")))
    missing = [f"{job}: {command}" for job, command in commands if command not in listed]
    assert not missing, (
        f"CI runs checks that CONTRIBUTING.md's 'Check your change' does not list: {missing}"
    )


@pytest.mark.parametrize(
    ("section", "covers"),
    [
        ("```sh\nmake lint\n```\n", "uv run ruff format --check ."),
        ("```sh\nmake typecheck   # mypy\n```\n", "uv run mypy"),
        ("```sh\ncd dashboard && npm run build && npm test   # dashboard\n```\n", "npm test"),
        (
            "```sh\nPYTHON=.venv/bin/python bash scripts/smoke_wheel.sh w.whl\n```\n",
            "bash scripts/smoke_wheel.sh w.whl",
        ),
        ("Run `uv run mypy` in prose.\n", None),
    ],
)
def test_the_section_reader_expands_make_and_splits_commands(
    section: str, covers: str | None
) -> None:
    listed = _listed(section)
    if covers is None:
        assert listed == set()
    else:
        assert covers in listed
