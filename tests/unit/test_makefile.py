"""No make target may write an evaluation into a committed results directory.

`make demo` and `make demo-fake` used to pass `--out results/demo` and
`--out results/smoke-fake`, the very directories the README cites, so one
run replaced a committed artifact (new run id, new spec_hash, different
numbers) and the artifact tests still passed on the overwritten file. The
committed artifacts are historical evidence and stay read-only; a fresh run
goes to a git-ignored directory beside them.
"""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MAKEFILE = REPO_ROOT / "Makefile"

_ASSIGN = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:\?=|:=|::=|=)\s*(.*?)\s*$")
_REF = re.compile(r"\$[({]([A-Za-z_][A-Za-z0-9_]*)[)}]")


def _logical_lines() -> list[str]:
    """The Makefile's lines with backslash continuations joined."""
    return MAKEFILE.read_text(encoding="utf-8").replace("\\\n", " ").splitlines()


def _variables() -> dict[str, str]:
    variables: dict[str, str] = {}
    for line in _logical_lines():
        if line.startswith("\t"):
            continue
        match = _ASSIGN.match(line)
        if match:
            variables[match.group(1)] = match.group(2)
    return variables


def _expand(text: str, variables: dict[str, str]) -> str:
    for _ in range(10):
        expanded = _REF.sub(lambda m: variables.get(m.group(1), m.group(0)), text)
        if expanded == text:
            break
        text = expanded
    assert not _REF.search(text), f"unresolved make variable in {text!r}"
    return text


def _eval_commands() -> list[list[str]]:
    """Every `rag-crucible eval` recipe line, variables expanded, as argv."""
    variables = _variables()
    commands = []
    for line in _logical_lines():
        if not line.startswith("\t") or "rag-crucible" not in line:
            continue
        argv = shlex.split(_expand(line.strip().lstrip("@-"), variables))
        if "rag-crucible" in argv and "eval" in argv[argv.index("rag-crucible") + 1 :]:
            commands.append(argv)
    return commands


def _out_dirs() -> list[str]:
    outs = []
    for argv in _eval_commands():
        assert "--out" in argv, (
            f"`{shlex.join(argv)}` has no --out, so it defaults to results/<spec name>, "
            "a committed directory"
        )
        outs.append(argv[argv.index("--out") + 1])
    return outs


def test_the_demo_targets_are_found() -> None:
    # Guards the parser: the targets this file exists for must be seen.
    assert len(_eval_commands()) >= 2


def test_no_make_target_writes_into_results() -> None:
    for out in _out_dirs():
        parts = Path(out).parts
        assert parts and parts[0] not in {"results", "/"} and ".." not in parts, (
            f"--out {out} lands in or beside the committed results/ tree"
        )


def test_every_make_output_directory_is_git_ignored() -> None:
    for out in _out_dirs():
        try:
            ignored = subprocess.run(
                ["git", "check-ignore", "-q", "--no-index", f"{out}/results.json"],
                cwd=REPO_ROOT,
                capture_output=True,
            ).returncode
        except OSError:
            pytest.skip("git is not available")
        if ignored == 128:
            pytest.skip("not a git checkout")
        assert ignored == 0, f"--out {out} is not git-ignored, so its run could be committed"
