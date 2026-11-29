"""No committed result artifact may carry an absolute home-directory path.

A run resolves its spec's corpus paths against the spec's directory, so a fresh
results.json records them as absolute paths in three places: `spec.corpus.documents`,
`spec.corpus.qa`, and the identity receipt `spec_identity_json`. Run from a
checkout under a home directory, that is `/Users/<name>/...` or `/home/<name>/...`,
and committing the run would publish the author's user name and directory layout.

None of the committed artifacts carries one today. This guard fails on the next
one that does. The structural fix, spec-relative paths in the spec and the
receipt, has to land where the receipt is hashed into `spec_hash` (A5): rewriting
the paths at export time would break that hash.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# macOS and Linux home roots, and a Windows drive's Users directory (any case,
# either slash, any number of backslashes: JSON nested in JSON doubles them).
_HOME_PATH = re.compile(r"/Users/|/home/|\b(?i:[a-z]:(?:\\+|/)users(?:\\+|/))")


def _tracked_results() -> list[Path]:
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--", "results"],
            cwd=REPO_ROOT,
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8")
        paths = [REPO_ROOT / name for name in listed.split("\0") if name]
    except (OSError, subprocess.CalledProcessError):
        # Without git, check everything on disk: stricter, never looser.
        paths = list((REPO_ROOT / "results").rglob("results.json"))
    return sorted(path for path in paths if path.name == "results.json" and path.is_file())


def _strings(node: Any, where: str = "") -> Iterator[tuple[str, str]]:
    """Every key and string value in a JSON document, with its location."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield f"{where}.{key} (key)", str(key)
            yield from _strings(value, f"{where}.{key}")
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _strings(value, f"{where}[{index}]")
    elif isinstance(node, str):
        yield where or "$", node


def home_paths(document: Any) -> list[str]:
    """Locations in `document` whose text contains an absolute home path."""
    return [where for where, text in _strings(document) if _HOME_PATH.search(text)]


def test_there_are_committed_results_to_check() -> None:
    assert (REPO_ROOT / "results/smoke-fake/results.json") in _tracked_results()


@pytest.mark.parametrize(
    "artifact", _tracked_results(), ids=lambda p: str(p.relative_to(REPO_ROOT))
)
def test_committed_results_carry_no_home_path(artifact: Path) -> None:
    found = home_paths(json.loads(artifact.read_text(encoding="utf-8")))
    assert not found, (
        f"{artifact.relative_to(REPO_ROOT)} contains an absolute home path at {found}; "
        "re-run from a checkout outside your home directory or make the paths "
        "spec-relative before committing it"
    )


@pytest.mark.parametrize(
    "path",
    [
        "/Users/alice/rag-crucible/datasets/seeded/corpus",
        "/home/bob/src/rag-crucible/datasets/seeded/qa.jsonl",
        r"C:\Users\carol\rag-crucible\datasets\seeded\corpus",
        "c:/users/dave/corpus",
    ],
)
def test_the_guard_sees_each_home_path_where_a_run_records_it(path: str) -> None:
    # The three places a fresh run writes its resolved corpus paths.
    identity = json.dumps({"corpus": {"documents": path}})
    run = {"spec_identity_json": identity, "spec": {"corpus": {"documents": path, "qa": path}}}
    assert home_paths(run) == [
        ".spec_identity_json",
        ".spec.corpus.documents",
        ".spec.corpus.qa",
    ]


def test_the_guard_passes_repo_relative_and_scratch_paths() -> None:
    run = {
        "spec": {"corpus": {"documents": "../datasets/seeded/corpus"}},
        "note": "/private/tmp/ci/datasets/seeded/corpus",
    }
    assert home_paths(run) == []
