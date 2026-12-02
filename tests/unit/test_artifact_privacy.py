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

A home path also reaches a receipt written the way a tool writes a path into a
directory name, each slash a dash (and a Windows drive's colon and backslashes):
a run started inside such a directory, as in an agent's per-project scratch
directory, records it in its corpus paths. The guard refuses a path segment
that starts with a dash (the root's slash) or with a drive letter and two
dashes and holds `Users` or `home`, in any case, as one of its dash-separated
words, followed by a name: the dashed form of a macOS, Linux or Windows home
path (a drive's colon a dash too, so two dashes follow its letter), and of a
home root below the filesystem root, such as a `home` directory under `/var` or
a `Users` directory on a mounted volume. No committed artifact carries that
form either. A home root by another name (`/export/<name>`, say) is caught in
neither form.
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


# The same paths written into a directory name: each slash a dash, and a
# Windows drive's colon and backslashes too. Such a name is one path segment
# (it starts the text or follows a slash, backslash, space or quote) that
# starts with the root's dash, or with a drive letter, either case, and two
# dashes; somewhere after that, `Users` or `home`, any case, stands between
# two dashes and a name follows. So a home root below the filesystem root
# (`/var/home`, `/usr/home`, `/Volumes/<disk>/Users`) is caught too, and a
# dash word inside a segment (take-home pay, `--home-dir`) is not.
_DASHED_HOME = re.compile(
    r"(?:^|[/\\\s\"'])(?:-(?!-)|(?i:[a-z])--)(?:[^/\\\s]*?-)?(?i:users|home)-[^\s/\\-]"
)


def home_paths(document: Any) -> list[str]:
    """Locations in `document` whose text contains an absolute home path, as a
    path or written into a directory name."""
    return [
        where
        for where, text in _strings(document)
        if _HOME_PATH.search(text) or _DASHED_HOME.search(text)
    ]


def test_there_are_committed_results_to_check() -> None:
    assert (REPO_ROOT / "results/smoke-fake/results.json") in _tracked_results()


@pytest.mark.parametrize(
    "artifact", _tracked_results(), ids=lambda p: str(p.relative_to(REPO_ROOT))
)
def test_committed_results_carry_no_home_path(artifact: Path) -> None:
    found = home_paths(json.loads(artifact.read_text(encoding="utf-8")))
    assert not found, (
        f"{artifact.relative_to(REPO_ROOT)} contains an absolute home path at {found}; "
        "re-run from a checkout outside your home directory, and from no directory "
        "whose name encodes one, or make the paths spec-relative before committing it"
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


def _dashed(*parts: str) -> str:
    """A path's parts joined the way a tool writes a path into a directory
    name: by dashes, a drive's colon a dash too."""
    return "-".join(parts).replace(":", "-")


@pytest.mark.parametrize(
    "parts",
    [
        ("", "Users", "alice", "src", "rag-crucible"),
        ("", "home", "bob", "rag-crucible"),
        ("C:", "Users", "carol", "rag-crucible"),
        # Home roots below the filesystem root: Fedora Atomic's /var/home,
        # FreeBSD's /usr/home, a macOS home on another volume.
        ("", "var", "home", "bob", "rag-crucible"),
        ("", "usr", "home", "bob", "rag-crucible"),
        ("", "Volumes", "Data", "Users", "alice", "rag-crucible"),
        # A lowercase drive letter, as some terminals report it, and a
        # lowercase Users.
        ("c:", "Users", "carol", "rag-crucible"),
        ("C:", "users", "carol", "rag-crucible"),
    ],
    ids=[
        "macos",
        "linux",
        "windows",
        "var-home",
        "usr-home",
        "other-volume",
        "lowercase-drive",
        "lowercase-users",
    ],
)
def test_the_guard_sees_a_home_path_written_into_a_directory_name(
    parts: tuple[str, ...],
) -> None:
    # A run started inside a scratch directory named after a home checkout
    # records that name in its corpus paths, under a root no other form
    # matches.
    path = f"/private/tmp/agent-501/{_dashed(*parts)}/wt/run/datasets/seeded-large/corpus"
    assert _HOME_PATH.search(path) is None
    identity = json.dumps({"corpus": {"documents": path}})
    run = {"spec_identity_json": identity, "spec": {"corpus": {"documents": path, "qa": path}}}
    assert home_paths(run) == [
        ".spec_identity_json",
        ".spec.corpus.documents",
        ".spec.corpus.qa",
    ]
    # A relative path that starts with the encoded name is one too.
    assert home_paths({"note": f"{_dashed(*parts)}/datasets"}) == [".note"]


@pytest.mark.parametrize(
    "text",
    [
        "Staff on take-home pay work from a work-from-home desk.",
        "the max-users-per-tenant setting",
        "/srv/home-lab/datasets/seeded/corpus",
        "/private/tmp/ci/build-home-1/corpus",
        "A-home-office",
        "drive C-home-share",  # one dash after a drive letter is not its colon
        "pass --home-dir to override it",  # an option, not an encoded root
        "an x-users-y label",
        "a -5 to -10 range",
        "/private/tmp/rc-l6/datasets/seeded-large/corpus",
    ],
)
def test_the_guard_passes_a_dash_word_that_is_no_home_path(text: str) -> None:
    assert home_paths({"answer": text}) == []
