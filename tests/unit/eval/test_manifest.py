"""The tool manifest names the code that produced a result, and says nothing
it does not know: a commit git cannot give is ``None``, not a guess."""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

import pytest

import rag_crucible
from rag_crucible.eval.judge import JUDGE_TEMPLATE_VERSION
from rag_crucible.eval.manifest import _package_git_state, git_state, tool_manifest
from rag_crucible.pipeline.prompts import TEMPLATE_VERSION


@pytest.fixture
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A directory git does not search above, so a repository the test run
    happens to sit in is never discovered."""
    root = tmp_path.resolve()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(root.parent))
    return root


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.test",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _package(root: Path) -> Path:
    package = root / "pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text('__version__ = "0"\n', encoding="utf-8")
    return package


def _checkout(root: Path) -> tuple[Path, str]:
    package = _package(root)
    _git(root, "init", "-q")
    _git(root, "add", "pkg/__init__.py")
    _git(root, "commit", "-q", "-m", "init")
    return package, _git(root, "rev-parse", "HEAD")


def test_a_clean_checkout_gives_its_commit(isolated: Path) -> None:
    package, head = _checkout(isolated)
    assert git_state(package) == (head, False)


def test_an_untracked_file_does_not_make_a_checkout_dirty(isolated: Path) -> None:
    package, head = _checkout(isolated)
    (package / "scratch.py").write_text("x = 1\n", encoding="utf-8")
    assert git_state(package) == (head, False)


def test_a_changed_tracked_file_makes_it_dirty(isolated: Path) -> None:
    package, head = _checkout(isolated)
    (package / "__init__.py").write_text('__version__ = "1"\n', encoding="utf-8")
    assert git_state(package) == (head, True)


def test_asking_git_does_not_write_to_the_checkout(isolated: Path) -> None:
    """Every eval asks git about the user's own checkout. A plain ``git
    status`` refreshes stale stat data and rewrites ``.git/index`` under
    ``index.lock``, so a ``git commit`` the user runs at that moment fails."""
    package, head = _checkout(isolated)
    init = package / "__init__.py"
    os.utime(init, (1_000_000_000, 1_000_000_000))  # content unchanged, stat stale
    index = isolated / ".git" / "index"
    before = index.stat()
    assert git_state(package) == (head, False)
    after = index.stat()
    assert (after.st_ino, after.st_mtime_ns, after.st_size) == (
        before.st_ino,
        before.st_mtime_ns,
        before.st_size,
    )
    assert not (isolated / ".git" / "index.lock").exists()


def test_outside_a_checkout_the_commit_is_unknown(isolated: Path) -> None:
    assert git_state(_package(isolated)) == (None, None)


def test_a_repository_that_does_not_track_the_package_gives_no_commit(isolated: Path) -> None:
    """An installed package inside someone else's repository, such as a
    project with its virtualenv inside, must not report that project's commit."""
    (isolated / "README.md").write_text("a project\n", encoding="utf-8")
    _git(isolated, "init", "-q")
    _git(isolated, "add", "README.md")
    _git(isolated, "commit", "-q", "-m", "init")
    package = _package(isolated / ".venv" / "site-packages")
    assert git_state(package) == (None, None)


def test_a_repository_with_no_commit_gives_none(isolated: Path) -> None:
    package = _package(isolated)
    _git(isolated, "init", "-q")
    _git(isolated, "add", "pkg/__init__.py")
    assert git_state(package) == (None, None)


def test_without_git_the_commit_is_unknown(isolated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package, _ = _checkout(isolated)

    def no_git(*_: object, **__: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    assert git_state(package) == (None, None)


def test_a_commit_whose_work_tree_git_cannot_report_has_unknown_dirtiness(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package, head = _checkout(isolated)
    run = subprocess.run

    def status_hangs(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        if "status" in args:
            raise subprocess.TimeoutExpired(args, 10.0)
        return run(args, **kwargs)  # type: ignore[call-overload,no-any-return]

    monkeypatch.setattr(subprocess, "run", status_hangs)
    assert git_state(package) == (head, None)


def test_the_manifest_records_this_build() -> None:
    _package_git_state.cache_clear()
    tool = tool_manifest()
    assert tool.version == rag_crucible.__version__
    assert tool.template_version == TEMPLATE_VERSION == "baseline-v2"
    assert tool.judge_template_version == JUDGE_TEMPLATE_VERSION
    assert tool.python == platform.python_version()
    assert tool.platform == platform.platform()
    package_dir = Path(rag_crucible.__file__).resolve().parent
    assert (tool.commit, tool.dirty) == git_state(package_dir)
    if tool.commit is None:
        assert tool.dirty is None, "no commit, so nothing to be dirty against"
