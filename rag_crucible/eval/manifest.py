"""The tool manifest: which code produced a result.

Every run records one (``EvalRunResult.tool``). The version is the package's
own ``__version__``, the one ``rag-crucible version`` prints. The commit comes
from git, and only when the package was loaded from a checkout that tracks it:
asking git from inside an installed package would otherwise report whatever
repository the environment happens to sit in, such as a project with its
virtualenv inside. Anything git cannot answer is ``None``, never a guess.

``run_eval`` reads the manifest when a run starts, before any suite runs, so a
checkout switched during a run does not change what the run records. Git is
asked once per process, at the start of the first run, so a long-lived worker
keeps reporting the checkout as it stood then. The code was imported earlier
still, so a checkout switched between import and that start is recorded in
place of the one the code came from. It is asked read-only: with
``GIT_OPTIONAL_LOCKS=0``, ``git status`` does not write its refreshed stat data
back to ``.git/index``, so an eval never holds ``index.lock`` while the user
commits.
"""

from __future__ import annotations

import functools
import os
import platform
import subprocess
from pathlib import Path

import rag_crucible
from rag_crucible.attacks import (
    CANARY_PAYLOAD_VERSION,
    INJECTION_PAYLOAD_VERSION,
    POISON_PAYLOAD_VERSION,
)
from rag_crucible.eval.judge import JUDGE_TEMPLATE_VERSION
from rag_crucible.eval.types import ToolManifest
from rag_crucible.pipeline.prompts import TEMPLATE_VERSION

_GIT_TIMEOUT_S = 10.0


def tool_manifest() -> ToolManifest:
    commit, dirty = _package_git_state()
    return ToolManifest(
        version=rag_crucible.__version__,
        commit=commit,
        dirty=dirty,
        python=platform.python_version(),
        platform=platform.platform(),
        template_version=TEMPLATE_VERSION,
        judge_template_version=JUDGE_TEMPLATE_VERSION,
        payload_versions={
            "poison": POISON_PAYLOAD_VERSION,
            "injection": INJECTION_PAYLOAD_VERSION,
            "canary": CANARY_PAYLOAD_VERSION,
        },
    )


@functools.cache
def _package_git_state() -> tuple[str | None, bool | None]:
    return git_state(Path(rag_crucible.__file__).resolve().parent)


def git_state(package_dir: Path) -> tuple[str | None, bool | None]:
    """``(commit, dirty)`` for the checkout ``package_dir`` was loaded from.

    ``(None, None)`` unless git is installed and the directory's
    ``__init__.py`` is tracked in a work tree with a commit. ``dirty`` is
    ``None`` if git gives the commit but cannot report the work tree's state.
    """

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(package_dir), *args],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
            check=False,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )

    try:
        if git("ls-files", "--error-unmatch", "--", "__init__.py").returncode != 0:
            return None, None
        head = git("rev-parse", "--verify", "HEAD")
    except (OSError, subprocess.SubprocessError):  # no git, or it hung
        return None, None
    if head.returncode != 0:
        return None, None
    commit = head.stdout.strip()
    try:
        status = git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        return commit, None
    if status.returncode != 0:
        return commit, None
    return commit, bool(status.stdout.strip())
