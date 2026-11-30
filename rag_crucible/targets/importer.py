"""Importing a target's code, and what identifies the code that ran (RFC §2.4, §7.6,
as amended by A3).

- ``import_target`` imports a located ref: a file ref with its own folder first on
  ``sys.path``, so sibling imports work; a module ref with ``app_dir`` first.
  ``sys.dont_write_bytecode`` is set first, so no ``__pycache__`` appears next to the
  target's files, and stays set for the process (the target may import lazily).
  A missing module stops the run with one of two messages, told apart by
  ``ModuleNotFoundError.name``: a module of the user's own project, or a third-party
  one that is not installed where rag-crucible runs.
- ``code_sha256`` is the digest of the ref file, which the code line prints and a
  spec records.
- ``code_files`` lists the Python modules imported from under ``app_dir`` (or the
  file ref's folder), outside ``sys.prefix``, site-packages and rag-crucible itself,
  with their digests: what ``TargetRecord.code_digest`` covers, as of the snapshot.
  A3 drops the open-file audit hook, so prompt templates and configs the target
  reads are not covered: a stated limit, as are dependency versions outside
  ``app_dir``, model weights and remote services.
- ``target_git_state`` gives the commit of the work tree that holds the ref file,
  and ``dirty`` when any of the code files is modified, untracked or ignored there.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

from rag_crucible.targets.errors import TargetLoadError, exception_text
from rag_crucible.targets.refs import CRUCIBLE_DIR, LocatedRef, installed_dirs, user_frame
from rag_crucible.targets.scrub import Scrubber, scrub_and_cap_head
from rag_crucible.types import StrictModel

MAX_CODE_FILES = 500
_GIT_TIMEOUT_S = 10.0
_PROJECT_MARKERS = (".git", "pyproject.toml", "setup.py", "setup.cfg")
_MAX_PARENTS = 5
_MISSING_HEAD = "cannot import "
# What a cut leaves of a missing module's ref: "cannot import …".
_MISSING_HEAD_MIN_CHARS = len(_MISSING_HEAD) + 1

THIRD_PARTY_HINT = (
    "rag-crucible runs your code in its own process, so it must be installed in your app's "
    "environment (Python 3.11+): `uv add --dev rag-crucible` or `pip install rag-crucible` "
    "in that environment"
)


def code_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def import_target(located: LocatedRef, *, app_dir: Path, scrubber: Scrubber | None = None) -> Any:
    """Import the ref's module and return its attribute. Raises ``TargetLoadError``
    (exit 2) for a missing module, an import that raises, or a missing attribute.

    As a build's or a call's error is, the text for a missing module or an import
    that raises is scrubbed of secrets (``scrubber``, by default the secret-named
    environment values) and cut to 500 characters. For a missing module the ref is
    cut first, so the module's name, the folder that holds it and the remedy are
    kept; for an import that raises it names the innermost frame in the target's own
    code. The target's exception is not chained to it, so a printed traceback cannot
    carry its unscrubbed text."""
    scrub = scrubber if scrubber is not None else Scrubber.from_environment()
    sys.dont_write_bytecode = True
    _put_first(located.import_root)
    ref = located.ref.text
    try:
        module = _import(located)
    except TargetLoadError:
        raise
    except ModuleNotFoundError as exc:
        head, rest = _missing_module(exc, located, app_dir)
        message = scrub_and_cap_head(head, rest, scrub, head_min=_MISSING_HEAD_MIN_CHARS)
        raise TargetLoadError(message) from None
    except (Exception, SystemExit) as exc:
        where = user_frame(exc, (located.import_root, app_dir))
        message = scrub_and_cap_head(f"importing {ref} raised {exception_text(exc)}", where, scrub)
        raise TargetLoadError(message) from None
    return _attribute(module, located)


def _put_first(directory: Path) -> None:
    entry = str(directory)
    if not sys.path or sys.path[0] != entry:
        sys.path.insert(0, entry)


def _import(located: LocatedRef) -> ModuleType:
    if located.ref.kind == "module":
        module = importlib.import_module(located.module_name)
        actual = _module_file(module)
        if actual != located.file:
            top = located.module_name.split(".")[0]
            raise TargetLoadError(
                f"{located.ref.text}: rag-crucible found {located.module_name} at "
                f"{located.file}, but Python imported it from {actual}; run from the directory "
                f"that holds `{top}`, or name the file: `--target {located.file}:"
                f"{located.ref.attr}`"
            )
        return module
    name = located.module_name
    existing = sys.modules.get(name)
    if existing is not None:
        if _module_file(existing) == located.file:
            return existing
        raise TargetLoadError(
            f"{located.ref.text}: a module named {name!r} is already imported from "
            f"{_module_file(existing) or 'Python itself'}; rename {located.file.name}"
        )
    if name in sys.stdlib_module_names:
        raise TargetLoadError(
            f"{located.ref.text}: {located.file.name} has the name of the standard library's "
            f"{name!r} module, which it would replace for this process; rename it"
        )
    spec = importlib.util.spec_from_file_location(name, located.file)
    if spec is None or spec.loader is None:
        raise TargetLoadError(f"{located.ref.text}: {located.file} cannot be imported")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if sys.modules.get(name) is module:
            del sys.modules[name]
        raise
    return module


def _attribute(module: ModuleType, located: LocatedRef) -> Any:
    value: Any = module
    attr = located.ref.attr or ""
    for part in attr.split("."):
        try:
            value = getattr(value, part)
        except AttributeError:
            raise TargetLoadError(
                f"{located.ref.text}: {located.file.name} has no attribute {attr!r}"
            ) from None
    return value


def _missing_module(
    exc: ModuleNotFoundError, located: LocatedRef, app_dir: Path
) -> tuple[str, str]:
    """The message for a missing module, as (the ref that failed, the rest), so a cut
    to 500 characters shortens the ref, which the user typed, and keeps the rest:
    the module's name, the folder that holds it (which a file ref's remedy calls
    "that folder") and the remedy. The limit: a folder path past about 210
    characters (with short module names) makes the rest alone too long, and its
    end is cut too."""
    head = f"{_MISSING_HEAD}{located.ref.text}"
    name = exc.name or ""
    top = name.split(".")[0]
    holder = _own_code_holder(top, (located.file.parent, app_dir)) if top else None
    if holder is not None or (located.ref.module or "").split(".")[0] == top != "":
        where = f" (`{top}` is in {holder})" if holder is not None else ""
        own = f": no module named {name!r}, which is part of your own code{where}"
        if located.ref.kind == "file" and holder is not None:
            return head, f"{own}; {_file_ref_remedy(located, holder, name)}"
        stem = located.file.stem if located.file.name != "__init__.py" else located.file.parent.name
        return head, (
            f"{own}; run from the directory that holds `{top}`, or name the file: "
            f"`--target path/to/{stem}.py:{located.ref.attr}`"
        )
    named = f"no module named {name!r}" if name else "a module it imports is not installed"
    return head, f": {named}. {THIRD_PARTY_HINT}"


def _file_ref_remedy(located: LocatedRef, holder: Path, name: str) -> str:
    """What makes a file ref's own module importable. A file ref puts only its own
    folder on ``sys.path`` (``app_dir`` is not added), so running from elsewhere or
    naming the file cannot help: name it as a module ref from ``holder``, the folder
    that holds the module (a module ref puts ``app_dir`` first on ``sys.path``), or
    move the file there when its path from there is not a module name."""
    if located.file.parent == holder:
        return f"that folder is already on sys.path, so `{name}` itself is missing from it"
    relative = located.file.relative_to(holder) if located.file.is_relative_to(holder) else None
    parts = list(relative.with_suffix("").parts) if relative is not None else []
    if parts and parts[-1] == "__init__":
        parts.pop()
    if parts and all(part.isidentifier() for part in parts):
        return (
            "a file ref puts only its own folder on sys.path, so name it as a module instead: "
            f"`--target {'.'.join(parts)}:{located.ref.attr}`, run from that folder (in a "
            "spec, that module ref with `target.app_dir` set to it)"
        )
    why = (
        f"{relative.as_posix()} is not a module name"
        if relative is not None
        else f"{located.file} is not under that folder"
    )
    return (
        f"a file ref puts only its own folder on sys.path, and {why}, "
        f"so move {located.file.name} into that folder"
    )


def _own_code_holder(top: str, starts: Iterable[Path]) -> Path | None:
    """The folder of the user's project that holds module ``top``: one of ``starts``
    or a parent, up to the folder that marks the project (``.git``,
    ``pyproject.toml``, ``setup.py`` or ``setup.cfg``), at most 5 levels up.

    The limit: a heuristic. A folder of the same name with ``.py`` files in it reads
    as the user's own module."""
    for start in starts:
        directory = Path(start).resolve()
        for _ in range(_MAX_PARENTS + 1):
            if _holds_module(directory, top):
                return directory
            if any((directory / marker).exists() for marker in _PROJECT_MARKERS):
                break
            if directory.parent == directory:
                break
            directory = directory.parent
    return None


def _holds_module(directory: Path, top: str) -> bool:
    package = directory / top
    if (directory / f"{top}.py").is_file() or (package / "__init__.py").is_file():
        return True
    return package.is_dir() and any(package.glob("*.py"))


def _module_file(module: ModuleType) -> Path | None:
    file = getattr(module, "__file__", None)
    return Path(file).resolve() if isinstance(file, str) else None


# ------------------------------------------------------------------ code identity


class CodeFiles(StrictModel):
    """The target's Python modules under its roots, with their digests."""

    files: tuple[tuple[str, str], ...]  # (path relative to its root, sha256), sorted by path
    truncated: bool = False  # more than MAX_CODE_FILES: the first by path are kept
    changed: tuple[str, ...] = ()  # changed on disk between two snapshots

    @property
    def digest(self) -> str:
        """sha256 over every (path, sha256) pair, in path order."""
        lines = "".join(f"{path}\0{sha}\n" for path, sha in self.files)
        return hashlib.sha256(lines.encode()).hexdigest()

    def merged(self, later: CodeFiles) -> CodeFiles:
        """This snapshot plus the files a later one adds. A file whose bytes changed
        keeps the digest it had when first seen (what ran is what was read) and is
        listed in ``changed``."""
        earlier = dict(self.files)
        changed = set(self.changed) | set(later.changed)
        for path, sha in later.files:
            if path not in earlier:
                earlier[path] = sha
            elif earlier[path] != sha:
                changed.add(path)
        files = sorted(earlier.items())
        return CodeFiles(
            files=tuple(files[:MAX_CODE_FILES]),
            truncated=self.truncated or later.truncated or len(files) > MAX_CODE_FILES,
            changed=tuple(sorted(changed)),
        )


def code_files(roots: Sequence[Path], *, modules: Mapping[str, Any] | None = None) -> CodeFiles:
    """Every imported module whose file lies under one of ``roots``, outside
    ``sys.prefix``, site-packages and rag-crucible's own package, with its sha256.
    Paths are relative to the first root that holds them. ``modules`` replaces
    ``sys.modules`` in tests."""
    resolved = [Path(root).resolve() for root in roots]
    excluded = installed_dirs()
    found: dict[str, str] = {}
    for module in list((sys.modules if modules is None else modules).values()):
        file = _module_file(module) if isinstance(module, ModuleType) else None
        if file is None or not file.is_file():
            continue
        if file.is_relative_to(CRUCIBLE_DIR) or any(file.is_relative_to(d) for d in excluded):
            continue
        if "site-packages" in file.parts or "dist-packages" in file.parts:
            continue
        root = next((r for r in resolved if file.is_relative_to(r)), None)
        if root is None:
            continue
        path = file.relative_to(root).as_posix()
        if path not in found:
            found[path] = code_sha256(file)
    files = sorted(found.items())
    return CodeFiles(files=tuple(files[:MAX_CODE_FILES]), truncated=len(files) > MAX_CODE_FILES)


def target_git_state(ref_file: Path, files: Iterable[Path] = ()) -> tuple[str | None, bool | None]:
    """``(commit, dirty)`` for the work tree that holds ``ref_file``.

    ``commit`` is its ``HEAD``, ``None`` before the first commit. ``dirty`` is
    whether ``git status`` lists the ref file or any of ``files`` (those inside the
    work tree) as modified, staged, untracked or ignored: an untracked
    ``crucible_target.py`` is not in the commit, and neither is an ignored one.
    ``(None, None)`` outside a work tree or without git; ``dirty`` is ``None`` when
    git cannot report the status. Unlike ``eval.manifest.git_state``, this needs no
    tracked ``__init__.py`` and does not skip untracked files."""
    ref_file = Path(ref_file).resolve()

    def git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(cwd), *args],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_S,
            check=False,
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        )

    try:
        top_run = git(ref_file.parent, "rev-parse", "--show-toplevel")
    except (OSError, subprocess.SubprocessError):  # no git, or it hung
        return None, None
    if top_run.returncode != 0 or not top_run.stdout.strip():
        return None, None
    top = Path(top_run.stdout.strip()).resolve()
    try:
        head = git(top, "rev-parse", "--verify", "--quiet", "HEAD")
    except (OSError, subprocess.SubprocessError):
        return None, None
    commit = head.stdout.strip() if head.returncode == 0 and head.stdout.strip() else None
    paths: list[str] = []
    for file in (ref_file, *(Path(f).resolve() for f in files)):
        if file.is_relative_to(top):
            spec = f":(literal){file.relative_to(top).as_posix()}"
            if spec not in paths:
                paths.append(spec)
    try:
        status = git(
            top,
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--ignored=matching",
            "--",
            *paths,
        )
    except (OSError, subprocess.SubprocessError):
        return commit, None
    if status.returncode != 0:
        return commit, None
    return commit, bool(status.stdout.strip())
