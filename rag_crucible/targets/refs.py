"""Target refs: what ``--target X`` or a spec's ``build:`` names, which file holds
it, whether that file may be run, and whether the object builds a lab or answers
questions (RFC §2.4, as amended by A3).

- ``parse_ref`` reads the text: ``http(s)://…`` (an HTTP target), a ``.yaml``/``.yml``
  file holding a ``target:`` block, ``path/to/file.py:attr`` (a file ref) or
  ``pkg.module:attr`` (a module ref). Nothing is read from disk.
- ``locate`` finds the ref's file without importing anything. A module ref is looked
  up by walking ``app_dir`` and then ``sys.path`` for ``pkg/module.py`` or
  ``pkg/module/__init__.py``, without importing any parent package
  (``importlib.util.find_spec`` would run ``pkg/__init__.py``), so the code line can
  name the file and its digest before any of the target's code runs.
- ``check_location``: the file must lie under the spec's folder, ``app_dir`` or the
  current directory (for ``scan``, the current directory), and never under the corpus
  folder, which is pinned by a digest over every file.
- ``mode_of`` reads the imported object's signature (A3: refs are resolved by
  importing them, after the code line is printed). A spec names the mode by its key
  (``build:``, ``answer:``, ``url:``) and never needs it.

A3 drops the static (AST) reading of the attribute and the site-packages refusal:
the API refuses every Python target, so an untrusted caller cannot name one, and a
ref typed on the command line, or written in your own spec, is your consent to run
that code.
"""

from __future__ import annotations

import ast
import collections.abc
import functools
import inspect
import sys
import sysconfig
import traceback
import typing
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import rag_crucible
from rag_crucible.targets.errors import TargetLoadError
from rag_crucible.types import StrictModel

RefKind = Literal["file", "module", "url", "spec"]
Mode = Literal["lab", "connected"]

LAB_NAMES = ("documents", "docs", "corpus")
CONNECTED_NAMES = ("question", "query", "q", "prompt", "text")
REF_FORMS = "path/to/file.py:attr or package.module:attr"
CRUCIBLE_DIR = Path(rag_crucible.__file__).resolve().parent


class TargetRef(StrictModel):
    """A ref as written, parsed; nothing about it has been read from disk."""

    text: str
    kind: RefKind
    path: Path | None = None  # file ref: the .py as written; spec: the YAML file
    module: str | None = None  # module ref: the dotted module name
    attr: str | None = None  # file or module ref: the attribute, possibly dotted
    url: str | None = None


class LocatedRef(StrictModel):
    """A file or module ref with the file that holds it."""

    ref: TargetRef
    file: Path  # absolute, symlinks resolved
    module_name: str  # the name it is imported under
    import_root: Path  # put first on sys.path for the import


def parse_ref(text: str) -> TargetRef:
    value = text.strip()
    if not value:
        raise TargetLoadError(f"the target ref is empty; expected {REF_FORMS}")
    lowered = value.lower()
    if lowered.startswith(("http://", "https://")):
        return TargetRef(text=text, kind="url", url=value)
    if lowered.endswith((".yaml", ".yml")):
        return TargetRef(text=text, kind="spec", path=Path(value))
    if ":" not in value:
        raise TargetLoadError(f"{text}: expected {REF_FORMS}, naming the function after the colon")
    left, attr = value.rsplit(":", 1)
    if not _dotted_identifiers(attr):
        raise TargetLoadError(f"{text}: {attr!r} is not an attribute name; expected {REF_FORMS}")
    if left.endswith(".py"):
        return TargetRef(text=text, kind="file", path=Path(left), attr=attr)
    if _dotted_identifiers(left):
        return TargetRef(text=text, kind="module", module=left, attr=attr)
    raise TargetLoadError(
        f"{text}: {left!r} is neither a .py file nor a module name; expected {REF_FORMS}"
    )


def locate(
    ref: TargetRef,
    *,
    base_dir: Path,
    app_dir: Path,
    search_path: Sequence[str] | None = None,
) -> LocatedRef:
    """The file a file or module ref names, found without importing anything.

    A relative file ref is read against ``base_dir`` (the spec's folder, or the
    current directory for ``--target``). A module ref is looked up under ``app_dir``,
    then each ``sys.path`` entry (``search_path`` replaces ``sys.path`` in tests)."""
    if ref.kind == "file":
        assert ref.path is not None
        path = ref.path if ref.path.is_absolute() else base_dir / ref.path
        file = path.resolve()
        if not file.is_file():
            raise TargetLoadError(f"{ref.text}: no file at {file}")
        return LocatedRef(ref=ref, file=file, module_name=file.stem, import_root=file.parent)
    if ref.kind == "module":
        assert ref.module is not None
        parts = ref.module.split(".")
        roots = [app_dir, *(Path(p) if p else Path.cwd() for p in _search(search_path))]
        for root in roots:
            base = root.joinpath(*parts)
            for candidate in (base.with_name(f"{parts[-1]}.py"), base / "__init__.py"):
                if candidate.is_file():
                    return LocatedRef(
                        ref=ref,
                        file=candidate.resolve(),
                        module_name=ref.module,
                        import_root=app_dir.resolve(),
                    )
        relative = "/".join(parts)
        raise TargetLoadError(
            f"cannot find {ref.module} ({relative}.py or {relative}/__init__.py) under "
            f"app_dir ({app_dir}) or on sys.path: run from the directory that holds "
            f"`{parts[0]}`, or name the file: `--target path/to/{parts[-1]}.py:{ref.attr}`"
        )
    raise ValueError(f"a {ref.kind} ref names no Python file")


def check_location(located: LocatedRef, *, roots: Sequence[Path], docs_dir: Path | None) -> None:
    """Refuse a file outside every root (the spec's folder, ``app_dir`` and the
    current directory; for ``scan``, the current directory) or inside the corpus
    folder."""
    file = located.file
    text = located.ref.text
    if docs_dir is not None:
        docs = docs_dir.resolve()
        if file.is_relative_to(docs):
            raise TargetLoadError(
                f"{text} is {file}, inside the corpus folder ({docs}): the corpus is pinned "
                "by a digest over every file, so the target's code cannot sit in it; move "
                "it out of the corpus folder"
            )
    resolved = [root.resolve() for root in roots]
    if not any(file.is_relative_to(root) for root in resolved):
        where = " or ".join(str(root) for root in resolved)
        raise TargetLoadError(
            f"{text} is {file}, outside {where}: a target's code must lie under the spec's "
            "folder, target.app_dir or the current directory; move it there, set "
            "target.app_dir to its project, or run from a folder that holds it"
        )


def mode_of(obj: Any, ref_text: str) -> Mode:
    """Lab (``build(documents)``) or connected (``answer(question)``), from the
    imported object's signature (RFC §2.4's rules, A3).

    A function, method or ``functools.partial`` is read by its first positional
    parameter: annotation first (``LabDocuments``, ``Sequence[Document]`` or
    ``list[Document]`` mean lab; ``str`` means connected), then name (``documents``,
    ``docs``, ``corpus``; ``question``, ``query``, ``q``, ``prompt``, ``text``). A
    class is read by its ``__init__``'s first parameter after ``self``. Any other
    object (``chain = prompt | llm``) is a connected answerer; a callable one is read
    by its ``__call__`` when that is decisive. Anything else unclear raises
    ``TargetLoadError`` (exit 2)."""
    unclear = TargetLoadError(
        f"cannot tell whether {ref_text} builds a lab (takes documents) or answers "
        "questions; name its first parameter `documents` or `question`, or annotate it, or "
        "write a spec with target.answer: (connected) or target.build: (lab), which names the "
        "mode"
    )
    if inspect.isclass(obj):
        init = obj.__init__
        if init is object.__init__:
            raise unclear
        mode = _mode_of_callable(init, skip_first=True)
    elif inspect.isroutine(obj) or isinstance(obj, functools.partial):
        mode = _mode_of_callable(obj, skip_first=False)
    else:
        mode = _mode_of_callable(obj, skip_first=False) if callable(obj) else None
        return mode or "connected"
    if mode is None:
        raise unclear
    return mode


def _mode_of_callable(fn: Any, *, skip_first: bool) -> Mode | None:
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    positional = [
        p
        for p in signature.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    if skip_first:
        positional = positional[1:]
    if not positional:
        return None
    first = positional[0]
    if first.annotation is not inspect.Parameter.empty:
        mode = _mode_of_annotation(first.annotation)
        if mode is not None:
            return mode
    if first.name in LAB_NAMES:
        return "lab"
    if first.name in CONNECTED_NAMES:
        return "connected"
    return None


def _mode_of_annotation(annotation: Any) -> Mode | None:
    if isinstance(annotation, str):
        try:
            node = ast.parse(annotation, mode="eval").body
        except SyntaxError:
            return None
        return _mode_of_node(node)
    if annotation is str:
        return "connected"
    if getattr(annotation, "__name__", None) == "LabDocuments":
        return "lab"
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if (
        origin in (collections.abc.Sequence, list)
        and len(args) == 1
        and getattr(args[0], "__name__", None) == "Document"
    ):
        return "lab"
    return None


def _mode_of_node(node: ast.expr) -> Mode | None:
    name = _last_name(node)
    if name == "LabDocuments":
        return "lab"
    if name == "str":
        return "connected"
    if (
        isinstance(node, ast.Subscript)
        and _last_name(node.value) in ("Sequence", "list")
        and _last_name(node.slice) == "Document"
    ):
        return "lab"
    return None


def _last_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _dotted_identifiers(value: str) -> bool:
    return bool(value) and all(part.isidentifier() for part in value.split("."))


def _search(search_path: Sequence[str] | None) -> list[str]:
    return list(sys.path if search_path is None else search_path)


def installed_dirs() -> tuple[Path, ...]:
    """Where installed code lives: ``sys.prefix``, ``sys.base_prefix``, the standard
    library and site-packages. Code under them is never the target's own."""
    dirs = {Path(sys.prefix), Path(sys.base_prefix)}
    for key in ("purelib", "platlib", "stdlib", "platstdlib"):
        path = sysconfig.get_paths().get(key)
        if path:
            dirs.add(Path(path))
    return tuple(sorted(d.resolve() for d in dirs))


def user_frame(exc: BaseException, roots: Sequence[Path]) -> str:
    """`` (at path:line)`` for the innermost frame in the target's own code: under one
    of ``roots`` when any are given, and never in rag-crucible, the standard library
    or an installed package. ``""`` when there is none."""
    installed = installed_dirs()
    resolved = [Path(root).resolve() for root in roots]
    for frame in reversed(traceback.extract_tb(exc.__traceback__)):
        try:
            path = Path(frame.filename).resolve()
        except (OSError, ValueError):
            continue
        if not path.is_file() or path.is_relative_to(CRUCIBLE_DIR):
            continue
        if any(path.is_relative_to(d) for d in installed):
            continue  # an installed package, even one in a virtualenv under app_dir
        root = next((r for r in resolved if path.is_relative_to(r)), None)
        if resolved and root is None:
            continue
        shown = path.relative_to(root).as_posix() if root is not None else path.name
        return f" (at {shown}:{frame.lineno})"
    return ""
