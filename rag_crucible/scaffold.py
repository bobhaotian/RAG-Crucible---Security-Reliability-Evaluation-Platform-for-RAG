"""The example specs and seeded dataset that ship with the package.

A wheel carries them under ``rag_crucible/examples/`` (pyproject's
``force-include``), laid out as in the repository: ``specs/<name>.yaml`` beside
``datasets/seeded/``, so each spec's ``../datasets/seeded/...`` paths resolve
once the tree is copied out. ``rag-crucible init`` copies it. Nothing reads
the examples in place, because the demo spec's judge cache (mode ``auto``)
appends its misses to ``datasets/seeded/judgments.jsonl``, and an installed
package is no place to write.

A source checkout has no ``rag_crucible/examples/`` directory, and there the
same paths are read from the repository root.

``rag-crucible init --target`` writes one more file the wheel carries, the
template your own RAG plugs into (``examples/targets/crucible_target.py`` in the
repository, ``rag_crucible/examples/targets/crucible_target.py`` in a wheel):
``write_template`` copies it, byte for byte, and ``init`` without ``--target``
does not copy it.
"""

from __future__ import annotations

from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

# What `init` copies, relative to the examples root. pyproject's force-include
# lists the same paths; a test holds the two together.
EXAMPLES = (
    "specs/smoke-fake.yaml",
    "specs/demo.yaml",
    "specs/injection-families.yaml",
    "datasets/seeded",
)


# The `init --target` template: where the repository keeps it, and where it sits
# under the examples root once installed (pyproject's force-include maps one to
# the other; a test holds the two together).
TARGET_TEMPLATE_NAME = "crucible_target.py"
TARGET_TEMPLATE = f"targets/{TARGET_TEMPLATE_NAME}"
TARGET_TEMPLATE_SOURCE = f"examples/{TARGET_TEMPLATE}"


class ExamplesError(Exception):
    """The examples cannot be copied: none are bundled, or a target exists."""


def examples_root() -> Traversable:
    """The installed package's bundled examples, else the source checkout's."""
    bundled = files("rag_crucible").joinpath("examples")
    if bundled.is_dir():
        return bundled
    checkout = Path(__file__).resolve().parent.parent
    if all((checkout / rel).exists() for rel in EXAMPLES):
        return checkout
    raise ExamplesError(
        "this installation of rag-crucible has no bundled examples; reinstall it from a "
        "release wheel or run from a source checkout"
    )


def copy_examples(dest: Path, root: Traversable | None = None) -> list[Path]:
    """Copy every entry of EXAMPLES from ``root`` (default: examples_root())
    into ``dest``, creating it. Refuses, writing nothing, when any target
    already exists or a file stands where a folder must go (above ``dest``,
    ``dest`` itself, or ``dest/datasets``, say). An OSError part way through,
    such as a permission or a full disk, leaves what was copied before it.
    Returns the top-level paths written."""
    targets = [dest / rel for rel in EXAMPLES]
    # The nearest of dest's parents that exists is the one mkdir would build
    # on; the ones above it are folders, or it could not be reached.
    above = next((up for up in dest.parents if up.exists() or up.is_symlink()), None)
    below = (dest / up for t in targets for up in t.relative_to(dest).parents)
    folders = dict.fromkeys([*([above] if above is not None else []), *below])
    blocked = next((f for f in folders if (f.exists() or f.is_symlink()) and not f.is_dir()), None)
    if blocked is not None:
        raise ExamplesError(
            f"{blocked} exists and is not a directory, and the examples need a folder there "
            "(choose another directory, or move it aside)"
        )
    clash = next((t for t in targets if t.exists() or t.is_symlink()), None)
    if clash is not None:
        raise ExamplesError(
            f"{clash} already exists; refusing to overwrite it (choose another directory, "
            "or move it aside)"
        )
    base = root if root is not None else examples_root()
    sources = [base.joinpath(*rel.split("/")) for rel in EXAMPLES]
    missing = [
        rel for rel, s in zip(EXAMPLES, sources, strict=True) if not (s.is_file() or s.is_dir())
    ]
    if missing:
        raise ExamplesError(f"the bundled examples are incomplete: {', '.join(missing)} missing")
    for source, target in zip(sources, targets, strict=True):
        _copy(source, target)
    return targets


def _copy(source: Traversable, target: Path) -> None:
    if source.is_dir():
        target.mkdir(parents=True, exist_ok=False)
        for child in sorted(source.iterdir(), key=lambda c: c.name):
            _copy(child, target / child.name)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())


def template_source() -> Traversable:
    """The installed package's target template, else the source checkout's."""
    bundled = files("rag_crucible").joinpath("examples", *TARGET_TEMPLATE.split("/"))
    if bundled.is_file():
        return bundled
    checkout = Path(__file__).resolve().parent.parent / TARGET_TEMPLATE_SOURCE
    if checkout.is_file():
        return checkout
    raise ExamplesError(
        "this installation of rag-crucible has no bundled target template; reinstall it "
        "from a release wheel or run from a source checkout"
    )


def write_template(dest: Path, source: Traversable | None = None) -> Path:
    """Write the target template to ``dest/crucible_target.py``, creating
    ``dest``. Refuses, writing nothing, when that file exists (or is a link)
    or a file stands where a folder must go. Returns the path written."""
    target = dest / TARGET_TEMPLATE_NAME
    blocked = next(
        (
            up
            for up in (dest, *dest.parents)
            if (up.exists() or up.is_symlink()) and not up.is_dir()
        ),
        None,
    )
    if blocked is not None:
        raise ExamplesError(
            f"{blocked} exists and is not a directory, and the template needs a folder there "
            "(choose another directory, or move it aside)"
        )
    if target.exists() or target.is_symlink():
        raise ExamplesError(
            f"{target} already exists; refusing to overwrite it (choose another directory, "
            "or move it aside)"
        )
    data = (source if source is not None else template_source()).read_bytes()
    dest.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return target
