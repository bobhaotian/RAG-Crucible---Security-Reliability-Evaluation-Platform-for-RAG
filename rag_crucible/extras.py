"""How to install an optional extra, worded once for every missing-extra message."""

from __future__ import annotations


def install_hint(extra: str) -> str:
    """The install command for ``extra``: pip for an installed package, then
    uv for a source checkout, where the pip command would fetch a release."""
    return f"pip install 'rag-crucible[{extra}]' (in a checkout: `uv sync --extra {extra}`)"
