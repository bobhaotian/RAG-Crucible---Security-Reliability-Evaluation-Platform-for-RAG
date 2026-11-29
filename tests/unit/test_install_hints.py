"""A missing extra is named with the command that installs it: pip for an
installed package, which `rag-crucible init` sets a user up with, and uv for
a checkout. `uv sync --extra X` alone does nothing outside a checkout."""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Callable
from typing import Any

import pytest

from rag_crucible.config import ProviderRef
from rag_crucible.index.factory import connect_qdrant
from rag_crucible.providers import (
    ProviderDependencyError,
    ProviderError,
    build_embedder,
    build_generator,
    build_reranker,
    cohere_provider,
    openai_provider,
    registry,
)


def _hide_from_find_spec(monkeypatch: pytest.MonkeyPatch, hidden: str) -> None:
    real = importlib.util.find_spec

    def find_spec(name: str, package: str | None = None) -> Any:
        return None if name == hidden else real(name, package)

    monkeypatch.setattr(registry.importlib.util, "find_spec", find_spec)


def _assert_names_both_commands(message: str, extra: str) -> None:
    assert f"pip install 'rag-crucible[{extra}]'" in message
    assert f"uv sync --extra {extra}" in message


@pytest.mark.parametrize(
    ("hidden", "extra", "build"),
    [
        (
            "sentence_transformers",
            "local",
            lambda: build_embedder(ProviderRef(provider="local", model="m")),
        ),
        (
            "sentence_transformers",
            "local",
            lambda: build_generator(ProviderRef(provider="local", model="m")),
        ),
        (
            "cohere",
            "cohere",
            lambda: build_embedder(ProviderRef(provider="cohere", model="m")),
        ),
        (
            "cohere",
            "cohere",
            lambda: build_reranker(ProviderRef(provider="cohere", model="m")),
        ),
        (
            "httpx",
            "openai",
            lambda: build_embedder(ProviderRef(provider="openai", model="m")),
        ),
    ],
)
def test_the_registry_names_pip_and_uv(
    monkeypatch: pytest.MonkeyPatch, hidden: str, extra: str, build: Callable[[], object]
) -> None:
    _hide_from_find_spec(monkeypatch, hidden)
    with pytest.raises(ProviderDependencyError) as raised:
        build()
    _assert_names_both_commands(str(raised.value), extra)


@pytest.mark.parametrize(
    ("module", "extra", "connect"),
    [
        ("cohere", "cohere", lambda: cohere_provider._build_client("COHERE_API_KEY")),
        (
            "httpx",
            "openai",
            lambda: openai_provider._build_client("OPENAI_API_KEY", "http://127.0.0.1:9", 1.0),
        ),
        ("qdrant_client", "qdrant", lambda: connect_qdrant(":memory:")),
    ],
)
def test_a_client_names_pip_and_uv(
    monkeypatch: pytest.MonkeyPatch, module: str, extra: str, connect: Callable[[], object]
) -> None:
    monkeypatch.setitem(sys.modules, module, None)  # every import of it now fails
    with pytest.raises((ProviderError, RuntimeError)) as raised:
        connect()
    _assert_names_both_commands(str(raised.value), extra)
