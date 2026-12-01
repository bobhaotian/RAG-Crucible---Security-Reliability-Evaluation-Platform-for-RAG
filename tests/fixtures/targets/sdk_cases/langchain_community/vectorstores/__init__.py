"""A stub of langchain_community.vectorstores: ``from ... import FAISS`` imports
``.faiss``, ``from ... import PGVector`` imports ``.pgvector``, lazily."""

import importlib
from typing import Any

_MODULES = {"FAISS": "faiss", "PGVector": "pgvector"}


def __getattr__(name: str) -> Any:
    if name in _MODULES:
        module = importlib.import_module(f"{__name__}.{_MODULES[name]}")
        return getattr(module, name)
    raise AttributeError(name)
