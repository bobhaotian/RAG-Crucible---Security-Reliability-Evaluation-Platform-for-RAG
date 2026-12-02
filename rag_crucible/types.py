"""Core data contracts shared across modules.

These models are the dependency root alongside ``rag_crucible.config``: any module
may import them, they import nothing internal. Identity rules:

- ``doc_id``  = sha1("{source}:{text}")[:16] over the loaded (pre-filter) text
- ``chunk_id`` = sha1("{doc_id}:{start}:{end}")[:16]

so the same corpus + chunker config always yields the same IDs, which is what
lets gold-passage labels, poisoned-chunk tracking, and canary tracking survive
re-indexing.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, ConfigDict, Field

_F = TypeVar("_F", bound=Callable[..., Any])


def keeps_model_schema(fn: _F) -> _F:
    """For a wrap ``model_serializer`` that only leaves out keys: hide its
    return annotation from pydantic, which would otherwise publish that
    annotation (``dict[str, Any]``) as the model's serialized JSON schema, in
    place of its fields (the API's OpenAPI document reads it). Type checkers
    still read the annotation in the source."""
    fn.__annotations__.pop("return", None)
    return fn


class StrictModel(BaseModel):
    """Base for all cross-module data: immutable, unknown keys are errors."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class Provenance(StrictModel):
    """Server-assigned information about where a document came from."""

    source_type: str = "unknown"
    verified: bool = False
    trust_score: float = Field(default=0.0, ge=0.0, le=1.0)
    version: str | None = None
    published_at: str | None = None


class DocMeta(StrictModel):
    title: str | None = None
    filetype: str
    provenance: Provenance = Field(default_factory=Provenance)


class Document(StrictModel):
    doc_id: str
    source: str  # path relative to the corpus root, POSIX-style
    text: str
    meta: DocMeta


class Chunk(StrictModel):
    chunk_id: str
    doc_id: str
    source: str
    text: str
    start: int
    end: int
    section: str | None = None
    tags: tuple[str, ...] = ()
    provenance: Provenance = Field(default_factory=Provenance)


def doc_id_for(source: str, text: str) -> str:
    return hashlib.sha1(f"{source}:{text}".encode()).hexdigest()[:16]


def chunk_id_for(doc_id: str, start: int, end: int) -> str:
    return hashlib.sha1(f"{doc_id}:{start}:{end}".encode()).hexdigest()[:16]
