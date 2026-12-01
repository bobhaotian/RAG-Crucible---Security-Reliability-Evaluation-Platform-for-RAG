"""The public types of ``rag_crucible.targets`` (RFC §2.2), and what importing them loads."""

from __future__ import annotations

import copy
import dataclasses
import json
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

import rag_crucible.targets as targets
from rag_crucible.providers.errors import ProviderError
from rag_crucible.targets import Context, Document, LabDocuments, Response
from rag_crucible.targets.errors import (
    MalformedResponse,
    TargetBuildError,
    TargetError,
    TargetIsolationError,
    TargetLoadError,
    TargetTransportError,
    TargetUnreachableError,
)


def _docs(*ids: str) -> list[Document]:
    return [Document(id=i, text=f"text of {i}") for i in ids]


def test_the_package_exports_the_four_public_types() -> None:
    assert sorted(targets.__all__) == ["Context", "Document", "LabDocuments", "Response"]


def test_a_document_carries_an_id_and_text_and_nothing_else() -> None:
    document = Document(id="0123456789abcdef", text="hello")
    assert [f.name for f in dataclasses.fields(Document)] == ["id", "text"]
    assert document.metadata == {"doc_id": "0123456789abcdef"}
    with pytest.raises(dataclasses.FrozenInstanceError):
        document.text = "changed"  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        document.title = "Notes"  # type: ignore[attr-defined]  # slots: no field to carry one


def test_lab_documents_are_a_tuple_sorted_by_id(tmp_path: Path) -> None:
    documents = LabDocuments(
        _docs("c", "a", "b"), namespace="crucible-0123456789ab", workdir=tmp_path
    )
    assert isinstance(documents, tuple)
    assert [d.id for d in documents] == ["a", "b", "c"]
    assert len(documents) == 3
    assert [d.id for d in documents[1:]] == ["b", "c"]
    assert [d.id for d in documents + tuple(_docs("z"))] == ["a", "b", "c", "z"]
    assert documents.namespace == "crucible-0123456789ab"
    assert documents.workdir == tmp_path


def test_lab_documents_refuse_a_repeated_id_and_a_foreign_item(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="handed to one build twice"):
        LabDocuments(_docs("a", "a"), namespace="n", workdir=tmp_path)
    with pytest.raises(TypeError, match="Document items, not dict"):
        LabDocuments([{"id": "a", "text": "t"}], namespace="n", workdir=tmp_path)  # type: ignore[list-item]


def test_on_close_callbacks_are_handed_out_once(tmp_path: Path) -> None:
    documents = LabDocuments(_docs("a"), namespace="n", workdir=tmp_path)
    calls: list[str] = []
    documents.on_close(lambda: calls.append("first"))
    documents.on_close(lambda: calls.append("second"))
    callbacks = documents._take_close_callbacks()
    for callback in callbacks:
        callback()
    assert calls == ["first", "second"]
    assert documents._take_close_callbacks() == ()
    with pytest.raises(RuntimeError, match="already closed"):
        documents.on_close(lambda: None)
    with pytest.raises(TypeError, match="callable"):
        LabDocuments((), namespace="n", workdir=tmp_path).on_close("drop")  # type: ignore[arg-type]


def test_a_copy_of_lab_documents_keeps_its_items_and_names_but_no_callbacks(
    tmp_path: Path,
) -> None:
    documents = LabDocuments(_docs("b", "a"), namespace="crucible-x", workdir=tmp_path)
    documents.on_close(lambda: None)
    for clone in (
        copy.copy(documents),
        copy.deepcopy(documents),
        pickle.loads(pickle.dumps(documents)),
    ):
        assert isinstance(clone, LabDocuments)
        assert clone == documents
        assert clone.namespace == "crucible-x"
        assert clone.workdir == tmp_path
        assert clone._take_close_callbacks() == ()
    assert len(documents._take_close_callbacks()) == 1


def test_context_and_response_defaults_mean_not_reported() -> None:
    assert Context() == Context(text=None, doc_id=None, score=None)
    response = Response(answer="42")
    assert (response.contexts, response.retrieved, response.abstained) == (None, None, None)
    assert Response(answer="", contexts=[]).contexts == []


def test_every_target_error_is_a_provider_error() -> None:
    for error in (
        TargetError,
        TargetLoadError,
        TargetBuildError,
        TargetUnreachableError,
        TargetIsolationError,
        TargetTransportError,
        MalformedResponse,
    ):
        assert issubclass(error, TargetError)
        assert issubclass(error, ProviderError)


_PROBE = """\
import json, sys
import rag_crucible.targets
import rag_crucible.targets.{module}
print(json.dumps(sorted(m for m in ("faiss", "torch", "numpy") if m in sys.modules)))
"""


@pytest.mark.parametrize(
    "module", ["types", "errors", "scrub", "coerce", "runtime", "refs", "importer"]
)
def test_importing_the_targets_package_loads_no_index_model_or_numpy(module: str) -> None:
    probe = _PROBE.format(module=module)
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=120, check=True
    )
    assert json.loads(out.stdout) == []


# What a target's own file imports is the package alone. Nothing it loads may be an
# index, a vector store's client, a model library or a RAG framework (RFC §2.2), and
# so not the internal seam either: ``base`` and ``managed`` reach the pipeline, which
# loads faiss and numpy.
_HEAVY = (
    "faiss",
    "numpy",
    "torch",
    "scipy",
    "sklearn",
    "sentence_transformers",
    "transformers",
    "tokenizers",
    "huggingface_hub",
    "qdrant_client",
    "chromadb",
    "langchain",
    "langchain_core",
    "langgraph",
    "llama_index",
    "haystack",
)
_SEAM = ("rag_crucible.targets.base", "rag_crucible.targets.managed")
_PACKAGE_PROBE = f"""\
import json, sys
import rag_crucible.targets
heavy = sorted({{m.split(".")[0] for m in sys.modules}} & set({_HEAVY!r}))
seam = sorted(m for m in {_SEAM!r} if m in sys.modules)
print(json.dumps({{"heavy": heavy, "seam": seam}}))
"""


def test_importing_the_package_alone_loads_no_index_model_framework_or_internal_seam() -> None:
    out = subprocess.run(
        [sys.executable, "-c", _PACKAGE_PROBE],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    assert json.loads(out.stdout) == {"heavy": [], "seam": []}
