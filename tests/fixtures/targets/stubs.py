"""Stub classes shaped like the framework objects the reading table reads (RFC §2.3).

No framework is installed or imported: each stub has the attributes, types and
base kinds (pydantic model, dataclass, plain class) of the object it stands for, as
the named versions define them. They prove that Crucible reads those shapes, not
that a framework still produces them (that is the optional recipes workflow's job).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict


class Unprintable:
    """A value whose ``str()`` and ``repr()`` raise: reading it must never call them."""

    def __str__(self) -> str:
        raise AssertionError("str() was called on a value the target returned")

    def __repr__(self) -> str:
        raise AssertionError("repr() was called on a value the target returned")


# --- LangChain (langchain-core 0.3)


class LCDocument(BaseModel):
    """``langchain_core.documents.Document``: a pydantic model."""

    id: str | None = None
    metadata: dict[str, Any] = {}
    page_content: str
    type: str = "Document"


class AIMessage(BaseModel):
    """``langchain_core.messages.AIMessage``: a pydantic model whose ``content`` is a
    str or a list of content blocks, and whose ``text`` is a method."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    content: str | list[Any]
    type: str = "ai"
    id: str | None = None
    additional_kwargs: dict[str, Any] = {}

    def text(self) -> str:  # a method in langchain-core 0.3, never read as the answer
        raise AssertionError("AIMessage.text() is not called")


class Runnable:
    """A LangChain Runnable: ``invoke``/``ainvoke`` and an input JSON schema."""

    def __init__(
        self,
        fn: Callable[[Any], Any],
        *,
        schema: dict[str, Any] | None = None,
        has_sync: bool = True,
        has_async: bool = True,
    ) -> None:
        self._fn = fn
        self._schema = schema
        self.calls: list[tuple[str, Any]] = []
        if has_sync:
            self.invoke = self._invoke
        if has_async:
            self.ainvoke = self._ainvoke

    def _invoke(self, value: Any, config: Any = None) -> Any:
        self.calls.append(("invoke", value))
        return self._fn(value)

    async def _ainvoke(self, value: Any, config: Any = None) -> Any:
        self.calls.append(("ainvoke", value))
        return self._fn(value)

    def get_input_jsonschema(self) -> dict[str, Any]:
        if self._schema is None:
            return {"title": "RunnableInput", "type": "string"}
        return self._schema


class _InputModel:
    """A pydantic class's ``model_json_schema`` stand-in, for ``input_schema``."""

    def __init__(self, schema: dict[str, Any]) -> None:
        self._schema = schema

    def model_json_schema(self) -> dict[str, Any]:
        return self._schema


class RunnableWithInputSchema:
    """An older Runnable: no ``get_input_jsonschema``, an ``input_schema`` model."""

    def __init__(self, fn: Callable[[Any], Any], schema: dict[str, Any]) -> None:
        self._fn = fn
        self.input_schema = _InputModel(schema)

    def invoke(self, value: Any, config: Any = None) -> Any:
        return self._fn(value)


RETRIEVAL_CHAIN_SCHEMA = {
    "title": "RunnableParallel<context>Input",
    "type": "object",
    "properties": {"input": {"title": "Input", "type": "string"}},
    "required": ["input"],
}

GRAPH_STATE_SCHEMA = {  # a LangGraph StateGraph's TypedDict state: every key required
    "title": "State",
    "type": "object",
    "properties": {
        "question": {"title": "Question", "type": "string"},
        "context": {"title": "Context", "type": "array", "items": {}},
        "answer": {"title": "Answer", "type": "string"},
    },
    "required": ["question", "context", "answer"],
}


class Graph(Runnable):
    """A LangGraph compiled graph: a Runnable whose input and output are its state."""


class VectorStore:
    """A LangChain VectorStore: it retrieves, it does not answer."""

    def as_retriever(self, **kwargs: Any) -> Any:
        return Runnable(lambda q: [LCDocument(page_content="p")])

    def similarity_search(self, query: str) -> list[LCDocument]:
        return []


# --- LlamaIndex (llama-index-core 0.12)


class TextNode:
    def __init__(
        self,
        text: str,
        *,
        node_id: str,
        metadata: dict[str, Any] | None = None,
        ref_doc_id: str | None = None,
    ) -> None:
        self.text = text
        self.node_id = node_id
        self.metadata = metadata or {}
        self.ref_doc_id = ref_doc_id

    def get_content(self, metadata_mode: Any = None) -> str:
        return self.text


class NodeWithScore(BaseModel):
    """``llama_index.core.schema.NodeWithScore``: a pydantic model."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    node: TextNode
    score: float | None = None


@dataclass
class LIResponse:
    """``llama_index.core.base.response.schema.Response``: a dataclass."""

    response: str | None
    source_nodes: list[NodeWithScore] = field(default_factory=list)
    metadata: dict[str, Any] | None = None


class LIResponseObject:
    """A response object with ``.response`` and ``.source_nodes`` that is neither a
    dataclass nor a pydantic model (the table's LlamaIndex row)."""

    def __init__(self, response: Any, source_nodes: Any) -> None:
        self.response = response
        self.source_nodes = source_nodes


class QueryEngine:
    def __init__(self, fn: Callable[[str], Any], *, has_async: bool = True) -> None:
        self._fn = fn
        self.calls: list[tuple[str, str]] = []
        if has_async:
            self.aquery = self._aquery

    def query(self, question: str) -> Any:
        self.calls.append(("query", question))
        return self._fn(question)

    async def _aquery(self, question: str) -> Any:
        self.calls.append(("aquery", question))
        return self._fn(question)


class VectorStoreIndex:
    """A LlamaIndex index: it can make a query engine, it does not answer."""

    def as_query_engine(self) -> QueryEngine:
        return QueryEngine(lambda q: "")

    def as_retriever(self) -> Any:
        return None


# --- Haystack (haystack-ai 2.9)


@dataclass
class HaystackDocument:
    """``haystack.Document``: a dataclass."""

    id: str = ""
    content: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    score: float | None = None
    embedding: list[float] | None = None


@dataclass
class ChatMessage:
    """``haystack.dataclasses.ChatMessage``: a dataclass with private fields and a
    ``text`` property."""

    _role: str
    _content: list[Any]
    _name: str | None = None
    _meta: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str | None:
        for part in self._content:
            if isinstance(part, str):
                return part
        return None


class HaystackPipeline:
    def add_component(self, name: str, instance: Any) -> None: ...

    def run(self, data: dict[str, Any]) -> dict[str, Any]:
        return {}


# --- plain Python shapes


class AnswerModel(BaseModel):
    answer: str
    contexts: list[str] | None = None


class ResultModelWithExtra(BaseModel):
    model_config = ConfigDict(extra="allow")

    note: str = ""


@dataclass
class ResultDataclass:
    result: str
    source_documents: list[Any] | None = None


@dataclass
class UnrelatedDataclass:
    title: str
    count: int


class AskObject:
    """An object whose answering method is ``ask``: return ``obj.ask``."""

    def ask(self, question: str) -> str:
        return "ok"


async def asgi_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
    """A raw ASGI application."""


class ASGIApp:
    """A class-based ASGI application (FastAPI's and Starlette's shape)."""

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        return None
