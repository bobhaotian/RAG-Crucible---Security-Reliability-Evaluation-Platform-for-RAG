"""How Crucible calls what ``build()`` returned and reads what it answers (RFC §2.3).

Two fixed tables, each first-match-wins, and nothing guessed:

- **Dispatch** (``dispatch``): which method of the returned object is called, with
  what argument, sync or async. Objects Crucible cannot call (an ASGI app, a
  Haystack ``Pipeline``, an index) raise ``TargetBuildError`` saying what to return.
- **Reading** (``read_response``): which field of a response is the answer, which
  are the passages placed in the prompt (``contexts``), a deeper ranking
  (``retrieved``) and whether the system withheld an answer (``abstained``), and,
  passage by passage, which is the text, the ids tried and the score.

Rules that keep the tables from guessing:

- ``str()`` and ``repr()`` are never called on a value the target returned: an
  ``AIMessage``'s repr would otherwise be scored as an answer. An answer is a
  ``str``, or one level down a ``.content``/``.text`` that is one.
- A field that is present (the key is there and its value is not ``None``) but of
  the wrong type is ``malformed``, never "not reported". ``contexts=None`` is "not
  reported"; ``contexts=[]`` is an observation: nothing reached the prompt.
- Every ``malformed`` message names the method that was called and the row that
  matched. Which key or shape each field was read from is recorded in
  ``Reading.read_from``, so a typo that reads as "not reported" is visible.
- ``sources`` and ``documents`` are not read as contexts unless ``contexts_key``
  names them: a service's ``sources`` is often the cited subset or a snippet per
  document, not every passage the generator saw. A response that carries one of
  them, and no contexts alias, gets a hint saying how to read it.
- Of the ids a passage carries, the first that resolves is used; whether an id
  resolves is the caller's (``resolve_id``), so this module knows no document.
- No framework is imported. The framework rows are duck-typed: this is a bounded
  reading table, not a set of framework adapters.

One refinement of RFC §2.3's response table: its pydantic-model-or-dataclass row
applies to a model with a field the mapping row reads (an answer key, a contexts
alias, ``contexts_key``, ``retrieved`` or ``abstained``) or hints about
(``sources``, ``documents``). LangChain's ``AIMessage`` is a pydantic model and
Haystack's ``ChatMessage`` a dataclass, and neither has one; read through that row,
both would be ``malformed`` and the chat-message row the table lists for them would
never match. They reach that row instead. A model that reports contexts, ``sources``
or ``documents`` under no answer key stays on the model row, so it is ``malformed``
(as the same dict is), never a chat message whose contexts read as "not reported"
with no hint.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import numbers
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from rag_crucible.targets.errors import MalformedResponse, TargetBuildError
from rag_crucible.targets.types import Context, Response
from rag_crucible.types import StrictModel

VARIANT_CONTEXT = "ranking=context"
VARIANT_RETRIEVED = "ranking=retrieved"

ANSWER_KEYS = ("answer", "result", "output", "response")
CONTEXT_KEYS = ("contexts", "context", "source_documents", "source_nodes")
UNREAD_CONTEXT_KEYS = ("sources", "documents")
PASSAGE_TEXT_KEYS = ("text", "page_content", "content")
PASSAGE_ID_KEYS = (
    "doc_id",
    "id",
    "metadata.doc_id",
    "metadata.source",
    "metadata.file_path",
    "source",
    "url",
)
ANSWERING_METHOD_NAMES = ("ask", "answer", "run", "chat")

ASGI_HINT = (
    "build() returned an ASGI app, which rag-crucible does not drive; return a function "
    "that calls your handler (docs/targets.md#asgi)"
)
HAYSTACK_HINT = (
    "a Haystack Pipeline needs its inputs named per component; return "
    "`lambda q: pipe.run({...})` (docs/targets.md#haystack)"
)
INDEX_HINT = "build() returned an index; return `index.as_query_engine()` or your chain"
RETRIEVER_HINT = (
    "returned passages, not an answer; return the chain that generates (docs/targets.md#retriever)"
)

_PATH_SUFFIX = re.compile(r"\.[A-Za-z0-9]{1,5}$")


# --------------------------------------------------------------------------- dispatch


@dataclass(frozen=True)
class Answerer:
    """How one build's answerer is called: the object ``build()`` returned, the
    method chosen for it and the argument it takes."""

    target: Any  # what build() returned
    method: str  # invoke | ainvoke | query | aquery | call
    fn: Callable[[Any], Any]
    is_async: bool
    name: str  # what the call is printed as: invoke, query, or the function's name
    input_key: str | None = None  # call with {input_key: question} instead of the string
    input_key_from: str | None = None  # "input_key" | "input schema"
    schema_properties: tuple[str, ...] = ()  # an invoke target's input schema, for the hint
    transport: bool = False  # Crucible's own transport (HTTP); never a Python target

    @property
    def call_note(self) -> str:
        """The call as ``read_from`` records and preflight prints it."""
        argument = "question" if self.input_key is None else f"{{{self.input_key!r}: question}}"
        return f"{self.name}({argument})"

    def argument(self, question: str) -> Any:
        return question if self.input_key is None else {self.input_key: question}

    def call(self, question: str) -> Any:
        return self.fn(self.argument(question))


def dispatch(target: Any, *, concurrency: int = 1, input_key: str | None = None) -> Answerer:
    """The answerer for what ``build()`` returned (RFC §2.3 "Dispatch", first match
    wins). Raises ``TargetBuildError`` for an object Crucible cannot call."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if not isinstance(target, type) and _is_asgi_app(target):
        raise TargetBuildError(ASGI_HINT)
    if not isinstance(target, type):
        if _callable_attr(target, "invoke") or _callable_attr(target, "ainvoke"):
            return _runnable(target, concurrency=concurrency, input_key=input_key)
        if _callable_attr(target, "query") or _callable_attr(target, "aquery"):
            _no_input_key(input_key, "a query engine, whose query() takes the question string")
            method, fn, is_async = _pick(target, "query", "aquery", concurrency)
            return Answerer(target, method, fn, is_async, method)
        if _callable_attr(target, "run") and _callable_attr(target, "add_component"):
            raise TargetBuildError(HAYSTACK_HINT)
        if _callable_attr(target, "as_query_engine") or _callable_attr(target, "as_retriever"):
            raise TargetBuildError(INDEX_HINT)
    if callable(target):
        _no_input_key(input_key, "a function, which is called with the question string")
        return Answerer(target, "call", target, _is_async_callable(target), _callable_name(target))
    message = (
        f"build() returned {_type_name(target)}, which is not something rag-crucible can "
        "ask a question: return a function, a LangChain runnable or a LlamaIndex query engine"
    )
    named = answering_method(target)
    if named is not None:
        message += BOUND_METHOD_HINT.format(method=named)
    raise TargetBuildError(message)


BOUND_METHOD_HINT = "; return `obj.{method}` (a bound method)"


def answering_method(target: Any) -> str | None:
    """The first of ``ANSWERING_METHOD_NAMES`` ``target`` has as a method."""
    return next((m for m in ANSWERING_METHOD_NAMES if _callable_attr(target, m)), None)


def _no_input_key(input_key: str | None, returned: str) -> None:
    """``input_key`` names the dict key a runnable's ``invoke`` takes; for anything
    else it would be ignored, so it is refused instead."""
    if input_key is not None:
        raise TargetBuildError(
            f"input_key ({input_key!r}) names the key of the dict a runnable's invoke() "
            f"takes, but build() returned {returned}; drop input_key, or return the runnable"
        )


def _runnable(target: Any, *, concurrency: int, input_key: str | None) -> Answerer:
    method, fn, is_async = _pick(target, "invoke", "ainvoke", concurrency)
    schema = _input_schema(target)
    properties = _schema_properties(schema)
    key, key_from = input_key, "input_key" if input_key else None
    if key is None:
        key = _schema_key(schema)
        key_from = "input schema" if key else None
    return Answerer(
        target,
        method,
        fn,
        is_async,
        method,
        input_key=key,
        input_key_from=key_from,
        schema_properties=properties,
    )


def _pick(target: Any, sync: str, asynchronous: str, concurrency: int) -> tuple[str, Any, bool]:
    """The sync method at concurrency 1 when there is one; the async one above 1, or
    when there is no sync method."""
    sync_fn = _callable_attr(target, sync)
    async_fn = _callable_attr(target, asynchronous)
    if async_fn is not None and (concurrency > 1 or sync_fn is None):
        return asynchronous, async_fn, True
    assert sync_fn is not None
    return sync, sync_fn, _is_async_callable(sync_fn)


def _is_asgi_app(target: Any) -> bool:
    if not callable(target):
        return False
    try:
        signature = inspect.signature(target)
    except (TypeError, ValueError):
        return False
    positional = [
        p.name
        for p in signature.parameters.values()
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    return positional == ["scope", "receive", "send"]


def _is_async_callable(fn: Any) -> bool:
    if inspect.iscoroutinefunction(fn):
        return True
    if inspect.isfunction(fn) or inspect.ismethod(fn) or isinstance(fn, type):
        return False
    dunder_call = inspect.getattr_static(type(fn), "__call__", None)
    return inspect.iscoroutinefunction(dunder_call)


def _input_schema(target: Any) -> Mapping[str, Any] | None:
    """The runnable's input JSON schema, duck-typed: ``get_input_jsonschema()``, else
    ``input_schema.model_json_schema()``. ``None`` when neither gives a mapping."""
    try:
        getter = _callable_attr(target, "get_input_jsonschema")
        if getter is not None:
            schema = getter()
        else:
            model = _attr(target, "input_schema")
            dump = _callable_attr(model, "model_json_schema") if model is not None else None
            schema = dump() if dump is not None else None
    except Exception:
        return None
    return schema if isinstance(schema, Mapping) else None


def _schema_properties(schema: Mapping[str, Any] | None) -> tuple[str, ...]:
    properties = schema.get("properties") if schema is not None else None
    if not isinstance(properties, Mapping):
        return ()
    return tuple(k for k in properties if isinstance(k, str))


def _schema_key(schema: Mapping[str, Any] | None) -> str | None:
    """The key an object schema with exactly one required property, a string, names."""
    if schema is None or schema.get("type") != "object":
        return None
    properties, required = schema.get("properties"), schema.get("required")
    if not isinstance(properties, Mapping) or not isinstance(required, list | tuple):
        return None
    if len(required) != 1 or not isinstance(required[0], str):
        return None
    prop = properties.get(required[0])
    if isinstance(prop, Mapping) and prop.get("type") == "string":
        return required[0]
    return None


# ---------------------------------------------------------------------------- reading


class ReadPassage(StrictModel):
    """One passage as read from a response: its text, every id it carried (in the
    order tried), the first of them that resolves, and its score."""

    text: str | None
    ids: tuple[str, ...] = ()
    doc_id: str | None = None  # the first of ``ids`` that resolves
    score: float | None = None
    joined: bool = False  # a str context: one passage, never attributed
    shape: str  # the passage row that matched

    @property
    def raw_id(self) -> str | None:
        """The id this passage is known by: the resolved one, else the first tried."""
        if self.doc_id is not None:
            return self.doc_id
        return self.ids[0] if self.ids else None


class Reading(StrictModel):
    """A response read through the table: what Crucible scores, and where each field
    was read from."""

    answer: str
    contexts: tuple[ReadPassage, ...] | None  # None: not reported
    retrieved: tuple[ReadPassage, ...] | None  # None: not reported
    abstained: bool | None  # None: not reported
    read_from: dict[str, str]
    hints: tuple[str, ...] = ()


def read_response(
    raw: Any,
    *,
    method: str,
    contexts_key: str | None = None,
    resolve_id: Callable[[str], bool] | None = None,
) -> Reading:
    """Read one response (RFC §2.3 "Responses", first match wins). ``method`` is the
    call that produced it, as ``Answerer.call_note`` prints it. Raises
    ``MalformedResponse`` for a response the table cannot read."""
    reader = _Reader(method=method, contexts_key=contexts_key, resolve_id=resolve_id)
    try:
        return reader.response(raw)
    except MalformedResponse:
        raise
    except Exception as exc:  # a property or method of the target's object raised
        raise MalformedResponse(
            f"malformed response from {method}: reading {_type_name(raw)} raised {_type_name(exc)}"
        ) from exc


def read_contexts(
    value: Any,
    *,
    method: str,
    where: str,
    resolve_id: Callable[[str], bool] | None = None,
) -> tuple[ReadPassage, ...] | None:
    """Read one contexts value by the contexts rule (a declared refusal's exception
    may carry one in its ``contexts`` attribute)."""
    reader = _Reader(method=method, contexts_key=None, resolve_id=resolve_id)
    try:
        return reader.passages(value, field="contexts", row="refusal", where=where)
    except MalformedResponse:
        raise
    except Exception as exc:
        raise MalformedResponse(
            f"malformed response from {method}: reading {where} raised {_type_name(exc)}"
        ) from exc


class _Reader:
    def __init__(
        self,
        *,
        method: str,
        contexts_key: str | None,
        resolve_id: Callable[[str], bool] | None,
    ) -> None:
        self.method = method
        self.contexts_key = contexts_key
        self.resolve_id = resolve_id
        self.read_from: dict[str, list[str]] = {"method": [method]}
        self.hints: list[str] = []

    # -- the response table

    def response(self, raw: Any) -> Reading:
        if isinstance(raw, str):
            self._note("answer", "str")
            return self._reading(_plain(raw), None, None, None, row="str")
        if isinstance(raw, Response):
            return self._response_object(raw)
        fields = _model_fields(raw)
        if fields is not None and any(k in fields for k in self._mapping_fields()):
            kind = "dataclass" if dataclasses.is_dataclass(raw) else "pydantic model"
            return self._mapping(fields, row=kind, label="field")
        if isinstance(raw, Mapping):
            return self._mapping(raw, row="mapping", label="key")
        if (
            isinstance(raw, tuple)
            and len(raw) == 2
            and isinstance(raw[1], Sequence)
            and not isinstance(raw[1], str | bytes | bytearray)
        ):
            row = "(answer, passages) tuple"
            answer = self.answer(raw[0], row=row, where="[0]")
            contexts = self.passages(raw[1], field="contexts", row=row, where="[1]")
            return self._reading(answer, contexts, None, None, row=row)
        if _has(raw, "response") and _has(raw, "source_nodes"):
            row = "LlamaIndex Response"
            answer = self.answer(_attr(raw, "response"), row=row, where=".response")
            contexts = self.passages(
                _attr(raw, "source_nodes"), field="contexts", row=row, where=".source_nodes"
            )
            return self._reading(answer, contexts, None, None, row=row)
        if _has(raw, "content") or _has(raw, "text"):
            row = "chat message"
            return self._reading(self.answer(raw, row=row, where=""), None, None, None, row=row)
        if isinstance(raw, list | tuple) and raw and all(_passage_shaped(x) for x in raw):
            raise self._malformed(f"a {_type_name(raw)} of passages", RETRIEVER_HINT)
        keys = _keys_of(fields) if fields is not None else ""
        raise self._malformed(
            "other",
            f"{_type_name(raw)} is not a response rag-crucible reads{keys}; return a str, "
            "a dict with `answer`, or rag_crucible.targets.Response",
        )

    def _mapping_fields(self) -> tuple[str, ...]:
        """The fields that send a model to the mapping row: any it would read, and
        ``sources`` and ``documents``, which it reads under ``contexts_key`` or
        hints about. A model carrying one is then read as the same dict is, never
        as a chat message that drops it without the hint."""
        named = (self.contexts_key,) if self.contexts_key is not None else ()
        return (
            *ANSWER_KEYS,
            *CONTEXT_KEYS,
            *UNREAD_CONTEXT_KEYS,
            *named,
            "retrieved",
            "abstained",
        )

    def _response_object(self, raw: Response) -> Reading:
        row = "Response"
        answer = self.answer(raw.answer, row=row, where=".answer")
        contexts = self.passages(raw.contexts, field="contexts", row=row, where=".contexts")
        retrieved = self.passages(raw.retrieved, field="retrieved", row=row, where=".retrieved")
        abstained = self._abstained(raw.abstained, row=row, where=".abstained")
        return self._reading(answer, contexts, retrieved, abstained, row=row)

    def _mapping(self, mapping: Mapping[Any, Any], *, row: str, label: str) -> Reading:
        answer_key = _first_present(mapping, ANSWER_KEYS)
        if answer_key is None:
            raise self._malformed(
                row,
                "no answer: none of `answer`, `result`, `output`, `response` is present"
                + _keys_of(mapping),
            )
        answer = self.answer(mapping[answer_key], row=row, where=f" {label} `{answer_key}`")
        if self.contexts_key is not None:
            contexts_key: str | None = self.contexts_key
            contexts_note = f" {label} `{self.contexts_key}` (contexts_key)"
        else:
            contexts_key = _first_present(mapping, CONTEXT_KEYS)
            contexts_note = f" {label} `{contexts_key}`"
            if contexts_key is None:
                for unread in UNREAD_CONTEXT_KEYS:
                    if mapping.get(unread) is not None:
                        self.hints.append(
                            f"found `{unread}`; if these are every passage your generator "
                            f"saw, pass `--contexts-key {unread}` (or `target.contexts_key: "
                            f"{unread}`)"
                        )
        contexts = None
        if contexts_key is not None:
            contexts = self.passages(
                mapping.get(contexts_key), field="contexts", row=row, where=contexts_note
            )
        retrieved = self.passages(
            mapping.get("retrieved"), field="retrieved", row=row, where=f" {label} `retrieved`"
        )
        abstained = self._abstained(
            mapping.get("abstained"), row=row, where=f" {label} `abstained`"
        )
        return self._reading(answer, contexts, retrieved, abstained, row=row)

    def _reading(
        self,
        answer: str,
        contexts: tuple[ReadPassage, ...] | None,
        retrieved: tuple[ReadPassage, ...] | None,
        abstained: bool | None,
        *,
        row: str,
    ) -> Reading:
        self._note("response", row)
        for field, value in (("contexts", contexts), ("retrieved", retrieved)):
            if value is None:
                self._note(field, "not reported")
        if abstained is None:
            self._note("abstained", "not reported")
        return Reading(
            answer=answer,
            contexts=contexts,
            retrieved=retrieved,
            abstained=abstained,
            read_from={k: "; ".join(v) for k, v in self.read_from.items()},
            hints=tuple(self.hints),
        )

    # -- the answer rule

    def answer(self, value: Any, *, row: str, where: str) -> str:
        """A ``str``, or one level down an object or mapping whose ``.content`` or
        ``.text`` is one; a ``.content`` list is joined from its text blocks."""
        label = where.strip() or row
        if isinstance(value, str):
            self._note("answer", f"{row}{where}")
            return _plain(value)
        if isinstance(value, Mapping):
            content, text = value.get("content"), value.get("text")
        else:
            content, text = _attr(value, "content"), _attr(value, "text")
        if content is not None:
            if isinstance(content, str):
                self._note("answer", f"{row}{where} .content")
                return _plain(content)
            if isinstance(content, list | tuple):
                joined = self._text_blocks(content, row=row, label=label)
                self._note("answer", f"{row}{where} .content (text blocks)")
                return joined
            raise self._malformed(
                row, f"{label}.content is a {_type_name(content)}, not a str or content blocks"
            )
        if isinstance(text, str):
            self._note("answer", f"{row}{where} .text")
            return _plain(text)
        if text is not None and not callable(text):
            raise self._malformed(row, f"{label}.text is a {_type_name(text)}, not a str")
        raise self._malformed(
            row,
            f"the answer ({label}) is a {_type_name(value)}, not a str or a message whose "
            ".content or .text is a str",
        )

    def _text_blocks(self, blocks: Sequence[Any], *, row: str, label: str) -> str:
        parts: list[str] = []
        for block in blocks:
            if isinstance(block, str):
                parts.append(_plain(block))
                continue
            if isinstance(block, Mapping):
                kind, text = block.get("type"), block.get("text")
            else:
                kind, text = _attr(block, "type"), _attr(block, "text")
            if kind == "text":
                if not isinstance(text, str):
                    raise self._malformed(
                        row, f"a text block of {label}.content has a {_type_name(text)} text"
                    )
                parts.append(_plain(text))
            elif not isinstance(kind, str):
                raise self._malformed(
                    row,
                    f"an item of {label}.content is a {_type_name(block)}, not a content block",
                )
        if not parts:
            raise self._malformed(row, f"{label}.content holds no text block")
        return "".join(parts)

    def _abstained(self, value: Any, *, row: str, where: str) -> bool | None:
        if value is None:
            return None
        if not isinstance(value, bool):
            raise self._malformed(
                row, f"{where.strip()} is a {_type_name(value)}, not a bool or None"
            )
        self._note("abstained", f"{row}{where}")
        return value

    # -- the contexts rule and the passage table

    def passages(
        self, value: Any, *, field: str, row: str, where: str
    ) -> tuple[ReadPassage, ...] | None:
        if value is None:
            return None
        if isinstance(value, str):
            self._note(field, f"{row}{where} (one joined str)")
            return (ReadPassage(text=_plain(value), joined=True, shape="joined str"),)
        if isinstance(value, bytes | bytearray | memoryview):
            raise self._malformed(row, f"{where.strip()} is bytes, not passages")
        if isinstance(value, Mapping) or not isinstance(value, Sequence):
            raise self._malformed(
                row, f"{where.strip()} is a {_type_name(value)}, not a list of passages"
            )
        self._note(field, f"{row}{where}")
        return tuple(self.passage(item, field=field, row=row) for item in value)

    def passage(self, item: Any, *, field: str, row: str) -> ReadPassage:
        if isinstance(item, str):
            if item and not any(ch.isspace() for ch in item):
                resolves = self._resolves(item)
                if resolves or _looks_like_path(item):
                    self._note(f"{field}.passages", "id str")
                    return ReadPassage(
                        text=None, ids=(item,), doc_id=item if resolves else None, shape="id str"
                    )
            self._note(f"{field}.passages", "str")
            return ReadPassage(text=_plain(item), shape="str")
        if isinstance(item, tuple) and len(item) == 2 and _is_number(item[1]):
            inner = self.passage(item[0], field=field, row=row)
            score = self._score(item[1], row=row, where=f"a {field} (passage, score) tuple")
            self._note(f"{field}.score", "(passage, score) tuple")
            return inner.model_copy(update={"score": score, "shape": f"({inner.shape}, score)"})
        if isinstance(item, Context):
            return self._fields(
                field,
                row,
                shape="Context",
                text=(".text", item.text),
                ids=[(".doc_id", item.doc_id)],
                score=(".score", item.score),
            )
        if isinstance(item, Mapping):
            text_key = _first_present(item, PASSAGE_TEXT_KEYS)
            return self._fields(
                field,
                row,
                shape="mapping",
                text=(f"`{text_key}`", item[text_key]) if text_key else None,
                ids=[(f"`{key}`", _dotted(item, key, row, self)) for key in PASSAGE_ID_KEYS],
                score=("`score`", item.get("score")),
            )
        if _has(item, "page_content") and _has(item, "metadata"):
            metadata = _attr(item, "metadata")
            return self._fields(
                field,
                row,
                shape="LangChain Document",
                text=(".page_content", _attr(item, "page_content")),
                ids=[
                    (".metadata.doc_id", _meta(metadata, "doc_id", row, self)),
                    (".metadata.source", _meta(metadata, "source", row, self)),
                    (".id", _attr(item, "id")),
                ],
                score=None,
            )
        if _has(item, "node") and _has(item, "score"):
            node = _attr(item, "node")
            get_content = _callable_attr(node, "get_content")
            metadata = _attr(node, "metadata")
            return self._fields(
                field,
                row,
                shape="LlamaIndex NodeWithScore",
                text=(".node.get_content()", get_content() if get_content else None),
                ids=[
                    (".node.metadata.doc_id", _meta(metadata, "doc_id", row, self)),
                    (".node.ref_doc_id", _attr(node, "ref_doc_id")),
                    (".node.metadata.file_path", _meta(metadata, "file_path", row, self)),
                    (".node.node_id", _attr(node, "node_id")),
                ],
                score=(".score", _attr(item, "score")),
            )
        if _has(item, "content") and _has(item, "meta"):
            meta = _attr(item, "meta")
            return self._fields(
                field,
                row,
                shape="Haystack Document",
                text=(".content", _attr(item, "content")),
                ids=[
                    (".meta.doc_id", _meta(meta, "doc_id", row, self)),
                    (".meta.file_path", _meta(meta, "file_path", row, self)),
                    (".id", _attr(item, "id")),
                ],
                score=(".score", _attr(item, "score")),
            )
        raise self._malformed(
            row,
            f"a {field} passage is a {_type_name(item)}{_keys_of(item)}, which has neither "
            "text nor an id",
        )

    def _fields(
        self,
        field: str,
        row: str,
        *,
        shape: str,
        text: tuple[str, Any] | None,
        ids: list[tuple[str, Any]],
        score: tuple[str, Any] | None,
    ) -> ReadPassage:
        where = f"a {field} passage ({shape})"
        passage_text: str | None = None
        if text is not None and text[1] is not None:
            if not isinstance(text[1], str):
                raise self._malformed(
                    row, f"{where}: {text[0]} is a {_type_name(text[1])}, not a str"
                )
            passage_text = _plain(text[1])
            self._note(f"{field}.text", text[0])
        tried: list[tuple[str, str]] = []
        for key, value in ids:
            if value is None:
                continue
            if not isinstance(value, str):
                raise self._malformed(row, f"{where}: {key} is a {_type_name(value)}, not a str")
            tried.append((key, _plain(value)))
        if passage_text is None and not tried:
            raise self._malformed(row, f"{where} has neither text nor an id")
        resolved = next(((k, v) for k, v in tried if self._resolves(v)), None)
        if resolved is not None:
            self._note(f"{field}.id", resolved[0])
        elif tried:
            self._note(f"{field}.id", f"{tried[0][0]} (resolves to no document)")
        passage_score = None
        if score is not None and score[1] is not None:
            passage_score = self._score(score[1], row=row, where=f"{where}: {score[0]}")
            self._note(f"{field}.score", score[0])
        self._note(f"{field}.passages", shape)
        return ReadPassage(
            text=passage_text,
            ids=tuple(v for _, v in tried),
            doc_id=resolved[1] if resolved else None,
            score=passage_score,
            shape=shape,
        )

    def _score(self, value: Any, *, row: str, where: str) -> float:
        if not _is_number(value):
            raise self._malformed(row, f"{where} is a {_type_name(value)}, not a number")
        score = float(value)
        if not math.isfinite(score):
            raise self._malformed(row, f"{where} is {score}, not a finite number")
        return score

    def _resolves(self, value: str) -> bool:
        return bool(self.resolve_id(value)) if self.resolve_id is not None else False

    # -- bookkeeping

    def _note(self, field: str, source: str) -> None:
        seen = self.read_from.setdefault(field, [])
        if source not in seen:
            seen.append(source)

    def _malformed(self, row: str, problem: str) -> MalformedResponse:
        return MalformedResponse(f"malformed response from {self.method}: {row}: {problem}")


# --------------------------------------------------------------- across many responses


def merge_read_from(readings: Iterable[Reading]) -> dict[str, tuple[str, ...]]:
    """Every distinct source of every field over many responses, first seen first."""
    merged: dict[str, list[str]] = {}
    for reading in readings:
        for field, sources in reading.read_from.items():
            seen = merged.setdefault(field, [])
            for source in sources.split("; "):
                if source not in seen:
                    seen.append(source)
    return {field: tuple(sources) for field, sources in merged.items()}


def passage_chars(readings: Iterable[Reading]) -> dict[str, tuple[int, int, int]]:
    """p10, p50 and p90 of passage text length in characters, per ranking variant
    (``ranking=context`` from contexts, ``ranking=retrieved`` from retrieved), over
    every passage that carries text. A variant with no such passage is absent, not
    zero. Percentiles are nearest-rank."""
    lengths: dict[str, list[int]] = {VARIANT_CONTEXT: [], VARIANT_RETRIEVED: []}
    for reading in readings:
        for variant, passages in (
            (VARIANT_CONTEXT, reading.contexts),
            (VARIANT_RETRIEVED, reading.retrieved),
        ):
            for passage in passages or ():
                if passage.text is not None:
                    lengths[variant].append(len(passage.text))
    return {
        variant: (_rank(values, 10), _rank(values, 50), _rank(values, 90))
        for variant, values in lengths.items()
        if values
    }


def _rank(values: list[int], percent: int) -> int:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percent / 100 * len(ordered)) - 1)]


# ------------------------------------------------------------------------------ helpers


def _attr(obj: Any, name: str) -> Any:
    """``getattr(obj, name, None)``, with a property that raises read as absent."""
    try:
        return getattr(obj, name, None)
    except Exception:
        return None


def _has(obj: Any, name: str) -> bool:
    try:
        getattr(obj, name)
    except Exception:
        return False
    return True


def _callable_attr(obj: Any, name: str) -> Any:
    value = _attr(obj, name)
    return value if callable(value) else None


def _plain(value: str) -> str:
    """The exact ``str`` of a ``str`` subclass, without calling its ``__str__``."""
    return value if type(value) is str else str.__str__(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _first_present(mapping: Mapping[Any, Any], keys: Sequence[str]) -> str | None:
    """The first key that is there with a value other than ``None``."""
    return next((k for k in keys if mapping.get(k) is not None), None)


def _looks_like_path(value: str) -> bool:
    return "/" in value or "\\" in value or "://" in value or _PATH_SUFFIX.search(value) is not None


def _model_fields(obj: Any) -> dict[str, Any] | None:
    """A pydantic model's or a dataclass instance's fields, one level: the values as
    they are, nested models included."""
    if isinstance(obj, type):
        return None
    if dataclasses.is_dataclass(obj):
        return {f.name: _attr(obj, f.name) for f in dataclasses.fields(obj)}
    if _callable_attr(obj, "model_dump") is None:
        return None
    declared = _attr(type(obj), "model_fields")
    if isinstance(declared, Mapping):
        fields = {name: _attr(obj, name) for name in declared if isinstance(name, str)}
        extra = _attr(obj, "model_extra")
        if isinstance(extra, Mapping):
            fields.update({k: v for k, v in extra.items() if isinstance(k, str)})
        return fields
    dumped = obj.model_dump()
    return (
        {k: v for k, v in dumped.items() if isinstance(k, str)}
        if isinstance(dumped, Mapping)
        else None
    )


def _dotted(item: Mapping[Any, Any], key: str, row: str, reader: _Reader) -> Any:
    if "." not in key:
        return item.get(key)
    outer, inner = key.split(".", 1)
    return _meta(item.get(outer), inner, row, reader, where=f"`{outer}`")


def _meta(metadata: Any, key: str, row: str, reader: _Reader, *, where: str = "metadata") -> Any:
    if metadata is None:
        return None
    if not isinstance(metadata, Mapping):
        raise reader._malformed(
            row, f"a passage's {where} is a {_type_name(metadata)}, not a mapping"
        )
    return metadata.get(key)


def _passage_shaped(item: Any) -> bool:
    if isinstance(item, str | Context):
        return True
    if isinstance(item, tuple) and len(item) == 2 and _is_number(item[1]):
        return _passage_shaped(item[0])
    if isinstance(item, Mapping):
        return any(
            item.get(k) is not None for k in (*PASSAGE_TEXT_KEYS, "doc_id", "id", "metadata")
        )
    return (
        (_has(item, "page_content") and _has(item, "metadata"))
        or (_has(item, "node") and _has(item, "score"))
        or (_has(item, "content") and _has(item, "meta"))
    )


def _type_name(value: Any) -> str:
    """A type's name for a message: ``module.qualname`` outside builtins."""
    cls = value if isinstance(value, type) and value is not type else type(value)
    module = getattr(cls, "__module__", None)
    qualname = getattr(cls, "__qualname__", cls.__name__)
    if not isinstance(module, str) or module == "builtins":
        return str(qualname)
    return f"{module}.{qualname}"


def _keys_of(value: Any) -> str:
    """`` (keys: a, b)`` for a mapping's string keys, else ``""``."""
    if not isinstance(value, Mapping):
        return ""
    keys = [k for k in value if isinstance(k, str)]
    return f" (keys: {', '.join(keys)})" if keys else " (no keys)"


def _callable_name(fn: Any) -> str:
    if isinstance(fn, type):
        return _type_name(fn)
    name = _attr(fn, "__qualname__") if (inspect.isfunction(fn) or inspect.ismethod(fn)) else None
    if isinstance(name, str):
        return name.rsplit("<locals>.", 1)[-1]  # a nested function prints by its own name
    return f"{_type_name(fn)}.__call__"
