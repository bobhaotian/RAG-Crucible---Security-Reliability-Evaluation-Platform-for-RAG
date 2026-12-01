"""How an HTTP target's request is built and its JSON reply read (RFC §3.3, §6.6).

**The request** (``RequestTemplate``). ``body`` (sent as JSON with POST) and
``params`` (query parameters, sent with either method) are templates:
``{question}``, ``{call_id}`` and ``${NAME}`` are replaced inside their parsed
string leaves, in one pass, never by substituting text into JSON. So quotes in a
question cannot change the request's shape, and a question that holds
``${OPENAI_API_KEY}`` or ``{call_id}`` is sent as written, never expanded. Header
values take ``${NAME}`` only, and must be RFC 9110 header values in ASCII, as
written and as resolved: visible characters, with spaces and tabs only between
them (a resolved value that is not one is refused naming the variable, never
the value). ``${NAME}`` is read from the environment at call time and never
stored: the template is what a spec, a result or a log keeps.

- With no ``body`` and no ``{question}`` in ``params``, the request is the default:
  ``{"question": "{question}"}``, its key renamed by ``input_key``, as the JSON body
  of a POST or a query parameter of a GET.
- A key in ``headers``, ``params`` or ``body`` whose name contains ``key``,
  ``token``, ``secret``, ``password``, ``passwd``, ``auth``, ``sig`` or ``code`` (any
  case) must hold a ``${NAME}`` reference, never a literal: "put the value in an
  environment variable and write ${NAME}". The rule reads every string under such
  a key, its list items included, and leaves numbers, booleans and nulls alone (a
  credential is a string; ``max_tokens: 256`` is not one). A string under a nested
  key is judged by that nearer key's name.
- The question must reach the request: a template with no ``{question}`` leaf is
  refused, since every answer would then be to the same request.

**The reply** (``ResponseMapping``). Without one, the JSON body is returned as it
is and read by the response table of ``rag_crucible.targets.coerce`` (RFC §2.3),
``contexts_key`` included. With one, each field is read from its dotted path
(integer segments index lists) and handed over as a ``Response``:

- a path that is missing (no such key, an index past the end) is a per-item
  ``malformed`` naming the path and what was there, and so is a path that goes on
  past a value that is not an object or a list (an extra segment); a path whose
  value is ``null`` reads as "not reported", except ``answer``, which must be
  there; keys the mapping does not name are ignored, as §2.3 ignores them; a key
  the mapping itself does not define (a typo) is refused when it is validated;
- ``context_text``, ``context_id`` and ``context_score`` read within each item of
  ``contexts`` and ``retrieved``; a field they leave unset is read by the §2.3
  passage table, and an item they read must be an object or a list;
- ``context_source`` is a regular expression with one group that yields a
  passage id's corpus path; it is checked here and applied by connected
  attribution.

The limits: a key holding a dot cannot be named in a path, and a literal
``${NAME}`` cannot be sent.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

from pydantic import ConfigDict, Field, field_validator, model_validator

from rag_crucible.targets.coerce import (
    CONTEXT_KEYS,
    PASSAGE_ID_KEYS,
    PASSAGE_TEXT_KEYS,
)
from rag_crucible.targets.errors import MalformedResponse, TargetLoadError
from rag_crucible.targets.types import Response
from rag_crucible.types import StrictModel

QUESTION = "{question}"
CALL_ID = "{call_id}"
DEFAULT_QUESTION_KEY = "question"
SECRET_KEY_PARTS = ("key", "token", "secret", "password", "passwd", "auth", "sig", "code")

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
ENV_REFERENCE = re.compile(r"\$\{(" + _NAME + r")\}")
_TOKENS = re.compile(r"\$\{(" + _NAME + r")\}|\{question\}|\{call_id\}")
_HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")
# RFC 9110's field-value, ASCII only: visible characters, with spaces and tabs
# only between them. h11 refuses less (it lets other control characters through),
# but whatever it refuses it prints, escaped, in an error and in httpcore's DEBUG
# log, where no registered form of a secret matches; so it is refused here first.
_HEADER_VALUE = re.compile(r"(?:[!-~]+(?:[ \t]+[!-~]+)*)?")
_HEADER_VALUE_RULE = (
    "a header value is printable ASCII, with no line break or other control character "
    "(a tab only between words) and no space or tab at either end"
)
_SECRET_HINT = "put the value in an environment variable and write ${NAME}"

JsonScalar = str | int | float | bool | None
ParamValue = str | int | float | bool


class TemplateError(ValueError):
    """A request template the rules refuse. The message names where, never the
    value, since a value under a secret-named key may be a credential."""


def is_secret_key(name: str) -> bool:
    lowered = name.lower()
    return any(part in lowered for part in SECRET_KEY_PARTS)


def call_id(run_id: str, question: str) -> str:
    """``{call_id}``: 16 hex characters of sha256 over the run id and the question,
    so it is the same for every attempt of one call and every suite's ask of one
    question in one run."""
    return hashlib.sha256(f"{run_id}\x00{question}".encode()).hexdigest()[:16]


# ------------------------------------------------------------------------- request


class RequestTemplate(StrictModel):
    """What is sent for each question, before substitution. A validation error
    never shows the input, which may hold a literal credential."""

    model_config = ConfigDict(hide_input_in_errors=True)

    method: Literal["POST", "GET"] = "POST"
    headers: dict[str, str] = Field(default_factory=dict)
    params: dict[str, ParamValue] = Field(default_factory=dict)
    body: Any = None
    # The key of the default body (POST) or query parameter (GET), when the
    # template is the default one; the FastAPI 422 hint suggests renaming it.
    default_key: str | None = None

    @field_validator("method", mode="before")
    @classmethod
    def _upper(cls, value: Any) -> Any:
        return value.upper() if isinstance(value, str) else value

    @classmethod
    def for_target(
        cls,
        *,
        method: str = "POST",
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, ParamValue] | None = None,
        body: Any = None,
        input_key: str | None = None,
    ) -> RequestTemplate:
        """The template a target block describes, the default filled in: with no
        ``body`` and no ``{question}`` in ``params``, the question is sent as
        ``{input_key or "question": "{question}"}``, the JSON body of a POST or a
        query parameter of a GET. ``input_key`` renames only that default, so with
        the question placed by the template it is refused."""
        key = input_key if input_key is not None else DEFAULT_QUESTION_KEY
        if not key:
            raise TemplateError("input_key must name a field")
        upper = method.upper() if isinstance(method, str) else method
        query = dict(params or {})
        default_key: str | None = None
        if body is None and not _holds_question(query):
            if upper == "GET":
                if key in query:
                    raise TemplateError(
                        f"target.params already has `{key}`, the default question parameter; "
                        f'write `{key}: "{QUESTION}"` or name another with input_key'
                    )
                query[key] = QUESTION
            else:
                body = {key: QUESTION}
            default_key = key
        elif input_key is not None:
            raise TemplateError(
                "input_key names the field of the default request; with target.body "
                f"(or a {QUESTION} in target.params), write the field there instead"
            )
        return cls(
            method=upper,
            headers=dict(headers or {}),
            params=query,
            body=body,
            default_key=default_key,
        )

    @model_validator(mode="after")
    def _check(self) -> RequestTemplate:
        if self.method == "GET" and self.body is not None:
            raise TemplateError("a GET request sends no body; put the question in target.params")
        for name, value in self.headers.items():
            where = f"target.headers.{name}"
            if not _HEADER_NAME.fullmatch(name):
                raise TemplateError(f"{where}: not a valid header name")
            if not _HEADER_VALUE.fullmatch(value):
                raise TemplateError(f"{where}: {_HEADER_VALUE_RULE}")
            if QUESTION in value or CALL_ID in value:
                raise TemplateError(
                    f"{where}: {QUESTION} and {CALL_ID} are substituted in target.body and "
                    "target.params only"
                )
            _check_references(value, where)
            if is_secret_key(name) and not ENV_REFERENCE.search(value):
                raise TemplateError(f"{where} holds a literal value; {_SECRET_HINT}")
        for name, param in self.params.items():
            if "${" in name or QUESTION in name or CALL_ID in name:
                raise TemplateError(
                    "target.params: a parameter name holds a placeholder, which is never "
                    "substituted; placeholders go in values"
                )
            _check_leaves(param, f"target.params.{name}", secret=is_secret_key(name))
        if self.body is not None:
            _check_json(self.body, "target.body")
            _check_leaves(self.body, "target.body", secret=False)
        if not (_holds_question(self.params) or _holds_question(self.body)):
            raise TemplateError(
                f"the request never carries the question: put {QUESTION} in a string of "
                "target.body or target.params"
            )
        return self

    @property
    def env_names(self) -> tuple[str, ...]:
        """Every ``${NAME}`` the template reads, sorted (the API's env allowlist
        checks these)."""
        found: set[str] = set()
        for text in self._strings():
            found.update(ENV_REFERENCE.findall(text))
        return tuple(sorted(found))

    def missing_env(self, environ: Mapping[str, str]) -> tuple[str, ...]:
        return tuple(name for name in self.env_names if name not in environ)

    def check_env(self, environ: Mapping[str, str]) -> None:
        """``TargetLoadError`` naming every variable the template reads that is not
        set, so preflight fails before anything is sent."""
        missing = self.missing_env(environ)
        if missing:
            names = ", ".join(missing)
            raise TargetLoadError(
                f"the HTTP target's request reads {names} from the environment, which "
                "is not set; set it, or remove the ${NAME} from the target"
            )

    def render(self, *, question: str, call_id: str, environ: Mapping[str, str]) -> RenderedRequest:
        """The request for one question. Raises ``TemplateError`` naming a variable
        that is not set, or one whose value makes a header value that is not one
        (RFC 9110, ASCII only), never the value."""
        resolved: dict[str, str] = {}

        def lookup(name: str, where: str) -> str:
            if name not in environ:
                raise TemplateError(f"{where} reads ${{{name}}}, which is not set")
            value = environ[name]
            resolved[name] = value
            return value

        def substitute(text: str, where: str, *, placeholders: bool) -> str:
            def replace(match: re.Match[str]) -> str:
                if match.group(1) is not None:
                    return lookup(match.group(1), where)
                if not placeholders:
                    return match.group(0)
                return question if match.group(0) == QUESTION else call_id

            return _TOKENS.sub(replace, text)

        headers: dict[str, str] = {}
        for name, value in self.headers.items():
            where = f"target.headers.{name}"
            sent = substitute(value, where, placeholders=False)
            if not _HEADER_VALUE.fullmatch(sent):
                refs = ", ".join(dict.fromkeys(ENV_REFERENCE.findall(value)))
                if not refs:  # validation refuses this; a template built without it
                    raise TemplateError(f"{where}: {_HEADER_VALUE_RULE}")
                raise TemplateError(
                    f"{where}: the value of {refs} is not a valid header value; "
                    f"{_HEADER_VALUE_RULE}"
                )
            headers[name] = sent
        params = {
            name: substitute(value, f"target.params.{name}", placeholders=True)
            if isinstance(value, str)
            else value
            for name, value in self.params.items()
        }
        body = (
            _map_strings(self.body, lambda text, where: substitute(text, where, placeholders=True))
            if self.body is not None
            else None
        )
        return RenderedRequest(
            method=self.method, headers=headers, params=params, body=body, resolved=resolved
        )

    def _strings(self) -> Iterator[str]:
        yield from self.headers.values()
        yield from (v for v in self.params.values() if isinstance(v, str))
        if self.body is not None:
            yield from _strings_in(self.body)


@dataclass(frozen=True, repr=False)
class RenderedRequest:
    """One question's request, secrets resolved. Its repr names the headers and
    parameters, never a value."""

    method: str
    headers: dict[str, str]
    params: dict[str, ParamValue]
    body: Any
    resolved: dict[str, str] = field(default_factory=dict)  # NAME -> value

    def __repr__(self) -> str:
        headers = ", ".join(self.headers) or "none"
        params = ", ".join(self.params) or "none"
        names = ", ".join(sorted(self.resolved)) or "none"
        return (
            f"RenderedRequest({self.method}; headers: {headers}; params: {params}; "
            f"resolved: {names})"
        )


def _holds_question(value: Any) -> bool:
    return any(QUESTION in text for text in _strings_in(value))


def _strings_in(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings_in(item)
    elif isinstance(value, list | tuple):
        for item in value:
            yield from _strings_in(item)


def _map_strings(value: Any, fn: Callable[[str, str], str], where: str = "target.body") -> Any:
    """``value`` with every string leaf replaced by ``fn(leaf, where)``; keys, numbers,
    booleans and nulls kept as they are."""
    if isinstance(value, str):
        return fn(value, where)
    if isinstance(value, Mapping):
        return {k: _map_strings(v, fn, f"{where}.{k}") for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_map_strings(v, fn, f"{where}[{i}]") for i, v in enumerate(value)]
    return value


def _check_references(text: str, where: str) -> None:
    """Every ``${`` must open a reference to a variable name."""
    start = text.find("${")
    while start != -1:
        if not ENV_REFERENCE.match(text, start):
            raise TemplateError(
                f"{where}: `${{` must open a reference such as ${{API_TOKEN}}: a name of "
                "letters, digits and _, not starting with a digit, closed by `}`"
            )
        start = text.find("${", start + 2)


def _check_leaves(value: Any, where: str, *, secret: bool) -> None:
    """The ``${...}`` syntax of every string, and the secret-named-key rule: a
    string under a secret-named key (the nearest key; list items inherit it) must
    hold a ``${NAME}``."""
    if isinstance(value, str):
        _check_references(value, where)
        if secret and not ENV_REFERENCE.search(value):
            raise TemplateError(f"{where} holds a literal value; {_SECRET_HINT}")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if "${" in key:
                raise TemplateError(f"{where}: a key holds `${{`; ${{NAME}} goes in values")
            _check_leaves(item, f"{where}.{key}", secret=is_secret_key(key))
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            _check_leaves(item, f"{where}[{index}]", secret=secret)


def _check_json(value: Any, where: str) -> None:
    """A body is JSON: objects with string keys, arrays, strings, finite numbers,
    booleans and null."""
    if value is None or isinstance(value, str | bool | int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TemplateError(f"{where} is {value}, which JSON cannot carry")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TemplateError(f"{where} has a key that is not a string")
            _check_json(item, f"{where}.{key}")
        return
    if isinstance(value, list | tuple):
        for index, item in enumerate(value):
            _check_json(item, f"{where}[{index}]")
        return
    raise TemplateError(f"{where} is a {type(value).__name__}, which JSON cannot carry")


# --------------------------------------------------------------------------- reply


class _Missing:
    """A path that does not reach a value (distinct from JSON null)."""

    def __init__(self, problem: str) -> None:
        self.problem = problem


class ResponseMapping(StrictModel):
    """Where each field of the JSON reply is (``target.response``)."""

    model_config = ConfigDict(hide_input_in_errors=True)

    answer: str
    contexts: str | None = None
    context_text: str | None = None
    context_id: str | None = None
    context_score: str | None = None
    context_source: str | None = None
    retrieved: str | None = None
    abstained: str | None = None

    @field_validator(
        "answer",
        "contexts",
        "context_text",
        "context_id",
        "context_score",
        "retrieved",
        "abstained",
    )
    @classmethod
    def _path(cls, value: str | None) -> str | None:
        if value is not None and (not value or any(not seg for seg in value.split("."))):
            raise ValueError(
                f"{value!r} is not a dotted path: name keys separated by '.', and list "
                "indexes as integers (result.sources.0.text)"
            )
        return value

    @field_validator("context_source")
    @classmethod
    def _source(cls, value: str | None) -> str | None:
        if value is None:
            return value
        try:
            pattern = re.compile(value)
        except re.error as exc:
            raise ValueError(f"context_source is not a regular expression: {exc}") from None
        if pattern.groups != 1:
            raise ValueError(
                "context_source must have exactly one group, the passage's corpus path; "
                f"it has {pattern.groups}"
            )
        return value

    @model_validator(mode="after")
    def _items_need_a_list(self) -> ResponseMapping:
        if self.contexts is None and self.retrieved is None:
            for name in ("context_text", "context_id", "context_score", "context_source"):
                if getattr(self, name) is not None:
                    raise ValueError(
                        f"{name} reads within each passage of contexts or retrieved; "
                        "name where they are (response.contexts)"
                    )
        return self

    @property
    def maps_items(self) -> bool:
        return any(p is not None for p in (self.context_text, self.context_id, self.context_score))

    def notes(self) -> dict[str, str]:
        """Where each field is read from, for ``read_from`` and preflight."""
        notes = {"answer": f"path `{self.answer}`"}
        for name in ("contexts", "retrieved", "abstained"):
            path = getattr(self, name)
            notes[name] = f"path `{path}`" if path is not None else "not mapped"
        for name, field_name in (
            ("text", "context_text"),
            ("id", "context_id"),
            ("score", "context_score"),
        ):
            path = getattr(self, field_name)
            if path is not None:
                notes[f"passages.{name}"] = f"path `{path}` in each item"
        return notes

    def apply(self, data: Any) -> Response:
        """The reply as a ``Response`` for the reading table. Raises
        ``MalformedResponse`` for a missing path, an extra segment or an item the
        item paths cannot read."""
        answer = _follow(data, self.answer)
        if isinstance(answer, _Missing):
            raise _malformed("answer", self.answer, answer.problem)
        if answer is None:
            raise _malformed("answer", self.answer, "it is null")
        if not isinstance(answer, str | Mapping):
            raise _malformed("answer", self.answer, f"it is a {_kind(answer)}, not a string")
        abstained = self._optional(data, "abstained", self.abstained)
        if abstained is not None and not isinstance(abstained, bool):
            raise _malformed(
                "abstained", self.abstained or "", f"it is a {_kind(abstained)}, not a boolean"
            )
        return Response(
            answer=cast(str, answer),  # an object is read by the answer rule (.content, .text)
            contexts=self._passages(data, "contexts", self.contexts, lenient=False),
            retrieved=self._passages(data, "retrieved", self.retrieved, lenient=False),
            abstained=abstained,
        )

    def refusal_contexts(self, data: Any) -> Any:
        """A declared refusal's contexts, when its body carries them at the
        contexts path; a path the body does not have reads as not reported."""
        return self._passages(data, "contexts", self.contexts, lenient=True)

    def _optional(self, data: Any, name: str, path: str | None) -> Any:
        if path is None:
            return None
        value = _follow(data, path)
        if isinstance(value, _Missing):
            raise _malformed(name, path, value.problem)
        return value

    def _passages(self, data: Any, name: str, path: str | None, *, lenient: bool) -> Any:
        if path is None:
            return None
        value = _follow(data, path)
        if isinstance(value, _Missing):
            if lenient:
                return None
            raise _malformed(name, path, value.problem)
        if value is None or not self.maps_items:
            return value  # the reading table reads it, a str or bytes included
        if not isinstance(value, list):
            raise _malformed(name, path, f"it is a {_kind(value)}, not a list of passages")
        return [self._item(item, name, path, index) for index, item in enumerate(value)]

    def _item(self, item: Any, name: str, path: str, index: int) -> Any:
        where = f"{path}.{index}"
        if not isinstance(item, Mapping | list):
            raise _malformed(
                name,
                path,
                f"item {index} is a {_kind(item)}; the item paths read within an object or a list",
            )
        mapped: dict[str, Any] = dict(item) if isinstance(item, Mapping) else {}
        for target_key, dropped, sub in (
            ("text", PASSAGE_TEXT_KEYS, self.context_text),
            ("doc_id", (*PASSAGE_ID_KEYS, "metadata"), self.context_id),
            ("score", ("score",), self.context_score),
        ):
            if sub is None:
                continue
            for key in dropped:
                mapped.pop(key.split(".", 1)[0], None)
            value = _follow(item, sub, root=f"item {index} of `{path}`")
            if isinstance(value, _Missing):
                raise _malformed(name, f"{where}.{sub}", value.problem)
            if value is not None:
                mapped[target_key] = value
        return mapped


def refusal_contexts(
    data: Any, *, mapping: ResponseMapping | None, contexts_key: str | None
) -> Any:
    """A declared refusal's contexts from its JSON body: through the mapping when
    there is one, else ``contexts_key`` or the first present §2.3 contexts alias of
    an object body. ``None`` (not reported) when the body does not carry them."""
    if mapping is not None:
        return mapping.refusal_contexts(data)
    if not isinstance(data, Mapping):
        return None
    if contexts_key is not None:
        return data.get(contexts_key)
    key = next((k for k in CONTEXT_KEYS if data.get(k) is not None), None)
    return data.get(key) if key is not None else None


def _follow(data: Any, path: str, *, root: str = "the response") -> Any:
    """The value at ``path``, ``None`` for a JSON null on the way, or ``_Missing``
    saying where the path stopped."""
    value = data
    walked: list[str] = []
    for segment in path.split("."):
        here = f"`{'.'.join(walked)}` of {root}" if walked else root
        if value is None:
            return None
        if isinstance(value, Mapping):
            if segment not in value:
                return _Missing(f"{here} has no key `{segment}`{_keys(value)}")
            value = value[segment]
        elif isinstance(value, list):
            if not (segment.isascii() and segment.isdigit()):
                return _Missing(f"{here} is a list; `{segment}` is not an index")
            if int(segment) >= len(value):
                return _Missing(f"{here} has {len(value)} items; there is no item {segment}")
            value = value[int(segment)]
        else:
            return _Missing(f"{here} is a {_kind(value)}, so it has no `{segment}`")
        walked.append(segment)
    return value


def _malformed(name: str, path: str, problem: str) -> MalformedResponse:
    return MalformedResponse(f"response.{name} `{path}`: {problem}")


def _kind(value: Any) -> str:
    """A JSON value's kind, as a message names it."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int | float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, Mapping):
        return "object"
    if isinstance(value, Sequence):
        return "list"
    return type(value).__name__


def _keys(mapping: Mapping[Any, Any], limit: int = 10) -> str:
    """The first ``limit`` keys, each whole: a key is never cut here, since a cut
    secret could no longer be matched by the scrubbing the caller does before it
    cuts the whole message."""
    keys = [k for k in mapping if isinstance(k, str)]
    if not keys:
        return " (no keys)"
    shown = ", ".join(keys[:limit])
    more = f", and {len(keys) - limit} more" if len(keys) > limit else ""
    return f" (keys: {shown}{more})"
