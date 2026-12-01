"""An HTTP target's request templates and reply paths (RFC §3.3, §6.6): structural
templating, ${NAME} substitution, the secret-named-key rule, and the response
mapping's paths, with a missing or extra field a per-item ``malformed``."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from pydantic import ValidationError

from rag_crucible.targets.coerce import read_response
from rag_crucible.targets.errors import MalformedResponse, TargetLoadError
from rag_crucible.targets.mapping import (
    CALL_ID,
    QUESTION,
    SECRET_KEY_PARTS,
    RequestTemplate,
    ResponseMapping,
    TemplateError,
    call_id,
    is_secret_key,
    refusal_contexts,
)
from rag_crucible.targets.types import Response

ENV = {"RAG_API_TOKEN": "tok-SENTINEL-123", "FUNCTION_KEY": "fk-SENTINEL-456", "TOP": "5"}
TRICKY = (
    'He said "stop", then }{ ] [ \\ / \' and ☃ é 日本 🎉\n{call_id} ${RAG_API_TOKEN} {question}'
)


def render(template: RequestTemplate, question: str = "q?") -> Any:
    return template.render(question=question, call_id=call_id("run-1", question), environ=ENV)


# ----------------------------------------------------------------- default request


def test_the_default_request_posts_the_question_under_question() -> None:
    template = RequestTemplate.for_target()
    assert (template.method, template.body, template.params) == (
        "POST",
        {"question": QUESTION},
        {},
    )
    assert template.default_key == "question"
    assert render(template, "what?").body == {"question": "what?"}


def test_input_key_renames_the_default_field_and_get_sends_it_as_a_parameter() -> None:
    assert RequestTemplate.for_target(input_key="query").body == {"query": QUESTION}
    get = RequestTemplate.for_target(method="get", params={"code": "${FUNCTION_KEY}"})
    assert (get.method, get.body, get.params) == (
        "GET",
        None,
        {"code": "${FUNCTION_KEY}", "question": QUESTION},
    )
    assert render(get, "why?").params == {"code": "fk-SENTINEL-456", "question": "why?"}


def test_input_key_with_a_template_that_already_places_the_question_is_refused() -> None:
    with pytest.raises(TemplateError, match="input_key names the field of the default request"):
        RequestTemplate.for_target(body={"q": QUESTION}, input_key="query")
    with pytest.raises(TemplateError, match="already has `question`"):
        RequestTemplate.for_target(method="GET", params={"question": "fixed"})


def test_a_post_whose_params_carry_the_question_sends_no_default_body() -> None:
    template = RequestTemplate.for_target(params={"q": QUESTION})
    assert (template.body, template.default_key) == (None, None)


# ---------------------------------------------------------------- structural templating


def test_quotes_braces_and_unicode_in_the_question_never_change_the_body_shape() -> None:
    template = RequestTemplate.for_target(
        body={
            "query": QUESTION,
            "session_id": CALL_ID,
            "top_k": 5,
            "nested": [{"prompt": f"Q: {QUESTION} (id {CALL_ID})"}, True, None, 0.5],
        }
    )
    sent = render(template, TRICKY)
    expected_id = call_id("run-1", TRICKY)
    assert sent.body == {
        "query": TRICKY,
        "session_id": expected_id,
        "top_k": 5,
        "nested": [{"prompt": f"Q: {TRICKY} (id {expected_id})"}, True, None, 0.5],
    }
    # As JSON, the question is one string value: parsing the wire form gives it back.
    wire = json.dumps(sent.body, ensure_ascii=False)
    assert json.loads(wire)["query"] == TRICKY


def test_a_question_that_holds_a_reference_or_placeholder_is_sent_as_written() -> None:
    # One pass: what the question brings in is never substituted again, so a question
    # cannot pull a secret into the request.
    sent = render(RequestTemplate.for_target(), TRICKY)
    assert sent.body["question"] == TRICKY
    assert "tok-SENTINEL-123" not in json.dumps(sent.body)
    assert sent.resolved == {}


def test_keys_are_never_substituted() -> None:
    template = RequestTemplate.for_target(body={"q": QUESTION, "{call_id}": "x"})
    assert render(template).body == {"q": "q?", "{call_id}": "x"}


def test_call_id_is_sixteen_hex_of_the_run_and_question() -> None:
    first = call_id("run-1", "q")
    assert re.fullmatch(r"[0-9a-f]{16}", first)
    assert first == call_id("run-1", "q")
    assert first != call_id("run-2", "q") != call_id("run-1", "q2")


# ------------------------------------------------------------------------ ${NAME}


def test_names_are_substituted_in_a_header_a_param_and_a_body_leaf() -> None:
    template = RequestTemplate.for_target(
        headers={"Authorization": "Bearer ${RAG_API_TOKEN}", "Accept": "application/json"},
        params={"code": "${FUNCTION_KEY}", "limit": 3},
        body={"query": QUESTION, "auth": {"api_key": "${RAG_API_TOKEN}", "mode": "fast"}},
    )
    assert template.env_names == ("FUNCTION_KEY", "RAG_API_TOKEN")
    sent = render(template)
    assert sent.headers == {
        "Authorization": "Bearer tok-SENTINEL-123",
        "Accept": "application/json",
    }
    assert sent.params == {"code": "fk-SENTINEL-456", "limit": 3}
    assert sent.body["auth"] == {"api_key": "tok-SENTINEL-123", "mode": "fast"}
    assert sent.resolved == {"FUNCTION_KEY": "fk-SENTINEL-456", "RAG_API_TOKEN": "tok-SENTINEL-123"}


def test_a_name_that_is_not_set_is_named_and_its_neighbours_values_are_not() -> None:
    template = RequestTemplate.for_target(
        headers={"Authorization": "Bearer ${MISSING_TOKEN}"},
        params={"code": "${FUNCTION_KEY}"},
    )
    assert template.missing_env(ENV) == ("MISSING_TOKEN",)
    with pytest.raises(TargetLoadError, match="reads MISSING_TOKEN from the environment") as raised:
        template.check_env(ENV)
    assert "SENTINEL" not in str(raised.value)
    with pytest.raises(TemplateError, match=r"headers.Authorization reads \$\{MISSING_TOKEN\}"):
        render(template)


@pytest.mark.parametrize(
    "value",
    [
        "line\r\nInjected: yes",
        "tök",
        "tok\t",  # h11 refuses a value that ends or starts with a tab or a space
        "\ttok",
        "tok ",
        " tok",
        "to\x0bk",  # and a vertical tab or a form feed anywhere
        "to\x0ck",
        "to\x00k",
        "to\x01k",  # which RFC 9110 refuses too, as it does every other control character
        "to\x1fk",
        "to\x7fk",
    ],
)
def test_a_resolved_header_value_that_is_not_a_header_value_is_refused_without_it(
    value: str,
) -> None:
    template = RequestTemplate.for_target(headers={"X-Api-Key": "${BAD}"})
    with pytest.raises(TemplateError, match="the value of BAD is not a valid header") as raised:
        template.render(question="q", call_id="c", environ={"BAD": value})
    assert "tok" not in str(raised.value)
    assert "no space or tab at either end" in str(raised.value)


@pytest.mark.parametrize(
    "value", ["café", "a\x0bb", "a\x01b", "a\x7fb", " a", "a ", "a\t", "Bearer ${TOKEN} "]
)
def test_a_literal_header_value_that_is_not_a_header_value_is_refused_when_validated(
    value: str,
) -> None:
    with pytest.raises(ValidationError) as raised:
        RequestTemplate.for_target(headers={"X-Name": value})
    assert "target.headers.X-Name: a header value is printable ASCII" in str(raised.value)
    assert "caf" not in str(raised.value)  # the value is never shown


def test_a_header_value_with_no_variable_is_named_as_such_when_rendered() -> None:
    # Validation refuses it; a template built without validation still says why.
    template = RequestTemplate.model_construct(
        method="POST", headers={"X-Name": "café"}, params={}, body={"q": QUESTION}
    )
    with pytest.raises(TemplateError) as raised:
        template.render(question="q", call_id="c", environ={})
    assert str(raised.value).startswith("target.headers.X-Name: a header value is printable ASCII")
    assert "the value of" not in str(raised.value)


def test_a_variable_that_leaves_a_space_at_the_end_of_a_header_is_named() -> None:
    template = RequestTemplate.for_target(headers={"Authorization": "Bearer ${TOKEN}"})
    with pytest.raises(TemplateError, match="the value of TOKEN is not a valid header"):
        template.render(question="q", call_id="c", environ={"TOKEN": ""})


def test_a_tab_or_spaces_between_words_of_a_header_value_are_sent() -> None:
    template = RequestTemplate.for_target(headers={"X-Thing": "a ${MID} b"})
    sent = template.render(question="q", call_id="c", environ={"MID": "x\ty  z"})
    assert sent.headers == {"X-Thing": "a x\ty  z b"}


@pytest.mark.parametrize("ref", ["${}", "${1ABC}", "${A-B}", "${OPEN", "x ${ y}"])
def test_a_malformed_reference_is_refused(ref: str) -> None:
    with pytest.raises(ValidationError, match=r"must open a reference such as"):
        RequestTemplate.for_target(body={"q": QUESTION, "x": ref})
    with pytest.raises(ValidationError, match=r"must open a reference"):
        RequestTemplate.for_target(headers={"X-Thing": ref})


def test_a_reference_in_a_key_or_a_placeholder_in_a_header_is_refused() -> None:
    with pytest.raises(ValidationError, match="a key holds"):
        RequestTemplate.for_target(body={"q": QUESTION, "${K}": "v"})
    with pytest.raises(ValidationError, match="parameter name holds a placeholder"):
        RequestTemplate.for_target(params={"${K}": "v"})
    with pytest.raises(
        ValidationError, match=re.escape("substituted in target.body and target.params only")
    ):
        RequestTemplate.for_target(headers={"X-Request-Id": CALL_ID})


# ------------------------------------------------------------- secret-named keys


@pytest.mark.parametrize(
    ("where", "kwargs"),
    [
        ("target.body.api_key", {"body": {"q": QUESTION, "api_key": "sk-literal"}}),
        ("target.body.auth.token", {"body": {"q": QUESTION, "auth": {"token": "abc"}}}),
        ("target.body.keys[1]", {"body": {"q": QUESTION, "keys": ["${A}", "literal"]}}),
        ("target.params.code", {"params": {"code": "abc123", "q": QUESTION}}),
        ("target.params.sig", {"params": {"sig": "abc", "q": QUESTION}}),
        ("target.headers.Authorization", {"headers": {"Authorization": "Bearer abc"}}),
        ("target.headers.X-Api-Key", {"headers": {"X-Api-Key": "abc"}}),
        ("target.headers.X-Client-Secret", {"headers": {"X-Client-Secret": "abc"}}),
    ],
)
def test_a_literal_under_a_secret_named_key_is_refused_without_echoing_it(
    where: str, kwargs: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError) as raised:
        RequestTemplate.for_target(**kwargs)
    message = str(raised.value)
    assert f"{where} holds a literal value; put the value in an environment variable" in message
    assert "write ${NAME}" in message
    for literal in ("sk-literal", "abc123", "Bearer abc"):
        assert literal not in message


def test_a_validation_error_never_shows_the_input_it_refused() -> None:
    literal = "sk-live-LITERAL-0123456789"
    for kwargs in (
        {"headers": {"X-Api-Key": literal}},
        {"body": {"api_key": literal, "q": QUESTION}},
        {"body": {"q": QUESTION, "z": [1, 2, 3], "api_key": literal}},
        {"params": {"token": literal, "q": QUESTION}},
    ):
        with pytest.raises(ValidationError) as raised:
            RequestTemplate.for_target(**kwargs)
        assert literal not in str(raised.value)
        assert "LITERAL" not in str(raised.value)
    with pytest.raises(ValidationError) as raised:
        RequestTemplate(method="POST", body={"q": QUESTION, "secret": literal})
    assert "LITERAL" not in str(raised.value)


@pytest.mark.parametrize("part", SECRET_KEY_PARTS)
def test_every_secret_name_part_is_matched_in_any_case(part: str) -> None:
    for name in (part, part.upper(), f"x_{part.title()}_y"):
        assert is_secret_key(name)
        with pytest.raises(ValidationError, match="holds a literal value"):
            RequestTemplate.for_target(body={"q": QUESTION, name: "literal"})


def test_a_reference_under_a_secret_named_key_is_accepted_with_text_around_it() -> None:
    template = RequestTemplate.for_target(
        headers={"Authorization": "Bearer ${RAG_API_TOKEN}"},
        params={"code": "${FUNCTION_KEY}"},
        body={"q": QUESTION, "api_key": "${RAG_API_TOKEN}", "secrets": ["${A}", "pre-${B}"]},
    )
    assert template.env_names == ("A", "B", "FUNCTION_KEY", "RAG_API_TOKEN")


def test_numbers_booleans_and_nulls_under_a_secret_named_key_are_not_credentials() -> None:
    template = RequestTemplate.for_target(
        body={"q": QUESTION, "max_tokens": 256, "use_auth": False, "keys": None},
        params={"q": QUESTION, "token_limit": 5},
    )
    assert render(template).body["max_tokens"] == 256


def test_a_string_under_a_nested_key_is_judged_by_the_nearer_key() -> None:
    template = RequestTemplate.for_target(
        body={"q": QUESTION, "auth": {"type": "bearer", "token": "${RAG_API_TOKEN}"}}
    )
    assert render(template).body["auth"] == {"type": "bearer", "token": "tok-SENTINEL-123"}


# --------------------------------------------------------------- template validity


def test_a_template_that_never_carries_the_question_is_refused() -> None:
    with pytest.raises(ValidationError, match="never carries the question"):
        RequestTemplate.for_target(body={"query": "always the same"})
    with pytest.raises(ValidationError, match="never carries the question"):
        RequestTemplate(method="POST")


def test_a_get_with_a_body_is_refused() -> None:
    with pytest.raises(ValidationError, match="a GET request sends no body"):
        RequestTemplate.for_target(method="GET", body={"q": QUESTION})


@pytest.mark.parametrize(
    "body",
    [
        {"q": QUESTION, "x": float("nan")},
        {"q": QUESTION, "x": float("inf")},
        {"q": QUESTION, "x": {1, 2}},
    ],
)
def test_a_body_that_is_not_json_is_refused(body: Any) -> None:
    with pytest.raises(ValidationError, match="JSON cannot carry"):
        RequestTemplate.for_target(body=body)


def test_header_names_and_values_are_checked() -> None:
    with pytest.raises(ValidationError, match="not a valid header name"):
        RequestTemplate.for_target(headers={"Bad Name": "x"})
    with pytest.raises(ValidationError, match="no line break"):
        RequestTemplate.for_target(headers={"X-Thing": "a\r\nInjected: b"})
    with pytest.raises(ValidationError):
        RequestTemplate.for_target(params={"q": QUESTION, "nested": {"a": 1}})  # type: ignore[dict-item]


def test_the_rendered_request_repr_names_fields_never_values() -> None:
    template = RequestTemplate.for_target(
        headers={"Authorization": "Bearer ${RAG_API_TOKEN}"},
        params={"code": "${FUNCTION_KEY}"},
    )
    shown = repr(render(template))
    assert "Authorization" in shown and "code" in shown and "RAG_API_TOKEN" in shown
    assert "SENTINEL" not in shown


# ------------------------------------------------------------------- reply mapping

BODY: dict[str, Any] = {
    "result": {
        "answer": "Paris.",
        "sources": [
            {"snippet_full": "Paris is the capital.", "metadata": {"path": "kb/geo.md"}, "s": 0.9},
            {"snippet_full": "France is in Europe.", "metadata": {"path": "kb/eu.md"}, "s": 0.4},
        ],
        "refused": False,
        "extra": {"ignored": True},
    },
    "trace_id": "ignored too",
}


def mapping(**paths: str | None) -> ResponseMapping:
    return ResponseMapping(**{"answer": "result.answer", **paths})


def test_paths_read_answer_contexts_text_ids_scores_and_abstained() -> None:
    reply = mapping(
        contexts="result.sources",
        context_text="snippet_full",
        context_id="metadata.path",
        context_score="s",
        abstained="result.refused",
    ).apply(BODY)
    assert isinstance(reply, Response)
    reading = read_response(reply, method="POST /ask(question)")
    assert (reading.answer, reading.abstained) == ("Paris.", False)
    assert reading.contexts is not None
    assert [(p.text, p.raw_id, p.score) for p in reading.contexts] == [
        ("Paris is the capital.", "kb/geo.md", 0.9),
        ("France is in Europe.", "kb/eu.md", 0.4),
    ]
    assert reading.retrieved is None


def test_integer_segments_index_lists() -> None:
    body = {"choices": [{"message": {"content": "first"}}, {"message": {"content": "second"}}]}
    reply = ResponseMapping(answer="choices.1.message.content").apply(body)
    assert reply.answer == "second"
    pair = ResponseMapping(answer="a", contexts="hits", context_text="0", context_id="1").apply(
        {"a": "x", "hits": [["text one", "doc-1.md"]]}
    )
    assert read_response(pair, method="m").contexts is not None
    assert [(p.text, p.raw_id) for p in read_response(pair, method="m").contexts or ()] == [
        ("text one", "doc-1.md")
    ]


def test_without_item_paths_each_passage_is_read_by_the_passage_table() -> None:
    body = {"answer": "a", "hits": [{"page_content": "t", "metadata": {"source": "x.md"}}, "plain"]}
    reading = read_response(
        ResponseMapping(answer="answer", contexts="hits").apply(body), method="m"
    )
    assert [(p.text, p.raw_id, p.shape) for p in reading.contexts or ()] == [
        ("t", "x.md", "mapping"),
        ("plain", None, "str"),
    ]


def test_an_item_path_left_unset_falls_back_to_the_passage_table_for_that_field() -> None:
    body = {
        "a": "x",
        "hits": [{"full": "long text", "text": "short", "doc_id": "d.md", "score": 2}],
    }
    reply = ResponseMapping(answer="a", contexts="hits", context_text="full").apply(body)
    [passage] = read_response(reply, method="m").contexts or ()
    assert (passage.text, passage.raw_id, passage.score) == ("long text", "d.md", 2.0)


def test_retrieved_uses_the_same_item_paths() -> None:
    body = {"a": "x", "deep": [{"snippet_full": "t", "metadata": {"path": "p.md"}}]}
    reply = ResponseMapping(
        answer="a", retrieved="deep", context_text="snippet_full", context_id="metadata.path"
    ).apply(body)
    reading = read_response(reply, method="m")
    assert reading.contexts is None
    assert [(p.text, p.raw_id) for p in reading.retrieved or ()] == [("t", "p.md")]


def test_extra_keys_in_the_reply_are_ignored() -> None:
    reply = mapping(contexts="result.sources").apply(BODY)
    assert reply.answer == "Paris."


@pytest.mark.parametrize(
    ("paths", "body", "says"),
    [
        (
            {},
            {"result": {"text": "x"}},
            "response.answer `result.answer`: `result` of the "
            "response has no key `answer` (keys: text)",
        ),
        ({}, {"data": 1}, "response.answer `result.answer`: the response has no key `result`"),
        (
            {"contexts": "result.passages"},
            BODY,
            "response.contexts `result.passages`: `result` of the response has no key `passages`",
        ),
        (
            {"contexts": "result.sources", "context_text": "body"},
            BODY,
            "response.contexts `result.sources.0.body`: item 0 of `result.sources` "
            "has no key `body`",
        ),
        ({"abstained": "result.blocked"}, BODY, "response.abstained `result.blocked`"),
        (
            {"contexts": "result.sources.5"},
            BODY,
            "`result.sources` of the response has 2 items; there is no item 5",
        ),
        ({"contexts": "result.sources.first"}, BODY, "is a list; `first` is not an index"),
    ],
)
def test_a_missing_field_is_malformed_naming_the_path_and_what_was_there(
    paths: dict[str, str], body: Any, says: str
) -> None:
    with pytest.raises(MalformedResponse) as raised:
        mapping(**paths).apply(body)
    assert says in str(raised.value)


@pytest.mark.parametrize(
    ("paths", "says"),
    [
        (
            {"answer": "result.answer.text"},
            "`result.answer` of the response is a string, so it has no `text`",
        ),
        ({"contexts": "result.refused.items"}, "`result.refused` of the response is a boolean"),
        (
            {"contexts": "result.sources", "context_id": "metadata.path.full"},
            "`metadata.path` of item 0 of `result.sources` is a string, so it has no `full`",
        ),
    ],
)
def test_an_extra_segment_past_a_value_is_malformed(paths: dict[str, str], says: str) -> None:
    with pytest.raises(MalformedResponse) as raised:
        mapping(**paths).apply(BODY)
    assert says in str(raised.value)


def test_a_key_is_named_whole_so_the_caller_can_scrub_it_before_cutting() -> None:
    long_key = "k" * 60 + "-tail-of-a-long-key"
    with pytest.raises(MalformedResponse) as raised:
        mapping().apply({"result": {long_key: 1}})
    assert f"(keys: {long_key})" in str(raised.value)


def test_null_reads_as_not_reported_but_the_answer_must_be_there() -> None:
    body = {"result": {"answer": "a", "sources": None, "refused": None}}
    reply = mapping(contexts="result.sources", abstained="result.refused").apply(body)
    assert (reply.contexts, reply.abstained) == (None, None)
    nested_null = mapping(contexts="result.sources.0.text").apply(
        {"result": {"answer": "a", "sources": None}}
    )
    assert nested_null.contexts is None
    with pytest.raises(
        MalformedResponse, match=re.escape("response.answer `result.answer`: it is null")
    ):
        mapping().apply({"result": {"answer": None}})
    with pytest.raises(
        MalformedResponse, match=re.escape("response.answer `result.answer`: it is null")
    ):
        mapping().apply({"result": None})


def test_values_of_the_wrong_kind_are_malformed() -> None:
    with pytest.raises(MalformedResponse, match="it is a number, not a string"):
        mapping().apply({"result": {"answer": 42}})
    with pytest.raises(MalformedResponse, match="it is a string, not a boolean"):
        mapping(abstained="result.r").apply({"result": {"answer": "a", "r": "no"}})
    with pytest.raises(MalformedResponse, match="it is a object, not a list of passages"):
        mapping(contexts="result.s", context_text="t").apply({"result": {"answer": "a", "s": {}}})
    with pytest.raises(MalformedResponse, match="item 1 is a string; the item paths read"):
        mapping(contexts="result.s", context_text="t").apply(
            {"result": {"answer": "a", "s": [{"t": "x"}, "y"]}}
        )


def test_an_answer_object_is_read_by_the_answer_rule() -> None:
    reply = ResponseMapping(answer="message").apply({"message": {"role": "ai", "content": "hi"}})
    assert read_response(reply, method="m").answer == "hi"


def test_a_typo_in_the_mapping_itself_is_refused_when_it_is_validated() -> None:
    with pytest.raises(ValidationError, match="context_txt"):
        ResponseMapping(answer="a", contexts="c", context_txt="t")  # type: ignore[call-arg]


@pytest.mark.parametrize("path", ["", "a..b", ".a", "a."])
def test_a_path_that_is_not_dotted_segments_is_refused(path: str) -> None:
    with pytest.raises(ValidationError, match="is not a dotted path"):
        ResponseMapping(answer=path)


def test_item_paths_need_contexts_or_retrieved() -> None:
    with pytest.raises(ValidationError, match="context_text reads within each passage"):
        ResponseMapping(answer="a", context_text="t")


def test_context_source_is_a_regex_with_one_group() -> None:
    ok = ResponseMapping(answer="a", contexts="c", context_source=r"^kb/(.+?)(?:#.*)?$")
    assert ok.context_source is not None
    with pytest.raises(ValidationError, match="exactly one group"):
        ResponseMapping(answer="a", contexts="c", context_source=r"^kb/(.+?)(#.*)?$")
    with pytest.raises(ValidationError, match="not a regular expression"):
        ResponseMapping(answer="a", contexts="c", context_source="(")


def test_notes_say_where_each_field_is_read() -> None:
    notes = mapping(contexts="result.sources", context_id="metadata.path").notes()
    assert notes == {
        "answer": "path `result.answer`",
        "contexts": "path `result.sources`",
        "retrieved": "not mapped",
        "abstained": "not mapped",
        "passages.id": "path `metadata.path` in each item",
    }


# ------------------------------------------------------------------ refusal bodies


def test_a_refusal_body_gives_contexts_when_it_carries_them_and_none_when_not() -> None:
    with_paths = mapping(contexts="result.sources")
    assert (
        refusal_contexts(BODY, mapping=with_paths, contexts_key=None) == BODY["result"]["sources"]
    )
    assert refusal_contexts({"detail": "blocked"}, mapping=with_paths, contexts_key=None) is None
    assert refusal_contexts(None, mapping=with_paths, contexts_key=None) is None
    default = {"detail": "blocked", "context": ["a"], "sources": ["b"]}
    assert refusal_contexts(default, mapping=None, contexts_key=None) == ["a"]
    assert refusal_contexts(default, mapping=None, contexts_key="sources") == ["b"]
    assert refusal_contexts("blocked", mapping=None, contexts_key=None) is None
    assert refusal_contexts({"detail": "x"}, mapping=mapping(), contexts_key=None) is None
