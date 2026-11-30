"""The dispatch and reading tables (RFC §2.3), every row, with framework-shaped stubs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, ClassVar

import pytest
from pydantic import BaseModel

from rag_crucible.targets import Context, Response
from rag_crucible.targets.coerce import (
    ASGI_HINT,
    HAYSTACK_HINT,
    INDEX_HINT,
    RETRIEVER_HINT,
    VARIANT_CONTEXT,
    VARIANT_RETRIEVED,
    Reading,
    ReadPassage,
    dispatch,
    merge_read_from,
    passage_chars,
    read_contexts,
    read_response,
)
from rag_crucible.targets.errors import MalformedResponse, TargetBuildError
from tests.fixtures.targets.stubs import (
    GRAPH_STATE_SCHEMA,
    RETRIEVAL_CHAIN_SCHEMA,
    AIMessage,
    AnswerModel,
    ASGIApp,
    AskObject,
    ChatMessage,
    Graph,
    HaystackDocument,
    HaystackPipeline,
    LCDocument,
    LIResponse,
    LIResponseObject,
    NodeWithScore,
    QueryEngine,
    ResultDataclass,
    ResultModelWithExtra,
    Runnable,
    RunnableWithInputSchema,
    TextNode,
    Unprintable,
    UnrelatedDataclass,
    VectorStore,
    VectorStoreIndex,
    asgi_app,
)

HEX_A = "0123456789abcdef"
HEX_B = "fedcba9876543210"
KNOWN = {HEX_A, HEX_B}


def resolves(value: str) -> bool:
    return value in KNOWN


def read(raw: Any, **kwargs: Any) -> Reading:
    kwargs.setdefault("method", "answer(question)")
    kwargs.setdefault("resolve_id", resolves)
    return read_response(raw, **kwargs)


def malformed(raw: Any, **kwargs: Any) -> str:
    with pytest.raises(MalformedResponse) as caught:
        read(raw, **kwargs)
    message = str(caught.value)
    assert message.startswith("malformed response from answer(question): "), message
    return message


# ------------------------------------------------------------------------------ dispatch


@pytest.mark.parametrize("app", [asgi_app, ASGIApp()], ids=["function", "class"])
def test_an_asgi_app_raises_its_own_build_error(app: Any) -> None:
    with pytest.raises(TargetBuildError) as caught:
        dispatch(app)
    assert str(caught.value) == ASGI_HINT
    assert "docs/targets.md#asgi" in ASGI_HINT


def test_a_runnable_is_invoked_with_the_sync_method_at_concurrency_one() -> None:
    runnable = Runnable(lambda q: "a")
    answerer = dispatch(runnable)
    assert (answerer.method, answerer.is_async, answerer.call_note) == (
        "invoke",
        False,
        "invoke(question)",
    )
    assert answerer.call("q?") == "a"
    assert runnable.calls == [("invoke", "q?")]


def test_a_runnable_is_invoked_with_the_async_method_above_one_or_without_a_sync_one() -> None:
    assert dispatch(Runnable(lambda q: "a"), concurrency=4).method == "ainvoke"
    only_async = dispatch(Runnable(lambda q: "a", has_sync=False))
    assert (only_async.method, only_async.is_async) == ("ainvoke", True)
    only_sync = dispatch(Runnable(lambda q: "a", has_async=False), concurrency=4)
    assert (only_sync.method, only_sync.is_async) == ("invoke", False)


def test_input_key_makes_the_runnable_take_a_dict() -> None:
    answerer = dispatch(Graph(lambda s: s, schema=GRAPH_STATE_SCHEMA), input_key="question")
    assert answerer.argument("q?") == {"question": "q?"}
    assert answerer.call_note == "invoke({'question': question})"
    assert answerer.input_key_from == "input_key"


def test_a_schema_with_one_required_string_property_names_the_key() -> None:
    answerer = dispatch(Runnable(lambda v: v, schema=RETRIEVAL_CHAIN_SCHEMA))
    assert (answerer.input_key, answerer.input_key_from) == ("input", "input schema")
    assert answerer.argument("q?") == {"input": "q?"}
    older = dispatch(RunnableWithInputSchema(lambda v: v, RETRIEVAL_CHAIN_SCHEMA))
    assert older.input_key == "input"


@pytest.mark.parametrize(
    "schema",
    [
        GRAPH_STATE_SCHEMA,  # three required keys
        {"type": "string"},
        {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
        {"type": "object", "properties": {"q": {"type": "string"}}},  # nothing required
    ],
)
def test_any_other_schema_names_no_key_and_the_question_is_passed_as_a_string(
    schema: dict[str, Any],
) -> None:
    answerer = dispatch(Runnable(lambda v: v, schema=schema))
    assert answerer.input_key is None
    assert answerer.argument("q?") == "q?"


def test_the_schema_properties_are_kept_for_the_hint() -> None:
    answerer = dispatch(Graph(lambda s: s, schema=GRAPH_STATE_SCHEMA))
    assert answerer.schema_properties == ("question", "context", "answer")


def test_a_schema_getter_that_raises_is_no_schema() -> None:
    class Broken(Runnable):
        def get_input_jsonschema(self) -> dict[str, Any]:
            raise RuntimeError("no schema")

    assert dispatch(Broken(lambda v: v)).input_key is None


def test_a_query_engine_is_queried() -> None:
    engine = QueryEngine(lambda q: "a")
    answerer = dispatch(engine)
    assert (answerer.method, answerer.call_note) == ("query", "query(question)")
    assert dispatch(engine, concurrency=2).method == "aquery"
    assert dispatch(QueryEngine(lambda q: "a", has_async=False), concurrency=2).method == "query"


def test_a_haystack_pipeline_and_an_index_raise_their_own_build_errors() -> None:
    with pytest.raises(TargetBuildError) as caught:
        dispatch(HaystackPipeline())
    assert str(caught.value) == HAYSTACK_HINT
    for index in (VectorStoreIndex(), VectorStore()):
        with pytest.raises(TargetBuildError) as caught:
            dispatch(index)
        assert str(caught.value) == INDEX_HINT


def test_any_other_callable_is_called_with_the_question() -> None:
    def answer(question: str) -> str:
        return question.upper()

    async def answer_async(question: str) -> str:
        return question

    class AsyncCallable:
        async def __call__(self, question: str) -> str:
            return question

    plain = dispatch(answer)
    assert (plain.method, plain.is_async, plain.call_note) == ("call", False, "answer(question)")
    assert plain.call("q") == "Q"
    assert dispatch(answer_async).is_async
    assert dispatch(AsyncCallable()).is_async
    bound = dispatch(AskObject().ask)
    assert (bound.method, bound.call_note) == ("call", "AskObject.ask(question)")


def test_an_object_with_an_answering_method_is_told_to_return_the_bound_method() -> None:
    with pytest.raises(TargetBuildError) as caught:
        dispatch(AskObject())
    message = str(caught.value)
    assert "tests.fixtures.targets.stubs.AskObject" in message
    assert message.endswith("return `obj.ask` (a bound method)")


def test_anything_else_names_its_type() -> None:
    with pytest.raises(TargetBuildError, match=r"build\(\) returned NoneType"):
        dispatch(None)
    with pytest.raises(TargetBuildError, match="Unprintable"):
        dispatch(Unprintable())  # named by its type, never printed


def test_input_key_is_refused_for_anything_but_a_runnable() -> None:
    with pytest.raises(TargetBuildError, match="drop input_key"):
        dispatch(lambda q: q, input_key="question")
    with pytest.raises(TargetBuildError, match="query engine"):
        dispatch(QueryEngine(lambda q: q), input_key="question")


def test_concurrency_below_one_is_refused() -> None:
    with pytest.raises(ValueError):
        dispatch(lambda q: q, concurrency=0)


# -------------------------------------------------------------------- responses, by row


def test_a_str_is_the_answer_and_nothing_else_is_reported() -> None:
    reading = read("the answer")
    assert (reading.answer, reading.contexts, reading.retrieved, reading.abstained) == (
        "the answer",
        None,
        None,
        None,
    )
    assert reading.read_from == {
        "method": "answer(question)",
        "answer": "str",
        "response": "str",
        "contexts": "not reported",
        "retrieved": "not reported",
        "abstained": "not reported",
    }


def test_a_str_subclass_is_read_without_calling_its_str() -> None:
    class Fancy(str):
        def __str__(self) -> str:
            raise AssertionError("str() called")

    reading = read(Fancy("plain"))
    assert reading.answer == "plain"
    assert type(reading.answer) is str


def test_a_response_object_gives_every_field() -> None:
    reading = read(
        Response(
            answer="a",
            contexts=[Context(text="t1", doc_id=HEX_A, score=0.9), "t2"],
            retrieved=[{"text": "r1", "doc_id": HEX_B, "score": 0.5}],
            abstained=False,
        )
    )
    assert reading.answer == "a"
    assert reading.contexts == (
        ReadPassage(text="t1", ids=(HEX_A,), doc_id=HEX_A, score=0.9, shape="Context"),
        ReadPassage(text="t2", shape="str"),
    )
    assert reading.retrieved == (
        ReadPassage(text="r1", ids=(HEX_B,), doc_id=HEX_B, score=0.5, shape="mapping"),
    )
    assert reading.abstained is False
    assert reading.read_from["answer"] == "Response.answer"
    assert reading.read_from["contexts"] == "Response.contexts"
    assert reading.read_from["abstained"] == "Response.abstained"


def test_a_pydantic_model_is_read_one_level_as_a_mapping() -> None:
    reading = read(AnswerModel(answer="a", contexts=["p1", "p2"]))
    assert reading.answer == "a"
    assert [p.text for p in reading.contexts or ()] == ["p1", "p2"]
    assert reading.read_from["answer"] == "pydantic model field `answer`"
    assert reading.read_from["contexts"] == "pydantic model field `contexts`"


def test_a_pydantic_models_extra_fields_are_read_too() -> None:
    reading = read(ResultModelWithExtra(answer="from extra"))  # type: ignore[call-arg]
    assert reading.answer == "from extra"


def test_a_dataclass_is_read_one_level_as_a_mapping() -> None:
    docs = [LCDocument(page_content="text one", metadata={"doc_id": HEX_A})]
    reading = read(ResultDataclass(result="r", source_documents=docs))
    assert reading.answer == "r"
    assert reading.contexts == (
        ReadPassage(text="text one", ids=(HEX_A,), doc_id=HEX_A, shape="LangChain Document"),
    )
    assert reading.read_from["answer"] == "dataclass field `result`"
    assert reading.read_from["contexts"] == "dataclass field `source_documents`"


@pytest.mark.parametrize("key", ["answer", "result", "output", "response"])
def test_each_answer_alias_is_read(key: str) -> None:
    reading = read({key: "a"})
    assert reading.answer == "a"
    assert reading.read_from["answer"] == f"mapping key `{key}`"


def test_answer_aliases_are_tried_in_the_tables_order_not_the_mappings() -> None:
    assert read({"output": "o", "answer": "a"}).answer == "a"
    assert read({"answer": None, "result": "r"}).answer == "r"


@pytest.mark.parametrize("key", ["contexts", "context", "source_documents", "source_nodes"])
def test_each_contexts_alias_is_read(key: str) -> None:
    reading = read({"answer": "a", key: ["p"]})
    assert [p.text for p in reading.contexts or ()] == ["p"]
    assert reading.read_from["contexts"] == f"mapping key `{key}`"


def test_a_contexts_key_of_none_falls_through_to_the_next_alias() -> None:
    reading = read({"answer": "a", "contexts": None, "context": ["p1", "p2"]})
    assert [p.text for p in reading.contexts or ()] == ["p1", "p2"]


def test_an_empty_list_of_contexts_is_an_observation_not_a_missing_one() -> None:
    assert read({"answer": "a", "contexts": []}).contexts == ()
    assert read({"answer": "a"}).contexts is None


def test_retrieved_and_abstained_are_read_from_a_mapping() -> None:
    reading = read({"answer": "", "retrieved": ["r"], "abstained": True})
    assert [p.text for p in reading.retrieved or ()] == ["r"]
    assert reading.abstained is True


@pytest.mark.parametrize("key", ["sources", "documents"])
def test_sources_and_documents_alone_are_not_read_and_produce_the_hint(key: str) -> None:
    reading = read({"answer": "a", key: ["p"]})
    assert reading.contexts is None
    assert reading.hints == (
        f"found `{key}`; if these are every passage your generator saw, pass "
        f"`--contexts-key {key}` (or `target.contexts_key: {key}`)",
    )


def test_no_hint_when_a_contexts_alias_is_present() -> None:
    assert read({"answer": "a", "sources": ["s"], "context": ["c"]}).hints == ()


def test_contexts_key_reads_that_key_instead_of_the_aliases() -> None:
    reading = read({"answer": "a", "sources": ["s"], "context": ["c"]}, contexts_key="sources")
    assert [p.text for p in reading.contexts or ()] == ["s"]
    assert reading.read_from["contexts"] == "mapping key `sources` (contexts_key)"
    assert read({"answer": "a", "context": ["c"]}, contexts_key="sources").contexts is None
    assert read({"answer": "a", "sources": ["s"]}, contexts_key="sources").hints == ()


def test_an_answer_and_passages_tuple() -> None:
    reading = read(("a", [LCDocument(page_content="p", metadata={"source": "x.md"})]))
    assert reading.answer == "a"
    assert reading.contexts == (ReadPassage(text="p", ids=("x.md",), shape="LangChain Document"),)
    assert reading.read_from["answer"] == "(answer, passages) tuple[0]"


def test_a_llamaindex_response_dataclass_gives_its_nodes() -> None:
    nodes = [
        NodeWithScore(
            node=TextNode("node text", node_id="n-1", metadata={"doc_id": HEX_A}), score=0.75
        ),
        NodeWithScore(node=TextNode("other", node_id="n-2", ref_doc_id=HEX_B), score=None),
    ]
    reading = read(LIResponse(response="a", source_nodes=nodes))
    assert reading.answer == "a"
    assert reading.contexts == (
        ReadPassage(
            text="node text",
            ids=(HEX_A, "n-1"),
            doc_id=HEX_A,
            score=0.75,
            shape="LlamaIndex NodeWithScore",
        ),
        ReadPassage(
            text="other", ids=(HEX_B, "n-2"), doc_id=HEX_B, shape="LlamaIndex NodeWithScore"
        ),
    )


def test_an_object_with_response_and_source_nodes_is_the_llamaindex_row() -> None:
    reading = read(LIResponseObject("a", []))
    assert (reading.answer, reading.contexts) == ("a", ())
    assert reading.read_from["response"] == "LlamaIndex Response"
    message = malformed(LIResponseObject(None, []))
    assert "LlamaIndex Response" in message


def test_a_model_that_reports_contexts_under_no_answer_key_is_malformed_not_a_chat_message() -> (
    None
):
    # Read as a chat message, its contexts would be dropped as "not reported".
    class TextWithContexts(BaseModel):
        text: str
        contexts: list[str]

    @dataclass
    class ContentWithSources:
        content: str
        source_documents: list[str]

    @dataclass
    class ContentWithAbstained:
        content: str
        abstained: bool

    class ContentWithKey(BaseModel):
        content: str
        hits: list[str]

    # `sources` and `documents` are not read unless contexts_key names them, but a
    # model carrying one stays on the model row too, as the same dict does, so it is
    # never a chat message that drops them without the --contexts-key hint.
    @dataclass
    class ContentWithUnread:
        content: str
        sources: list[str]

    class TextWithDocuments(BaseModel):
        text: str
        documents: list[str]

    for raw, kind, keys in (
        (TextWithContexts(text="Paris", contexts=["p"]), "pydantic model", "text, contexts"),
        (ContentWithSources(content="Paris", source_documents=["p"]), "dataclass", None),
        (ContentWithAbstained(content="Paris", abstained=False), "dataclass", None),
        (ContentWithUnread(content="Paris", sources=["p"]), "dataclass", "content, sources"),
        (TextWithDocuments(text="Paris", documents=["p"]), "pydantic model", "text, documents"),
    ):
        message = malformed(raw)
        assert f": {kind}: no answer: none of `answer`" in message
        if keys is not None:
            assert message.endswith(f"(keys: {keys})")
    # As the same fields in a dict are.
    assert ": mapping: no answer" in malformed({"text": "Paris", "contexts": ["p"]})
    assert ": mapping: no answer" in malformed({"content": "Paris", "sources": ["p"]})

    # With an answer key, the model gets the dict's hint.
    @dataclass
    class AnswerWithUnread:
        answer: str
        sources: list[str]

    hints = read(AnswerWithUnread(answer="Paris", sources=["p"])).hints
    assert hints == read({"answer": "Paris", "sources": ["p"]}).hints
    assert len(hints) == 1 and "`--contexts-key sources`" in hints[0]
    message = malformed(ContentWithKey(content="Paris", hits=["p"]), contexts_key="hits")
    assert ": pydantic model: no answer" in message
    # Without contexts_key naming it, `hits` is a field the table does not read.
    assert read(ContentWithKey(content="Paris", hits=["p"])).answer == "Paris"


def test_a_model_with_content_and_no_field_the_mapping_row_reads_is_a_chat_message() -> None:
    @dataclass
    class Reply:
        content: str
        model: str

    reading = read(Reply(content="Paris", model="m"))
    assert (reading.answer, reading.contexts) == ("Paris", None)
    assert reading.read_from["response"] == "chat message"


def test_a_chat_message_is_read_by_the_answer_rule() -> None:
    reading = read(AIMessage(content="hello"))
    assert (reading.answer, reading.contexts) == ("hello", None)
    assert reading.read_from["answer"] == "chat message .content"
    haystack = read(ChatMessage(_role="assistant", _content=["from haystack"]))
    assert haystack.answer == "from haystack"
    assert haystack.read_from["answer"] == "chat message .text"


def test_a_list_of_content_blocks_is_joined_from_its_text_blocks() -> None:
    class Block:
        def __init__(self, type_: str, text: str | None = None) -> None:
            self.type = type_
            self.text = text

    content = [
        {"type": "text", "text": "one "},
        {"type": "tool_use", "id": "t1"},
        "two ",
        Block("text", "three"),
        Block("image"),
    ]
    reading = read(AIMessage(content=content))
    assert reading.answer == "one two three"
    assert reading.read_from["answer"] == "chat message .content (text blocks)"
    assert "holds no text block" in malformed(AIMessage(content=[{"type": "image"}]))
    assert "not a content block" in malformed(AIMessage(content=[5]))


def test_a_message_one_level_down_an_answer_key_is_read() -> None:
    assert read({"answer": AIMessage(content="x")}).answer == "x"
    assert read({"answer": {"content": "y"}}).answer == "y"
    assert read({"output": {"text": "z"}}).answer == "z"
    # Not two levels: a message inside a message is not an answer.
    message = malformed({"answer": {"content": {"content": "deep"}}})
    assert "content is a dict" in message


def test_a_returned_list_of_documents_is_malformed_with_the_retriever_hint() -> None:
    for passages in (
        [LCDocument(page_content="p")],
        (Context(text="a"), Context(text="b"), Context(text="c")),
        [HaystackDocument(content="c")],
    ):
        message = malformed(passages)
        assert message.endswith(RETRIEVER_HINT)


def test_anything_else_is_malformed_naming_the_type_and_a_mappings_keys() -> None:
    assert "int is not a response" in malformed(5)
    assert "(keys: text, sources)" in malformed({"text": "t", "sources": []})
    unrelated = malformed(UnrelatedDataclass(title="t", count=1))
    assert "UnrelatedDataclass" in unrelated
    assert "(keys: title, count)" in unrelated
    assert "LCDocument" in malformed(LCDocument(page_content="p"))
    assert "list is not a response" in malformed([])


# ----------------------------------------------------------- present but the wrong type


@pytest.mark.parametrize(
    ("raw", "fragment"),
    [
        ({"answer": 5}, "the answer (key `answer`) is a int"),
        ({"answer": ["a", "b"]}, "is a list"),
        ({"answer": "a", "contexts": 5}, "key `contexts` is a int, not a list of passages"),
        ({"answer": "a", "context": {"text": "t"}}, "is a dict, not a list of passages"),
        ({"answer": "a", "contexts": b"raw"}, "key `contexts` is bytes"),
        ({"answer": "a", "retrieved": 1.5}, "key `retrieved` is a float"),
        ({"answer": "a", "abstained": "yes"}, "key `abstained` is a str, not a bool"),
        ({"answer": "a", "abstained": 1}, "not a bool"),
        (Response(answer=5), "the answer (.answer) is a int"),  # type: ignore[arg-type]
        (Response(answer="a", abstained="no"), ".abstained is a str"),  # type: ignore[arg-type]
        ({"answer": {"content": 7}}, ".content is a int"),
        ({"answer": {"text": 7}}, ".text is a int"),
        (("a", [5]), "a contexts passage is a int"),
    ],
)
def test_a_field_present_with_the_wrong_type_is_malformed(raw: Any, fragment: str) -> None:
    assert fragment in malformed(raw)


def test_every_malformed_error_names_the_method_and_the_row() -> None:
    with pytest.raises(MalformedResponse) as caught:
        read_response({"answer": 5}, method="invoke({'input': question})")
    assert str(caught.value).startswith(
        "malformed response from invoke({'input': question}): mapping: "
    )


@pytest.mark.parametrize(
    "raw",
    [
        Unprintable(),
        {"answer": Unprintable()},
        {"answer": "a", "contexts": Unprintable()},
        {"answer": "a", "contexts": [Unprintable()]},
        {"answer": "a", "contexts": [{"text": Unprintable()}]},
        {"answer": "a", "contexts": [{"text": "t", "doc_id": Unprintable()}]},
        {"answer": "a", "contexts": [{"text": "t", "score": Unprintable()}]},
        {"answer": "a", "abstained": Unprintable()},
        Response(answer=Unprintable()),  # type: ignore[arg-type]
        (Unprintable(), []),
        AIMessage(content=[Unprintable()]),
    ],
)
def test_str_and_repr_are_never_called_on_a_returned_value(raw: Any) -> None:
    malformed(raw)  # Unprintable raises AssertionError if str() or repr() reaches it


def test_an_unprintable_value_under_a_key_the_table_does_not_read_is_ignored() -> None:
    assert read({"answer": "a", "debug": Unprintable()}).answer == "a"


def test_a_property_that_raises_while_reading_is_malformed() -> None:
    class Exploding:
        @property
        def response(self) -> str:
            raise RuntimeError("boom")

        source_nodes: ClassVar[list[Any]] = []

        def model_dump(self) -> dict[str, Any]:
            raise RuntimeError("dump failed")

    message = malformed(Exploding())
    assert "raised RuntimeError" in message


# ------------------------------------------------------------------------ the contexts rule


def test_a_str_under_context_is_one_joined_passage() -> None:
    reading = read({"answer": "a", "context": "passage one\n\npassage two"})
    assert reading.contexts == (
        ReadPassage(text="passage one\n\npassage two", joined=True, shape="joined str"),
    )
    assert reading.read_from["contexts"] == "mapping key `context` (one joined str)"


@pytest.mark.parametrize(
    "item",
    [
        "docs/api.md",
        "https://kb.example.com/docs/api.md",
        "C:\\kb\\api.md",
        "api.md",
        "notes.final",
        "s3://bucket/key",
    ],
)
def test_a_path_or_url_shaped_string_is_an_id_without_text(item: str) -> None:
    (passage,) = read({"answer": "a", "contexts": [item]}).contexts or ()
    assert passage == ReadPassage(text=None, ids=(item,), shape="id str")


def test_a_string_that_resolves_as_an_id_is_one() -> None:
    (passage,) = read({"answer": "a", "contexts": [HEX_A]}).contexts or ()
    assert passage == ReadPassage(text=None, ids=(HEX_A,), doc_id=HEX_A, shape="id str")
    # Without a resolver the same string is passage text: it is not shaped like a path.
    (text,) = read({"answer": "a", "contexts": [HEX_A]}, resolve_id=None).contexts or ()
    assert text == ReadPassage(text=HEX_A, shape="str")


@pytest.mark.parametrize(
    "item", ["see docs/api.md for details", "a sentence.", "1/2 of the users", "", "v.final1"]
)
def test_other_strings_are_passage_text(item: str) -> None:
    (passage,) = read({"answer": "a", "contexts": [item]}).contexts or ()
    assert passage == ReadPassage(text=item, shape="str")


# ---------------------------------------------------------------------- the passage table


def test_a_passage_and_score_tuple_takes_the_number_as_its_score() -> None:
    doc = LCDocument(page_content="p", metadata={"doc_id": HEX_A})
    (passage,) = read({"answer": "a", "contexts": [(doc, 0.42)]}).contexts or ()
    assert passage == ReadPassage(
        text="p", ids=(HEX_A,), doc_id=HEX_A, score=0.42, shape="(LangChain Document, score)"
    )
    (as_int,) = read({"answer": "a", "contexts": [("text", 3)]}).contexts or ()
    assert as_int.score == 3.0


def test_a_numpy_score_is_a_number_and_a_numpy_bool_is_not() -> None:
    import numpy as np  # LangChain's FAISS store returns numpy floats as scores

    reading = read(
        {"answer": "a", "contexts": [("t", np.float32(0.25)), {"text": "u", "score": np.int64(2)}]}
    )
    assert [p.score for p in reading.contexts or ()] == [0.25, 2.0]
    assert "is a numpy.bool" in malformed(
        {"answer": "a", "contexts": [{"text": "u", "score": np.bool_(True)}]}
    )


@pytest.mark.parametrize("key", ["text", "page_content", "content"])
def test_a_mappings_text_keys(key: str) -> None:
    (passage,) = read({"answer": "a", "contexts": [{key: "t"}]}).contexts or ()
    assert passage.text == "t"
    assert read({"answer": "a", "contexts": [{key: "t"}]}).read_from["contexts.text"] == f"`{key}`"


def test_snippet_is_not_a_text_key() -> None:
    assert "neither text nor an id" in malformed({"answer": "a", "contexts": [{"snippet": "s"}]})


@pytest.mark.parametrize(
    ("item", "label"),
    [
        ({"doc_id": HEX_A}, "`doc_id`"),
        ({"id": HEX_A}, "`id`"),
        ({"metadata": {"doc_id": HEX_A}}, "`metadata.doc_id`"),
        ({"metadata": {"source": HEX_A}}, "`metadata.source`"),
        ({"metadata": {"file_path": HEX_A}}, "`metadata.file_path`"),
        ({"source": HEX_A}, "`source`"),
        ({"url": HEX_A}, "`url`"),
    ],
)
def test_each_mapping_id_key_is_tried(item: dict[str, Any], label: str) -> None:
    reading = read({"answer": "a", "contexts": [{"text": "t", **item}]})
    (passage,) = reading.contexts or ()
    assert (passage.doc_id, passage.ids) == (HEX_A, (HEX_A,))
    assert reading.read_from["contexts.id"] == label


def test_of_the_ids_tried_the_first_that_resolves_is_used() -> None:
    item = {"text": "t", "id": "uuid-from-the-store", "metadata": {"doc_id": HEX_A}}
    (passage,) = read({"answer": "a", "contexts": [item]}).contexts or ()
    assert passage.ids == ("uuid-from-the-store", HEX_A)
    assert passage.doc_id == HEX_A
    assert passage.raw_id == HEX_A


def test_an_id_that_resolves_to_nothing_is_kept_and_is_not_an_error() -> None:
    reading = read({"answer": "a", "contexts": [{"text": "t", "id": "uuid-1"}]})
    (passage,) = reading.contexts or ()
    assert (passage.doc_id, passage.raw_id) == (None, "uuid-1")
    assert reading.read_from["contexts.id"] == "`id` (resolves to no document)"


def test_a_langchain_document() -> None:
    doc = LCDocument(
        id="store-uuid", page_content="p", metadata={"doc_id": HEX_A, "source": "a.md"}
    )
    (passage,) = read({"answer": "a", "contexts": [doc]}).contexts or ()
    assert passage == ReadPassage(
        text="p", ids=(HEX_A, "a.md", "store-uuid"), doc_id=HEX_A, shape="LangChain Document"
    )


def test_a_haystack_document() -> None:
    doc = HaystackDocument(id="h-1", content="c", meta={"file_path": "kb/a.md"}, score=1.5)
    (passage,) = read({"answer": "a", "contexts": [doc]}).contexts or ()
    assert passage == ReadPassage(
        text="c", ids=("kb/a.md", "h-1"), score=1.5, shape="Haystack Document"
    )


def test_a_context_object_with_neither_text_nor_id_is_malformed() -> None:
    assert "has neither text nor an id" in malformed({"answer": "a", "contexts": [Context()]})


@pytest.mark.parametrize(
    "item",
    [
        {"text": 5},
        {"text": "t", "doc_id": 7},
        {"text": "t", "metadata": "not a mapping"},
        {"text": "t", "score": "high"},
        {"text": "t", "score": True},
        {"text": "t", "score": math.nan},
        {"text": "t", "score": math.inf},
        Context(text="t", score="0.5"),  # type: ignore[arg-type]
        LCDocument(page_content="p", metadata={"doc_id": 3}),
        HaystackDocument(content="c", score=math.nan),
    ],
)
def test_a_passage_field_of_the_wrong_type_is_malformed(item: Any) -> None:
    malformed({"answer": "a", "contexts": [item]})


def test_passage_fields_are_recorded_in_read_from() -> None:
    reading = read(
        {
            "answer": "a",
            "contexts": [
                {"page_content": "p", "metadata": {"doc_id": HEX_A}, "score": 0.9},
                {"text": "q", "id": "x"},
            ],
        },
        method="invoke(question)",
    )
    assert reading.read_from == {
        "method": "invoke(question)",
        "answer": "mapping key `answer`",
        "contexts": "mapping key `contexts`",
        "contexts.text": "`page_content`; `text`",
        "contexts.id": "`metadata.doc_id`; `id` (resolves to no document)",
        "contexts.score": "`score`",
        "contexts.passages": "mapping",
        "response": "mapping",
        "retrieved": "not reported",
        "abstained": "not reported",
    }


def test_read_contexts_reads_a_refusals_contexts_by_the_same_rule() -> None:
    assert read_contexts(None, method="m", where="exc.contexts") is None
    passages = read_contexts(["p", {"doc_id": HEX_A}], method="m", where="x", resolve_id=resolves)
    assert passages == (
        ReadPassage(text="p", shape="str"),
        ReadPassage(text=None, ids=(HEX_A,), doc_id=HEX_A, shape="mapping"),
    )
    with pytest.raises(MalformedResponse, match="from m: refusal: x is a int"):
        read_contexts(5, method="m", where="x")


# ----------------------------------------------------------------- across many responses


def test_passage_lengths_are_p10_p50_p90_per_variant() -> None:
    readings = [
        read({"answer": "a", "contexts": ["x" * n for n in range(1, 11)]}),
        read({"answer": "a", "contexts": [{"doc_id": HEX_A}], "retrieved": ["yy", "yyyy"]}),
        read("no passages"),
    ]
    assert passage_chars(readings) == {VARIANT_CONTEXT: (1, 5, 9), VARIANT_RETRIEVED: (2, 2, 4)}


def test_a_variant_with_no_passage_text_is_absent_not_zero() -> None:
    assert passage_chars([read({"answer": "a", "contexts": [{"doc_id": HEX_A}]})]) == {}
    assert passage_chars([]) == {}


def test_read_from_merges_every_distinct_source_in_first_seen_order() -> None:
    merged = merge_read_from(
        [read({"answer": "a"}), read({"output": "b"}), read({"answer": "c", "context": ["x"]})]
    )
    assert merged["answer"] == ("mapping key `answer`", "mapping key `output`")
    assert merged["contexts"] == ("not reported", "mapping key `context`")
