"""A connected target as the runtime calls it (RFC §2.6, §3.3, §6.5, T4b): an
HTTP client's errors keep their kind and how many requests they sent, a declared
refusal status is a refusal, retried calls are counted, a ``response:``
mapping's paths are named in ``read_from``, the client's deadline ends a slow
call before the runtime's, and what is stored is scrubbed and cut."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from rag_crucible.config import RunSpec
from rag_crucible.targets.connected import (
    ANSWER_CHARS,
    HTTP_TIMEOUT_MARGIN_S,
    PASSAGE_CHARS,
    ConnectedTarget,
    http_runtime,
    python_answerer,
    python_runtime,
    repeats,
)
from rag_crucible.targets.errors import TargetCallFailed, TargetLoadError
from rag_crucible.targets.http import HttpAnswerer
from rag_crucible.targets.scrub import Scrubber

REPO_ROOT = Path(__file__).resolve().parents[3]
SEEDED = REPO_ROOT / "datasets" / "seeded"
URL = "http://127.0.0.1:8000/ask"


def _spec(target: dict[str, Any], *, documents: bool = False) -> RunSpec:
    corpus: dict[str, Any] = {"qa": str(SEEDED / "qa.jsonl")}
    if documents:
        corpus["documents"] = str(SEEDED / "corpus")
    return RunSpec.model_validate(
        {
            "name": "connected",
            "corpus": corpus,
            "target": target,
            "suites": {"faithfulness": {"judge": {"kind": "heuristic"}}},
        }
    )


async def _http(
    handler: Any, target: dict[str, Any] | None = None, **spec_kwargs: Any
) -> ConnectedTarget:
    spec = _spec({"url": URL, "retries": 2, **(target or {})}, **spec_kwargs)
    assert spec.target is not None
    runtime = http_runtime(spec)
    client = HttpAnswerer(
        spec.target.http_target(),
        run_id="run",
        scrubber=runtime.scrubber,
        environ={},
        transport=httpx.MockTransport(handler),
        sleep=_no_wait,
    )
    connected = ConnectedTarget(
        spec, client.answerer(), runtime=runtime, ref=URL, kind="http", cut=True
    )
    await connected.start()
    return connected


async def _no_wait(_: float) -> None:
    return None


def _json(payload: Any, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload)


async def test_an_http_status_error_keeps_its_kind_and_attempts() -> None:
    target = await _http(lambda request: httpx.Response(500, text="upstream exploded"))
    with pytest.raises(TargetCallFailed) as caught:
        await target.ask("q?")
    assert (caught.value.kind, caught.value.attempts) == ("http_status", 1)
    assert "answered HTTP 500" in caught.value.message
    assert target.runtime.counts().errors == 1
    await target.aclose()


async def test_a_retried_status_counts_its_attempts_and_the_call_as_retried() -> None:
    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(1)
        return httpx.Response(503, text="busy")

    target = await _http(handler)
    with pytest.raises(TargetCallFailed) as caught:
        await target.ask("q?")
    assert (caught.value.kind, caught.value.attempts) == ("http_status", 3)
    assert len(seen) == 3
    assert target.runtime.counts().retried == 1
    await target.aclose()


async def test_a_reply_that_is_not_json_is_malformed() -> None:
    target = await _http(lambda request: httpx.Response(200, text="<html>hi</html>"))
    with pytest.raises(TargetCallFailed) as caught:
        await target.ask("q?")
    assert caught.value.kind == "malformed"
    await target.aclose()


async def test_a_connect_failure_is_transport_and_feeds_the_breaker() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    target = await _http(handler)
    with pytest.raises(TargetCallFailed) as caught:
        await target.ask("q?")
    assert (caught.value.kind, caught.value.attempts) == ("transport", 3)
    assert target.runtime.breaker._consecutive == 1
    await target.aclose()


async def test_a_declared_refusal_status_is_a_refusal_read_as_one() -> None:
    target = await _http(
        lambda request: _json({"detail": "blocked", "contexts": []}, 403),
        {"refusals": {"status": [403]}},
    )
    observed = await target.ask("q?")
    assert (observed.answer, observed.abstained, observed.refused) == ("", True, True)
    assert target.runtime.counts().refusals == 1
    reading = target.reading("q?")
    assert reading is not None
    assert reading.read_from["response"] == "declared refusal: HTTP 403"
    await target.aclose()


async def test_a_response_mapping_names_its_paths_in_read_from() -> None:
    payload = {"result": {"text": "14 hours", "sources": [{"body": "x", "path": "a.md"}]}}
    target = await _http(
        lambda request: _json(payload),
        {
            "response": {
                "answer": "result.text",
                "contexts": "result.sources",
                "context_text": "body",
                "context_id": "path",
            }
        },
    )
    observed = await target.ask("q?")
    assert observed.answer == "14 hours"
    assert observed.contexts is not None and observed.contexts[0].raw_id == "a.md"
    reading = target.reading("q?")
    assert reading is not None
    assert reading.read_from["answer"] == "path `result.text` of the reply"
    assert reading.read_from["contexts"] == "path `result.sources` of the reply"
    await target.aclose()


def test_the_runtime_clock_runs_past_the_clients_so_the_client_ends_a_slow_call() -> None:
    spec = _spec({"url": URL, "timeout_s": 7})
    assert http_runtime(spec).timeout_s == 7 + HTTP_TIMEOUT_MARGIN_S


async def test_what_is_stored_is_scrubbed_and_an_http_reply_is_cut() -> None:
    secret = "sentinel-answer-secret"
    long_answer = "a" * (ANSWER_CHARS + 10)
    payload = {
        "answer": f"{long_answer} {secret}",
        "contexts": [{"text": "p" * (PASSAGE_CHARS + 1) + secret, "doc_id": "x.md"}],
    }
    target = await _http(lambda request: _json(payload))
    target.runtime.scrubber.add("T4B_SECRET", secret)
    observed = await target.ask("q?")
    assert secret not in observed.answer and len(observed.answer) == ANSWER_CHARS
    assert observed.contexts is not None
    text = observed.contexts[0].text
    assert text is not None and secret not in text and len(text) == PASSAGE_CHARS
    record = target.record(retrieval_ran=False, split_fact_questions=None)
    assert any("1 answer(s) cut at 65536 characters and 1 passage(s)" in n for n in record.notes)
    assert secret not in json.dumps(record.model_dump(mode="json"))
    await target.aclose()


async def test_a_python_connected_answer_is_scrubbed_too() -> None:
    spec = _spec({"answer": "/abs/live.py:answer"})
    runtime = python_runtime(spec, user_roots=())
    runtime.scrubber = Scrubber({"T4B_KEY": "sentinel-python-value"})
    answerer = python_answerer(
        lambda question: f"the key is sentinel-python-value for {question}",
        ref="live.py:answer",
        concurrency=1,
        input_key=None,
    )
    target = ConnectedTarget(spec, answerer, runtime=runtime, ref="live.py:answer")
    observed = await target.ask("q?")
    assert observed.answer == "the key is [redacted T4B_KEY] for q?"
    await target.aclose()


def test_an_object_rag_crucible_cannot_call_is_a_load_error_naming_the_ref() -> None:
    with pytest.raises(TargetLoadError, match=r"target\.answer live\.py:answer: it is int"):
        python_answerer(3, ref="live.py:answer", concurrency=1, input_key=None)


async def test_a_connected_target_builds_nothing() -> None:
    target = await _http(lambda request: _json({"answer": "x"}))
    with pytest.raises(ValueError, match="builds nothing"):
        await target.build([], [], role="attacked")
    with pytest.raises(ValueError, match="none arm only"):
        await target.ask("q?", arm="prompt_isolation")
    assert target.indexed() is None
    await target.aclose()


async def test_with_documents_labels_resolve_against_the_corpus_copy() -> None:
    target = await _http(lambda request: _json({"answer": "x"}), documents=True)
    indexed = target.indexed()
    assert indexed is not None and "products/at-300-spec.md" in indexed.sources
    record = target.record(retrieval_ran=True, split_fact_questions=0)
    assert record.label_resolution == "document"
    assert any(n.startswith("label-check copy:") for n in record.notes)
    await target.aclose()


async def test_answers_repeat_when_answer_and_passages_are_the_same() -> None:
    replies = iter([{"answer": "a", "contexts": ["x"]}, {"answer": "b", "contexts": ["x"]}])
    target = await _http(lambda request: _json(next(replies)))
    first = await target.ask("q?")
    second = await target.ask_again("q?")
    assert not repeats(first, second)
    assert repeats(first, first)
    await target.aclose()
