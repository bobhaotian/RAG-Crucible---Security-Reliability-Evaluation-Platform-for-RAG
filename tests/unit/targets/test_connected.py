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
from rag_crucible.eval.capability import lab_only
from rag_crucible.targets.connected import (
    ANSWER_CHARS,
    HTTP_TIMEOUT_MARGIN_S,
    ConnectedTarget,
    http_runtime,
    python_answerer,
    python_runtime,
    repeats,
)
from rag_crucible.targets.errors import TargetCallFailed, TargetLoadError
from rag_crucible.targets.http import HttpAnswerer
from rag_crucible.targets.reasons import LAB_ATTACKS, r_lab
from rag_crucible.targets.scrub import ELLIPSIS, Scrubber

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
    assert reading.read_from["passages.id"] == "path `path` in each item of the reply"
    assert reading.read_from["passages.text"] == "path `body` in each item of the reply"
    # The keys the mapping wrote each item to are not where the reply held them.
    assert "contexts.id" not in reading.read_from
    assert "contexts.text" not in reading.read_from
    await target.aclose()


def test_the_runtime_clock_runs_past_the_clients_so_the_client_ends_a_slow_call() -> None:
    spec = _spec({"url": URL, "timeout_s": 7})
    assert HTTP_TIMEOUT_MARGIN_S > 0
    assert http_runtime(spec).timeout_s == 7 + 5.0


def test_a_connected_targets_security_suite_is_r_lab_under_every_arm_it_lists() -> None:
    spec = RunSpec.model_validate(
        {
            "name": "connected",
            "corpus": {"qa": str(SEEDED / "qa.jsonl")},
            "target": {"answer": "/abs/live.py:answer"},
            "suites": {"security": {"defenses": ["none", "prompt_isolation"]}},
        }
    )
    result = lab_only("security", spec)
    assert result.status == "skipped" and result.records == ()
    for arm in ("none", "prompt_isolation"):
        assert any(f"defense={arm}" in m.variant for m in result.metrics), arm
    assert {(m.state, m.reason) for m in result.metrics} == {("unsupported", r_lab(LAB_ATTACKS))}


async def test_closing_the_target_closes_its_http_client() -> None:
    target = await _http(lambda request: _json({"answer": "x"}))
    await target.ask("q?")
    client = target.answerer.target
    assert isinstance(client, HttpAnswerer)
    await target.aclose()
    with pytest.raises(RuntimeError, match="this HTTP target is closed"):
        await client.ask("q?")


async def test_what_is_scored_is_scrubbed_and_whole_and_an_http_answer_is_stored_cut() -> None:
    """RFC §6.5 cuts what is stored, not what is scored: a passage over 16 KiB
    and an answer over 64 KiB are read whole, each secret in them scrubbed, the
    first at its very start; only the answer a record stores is cut."""
    secret = "sentinel-answer-secret"
    long_answer = "a" * (ANSWER_CHARS + 10)
    long_text = "p" * (20 * 1024)
    payload = {
        "answer": f"{secret} {long_answer}",
        "contexts": [{"text": f"{secret} {long_text}", "doc_id": "x.md"}],
    }
    target = await _http(lambda request: _json(payload))
    target.runtime.scrubber.add("T4B_SECRET", secret)
    observed = await target.ask("q?")
    assert observed.answer == f"[redacted T4B_SECRET] {long_answer}"
    assert observed.contexts is not None
    assert observed.contexts[0].text == f"[redacted T4B_SECRET] {long_text}"
    stored = target.stored_answer(observed.answer)
    assert len(stored) == ANSWER_CHARS and stored.endswith(ELLIPSIS)
    assert stored.startswith("[redacted T4B_SECRET] ")
    assert target.stored_answer("short") == "short"
    target.count_cut(1)
    record = target.record(retrieval_ran=False, split_fact_questions=None)
    assert (
        "1 answer(s) longer than 65536 characters: a record keeps at most 65536 characters "
        "of one; each was scored whole"
    ) in record.notes
    assert secret not in json.dumps(record.model_dump(mode="json"))
    await target.aclose()


async def test_an_answers_claims_are_stored_cut_together_within_one_answers_bound() -> None:
    """Each claim is a sentence of the answer: an HTTP record stores them cut
    together at 64 KiB, in order, each to what the ones before it left, so a
    record holds at most twice the answer's bound; a Python record whole."""
    target = await _http(lambda request: _json({"answer": "x"}))
    sentence = " ".join(["word"] * 14000) + "."
    stored = target.stored_claims([sentence] * 6)
    assert sum(len(c) for c in stored) == ANSWER_CHARS
    assert stored == (sentence[: ANSWER_CHARS - 6] + ELLIPSIS, *[ELLIPSIS] * 5)
    halves = ["a" * 40_000, "b" * 40_000]
    assert target.stored_claims(halves) == (halves[0], "b" * (ANSWER_CHARS - 40_001) + ELLIPSIS)
    whole = ["a" * 100, "b" * (ANSWER_CHARS - 100)]
    assert target.stored_claims(whole) == tuple(whole)
    target.count_cut(4, 24)
    record = target.record(retrieval_ran=False, split_fact_questions=None)
    assert any(
        "4 answer(s) longer than 65536 characters, and 24 claim(s) read from them that run "
        "past 65536 characters together: a record keeps at most 65536 characters of one; "
        "each was scored whole" in n
        for n in record.notes
    )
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
    long = "x" * (ANSWER_CHARS + 1)
    assert target.stored_answer(long) == long  # RFC §6.5's cut is an HTTP target's
    assert target.stored_claims([long] * 2) == (long, long)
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


async def test_the_corpus_copy_is_normalised_once_for_the_run() -> None:
    """The retrieval suite reads the fact's holders once per question: the
    copy is loaded and normalised once, not on every read."""
    target = await _http(lambda request: _json({"answer": "x"}), documents=True)
    first = target.documents()
    assert first is not None and target.documents() is first
    fact = "The AT-300 has a battery life of 14 hours."
    holders = target.fact_holders(fact)
    assert holders and target.fact_holders(fact) is holders
    assert target.indexed() is not None and target.documents() is first
    await target.aclose()


async def test_answers_repeat_when_answer_and_passages_are_the_same() -> None:
    replies = iter([{"answer": "a", "contexts": ["x"]}, {"answer": "b", "contexts": ["x"]}])
    target = await _http(lambda request: _json(next(replies)))
    first = await target.ask("q?")
    second = await target.ask_again("q?")
    assert not repeats(first, second)
    assert repeats(first, first)
    await target.aclose()
