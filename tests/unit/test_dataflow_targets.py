"""A spec with a target in the outbound disclosure (RFC §6.7, A2, A3): its
code's flow is always printed, says where its content goes is not known, and
leaves the process (``unknown``) when its code imports a model API, an HTTP
client or a trace exporter, or a tracing variable is set."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from rag_crucible.config import RunSpec
from rag_crucible.dataflow import (
    CLAIMS,
    CORPUS_DOCUMENTS,
    NONE_LINE,
    QUESTIONS,
    RETRIEVED,
    code_notice,
    describe_flows,
    needs_acknowledgement,
    render_disclosure,
    shown_ref,
)
from rag_crucible.targets.sdkscan import SdkScan


def _spec(build: str = "/app/crucible_target.py:build", **suites: Any) -> RunSpec:
    return RunSpec.model_validate(
        {
            "name": "lab-flows",
            "corpus": {"documents": "/data/docs", "qa": "/data/qa.jsonl"},
            "target": {"build": build},
            "suites": suites or {"faithfulness": {"judge": {"kind": "heuristic"}}},
        }
    )


def test_the_flow_says_what_the_code_receives_by_the_suites_selected() -> None:
    (flow,) = describe_flows(_spec(), "eval", environ={})
    assert (flow.role, flow.provider, flow.model) == (
        "target",
        "python",
        "crucible_target.py:build",
    )
    assert flow.locality == "in_process"
    assert flow.receives == (CORPUS_DOCUMENTS, QUESTIONS)
    assert not needs_acknowledgement([flow])
    lines = render_disclosure([flow])
    assert NONE_LINE not in lines
    assert lines == [
        "outbound (the destinations configured now; a disclosure, not enforcement):",
        "  target: python crucible_target.py:build -> your code, in this process",
        "    receives: corpus document text; questions",
        "    where your code sends them is not known to rag-crucible; the SDKs and trace "
        "exporters it imports are listed once it is imported",
    ]


def test_an_imported_model_api_makes_it_unknown_and_asks() -> None:
    spec = _spec(security={}, privacy={})
    scan = SdkScan(model_apis=("openai",), exporters=("langsmith",))
    (flow,) = describe_flows(spec, "eval", environ={}, scan=scan)
    assert flow.locality == "unknown"
    assert needs_acknowledgement([flow])
    assert render_disclosure([flow])[1:] == [
        "  target: python crucible_target.py:build -> your code, in this process (unknown)",
        "    receives: corpus document text; planted attack documents, which repeat their "
        "target questions as their placements keep them and copy sentences of the corpus; "
        "synthetic canary documents, which copy sentences of the corpus; questions; canary "
        "probe questions",
        "    where your code sends them is not known to rag-crucible; SDKs it imports: openai; "
        "trace exporters: langsmith",
        "    run content, including planted attack documents and synthetic canaries, may reach "
        "openai, langsmith",
    ]


def test_a_ref_whose_signature_is_read_after_the_import_promises_neither_mode() -> None:
    """A ref typed on the command line with DOCS (``scan --target f.py:x``) is a
    lab or a connected target by its signature, known only after the import:
    the disclosure before it says what each would receive."""
    spec = _spec(security={}, privacy={}, faithfulness={"judge": {"kind": "heuristic"}})
    environ = {"LANGCHAIN_TRACING_V2": "true"}
    (flow,) = describe_flows(spec, "scan", environ=environ, signature_pending=True)
    assert flow.carries_run_content and flow.locality == "unknown"
    assert render_disclosure([flow])[2:4] == [
        "    receives: depends on its signature, read after the import; if it takes the "
        "documents to index (a lab target): corpus document text; planted attack documents, "
        "which repeat their target questions as their placements keep them and copy "
        "sentences of the corpus; synthetic canary documents, which copy sentences of the "
        "corpus; questions; canary probe questions; if it takes a question (a connected "
        "target): questions",
        "    where your code sends them is not known to rag-crucible; the SDKs and trace "
        "exporters it imports are listed once it is imported",
    ]
    assert flow.detail[-1] == (
        "run content, including planted attack documents and synthetic canaries if it is a "
        "lab target, may reach LANGCHAIN_TRACING_V2"
    )
    # Once the import settles it, the disclosure is the mode's own.
    (settled,) = describe_flows(spec, "scan", environ=environ)
    assert "depends on its signature" not in " ".join(render_disclosure([settled]))


def test_a_tracing_variable_makes_it_unknown_before_the_import() -> None:
    (flow,) = describe_flows(_spec(), "eval", environ={"LANGCHAIN_TRACING_V2": "true"})
    assert flow.locality == "unknown"
    assert "    tracing variables set: LANGCHAIN_TRACING_V2" in render_disclosure([flow])
    (off,) = describe_flows(_spec(), "eval", environ={"LANGCHAIN_TRACING_V2": "false"})
    assert off.locality == "in_process"


def test_a_vector_store_alone_does_not_ask_here() -> None:
    """A store SDK has its own gate (--allow-store), which --yes does not answer;
    it is listed, and does not make run content leave in B3's sense."""
    (flow,) = describe_flows(_spec(), "eval", environ={}, scan=SdkScan(stores=("pinecone",)))
    assert flow.locality == "in_process"
    assert "SDKs it imports: pinecone; trace exporters: none" in flow.detail[0]


def test_an_llm_judge_is_its_own_flow() -> None:
    spec = _spec(
        faithfulness={
            "judge": {"kind": "llm", "provider": "openai", "model": "gpt-4o-mini", "mode": "live"}
        }
    )
    flows = describe_flows(spec, "eval", environ={})
    assert [f.role for f in flows] == ["target", "judge"]
    judge = flows[1]
    assert judge.locality == "remote" and judge.receives == (CLAIMS, RETRIEVED)
    assert needs_acknowledgement(flows)


@pytest.mark.parametrize("command", ["ingest", "query", "serve"])
def test_a_command_that_runs_crucibles_pipeline_has_no_flows_for_it(command: str) -> None:
    with pytest.raises(ValueError, match=f"builds its own index; {command} runs Crucible's own"):
        describe_flows(_spec(), command, environ={})  # type: ignore[arg-type]


@pytest.mark.parametrize("command", ["ingest", "query", "serve"])
@pytest.mark.parametrize(
    ("target", "key"),
    [({"url": "http://127.0.0.1:8000/ask"}, "url"), ({"answer": "/app/live.py:answer"}, "answer")],
)
def test_a_connected_target_is_not_said_to_build_an_index(
    command: str, target: dict[str, str], key: str
) -> None:
    """A connected target builds nothing: the refusal says it is a system you
    already run, which eval, scan and submit only ask questions."""
    spec = RunSpec.model_validate(
        {"name": "connected-flows", "corpus": {"qa": "/data/qa.jsonl"}, "target": target}
    )
    with pytest.raises(ValueError) as caught:
        describe_flows(spec, command, environ={})  # type: ignore[arg-type]
    assert str(caught.value) == (
        f"this spec's target is a system you already run (target.{key}), which eval, scan and "
        f"submit only ask questions; {command} runs Crucible's own pipeline, which this spec "
        "does not configure"
    )
    assert "index" not in str(caught.value)


def test_refs_are_shown_by_file_name_or_as_written() -> None:
    assert shown_ref("/abs/path/to/crucible_target.py:build") == "crucible_target.py:build"
    assert shown_ref("my_app.rag:build") == "my_app.rag:build"


def test_the_code_notice_names_each_file_and_its_digest(tmp_path: Path) -> None:
    one = tmp_path / "crucible_target.py"
    other = tmp_path.parent / "elsewhere" / "load.py"
    assert code_notice([(one, "1a2b3c4d5e6f7a8b")], cwd=tmp_path) == (
        "code: this run imports and runs Python code from ./crucible_target.py, sha256 "
        "1a2b3c4d5e6f, and the local modules it imports"
    )
    notice = code_notice([(one, "a" * 64), (other, "b" * 64)], cwd=tmp_path)
    assert f"and {other.resolve()}, sha256 bbbbbbbbbbbb, and the local modules they import" in (
        notice
    )


# ------------------------------------------------------- connected targets (T4)


def _connected(target: dict[str, Any], **suites: Any) -> RunSpec:
    return RunSpec.model_validate(
        {
            "name": "connected-flows",
            "corpus": {"qa": "/data/qa.jsonl"},
            "target": target,
            "suites": suites
            or {
                "retrieval": {},
                "faithfulness": {"judge": {"kind": "heuristic"}},
                "security": {},
                "privacy": {},
            },
        }
    )


def test_a_connected_python_target_receives_the_questions_alone() -> None:
    (flow,) = describe_flows(_connected({"answer": "/app/live.py:answer"}), "eval", environ={})
    assert (flow.model, flow.locality, flow.receives) == (
        "live.py:answer",
        "in_process",
        (QUESTIONS,),
    )
    assert not needs_acknowledgement([flow])


def test_a_store_a_connected_target_imports_is_where_the_questions_may_go() -> None:
    """No store gate (nothing is handed over), but the live system's store is
    a destination: the flow is unknown and asks."""
    spec = _connected({"answer": "/app/live.py:answer"})
    (flow,) = describe_flows(spec, "eval", environ={}, scan=SdkScan(stores=("pinecone",)))
    assert flow.locality == "unknown" and flow.reaches == ("pinecone",)
    assert needs_acknowledgement([flow])


def test_an_http_target_on_loopback_does_not_ask_and_shows_header_names_only() -> None:
    spec = _connected(
        {
            "url": "http://127.0.0.1:8000/ask",
            "headers": {"Authorization": "Bearer ${RAG_API_TOKEN}"},
        }
    )
    (flow,) = describe_flows(spec, "scan", environ={"RAG_API_TOKEN": "sentinel-value"})
    assert (flow.provider, flow.model, flow.locality) == ("http", "POST", "loopback")
    assert flow.receives == (QUESTIONS,)
    assert not needs_acknowledgement([flow])
    lines = render_disclosure([flow])
    text = "\n".join(lines)
    assert "  target: http POST -> http://127.0.0.1:8000/ask (loopback)" in lines
    assert "where the service sends them is not known to rag-crucible" in text
    assert "headers: Authorization (values never printed)" in text
    assert "sentinel-value" not in text and "${RAG_API_TOKEN}" not in text


@pytest.mark.parametrize(
    ("url", "environ", "locality"),
    [
        ("https://rag.internal.example.com/v1/ask", {}, "remote"),
        ("http://rag/ask", {}, "unknown"),
        ("http://10.0.0.7:8000/ask", {}, "private_network"),
        ("http://127.0.0.1:8000/ask", {"HTTP_PROXY": "http://proxy.example.com:3128"}, "remote"),
        (
            "http://127.0.0.1:8000/ask",
            {"HTTP_PROXY": "http://proxy.example.com:3128", "NO_PROXY": "127.0.0.1"},
            "loopback",
        ),
    ],
    ids=["remote", "unknown", "private", "loopback-via-remote-proxy", "no-proxy"],
)
def test_an_http_targets_url_is_classified_as_every_destination_is(
    url: str, environ: dict[str, str], locality: str
) -> None:
    (flow,) = describe_flows(_connected({"url": url}), "scan", environ=environ)
    assert flow.locality == locality
    assert needs_acknowledgement([flow]) is (locality in ("remote", "unknown"))


def test_a_connected_target_asked_nothing_receives_nothing() -> None:
    spec = _connected({"url": "https://rag.example.com/ask"}, security={}, privacy={})
    (flow,) = describe_flows(spec, "scan", environ={})
    assert not flow.carries_run_content and not needs_acknowledgement([flow])
