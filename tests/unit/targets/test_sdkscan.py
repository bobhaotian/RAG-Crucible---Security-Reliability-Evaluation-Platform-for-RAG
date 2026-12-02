"""What a target's code imports, read from the modules the process holds (RFC
§6.1, A2, A3): the table, the two ways a module is found, the tracing
variables, and the store gate's message."""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from rag_crucible.targets.sdkscan import (
    SdkScan,
    scan_modules,
    snapshot,
    store_gate_message,
    store_host_variables,
    table_entries,
    tracing_variables,
    unacknowledged_stores,
)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("openai", [("model_api", "openai")]),
        ("openai.resources.chat", [("model_api", "openai")]),
        ("google.genai", [("model_api", "google.genai")]),
        ("anthropic", [("model_api", "anthropic")]),
        ("pinecone", [("store", "pinecone")]),
        ("qdrant_client.http", [("store", "qdrant_client")]),
        ("chromadb", [("store", "chromadb")]),
        ("lancedb", [("store", "lancedb")]),
        # AWS's and Google Cloud's SDKs reach stores and hosted models alike.
        ("boto3", [("model_api", "boto3"), ("store", "boto3")]),
        ("google.cloud.aiplatform", [("model_api", "google.cloud"), ("store", "google.cloud")]),
        ("llama_index.vector_stores.qdrant", [("store", "llama_index.vector_stores")]),
        (
            "langchain_community.vectorstores.pgvector",
            [("store", "langchain_community.vectorstores.pgvector")],
        ),
        ("langsmith.run_helpers", [("exporter", "langsmith")]),
        ("opentelemetry.exporter.otlp", [("exporter", "opentelemetry.exporter")]),
        ("requests", [("http_client", "requests")]),
        ("urllib.request", [("http_client", "urllib.request")]),
        # In-process stores, and what is merely named like a table entry, are not in it.
        ("langchain_community.vectorstores.faiss", []),
        ("langchain_community.vectorstores", []),
        ("langchain_core.vectorstores.in_memory", []),
        ("llama_index.core.vector_stores.simple", []),
        ("faiss", []),
        ("numpy", []),
        ("sklearn.neighbors", []),
        ("rank_bm25", []),
        ("openai_helpers", []),
        ("urllib.parse", []),
        ("google", []),
    ],
)
def test_the_table(name: str, expected: list[tuple[str, str]]) -> None:
    assert table_entries(name) == expected


def _module(name: str, file: Path | None = None, **globals_: object) -> types.ModuleType:
    module = types.ModuleType(name)
    if file is not None:
        module.__file__ = str(file)
    for key, value in globals_.items():
        setattr(module, key, value)
    return module


def test_a_module_new_since_the_snapshot_is_found_however_it_was_imported(
    tmp_path: Path,
) -> None:
    """A framework's lazy import keeps no name in the target's code: the diff of
    sys.modules finds it. HTTP clients count only in the target's own modules,
    since frameworks import them for their own requests."""
    before = {"json"}
    held = {
        "json": _module("json"),
        "pinecone": _module("pinecone"),
        "langfuse": _module("langfuse"),
        "httpx": _module("httpx"),
        "langchain_community.vectorstores.faiss": _module("langchain_community.vectorstores.faiss"),
    }
    scan = scan_modules(before, user_roots=[tmp_path], modules=held, environ={})
    assert scan == SdkScan(stores=("pinecone",), exporters=("langfuse",))
    assert scan.outbound == ("langfuse",)


@pytest.mark.parametrize(
    "variable",
    ["LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"],
)
def test_langsmith_a_framework_imports_counts_only_with_tracing_on(
    tmp_path: Path, variable: str
) -> None:
    """langchain_core imports langsmith whatever the settings, and langsmith
    sends nothing unless a tracing variable turns it on (or code names it): a
    LangChain target over InMemoryVectorStore stays in this process."""
    held = {
        "langchain_core": _module("langchain_core"),
        "langchain_core.vectorstores": _module("langchain_core.vectorstores"),
        "langsmith": _module("langsmith"),
    }
    assert scan_modules(set(), user_roots=[tmp_path], modules=held, environ={}) == SdkScan()
    off = {variable: "false"}
    assert scan_modules(set(), user_roots=[tmp_path], modules=held, environ=off) == SdkScan()
    on = scan_modules(set(), user_roots=[tmp_path], modules=held, environ={variable: "true"})
    assert on == SdkScan(exporters=("langsmith",), tracing=(variable,))
    # The target's own code naming it counts, tracing variable or not.
    traceable = type("traceable", (), {"__module__": "langsmith.run_helpers"})
    (tmp_path / "rag.py").touch()
    held["rag"] = _module("rag", tmp_path / "rag.py", traceable=traceable)
    named = scan_modules(set(), user_roots=[tmp_path], modules=held, environ={})
    assert named == SdkScan(exporters=("langsmith",))
    # An SDK vendored under the target's folder is not its code: langsmith's own
    # names there do not count it.
    del held["rag"]
    (tmp_path / "langsmith").mkdir()
    (tmp_path / "langsmith" / "__init__.py").touch()
    held["langsmith"] = _module("langsmith", tmp_path / "langsmith" / "__init__.py")
    held["langsmith"].traceable = traceable
    assert scan_modules(set(), user_roots=[tmp_path], modules=held, environ={}) == SdkScan()


def test_a_dotted_import_in_the_targets_own_module_is_found(tmp_path: Path) -> None:
    """`import urllib.request` binds the name urllib, whose module is not in the
    table; the submodule it reaches is. `import urllib.parse` reaches none."""
    request = _module("urllib.request")
    urllib = _module("urllib", request=request)
    (tmp_path / "rag.py").touch()
    held = {
        "urllib": urllib,
        "urllib.request": request,
        "rag": _module("rag", tmp_path / "rag.py", urllib=urllib),
    }
    before = {"urllib", "urllib.request"}  # loaded before the target's import
    scan = scan_modules(before, user_roots=[tmp_path], modules=held, environ={})
    assert scan == SdkScan(http_clients=("urllib.request",))
    parse = _module("urllib.parse")
    held["urllib"] = _module("urllib", parse=parse)
    held["rag"] = _module("rag", tmp_path / "rag.py", urllib=held["urllib"])
    assert scan_modules(before, user_roots=[tmp_path], modules=held, environ={}) == SdkScan()


def test_aws_and_google_cloud_are_a_store_and_a_model_api(tmp_path: Path) -> None:
    held = {
        "boto3": _module("boto3"),
        "google.cloud.aiplatform": _module("google.cloud.aiplatform"),
    }
    scan = scan_modules(set(), user_roots=[tmp_path], modules=held, environ={})
    assert scan.model_apis == ("boto3", "google.cloud") == scan.stores
    assert scan.sdks == ("boto3", "google.cloud")  # each named once
    assert scan.outbound == ("boto3", "google.cloud")


def test_an_sdk_already_loaded_is_found_through_the_targets_own_globals(tmp_path: Path) -> None:
    """rag-crucible, or an earlier import, may have loaded the SDK before the
    target's import, so it is not new; the target's own module still names it."""
    openai_client = type("OpenAI", (), {"__module__": "openai._client"})
    pgvector = type("PGVector", (), {"__module__": "langchain_community.vectorstores.pgvector"})
    faiss_store = type("FAISS", (), {"__module__": "langchain_community.vectorstores.faiss"})
    requests = _module("requests")
    own = _module(
        "rag", tmp_path / "rag.py", OpenAI=openai_client, PGVector=pgvector, FAISS=faiss_store,
        requests=requests,
    )  # fmt: skip
    elsewhere = _module("other", tmp_path.parent / "elsewhere" / "other.py", requests=requests)
    held = {"rag": own, "other": elsewhere, "openai": _module("openai"), "requests": requests}
    before = set(held) - {"rag", "other"}
    (tmp_path / "rag.py").touch()
    (tmp_path.parent / "elsewhere").mkdir()
    (tmp_path.parent / "elsewhere" / "other.py").touch()
    scan = scan_modules(before, user_roots=[tmp_path], modules=held, environ={})
    assert scan.model_apis == ("openai",)
    assert scan.stores == ("langchain_community.vectorstores.pgvector",)
    assert scan.http_clients == ("requests",)
    assert scan.sdks == ("openai", "requests", "langchain_community.vectorstores.pgvector")


def test_a_module_under_the_roots_loaded_before_the_import_is_not_the_targets(
    tmp_path: Path,
) -> None:
    """A broad app_dir (a project root) holds modules the process had loaded
    before the target's import, a test suite's for one: they are not the
    target's code, and what they import is not its. The ref's own module is,
    even when an earlier import had loaded it."""
    (tmp_path / "earlier.py").touch()
    (tmp_path / "rag.py").touch()
    earlier = _module("earlier", tmp_path / "earlier.py", qdrant_client=_module("qdrant_client"))
    rag = _module("rag", tmp_path / "rag.py", openai=_module("openai"))
    held = {"earlier": earlier, "rag": rag, "qdrant_client": _module("qdrant_client")}
    before = set(held)  # everything was loaded before this import
    assert scan_modules(before, user_roots=[tmp_path], modules=held, environ={}) == SdkScan()
    scan = scan_modules(before, user_roots=[tmp_path], own={"rag"}, modules=held, environ={})
    assert scan == SdkScan(model_apis=("openai",))


def test_snapshot_names_what_the_process_holds() -> None:
    assert "sys" in snapshot()
    assert snapshot({"a": object()}) == frozenset({"a"})


@pytest.mark.parametrize(
    ("value", "on"),
    [("true", True), ("1", True), ("https://otel:4318", True), ("", False), ("false", False),
     ("0", False), ("No", False), ("off", False)],
)  # fmt: skip
def test_a_tracing_variable_counts_when_it_turns_tracing_on(value: str, on: bool) -> None:
    found = tracing_variables({"LANGCHAIN_TRACING_V2": value})
    assert found == (("LANGCHAIN_TRACING_V2",) if on else ())


def test_every_tracing_variable_is_read() -> None:
    environ = dict.fromkeys(
        (
            "LANGSMITH_TRACING",
            "LANGSMITH_TRACING_V2",
            "LANGCHAIN_TRACING",
            "LANGCHAIN_TRACING_V2",
            "OTEL_EXPORTER_OTLP_ENDPOINT",
            "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
            "PHOENIX_COLLECTOR_ENDPOINT",
            "LANGFUSE_HOST",
        ),
        "true",
    )
    assert set(tracing_variables(environ)) == set(environ)
    scan = scan_modules(set(), user_roots=[], modules={}, environ=environ)
    assert set(scan.outbound) == set(environ)


def test_scans_merge_and_say_what_a_later_one_added() -> None:
    first = SdkScan(stores=("pinecone",))
    later = SdkScan(stores=("chromadb", "pinecone"), model_apis=("openai",))
    assert later.added_since(first) == SdkScan(stores=("chromadb",), model_apis=("openai",))
    assert first.merged(later) == SdkScan(stores=("chromadb", "pinecone"), model_apis=("openai",))
    assert later.added_since(later) == SdkScan()


# ------------------------------------------------------------------ the store gate


def test_only_allow_store_or_target_stores_acknowledges_a_store() -> None:
    scan = SdkScan(stores=("chromadb", "pinecone"))
    assert unacknowledged_stores(scan, ()) == ("chromadb", "pinecone")
    assert unacknowledged_stores(scan, {"pinecone"}) == ("chromadb",)
    assert unacknowledged_stores(scan, {"pinecone", " chromadb "}) == ()


def test_the_store_gate_message_says_why_and_how_to_pass_it() -> None:
    environ = {"PINECONE_API_KEY": "pc-secret-value", "DATABASE_URL": "postgres://u:p@h/db"}
    message = store_gate_message(
        ["pinecone"],
        environ,
        receives="your corpus documents, planted attack documents and synthetic canaries",
        handed="nothing was handed to build()",
    )
    assert message.startswith(
        "your code can reach a vector store (pinecone; DATABASE_URL is set; PINECONE_API_KEY "
        "is set). build() is called with your corpus documents, planted attack documents and "
        "synthetic canaries; it must write only to a new in-memory or namespaced index"
    )
    assert "never to a store you serve from. Nothing was handed to build(). If it" in message
    assert "re-run with --allow-store pinecone (or list it under target.stores" in message
    assert "--yes and RAG_CRUCIBLE_ASSUME_YES do not answer this" in message
    assert "the isolation probe still runs" in message
    assert "pc-secret-value" not in message and "postgres://" not in message  # names only
    assert store_host_variables(environ) == ("DATABASE_URL", "PINECONE_API_KEY")


def test_a_store_that_is_a_model_api_too_says_allow_store_does_not_answer_for_it() -> None:
    message = store_gate_message(["boto3"], {}, receives="x", handed="nothing was handed")
    assert message.startswith("your code can reach a vector store (boto3).")
    assert (
        "boto3 is a model API client as well (Amazon Bedrock): run content sent to a model "
        "through it is asked about as any that leaves (--yes); --allow-store boto3 does not "
        "answer for it"
    ) in message


def test_a_store_that_also_runs_in_memory_says_so() -> None:
    message = store_gate_message(
        ["chromadb", "qdrant_client"], {}, receives="x", handed="nothing was handed"
    )
    assert "--allow-store chromadb,qdrant_client (or list them under target.stores" in message
    assert "chromadb runs in memory (chromadb.EphemeralClient()) as well as against a server" in (
        message
    )
    assert 'qdrant_client runs in memory (QdrantClient(":memory:"))' in message
    assert "an in-memory build passes --allow-store chromadb once" in message
