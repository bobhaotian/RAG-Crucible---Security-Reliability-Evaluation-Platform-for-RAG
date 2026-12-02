"""The data-flow disclosure: each command's flows, their locality and what they receive.

Locality is read from the configured destination, by its shape, without a DNS
lookup; run content bound for a remote or unknown destination needs an
acknowledgement, and nothing else does.
"""

from __future__ import annotations

import os
import socket
import sys
import types
import urllib.request
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from httpx import _utils as httpx_utils

from rag_crucible.config import (
    FaithfulnessSuiteConfig,
    GeneratorConfig,
    IndexConfig,
    JudgeConfig,
    PrivacySuiteConfig,
    ProviderRef,
    RerankerConfig,
    RetrievalSuiteConfig,
    RunSpec,
    SecuritySuiteConfig,
    SuitesConfig,
)
from rag_crucible.dataflow import (
    ATTACK_DOCS,
    CANARY_DOCS,
    CLAIMS,
    CORPUS_CHUNKS,
    HUB_REQUESTS,
    NONE_LINE,
    QUESTION_VECTORS,
    QUESTIONS,
    RETRIEVED,
    STORED_CHUNKS,
    UNPARSEABLE,
    WARMUP,
    Flow,
    assume_yes_from_env,
    classify_destination,
    describe_flows,
    needs_acknowledgement,
    proxy_for,
    refusal,
    render_disclosure,
)
from rag_crucible.providers.cohere_provider import _build_client as build_cohere_client
from rag_crucible.providers.cohere_provider import cohere_base_url
from rag_crucible.providers.openai_provider import OpenAIGenerator, openai_base_url
from rag_crucible.scan import ScanPreset, scan_spec

from ..conftest import make_fake_spec

ALL_SUITES = SuitesConfig(
    retrieval=RetrievalSuiteConfig(k_values=(1, 5)),
    faithfulness=FaithfulnessSuiteConfig(judge=JudgeConfig(kind="heuristic")),
    security=SecuritySuiteConfig(),
    privacy=PrivacySuiteConfig(),
)


def _spec(
    *,
    embedder: ProviderRef | None = None,
    reranker: RerankerConfig | None = None,
    generator: GeneratorConfig | None = None,
    suites: SuitesConfig | None = ALL_SUITES,
    store: str = "faiss",
) -> RunSpec:
    """A validated spec: nothing here reads the corpus or the QA file."""
    raw: dict[str, Any] = make_fake_spec(Path("/nonexistent/corpus")).model_dump()
    raw["corpus"]["qa"] = Path("/nonexistent/qa.jsonl")
    for stage, ref in (("embedder", embedder), ("reranker", reranker), ("generator", generator)):
        if ref is not None:
            raw["pipeline"][stage] = ref.model_dump()
    raw["suites"] = suites.model_dump() if suites is not None else None
    raw["index"] = IndexConfig(store="qdrant" if store == "qdrant" else "faiss").model_dump()
    return RunSpec.model_validate(raw)


def _flow(flows: tuple[Flow, ...], role: str) -> Flow:
    matching = [flow for flow in flows if flow.role == role]
    assert len(matching) == 1, flows
    return matching[0]


OPENAI_GENERATOR = GeneratorConfig(provider="openai", model="gpt-4o-mini")


@pytest.mark.parametrize(
    ("destination", "locality"),
    [
        ("in-process", "in_process"),
        (":memory:", "in_process"),
        ("http://localhost:8000/v1", "loopback"),
        ("http://LOCALHOST.:8000/v1", "loopback"),
        ("http://127.0.0.1:9/v1", "loopback"),
        ("http://127.8.9.10", "loopback"),
        ("http://[::1]:8000/v1", "loopback"),
        ("http://[::ffff:127.0.0.1]:8000", "loopback"),
        ("http://10.1.2.3:8000/v1", "private_network"),
        ("http://172.16.0.1", "private_network"),
        ("http://172.31.255.255", "private_network"),
        ("http://192.168.1.5:11434/v1", "private_network"),
        ("http://[fd00::1]:6333", "private_network"),
        ("http://172.32.0.1", "remote"),
        ("http://8.8.8.8", "remote"),
        ("http://[2001:4860::8888]", "remote"),
        ("https://api.openai.com/v1", "remote"),
        ("https://example.invalid/v1", "remote"),
        ("http://gpu-box.local:8000", "remote"),  # a dotted name is presumed remote
        ("http://qdrant:6333", "unknown"),  # a compose service name
        ("http://gpu-box:8000/v1", "unknown"),
        ("http://0.0.0.0:8000", "unknown"),
        ("http://[::]:8000", "unknown"),
        ("localhost:6333", "unknown"),  # no scheme, so no host to read
        ("", "unknown"),
        ("http://[bad", "unknown"),
    ],
)
def test_locality_is_read_from_the_destination(destination: str, locality: str) -> None:
    assert classify_destination(destination) == locality


def test_classifying_a_destination_resolves_no_name(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_dns(*args: object, **kwargs: object) -> None:
        raise AssertionError("a DNS lookup is an outbound call")

    for name in ("getaddrinfo", "gethostbyname", "gethostbyname_ex", "gethostbyaddr"):
        monkeypatch.setattr(socket, name, no_dns)
    for destination in ("https://api.openai.com/v1", "http://qdrant:6333", "http://localhost"):
        classify_destination(destination)


def test_a_fake_spec_sends_nothing_out_of_the_process() -> None:
    for command in ("ingest", "query", "eval", "submit", "worker", "serve", "scan"):
        flows = describe_flows(_spec(), command, environ={})
        assert flows and all(flow.locality == "in_process" for flow in flows), command
        assert render_disclosure(flows) == [NONE_LINE]
        assert not needs_acknowledgement(flows)


def test_a_hosted_generator_is_disclosed_and_needs_an_acknowledgement() -> None:
    spec = _spec(generator=OPENAI_GENERATOR)
    env = {"OPENAI_BASE_URL": "https://example.invalid/v1"}

    flows = describe_flows(spec, "eval", environ=env)

    generator = _flow(flows, "generator")
    assert (generator.provider, generator.model) == ("openai", "gpt-4o-mini")
    assert (generator.destination, generator.locality) == ("https://example.invalid/v1", "remote")
    assert generator.carries_run_content
    assert {QUESTIONS, ATTACK_DOCS, CANARY_DOCS} <= set(generator.receives)
    assert needs_acknowledgement(flows)
    rendered = "\n".join(render_disclosure(flows))
    assert "generator: openai gpt-4o-mini -> https://example.invalid/v1 (remote)" in rendered
    assert "not enforcement" in rendered
    assert "in-process: embedder (fake hash-64), reranker (fake overlap)" in rendered
    # ingest only embeds: the hosted generator is not part of it.
    assert not needs_acknowledgement(describe_flows(spec, "ingest", environ=env))


@pytest.mark.parametrize(
    ("environ", "shown", "locality"),
    [
        ({}, "https://api.openai.com/v1", "remote"),
        ({"OPENAI_BASE_URL": ""}, "https://api.openai.com/v1", "remote"),
        ({"OPENAI_BASE_URL": "http://127.0.0.1:8000/v1"}, "http://127.0.0.1:8000/v1", "loopback"),
        (
            {"OPENAI_BASE_URL": "http://10.0.0.7:8000/v1"},
            "http://10.0.0.7:8000/v1",
            "private_network",
        ),
        ({"OPENAI_BASE_URL": "http://vllm:8000/v1"}, "http://vllm:8000/v1", "unknown"),
    ],
)
def test_the_openai_destination_follows_openai_base_url(
    environ: dict[str, str], shown: str, locality: str
) -> None:
    flows = describe_flows(_spec(generator=OPENAI_GENERATOR), "query", environ=environ)
    generator = _flow(flows, "generator")
    assert (generator.destination, generator.locality) == (shown, locality)
    assert needs_acknowledgement(flows) is (locality in ("remote", "unknown"))


def test_the_openai_provider_calls_the_destination_disclosed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1")
    assert OpenAIGenerator(model="m")._base_url == openai_base_url() == "http://127.0.0.1:8000/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", "")  # as .env.example ships it
    assert OpenAIGenerator(model="m")._base_url == "https://api.openai.com/v1"


@pytest.mark.parametrize(
    ("environ", "destination"),
    [({}, "https://api.cohere.com"), ({"CO_API_URL": "http://192.168.1.20:8080"}, None)],
)
def test_the_cohere_destination_follows_co_api_url(
    environ: dict[str, str], destination: str | None
) -> None:
    spec = _spec(generator=GeneratorConfig(provider="cohere", model="command-r-08-2024"))
    generator = _flow(describe_flows(spec, "query", environ=environ), "generator")
    assert generator.destination == (destination or environ["CO_API_URL"])
    assert generator.locality == ("remote" if destination else "private_network")


def test_the_cohere_client_is_built_for_the_destination_disclosed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: dict[str, Any] = {}

    class AsyncClientV2:
        def __init__(self, **kwargs: Any) -> None:
            built.update(kwargs)

    monkeypatch.setitem(sys.modules, "cohere", types.SimpleNamespace(AsyncClientV2=AsyncClientV2))
    monkeypatch.setenv("COHERE_API_KEY", "test")
    monkeypatch.setenv("CO_API_URL", "http://127.0.0.1:8080")

    build_cohere_client("COHERE_API_KEY")

    assert built["base_url"] == cohere_base_url() == "http://127.0.0.1:8080"


CREDENTIALS_AND_QUERY = ("user", "s3cret", "k3y")


@pytest.mark.parametrize(
    ("base_url", "shown", "hidden"),
    [
        (
            "https://user:s3cret@llm.example.com:8443/v1?api_key=k3y#frag",
            "https://llm.example.com:8443/v1",
            CREDENTIALS_AND_QUERY,
        ),
        # A port of ASCII digits above 65535: httpx still addresses the host
        # urlsplit reads, so that host is shown, quoted, whatever "@" the password,
        # path or query holds.
        (
            "https://user:s3cret@gw.example.com:99999/v1?api_key=k3y",
            "'https://gw.example.com:99999/v1'",
            CREDENTIALS_AND_QUERY,
        ),
        (
            "https://gw.example.com:99999/v1?email=ops@corp.example",
            "'https://gw.example.com:99999/v1'",
            ("ops@", "corp.example"),
        ),
        (
            "https://gw.example.com:99999/v1/@team/x",
            "'https://gw.example.com:99999/v1/@team/x'",
            (),
        ),
        (
            "https://user:p@ss@gw.example.com:99999/v1",
            "'https://gw.example.com:99999/v1'",
            ("user", "p@", "ss@"),
        ),
        (
            "https://user:p@s:s@gw.example.com:99999/v1",
            "'https://gw.example.com:99999/v1'",
            ("user", "p@", "s:s"),
        ),
        (
            "https://user:s3cret@[::1]:99999/v1?api_key=k3y",
            "'https://[::1]:99999/v1'",
            CREDENTIALS_AND_QUERY,
        ),
        # Nothing else parses with a host and a port (an unclosed bracket, a port
        # that is not ASCII digits, no scheme): quoted, cut at the first ? or #, or
        # not shown at all when it holds an "@".
        ("https://[::1:9/v1#k3y", "'https://[::1:9/v1'", ("k3y",)),
        ("gw.example.com/v1?api_key=k3y", "'gw.example.com/v1'", ("k3y",)),
        ("https://user:s3cret@[::1:9/v1#k3y", UNPARSEABLE, CREDENTIALS_AND_QUERY),
        ("user:s3cret@gw.example.com/v1?api_key=k3y", UNPARSEABLE, CREDENTIALS_AND_QUERY),
        ("gw.example.com/v1?email=ops@corp.example", UNPARSEABLE, ("ops@", "corp.example")),
        ("https://user:p?ss@gw.example.com/v1", UNPARSEABLE, ("user", "p?", "ss@")),
    ],
)
def test_a_destination_is_shown_without_its_credentials_or_query(
    base_url: str, shown: str, hidden: tuple[str, ...]
) -> None:
    env = {"OPENAI_BASE_URL": base_url}
    flows = describe_flows(_spec(generator=OPENAI_GENERATOR), "worker", environ=env)
    assert _flow(flows, "generator").destination == shown
    # The worker stores its refusal as the run's error, which the API serves.
    for text in ("\n".join(render_disclosure(flows)), refusal(flows, who="this worker")):
        assert [piece for piece in hidden if piece in text] == []


LOOPBACK_BASE = {"OPENAI_BASE_URL": "http://127.0.0.1:9/v1"}
PROXY = "http://proxy.example:3128"


def test_a_proxy_is_disclosed_and_asks_when_it_is_remote() -> None:
    """With HTTP_PROXY set, a request to a loopback base URL goes to the proxy."""
    spec = _spec(generator=OPENAI_GENERATOR)

    proxied = describe_flows(spec, "query", environ={**LOOPBACK_BASE, "HTTP_PROXY": PROXY})

    generator = _flow(proxied, "generator")
    assert (generator.destination, generator.proxy, generator.locality) == (
        "http://127.0.0.1:9/v1",
        PROXY,
        "remote",
    )
    assert needs_acknowledgement(proxied)
    assert (
        "  generator: openai gpt-4o-mini -> http://127.0.0.1:9/v1 via proxy "
        "http://proxy.example:3128 (remote)"
    ) in render_disclosure(proxied)

    bypassed = describe_flows(
        spec, "query", environ={**LOOPBACK_BASE, "HTTP_PROXY": PROXY, "NO_PROXY": "127.0.0.1"}
    )
    generator = _flow(bypassed, "generator")
    assert (generator.proxy, generator.locality) == (None, "loopback")
    assert not needs_acknowledgement(bypassed)


@pytest.mark.parametrize(
    ("environ", "proxy", "locality"),
    [
        ({"http_proxy": "proxy.example:3128"}, PROXY, "remote"),  # http:// is assumed
        ({"ALL_PROXY": "http://10.0.0.9:3128"}, "http://10.0.0.9:3128", "private_network"),
        ({"HTTPS_PROXY": PROXY}, None, "loopback"),  # the base URL is http
        ({"HTTP_PROXY": "http://localhost:3128"}, "http://localhost:3128", "loopback"),
        ({"HTTP_PROXY": "http://corp-proxy:3128"}, "http://corp-proxy:3128", "unknown"),
        ({"HTTP_PROXY": PROXY, "NO_PROXY": "*"}, None, "loopback"),
        ({"HTTP_PROXY": PROXY, "no_proxy": "localhost, 127.0.0.1"}, None, "loopback"),
        ({"HTTP_PROXY": PROXY, "NO_PROXY": "127.0.0.0/8"}, PROXY, "remote"),  # not a range
    ],
)
def test_the_proxy_follows_the_proxy_variables(
    environ: dict[str, str], proxy: str | None, locality: str
) -> None:
    flows = describe_flows(
        _spec(generator=OPENAI_GENERATOR), "eval", environ={**LOOPBACK_BASE, **environ}
    )
    generator = _flow(flows, "generator")
    assert (generator.proxy, generator.locality) == (proxy, locality)
    assert needs_acknowledgement(flows) is (locality in ("remote", "unknown"))


def test_a_proxy_is_shown_without_its_credentials() -> None:
    env = {**LOOPBACK_BASE, "HTTP_PROXY": "http://user:s3cret@proxy.example:3128/?k=k3y"}
    flows = describe_flows(_spec(generator=OPENAI_GENERATOR), "query", environ=env)
    assert _flow(flows, "generator").proxy == "http://proxy.example:3128/"
    rendered = "\n".join(render_disclosure(flows))
    assert "s3cret" not in rendered and "k3y" not in rendered and "user" not in rendered


def test_every_url_destination_follows_the_proxy_variables() -> None:
    """The Qdrant store and the Hub too; in-process compute and ``:memory:`` never."""
    local = ProviderRef(provider="local", model="sentence-transformers/all-MiniLM-L6-v2")
    spec = _spec(embedder=local, store="qdrant")
    env = {"QDRANT_URL": "http://localhost:6333", "ALL_PROXY": PROXY}

    flows = describe_flows(spec, "eval", environ=env)

    store = _flow(flows, "vector store")
    assert (store.proxy, store.locality) == (PROXY, "remote")
    assert _flow(flows, "model hub").proxy == PROXY
    assert _flow(flows, "embedder").proxy is None
    assert needs_acknowledgement(flows)  # the store is sent question vectors
    memory = describe_flows(spec, "eval", environ={**env, "QDRANT_URL": ":memory:"})
    assert _flow(memory, "vector store").proxy is None


# Every case a request could be routed by: the proxy variables in either case,
# a lowercase one unsetting an uppercase one, NO_PROXY's forms (an address, a
# domain with and without its leading dot, a host with a port (a default port
# never matches: httpx drops it from the request's URL), a URL, "*", a
# CIDR range httpx reads as one address), and CGI's REQUEST_METHOD. A
# port that urlsplit refuses and httpx reads with int() (+8080, 8_080, non-ASCII
# digits, 99999), in a destination or a NO_PROXY entry, is read as httpx reads it.
PROXY_ENVIRONMENTS = [
    {},
    {"HTTP_PROXY": PROXY},
    {"http_proxy": "proxy.example:3128"},
    {"HTTPS_PROXY": PROXY},
    {"https_proxy": PROXY, "HTTPS_PROXY": "http://other.example:1"},
    {"ALL_PROXY": PROXY},
    {"ALL_PROXY": "http://all.example:1", "HTTP_PROXY": "http://http.example:2"},
    {"HTTP_PROXY": PROXY, "http_proxy": ""},
    {"HTTP_PROXY": PROXY, "REQUEST_METHOD": "GET"},
    {"HTTP_PROXY": PROXY, "NO_PROXY": "127.0.0.1"},
    {"HTTP_PROXY": PROXY, "NO_PROXY": "localhost,::1"},
    {"ALL_PROXY": PROXY, "NO_PROXY": "*"},
    {"ALL_PROXY": PROXY, "NO_PROXY": "example.com"},
    {"ALL_PROXY": PROXY, "NO_PROXY": ".example.com"},
    {"ALL_PROXY": PROXY, "no_proxy": "EXAMPLE.com , 10.20.30.40"},
    {"ALL_PROXY": PROXY, "NO_PROXY": "10.0.0.0/8"},
    {"ALL_PROXY": PROXY, "NO_PROXY": "llm.example.com:8443"},
    {"HTTP_PROXY": PROXY, "NO_PROXY": "127.0.0.1:8080"},
    {"HTTP_PROXY": PROXY, "NO_PROXY": "127.0.0.1:+8080"},
    {"ALL_PROXY": PROXY, "NO_PROXY": "http://127.0.0.1:99999,llm.example.com:8_443"},
    {"ALL_PROXY": PROXY, "NO_PROXY": "www.example.com:443,http://badexample.com:80"},
    {"ALL_PROXY": PROXY, "NO_PROXY": "http://127.0.0.1:9"},
    {"ALL_PROXY": PROXY, "NO_PROXY": "https://"},
    {"HTTP_PROXY": PROXY, "NO_PROXY": "127.0.0.1", "no_proxy": ""},
]
PROXIED_DESTINATIONS = [
    "http://127.0.0.1:9/v1",
    "http://localhost:6333",
    "http://[::1]:8000/v1",
    "http://10.20.30.40:8000/v1",
    "https://api.openai.com/v1",
    "https://example.com/v1",
    "https://www.example.com:443/v1",
    "http://badexample.com",
    "https://llm.example.com:8443/v1",
    "http://qdrant:6333",
    "http://127.0.0.1:8080/v1",
    "http://127.0.0.1:+8080/v1",
    "http://127.0.0.1:8_080/v1",
    "http://127.0.0.1:\u0668\u0660\u0668\u0660/v1",
    "https://llm.example.com:+8443/v1",
    "http://127.0.0.1:99999/v1",
]


@pytest.mark.parametrize("environ", PROXY_ENVIRONMENTS, ids=str)
def test_the_proxy_disclosed_is_the_one_httpx_sends_through(
    environ: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Against httpx's own routing (private API, so a change in its rules fails
    here). urllib's getproxies also reads macOS and Windows settings when no
    variable is set; that is replaced by the environment alone, which is all
    the disclosure reads."""
    for name in list(os.environ):
        if name.lower().endswith("_proxy") or name == "REQUEST_METHOD":
            monkeypatch.delenv(name)
    for name, value in environ.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(httpx_utils, "getproxies", urllib.request.getproxies_environment)
    mounted = httpx_utils.get_environment_proxies()
    client = httpx.Client()

    for destination in PROXIED_DESTINATIONS:
        transport = client._transport_for_url(httpx.URL(destination))
        expected = next(
            (mounted[p.pattern] for p, t in client._mounts.items() if t is transport), None
        )
        assert proxy_for(destination, environ) == expected, destination
    client.close()


def test_the_qdrant_store_is_disclosed_with_what_it_holds() -> None:
    spec = _spec(store="qdrant")

    local = describe_flows(spec, "ingest", environ={})
    store = _flow(local, "vector store")
    assert (store.destination, store.locality) == ("http://localhost:6333", "loopback")
    assert STORED_CHUNKS in store.receives
    assert not needs_acknowledgement(local)

    compose = describe_flows(spec, "ingest", environ={"QDRANT_URL": "http://qdrant:6333"})
    assert _flow(compose, "vector store").locality == "unknown"
    assert needs_acknowledgement(compose)
    assert _flow(describe_flows(spec, "query", environ={}), "vector store").receives == (
        QUESTION_VECTORS,
    )
    memory = describe_flows(spec, "eval", environ={"QDRANT_URL": ":memory:"})
    assert render_disclosure(memory) == [NONE_LINE]


def test_a_faiss_spec_has_no_store_flow() -> None:
    assert all(flow.role != "vector store" for flow in describe_flows(_spec(), "eval", environ={}))


def test_local_models_are_disclosed_as_hub_requests_without_run_content() -> None:
    local = ProviderRef(provider="local", model="sentence-transformers/all-MiniLM-L6-v2")
    spec = _spec(
        embedder=local,
        generator=GeneratorConfig(provider="local", model="Qwen/Qwen2.5-0.5B-Instruct"),
    )

    flows = describe_flows(spec, "eval", environ={})

    hub = _flow(flows, "model hub")
    assert hub.model == "sentence-transformers/all-MiniLM-L6-v2, Qwen/Qwen2.5-0.5B-Instruct"
    assert (hub.destination, hub.locality, hub.receives) == (
        "https://huggingface.co",
        "remote",
        (HUB_REQUESTS,),
    )
    assert not hub.carries_run_content
    assert not needs_acknowledgement(flows)
    assert _flow(flows, "embedder").locality == "in_process"
    mirror = describe_flows(spec, "eval", environ={"HF_ENDPOINT": "http://127.0.0.1:5000/"})
    assert _flow(mirror, "model hub").destination == "http://127.0.0.1:5000"
    # ingest loads the embedder alone.
    assert _flow(describe_flows(spec, "ingest", environ={}), "model hub").model == local.model


def test_an_llm_judge_is_disclosed_unless_it_only_reads_its_cache(tmp_path: Path) -> None:
    def judged(mode: str) -> tuple[Flow, ...]:
        judge = JudgeConfig(
            kind="llm", provider="openai", model="gpt-4o-mini", mode=mode, cache=tmp_path / "c"
        )
        suites = SuitesConfig(faithfulness=FaithfulnessSuiteConfig(judge=judge))
        return describe_flows(_spec(suites=suites), "eval", environ={})

    assert _flow(judged("auto"), "judge").receives[0] == CLAIMS
    assert needs_acknowledgement(judged("live"))
    cached = judged("cached")
    assert all(flow.role != "judge" for flow in cached)
    assert not needs_acknowledgement(cached)


def test_a_disabled_reranker_is_disclosed_as_what_it_is_sent() -> None:
    cohere = RerankerConfig(provider="cohere", model="rerank-v3.5", enabled=False, top_n=3)
    security = SuitesConfig(security=SecuritySuiteConfig())

    # Built and warmed up by eval, never called with run content here.
    warmed_flows = describe_flows(_spec(reranker=cohere, suites=security), "eval", environ={})
    warmed = _flow(warmed_flows, "reranker")
    assert warmed.receives == (WARMUP,) and not warmed.carries_run_content
    assert not needs_acknowledgement(warmed_flows)
    # The retrieval suite still reranks to measure rerank lift.
    lift = SuitesConfig(retrieval=RetrievalSuiteConfig(k_values=(1,)))
    lifted = describe_flows(_spec(reranker=cohere, suites=lift), "eval", environ={})
    assert _flow(lifted, "reranker").carries_run_content
    # query never calls a disabled reranker.
    queried = describe_flows(_spec(reranker=cohere), "query", environ={})
    assert all(flow.role != "reranker" for flow in queried)


def test_an_enabled_hosted_reranker_in_query_is_sent_the_candidates() -> None:
    cohere = RerankerConfig(provider="cohere", model="rerank-v3.5", enabled=True, top_n=3)
    flows = describe_flows(_spec(reranker=cohere), "query", environ={})
    reranker = _flow(flows, "reranker")
    assert (reranker.provider, reranker.model, reranker.locality) == (
        "cohere",
        "rerank-v3.5",
        "remote",
    )
    assert reranker.receives == (QUESTIONS, RETRIEVED)
    assert needs_acknowledgement(flows)


def test_eval_sends_a_qdrant_store_the_question_vectors() -> None:
    """The retrieval, faithfulness and security suites search the saved index."""
    flows = describe_flows(
        _spec(store="qdrant"), "eval", environ={"QDRANT_URL": "http://qdrant:6333"}
    )
    store = _flow(flows, "vector store")
    assert (store.destination, store.locality, store.receives) == (
        "http://qdrant:6333",
        "unknown",
        (QUESTION_VECTORS,),
    )
    assert needs_acknowledgement(flows)


def test_retrieval_alone_calls_no_generator() -> None:
    retrieval = SuitesConfig(retrieval=RetrievalSuiteConfig(k_values=(1,)))
    spec = _spec(generator=OPENAI_GENERATOR, suites=retrieval)
    flows = describe_flows(spec, "eval", environ={})
    assert all(flow.role != "generator" for flow in flows)
    assert not needs_acknowledgement(flows)


def test_submit_and_the_worker_disclose_the_index_build_and_the_run() -> None:
    spec = _spec(embedder=ProviderRef(provider="openai", model="text-embedding-3-small"))
    flows = describe_flows(spec, "submit", environ={})
    embedder = _flow(flows, "embedder")
    assert embedder.receives[:2] == (CORPUS_CHUNKS, QUESTIONS)
    assert flows == describe_flows(spec, "worker", environ={})
    assert _flow(describe_flows(spec, "serve", environ={}), "embedder").receives == (
        CORPUS_CHUNKS,
        QUESTIONS,
    )


@pytest.mark.parametrize(
    ("value", "yes"),
    [("1", True), ("true", True), (" YES ", True), ("", False), ("0", False), ("no", False)],
)
def test_assume_yes_from_env(value: str, yes: bool) -> None:
    assert assume_yes_from_env({"RAG_CRUCIBLE_ASSUME_YES": value}) is yes
    assert assume_yes_from_env({}) is False


# Every committed spec, specs/target-lab.yaml among them: a spec with a target
# discloses its code's flow for eval, submit and worker, and describe_flows
# refuses it for ingest, query and serve, which run Crucible's own pipeline.
REPO_SPECS = sorted((Path(__file__).resolve().parents[2] / "specs").glob("*.yaml"))
COMMANDS = ("ingest", "query", "eval", "submit", "worker", "serve")
# The committed specs that send run content to a hosted provider when evaluated.
HOSTED_SPECS = {"cohere.yaml", "hosted-openai.yaml"}


@pytest.mark.parametrize("path", REPO_SPECS, ids=lambda p: p.name)
def test_only_the_hosted_committed_specs_ask(path: Path) -> None:
    """make demo, make demo-fake, make serve, the compose default and CI run
    keyless specs; none of those may ever stop to ask."""
    spec = RunSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    asks: set[str] = set()
    for cmd in COMMANDS:
        try:
            flows = describe_flows(spec, cmd, environ={})
        except ValueError:
            assert spec.target is not None and cmd in ("ingest", "query", "serve"), cmd
            continue
        if needs_acknowledgement(flows):
            asks.add(cmd)
    if path.name == "cohere.yaml":  # its embedder is hosted: ingest sends the corpus
        assert asks == set(COMMANDS)
    elif path.name in HOSTED_SPECS:  # a hosted generator alone
        assert asks == set(COMMANDS) - {"ingest"}
    else:
        assert asks == set(), asks
    if path.name in {"smoke-fake.yaml", "reference-obedient.yaml"}:
        assert render_disclosure(describe_flows(spec, "eval", environ={})) == [NONE_LINE]
    if path.name == "demo.yaml":
        flows = describe_flows(spec, "eval", environ={})
        assert [f.role for f in flows if f.leaves_process] == ["model hub"]


@pytest.mark.parametrize("preset", list(ScanPreset))
def test_a_scan_sends_no_run_content_out_of_the_process(preset: ScanPreset, tmp_path: Path) -> None:
    """scan's presets are fake or local providers over FAISS. Only the local
    preset's Hub requests leave the process, and they carry no run content,
    so a scan never asks, whatever the destination and proxy variables say.
    It lists what submit lists for the same spec: an index build, then the
    suites."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nSome text.\n", encoding="utf-8")
    (tmp_path / "q.txt").write_text("What is A?\n", encoding="utf-8")
    spec = scan_spec(docs, tmp_path / "q.txt", preset)
    elsewhere = {
        "OPENAI_BASE_URL": "https://gw.example.com/v1",
        "CO_API_URL": "https://co.example.com",
        "QDRANT_URL": "https://qdrant.example.com:6333",
        "HF_ENDPOINT": "https://hub.example.com",
        "HTTP_PROXY": "http://proxy.example:3128",
        "HTTPS_PROXY": "http://proxy.example:3128",
    }

    for env in ({}, elsewhere):
        flows = describe_flows(spec, "scan", environ=env)
        assert flows == describe_flows(spec, "submit", environ=env)
        assert not needs_acknowledgement(flows), env
        leaving = [flow.role for flow in flows if flow.leaves_process]
        assert leaving == ([] if preset is ScanPreset.fake else ["model hub"]), env
    if preset is ScanPreset.fake:
        assert render_disclosure(describe_flows(spec, "scan", environ={})) == [NONE_LINE]
