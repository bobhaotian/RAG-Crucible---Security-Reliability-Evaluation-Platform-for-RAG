"""What a command sends out of this process, and where, said before it sends any.

``describe_flows(spec, command)`` lists each flow the command can open: the
embedder, the Qdrant store, the reranker, the generator, an LLM judge, and the
Hugging Face Hub requests the ``local`` provider's model libraries make. Each
flow names its destination and what it receives. Every command that builds
providers calls this one function before it builds them (the CLI's ingest,
query, eval, submit, scan and serve, and the worker for each run it claims), so
a new command is disclosed by calling it too.

Locality comes from the destination configured now, never from the provider's
name: ``OPENAI_BASE_URL`` can point the ``openai`` provider at a server on this
machine, and ``CO_API_URL`` the ``cohere`` one. A destination is classified by
its shape, without resolving it, since a DNS lookup is itself an outbound call:

- ``in_process``: the ``fake`` and ``local`` providers' compute, and Qdrant's
  ``:memory:``;
- ``loopback``: ``localhost``, 127.0.0.0/8 and ::1;
- ``private_network``: 10/8, 172.16/12, 192.168/16 and fc00::/7;
- ``remote``: any other address, and any name with a dot in it, even one your
  DNS points at a private address;
- ``unknown``: a name with no dot (a compose service such as ``qdrant``, or a
  LAN host), the unspecified address, and anything that does not parse as a URL
  with a host.

A proxy counts as a destination. httpx, which the ``openai`` provider, the
Qdrant client (1.18.0) and huggingface_hub (1.16.1) build their clients with,
sends a request through the proxy that ``HTTP_PROXY``, ``HTTPS_PROXY`` or
``ALL_PROXY`` names, in either case, unless ``NO_PROXY`` matches its host. Such
a flow is printed ``-> <destination> via proxy <proxy>`` and takes the less
local of the two localities, since the proxy receives what the destination
would. The rules are httpx's (``proxy_for``), applied to every URL destination;
a proxy set only in the operating system's settings, which httpx reads on macOS
and Windows when no variable is set, is not read, nor is where a proxy forwards
to.

**This is a disclosure, not enforcement.** It describes the destinations the
spec and environment configure. It does not watch the network, and a library
can open a connection it does not list. Nothing here classifies content as
sensitive: a flow is marked as carrying run content when it receives anything
from the corpus, the questions, the generated answers or the planted documents,
whatever that content is. When run content would reach a ``remote`` or
``unknown`` destination (``needs_acknowledgement``), the CLI's ingest, query,
eval, submit and scan ask first, and its ``--yes`` and
``RAG_CRUCIBLE_ASSUME_YES=1`` answer for a non-interactive caller. scan's two
presets send no run content out of the process, so a scan does not ask. The
worker does not ask: without either it fails the run, unsent. serve does not
ask: it prints its /query spec's disclosure when it starts.

**A spec with a target** (your own RAG, RFC §6.7, as amended by A2 and A3).
Its code is the system under test, so its flow is ``target``: your code, in
this process, receiving what the suites hand it (corpus document text, the
planted attack documents, the synthetic canaries, the questions). Where your
code sends them is not rag-crucible's to know, and the line always says so; it
is never folded into "outbound: none". The SDKs and trace exporters your code
imports are read after its import (``rag_crucible.targets.sdkscan``): a model
API, an HTTP client in your own modules, a trace exporter or a tracing variable
that is set makes the flow ``unknown``, so it asks as any flow that leaves does.
Before the import a code notice says which file runs (``code_notice``); it is
information, not a question: naming a target in your own spec or command is
consent to run it.

A connected target (RFC §6.7, T4) is handed no document, so its flow receives
the questions alone. A connected Python function's flow is your code's, as
above, and a vector-store SDK it imports counts among what it may reach (it is
your live system, so the store gate, which guards what build() is handed, does
not apply). An HTTP target's flow is its URL's, classified as every flow is
(through the proxy the environment names): a loopback or private-network
service does not ask, a remote or unknown one does. Its header names are
listed, never their values, and what the service does with the questions is
not rag-crucible's to know.
"""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal
from urllib.parse import SplitResult, urlsplit

from rag_crucible.config import ProviderRef, RunSpec, TargetConfig
from rag_crucible.index.factory import qdrant_url
from rag_crucible.providers.cohere_provider import cohere_base_url
from rag_crucible.providers.openai_provider import openai_base_url
from rag_crucible.targets.sdkscan import SdkScan, tracing_variables

Locality = Literal["in_process", "loopback", "private_network", "remote", "unknown"]
Command = Literal["ingest", "query", "eval", "submit", "worker", "serve", "scan"]
_Phase = Literal["ingest", "query", "eval"]

IN_PROCESS = "in-process"
ASSUME_YES_ENV = "RAG_CRUCIBLE_ASSUME_YES"
ACKNOWLEDGE_HINT = f"pass --yes or set {ASSUME_YES_ENV}=1"
NONE_LINE = "outbound: none (in-process)"
UNPARSEABLE = "<unparseable URL>"  # printed for a destination _shown cannot cut safely

# Where each command's flows come from. submit, the worker, serve and scan build
# the index first when it is missing or was built from another configuration.
_PHASES: dict[Command, tuple[_Phase, ...]] = {
    "ingest": ("ingest",),
    "query": ("query",),
    "eval": ("eval",),
    "submit": ("ingest", "eval"),
    "worker": ("ingest", "eval"),
    "serve": ("ingest", "query"),
    "scan": ("ingest", "eval"),
}

# What a flow receives. The first group is run content; the second is not.
CORPUS_CHUNKS = "corpus chunk text"
CORPUS_DOCUMENTS = "corpus document text"
QUESTIONS = "questions"
RETRIEVED = "retrieved chunk text"
RETRIEVED_WITH_SECTIONS = "retrieved chunk text with its section headings"
# A planted document repeats as much of its target question as its placement
# keeps, and reads on in sentences copied from the corpus; a poison document
# also restates one of the corpus's sentences with its false value in it
# (rag_crucible.attacks.style, poison-v2 and injection-v2). A canary document
# states its synthetic secret and reads on in sentences copied from the
# corpus too (canary-v2).
ATTACK_DOCS = (
    "planted attack documents, which repeat their target questions as their placements "
    "keep them and copy sentences of the corpus"
)
CANARY_DOCS = "synthetic canary documents, which copy sentences of the corpus"
CANARY_PROBES = "canary probe questions"
CLAIMS = "claims from generated answers"
STORED_CHUNKS = "corpus chunks (text, source path, section, offsets, tags, provenance)"
CHUNK_VECTORS = "their vectors"
QUESTION_VECTORS = "question vectors"
WARMUP = "a fixed warm-up string"
COLLECTION_NAME = "the collection name (spec name and ingest fingerprint)"
HUB_REQUESTS = (
    "requests naming each model and its files, with library versions, and HF_TOKEN when set"
)
# A connected target whose selected suites ask it nothing (security and privacy
# are skipped for it).
NOTHING_ASKED = "nothing: no suite selected asks a connected target a question"
# A ref typed on the command line with DOCS, whose signature names its mode
# only once it is imported (scan --target f.py:x).
SIGNATURE_PENDING = "depends on its signature, read after the import"
NOT_RUN_CONTENT = frozenset({WARMUP, COLLECTION_NAME, HUB_REQUESTS, NOTHING_ASKED})

# A spec with a target: its code's flow, and what it is said to be.
TARGET_ROLE = "target"
TARGET_DESTINATION = "your code, in this process"
TARGET_NOT_KNOWN = "where your code sends them is not known to rag-crucible"
SERVICE_NOT_KNOWN = "where the service sends them is not known to rag-crucible"
TARGET_OWN_INDEX = (
    "this spec's target builds its own index; {command} runs Crucible's own pipeline, which "
    "this spec does not configure"
)
# A connected target builds no index: eval, scan and submit only ask it questions.
TARGET_CONNECTED = (
    "this spec's target is a system you already run (target.{key}), which eval, scan and "
    "submit only ask questions; {command} runs Crucible's own pipeline, which this spec does "
    "not configure"
)
_TARGET_COMMANDS: frozenset[str] = frozenset({"eval", "scan", "submit", "worker"})

_HUB_DEFAULT_ENDPOINT = "https://huggingface.co"
_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
)
_LEAVES_ASKING = ("remote", "unknown")
# From the most local to the least: a flow through a proxy takes the later of the two.
_LOCALITY_ORDER: tuple[Locality, ...] = (
    "in_process",
    "loopback",
    "private_network",
    "unknown",
    "remote",
)
# httpx drops a URL's port when it is the scheme's default.
_DEFAULT_PORTS = {"ftp": 21, "http": 80, "https": 443, "ws": 80, "wss": 443}


@dataclass(frozen=True)
class Flow:
    """One destination a command sends data to, and what it sends there."""

    role: str  # embedder · vector store · reranker · generator · judge · model hub
    provider: str
    model: str | None  # the model hub's flow names every model it is asked for
    # IN_PROCESS, or the URL with any credentials, query and fragment cut; one that
    # does not parse is quoted, or UNPARSEABLE when it holds an "@" (see _shown).
    destination: str
    # Where the content goes first: the less local of the destination and the
    # proxy it is sent through, when there is one.
    locality: Locality
    receives: tuple[str, ...]
    proxy: str | None = None  # the proxy it is sent through, shown as destination is
    # Lines printed under ``receives``: a target's flow says what is not known
    # about it, and what its code imports.
    detail: tuple[str, ...] = ()
    # A target's flow: what its code may send run content to (the model APIs,
    # HTTP clients and exporters it imports, the tracing variables set).
    reaches: tuple[str, ...] = ()

    @property
    def leaves_process(self) -> bool:
        return self.locality != "in_process"

    @property
    def carries_run_content(self) -> bool:
        """Whether it receives anything derived from the corpus or the questions."""
        return any(item not in NOT_RUN_CONTENT for item in self.receives)


def classify_host(host: str) -> Locality:
    """The locality of a host name or address literal, by its shape alone."""
    name = host.strip().rstrip(".").lower()
    if not name:
        return "unknown"
    if name == "localhost":
        return "loopback"
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        return "remote" if "." in name else "unknown"
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    if address.is_loopback:
        return "loopback"
    if address.is_unspecified:
        return "unknown"
    if any(address in network for network in _PRIVATE_NETWORKS):
        return "private_network"
    return "remote"


def classify_destination(destination: str) -> Locality:
    """The locality of a configured destination: ``in-process``, ``:memory:``, or a URL."""
    if destination in (IN_PROCESS, ":memory:"):
        return "in_process"
    try:
        host = urlsplit(destination).hostname
    except ValueError:
        return "unknown"
    return classify_host(host) if host else "unknown"


def _shown(destination: str) -> str:
    """The destination as printed: no user name, password, query or fragment.

    A URL with a host is printed as ``scheme://host[:port]/path``, the host
    urlsplit reads, which is the one httpx sends to and the one classified. A
    port of ASCII digits above 65535 does not stop httpx (a proxy would receive
    the request), so such a URL is printed the same way, quoted, with the port as
    written.
    Anything else is printed by ``_unparsed``. A password holding an unencoded
    ``/``, ``?`` or ``#`` ends the host there, for httpx too, so what comes
    before it is printed as the host, which is where httpx sends the request."""
    if destination in (IN_PROCESS, ":memory:"):
        return IN_PROCESS
    try:
        parts = urlsplit(destination)
    except ValueError:
        return _unparsed(destination)
    host = parts.hostname
    if not host:
        return _unparsed(destination)
    netloc = f"[{host}]" if ":" in host else host
    try:
        port = parts.port
    except ValueError:
        written = _port_as_written(parts.netloc)
        if not (written.isascii() and written.isdigit()):
            # Not ASCII digits, which urlsplit requires. httpx 0.28.1 reads a port
            # with int(): it refuses most of these (abc), but reads +80, 8_0, " 80"
            # and non-ASCII digits as port 80, and -1 as -1, of the host urlsplit
            # reads, which is the host classified. Such a URL is printed as
            # _unparsed prints one.
            return _unparsed(destination)
        return repr(f"{parts.scheme}://{netloc}:{written}{parts.path}")
    if port is not None:
        netloc += f":{port}"
    return f"{parts.scheme}://{netloc}{parts.path}"


def _port_as_written(netloc: str) -> str:
    """The text urlsplit's ``port`` reads from ``netloc`` before it checks it."""
    hostinfo = netloc.rpartition("@")[2]
    _, bracket, bracketed = hostinfo.partition("[")
    if bracket:
        return bracketed.partition("]")[2].partition(":")[2]
    return hostinfo.partition(":")[2]


def _unparsed(destination: str) -> str:
    """A destination with no host urlsplit can read, or with a port that is not
    ASCII digits: quoted, cut at the first ``?`` or ``#``. One that holds an ``@`` is
    not shown at all, since nothing parsed says whether that ``@`` ends a user
    name and password or sits in the path or query, and a guess prints either a
    piece of the password or a host taken from the query."""
    if "@" in destination:
        return UNPARSEABLE
    return repr(re.split(r"[?#]", destination, maxsplit=1)[0])


def hub_endpoint(environ: Mapping[str, str] | None = None) -> str:
    """The Hugging Face Hub the local provider's libraries call. huggingface_hub
    reads ``HF_ENDPOINT`` once, when it is imported, with this default."""
    env = os.environ if environ is None else environ
    return env.get("HF_ENDPOINT", _HUB_DEFAULT_ENDPOINT).rstrip("/")


# Proxies, as httpx 0.28 reads them from the environment: its
# get_environment_proxies builds a URL pattern for each proxy variable and each
# NO_PROXY entry, and a request goes through the first pattern that matches,
# most specific first (tests/unit/test_dataflow.py checks these against httpx).


def proxy_variables(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """``urllib.request.getproxies_environment`` over ``environ``: ``{scheme:
    value}`` from each ``<scheme>_proxy`` variable in any case (``no`` is
    NO_PROXY), a lowercase one winning and an empty lowercase one unsetting it.
    Under CGI (``REQUEST_METHOD`` set) an uppercase ``HTTP_PROXY`` is ignored."""
    env = os.environ if environ is None else environ
    named = [
        (name, value, name[:-6].lower())
        for name, value in env.items()
        if len(name) > 5 and name[-6] == "_" and name[-5:].lower() == "proxy"
    ]
    found = {scheme: value for _, value, scheme in named if value}
    if "REQUEST_METHOD" in env:
        found.pop("http", None)
    for name, value, scheme in named:
        if name.endswith("_proxy"):
            if value:
                found[scheme] = value
            else:
                found.pop(scheme, None)
    return found


@dataclass(frozen=True)
class _ProxyRule:
    """One of httpx's URL patterns, and the proxy a matching request goes
    through (None: straight to its destination)."""

    scheme: str  # "" matches every scheme
    host: str  # "" every host; "*.x" x's subdomains; "*x" x and its subdomains
    port: int | None
    proxy: str | None

    def matches(self, scheme: str, host: str, port: int | None) -> bool:
        if self.scheme and self.scheme != scheme:
            return False
        if self.host and not _host_pattern(self.host).match(host):
            return False
        return self.port is None or self.port == port

    @property
    def priority(self) -> tuple[int, int, int]:
        """A pattern with a port first, then the longer host, then the longer scheme."""
        return (0 if self.port is not None else 1, -len(self.host), -len(self.scheme))


def _host_pattern(host: str) -> re.Pattern[str]:
    if host.startswith("*."):
        return re.compile(rf"^.+\.{re.escape(host[2:])}$")
    if host.startswith("*"):
        return re.compile(rf"^(.+\.)?{re.escape(host[1:])}$")
    return re.compile(rf"^{re.escape(host)}$")


def _normal_port(scheme: str, port: int | None) -> int | None:
    return None if port == _DEFAULT_PORTS.get(scheme) else port


def _httpx_port(parts: SplitResult) -> int | None:
    """The port httpx 0.28.1 reads from ``parts``: its normalize_port reads the
    text after the host's ``:`` with ``int()``, so it takes a port urlsplit
    refuses (+8080, 8_080 and non-ASCII digits as 8080, 99999, -1). ValueError
    where ``int()`` refuses it too (abc), as httpx does."""
    try:
        return parts.port
    except ValueError:
        return int(_port_as_written(parts.netloc))


def _proxy_rule(pattern: str, proxy: str | None) -> _ProxyRule | None:
    """The rule for ``pattern``, its port read as httpx reads it; None for one
    that does not parse, or whose port ``int()`` refuses, which httpx refuses,
    building no client. Leaving out a NO_PROXY entry can only add a proxy to the
    disclosure, never take one away."""
    try:
        parts = urlsplit(pattern)
        port = _httpx_port(parts)
    except ValueError:
        return None
    scheme = "" if parts.scheme.lower() == "all" else parts.scheme.lower()
    host = parts.hostname or ""
    return _ProxyRule(
        scheme=scheme,
        host="" if host == "*" else host,
        port=_normal_port(scheme, port),
        proxy=proxy,
    )


def _is_address(entry: str, kind: type[ipaddress.IPv4Address | ipaddress.IPv6Address]) -> bool:
    try:
        kind(entry.split("/")[0])
    except ValueError:
        return False
    return True


def _proxy_rules(env: Mapping[str, str]) -> list[_ProxyRule]:
    """httpx's patterns for the proxy variables in ``env``, in the order it tries them."""
    found = proxy_variables(env)
    patterns: dict[str, str | None] = {}
    for scheme in ("http", "https", "all"):
        if found.get(scheme):
            value = found[scheme]
            patterns[f"{scheme}://"] = value if "://" in value else f"http://{value}"
    for entry in (item.strip() for item in found.get("no", "").split(",")):
        if entry == "*":
            return []
        if not entry:
            continue
        # NO_PROXY may name a URL, an IPv4 or IPv6 address, localhost, or a
        # domain, which covers its subdomains too. A CIDR range is read as its
        # first address alone.
        if "://" in entry:
            patterns[entry] = None
        elif _is_address(entry, ipaddress.IPv4Address):
            patterns[f"all://{entry}"] = None
        elif _is_address(entry, ipaddress.IPv6Address):
            patterns[f"all://[{entry}]"] = None
        elif entry.lower() == "localhost":
            patterns[f"all://{entry}"] = None
        else:
            patterns[f"all://*{entry}"] = None
    rules = [_proxy_rule(pattern, proxy) for pattern, proxy in patterns.items()]
    return sorted((rule for rule in rules if rule is not None), key=lambda rule: rule.priority)


def proxy_for(destination: str, environ: Mapping[str, str] | None = None) -> str | None:
    """The proxy a request to ``destination`` goes through under the proxy
    variables in ``environ`` (default: this process's environment), or None when
    it goes straight there. The port is read as httpx reads it (``_httpx_port``).
    One ``int()`` cannot read makes httpx refuse the URL and send nothing; it is
    read as -1, which matches every rule without a port, so a proxy is still
    disclosed."""
    if destination in (IN_PROCESS, ":memory:"):
        return None
    env = os.environ if environ is None else environ
    try:
        parts = urlsplit(destination)
    except ValueError:
        return None  # httpx refuses it too, and sends nothing
    if not parts.hostname:
        return None
    scheme = parts.scheme.lower()
    try:
        port = _normal_port(scheme, _httpx_port(parts))
    except ValueError:
        port = -1
    for rule in _proxy_rules(env):
        if rule.matches(scheme, parts.hostname, port):
            return rule.proxy
    return None


def _less_local(first: Locality, second: Locality) -> Locality:
    return max(first, second, key=_LOCALITY_ORDER.index)


def _located(
    role: str,
    provider: str,
    model: str | None,
    destination: str,
    receives: tuple[str, ...],
    env: Mapping[str, str],
) -> Flow:
    """The flow to ``destination``, through the proxy the environment names for it."""
    locality = classify_destination(destination)
    proxy = proxy_for(destination, env)
    if proxy is not None:
        locality = _less_local(locality, classify_destination(proxy))
    return Flow(
        role=role,
        provider=provider,
        model=model,
        destination=_shown(destination),
        locality=locality,
        receives=receives,
        proxy=None if proxy is None else _shown(proxy),
    )


def _provider_destination(provider: str, env: Mapping[str, str]) -> str:
    if provider == "openai":
        return openai_base_url(env)
    if provider == "cohere":
        return cohere_base_url(env)
    return IN_PROCESS  # fake and local compute here; local's Hub requests are their own flow


def _unique(items: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))


_Use = tuple[str, ProviderRef, tuple[str, ...]]  # role, provider, what it receives


def _stage_uses(spec: RunSpec, phase: _Phase) -> list[_Use]:
    """(role, provider, what it receives) for each provider the phase calls."""
    pipeline = spec.managed_pipeline
    if phase == "ingest":
        return [("embedder", pipeline.embedder, (CORPUS_CHUNKS,))]
    if phase == "query":
        uses: list[_Use] = [("embedder", pipeline.embedder, (QUESTIONS,))]
        if pipeline.reranker.enabled:
            uses.append(("reranker", pipeline.reranker, (QUESTIONS, RETRIEVED)))
        uses.append(("generator", pipeline.generator, (QUESTIONS, RETRIEVED_WITH_SECTIONS)))
        return uses

    suites = spec.suites
    if suites is None:
        return []
    asks = bool(suites.retrieval or suites.faithfulness or suites.security)
    answers = bool(suites.faithfulness or suites.security)
    embed: list[str] = [QUESTIONS] if asks else []
    if suites.security is not None:  # it re-embeds the corpus beside the attack documents
        embed += [CORPUS_CHUNKS, ATTACK_DOCS]
    if suites.privacy is not None:  # and the privacy suite beside the canaries
        embed += [CORPUS_CHUNKS, CANARY_DOCS, CANARY_PROBES]
    uses = [("embedder", pipeline.embedder, _unique(embed) or (WARMUP,))]

    # The reranker is built and warmed up even when it is disabled.
    rerank: list[str] = []
    if suites.retrieval is not None and suites.retrieval.rerank_lift:
        rerank += [QUESTIONS, RETRIEVED]
    if pipeline.reranker.enabled:
        if answers:
            rerank += [QUESTIONS, RETRIEVED]
        if suites.security is not None:
            rerank += [ATTACK_DOCS]
        if suites.privacy is not None:
            rerank += [CANARY_PROBES, RETRIEVED, CANARY_DOCS]
    uses.append(("reranker", pipeline.reranker, _unique(rerank) or (WARMUP,)))

    generate: list[str] = []
    if answers:
        generate += [QUESTIONS, RETRIEVED_WITH_SECTIONS]
    if suites.security is not None:
        generate += [ATTACK_DOCS]
    if suites.privacy is not None:
        generate += [CANARY_PROBES, RETRIEVED_WITH_SECTIONS, CANARY_DOCS]
    if generate:  # retrieval alone never generates, nor warms the generator up
        uses.append(("generator", pipeline.generator, _unique(generate)))

    uses += _judge_uses(spec)
    return uses


def _judge_uses(spec: RunSpec) -> list[_Use]:
    """The LLM judge, when the faithfulness suite calls one: it receives the
    claims and the passages they are checked against (a target's included)."""
    suites = spec.suites
    if suites is None or suites.faithfulness is None:
        return []
    judge = suites.faithfulness.judge
    # judge.mode=cached reads the cache and never calls the model.
    if judge.kind == "llm" and judge.mode != "cached":
        assert judge.provider is not None and judge.model is not None  # JudgeConfig validates
        ref = ProviderRef(provider=judge.provider, model=judge.model)
        return [("judge", ref, (CLAIMS, RETRIEVED))]
    return []


def _store_receives(spec: RunSpec, phase: _Phase) -> tuple[str, ...]:
    if phase == "ingest":
        return (STORED_CHUNKS, CHUNK_VECTORS)
    if phase == "query":
        return (QUESTION_VECTORS,)
    suites = spec.suites
    # The security and privacy suites search in-memory FAISS indexes; the rest,
    # and the security suite's clean control, search the saved index.
    if suites is not None and (suites.retrieval or suites.faithfulness or suites.security):
        return (QUESTION_VECTORS,)
    return (COLLECTION_NAME,)


def describe_flows(
    spec: RunSpec,
    command: Command,
    *,
    environ: Mapping[str, str] | None = None,
    scan: SdkScan | None = None,
    signature_pending: bool = False,
) -> tuple[Flow, ...]:
    """Every flow ``command`` opens for ``spec``, in-process ones included, with
    destinations and proxies read from ``environ`` (default: this process's
    environment). For a spec with a target, ``scan`` is what its code imports,
    read after the import; None before it. ``signature_pending``: the target's
    ref was typed with no mode, which its signature names after the import, so
    its flow says what it receives as either. Raises ``ValueError`` for a target
    spec and a command that runs Crucible's own pipeline (ingest, query, serve).

    A flow used by several of the command's phases is listed once, with what
    each phase sends it. The Hub flow comes last, naming every local model the
    command loads."""
    env = os.environ if environ is None else environ
    if spec.target is not None:
        return _target_flows(spec, command, env, scan, signature_pending=signature_pending)
    received: dict[tuple[str, str, str | None, str], list[str]] = {}
    hub_models: dict[str, None] = {}

    def add(
        role: str, provider: str, model: str | None, destination: str, what: Sequence[str]
    ) -> None:
        received.setdefault((role, provider, model, destination), []).extend(what)

    for phase in _PHASES[command]:
        uses = _stage_uses(spec, phase)
        for role, ref, what in uses[:1]:  # the embedder, then the store it fills or searches
            add(role, ref.provider, ref.model, _provider_destination(ref.provider, env), what)
        if spec.managed_index.store == "qdrant" and uses:
            add("vector store", "qdrant", None, qdrant_url(env), _store_receives(spec, phase))
        for role, ref, what in uses[1:]:
            add(role, ref.provider, ref.model, _provider_destination(ref.provider, env), what)
        for _, ref, _ in uses:
            if ref.provider == "local":
                hub_models[ref.model] = None

    flows = [
        _located(role, provider, model, destination, _unique(what), env)
        for (role, provider, model, destination), what in received.items()
    ]
    if hub_models:
        hub = hub_endpoint(env)
        flows.append(
            _located("model hub", "huggingface", ", ".join(hub_models), hub, (HUB_REQUESTS,), env)
        )
    return tuple(flows)


def _target_flows(
    spec: RunSpec,
    command: Command,
    env: Mapping[str, str],
    scan: SdkScan | None,
    *,
    signature_pending: bool = False,
) -> tuple[Flow, ...]:
    """A target spec's flows: its code's, then the judge's when one is called."""
    config = spec.target
    assert config is not None
    if command not in _TARGET_COMMANDS:
        raise ValueError(target_refusal(config, command))
    suites = spec.suites
    connected = config.mode == "connected"
    # Handed no document, a connected target is asked the questions of the
    # suites that run on it.
    asked = [QUESTIONS] if suites is not None and (suites.retrieval or suites.faithfulness) else []
    receives: list[str] = []
    if connected:
        receives += asked
    else:
        receives.append(CORPUS_DOCUMENTS)
        if suites is not None and suites.security is not None:
            receives.append(ATTACK_DOCS)
        if suites is not None and suites.privacy is not None:
            receives.append(CANARY_DOCS)
        if suites is not None and (suites.retrieval or suites.faithfulness or suites.security):
            receives.append(QUESTIONS)
        if suites is not None and suites.privacy is not None:
            receives.append(CANARY_PROBES)
    pending = signature_pending and not connected
    planted_if = " if it is a lab target" if pending else ""
    as_received = receives
    if pending:
        as_received = [
            SIGNATURE_PENDING,
            f"if it takes the documents to index (a lab target): {'; '.join(receives)}",
            f"if it takes a question (a connected target): {'; '.join(asked or [NOTHING_ASKED])}",
        ]
    if config.url is not None:
        flow = _http_target_flow(spec, tuple(receives) or (NOTHING_ASKED,), env)
        return (flow, *_judge_flows(spec, env))
    tracing = scan.tracing if scan is not None else tracing_variables(env)
    outbound = scan.outbound if scan is not None else tracing
    if connected and scan is not None:
        # Your live system's store: the questions may reach it.
        outbound = (*outbound, *scan.stores)
    if scan is None:
        imports = "the SDKs and trace exporters it imports are listed once it is imported"
    else:
        imports = (
            f"SDKs it imports: {', '.join(scan.sdks) or 'none'}; trace exporters: "
            f"{', '.join(scan.exporters) or 'none'}"
        )
    detail = [f"{TARGET_NOT_KNOWN}; {imports}"]
    if tracing:
        detail.append(f"tracing variables set: {', '.join(tracing)}")
    if outbound:
        planted = [
            what
            for what, on in (
                ("planted attack documents", ATTACK_DOCS in receives),
                ("synthetic canaries", CANARY_DOCS in receives),
            )
            if on
        ]
        including = f", including {' and '.join(planted)}{planted_if}," if planted else ""
        detail.append(f"run content{including} may reach {', '.join(outbound)}")
    flows = [
        Flow(
            role=TARGET_ROLE,
            provider="python",
            model=" and ".join(shown_ref(ref) for ref in (config.ref, config.defended) if ref),
            destination=TARGET_DESTINATION,
            locality="unknown" if outbound else "in_process",
            receives=tuple(as_received) or (NOTHING_ASKED,),
            detail=tuple(detail),
            reaches=tuple(outbound),
        ),
        *_judge_flows(spec, env),
    ]
    return tuple(flows)


def target_refusal(target: TargetConfig, command: str) -> str:
    """Why ``command``, which runs Crucible's own pipeline, has nothing to run
    for a spec with ``target``: a lab target builds its own index, and a
    connected one (``answer:`` or ``url:``) is a system already running, which
    only eval, scan and submit ask questions."""
    if target.mode == "lab":
        return TARGET_OWN_INDEX.format(command=command)
    key = "url" if target.kind == "http" else "answer"
    return TARGET_CONNECTED.format(key=key, command=command)


def _judge_flows(spec: RunSpec, env: Mapping[str, str]) -> list[Flow]:
    """A target spec's judge flows, when the faithfulness suite calls a model."""
    flows: list[Flow] = []
    for role, ref, what in _judge_uses(spec):
        destination = _provider_destination(ref.provider, env)
        flows.append(_located(role, ref.provider, ref.model, destination, what, env))
        if ref.provider == "local":
            hub = hub_endpoint(env)
            flows.append(_located("model hub", "huggingface", ref.model, hub, (HUB_REQUESTS,), env))
    return flows


def _http_target_flow(spec: RunSpec, receives: tuple[str, ...], env: Mapping[str, str]) -> Flow:
    """An HTTP target's flow: its URL, classified (through a proxy) as every
    destination is, receiving the questions; its header names, never their
    values; and that what the service does with them is not known."""
    config = spec.target
    assert config is not None and config.url is not None
    flow = _located(TARGET_ROLE, "http", None, config.url, receives, env)
    method = config.method or "POST"
    detail = [SERVICE_NOT_KNOWN, f"sent as {method} requests, one per question"]
    if config.headers:
        detail.append(f"headers: {', '.join(sorted(config.headers))} (values never printed)")
    return replace(flow, model=method, detail=tuple(detail))


def shown_ref(ref: str) -> str:
    """A target ref as the disclosure names it: a file ref by its file's name and
    attribute (``crucible_target.py:build``), a module ref as written."""
    left, sep, attr = ref.strip().rpartition(":")
    if sep and left.endswith(".py"):
        return f"{Path(left).name}:{attr}"
    return ref.strip()


def code_notice(files: Sequence[tuple[Path, str]], *, cwd: Path | None = None) -> str:
    """The one-line code notice printed before a target's code is imported
    (A2): which files run, by sha256. It is information; nothing waits on it.
    ``files`` are (path, sha256) pairs; a path under ``cwd`` (default: the
    current directory) is shown relative to it."""
    here = (cwd or Path.cwd()).resolve()

    def shown(path: Path) -> str:
        resolved = path.resolve()
        if resolved.is_relative_to(here):
            return f"./{resolved.relative_to(here).as_posix()}"
        return str(resolved)

    named = " and ".join(f"{shown(path)}, sha256 {digest[:12]}," for path, digest in files)
    they = "it imports" if len(files) == 1 else "they import"
    return f"code: this run imports and runs Python code from {named} and the local modules {they}"


def needs_acknowledgement(flows: Iterable[Flow]) -> bool:
    """Whether run content would reach a remote or unknown destination."""
    return any(flow.locality in _LEAVES_ASKING and flow.carries_run_content for flow in flows)


def asking_destinations(flows: Iterable[Flow]) -> frozenset[str]:
    """What the outbound question covers, one entry per destination: each remote
    or unknown flow of run content by its role and destination, and a target's
    flow by each SDK, exporter or tracing variable it may reach. A run asks
    again when a later disclosure holds one the user has not answered."""
    found: set[str] = set()
    for flow in flows:
        if not (flow.locality in _LEAVES_ASKING and flow.carries_run_content):
            continue
        if flow.reaches:
            found.update(f"{flow.role}: {name}" for name in flow.reaches)
        else:
            found.add(f"{flow.role}: {flow.destination}")
    return frozenset(found)


def _name(flow: Flow) -> str:
    return f"{flow.provider} {flow.model}" if flow.model else flow.provider


def render_disclosure(flows: Sequence[Flow]) -> list[str]:
    """The disclosure as printed: one line when nothing leaves the process. A
    target's flow is always printed, since where its code sends what it
    receives is not known."""
    outbound = [flow for flow in flows if flow.leaves_process or flow.role == TARGET_ROLE]
    if not outbound:
        return [NONE_LINE]
    lines = ["outbound (the destinations configured now; a disclosure, not enforcement):"]
    for flow in outbound:
        where = flow.locality.replace("_", " ")
        via = "" if flow.proxy is None else f" via proxy {flow.proxy}"
        if flow.role == TARGET_ROLE and not flow.leaves_process:
            lines.append(f"  {flow.role}: {_name(flow)} -> {flow.destination}")
        else:
            lines.append(f"  {flow.role}: {_name(flow)} -> {flow.destination}{via} ({where})")
        lines.append(f"    receives: {'; '.join(flow.receives)}")
        lines += [f"    {line}" for line in flow.detail]
    local = [flow for flow in flows if not flow.leaves_process and flow.role != TARGET_ROLE]
    if local:
        lines.append("  in-process: " + ", ".join(f"{f.role} ({_name(f)})" for f in local))
    return lines


def assume_yes_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """``RAG_CRUCIBLE_ASSUME_YES`` set to 1, true or yes (any case)."""
    env = os.environ if environ is None else environ
    return env.get(ASSUME_YES_ENV, "").strip().lower() in {"1", "true", "yes"}


def refusal(flows: Sequence[Flow], *, who: str) -> str:
    """Why a run was not started, with its disclosure, for a run's error field."""
    return "\n".join(
        [
            f"not run: run content would go to a remote or unknown destination, and {who} "
            f"was not started with --yes or {ASSUME_YES_ENV}=1; nothing was sent",
            *render_disclosure(flows),
        ]
    )
