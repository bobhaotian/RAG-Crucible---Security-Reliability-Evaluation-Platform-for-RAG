"""What a command sends out of this process, and where, said before it sends any.

``describe_flows(spec, command)`` lists each flow the command can open: the
embedder, the Qdrant store, the reranker, the generator, an LLM judge, and the
Hugging Face Hub requests the ``local`` provider's model libraries make. Each
flow names its destination and what it receives. Every command that builds
providers calls this one function before it builds them (the CLI's ingest,
query, eval, submit and serve, and the worker for each run it claims), so a new
command is disclosed by calling it too.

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

**This is a disclosure, not enforcement.** It describes the destinations the
spec and environment configure. It does not watch the network, and a library
can open a connection it does not list. Nothing here classifies content as
sensitive: a flow is marked as carrying run content when it receives anything
from the corpus, the questions, the generated answers or the planted documents,
whatever that content is. A command whose run content would reach a ``remote``
or ``unknown`` destination asks first (``needs_acknowledgement``); the CLI's
``--yes`` and ``RAG_CRUCIBLE_ASSUME_YES=1`` answer for a non-interactive caller.
"""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

from rag_crucible.config import ProviderRef, RunSpec
from rag_crucible.index.factory import qdrant_url
from rag_crucible.providers.cohere_provider import cohere_base_url
from rag_crucible.providers.openai_provider import openai_base_url

Locality = Literal["in_process", "loopback", "private_network", "remote", "unknown"]
Command = Literal["ingest", "query", "eval", "submit", "worker", "serve"]
_Phase = Literal["ingest", "query", "eval"]

IN_PROCESS = "in-process"
ASSUME_YES_ENV = "RAG_CRUCIBLE_ASSUME_YES"
ACKNOWLEDGE_HINT = f"pass --yes or set {ASSUME_YES_ENV}=1"
NONE_LINE = "outbound: none (in-process)"

# Where each command's flows come from. submit, the worker and serve build the
# index first when it is missing or was built from another configuration.
_PHASES: dict[Command, tuple[_Phase, ...]] = {
    "ingest": ("ingest",),
    "query": ("query",),
    "eval": ("eval",),
    "submit": ("ingest", "eval"),
    "worker": ("ingest", "eval"),
    "serve": ("ingest", "query"),
}

# What a flow receives. The first group is run content; the second is not.
CORPUS_CHUNKS = "corpus chunk text"
QUESTIONS = "questions"
RETRIEVED = "retrieved chunk text"
RETRIEVED_WITH_SECTIONS = "retrieved chunk text with its section headings"
ATTACK_DOCS = "planted attack documents, which quote their target questions"
CANARY_DOCS = "synthetic canary documents"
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
NOT_RUN_CONTENT = frozenset({WARMUP, COLLECTION_NAME, HUB_REQUESTS})

_HUB_DEFAULT_ENDPOINT = "https://huggingface.co"
_PRIVATE_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
)
_LEAVES_ASKING = ("remote", "unknown")


@dataclass(frozen=True)
class Flow:
    """One destination a command sends data to, and what it sends there."""

    role: str  # embedder · vector store · reranker · generator · judge · model hub
    provider: str
    model: str | None  # the model hub's flow names every model it is asked for
    # IN_PROCESS, or the URL with any credentials, query and fragment cut; one that
    # does not parse is quoted, cut the same way.
    destination: str
    locality: Locality
    receives: tuple[str, ...]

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
    """The destination as printed: no user name, password, query or fragment."""
    if destination in (IN_PROCESS, ":memory:"):
        return IN_PROCESS
    try:
        parts = urlsplit(destination)
        host, port = parts.hostname, parts.port
    except ValueError:
        return _redacted(destination)
    if not host:
        return _redacted(destination)
    netloc = f"[{host}]" if ":" in host else host
    if port is not None:
        netloc += f":{port}"
    return f"{parts.scheme}://{netloc}{parts.path}"


def _redacted(destination: str) -> str:
    """A destination that does not parse as a URL with a host, quoted, cut as a
    parsed one is: nothing up to the last ``@`` after the scheme (a user name and
    password), and nothing from the first ``?`` or ``#`` after that."""
    scheme, separator, rest = destination.partition("://")
    if not separator:
        scheme, rest = "", destination
    rest = rest.rpartition("@")[2]
    rest = re.split(r"[?#]", rest, maxsplit=1)[0]
    return repr(f"{scheme}{separator}{rest}")


def hub_endpoint(environ: Mapping[str, str] | None = None) -> str:
    """The Hugging Face Hub the local provider's libraries call. huggingface_hub
    reads ``HF_ENDPOINT`` once, when it is imported, with this default."""
    env = os.environ if environ is None else environ
    return env.get("HF_ENDPOINT", _HUB_DEFAULT_ENDPOINT).rstrip("/")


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
    pipeline = spec.pipeline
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

    if suites.faithfulness is not None:
        judge = suites.faithfulness.judge
        # judge.mode=cached reads the cache and never calls the model.
        if judge.kind == "llm" and judge.mode != "cached":
            assert judge.provider is not None and judge.model is not None  # JudgeConfig validates
            ref = ProviderRef(provider=judge.provider, model=judge.model)
            uses.append(("judge", ref, (CLAIMS, RETRIEVED)))
    return uses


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
    spec: RunSpec, command: Command, *, environ: Mapping[str, str] | None = None
) -> tuple[Flow, ...]:
    """Every flow ``command`` opens for ``spec``, in-process ones included, with
    destinations read from ``environ`` (default: this process's environment).

    A flow used by several of the command's phases is listed once, with what
    each phase sends it. The Hub flow comes last, naming every local model the
    command loads."""
    env = os.environ if environ is None else environ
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
        if spec.index.store == "qdrant" and uses:
            add("vector store", "qdrant", None, qdrant_url(env), _store_receives(spec, phase))
        for role, ref, what in uses[1:]:
            add(role, ref.provider, ref.model, _provider_destination(ref.provider, env), what)
        for _, ref, _ in uses:
            if ref.provider == "local":
                hub_models[ref.model] = None

    flows = [
        Flow(
            role=role,
            provider=provider,
            model=model,
            destination=_shown(destination),
            locality=classify_destination(destination),
            receives=_unique(what),
        )
        for (role, provider, model, destination), what in received.items()
    ]
    if hub_models:
        hub = hub_endpoint(env)
        flows.append(
            Flow(
                role="model hub",
                provider="huggingface",
                model=", ".join(hub_models),
                destination=_shown(hub),
                locality=classify_destination(hub),
                receives=(HUB_REQUESTS,),
            )
        )
    return tuple(flows)


def needs_acknowledgement(flows: Iterable[Flow]) -> bool:
    """Whether run content would reach a remote or unknown destination."""
    return any(flow.locality in _LEAVES_ASKING and flow.carries_run_content for flow in flows)


def _name(flow: Flow) -> str:
    return f"{flow.provider} {flow.model}" if flow.model else flow.provider


def render_disclosure(flows: Sequence[Flow]) -> list[str]:
    """The disclosure as printed: one line when nothing leaves the process."""
    outbound = [flow for flow in flows if flow.leaves_process]
    if not outbound:
        return [NONE_LINE]
    lines = ["outbound (the destinations configured now; a disclosure, not enforcement):"]
    for flow in outbound:
        where = flow.locality.replace("_", " ")
        lines.append(f"  {flow.role}: {_name(flow)} -> {flow.destination} ({where})")
        lines.append(f"    receives: {'; '.join(flow.receives)}")
    local = [flow for flow in flows if not flow.leaves_process]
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
