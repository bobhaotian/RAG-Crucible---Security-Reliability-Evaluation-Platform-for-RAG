"""Which SDKs a target's code imports, read from ``sys.modules`` (RFC §6.1, as
amended by A2 and A3).

A target's code is imported after the one-line code notice; nothing is parsed
before. Then, after the import and again after the isolation probe's builds,
the modules the process holds are looked up in one fixed table:

- **model APIs** (``openai``, ``anthropic``, ``cohere``, ``mistralai``,
  ``voyageai``, ``google.genai``, ``ollama``, and ``boto3`` and
  ``google.cloud``, which reach Amazon Bedrock and Vertex AI as well as the
  stores below), **trace exporters**
  (``langsmith``, ``langfuse``, ``phoenix``, ``arize``,
  ``opentelemetry.exporter``, ``weave``) and, in the target's own modules
  only, **HTTP clients** (``requests``, ``httpx``, ``aiohttp``,
  ``urllib.request``): run content the target receives may leave the process
  through them, so its flow's locality becomes ``unknown`` and the outbound
  disclosure asks, as B3 asks for any flow that leaves (``--yes``,
  ``RAG_CRUCIBLE_ASSUME_YES=1`` or a yes at a terminal);
- **vector stores** that can be remote or persistent (``pinecone``,
  ``qdrant_client``, ``chromadb``, ``lancedb``, the Postgres drivers, …, the
  LangChain and LlamaIndex integration packages, and the server-backed stores
  of ``langchain_community.vectorstores``): build() is handed planted attack
  documents and synthetic canaries, so such an SDK needs its own
  acknowledgement, ``--allow-store NAME`` or ``target.stores: [NAME]``, which
  ``--yes`` and ``RAG_CRUCIBLE_ASSUME_YES`` never answer. In-process stores
  (FAISS, LangChain's ``InMemoryVectorStore``, LlamaIndex's default
  ``SimpleVectorStore``, numpy, scikit-learn, rank_bm25) are not in the table.
  ``chromadb``, ``qdrant_client`` and ``lancedb`` can run in memory or against
  a server, and which one a build uses is not visible here, so they need it
  too; the gate's message says so. A store SDK does not make the flow
  ``unknown`` on its own: the gate is its acknowledgement. ``boto3`` and
  ``google.cloud`` do, as model APIs, and ``--allow-store`` does not answer
  for them there.

The tracing variables (``LANGSMITH_TRACING``, ``LANGSMITH_TRACING_V2``,
``LANGCHAIN_TRACING``, ``LANGCHAIN_TRACING_V2``, ``OTEL_EXPORTER_OTLP_ENDPOINT``,
``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT``, ``PHOENIX_COLLECTOR_ENDPOINT``,
``LANGFUSE_HOST``) are read from the environment when set to a value other than
empty, ``0``, ``false``, ``no`` or ``off``: each makes the flow ``unknown`` and
is named.

A module is found two ways: it is new in ``sys.modules`` since the snapshot
taken just before the import (what the target's code and its dependencies
imported, lazily inside a framework included), or one of the target's own
modules holds it, or something defined in it, as a global (so a module
rag-crucible or an earlier import had already loaded is still found when the
target's code uses it). A global that is a package counts the table's entries
below it that it holds as submodules: ``import urllib.request`` binds
``urllib``, which holds ``urllib.request``. The target's own modules are the
ref's module and every module its import brought in whose file lies under its
folder or ``app_dir``; one under them that the process held before the import
is not the target's, nor is one named as a table entry (an SDK vendored there,
whose own names are the SDK's). HTTP clients count only the second way: frameworks import
them for their own requests. ``langsmith`` counts the first way only when one
of the four LangSmith tracing variables is set: ``langchain_core`` imports it
whatever the settings, and it sends nothing unless tracing is on.

**This is a heuristic, and a disclosure, not enforcement.** A module imported
under another name, a client built from a module the table does not list, an
HTTP client the target's code imports inside a function (``build()`` included:
only the target's module-level names are read for one), or a
``set_global_handler(...)`` call that loads no exporter module is not found,
nor is LangSmith tracing turned on in code a framework runs. A dependency that
imports another listed SDK it never calls makes the flow ``unknown`` all the
same, and so does ``import urllib.parse`` in the target's own module once
something has loaded ``urllib.request``. It describes what the process holds,
not what the code sends.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Literal

from rag_crucible.targets.refs import CRUCIBLE_DIR, installed_dirs
from rag_crucible.types import StrictModel

Category = Literal["model_api", "store", "exporter", "http_client"]

# AWS's and Google Cloud's SDKs reach hosted models (Amazon Bedrock, Vertex AI)
# as well as stores: each is in both lists.
MODEL_API_STORES = {"boto3": "Amazon Bedrock", "google.cloud": "Vertex AI"}
MODEL_APIS = (
    "openai",
    "anthropic",
    "cohere",
    "mistralai",
    "voyageai",
    "google.genai",
    "ollama",
    *MODEL_API_STORES,
)
# The server-backed stores langchain_community.vectorstores imports lazily, by
# the module that defines each (PGVector, Pinecone, Qdrant, Chroma, Weaviate,
# ElasticsearchStore, OpenSearchVectorSearch, Redis, MongoDBAtlasVectorSearch,
# Milvus, AzureSearch); its FAISS and InMemoryVectorStore are not among them.
_LANGCHAIN_COMMUNITY_STORES = tuple(
    f"langchain_community.vectorstores.{name}"
    for name in (
        "pgvector",
        "pinecone",
        "qdrant",
        "chroma",
        "weaviate",
        "elasticsearch",
        "opensearch_vector_search",
        "redis",
        "mongodb_atlas",
        "milvus",
        "azuresearch",
    )
)
STORES = (
    "pinecone",
    "qdrant_client",
    "weaviate",
    "pymilvus",
    "chromadb",
    "lancedb",
    "psycopg",
    "psycopg2",
    "asyncpg",
    "elasticsearch",
    "opensearchpy",
    "redis",
    "pymongo",
    "turbopuffer",
    "upstash_vector",
    "azure.search",
    "google.cloud",
    "boto3",
    "langchain_postgres",
    "langchain_qdrant",
    "langchain_pinecone",
    "langchain_chroma",
    "langchain_elasticsearch",
    "langchain_weaviate",
    "langchain_mongodb",
    "langchain_milvus",
    "llama_index.vector_stores",
    "haystack_integrations.document_stores",
    *_LANGCHAIN_COMMUNITY_STORES,
)
# Stores that run in memory as well as against a server: which one a build
# uses cannot be read from the modules it imports.
IN_MEMORY_OR_SERVER = {
    "chromadb": "chromadb.EphemeralClient()",
    "qdrant_client": 'QdrantClient(":memory:")',
    "lancedb": "lancedb.connect(documents.workdir)",
}
EXPORTERS = ("langsmith", "langfuse", "phoenix", "arize", "opentelemetry.exporter", "weave")
HTTP_CLIENTS = ("requests", "httpx", "aiohttp", "urllib.request")

# The variables langsmith reads to turn tracing on (``utils.tracing_is_enabled``).
LANGSMITH_VARIABLES = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
)
# Exporters a framework imports whatever the settings, which send only when one
# of these variables turns tracing on: found new in sys.modules alone, they
# count only then.
EXPORTERS_SENDING_ONLY_WHEN_SET = {"langsmith": LANGSMITH_VARIABLES}
TRACING_VARIABLES = (
    *LANGSMITH_VARIABLES,
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
    "PHOENIX_COLLECTOR_ENDPOINT",
    "LANGFUSE_HOST",
)
_FALSE_VALUES = frozenset({"", "0", "false", "no", "off"})
# Where a vector store's server is configured: printed by name when set.
STORE_HOST_VARIABLES = (
    "QDRANT_URL",
    "DATABASE_URL",
    "CHROMA_HOST",
    "ELASTICSEARCH_URL",
    "REDIS_URL",
    "MONGODB_URI",
)
_STORE_HOST_PREFIXES = ("PINECONE_",)

_TABLE: tuple[tuple[Category, tuple[str, ...]], ...] = (
    ("model_api", MODEL_APIS),
    ("store", STORES),
    ("exporter", EXPORTERS),
    ("http_client", HTTP_CLIENTS),
)


class SdkScan(StrictModel):
    """What the target's process holds of the table, each list sorted."""

    model_apis: tuple[str, ...] = ()
    stores: tuple[str, ...] = ()
    exporters: tuple[str, ...] = ()
    http_clients: tuple[str, ...] = ()
    tracing: tuple[str, ...] = ()  # tracing variables set

    @property
    def sdks(self) -> tuple[str, ...]:
        """Every SDK found that can reach another process: model APIs, HTTP
        clients and vector stores, in that order, each once."""
        return tuple(dict.fromkeys((*self.model_apis, *self.http_clients, *self.stores)))

    @property
    def outbound(self) -> tuple[str, ...]:
        """What makes the target's flow ``unknown``: the model APIs, HTTP
        clients and trace exporters found, and the tracing variables set."""
        return (*self.model_apis, *self.http_clients, *self.exporters, *self.tracing)

    def merged(self, later: SdkScan) -> SdkScan:
        """This scan plus what a later one found."""
        return SdkScan(
            model_apis=_union(self.model_apis, later.model_apis),
            stores=_union(self.stores, later.stores),
            exporters=_union(self.exporters, later.exporters),
            http_clients=_union(self.http_clients, later.http_clients),
            tracing=_union(self.tracing, later.tracing),
        )

    def added_since(self, earlier: SdkScan) -> SdkScan:
        """What this scan found that ``earlier`` did not."""
        return SdkScan(
            model_apis=_minus(self.model_apis, earlier.model_apis),
            stores=_minus(self.stores, earlier.stores),
            exporters=_minus(self.exporters, earlier.exporters),
            http_clients=_minus(self.http_clients, earlier.http_clients),
            tracing=_minus(self.tracing, earlier.tracing),
        )


def _union(a: Iterable[str], b: Iterable[str]) -> tuple[str, ...]:
    return tuple(sorted({*a, *b}))


def _minus(a: Iterable[str], b: Iterable[str]) -> tuple[str, ...]:
    gone = set(b)
    return tuple(sorted(x for x in a if x not in gone))


def table_entries(name: str) -> list[tuple[Category, str]]:
    """The table's entries for a module named ``name`` (the entry itself, or a
    submodule of it), one per category it is listed in."""
    hits: list[tuple[Category, str]] = []
    for category, entries in _TABLE:
        for entry in entries:
            if name == entry or name.startswith(entry + "."):
                hits.append((category, entry))
                break
    return hits


def snapshot(modules: Mapping[str, object] | None = None) -> frozenset[str]:
    """The names of the modules the process holds now: taken just before the
    target's import, so that a later scan finds what the import added."""
    return frozenset((sys.modules if modules is None else modules).keys())


def tracing_variables(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The tracing variables set to a value that turns tracing on."""
    env = os.environ if environ is None else environ
    return tuple(
        name for name in TRACING_VARIABLES if env.get(name, "").strip().lower() not in _FALSE_VALUES
    )


def scan_modules(
    before: Collection[str],
    *,
    user_roots: Sequence[Path],
    own: Collection[str] = (),
    modules: Mapping[str, object] | None = None,
    environ: Mapping[str, str] | None = None,
) -> SdkScan:
    """The table's entries the process holds that the target brought in: a
    module new since ``before``, or one a module of the target's own code holds
    as a global. The target's own modules are those named in ``own`` (the
    ref's module, which an earlier import may have loaded already) and those
    new since ``before`` whose file lies under ``user_roots``. ``modules``
    replaces ``sys.modules`` in tests."""
    held = sys.modules if modules is None else modules
    tracing = tracing_variables(environ)
    found: dict[Category, set[str]] = {category: set() for category, _ in _TABLE}
    for name in list(held):
        if name in before:
            continue
        for category, entry in table_entries(name):
            if category == "http_client":
                continue
            gate = EXPORTERS_SENDING_ONLY_WHEN_SET.get(entry) if category == "exporter" else None
            if gate is not None and not set(gate) & set(tracing):
                continue
            found[category].add(entry)
    for module in _own_modules(held, user_roots, before, own):
        for name in _global_module_names(module):
            for category, entry in table_entries(name):
                found[category].add(entry)
    return SdkScan(
        model_apis=tuple(sorted(found["model_api"])),
        stores=tuple(sorted(found["store"])),
        exporters=tuple(sorted(found["exporter"])),
        http_clients=tuple(sorted(found["http_client"])),
        tracing=tracing,
    )


def _own_modules(
    held: Mapping[str, object],
    roots: Sequence[Path],
    before: Collection[str],
    named: Collection[str],
) -> list[ModuleType]:
    """The target's own modules: those ``named``, and those its import brought
    in (absent from ``before``) whose files lie under ``roots``, outside
    rag-crucible, the standard library and installed packages, and that are
    not themselves an SDK of the table."""
    resolved = [Path(root).resolve() for root in roots]
    excluded = installed_dirs()
    own: list[ModuleType] = []
    for name, module in list(held.items()):
        if not isinstance(module, ModuleType):
            continue
        if name in named:
            own.append(module)
            continue
        if name in before or table_entries(name):
            continue
        file = getattr(module, "__file__", None)
        if not isinstance(file, str):
            continue
        path = Path(file).resolve()
        if path.is_relative_to(CRUCIBLE_DIR) or any(path.is_relative_to(d) for d in excluded):
            continue
        if "site-packages" in path.parts or "dist-packages" in path.parts:
            continue
        if any(path.is_relative_to(root) for root in resolved):
            own.append(module)
    return own


def _global_module_names(module: ModuleType) -> list[str]:
    """The module each global of ``module`` is, or was defined in, and the
    table's entries a package among them holds as submodules."""
    names: list[str] = []
    for value in list(vars(module).values()):
        if isinstance(value, ModuleType):
            names.append(value.__name__)
            names += _submodules_held(value)
            continue
        try:
            defined_in = getattr(value, "__module__", None)
        except Exception:  # a proxy object whose attribute access raises
            continue
        if isinstance(defined_in, str):
            names.append(defined_in)
    return names


def _submodules_held(package: ModuleType) -> list[str]:
    """The table's entries below ``package`` that it holds as submodules, read
    from its namespace (no attribute hook runs): ``import urllib.request``
    binds ``urllib``, which then holds ``request``."""
    prefix = f"{package.__name__}."
    held: list[str] = []
    for _, entries in _TABLE:
        for entry in entries:
            if not entry.startswith(prefix):
                continue
            node: object = package
            for part in entry[len(prefix) :].split("."):
                namespace = getattr(node, "__dict__", None)
                node = namespace.get(part) if isinstance(namespace, dict) else None
            if isinstance(node, ModuleType):
                held.append(entry)
    return held


# ------------------------------------------------------------------ the store gate


def unacknowledged_stores(scan: SdkScan, acknowledged: Collection[str]) -> tuple[str, ...]:
    """The stores found that neither ``--allow-store`` nor ``target.stores`` names."""
    allowed = {name.strip() for name in acknowledged}
    return tuple(store for store in scan.stores if store not in allowed)


def store_host_variables(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The store-server variables that are set, by name (never their values)."""
    env = os.environ if environ is None else environ
    named = [name for name in STORE_HOST_VARIABLES if env.get(name)]
    named += sorted(name for name in env if name.startswith(_STORE_HOST_PREFIXES) and env.get(name))
    return tuple(named)


def store_gate_message(
    stores: Sequence[str],
    environ: Mapping[str, str] | None = None,
    *,
    receives: str,
    handed: str,
) -> str:
    """Why the run stops for a store SDK that no acknowledgement names, and
    how to pass it (RFC §6.1, A2). ``receives`` is what build() is called with
    under the suites selected; ``handed``, what it was handed before the run
    stopped (nothing, or the isolation probe's documents)."""
    hosts = store_host_variables(environ)
    seen = ", ".join(stores) + "".join(f"; {name} is set" for name in hosts)
    flag = ",".join(stores)
    lines = [
        f"your code can reach a vector store ({seen}). build() is called with {receives}; it "
        "must write only to a new in-memory or namespaced index (documents.namespace), never "
        f"to a store you serve from. {handed[:1].upper()}{handed[1:]}. If it does write only "
        f"there, re-run with --allow-store {flag} (or list "
        f"{'them' if len(stores) > 1 else 'it'} under target.stores in the spec); --yes and "
        "RAG_CRUCIBLE_ASSUME_YES do not answer this, and the isolation probe still runs "
        "before anything else is handed over"
    ]
    for store in stores:
        if store in MODEL_API_STORES:
            lines.append(
                f"{store} is a model API client as well ({MODEL_API_STORES[store]}): run "
                "content sent to a model through it is asked about as any that leaves "
                f"(--yes); --allow-store {store} does not answer for it"
            )
    either = [store for store in stores if store in IN_MEMORY_OR_SERVER]
    for store in either:
        lines.append(
            f"{store} runs in memory ({IN_MEMORY_OR_SERVER[store]}) as well as against a "
            f"server, and which one your build() uses cannot be told from its imports: an "
            f"in-memory build passes --allow-store {store} once"
        )
    return "; ".join(lines)
