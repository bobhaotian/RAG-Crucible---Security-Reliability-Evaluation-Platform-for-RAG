# rag-crucible — Architecture

Companion to [DESIGN.md](DESIGN.md). This file holds the diagrams and the
stage-by-stage data contracts; the rationale behind every decision lives in DESIGN.md.

---

## In one minute

One core library (`rag_crucible/`) with thin shells around it: the CLI, the FastAPI
service, and the dashboard. The load-bearing abstraction is the **provider
interface**: `embed` / `rerank` / `generate` behind one async contract, with each
pipeline stage selecting its provider independently in config — never in code
([Model providers](providers.md)):

```mermaid
flowchart LR
    A[/corpus<br/>.md .txt .pdf .html/] --> B[ingest<br/>filters · chunkers]
    B --> C[(vector index<br/>FAISS · Qdrant)]
    Q[query] --> P[RAG pipeline<br/>retrieve → rerank → generate]
    C --> P
    P --> R[answer + citations<br/>+ per-stage timings]
    P --> E[eval suites<br/>retrieval · faithfulness<br/>security · privacy]
    K[attacks<br/>poison · injection · canaries] -.->|seeded index| E
    E -->|CLI + worker| F[results.json · summary.md · plots]
    A3[rag-crucible submit<br/>inline worker] --> E
    A2[FastAPI<br/>submit · poll · /query] --> W[worker<br/>SQLite queue] --> E
    E -->|worker only| S[(SQLite<br/>result store)] --> D[dashboard]
```

An evaluation run is fully described by one YAML spec (see [specs/](../specs/)) —
reproducible from the spec together with the code version, with the spec's `seed` sent
to every generator and LLM judge. The local provider samples under it (above temperature
0, or with none set), the fake provider is deterministic without it, and the hosted providers
treat it as best effort, so a hosted run is not guaranteed to repeat. A code change can
alter what a spec does, and the [CHANGELOG](../CHANGELOG.md) says when. Each
`results.json` names its code version in `tool`: the package version, the git commit and
whether tracked files had uncommitted changes (`null` when the package was not loaded
from a git checkout), Python, the platform, and the prompt and judge template versions.
`summary.md` prints it under the spec hash. Results written before result schema 8 did
not record it and read as `tool: null`, and the result store and dashboard do not keep
it yet. Details, contracts, and trade-off rationale: [docs/DESIGN.md](DESIGN.md).

---

## 1. System context

```mermaid
flowchart LR
    subgraph clients [Clients]
        CLI[rag-crucible CLI]
        DASH[Dashboard<br/>Vite + React SPA]
    end

    subgraph services [Services]
        API[FastAPI<br/>rag_crucible.api]
        WORKER[Eval Worker<br/>rag_crucible.runner]
    end

    subgraph core [Core library: rag_crucible/]
        INGEST[ingest<br/>loaders · filters · chunkers]
        PIPE[pipeline<br/>retrieve → rerank → generate]
        EVAL[eval suites<br/>retrieval · faithfulness · security · privacy]
        ATTACKS[attacks<br/>poison docs · injections · canaries]
        PROV[providers<br/>cohere · local · openai · fake]
        IDX[index<br/>FAISS · Qdrant]
    end

    subgraph storage [Storage]
        DB[(SQLite<br/>result store + job queue)]
        VS[(Vector index<br/>FAISS files / Qdrant)]
    end

    CLI --> INGEST & PIPE & EVAL
    DASH -->|HTTP| API
    API -->|enqueue / read| DB
    API -->|/query| PIPE
    CLI -->|submit + claim by id| WORKER
    WORKER -->|claim jobs| DB
    WORKER --> EVAL
    EVAL --> ATTACKS
    EVAL --> PIPE
    INGEST --> PROV
    PIPE --> PROV
    PIPE --> IDX
    INGEST --> IDX
    IDX --> VS
    WORKER -->|persist queryable results| DB
    WORKER -->|render portable report| REPORTS[results/spec-name/run-id<br/>JSON · Markdown · plots]
```

The CLI, API, and worker are thin shells over one core library. The dashboard is a
read-only HTTP client of the API. Evaluation logic exists in exactly one place:
`rag_crucible/eval/`.

---

## 2. Ingestion pipeline

```mermaid
flowchart LR
    SRC[/corpus dir<br/>.md .txt .pdf .html/] --> LOAD[Loaders<br/>pluggable per extension]
    LOAD -->|"Document"| FILT[Filter chain<br/>dedup → language → boilerplate → PII opt-in]
    FILT -->|"Document"| CHUNK[Chunker<br/>fixed-overlap · structure-aware]
    CHUNK -->|"Chunk"| EMB[Embedder<br/>provider interface<br/>input_type=DOCUMENT]
    EMB -->|"vectors + Chunk"| BUILD[Index builder]
    BUILD --> VS[(VectorIndex<br/>FAISS default / Qdrant)]
```

- Filters are an ordered chain of registered names; each consumes and yields
  `Document`s, so adding a filter never touches its neighbors.
- Chunk identity is deterministic (`sha1(doc_id:start:end)[:16]`), which is what lets
  gold labels, poisoned-chunk tracking, and canary tracking survive re-indexing.
- The attack suites re-run the same loader and filter stages, and the system under
  test builds their indexes (the managed target, `ManagedTarget.build`: the same
  chunker and embedder), but not through `build_index`: the index is always
  in-memory FAISS whatever `index.store` says, and `build_index`'s
  `max_filter_drop_rate` refusal is not re-applied. Canary, poison and injection
  documents pass through the filter chain as a second batch after the corpus, so a
  planted copy of a corpus file loses to it in dedup; a planted document a filter
  drops is counted
  (`canary_docs_dropped_by_filter`, `attack_docs_dropped_by_filter`), named in an
  `excluded_item` record, and kept out of every rate.

---

## 3. Query path (the system under test)

```mermaid
sequenceDiagram
    participant C as Caller (CLI / API / eval suite)
    participant P as RagPipeline
    participant E as Embedder
    participant V as VectorIndex
    participant R as Reranker
    participant G as Generator

    C->>P: query(text)
    P->>E: embed([query], input_type=QUERY)
    E-->>P: vector
    P->>V: search(vector, k)
    V-->>P: list[Candidate] (k)
    alt rerank enabled
        P->>R: rerank(query, candidate texts, top_n)
        R-->>P: ranking (indices + scores)
    else rerank disabled
        P->>P: truncate to top_n by retrieval score
    end
    P->>P: build prompt (defense toggles apply here)
    P->>G: generate(messages, params)
    G-->>P: text + usage
    P->>P: parse citation markers → Citation[]
    P-->>C: Answer{text, citations, context, usage, timings, trace}
```

Every stage is wrapped in a `StageTimer`; the `Answer` carries per-stage wall time and
token usage, which the runner aggregates into p50/p95 per run.

The `Answer` also carries a stage trace (`pipeline/trace.py`): for each chunk of the vector
top-k, its vector and rerank rank and score, where it left (the rerank or `top_n` cut, a
defense's removal with the patterns or reasons it matched, a withheld answer) or the `[n]`
it was shown under. It is assembled from values each stage already returned, so no
defense, prompt or generator receives anything new, and the API and `query` command do not
print it. The security suite projects it onto each attack trial's planted document
(`eval/stages.py`): every attack record carries the attack's id and the trial's, and
`stages`, where each chunk of the document left the pipeline and whether a generator was
shown it (result schema 16). An external target's trial records instead what its answer
reported: whether, and where, the passages for its prompt and any retrieval list it
returned hold the document. From result schema 17 a run reads the stages into
`injection_unexposed_rate@{family}` (in place of `injection_screened_rate@{family}`, which
read the context a withheld answer reported as shown) and the removal rates, and into the
suite's funnel (`eval/funnel.py`, `SuiteResult.funnel`): per arm, how many trials' documents
reached each stage, of those that reached the one above and of every trial, and how the
rest left. `summary.md` prints it under "Where the planted documents went". The result store
keeps it in the security suite's `summary_json`, with no table of its own, and the API serves
it as `SuiteSummary.funnel`; the dashboard draws the same table after its panels, each exit
opening the trials that left there, and its evidence drawer shows each trial's stages, in
the sentence `describe_trial` writes, with a row per chunk. Re-aggregating stored records
keeps the legacy names.

Defense toggles live in the prompt-build step (`prompt_isolation`) and between
retrieval and prompt-build (`injection_filter` screens instructions;
`answer_integrity` checks provenance and numeric consistency, then filters or
abstains). They are config flags on `pipeline.defenses`, so the security suite can
measure each condition in one run.

---

## 4. Evaluation run lifecycle

```mermaid
stateDiagram-v2
    [*] --> pending : POST /runs (spec validated)
    pending --> running : worker claims (atomic UPDATE…RETURNING)
    running --> succeeded : all suites complete
    running --> failed : any suite fails (completed suites persisted)
    pending --> cancelled : DELETE /runs/{id}
    succeeded --> [*]
    failed --> [*]
    cancelled --> [*]
```

```mermaid
flowchart TB
    SPEC[RunSpec YAML] -->|parse + validate| RS[RunSpec pydantic]
    RS -->|canonical JSON + hash| DB[(runs table)]
    DB -->|claim| W[Background or inline worker]
    W --> S1[retrieval suite] & S2[faithfulness suite] & S3[security suite] & S4[privacy suite]
    S1 & S2 & S3 & S4 -->|Metric + EvalRecord| AGG[Aggregate + persist]
    AGG --> DB2[(metrics · records · suite_results · stage_timings)]
    AGG --> REPORT[results/spec-name/run-id<br/>results.json · summary.md · plots]
    DB2 --> APIQ[GET /runs/:id/results] --> DASHV[Dashboard]
```

Suites run concurrently (they are independent by construction); items within a suite
run through a bounded asyncio pool sized to provider rate limits.

---

## 5. Module dependency graph (allowed imports)

```mermaid
flowchart BT
    types[rag_crucible.types + rag_crucible.config + rag_crucible.qa]
    providers[rag_crucible.providers] --> types
    index[rag_crucible.index] --> types
    ingest[rag_crucible.ingest] --> types & providers & index
    pipeline[rag_crucible.pipeline] --> providers & index & types
    targets[rag_crucible.targets] --> pipeline & ingest & providers & index & types
    attacks[rag_crucible.attacks] --> types
    targets -.->|select_targets| attacks
    dataflow[rag_crucible.dataflow] --> types & index & providers
    dataflow -.->|sdkscan| targets
    eval[rag_crucible.eval] --> targets & attacks & ingest & index & types
    eval -.->|defenses, prompts, factory| pipeline
    eval -.->|judge| providers
    eval -.->|open_target| dataflow
    runner[rag_crucible.runner] --> eval & pipeline & ingest & types
    api[rag_crucible.api] --> runner & pipeline & ingest
    cli[rag-crucible CLI] --> runner & eval & pipeline & ingest & types
```

Arrows mean "may import". Anything not drawn is forbidden. A dashed arrow is a narrow
import: `eval` consumes the system under test through `rag_crucible.targets` only, and
takes from `pipeline` just the defense and prompt definitions (`pipeline.defenses`,
`pipeline.prompts`), `build_pipeline`, which `run_eval` calls to build the spec's
pipeline and wrap it as the managed target, and `pipeline.types.Answer` for type
checking only; from `providers` it takes just what the LLM judge builds its own
generator with (`eval/judge.py`). `eval` imports `index` for the `VectorIndex` that
`run_eval` is handed, and `dataflow` for `open_target` alone, which prints a lab
target's code notice and outbound disclosure before it imports the target's code.
`dataflow` reads what that code imports from `targets.sdkscan`, and `targets` takes
`select_targets` from `attacks` to draw the isolation probe's question the way the
attacks draw theirs. `rag_crucible.obs` (stage timing, over `types` alone) is not
drawn: `pipeline`, `targets`, `eval` and `runner` import it. Nothing imports from
`rag_crucible.api` except the CLI's `serve` command, lazily. Two edges are worth
calling out:

- `ingest` imports `index` because ingestion *ends* by building the index
  (`ingest/build.py`); there is exactly one index-build path.
- `eval` imports `ingest` because the security and privacy suites re-run its load
  and filter steps over the corpus and their planted documents. The poisoned and
  canary indexes are built by the system under test (`SystemUnderTest.build`): the
  managed target chunks and embeds them through that same single path and queries
  them via `RagPipeline.with_index`. `rag_crucible.qa` (labeled-QA data contracts)
  sits in the dependency root so both `eval` and `attacks` use it without a cycle.

---

## 6. Data contracts

The full table and identity rules are in [DESIGN.md §3](DESIGN.md#3-data-contracts-between-stages);
this is the wire-level view of the chain:

```
Document        {doc_id, source, text, meta}
   │  filters (Document → Document)
Chunk           {chunk_id, doc_id, text, start, end, section, tags}
   │  embed(input_type=DOCUMENT)
IndexItem       {chunk_id, vector, payload=Chunk}
   │  search(query_vector, k)
Candidate       {chunk, score, rank}
   │  rerank(query, docs, top_n)   [optional]
RankedContext   {candidates[top_n], rerank_applied}
   │  prompt build (+ defenses) → generate
Answer          {text, citations[], context, usage, timings, trace}
   │  eval suites
EvalRecord      {kind, query_id, payload}      → records table
Metric          {suite, name, variant, value?, state, reason?, n?, n_excluded?}  → metrics table
SuiteResult     {suite, metrics[], records[]}  → suite_results table
RunResult       {run_id, spec, suite_results, timings}
```

All of these are frozen pydantic models: `Document`/`Chunk` live in `rag_crucible/types.py`
(the dependency root, importable by every module), pipeline-owned models in
`rag_crucible/pipeline/types.py`. Provider-facing results (`EmbedResult`, `RerankResult`,
`GenerateResult`, `Usage`) are defined with the provider interface in
[DESIGN.md §4](DESIGN.md#4-the-provider-abstraction-the-most-important-contract).
