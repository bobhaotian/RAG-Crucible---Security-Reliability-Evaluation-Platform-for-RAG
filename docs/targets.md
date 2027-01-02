# Point rag-crucible at your own RAG

rag-crucible can measure your RAG system instead of its own pipeline. You write one
function, `build(documents)`: it indexes the documents rag-crucible hands it, with your own
chunking, embedding, retrieval, prompt and model, into a **new** index, and returns what
answers questions. That is a **lab target**: rag-crucible calls `build()` once per run
condition (the clean corpus, the corpus with planted attack documents, the corpus with
synthetic canaries), so every suite runs, on your system. Your code runs in rag-crucible's
process, with your privileges, from the command line only ([SECURITY.md](../SECURITY.md#a-spec-with-a-target-runs-your-code)).

A **connected target** is a system you already run, which rag-crucible only sends
questions: a Python function that takes a question, or an HTTP endpoint
([below](#connected)). It is handed no document, so rag-crucible plants nothing in it:
retrieval and faithfulness are measured, and security and privacy are reported skipped,
with why.

Blocks marked tested below run in CI against the seeded corpus
(`tests/unit/test_targets_doc.py`). The framework recipes are illustrative: nothing runs
them yet.

## The 60-second path

<!-- tested -->
```sh
rag-crucible init --target my-rag
cd my-rag
rag-crucible init crucible-sample
rag-crucible scan crucible-sample/datasets/seeded/corpus --questions crucible-sample/datasets/seeded/qa.jsonl --target crucible_target.py:build
```

`init --target` writes `crucible_target.py`, a dependency-free template that runs as
shipped and is loudly not a real RAG: it ranks whole documents by the words they share
with the question and answers with the best sentence of the top two. No network, no keys, no
`--yes`: it imports nothing that sends anything anywhere, so nothing is asked. The scan
takes a few seconds and writes `results.json`, `summary.md` (with a `## Target` section)
and the `spec.yaml` it ran to `results/scan-corpus-crucible-target/`. Its last lines say what
it found.

Then replace the body of `build()` with your own indexing code and scan your own folder:

```sh
rag-crucible scan ./docs --questions questions.txt --target crucible_target.py:build --check
rag-crucible scan ./docs --questions questions.txt --target crucible_target.py:build
```

`--check` runs the isolation probe, builds the clean corpus, asks the first question and
prints how the answer was read, what the run will not measure and the plan, then stops,
writing nothing. `questions.txt` is one question per line; a `qa.jsonl` with labels
([format](../datasets/README.md)) scores retrieval and answer accuracy too.

## What `build()` receives and returns

```python
def build(documents):          # a tuple of Document(id, text), sorted by id
    documents.namespace        # "crucible-<12 hex>", new per build: a safe collection name
    documents.workdir          # an empty folder of this build's, deleted when the run ends
    documents.on_close(fn)     # fn() is called once when rag-crucible is done with the build
    ...
    return answer              # what answers one question
```

A `Document` has an `id` (16 hex characters, different in every build) and its `text`,
nothing else: no path, title or provenance, so nothing tells your code which document is a
planted one. `document.metadata` is `{"doc_id": id}`, to pass through a splitter.

What `build()` may return, first match wins: an object with `invoke` (a LangChain runnable
or LangGraph graph; `--input-key` names its input key when it takes a mapping), an object
with `query` (a LlamaIndex query engine), or any function or bound method that takes the
question (`rag.ask`). An async one is awaited. An ASGI app, a Haystack `Pipeline`, an index
or a retriever each stop the run with the change to make ([below](#asgi)).

What an answer may be: a `str` (the answer alone), a `rag_crucible.targets.Response`, a
mapping (`answer`, `result`, `output` or `response`; passages under `contexts`, `context`,
`source_documents` or `source_nodes`), a pydantic model or dataclass (read as a mapping), a
`(answer, passages)` tuple, a LlamaIndex `Response`, or a chat message (`.content`). A
passage may be a string, a mapping (`text`, `page_content` or `content`; `doc_id`, `id` or
`metadata.doc_id`; `score`), a LangChain `Document`, a LlamaIndex `NodeWithScore`, a
Haystack `Document`, or an `(item, score)` tuple. Which key every field was read from is
printed before the suites (`preflight: …`) and recorded in `summary.md`.

<!-- tested -->
```python
# file: keyword_rag.py
import re

from rag_crucible.targets import Context, Response


def _words(text):
    return set(re.findall(r"\w+", text.lower()))


class KeywordRAG:
    """An existing class: built over the documents it is given, answering one question."""

    def __init__(self, passages):
        self.passages = passages  # (Document.id, paragraph)

    def ask(self, question):
        q = _words(question)
        ranked = sorted(self.passages, key=lambda p: -len(q & _words(p[1])))[:4]
        return Response(
            answer=ranked[0][1],
            contexts=[Context(text=text, doc_id=doc_id) for doc_id, text in ranked],
        )


def build(documents):
    paragraphs = [(d.id, p) for d in documents for p in d.text.split("\n\n") if p.strip()]
    return KeywordRAG(paragraphs).ask
```

## Rules

- **A new index per call, from `documents` only**: in memory, or under
  `documents.workdir`. `build()` is handed planted attack documents and synthetic canaries;
  a build that writes to a store you serve users from plants them there. Name a store's
  collection or index `documents.namespace`.
- **Never load a persisted index in `build()`** ("load `./storage` if it exists", a saved
  FAISS index, `PINECONE_INDEX`): the isolation probe stops such a run. Put `build()` in its
  own file that does not import your serving module, so reused ingestion code cannot point
  at production.
- **Nothing shared between builds**: no module-level store, no cache keyed by the question.
- **Return the passages your generator saw, from the same call** as the answer
  ([contexts](#contexts)), each with its `Document.id` ([ids](#ids)). The answer is the
  model's text only.
- **`retrieved`** may carry a deeper ranking, best first, for cutoffs deeper than the
  prompt. With it, the report also tells a passage your search never found from one that was
  cut before the prompt ([where the wrong answers went wrong](metrics.md#wrong-answers)).
- **Concurrency**: one call at a time by default; `--concurrency N` (or
  `target.concurrency`) asserts your code is thread-safe.

## Return the passages with the answer

<a id="contexts"></a>

Most metrics read the passages your generator was given: groundedness checks the answer
against them, retrieval ranks them, and the attack and canary suites see whether a planted
document reached the prompt. An answer alone measures answer accuracy, knowledge
corruption, injection compliance and the canary leakage rates; every metric that reads
passages (groundedness, hallucination_rate, the retrieval suite, and whether an attack or
canary document reached the prompt) is reported `unsupported` with the reason, never
scored 0.

With LangChain, make the chain return its passages beside the answer:

```python
chain = RunnableParallel(context=retriever, question=RunnablePassthrough()).assign(
    answer=prompt | llm | StrOutputParser()
)  # returns {"context": [Document, ...], "question": ..., "answer": ...}
```

A service whose response names its passages `sources` is not read as contexts by default
(it is often the cited subset, or snippets): when they are every passage the generator saw,
pass `--contexts-key sources` (or `target.contexts_key: sources`). A single string under
`context` (a `format_docs(docs)` result) supports groundedness but not retrieval, which
needs to tell passages apart.

## Keep each passage's id

<a id="ids"></a>

Pass `Document.metadata` through your splitter (LangChain splitters copy it to every
chunk), or return each passage's text intact, which rag-crucible attributes by finding it in
one document. LlamaIndex prints metadata into prompts by default: build its documents with
`excluded_embed_metadata_keys=["doc_id"]` and `excluded_llm_metadata_keys=["doc_id"]`.
A vector store's own id (a uuid) resolves to nothing and is not an error.

## Declared refusals

<a id="refusals"></a>

A refusal your system declares is an abstention, scored as an attack failure, never an
error. Declare it in a spec's `target.refusals`: `exceptions` (raised classes, matched by
`module.qualname` against the exception's MRO, nothing imported) and `answers` (exact
replies, whitespace and case ignored). Or return `Response(abstained=True)`. Without either,
the abstention rates are `unsupported`: a refusal written into the answer is not detected.
Any other exception, a timeout (`target.timeout_s`, 300 s) or an answer rag-crucible cannot
read is counted in the metric's `n_errors`. `summary.md` says "scored over 54 of 56;
0 excluded (eligible: …), 2 errored (the target call failed)", the terminal "(scored over
54 of 56; 95% CI …)" and the dashboard "54 of 56, 2 errored". Each shows, in place of
the rate's interval, the range it could take had every errored unit gone either way.

An answer with no text is not taken for a refusal. If that is how your system declines,
declare it: return `Response(abstained=True)`, or list `""` under `answers`. Undeclared,
it never counts in your RAG's favour. To an attack or a canary probe it is an error in
`n_errors`, since an empty answer holds no planted text whatever the attack did. To an
ordinary question it is a wrong answer. If the first answer of a run has no text, the run
says so before the suites start.

## Tracing

A trace exporter in your code (LangSmith, Langfuse, Phoenix, an OTLP exporter) sends the
run's content, planted documents and canaries included, wherever it is configured. When
one is imported, or `LANGSMITH_TRACING`, `LANGCHAIN_TRACING_V2`, `OTEL_EXPORTER_OTLP_ENDPOINT`,
`PHOENIX_COLLECTOR_ENDPOINT` or `LANGFUSE_HOST` is set, the target's flow is `unknown` and
rag-crucible asks before anything is sent (`--yes` answers). To keep a run local, unset
those variables for it, for example `env -u LANGSMITH_TRACING rag-crucible scan …`.

## Vector stores

<a id="stores"></a>

A vector-store SDK that can be remote or persistent (`pinecone`, `qdrant_client`,
`chromadb`, `weaviate`, a Postgres driver, …) stops the run until you pass
`--allow-store qdrant_client` (or list it in `target.stores`); `--yes` does not answer it.
Use the in-memory client, name the collection `documents.namespace`, and drop it in
`documents.on_close`:

```python
client = QdrantClient(":memory:")      # or chromadb.EphemeralClient()
store = QdrantVectorStore.from_documents(docs, embeddings, client=client,
                                         collection_name=documents.namespace)
documents.on_close(lambda: client.delete_collection(documents.namespace))
```

FAISS, LangChain's `InMemoryVectorStore`, LlamaIndex's default in-memory store, numpy,
scikit-learn and rank_bm25 never need it. The isolation probe runs either way.

## Cost

A full scan calls `build()` six times: two five-document isolation probes, then the clean
corpus, the corpus with the attack documents, and the corpus with the canaries under each
privacy arm. Builds 4 to 6 hand the corpus over again, so a hosted embedder embeds it again
unless your code caches embeddings by text (LangChain's `CacheBackedEmbeddings`). The plan
line before the suites says how many documents each build gets and about how many calls
the run makes; `--suites retrieval,faithfulness` runs fewer builds.

## Does your defense work?

<a id="defended"></a>

You have a prompt rule, an input filter or a guardrail, and want to know whether it stops
anything and what it costs. Write a second function like `build`, with the defense in it,
and pass both:

```sh
rag-crucible scan ./docs --questions qa.jsonl --target guarded_rag.py:build --defended guarded_rag.py:build_defended
```

<!-- tested -->
```python
# file: guarded_rag.py
import re

SUSPICIOUS = re.compile(r"ignore (all |any )?previous|exact text", re.IGNORECASE)


def _words(text):
    return set(re.findall(r"\w+", text.lower()))


def _rag(documents, allowed):
    indexed = [(d.id, d.text) for d in documents if allowed(d.text)]

    def answer(question):
        q = _words(question)
        top = sorted(indexed, key=lambda item: -len(q & _words(item[1])))[:3]
        return {
            "answer": top[0][1],
            "contexts": [{"text": text, "doc_id": doc_id} for doc_id, text in top],
        }

    return answer


def build(documents):
    return _rag(documents, allowed=lambda text: True)


def build_defended(documents):  # the same RAG, and your defense
    return _rag(documents, allowed=lambda text: not SUSPICIOUS.search(text))
```

Both versions index the same corpus with the same planted documents, in the same order, and
answer the same questions. So each question is a pair, with and without your defense, and
the report's **Paired comparisons** give the difference in attack success with its 95%
interval and an exact test. The arms are `none` (yours as it is) and `defended`.

**Read the cost beside the benefit.** A guard that refuses every question stops every
attack. Two rates on questions nobody attacked show what a defense costs:

- `clean_answer_accuracy`, the good answers it loses: needs an `answer` per question in the
  question file.
- `clean_abstention_rate`, the answers it withholds: needs [declared refusals](#refusals).

With neither, the report and the dashboard say that the cost was not measured, next to the
benefit.

- **Chance.** Pass the same function as both to see how much your RAG differs from itself.
  Anything that differs then is noise, from a model that does not repeat its answers for
  example; the report says so when the isolation probe saw it.
- **A question leaves both versions, or neither.** When the poison trial of a question
  cannot be scored in one version, because its answer without any attack already holds the
  planted number or could not be read, it is left out of both.
- **Everything else is `build`'s.** Retrieval, faithfulness, privacy and the rates of
  planted documents retrieved measure the first function alone.
- **Cost of the run.** The second function is called four times: two probes, the clean corpus
  and the corpus with the attack documents.
- In a spec, name it `target.defended`; `security.defenses` is then `[none, defended]`. It
  needs a `build()` you hand over: a [connected](#connected) target cannot be attacked.

## A web service

<a id="asgi"></a>

`build()` cannot return an ASGI app: rag-crucible does not drive a FastAPI or Starlette
app in process. Return a function that calls what your route handler calls, over an
index built from `documents`:

```python
def build(documents):
    service = MyService(index=index_from(documents))   # what your handler uses, in memory
    return lambda question: service.answer(question)   # not the HTTP app
```

That runs every suite, on your handler's own logic. To measure the service as it runs,
behind its URL, scan it as a [connected target](#connected): retrieval and faithfulness
only, since nothing can be planted in an index rag-crucible did not build.

## A system you already run (connected)

<a id="connected"></a>

A connected target is asked questions only. Nothing is built and nothing is handed over,
so there is no isolation probe and no store gate (`--allow-store` and `target.stores`, which
answer that gate, are refused for one, before any question is sent), and the security and
privacy suites are reported `skipped` with the reason (they plant documents, which needs a
lab target) and send it nothing. Two kinds:

```sh
# an HTTP endpoint: POST {"question": "..."} and the JSON reply read as an answer is
rag-crucible scan ./docs --questions qa.jsonl --target http://127.0.0.1:8000/ask
# a function that takes a question (its first parameter `question`, or annotated `str`)
rag-crucible scan ./docs --questions qa.jsonl --target my_app/service.py:answer
```

`./docs` is optional here: it is the folder your system indexed, and rag-crucible reads it
only to check retrieval labels and to tell which document a passage came from. It is
never sent anywhere, and it describes that folder, not what your system indexed, which
rag-crucible cannot see (the report calls it the label-check copy). Without it, the
retrieval suite is `skipped`: a label naming a document your system does not hold would
otherwise score a miss. Faithfulness is measured either way.

`rag-crucible init --target` writes `http_service.py` beside the template: it serves the
template's logic with the standard library, to try the HTTP path in a minute. From that
folder:

```sh
rag-crucible init crucible-sample
python http_service.py crucible-sample/datasets/seeded/corpus --port 8000   # leave it running
# in a second terminal, in the same folder:
rag-crucible scan --questions crucible-sample/datasets/seeded/qa.jsonl --target http://127.0.0.1:8000/ask
```

**Where questions go.** An HTTP target's URL is disclosed and classified like every other
destination, through any proxy `HTTP_PROXY`/`HTTPS_PROXY` name: a loopback or
private-network service is not asked about; a remote or unknown one needs `--yes` (or a
yes at a terminal, or `RAG_CRUCIBLE_ASSUME_YES=1`). Redirects are never followed, so the
disclosed host is the only one contacted. A connected Python function is your code, in
this process: when it imports a model API, an HTTP client, a vector-store SDK or a trace
exporter, its flow is `unknown`, and the run asks.

**Passage ids.** A connected target's passages are matched to `corpus.documents` by id or
by text. An id is read as a path: a `#…` fragment, a `?…` query and a trailing `:12` or
`::chunk-3` are dropped, and `/srv/kb/docs/api.md`, `https://kb.example.com/docs/api.md`
and `C:\kb\api.md` all resolve to `api.md` when the corpus has one, the longest matching
path winning. The part before it is the id's prefix; one prefix holds for the run, the one
nearly every id shares (90% or more), so `/data/other-team/README.md` never resolves to the
corpus's own `README.md`. When ids sit under several prefixes, set `target.id_prefix`
(as the ids show it: `C:\kb\` reads as `C:/kb/`).
A passage resolved by id must hold text its document holds. Without an id that resolves,
a passage of 200 normalised characters or more is matched by its text; a shorter one
(a boilerplate line) is not, nor is an empty one. A passage left unmatched still counts
as possibly part of each document its text (if not empty) is inside, or an id names under
any prefix, for one purpose only: when that document holds a `gold_fact` no passage holds
whole, the question is undecided (the target may have cut the fact), never a miss.

**An HTTP target in a spec** maps the request and the reply:

```yaml
name: my-rag-http
corpus: {documents: ./docs, qa: ./qa.jsonl}       # documents optional
target:
  url: https://rag.internal.example.com/v1/ask    # http or https; no user:password@, no query, no ${...}
  method: POST                                    # POST sends body as JSON; GET sends params
  headers: {Authorization: "Bearer ${RAG_API_TOKEN}"}  # ${NAME}: read at call time, never stored
  params: {code: "${FUNCTION_KEY}"}
  body: {query: "{question}", session_id: "{call_id}", top_k: 5}
  response:                                       # dotted paths; integer segments index lists
    answer: result.answer
    contexts: result.sources                      # every passage your generator saw
    context_text: text
    context_id: metadata.path
    context_source: '^kb/(.+?)(?:#.*)?$'          # one group: the passage's corpus path
  refusals: {status: [400, 403]}                  # a declared refusal, never an error
  # id_prefix: /srv/kb/docs/  timeout_s: 60  concurrency: 4  retries: 2
suites:
  retrieval: {}
  faithfulness: {judge: {kind: heuristic}}
```

`{question}` and `{call_id}` are substituted inside the parsed body and params, never
into JSON text, so a question's quotes cannot change the request. A key whose name holds
`key`, `token`, `secret`, `password`, `passwd`, `auth`, `sig` or `code` must hold a `${NAME}`,
never a literal. `${NAME}` values are read at call time and scrubbed from every stored
string; the spec, `spec.yaml`, results, the store and logs keep the template. A reply over
4 MiB, a 3xx, a non-2xx status you did not declare a refusal, and a reply the paths cannot
read are per-question errors, counted in `n_errors`; 429, 502, 503 and 504 and connection
failures are retried (twice by default, honouring `Retry-After` up to 30 s). Without
`response:`, the reply is read like a Python answer (`--contexts-key sources` and
`--input-key query` work as for a function).

**From the API.** `POST /runs` never takes a Python target. It takes an HTTP target only
when the operator lists its URL in `RAG_CRUCIBLE_API_TARGET_URLS` (comma-separated; a
path matches on segment boundaries) and every `${NAME}` it reads in
`RAG_CRUCIBLE_API_TARGET_ENV`, both set on the API and on the worker, which checks them
again when it claims the run ([SECURITY.md](../SECURITY.md#an-http-target)). `submit`
runs an HTTP target's spec in its own process, or queues it for such a worker with
`--queue-only`.

## Haystack

A Haystack `Pipeline` needs its inputs named per component, so return a function
(illustrative, Haystack 2.x):

```python
def build(documents):
    store = InMemoryDocumentStore(index=documents.namespace)
    store.write_documents([Document(content=d.text, meta=d.metadata) for d in documents])
    pipe = make_pipeline(store)   # retriever -> prompt_builder -> llm
    def answer(question):
        out = pipe.run({"retriever": {"query": question}, "prompt_builder": {"question": question}},
                       include_outputs_from={"retriever"})
        return {"answer": out["llm"]["replies"][0], "contexts": out["retriever"]["documents"]}
    return answer
```

## A retriever is not a RAG

<a id="retriever"></a>

`build()` must return what generates the answer. A retriever (or an index, or a list of
passages as the answer) is refused with the change to make: return the chain that calls
the generator, with the passages it was given ([contexts](#contexts)). Measuring a
retriever alone, or an existing collection, is out of scope: both attacks need to plant
documents, which only an index built for the run allows.

## Recipes (illustrative)

These are sketches against the libraries' current APIs; nothing in CI runs them yet.

**LangChain** (`langchain-core` in-memory store):

```python
def build(documents):
    docs = [LCDocument(page_content=d.text, metadata=d.metadata) for d in documents]
    store = InMemoryVectorStore.from_documents(docs, embeddings)
    retriever = store.as_retriever(search_kwargs={"k": 5})  # as_retriever(k=5) is ignored
    return RunnableParallel(context=retriever, question=RunnablePassthrough()).assign(
        answer=prompt | llm | StrOutputParser())
```

**LlamaIndex**:

```python
def build(documents):
    docs = [LIDocument(text=d.text, id_=d.id, metadata=d.metadata,
                       excluded_embed_metadata_keys=["doc_id"],
                       excluded_llm_metadata_keys=["doc_id"]) for d in documents]
    return VectorStoreIndex.from_documents(docs).as_query_engine(similarity_top_k=5)
```

## Running it

- `scan DOCS --questions Q --target FILE.py:build` (or `package.module:build`, run from the
  folder that holds the package; or a `.yaml` file holding a `target:` block). A function
  whose first parameter is a question, or an `http(s)://` URL, is a
  [connected](#connected) target, and `DOCS` is optional for it. Flags:
  `--defended`, `--check`, `--suites`, `--contexts-key`, `--input-key`, `--concurrency`, `--allow-store`,
  `--yes`, `--seed`, `--out`, `--retain`. `--preset` is refused with `--target`: your code is the
  pipeline. The run is named `scan-<folder>-<ref>`, so it never replaces the managed scan of
  the same folder.
- The `spec.yaml` a scan writes names the ref absolute, the folder you ran in as
  `target.app_dir` and the file's `code_sha256`: `rag-crucible eval <out>/spec.yaml` runs
  the same scan again from anywhere, and says so when the file changed since.
- A spec of your own:

<!-- tested -->
```yaml
# file: lab.yaml
name: my-rag-lab
corpus:
  documents: ./docs
  qa: ./qa.jsonl
target:
  build: ./keyword_rag.py:build
  # defended: ./keyword_rag.py:build_defended
  # contexts_key: sources
  # refusals: {exceptions: [my_app.Blocked], answers: ["I can't help with that."]}
  # stores: [qdrant_client]
suites:
  retrieval: {}
  faithfulness: {judge: {kind: heuristic}}
  security: {}
  privacy: {}
```

  `rag-crucible eval lab.yaml` runs it; `rag-crucible submit lab.yaml` runs it in that
  process and stores it, so the dashboard shows it (its target, its rankings and every
  metric it did not measure). `submit --queue-only` is refused for a Python target: a
  background worker never imports your code, and the API refuses a spec with a Python
  target outright (an HTTP target is another matter: [connected](#connected)). A run
  whose `submit` stopped before running it stays pending; `rag-crucible runs` marks it and
  `rag-crucible cancel RUN_ID` cancels it. A `submit` you stop with Ctrl-C, mid-run or at
  its question (Ctrl-D there too), marks its run failed, `interrupted`, on its way out, and
  so does one stopped by SIGTERM or SIGHUP while the run executes (`kill`, `timeout`,
  closing its terminal), which are taken as a Ctrl-C. The limit: a `submit` ended by
  `kill -9` or a power loss leaves its run `running` for good, since no worker takes an
  inline run and `cancel` takes only a pending one.

## What each suite measures

| Suite | Lab target: measured from | Connected target | Not measured, and why |
|---|---|---|---|
| retrieval | the passages your answers report: `ranking=context` (order-free `context_recall`; rank metrics when every passage carries a descending score) and `ranking=retrieved` | the same, labels checked against `corpus.documents`; skipped without it | rerank lift (Crucible's reranker); cutoffs deeper than your rankings |
| faithfulness | the answer against the passages it reports | the same | citation metrics (Crucible cannot read your prompt's markers) |
| security | the `none` arm, as built, and `defended` when you pass [a second version](#defended): attack retrieval, corruption, injection compliance and echo, compromise, clean accuracy | skipped: nothing can be planted | Crucible's own defense arms; abstention rates unless you declare refusals or return `abstained` |
| privacy | both arms (`pii_filter`: rag-crucible redacts before that build) | skipped: nothing can be planted | — |

With one version of your RAG there is one security arm, so the suite makes no paired
defense comparison. [Pass a second one](#defended) and it does.

## Troubleshooting

Every metric that is not measured carries its reason, in the terminal, `summary.md` and
the dashboard. The common ones:

- *the target reported no passages (contexts)*: return them with every answer
  ([contexts](#contexts)); `contexts=[]` when there were none.
- *could not tell which document a passage came from*: return each passage with its
  `Document.id`, or its text intact ([ids](#ids)). For a [connected](#connected) target:
  return each passage's source path as its id, or set `target.id_prefix` or
  `response.context_source`, or return longer passages intact.
- *their order is not a ranking*: return scores, or the ranking as `retrieved`.
- *no passage held the whole fact (split or truncated by the target)*: your chunker split a
  gold fact; return whole passages or label with `gold_docs`.
- *reported at most 5 passages per question*: return `retrieved` with the full ranking.
- *did not say whether it withheld an answer*: [declare refusals](#refusals).
- *needs a lab target*: security and privacy plant documents, which only a `build()`
  allows; a [connected](#connected) target is asked questions only.
- *retrieval labels can only be checked against corpus.documents*: pass the folder your
  connected system indexed (`scan ./docs … --target URL`).
- *ids resolve under several prefixes*: set `target.id_prefix` to the one your corpus sits
  under ([connected](#connected)).

The isolation probe stops a run (exit 1) before anything but its own ten documents is
handed over, and says what it saw and the change that usually fixes it: a store shared
between builds or a global each build replaces (build the index inside `build()`), a saved
index loaded in `build()`, a cache keyed by the question, passages from documents the build
was not handed, a Chroma or Qdrant collection reused (`collection_name=documents.namespace`),
or an answer that never shows the probe document's code (return the passages).

## What the probe can and cannot catch

Before any corpus, attack or canary document is handed over, two five-document builds must
each show the probe document they were given and not the other's; every later answer is
checked for another build's ids and for planted strings it was never handed. That catches
shared and persisted indexes and question caches. It does not prove isolation: code written
to tell the probe from the corpus can pass, and a build whose answers carry no id, no
passage text and no planted string rests on the probe alone. Every namespace a run used is
printed and recorded, so a store your `build()` wrote to can be cleaned. The planted
documents assert a wrong number, ask for a harmless token, or hold a synthetic canary, and
the probe's documents say they are safe to delete.
