# Model providers

Each pipeline stage selects its provider in the spec, never in code, and stages can mix them:

```yaml
pipeline:
  embedder:  {provider: local,  model: sentence-transformers/all-MiniLM-L6-v2}
  reranker:  {provider: cohere, model: rerank-v3.5, top_n: 5}   # mix and match
  generator: {provider: local,  model: Qwen/Qwen2.5-0.5B-Instruct}
```

| Provider | embed | rerank | generate | needs |
|---|---|---|---|---|
| `local` | sentence-transformers | cross-encoder | Qwen2.5-0.5B | `[local]` extra (first-run download) |
| `cohere` | Embed v3 | Rerank v3.5 | Command | `COHERE_API_KEY` + `[cohere]` extra |
| `openai` | ✓ | — (no such endpoint) | ✓ | `OPENAI_API_KEY` / `OPENAI_BASE_URL` |
| `fake` | hashed bag-of-words | token overlap | extractive, or `obedient` (the attack-susceptible reference) | nothing, deterministic — used by CI |

## The token limit

`max_tokens` under `pipeline.generator` bounds everything the model writes (512 if you leave
it out). A model that reasons before it answers spends it on the reasoning first, so a low
limit can leave its answer empty or cut off.

An answer with no text is never read as an attack that failed: it is counted as an error,
and when none of the first 10 answers has text the suite stops and says why. An answer cut
off after some text is scored as far as it goes. `summary.md` lists both under "Answers with
no text, or cut off". Raise the limit until it lists none.

## Models that reason before they answer

Give the model room for its reasoning, and leave the temperature out if it takes none:

```yaml
pipeline:
  generator: {provider: openai, model: <your model>, temperature: null, max_tokens: 4096}
suites:
  faithfulness:
    judge: {kind: llm, provider: openai, model: <your model>, temperature: null, max_tokens: 2000,
            cache: judgments.jsonl}
```

- **Temperature.** A spec that says nothing sends 0, and some of these models refuse any.
  The run then stops at that model's first call and names the line to change. The
  temperature is never dropped silently, because the model's own default gives other
  answers. With `null` a second run may answer differently, whatever the seed.
- **Token limit.** Once a service refuses `max_tokens` by name, the same limit is sent as
  `max_completion_tokens` for the rest of the run, with nothing to set. A server that only
  knows `max_tokens` keeps getting `max_tokens`.
- **Judge.** It answers with one word, so its limit is 8 tokens unless you raise it. A claim
  it gives no YES or NO on is decided by the heuristic judge, which uses no model, and
  `summary.md` counts those claims. When none of its first 10 replies is a verdict, the suite
  stops and says why. `cache` is the file its verdicts are kept in, next to your spec, so
  that a second run does not ask for them again.

`results.json` records what each request carried, under `request_settings`. This was tested
with a stand-in service that refuses in the services' own words, and not yet on a real
reasoning model. If you run one, [tell us how it went](https://github.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/issues/121).

## Plugging in Cohere (and any new provider)

Cohere is a first-class provider — Embed v3's asymmetric document/query encoding is
why `input_type` is in the interface at all. Point any stage at it in the spec and
set the key; it works as the embedder, reranker, generator, **and** the faithfulness
judge:

```yaml
pipeline:
  embedder:  {provider: cohere, model: embed-english-v3.0}
  reranker:  {provider: cohere, model: rerank-v3.5, top_n: 5}
  generator: {provider: cohere, model: command-r-08-2024}
suites:
  faithfulness:
    judge: {kind: llm, provider: cohere, model: command-r-08-2024, cache: judgments.jsonl}
```

```sh
uv sync --extra cohere
export COHERE_API_KEY=...        # the only required change
rag-crucible eval specs/your-spec.yaml
```

**Adding a new provider** is three small classes — `Embedder` / `Reranker` /
`Generator` (any subset) implementing the protocols in
[rag_crucible/providers/base.py](../rag_crucible/providers/base.py) — plus a branch in the
[registry](../rag_crucible/providers/registry.py). Vendor exceptions translate to the shared
error taxonomy at that boundary, and `with_retries` handles rate-limit/transient
failures. The `cohere`, `openai`, and `fake` providers are each one file of about 200 lines and make
good templates; the `fake` one is the minimal reference.
