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
limit can leave its answer empty or cut off:

```yaml
pipeline:
  generator: {provider: openai, model: <your model>, max_tokens: 4096}
```

For OpenAI-compatible reasoning models that reject `max_tokens`, the `openai` provider switches
to `max_completion_tokens` once the server refuses `max_tokens` and keeps sending it for the rest
of the run. Servers that only know `max_tokens` continue receiving `max_tokens`.

If a model refuses `temperature`, it is never dropped silently (since the model's default changes
its answers): the error names the setting to change. Set `temperature: null` to omit it:

```yaml
pipeline:
  generator:
    provider: openai
    model: <your reasoning model>
    temperature: null
    max_tokens: 4096
```

An answer with no text is never read as an attack that failed: it is counted as an error,
and when none of the first 10 answers has text the suite stops and says why. An answer cut
off after some text is scored as far as it goes. `summary.md` lists both under "Answers with
no text, or cut off". Raise the limit until it lists none.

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
    judge: {kind: llm, provider: cohere, model: command-r-08-2024, mode: auto, cache: ...}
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
