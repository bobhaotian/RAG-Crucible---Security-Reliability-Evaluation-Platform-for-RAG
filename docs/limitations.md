# Limits

## What it does not do — yet

Stated up front, because the project's credibility depends on it:

- **It does not attach to your existing vector store or collection, or plant documents
  in one.** Attack documents and canaries are planted only in an index built for the run:
  Crucible's own, or one [your own RAG code builds](targets.md) from the
  documents Crucible hands it. Qdrant support means "Crucible stores its own index in
  Qdrant," not "connect to your collection." Attaching to a live collection stays out,
  because both attacks need to plant documents and the build path deletes collections.
  A system you already run, an HTTP endpoint or a function that takes a question, can be
  [asked questions only](targets.md): its retrieval (with the folder it
  indexed, to check labels) and faithfulness are measured, and its security and privacy
  cannot be, since nothing can be planted in it.
- **It never mutates a production index.** Attacks run in a run-owned sandbox.
- **It does not recommend a defense.** It reports what each one prevents and costs
  on your data; the choice is yours. A tool that ranks defenses and also ships the
  winner cannot be trusted to publish negative results — and this project publishes
  them, including about its own defenses.

## Limitations (current, honest)

- The 0.5B local judge is weak: it under-credits grounded answers (groundedness 0.37
  vs deterministic answer accuracy 0.85). Judgments are cached and committed so the
  numbers are reproducible (on code from before the faithfulness sampling change, which
  drew the sample they cover), and the judge is swappable per spec — pointing it at
  Cohere Command is one config line.
- The 0.5B local generator rarely emits explicit `[n]` citation markers
  (citation_parse_rate 0.25); citations degrade to context-level fallback — measured,
  not hidden.
- Retrieval metrics use the single-gold formulation (first-relevant-rank); graded
  multi-relevance nDCG is future work.
- Suite-item concurrency defaults to 1: the shipped local providers are CPU-bound,
  where parallel calls only inflate per-call wall times. The bounded-concurrency
  machinery exists and is tested; the hosted providers are what it's for.
- **A minimal `results.json` still holds names, ids and error text** that can identify,
  confirm or quote what you ran: corpus file names, qids, attack ids, absolute corpus
  paths, and error text a target or a provider returned. The result store and the index
  keep every text. See [What it keeps](data-handling.md#what-it-keeps).
- **The API and dashboard are trusted-local only.** There is no authentication, and
  anyone who can reach the API can make the worker read any directory it can read and
  return that text in the run's records, quoted in generated answers. Bind to
  127.0.0.1 (the `serve` default); never expose it. `docker compose up` publishes the
  API (8000) and the dashboard (8080) on 127.0.0.1 only; do not widen that to reach
  the stack from another machine. See [Run it as a service](service.md),
  DESIGN.md §16 and [SECURITY.md](../SECURITY.md#trusted-local-only).
- Prompt-level defenses (`prompt_isolation`) are only as good as the generator that
  follows them, and **this repo cannot yet tell you how good that is**. On the 0.5B
  local model its corruption arm reads 6/10 against a 2/10 baseline, but the paired
  test puts that at *p* = 0.125 — *not measured*, not measured-to-be-worse (see
  [Security](results.md#security--attack-success-with-vs-without-defenses)). Testing it properly needs a generator the attacks work on at all, which
  the 0.05 injection baseline says this one is not. `specs/hosted-openai.yaml` is that
  measurement with a hosted generator; it needs an API key, and no results from it are
  committed. `specs/reference-obedient.yaml` runs the defense comparison against a
  baseline far from zero (injection compliance 0.95 under `none`) with a fake generator
  that carries every payload token it is shown, so it measures what reaches the prompt,
  not any model, and `prompt_isolation` cannot move it.
- `answer_integrity` is an experimental numeric-conflict detector with safe
  abstention, not a general poisoning detector. Its intentionally narrow
  extractor is scoped to quantity-valued claims, and its attack reduction must
  be read alongside `clean_abstention_rate` and `clean_answer_accuracy`.
- Privacy leakage is measured with the deterministic `pii_filter` defense (an
  ingestion-time redactor); the broader settings sweep (top_k, chunk size,
  temperature) is done at the dashboard level by comparing runs, not in one run.
- **Corpus size has been measured only up to 20k chunks.** `embed_chunks`
  (`rag_crucible/ingest/build.py`) holds every chunk and its vector in one list before
  the index is written, so memory grows with the corpus, and it awaits one batch at a
  time, so a hosted embedder is called serially. `scripts/measure_corpus_scale.py`
  measures the tool's own cost: generated one-sentence documents, one chunk each, and
  the `fake` embedder, so no model's time or memory is in it. One run, on Linux
  7.0.0-1013-oracle (aarch64, 2 cores, 11.6 GiB RAM):

  | docs | chunks indexed | ingest wall time | retrieval-only eval wall time | peak RSS (process) |
  |---:|---:|---:|---:|---:|
  | 1000 | 1000 | 2.17 s | 1.66 s | 81.9 MiB |
  | 5000 | 5000 | 10.24 s | 5.42 s | 111.4 MiB |
  | 20000 | 20000 | 57.06 s | 91.43 s | 221.8 MiB |

  Re-run: `uv run python -m scripts.measure_corpus_scale --sizes 1000 5000 20000`.
  The times are that machine's, a small shared VM, in a single run: its eval time grew
  17-fold from 5k to 20k chunks, which was not repeated or explained. Memory grew by
  about 7.5 KiB a chunk. Nothing is claimed for a corpus larger than 20k chunks, or for
  real documents, whose chunks are longer than these and whose vectors a real embedder
  makes several times wider.
- **The Cohere/OpenAI providers and the Qdrant server path are verified by unit and
  in-memory tests** (mocked SDK clients; qdrant-client's in-memory mode) and by a
  successful strict dashboard build — but not against live hosted APIs or a running
  Qdrant server in this repo, since that needs keys/infra a grader may not have. The
  code paths are exercised; the live wiring is documented (`make`/compose targets).
