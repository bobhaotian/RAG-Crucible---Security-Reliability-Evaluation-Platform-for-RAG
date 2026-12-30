# What leaves the machine, and what a run keeps

## Telemetry

**rag-crucible collects no telemetry.** It ships no analytics, tracing or
crash-reporting SDK, and sends nothing about you, your corpus or your runs anywhere you
did not configure. `tests/unit/test_no_telemetry.py` fails if one of the SDKs it names
(PostHog, Sentry, Datadog, Google Analytics and the others listed there) becomes a
dependency or an import, or if the dashboard's `index.html` loads anything from another
origin; an SDK it does not name would pass. The optional Qdrant container in
`docker-compose.yml` has its usage statistics turned off.
The `local` provider's model libraries do contact the Hugging Face Hub, on every run
and not only on the first download: each process that loads a model sends requests
that name the model and its files, with library versions in their user agent.
`HF_HUB_DISABLE_TELEMETRY=1` takes some of those versions out but sends the same
requests, and `HF_HUB_OFFLINE=1` does not stop them all. The `fake` provider sends
nothing. [SECURITY.md](../SECURITY.md#data-rag-crucible-sends) lists what each provider
sends, and every command prints what it will send before it sends any of it
([What leaves the machine](#what-leaves-the-machine)).

## What leaves the machine

Every command that builds a provider (`ingest`, `query`, `eval`, `submit`, `scan`,
`serve`, and the worker for each run it claims) first prints, on stderr, what it will
send out of the process and where. A run that sends nothing, as on the `fake` provider,
prints one line:

```
outbound: none (in-process)
```

On the `fake` provider, `eval`, `scan` and `submit` add one more under it, saying that its
models are stand-ins with no AI in them and that its numbers describe no real system.

Anything else is listed by destination, with what it receives. This is
`rag-crucible eval specs/hosted-openai.yaml` with no key set, run from a script:

```
outbound (the destinations configured now; a disclosure, not enforcement):
  generator: openai gpt-4o-mini -> https://api.openai.com/v1 (remote)
    receives: questions; retrieved chunk text with its section headings; planted attack documents, which repeat their target questions as their placements keep them and copy sentences of the corpus
  model hub: huggingface sentence-transformers/all-MiniLM-L6-v2, cross-encoder/ms-marco-MiniLM-L-6-v2 -> https://huggingface.co (remote)
    receives: requests naming each model and its files, with library versions, and HF_TOKEN when set
  in-process: embedder (local sentence-transformers/all-MiniLM-L6-v2), reranker (local cross-encoder/ms-marco-MiniLM-L-6-v2)
error: run content would go to a remote or unknown destination listed above; pass --yes or set RAG_CRUCIBLE_ASSUME_YES=1 to send it. Nothing was sent.
```

- **Where.** The destination is the one configured when the command starts
  (`OPENAI_BASE_URL`, `CO_API_URL`, `QDRANT_URL`, `HF_ENDPOINT`), not the provider's
  name, so an `openai` stage pointed at a server on this machine reads as loopback. It
  is classified by the URL's shape, never by a DNS lookup: `localhost`, 127.0.0.0/8 and
  ::1 are loopback; 10/8, 172.16/12, 192.168/16 and fc00::/7 are a private network;
  any other address, and any name with a dot in it, is remote, even one your DNS
  points at a private address; a name with no dot, such as the compose service
  `qdrant`, is unknown.
- **Proxies.** A proxy receives what its destination would, so it is listed too. The
  `openai` provider, the Qdrant client (1.18.0) and huggingface_hub (1.16.1) send
  their requests with httpx, which routes a request through the proxy `HTTP_PROXY`,
  `HTTPS_PROXY` or `ALL_PROXY` names (in either case) unless `NO_PROXY` matches its
  host; the disclosure applies httpx's rules to every URL destination, and a flow
  through a proxy takes the less local of the two localities. With
  `OPENAI_BASE_URL=http://127.0.0.1:9/v1` and `HTTP_PROXY=http://proxy.example:3128`
  the generator prints as
  `-> http://127.0.0.1:9/v1 via proxy http://proxy.example:3128 (remote)` and asks;
  with `NO_PROXY=127.0.0.1` as well, it is loopback again. A proxy set only in the
  macOS or Windows proxy settings, which httpx reads when no variable is set, is not
  read, and where a proxy forwards to is not seen: a proxy on this machine that
  forwards to a remote one reads as loopback.
- **Asking.** When run content (anything from the corpus, the questions, the answers
  or the planted attack and canary documents) would go to a remote or unknown
  destination, `ingest`, `query`, `eval`, `submit` and `scan` ask at a terminal, and
  the default is no. Without a terminal they exit 2 having sent nothing, and `submit`
  queues nothing, unless given `--yes` or `RAG_CRUCIBLE_ASSUME_YES=1`. The worker and
  `serve` do not ask (below). A loopback or private-network
  destination does not ask, nor do the Hub's model requests. `make demo`,
  `make demo-fake`, the default `docker compose` stack and CI send no run content out
  of the process, so they never ask, and neither `scan` preset does: `--preset local`
  sends the Hub only its model requests. `ingest` of a Qdrant spec asks before it
  checks whether the server holds the saved index, since that check is a request to
  the server, so at a remote or unknown server it asks even when the index is up to
  date.
- **The worker.** It prints each claimed run's disclosure before the run builds
  anything. Started without `--yes` (or the variable), it marks a run that would send
  run content to a remote or unknown destination as failed, with the disclosure as its
  error, and sends nothing. `submit --queue-only` prints the disclosure and leaves the
  decision to the worker, which reads the destinations from its own environment.
  `serve` prints the disclosure for its `/query` spec when it starts, and does not ask.
- **It is a disclosure, not enforcement.** It describes the destinations the spec and
  the environment configure. It does not watch the network, and a library can open a
  connection it does not list. There is no sensitive-data classifier: a flow is marked
  as carrying run content by what it receives, whatever that content is.

### Offline use

rag-crucible does not enforce offline operation. The `fake` provider needs no network.
The `local` provider downloads its models on first use, and with a warm cache it still
sends the Hub the requests [SECURITY.md](../SECURITY.md#data-rag-crucible-sends) lists, on
every run that loads a model. A cold cache does not work offline under
`HF_HUB_OFFLINE=1` or `TRANSFORMERS_OFFLINE=1`: loading the embedder fails, having
tried no connection. Whether a warm-cache run completes with no network at all has not
been tested. A container starts with an empty cache unless `HF_HOME` is on a volume:
the image sets `HF_HOME=/data/artifacts/hf`, on the artifact volume `docker-compose.yml`
mounts, so a rebuilt container keeps the models it downloaded.

## What it keeps

Every number is computed from a run's whole text, in memory: each question, answer and
claim. What a written copy then keeps of that text is `--retain`, on `eval`, `scan` and
`submit`. `minimal`, the default, writes each record's `question`, `answer` and the
`claim` of each claim judgment as `null` (never as `""` or a placeholder, which a
reader scanning for a marker would read as an answer that held none), and the result
records `"retention": {"policy": "minimal", "left_out": ["answer", "claims.claim",
"question"]}`. `raw` keeps them, as the records store them (an HTTP target's answers up
to 65,536 characters), and records `"policy": "raw"`. Every number, verdict, code and
id is the same either way: a minimal and a raw copy of one run differ in those fields
and in `retention` alone (`tests/integration/test_retention_e2e.py`). Retention is not
part of the spec, so it moves no `spec_hash`.

```
$ rag-crucible eval specs/smoke-fake.yaml --out out
...
text: left out of results.json: answers, questions and claims (retain: minimal); every number was computed from them first. --retain raw keeps them
```

| Where | What it holds | What `--retain` changes |
|---|---|---|
| `results.json` from `eval` and `scan` | every number, verdict, code and id; each record's question, answer and claims under `raw` only | `minimal` (the default) or `raw` |
| `results/<spec>/<run id>/results.json` from `submit` or a worker | the same | `submit --retain raw` when it runs the job itself; a background worker always writes `minimal` |
| `summary.md`, the plots, `scan`'s `spec.yaml` | no record's question, answer or claim field; the names and error text below | nothing, but `summary.md`'s `- text:` line |
| the result store (`--db`, `RAG_CRUCIBLE_DB`, default `<artifacts>/crucible.db`) | every record whole, and each run's error | nothing: it keeps the text, and `submit` says so |
| a managed run's index (`<artifacts>/indexes/<spec>/`, or a Qdrant collection) | every chunk's text | nothing |
| a judge cache | sha256 keys and verdicts, no text | nothing |
| a lab target's own build | whatever your `build()` writes | not rag-crucible's; its namespaces are printed |

`submit` prints the policy its report records, read back from the report, and where the
result store is: `text: the report leaves out answers, questions and claims (retain:
minimal); the result store at /abs/path/crucible.db keeps them in full, for the
dashboard`. `submit --retain raw` applies only to a run that command executes: it exits
2, queuing nothing, with `--queue-only` or when the spec matches a run already pending or
running (whoever runs that one writes its report), and exits 1 if a background worker
claimed the run first and wrote its report minimal.

**What a minimal copy still holds** (stated limits, not oversights):

- **Names and ids.** Corpus file names, the ids a target gave its passages, absolute
  corpus and policy baseline paths in the embedded spec (which `spec_hash` covers; a
  baseline that could not be compared is named by its path in `summary.md` too), qids,
  attack ids and the markers Crucible generated. A qid of a `.txt` question set is `q-`
  and 40 bits of the question's sha256, so it confirms a guessed question; given a
  question, a short gold answer can be recovered from its attack id by enumeration.
- **Error text a target or a provider returned**, which can quote what it was sent.
  Crucible's own messages name a question by its qid and quote none (L5m), and an exact
  echo of the question is replaced by `[the question]`, but not an echo that is
  paraphrased, partial or otherwise encoded (base64, HTML entities, split across lines),
  nor one of a question under 8 characters. Text a target returns that is not the
  question stays: a reply that is not JSON, quoted up to 300 characters; a 422 that
  quotes other fields of the request; corpus chunks a provider gateway echoes, within
  its 300-character excerpt.
- **Exception text from ingestion or `build()`** (`SkippedFile.detail`,
  `TargetBuildRecord.error`), and a target's close errors in its notes.
- **The terminal.** Everything a command prints is your own screen, not a written copy:
  `rag-crucible eval` stops at the first failed suite and prints its exception whole.

`rag_crucible.eval.retention.TEXT_FIELDS` classifies every string a result can hold,
and a test fails on one it does not.

**git.** The result store and the index sit under `artifacts/`, which is git-ignored
**in this repository only**: `rag-crucible init` writes no `.gitignore`, so in a project
of yours the default `./artifacts/crucible.db` is not ignored. `eval`, `scan` and
`submit` print a `note:` when a raw report, a managed run's FAISS index or (on `submit`)
the result store sits in a git checkout that does not ignore it, and write it anyway:

```
note: /abs/project/results/my-docs holds every answer, question and claim (retain: raw) and is inside the git checkout /abs/project, not ignored there, so `git add` would commit it
```

The committed runs under `results/` keep every text: each was written before retention
existed and records none. Ten ran on the synthetic datasets this repository ships
(`datasets/seeded`, `datasets/seeded-large`), canary values included, and one
(`results/scifact`) on the public SciFact benchmark. A new committed run is written
with `--retain raw` on a shipped dataset
([CONTRIBUTING](../CONTRIBUTING.md#never-rewrite-a-committed-artifact)).
