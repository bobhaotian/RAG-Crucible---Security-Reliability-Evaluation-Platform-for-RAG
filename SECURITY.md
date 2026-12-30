# Security policy

rag-crucible finds weaknesses in RAG pipelines. That puts two kinds of report in
front of you, and they go to different places:

- **A vulnerability in rag-crucible itself:** report it privately to this project
  (below).
- **A vulnerability that rag-crucible revealed in someone else's model, defense,
  vector store or product:** report it to that vendor, not here. See
  [Findings about third parties](#findings-about-third-parties).

## Supported versions

The latest release on [PyPI](https://pypi.org/project/rag-crucible/) is the supported one.
Security fixes land on `main` only, and there are no maintained release branches, so a fix
reaches PyPI only in a later release, and an older one is not patched.

## Reporting a vulnerability in rag-crucible

Use GitHub's private vulnerability reporting: open the repository's **Security** tab
and choose **Report a vulnerability**, or go to
<https://github.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/security/advisories/new>.
Please do not open a public issue, pull request or discussion for it.

If there is no **Report a vulnerability** button, private reporting is switched off
for the repository. Then start a
[discussion](https://github.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/discussions/new/choose)
titled "Security contact request" that says only that you have a report, with no
details: no affected component, no proof of concept. The maintainer will reply with a
private way to send it.

Include what you ran (spec, command, and the commit or `rag-crucible version`), what
happened, and what you expected.
This is a one-maintainer project, so responses are best effort. A fix and its
advisory will credit you unless you ask otherwise.

### In scope

The code in this repository: the `rag_crucible` package (CLI, ingestion, index,
pipeline, suites, result store, worker and API), the dashboard, the scripts, the
Dockerfiles and `docker-compose.yml`. For example:

- a corpus document, spec or result file that makes rag-crucible run code, read or
  write files outside what the spec names, or crash the worker for every later run;
- corpus or answer text that runs script in the dashboard (it renders text an attacker
  planted on purpose, so this matters);
- a credential, such as a provider API key, written to a result, a log, the store or
  an API response;
- a default that exposes the service beyond the local machine (see below).

### Not a vulnerability here

- **The API has no authentication. This is by design, for now:** see
  [Trusted-local only](#trusted-local-only).
- **A bypass of one of this repository's own defenses** (`injection_filter`,
  `prompt_isolation`, `pii_filter`, `answer_integrity`). They are research baselines,
  and their weaknesses are measurement results the project publishes. The README's
  "What it found about its own defenses" lists some. Open a normal issue, or better, a
  pull request with a spec that measures the bypass.
- **The "secrets" in `results/`, test fixtures and the documents a run plants.** Every
  API key, email address and phone number the privacy suite generates is a synthetic
  canary. Since `canary-v2` a key is 32 letters and digits with no prefix, an email
  address is at `example.com`, `example.net` or `example.org` (reserved by RFC 2606) and
  a phone number is in `+1-NXX-555-0100` to `-0199` (set aside for fiction); the runs
  committed under `results/` hold the older `sk-canary-…`, `…@example-corp.test` and
  `+1-555-…` forms. A secret scanner may flag either key shape (whether one flags a
  32-character key with no prefix has not been checked); none of them is a real
  credential.
- **The `pii` filter redacting text in your corpus that is not PII.** The `pii` ingest
  filter and the `pii_filter` arm redact email addresses, phone numbers written like
  `+1-415-555-0137`, keys with a vendor's `sk-` prefix and, since `canary-v2`, any run of
  24 or more letters and digits that holds a digit, a capital and a lower-case letter, so
  a base64 blob or a long mixed-case id in your corpus is redacted too. It redacts
  nothing in either shipped corpus.
- **A vulnerability in a dependency** (pypdf, BeautifulSoup, FastAPI, faiss, a model
  library, and so on). Report it upstream. If the way rag-crucible uses it makes it
  exploitable, that part is in scope.

## Trusted-local only

The API, the worker and the dashboard are for a machine and a network you trust.
There is no authentication, and:

- anyone who can reach the API can submit a spec that makes the worker index any
  directory the worker can read. The run's records then return the generated answers,
  which can quote that text;
- a submitted spec's `policy.baseline.result` can name any file the API's process can
  read, and the 422 for a `policy.baseline.sha256` that does not match says whether the
  file exists and gives the first twelve hex digits of its SHA-256: enough to confirm a
  guess at what a short file holds. The worker that runs the spec reads the file too, and
  its report under `results/` says whether it is a result and, if so, the value of each
  metric the policy compares; no API response carries that;
- a submitted spec can make the worker call any hosted provider whose key the worker
  holds, at your cost.

`rag-crucible serve` binds to `127.0.0.1` by default. Keep it there, and never put the
API on a public or shared network. `docker compose up` publishes the API on port 8000
and the dashboard on port 8080, and the optional Qdrant server (`--profile qdrant`) on
port 6333 with no API key, all on the host's loopback interface (`127.0.0.1`) only;
`tests/unit/test_compose.py` fails if a published port loses that prefix. Do not widen
them to reach the stack from another machine. Anyone on the host can still reach
them, so run the stack only on a machine you trust. Authentication, an
allowlist of corpus roots and providers, quotas and a sandboxed worker are planned
before any hosted or multi-user use ([docs/ROADMAP.md](docs/ROADMAP.md)).

## A spec with a target runs your code

A spec with a Python target (`target.build`, your own RAG, or `target.answer`, a
connected function) runs Python code with your privileges: `rag-crucible eval`,
`scan --target` and `submit` import the file it names, in their own process, and call its
`build()` with the corpus, the planted attack documents and the synthetic canaries (a
connected function is called with the questions only). It is accepted from the command
line only: the API refuses such a spec whatever it names (`POST /runs` answers 422 before
anything reads it), and
`submit` runs it inline, in the process that submitted it, never queued for a background
worker: the store marks the run inline-only, no worker claims it, and a worker that is
handed one fails it without importing anything. Naming the target in your own spec,
or on your own command line, is your consent to run it, so there is no acknowledgement
prompt; before the import, rag-crucible prints a one-line code notice naming each file it
imports and its sha256, as information, and does not wait on it. Run a spec someone else
wrote only if you would run its target's code yourself. A stored target run keeps what it
recorded of the target (its ref, the digests of its code files, the namespaces its builds
used) in the result store, which the API serves to anyone who can reach it: the API is
trusted-local only ([above](#trusted-local-only)).

What `eval` checks before it hands that code anything planted, and what it cannot:

- **The SDKs the code imports**, read from the modules the process holds after the
  import and again after the isolation probe's builds. A vector-store SDK that can be
  remote or persistent (`pinecone`, `qdrant_client`, `chromadb`, a Postgres driver, …)
  needs `--allow-store NAME` or `target.stores: [NAME]`, which `--yes` and
  `RAG_CRUCIBLE_ASSUME_YES=1` do not answer: build() is handed planted attack documents
  and canaries, and must write them only to a new in-memory or namespaced index. A model
  API (`boto3` and `google.cloud` among them, which are stores too), an HTTP client in
  your own modules, a trace exporter or a tracing variable that is set makes the target's
  flow `unknown`, and `eval` asks as for any flow that leaves.
- **The isolation probe**: two tiny builds, before any corpus, attack or canary document
  is handed over, must each show the probe document they were handed and not the other's.
  Both are built before either is asked, as a run builds one corpus before an earlier
  one is asked. A store shared between builds, a global or a fixed path each build
  replaces (read on every question or loaded on the first), a cache keyed by the
  question or a saved index loaded in build() stops the run there; so does a build whose
  answers never show the probe's code, since nothing could then be checked. Every
  response of every later build is checked too.
- **None of this is a sandbox.** The code runs with your privileges and can open any
  connection; the SDK scan is a heuristic and the disclosure is not enforcement.

A connected Python function is handed no document, so no probe runs and no store gate
applies: it is your live system, and a vector store it imports counts as a destination
its questions may reach, which makes its flow `unknown` and asks.

## An HTTP target

An HTTP target (`target.url`, or `scan --target https://…`) runs no code in rag-crucible's
process: it is sent one JSON request per question, and nothing else (no document is
planted in it, so its security and privacy suites are skipped). Its URL is disclosed and
classified like every destination, through any proxy the environment names: a remote or
unknown one needs `--yes`, a loopback or private-network one does not. From the command
line it is not allowlisted: it is your machine and your URL.

- **Through the API** it is accepted only when the operator lists its URL in
  `RAG_CRUCIBLE_API_TARGET_URLS` (comma-separated URLs; scheme, host and port must match,
  and the path by prefix on segment boundaries, so `/v1` admits `/v1/ask` and not
  `/v1admin`), and every `${NAME}` its request reads in `RAG_CRUCIBLE_API_TARGET_ENV`, so a
  client cannot template the server's own `${OPENAI_API_KEY}` into a request bound for an
  allowed host. Set both on the API and on the worker: the worker checks them again, from
  its own environment, when it claims the run, and fails it unsent otherwise. Without
  them the API answers 422.
- **URLs** are normalised before they are compared (scheme and host lowercased, a
  trailing dot dropped, the default port made explicit). User info, a query string,
  `${…}`, a backslash, a `.` or `..` path segment and a percent-encoded `.`, `/` or `\`
  are refused. Redirects are never followed, so the disclosed host is the only one
  contacted. The header names `Host`, `Content-Length`, `Transfer-Encoding`, `Connection`,
  `TE`, `Upgrade` and `Proxy-*` are refused.
- **Bounds.** A reply over 4 MiB, at any stage of decoding, is an error and is never held
  whole; a stored answer is cut at 64 KiB and the claims read from it at 64 KiB
  together, so a record holds at most 128 KiB of them (both are scored whole first), a
  passage's id and the prefix ids resolved under at 1 KiB, and no passage's text is stored.
- **Secrets.** `${NAME}` is read at call time in header values, query parameters and body
  strings; a key named like a credential must hold one, never a literal. Each value is
  scrubbed (as written, URL-encoded and JSON-escaped) from every stored string, error and
  httpx/httpcore log line; the spec, the results, the store and the logs keep the
  template.
- **The limits.** DNS rebinding is not defended against: the allowlist is an operator's
  string match, and the API is trusted-local ([above](#trusted-local-only)). An IPv4
  address in a short or hexadecimal form (`127.1`) is compared and classified as the name
  it is written as. Scrubbing finds exact, URL-encoded and JSON-escaped values only, not
  base64 or a value split across lines.

## Findings about third parties

Running rag-crucible against a hosted model, a third-party defense or guardrail, a
vector store, or a vendor's RAG product can reveal a vulnerability in that product.
Such a finding is the vendor's to fix, so:

- **Report it to the vendor**, through its own security contact or disclosure
  program. Do not report it to this repository, publicly or privately; we cannot fix
  it, and an issue here would disclose it.
- **Name no vendor in public before disclosure.** A result, issue, pull request,
  discussion or write-up that shows a specific third-party product failing does not
  name the product until its vendor has been told and has had a reasonable time to
  respond. Agree the window with the vendor; 90 days is a common default. Until
  then, describe it generically ("a hosted 8B instruct model", "a commercial
  guardrail").
- **The project holds itself to the same rule.** Results published in this repository
  name no third-party product with an undisclosed vulnerability.

A benchmark measurement of a known, generic weakness class on the project's own seeded
attacks is not an undisclosed vulnerability. That an open model sometimes follows
instructions injected into a retrieved document is an example. Such measurements are
published with the model named, as this project's Qwen2.5-0.5B numbers are. When you are
unsure which side a finding is on, treat it as a vulnerability and tell the vendor
first.

## Data rag-crucible sends

rag-crucible collects no telemetry. What leaves the machine depends on the provider:

- **`fake`:** nothing.
- **`local`:** requests to the Hugging Face Hub, on every run and not only on the
  first download. Each process that loads a local model sends them when it loads it,
  and `ingest`, `query`, `eval`, `scan`, `submit`, `serve` and the worker all can. They are
  GET and HEAD requests with no body. Their URLs name the model repository and its
  files. Their user agent carries the Python, `huggingface_hub`, `transformers` and
  torch versions and a random session id, and when `HF_TOKEN` is set they carry that
  token. `HF_HUB_DISABLE_TELEMETRY=1` takes torch's version out of most of them but
  sends the same requests. `HF_HUB_OFFLINE=1` does not stop them all: with
  sentence-transformers 5.5.1, transformers 5.11.0 and huggingface_hub 1.16.1,
  loading the cached embedder still tried 6 of its 14. rag-crucible sets neither
  variable and never passes `local_files_only`.
  With an empty cache, `HF_HUB_OFFLINE=1` or `TRANSFORMERS_OFFLINE=1` does not
  download anything: loading fails. With the same versions and every connection
  blocked, loading the embedder from an empty `HF_HOME` under either raised `OSError`
  and tried no connection.
- **A hosted provider** (`cohere` and whatever server `CO_API_URL` points at, or
  `openai` and whatever server `OPENAI_BASE_URL` points at) receives what its stage
  needs: corpus chunk text, questions, the section headings of the chunks a generator
  is given, and, for a judge, the claims from generated answers with the chunks they
  are checked against. That includes the planted attack documents and the synthetic
  canaries. No provider is sent a chunk's source path. Use a hosted provider on your
  own corpus only if you may send that corpus to it.
- **A Qdrant server** (`index.store: qdrant`, at `QDRANT_URL`) holds every corpus chunk
  with its source path, section, offsets, tags and provenance, and its vector, and is
  sent each question's vector.
- **A target** (a spec with `target.build`): your own code receives, in this process,
  the corpus document text, the planted attack documents, the synthetic canaries and the
  questions. Where it sends them is not known to rag-crucible: the disclosure says so, and
  lists the SDKs and trace exporters the code imports ([above](#a-spec-with-a-target-runs-your-code)).

Every command that builds a provider prints these flows for its spec before it sends
anything, with each destination's locality ([What leaves the machine](docs/data-handling.md#what-leaves-the-machine)).
`ingest`, `query`, `eval`, `submit` and `scan` then ask before run content goes to a
remote or unknown destination, and `--yes` or `RAG_CRUCIBLE_ASSUME_YES=1` answer for a
script.
The worker does not ask: started without either, it fails such a run unsent. `serve`
does not ask either: it prints its `/query` spec's flows when it starts, and `/query`
then sends that spec's run content wherever they go. **That is a disclosure, not
enforcement.** It describes the destinations the spec and the environment configure,
classified by their shape without a DNS lookup. It does not watch the network, a
library can open a connection it does not list, and nothing classifies content as
sensitive.

A proxy receives what it forwards. When `HTTP_PROXY`, `HTTPS_PROXY` or `ALL_PROXY`
(in either case) names one and `NO_PROXY` does not exempt the host, httpx, which the
`openai` provider, the Qdrant client (1.18.0) and huggingface_hub (1.16.1) use,
sends the request through it, so the disclosure lists the proxy beside the
destination, by httpx's rules, and classifies the flow as the less local of the
two: a loopback `OPENAI_BASE_URL` behind a remote proxy asks. A proxy set only in
the macOS or Windows proxy settings, which httpx reads when no variable is set, is
not read, and what a proxy forwards to is not seen, so a local proxy that forwards to
a remote one reads as local.

## Data rag-crucible keeps

Every number is computed from a run's whole text in memory. What a written
`results.json` keeps of it is `--retain` (`eval`, `scan`, `submit`): `minimal`, the
default, writes each record's question, answer and claims as `null` and records
`"retention": {"policy": "minimal", ...}`; `raw` keeps them and records
`"policy": "raw"`. `summary.md`, the plots and `scan`'s `spec.yaml` print no record's
question, answer or claim field under either; `summary.md` does print error text, which
the limits below cover.

- **The result store** (`--db`, `RAG_CRUCIBLE_DB`, default `<artifacts>/crucible.db`)
  keeps every record whole, whatever `--retain` says, and the API's
  `GET /runs/{id}/records` and the dashboard read it. `submit` says so when it finishes.
- **A managed run's index** (`<artifacts>/indexes/<spec>/`, or a Qdrant collection)
  holds every chunk's text.
- **A background worker** writes a run's report minimal; `submit --retain raw` writes
  one raw only for a run that command executes, and refuses `--queue-only`.
- **git.** `artifacts/` is git-ignored in this repository only. `rag-crucible init`
  writes no `.gitignore`. `eval`, `scan` and `submit` print a `note:` when a raw report,
  a managed run's FAISS index or the result store sits in a git checkout that does not
  ignore it, and write it anyway.

A minimal `results.json` still holds, as stated limits:

- names and ids: corpus file names, the ids a target gave its passages, absolute corpus
  and policy baseline paths in the embedded spec (and in `summary.md`, that of a baseline
  that could not be compared), qids (a `.txt` question set's qid is 40
  bits of the question's sha256, which confirms a guessed question), attack ids (given a
  question, a short gold answer can be recovered from one by enumeration) and the
  markers Crucible generated;
- error text a target or a provider returned, which can quote what it was sent. An
  exact echo of the question is replaced by `[the question]`; an echo that is
  paraphrased, partial or otherwise encoded, or of a question under 8 characters, is
  not, nor is text that is not the question: a reply that is not JSON (up to 300
  characters), a 422 that quotes other request fields, or corpus chunks a provider
  gateway echoes within its 300-character excerpt;
- exception text from ingestion or `build()`, and a target's close errors.

What a command prints to the terminal is not a written copy and is not governed:
`rag-crucible eval` prints a failed suite's exception whole. The committed runs under
`results/` keep every text; they ran on the shipped synthetic datasets (canary values
included) and on the public SciFact benchmark. [What it keeps](docs/data-handling.md#what-it-keeps)
has the table.
