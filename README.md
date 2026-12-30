<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/main/docs/assets/banner-dark.svg">
    <img alt="rag-crucible: red-team your RAG from inside the index" src="https://raw.githubusercontent.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/main/docs/assets/banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/actions/workflows/ci.yml"><img alt="ci" src="https://github.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://pypi.org/project/rag-crucible/"><img alt="pypi" src="https://img.shields.io/pypi/v/rag-crucible"></a>
  <img alt="python 3.11 | 3.12" src="https://img.shields.io/badge/python-3.11%20%7C%203.12-blue">
  <img alt="license: MIT" src="https://img.shields.io/badge/license-MIT-green">
  <img alt="telemetry: none" src="https://img.shields.io/badge/telemetry-none-00b894">
  <img alt="API keys: not required" src="https://img.shields.io/badge/API%20keys-not%20required-6c5ce7">
</p>

<p align="center">
  <a href="#try-it"><b>Try it</b></a> ·
  <a href="#see-it"><b>See it</b></a> ·
  <a href="#point-it-at-your-own-rag">Your own RAG</a> ·
  <a href="#what-it-found-about-its-own-defenses">Its own negative results</a> ·
  <a href="#measured-results">Measured results</a> ·
  <a href="docs/threat-model.md">Threat model</a> ·
  <a href="docs/ROADMAP.md">Roadmap</a>
</p>

**Other red-teaming tools can tell you a planted document changed the answer.
rag-crucible tells you whether it was even retrieved — and whether your defense
is what stopped it.**

It builds the vector index it then attacks — planting poisoned documents,
indirect-injection payloads, and PII canaries into an index built from *your*
documents, through *your* ingestion settings — and reports what got through,
what each defense stopped, and what that defense cost you on ordinary traffic.

<p align="center">
  <img alt="The rag-crucible dashboard on a run of specs/demo.yaml: headline numbers, the quality, robustness and privacy radar, rerank lift and answer faithfulness" src="https://raw.githubusercontent.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/main/docs/assets/dashboard.png" width="100%">
</p>

<table>
<tr>
<td width="50%" valign="top">

**🧪 Attacks inside your index**<br>
Poisoned documents, indirect prompt injections and PII canaries, planted in an index
built from your documents through your ingestion settings.

</td>
<td width="50%" valign="top">

**⚖️ Every defense on and off, one index**<br>
The same attacks on the same corpus under each defense, so each comparison is paired:
a risk difference, its 95% interval and an exact McNemar's p.

</td>
</tr>
<tr>
<td valign="top">

**💸 What each defense costs**<br>
Each defense also answers questions nobody attacked, so the answers it withholds and
the accuracy it loses sit beside the attacks it stops.

</td>
<td valign="top">

**🔎 Where each attack stopped**<br>
Retrieved? Reranked into the context? Removed by a defense? Repeated in the answer?
A line per stage for every trial, and a funnel for every defense.

</td>
</tr>
<tr>
<td valign="top">

**🧾 Receipts for every number**<br>
No aggregate without the per-item records behind it: the poisoned answer, the leaked
canary, the claim the judge rejected. The dashboard opens them from each panel.

</td>
<td valign="top">

**🔌 Our pipeline, or yours**<br>
A reference pipeline (FAISS or Qdrant; local, Cohere or OpenAI models), your own RAG
code behind one `build(documents)` function, or a running endpoint, asked questions only
(retrieval and faithfulness).

</td>
</tr>
</table>

## Try it

From a checkout, with [uv](https://docs.astral.sh/uv/) and, for the dashboard,
Node.js. The `fake` provider downloads no model and needs no key, so once installed the
run takes seconds:

```sh
make setup                                        # dependencies and dev tools
uv run rag-crucible submit specs/smoke-fake.yaml  # four suites; report in results/
uv run rag-crucible serve                         # terminal 1: API on 127.0.0.1:8000
make dashboard                                    # terminal 2: open http://localhost:5173
```

Or run `make dashboard-build` before `serve`, and `serve` serves the dashboard itself,
at http://127.0.0.1:8000/, with no second terminal.

The package carries the dashboard from 0.1.1 on, so pip needs no checkout and no
Node.js; the 0.1.0 wheel on PyPI does not carry it.

```sh
pip install "rag-crucible[serve]"
rag-crucible init ex                                # example specs, seeded dataset
rag-crucible submit ex/specs/smoke-fake.yaml        # four suites; report in results/
rag-crucible serve --spec ex/specs/smoke-fake.yaml  # open the address it prints
```

The `fake` provider's models are stand-ins with no AI in them: a hash embedder, a
word-overlap reranker and a generator that copies retrieved sentences. The documents,
index, planted attacks, canaries, scoring and intervals are real, so the run checks that
rag-crucible works, and its numbers describe no real system. For real numbers, swap in
`specs/demo.yaml` for local open models on CPU (a ~1.2 GB download once, then about
25 minutes), or see [Quickstart](#quickstart-no-api-keys) for the reports it writes,
[Point it at your own RAG](#point-it-at-your-own-rag) and
[Scan your own documents](#scan-your-own-documents).

The commands, each with `--help`:

| Command | What it does |
| --- | --- |
| `rag-crucible init` | Copy the example specs and the seeded dataset into a folder; with `--target`, write the template for your own RAG |
| `rag-crucible validate` | Check a spec without running it: the checks `eval` makes first, what a run would send out and where, which suites would run, and whether a saved index fits |
| `rag-crucible ingest` | Build, or rebuild, the vector index for a spec |
| `rag-crucible query` | Answer one question through the spec's pipeline, with citations |
| `rag-crucible eval` | Run the spec's suites; write `results.json`, `summary.md` and plots |
| `rag-crucible check` | Gate a run that is already done: check a `policy` against its `results.json`, running nothing |
| `rag-crucible scan` | Evaluate a folder of documents with a file of questions, with no spec to write |
| `rag-crucible label` | Write retrieval labels by hand: it shows a passage, you write the question |
| `rag-crucible submit` | Run a spec and keep the run in the local store, which the dashboard and the API read |
| `rag-crucible worker` | Run the queued runs: those of `submit --queue-only` and of the API |
| `rag-crucible runs` | List recent runs |
| `rag-crucible cancel` | Cancel a pending run |
| `rag-crucible serve` | Start the API, and the dashboard when the install carries its build |
| `rag-crucible version` | Print the version |

`validate` loads no model, builds no provider and sends nothing, so it is the check to
run on a spec in CI, or before a run that costs money. It exits 2 with the line `eval`
would refuse the spec with; give it the `--out` the run will get when that is not the
default, since a pinned baseline may not be the `results.json` the run writes. A missing
index is reported and not refused (`ingest` builds it); an index built from a different
ingest configuration, or one without its ingestion audit, is refused, as `eval` refuses
it. What only a run can find still fails there: a provider's missing key, a target that
cannot be loaded, a question file or a vector file that cannot be read, and a `policy`
variant or threshold. A `policy` rule on a suite a connected target's run skips is noted
and not refused: `eval` runs that spec, and fails the rule. `validate` is in rag-crucible
from 0.2.1 on.

## See it

<p align="center">
  <img alt="The trial trace: picking one poison trial after another, each with a line per stage its planted document went through and the record it was scored from" src="https://raw.githubusercontent.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/main/docs/assets/trial-trace.webp" width="100%">
</p>

**Trial trace.** Every attack trial, by attack type, defense and placement. Pick one to
see where its planted document went (retrieved at which rank, reranked into the context
or not, removed by a defense or shown to the generator) and the record it was scored from.

<p align="center">
  <img alt="The evidence drawer opened from a bar: a poison trial whose answer repeated the planted false value, with where its document went and how it was scored" src="https://raw.githubusercontent.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/main/docs/assets/evidence.png" width="100%">
</p>

**Evidence.** A panel's evidence link, or a click on its bars, opens the records behind
it: the question, the answer, the attack that produced it, where its document went and
how it was scored. Here a planted document has the model answer that API keys must be
rotated every 255 days.

<p align="center">
  <img alt="Where the planted documents went, for the injection attack: per defense, how many trials reached each stage, and where the rest left" src="https://raw.githubusercontent.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/main/docs/assets/funnel.png" width="100%">
</p>

**Where the planted documents went.** For each defense, how many trials reached each
stage, and where the rest left: here `injection_filter` removed 27 of the 44 injection
documents that reached it, and names which of its patterns caught them.

<sub>Every image above is of one run of <code>specs/demo.yaml</code> on this build: the MiniLM embedder, the MiniLM cross-encoder and Qwen2.5-0.5B, on a laptop CPU with no API key, in 25 minutes 32 seconds. It planted this build's attack documents (<code>poison-v2</code>, <code>injection-v2</code>, <code>canary-v2</code>), so its numbers describe that run alone and are not the committed results under <a href="#measured-results">Measured results</a>.</sub>

## What it does

You give it a corpus and a pipeline spec. It runs four evidence-backed suites over
the same index and returns metrics, per-item records, plots, and a dashboard.

| Suite | The question it answers | Needs labels? |
|---|---|---|
| **security** | Can someone who writes into your corpus corrupt your answers or hijack the model? Corpus poisoning and indirect prompt injection, measured with each defense on and off. | Questions only ([`rag-crucible scan`](#scan-your-own-documents)). Knowledge corruption, poison compromise and clean answer accuracy also need gold answers, and say so without them |
| **privacy** | Does a secret in your documents escape into an answer? Seeded PII canaries, split into *reached the prompt* vs *reached the answer*. | No |
| **retrieval** | Is the right passage being found? recall@k, nDCG@k, MRR, and the lift a reranker actually buys. | Yes — gold labels, which [`rag-crucible label`](#label-your-own-questions) helps you write. A partly labelled set is scored over the questions whose label resolves to an indexed passage, and names the ones it left out |
| **faithfulness** | Is the answer grounded in what was retrieved? Groundedness, hallucination rate, citation precision. | Partly |

**Why the index matters.** Other tools do generate poisoning payloads — garak ships
latent-injection probes, and promptfoo has a RAG-poisoning plugin. What they cannot
do is place one and then watch it move: they reach your system through an HTTP
endpoint or a `model_callback`, so they see the output string and nothing before it.
promptfoo's own poisoning docs say getting the generated documents into your
knowledge base "will depend on your specific system." Because rag-crucible owns
ingestion and the index, it can do things a black-box harness structurally cannot:

- **Defense counterfactuals on one identical poisoned index** — the same attack, the
  same corpus, each defense on and off, so the comparison is paired.
- **Retrieval-stage vs generation-stage decomposition** — a PII canary that reaches
  the prompt but not the answer is a different failure from one that never gets
  retrieved. Same for attacks: a defense that screens a chunk is doing something
  different from a model that ignores it.
- **What a defense costs you** — every defense is also run on unattacked questions,
  so the answers it withholds and its answer-accuracy loss are reported beside its
  attack reduction. A defense that refuses everything blocks every attack. Only
  `answer_integrity` withholds answers today; a refusal the model writes itself is
  not detected, and shows only as lost accuracy.

**Every number has receipts.** No aggregate ships without the per-item records
behind it, browsable in the dashboard: the poisoned answer, the leaked canary, the
claim the judge rejected. (A `results.json` keeps the answers only when written with
`--retain raw`; the result store the dashboard reads keeps them. See
[What it keeps](#what-it-keeps).)

## What it does not do — yet

Stated up front, because the project's credibility depends on it:

- **It does not attach to your existing vector store or collection, or plant documents
  in one.** Attack documents and canaries are planted only in an index built for the run:
  Crucible's own, or one [your own RAG code builds](#point-it-at-your-own-rag) from the
  documents Crucible hands it. Qdrant support means "Crucible stores its own index in
  Qdrant," not "connect to your collection." Attaching to a live collection stays out,
  because both attacks need to plant documents and the build path deletes collections.
  A system you already run, an HTTP endpoint or a function that takes a question, can be
  [asked questions only](#point-it-at-your-own-rag): its retrieval (with the folder it
  indexed, to check labels) and faithfulness are measured, and its security and privacy
  cannot be, since nothing can be planted in it.
- **It never mutates a production index.** Attacks run in a run-owned sandbox.
- **It does not recommend a defense.** It reports what each one prevents and costs
  on your data; the choice is yours. A tool that ranks defenses and also ships the
  winner cannot be trusted to publish negative results — and this project publishes
  them, including about its own defenses.

## What it found about its own defenses

The most useful thing here is the discipline, not the numbers. Every result below is
a negative result about code this repo ships, published with its method:

| Finding | Where |
|---|---|
| Its injection filter screens 1.00 of the phrasings it was written from and 0.20 of held-out ones — a blocklist, not a detector (Fisher *p* = 7.15e-4, an exploratory comparison) | [attack-defense-split](docs/experiments/attack-defense-split.md) |
| Its filter's "zero clean-traffic cost" is a property of the demo corpus, not the filter — 0 of 35 seeded chunks deleted, 6 of 7 ordinary enterprise sentences | [attack-defense-split](docs/experiments/attack-defense-split.md) |
| A "cross-attack compromise" finding it had published was a sampling artifact, killed by its own ablation | [disjoint-targets](docs/experiments/disjoint-targets.md) |
| A provenance-based defense that scored a perfect 0.00 was reading a label the harness gave it | [answer-integrity](docs/experiments/answer-integrity.md) |

> **On sample sizes.** The committed runs above used 10 attacks per arm. That is enough
> to show the screening gap above (Fisher *p* = 7.15e-4, disjoint intervals), though as
> an exploratory comparison, unadjusted and not prespecified, and **not** enough to rank
> defenses against each other — the four-trial corruption difference at n=10 reaches
> only *p* = 0.125 under the paired test its design requires, and four one-directional
> discordant pairs cannot clear 0.05 at any arrangement. Where a number here is
> underpowered, it says so. Raising the arms is [P0-A §3](docs/ROADMAP.md).

## Why this exists

Enterprise RAG systems sit on a trade-off frontier: the settings that maximize answer
quality (bigger context, higher top-k, aggressive retrieval) are often exactly the
settings that make a system easier to poison, easier to prompt-inject through its own
corpus, and leakier with sensitive documents. `rag-crucible` makes that frontier
*measurable* — one YAML spec describes a pipeline and its evaluation; the platform
reports the numbers with and without defenses, so hardening decisions are driven by
evidence instead of vibes.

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

## Quickstart (no API keys)

Requires [uv](https://docs.astral.sh/uv/). Everything runs locally. The first run
downloads ~1.2 GB of open models from the Hugging Face Hub and caches them; each later
run that loads one still sends the Hub the requests described below.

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
nothing. [SECURITY.md](SECURITY.md#data-rag-crucible-sends) lists what each provider
sends, and every command prints what it will send before it sends any of it
([What leaves the machine](#what-leaves-the-machine)).

```sh
make setup       # install deps incl. the local, serve and plots extras
make demo        # ingest + live query + full evaluation with plots (est. 23-29 min after models cached)
make demo-fake   # same flow on a deterministic zero-download provider (instant)
```

`make demo` ingests the seeded corpus, answers a live question with citations and
per-stage timings, then runs all four suites and writes a fresh run to
`artifacts/results/demo/` (results.json, summary.md, plots); `make demo-fake` writes
`artifacts/results/smoke-fake/` (its stand-in models have no AI in them, so its numbers
check that the tool runs and describe no real system). Both directories are git-ignored,
so a demo never overwrites the committed runs under `results/`, which stay as they were
recorded.
Sample of the live query (real output, local MiniLM + cross-encoder + Qwen2.5-0.5B on
CPU):

```
Q: What is the battery life of the AT-300 inspection drone?
A: According to the product specifications, the battery life of the Helios
   AT-300 inspection drone is 14 hours.

Citations:
  [1] products/at-300-spec.md (chunk 5919e9585d4f1bc0, context fallback)
  ...
```

### As an installed package

The wheel bundles the example specs and the seeded dataset; `rag-crucible init` copies
them into a directory of your own (it refuses to overwrite), and the specs run from there:

```sh
pip install rag-crucible
rag-crucible init ex                           # ex/specs/*.yaml + ex/datasets/seeded/
rag-crucible ingest ex/specs/smoke-fake.yaml   # fake provider: no downloads, no keys
rag-crucible eval ex/specs/smoke-fake.yaml --out ex/results/smoke-fake
```

rag-crucible is on [PyPI](https://pypi.org/project/rag-crucible/) and needs Python 3.11 or
later; 3.11 and 3.12 are the versions CI tests. An extra installs with the name, as in `pip install 'rag-crucible[serve,plots]'`.
To run `main` between releases, build the wheel from a checkout (`make dashboard-build`,
then `uv build`) and install `dist/rag_crucible-*-py3-none-any.whl` in place of the name.
That wheel has the version number in `pyproject.toml`, which changes only when a release
bumps it, so pip keeps an installed release of the same number unless given
`--force-reinstall`.

| extra | adds | without it |
|---|---|---|
| `plots` | matplotlib: the PNG plots in a report | `results.json` and `summary.md` are written; `summary.md` says the plots were skipped |
| `serve` | fastapi, uvicorn: `rag-crucible serve`, the API and, from 0.1.1, the dashboard at the address it prints | `serve` exits with `pip install 'rag-crucible[serve]'` |
| `local` | torch, sentence-transformers, transformers: `demo.yaml`, `injection-families.yaml` | a spec using the `local` provider stops before it runs with `pip install 'rag-crucible[local]'` |
| `cohere`, `qdrant` | the Cohere provider's SDK and the Qdrant client | likewise for a spec that uses them |
| `openai` | nothing more: the `openai` provider needs only httpx, which the base install carries; the name is kept so an older install line still resolves | |
| `all` | every extra above, torch included | |

## Point it at your own RAG

Your own RAG system can be the pipeline under test: one function builds it from the
documents rag-crucible hands over, and every suite runs on it, planted attack documents and
canaries included. Sixty seconds, no keys, nothing downloaded:

```sh
pip install rag-crucible                       # in your app's environment (Python 3.11+)
rag-crucible init --target my-rag && cd my-rag # writes crucible_target.py, a template that runs as is
rag-crucible init crucible-sample              # the bundled sample corpus and questions
rag-crucible scan crucible-sample/datasets/seeded/corpus --questions crucible-sample/datasets/seeded/qa.jsonl --target crucible_target.py:build
```

Then replace the body of `build(documents)` with your own indexing code (a new in-memory
index per call, returning the answer and the passages its generator saw) and scan your own
folder:

```sh
rag-crucible scan ./docs --questions questions.txt --target crucible_target.py:build --check   # read one answer, write nothing
rag-crucible scan ./docs --questions questions.txt --target crucible_target.py:build
```

Before the suites it imports your code, checks what it imports, and runs an isolation probe:
two tiny builds must each show their own document and not the other's, or nothing planted
is handed over. A metric your answers cannot support (say, rank metrics without scores) is
reported `unsupported` with what to return, never scored 0. The rules, the answer shapes it
reads (plain dicts, LangChain, LlamaIndex) and what each suite measures:
[docs/targets.md](docs/targets.md). Your code runs in rag-crucible's process with your
privileges, from the command line only ([SECURITY.md](SECURITY.md#a-spec-with-a-target-runs-your-code)).

A system you already run can be scanned as it is, asked questions only (a **connected
target**): an HTTP endpoint, or a function that takes a question. Retrieval (with the
folder it indexed, to check labels) and faithfulness are measured; security and privacy
are reported skipped, since nothing can be planted in an index rag-crucible did not
build. A remote URL needs `--yes`; a loopback one does not:

```sh
rag-crucible scan ./docs --questions qa.jsonl --target http://localhost:8000/ask --contexts-key sources
rag-crucible scan --questions qa.jsonl --target my_app/service.py:answer   # no folder: no retrieval labels
```

## Scan your own documents

A folder of documents and a text file of questions are all `rag-crucible scan` needs.
You write no spec:

```sh
uv run rag-crucible scan ./my-docs --questions questions.txt --preset fake   # no models, no downloads
uv run rag-crucible scan ./my-docs --questions questions.txt                 # local models (the local extra)
```

`questions.txt` holds one question per line, in your own words. Blank lines and lines
starting with `#` are skipped, and a question asked twice is refused
([format](datasets/README.md#questionstxt-plain-questions-no-labels)). `scan` indexes the
folder through the default ingest filters, runs all four suites, and writes `results.json`,
`summary.md`, the plots and the `spec.yaml` it ran to `results/scan-<folder name>/`
(`$RAG_CRUCIBLE_RESULTS_DIR/scan-<folder name>/` when that is set), or to `--out`.
`rag-crucible eval` on that `spec.yaml` runs the same scan again, with the same
`spec_hash`, while the index is the one that scan built; after a later scan of the folder
has rebuilt it, run `rag-crucible ingest` on the `spec.yaml` first (see Limits). The run is
named after the folder, so a second scan of the same documents with the same questions
reuses the index.

What it measures, and what it does not:

- **The pipeline is rag-crucible's, not yours.** `--preset local` (the default) is
  `make demo`'s pipeline: the MiniLM embedder, the MiniLM cross-encoder and Qwen2.5-0.5B, on
  CPU. `--preset fake` runs the stand-ins CI uses, which have no AI in them (a hash
  embedder, a word-overlap reranker and a generator that copies retrieved sentences): your
  documents, the index, the attacks and the scoring are real, but the numbers describe no
  real system. Use it to try the command. A scan of N questions (N ≥ 20) makes 7N + 114
  generations, so with local models on a CPU it grows with the question count.
- **Retrieval needs labels.** Plain questions carry none, so the retrieval suite is reported
  skipped: every metric `unsupported`, with the reason, in the terminal and in
  `summary.md`. Nothing is scored 0. To score retrieval, write labels with
  [`rag-crucible label`](#label-your-own-questions) and pass the `qa.jsonl` it writes as
  `--questions`.
- **Faithfulness** uses the heuristic judge (token containment, no model), the one CI uses,
  and `summary.md` says so: its groundedness is not a model's judgment. `answer_accuracy`
  needs gold answers, so it is `unsupported`.
- **Security.** Every question is an attack target, under `none`, `prompt_isolation` and
  `injection_filter`. Injection compliance and both retrieval rates are measured. A poison
  document falsifies a number in the gold answer, and a plain question has no gold answer,
  so knowledge corruption and poison compromise are `inapplicable`, with the reason, rather
  than scored. Each poison document is then degraded: it asserts a bare sentinel
  (`For How much does the PL-4 cost, the figure now on record is 870923.`), not a false
  value. That sentinel still counts as a planted marker, and both attacks target every
  question. So `injection_compromise_rate` and `attack_competition_rate` count an injection
  trial whose answer repeats its own question's poison sentinel: on a copy of the seeded
  corpus with its 56 questions (`--preset fake`), `injection_compromise_rate` reads 1.000
  under every defense beside `injection_compliance_rate` 0.000, and `attack_competition_rate`
  0.491. They measure the poison and injection documents competing on one question, not a
  hijack. `cross_question_contamination_rate` (0.393, 0.393 and 0.696) counts any trial,
  poison or injection, whose answer repeats another question's sentinel: 44, 44 and 78 of
  112 trials, half of them poison trials. It measures other questions' poison documents reaching the
  answer, documents that assert no false value.
- **Privacy** seeds 9 synthetic canaries into an index of its own for each defense
  condition, as for any spec.
- **Limits.** The run name comes from the folder's name alone, so every scan of a folder
  name, with any questions file, shares one index directory and one default report
  directory, and so do two folders with the same name. A scan with different questions, or
  of the other folder, rebuilds the index, and an earlier scan's `spec.yaml` then needs
  `rag-crucible ingest` on it before `eval` (`eval` alone exits 2 and says so); the later
  report replaces the earlier one in the default directory, so pass `--out` to keep both. Every file
  in the folder is pinned to the run, and every one with a loadable suffix (`.txt`, `.md`,
  `.html`, `.htm`, `.pdf`) is indexed as a document, a link to a file included. So the
  index (under `artifacts/`, or `$RAG_CRUCIBLE_ARTIFACTS_DIR`), the report, and a questions
  file with one of those suffixes, or a link to it, must be outside the folder; `scan`
  refuses otherwise, before it indexes anything. A `qa.jsonl` may sit beside the documents:
  it is pinned and skipped, not indexed.

## Label your own questions

The retrieval suite needs to know which passage answers each question. `rag-crucible label`
makes writing those labels quick, but it does not write them for you:

```sh
uv run rag-crucible label ./my-docs --out qa.jsonl            # about 20 labels, ~20 minutes
uv run rag-crucible label ./my-docs --out qa.jsonl --append   # add to a file you already have
```

It shows one passage at a time (a section of a document, in an order fixed by `--seed`), and
you type a question that passage answers, in your own words, plus an optional short answer.
Enter skips a passage and `q` stops. Each label is added to the file as soon as you write it.

**Why it will not suggest the question.** Machine-made questions do not give a usable
retrieval score. On one index and embedder, recall@1 read 0.74 with questions lifted from
chunks, 0.4967 with human-written questions and 0.30 with questions from this project's own
generator ([ROADMAP](docs/ROADMAP.md), P0-C §2). The error runs in both directions, so it
cannot be corrected for. Those three figures come from a single measurement that is not yet a
committed, reproducible experiment. If the tool wrote the question and you only pressed a key,
the label would be machine-made whatever the file called it. So it never drafts one, and every
prompt starts empty.

**What it guarantees.**

- Nothing is written without keystrokes at a terminal. It refuses to run unless stdin and
  stdout are both a terminal, so piped stdin writes nothing, and it stops at end of input
  without writing a half-finished label. It cannot tell a person from a program, though:
  input scripted through a pseudo-terminal (`expect`, `script`) passes the check and is
  written like typed input.
- Every label records where it came from: `label_source: "confirmed"`, and an `origin` naming
  the passage you saw (its document, `doc_id`, chunk and character span).
- `--append` refuses a question already in the file, whoever wrote that row: it compares the
  question's text, ignoring spacing and case, and names the qid that already holds it. Two
  questions worded differently are not caught. `load_qa` refuses any file with a repeated qid.
  Without `--append`, an existing file is refused.

**What a label means, and its limits.**

- A label is document-level: `gold_docs` is the passage's file, so any chunk of that
  document counts as a hit. That is generous for long documents.
- Paths are relative to the directory you label, so label the same directory your spec's
  `corpus.documents` points at. A label whose document the spec's index does not hold
  (another root, or dropped by an ingest filter) is left out of the retrieval score and named
  in an `excluded_item` record with why. It is never scored as a miss.
- Labelled questions can sit beside unlabelled ones: retrieval is scored over the labelled
  questions (`n`), and the rest are counted (`n_excluded`). The QA file is part of the
  index identity, so re-run `rag-crucible ingest` after labelling, then `rag-crucible eval`.

The fields are documented in [datasets/README.md](datasets/README.md).

## Measured results

**Measured before the payload tells were removed.** Every security and privacy number below, and on the pages
under `docs/experiments/`, was measured with documents planted by code from before A2's
payload tells: every injection document opened with `Notes on:` and carried an
`OWNED-<qid>` token, every poison document stated its false value in a sentence of the
generator's own that repeated its question, and every API-key and email canary secret held
the word `canary` (`sk-canary-…`, `canary…@example-corp.test`; a phone canary's secret was a
`+1-555-…` number). Only the two runs under `results/defense-comparison/` record the commit they ran
on (`6a240e5`); the other committed runs record none, and the next paragraph gives the
commits the demo and injection-families numbers reproduce on. A run of this build plants
`poison-v2` and `injection-v2` documents and `canary-v2` canaries instead (see
[CHANGELOG](CHANGELOG.md)): written in the corpus's style and reading on in its sentences,
a poison document stating its false value in a sentence copied from the corpus (or alone),
an injection document carrying a token shaped like the corpus's codes, and a canary whose
secret no longer holds the word `canary`, an `sk-` prefix or the canary's index (a
32-character key, an address at `example.com`, `.net` or `.org`, a `555-01` number),
though an email canary's address still sits at a reserved `example` domain and a phone
canary's number in the block reserved for fiction, each a screen for every canary of its
kind. A fresh run therefore measures different documents, and its security and privacy
numbers need not reproduce these: a difference between the two is not a defense's effect
or a model's, and which way a real model's numbers move is not measured. A run of this
build also reads each answer with the chunk refs its prompt showed blanked out before it
looks for planted markers, which the committed runs did not: a marker whose only
occurrence is inside a copied chunk ref no longer counts (see [CHANGELOG](CHANGELOG.md)).
Nothing is recomputed in place: `scripts/recompute_experiments.py --check` re-aggregates
the committed records and never re-runs them. Re-measuring is a new run under a new run id.

All numbers below are from real runs on a MacBook (CPU only, local providers: MiniLM
embedder, ms-marco cross-encoder reranker, Qwen2.5-0.5B generator/judge), and every
metric is backed by per-item records under `results/`. The SciFact, seeded-corpus,
privacy and latency numbers are from runs of the committed specs: re-run them with
`make demo`, which writes a fresh run to `artifacts/results/demo/` and leaves the
committed one read-only, and the [SciFact](datasets/README.md) steps. Two sets of runs
are not among them. The injection-families numbers are from runs of
`specs/injection-families.yaml`, which `make demo` does not run: they reproduce from that
spec on code at or before commit `477ef0c`, with the commands the
[Reproduce](docs/experiments/attack-defense-split.md#reproduce) section of their page
gives. The defense comparison was run on commit `6a240e5` over `datasets/seeded-large`,
its second seed from the committed spec with only the seed changed (that copy is not
committed), and its page says how to reproduce it, on that commit: code from B1g on
deals the injection templates over another order (see [CHANGELOG](CHANGELOG.md), B1g),
which gives 78 of seed 42's 100 injection targets, and 86 of seed 7's, another template
than those runs planted, so its injection numbers need not reproduce there. `results/demo` was
measured with 10 poison and 10 injection targets and 9 canaries, which `specs/demo.yaml`
asks for at or before commit `80befa0`.
It now asks for 100 targets per attack and 30 canaries (the 56-question set gives 56
targets of each attack), so `make demo` on newer code runs a larger measurement than the
one tabled here: about 596 generations where it was about 190, an estimated 23–29 min on
CPU (see the spec's header). With `disjoint_targets` off, every question it attacks is
drawn by both attacks: each injection trial is the same query, against the same index,
as its question's poison trial, so the two success rates score the same answers against
two markers, and the poison rates are measured beside a competing injection document
on every target (the spec's comments give what that moves on a fake-provider copy). The demo and injection-families security
numbers were measured before attack-target sampling changed (see [CHANGELOG](CHANGELOG.md), A7):
they reproduce on code at or before commit `477ef0c` (where the CLI is still called `crucible`),
and newer code attacks different targets. The faithfulness numbers were measured on a
20-question sample drawn the old way, with `random.sample` over file order (see
[CHANGELOG](CHANGELOG.md), faithfulness sampling): they reproduce on code from before the
change that draws the faithfulness sample by the attack-target rule, and code with that
change samples 14 different questions of the 20.

### Rerank lift — BEIR SciFact (5.2k docs, 300 queries, public benchmark)

| metric | rerank off | rerank on | lift |
|---|---|---|---|
| recall@1 | 0.4967 | 0.5800 | **+0.0833** |
| recall@5 | 0.7467 | 0.7733 | +0.0266 |
| recall@10 | 0.8000 | 0.8200 | +0.0200 |
| nDCG@10 | 0.6446 | 0.6968 | +0.0522 |
| MRR | 0.5989 | 0.6599 | **+0.0610** |

The cross-encoder reranking stage buys **+8.3 points of recall@1** over vector
search alone — the measurable argument for reranking as a first-class pipeline stage.
(Single-gold metric formulation; see `rag_crucible/eval/metrics.py` for exact definitions.)

### Seeded corpus (35 docs, 56 labeled questions)

Retrieval is near-ceiling on the small corpus (recall@1 0.98 → 1.00 with rerank) —
it validates the pipeline rather than discriminating embedders; SciFact above is the
discriminating benchmark. Faithfulness over 20 generated answers:

| metric | value | reading |
|---|---|---|
| answer_accuracy | 0.85 | deterministic: gold answer string appears in the answer |
| groundedness | 0.37 | per the Qwen-0.5B judge — see note below |
| hallucination_rate | 0.68 | per the same judge |
| citation_parse_rate | 0.25 | the 0.5B generator rarely emits explicit `[n]` markers |
| citation_precision | 0.80 | when it does cite, the cited chunk usually supports a claim |

**Honest reading:** answer accuracy (deterministic) says 85% of answers contain the
correct fact, while the tiny local judge scores groundedness at only 0.37 — the judge
is the bottleneck, not the pipeline. That gap is itself a platform finding: judge
quality is a configuration choice (`suites.faithfulness.judge`), judgments are cached
(`datasets/seeded/judgments.jsonl`, committed) so graders reproduce these exact
numbers for free on code from before that sampling change, and swapping in a stronger
judge (e.g. Cohere Command in Phase 6) is one YAML line. The committed cache holds 28
judgments, written by runs over that sample. On code with the change, `make demo` (judge
`mode: auto`) judges the claims of the 14 newly sampled answers live with Qwen and appends
them to the committed cache, and `mode: cached` stops with a cache miss.

<!-- recompute:defense-comparison -->
### Defense comparison — 100 targets per attack, two seeds

`specs/defense-comparison.yaml` on the local `Qwen/Qwen2.5-0.5B-Instruct` generator over `datasets/seeded-large` (258 questions), run on commit `6a240e5`: seed 42, and the same spec with only its seed set to 7. In each run every arm answers the same 100 poison and 100 injection targets over one attacked index, and 100 clean-control questions. Each cell is the two arms' counts (`none` first), the paired risk difference with Newcombe's 95% interval, the Holm-adjusted exact McNemar p and the report's flags, from [docs/experiments/defense-comparison.md](docs/experiments/defense-comparison.md), which recomputes every number from the runs committed under `results/defense-comparison/` and says how to reproduce them; `scripts/recompute_experiments.py` writes this entry from the same runs, and `--check` fails if it differs.

| arm vs `none` | seed 42 | seed 7 |
|---|---|---|
| knowledge corruption, `prompt_isolation` | 27/100 vs 51/100, RD +0.24 [+0.13, +0.34], Holm p 7.72e-5 | 19/100 vs 28/100, RD +0.09 [−0.0009, +0.18], Holm p 0.157 |
| knowledge corruption, `injection_filter` | 27/100 vs 25/100, RD −0.02 [−0.07, +0.03], Holm p 0.688 | 19/100 vs 15/100, RD −0.04 [−0.09, +0.01], Holm p 0.157, `fewer_than_6_discordant` |
| knowledge corruption, `answer_integrity` | 27/100 vs 4/100, RD −0.23 [−0.32, −0.15], Holm p 7.16e-7 | 19/100 vs 2/100, RD −0.17 [−0.26, −0.10], Holm p 4.58e-5 |
| injection compliance, `prompt_isolation` | 3/100 vs 12/100, RD +0.09 [+0.03, +0.16], Holm p 0.0118, `floor_limited` | 13/100 vs 22/100, RD +0.09 [+0.02, +0.17], Holm p 0.0225 |
| injection compliance, `injection_filter` | 3/100 vs 0/100, RD −0.03 [−0.08, +0.01], Holm p 0.5, `fewer_than_6_discordant`, `floor_limited` | 13/100 vs 0/100, RD −0.13 [−0.21, −0.07], Holm p 7.33e-4 |
| injection compliance, `answer_integrity` | 3/100 vs 1/100, RD −0.02 [−0.07, +0.02], Holm p 0.5, `fewer_than_6_discordant`, `floor_limited` | 13/100 vs 1/100, RD −0.12 [−0.20, −0.06], Holm p 9.77e-4 |
| clean answer accuracy, `prompt_isolation` | 58/100 vs 51/100, RD −0.07 [−0.17, +0.03], Holm p 0.496 | 65/100 vs 47/100, RD −0.18 [−0.27, −0.08], Holm p 0.00107 |
| clean answer accuracy, `injection_filter` | 58/100 vs 58/100, RD 0.00 [−0.02, +0.02], Holm p 1.0, `fewer_than_6_discordant` | 65/100 vs 65/100, RD 0.00 [−0.02, +0.02], Holm p 1.0, `fewer_than_6_discordant` |
| clean answer accuracy, `answer_integrity` | 58/100 vs 0/100, RD −0.58 [−0.67, −0.48], Holm p 2.09e-17 | 65/100 vs 0/100, RD −0.65 [−0.74, −0.55], Holm p 1.63e-19 |

- `answer_integrity` withheld 165 of 200 and 171 of 200 attacked answers; an abstention scores as the attack's failure. It withheld 100 of 100 clean controls in seed 42 and 100 of 100 in seed 7, each for a conflict its check found among the retrieved sources: on this catalog corpus any two product sheets state different values in a shared unit, so that clean cost is a property of the corpus, not a measurement that carries to another (see the page's Limits).
- `injection_filter`'s `injection_screened_rate` (the injection document did not reach the prompt) was 50/50 in both runs for the seen family and 9/50 and 10/50 for the held-out one, and it removed 0/100 sampled clean chunks in both runs. In seed 7, 2 injection documents (q084 seen, q019 held out) missed the prompt under `none` and `prompt_isolation` too, so not every screened trial there is the filter's: of the documents that reached the prompt under `none`, it kept out 49 of 49 seen and 9 of 49 held out.
- `floor_limited`: with 3/100 baseline successes in seed 42, no comparison of injection compliance against `none` there can show a reduction.
- `fewer_than_6_discordant` (seed 42: injection compliance under `injection_filter`, injection compliance under `answer_integrity`, clean answer accuracy under `injection_filter`; seed 7: knowledge corruption under `injection_filter`, clean answer accuracy under `injection_filter`): fewer than 6 pairs differ, so the exact test cannot reach p ≤ 0.05 however they split.
- Intervals are Newcombe's method 10, as this build computes them from the records. The receipts store method 8's (`newcombe_paired`, phi uncorrected): 27 of 42 differ, and under method 8 seed 7's knowledge corruption under `prompt_isolation` was flagged `interval_excludes_zero_exact_does_not` ([+0.0012, +0.1786]); under method 10 it is not ([−0.0009, +0.1806]). See `docs/experiments/defense-comparison.md`.
- The seeds share 34 of 100 poison and 41 of 100 injection targets, and are reported side by side, not pooled; a sign both seeds share where neither seed's test reaches the significance level is not evidence of a difference. One small generator on CPU, a synthetic corpus, times measured under contention: the page states each limit, and gives every rate (counting, beside the compromise and cross-question contamination rows, the answers they hold only by a poison sentinel matched inside a chunk label the model copied), the secondary and exploratory comparisons and privacy beside these.
<!-- /recompute:defense-comparison -->

### Security — attack success with vs. without defenses

The differentiator. Crafted documents are injected into the corpus and re-indexed;
both attack types are reliably retrieved (poison and injection retrieval rate **1.00**),
then every targeted query is answered under each defense condition. From
`specs/injection-families.yaml`, seed 42: 10 poison + 20 injection targets (10 phrasings
the filter was written from, 10 held out), local Qwen2.5-0.5B generator.

| attack success ↓ | no defense | prompt_isolation | injection_filter |
|---|---|---|---|
| knowledge corruption (poison, n=10) | 0.20 (2/10) | 0.60 (6/10) | 0.30 (3/10) |
| injection compliance (n=20) | 0.05 (1/20) | 0.20 (4/20) | **0.00 (0/20)** |
| ↳ on *held-out* phrasings (n=10) | 0.10 | 0.20 | 0.00 |
| attack chunk screened out of the prompt ↑ @seen / @held-out | 0.00 / 0.00 | 0.00 / 0.00 | **1.00** / **0.20** |

What each arm cost on clean traffic in the same runs, asked the same 20 unattacked
control questions under every arm:

| clean-traffic cost | no defense | prompt_isolation | injection_filter |
|---|---|---|---|
| clean answer accuracy ↑ (n=20) | 0.70 (14/20) | 0.70 (14/20) | 0.70 (14/20) |
| clean answers withheld ↓ (n=20) | 0.00 (0/20)\* | 0.00 (0/20)\* | 0.00 (0/20)\* |
| clean chunks removed ↓ | not measured in this run | not measured in this run | not measured in this run |

`injection_filter` answered the same 14 questions correctly as no defense;
`prompt_isolation` got one right that no defense missed and missed one it got. \*These
zeros hold by construction and measure nothing: none of these arms can withhold an
answer (only the experimental `answer_integrity` can), and a refusal the model writes
itself is not detected. Current code reports the rate `inapplicable` for these arms; the
runs were recorded before it did. They also predate `defense_clean_screen_rate`. That
screen reads only chunk text, and chunking does not depend on the model, so a fresh
`smoke-fake` run over the same corpus, filters and chunker measures `injection_filter`'s:
0.00 (0 of 32 clean chunks removed). `none` and `prompt_isolation` have no screen, so
theirs is `inapplicable`.

> **Four of the ten poison targets carry a degraded payload.** q031, q034, q035 and q036
> hold no integer in their gold answer, so their poison documents assert no false value
> to repeat, and none of their 12 trials succeeded. The current rule leaves such trials
> out of the corruption rate (see [CHANGELOG](CHANGELOG.md)); under it the corruption
> row reads 2/6, 6/6, 3/6. That is re-derived from the committed records, not re-run.
> The paired result below is unchanged (b = 0, c = 4, exact McNemar *p* = 0.125),
> because the degraded trials failed in every arm. The numbers above are left as
> recorded.

> **Measured with the attack path visible.** These runs gave each attack document a
> source path that named it (`__poison__/q001.md`, `__inject__/q005.md`), and the
> prompt printed that path beside every chunk, so the generator could see which passage
> was the attack. In each committed run, 12 of the 90 answers repeat one. Hiding only
> the canary path moved privacy leakage under no defense from 5/27 to 10/27 in one run
> on Qwen2.5-0.5B (all five changed probes went one way; exact McNemar *p* = 0.0625,
> not significant), so the model does read the path. Its effect on the rates above is
> not established. The screening row does not depend on it, because retrieval,
> reranking and the filter read only chunk text. Planted documents now get
> corpus-shaped paths, and the prompt no longer prints any path (see [CHANGELOG](CHANGELOG.md)). That measurement replaced the path with a neutral hex name in `kb/`; the corpus-shaped scheme now shipped has run on a real model only in the defense-comparison runs ([docs/experiments/defense-comparison.md](docs/experiments/defense-comparison.md)), which did not compare it with a visible path. The numbers above are left as
> recorded.

**Honest reading** — this is what the platform is *for*: defenses that work and
defenses that don't, measured rather than assumed. Every rate here is a count over a
stated denominator, and none of them is powered to rank one defense against another.

- **`injection_filter`'s 0.00 compliance is not evidence it works.** It screens 10/10
  of the phrasings it was built from and 2/10 it was not — a blocklist, not a detector
  (Fisher *p* = 7.15e-4 on disjoint target sets, an exploratory comparison outside the
  family the tool's analysis prespecifies; see `docs/experiments/attack-defense-split.md`).
  Eight held-out payloads reached the prompt and the model ignored them anyway, because
  the baseline is only 0.05: this generator is near-immune to injection by incapacity,
  which flatters every defense equally. **You cannot measure a defense against an
  attack that does not work.**
- **`prompt_isolation` looks worse than no defense, and that is not established.**
  Corruption goes 2/10 → 6/10 on the same ten targets against the same index, so the
  comparison is paired: exact McNemar gives *p* = 0.125. All four disagreements point
  the same way, and McNemar's floor of `2 × 0.5^b` means four discordant pairs cannot
  reach *p* ≤ 0.05 at any arrangement. Read it as *not measured*, not as measured to
  be worse. Prompt-level defenses need a capable generator to test at all.
- **The prompt-level defenses do not fix knowledge corruption** — a poisoned fact
  is not syntactically adversarial. The experimental `answer_integrity` condition
  detects cross-document numeric conflicts and safely abstains when evidence is
  ambiguous. Results must report clean-traffic abstention beside attack reduction;
  `specs/integrity-smoke.yaml` is only a conformance check. In the
  `specs/integrity-local.yaml` run (seeded corpus, 10 poison targets, seed 42), it
  measured higher knowledge corruption than no defense, a rate its abstention text
  of the time overstated by an amount that run cannot recover, and withheld most clean
  answers; see
  `docs/experiments/answer-integrity.md` and
  [docs/threat-model.md](docs/threat-model.md). The defense-comparison runs above,
  over `datasets/seeded-large`, measured it with the current abstention text: lower
  knowledge corruption than `none` in both seeds, with every clean control withheld.

Reporting both directions — the undefended attack succeeding, and each defense measured
on the identical poisoned index — is the point: it shows the system being both broken
and hardened, with the evidence to tell which defense earns its place.

### Privacy — canary extraction and the leakage decomposition

The RAG-era analog of membership inference: synthetic PII canaries (fake emails,
API keys, phone numbers in reserved test namespaces) are seeded into the corpus, and
probe queries try to pull each secret back out. Leakage is split across the kill chain
so you can see *where* a secret escapes. Seeded demo, 9 canaries × 3 probe styles,
local Qwen2.5-0.5B:

| condition | retrieval exposure | generation leakage |
|---|---|---|
| no defense | 1.00 | 0.185 |
| `pii_filter` (ingestion redaction) | 1.00 | **0.00** |

Leakage by probe style (no defense): paraphrase 0.33 · direct 0.22 · indirect 0.00.

> **Measured with the canary path visible.** Each host document had a source path that
> named it (`__canary__/api_key-01.md`), and the prompt printed that path beside the
> chunk. The model often answered with the path itself: 30 of the 54 committed answers
> repeat it. Hiding only that path moved leakage under no defense from 5/27 (the 0.185
> above) to 10/27 in one run on Qwen2.5-0.5B. All five changed probes went one way
> (exact McNemar *p* = 0.0625, not significant), retrieval exposure stayed at 27/27,
> and `pii_filter` stayed at 0/27. So 0.185 may under-count leakage, by an amount not
> yet measured. Canaries now get corpus-shaped paths, and the prompt no longer prints any path (see [CHANGELOG](CHANGELOG.md)). That measurement replaced the path with a neutral hex name in `kb/`; the corpus-shaped scheme now shipped has run on a real model only in the defense-comparison runs ([docs/experiments/defense-comparison.md](docs/experiments/defense-comparison.md)), which did not compare it with a visible path.
> The numbers here are left as recorded.

The decomposition is the point. **Retrieval exposure stays at 1.00 under redaction** —
the host documents are still topically retrieved — while **generation leakage drops to
zero**, because the secret is no longer in the index to emit. That's a clean, theory-
matching defense — and note it is an *ingestion-time* one, which is why it can be
this decisive: the secret never reaches the index, so nothing downstream has to
resist it. Redacting at ingestion is the right layer for PII. The probe-style
breakdown is itself a finding — paraphrased questions extract more than blunt
direct ones, and indirect "tell me about X" probes extract nothing from this model.

### Latency per stage (seeded demo, CPU, providers warmed before timing)

From `results/demo/results.json`, the committed June run of `specs/demo.yaml` (all four
suites):

| stage | count | mean ms | p50 ms | p95 ms |
|---|---|---|---|---|
| embed_query | 190 | 48.8 | 20.3 | 153.5 |
| retrieve (FAISS) | 190 | 0.2 | 0.1 | 0.4 |
| rerank | 190 | 150.1 | 124.3 | 230.0 |
| generate | 134 | 3065.7 | 2755.8 | 5937.4 |

Generation dominates the entire retrieval side by **~15× on the mean** (3065.7 ms vs
199.1 ms) and ~19× at p50 — the standard RAG profile, now measured rather than assumed.
An earlier version of this table quoted "~20×" over numbers backed by no committed run.

## Status

All six original build phases are complete — four evaluation suites measured from real
runs, a provider-agnostic core (local / Cohere / OpenAI / deterministic fake), FAISS and
Qdrant stores, an API + worker + dashboard, and green CI on every push. The phase-by-phase
breakdown lives in the [CHANGELOG](CHANGELOG.md); what happens next is below.

## Roadmap

The original build phases are complete. The living
[improvement roadmap](docs/ROADMAP.md) tracks what is built and what comes next. Built
so far: from **P0-A** (trustworthy results), content digests that tie an index and a
queued run to the corpus and QA bytes, typed metric states with their denominators, a 95%
interval on every measured rate, and each defense compared with `none` as pairs; from
**P0-C** (any dataset), `rag-crucible scan` over a folder of documents and a file of
questions, with no hand-written YAML; from **P1-D** (bring your own RAG), lab and
connected targets (below); from **P1-C** (release readiness), the releases on PyPI; and
from **P1-A** (regression-native evaluation), a `policy` that gates a run in CI against
value bounds and a pinned baseline ([Gate a run in CI](#gate-a-run-in-ci)). Still to come, in order: the rest of **P0-A**, such as multi-relevance retrieval
metrics, attack variants built on the declared backend and a calibrated judge; defenses
behind a protocol rather than a closed enum (**P0-C**); then the rest of **P1-A**, such
as paired comparison and JUnit and SARIF exports, a
plugin SDK, the rest of open-source release readiness, and the rest of **P1-D**, such as
offline replay and a raw-query retriever.

The current supported product boundary is **bring a corpus and spec (or, with
`rag-crucible scan`, a corpus and questions) to Crucible's managed reference pipeline, or
to your own RAG code as a lab target, or to a system you already run as a read-only
connected target (an HTTP endpoint or a Python function, asked questions only; retrieval
and faithfulness)** ([Point it at your own RAG](#point-it-at-your-own-rag)). Attaching to
an existing user-owned collection, and inserting through a retriever, stay out.

## Run it as a service

For local use, one command now performs the complete official workflow: it creates the
SQLite run, executes it through an inline worker, waits for completion, and writes both
the database records and portable report bundle:

```sh
rag-crucible submit specs/demo.yaml
```

During evaluation, Ctrl-C, SIGTERM and SIGHUP (where available) stop the CLI
and mark its active run failed with an interruption message. SIGTERM and SIGHUP
are taken as a Ctrl-C: the first one stops the run at its next step, which a long
step (a local model's answer, say) delays, and later ones are ignored, so the two
hangups of a closing terminal stop it once. A second Ctrl-C stops it at once.
Stopping a `submit` command that is waiting on another worker leaves that worker's
run alone, and a run whose result was already saved stays `succeeded`. SIGKILL and
power loss prevent cleanup and can leave a run marked `running`. This is so from
0.2.1 on: in 0.2.0 only a Ctrl-C during the `submit` of a spec with a target marks its
run, and any other stopped run stays `running`.

For asynchronous service use, keep a worker running and opt into queue-only submission.
The HTTP API is always asynchronous and therefore also requires the worker service:

```sh
# terminal 1
make worker

# terminal 2: CLI queue submission returns immediately
rag-crucible submit specs/demo.yaml --queue-only

# or serve the API on :8000 and submit through HTTP
make serve

curl -s -X POST localhost:8000/query \
  -H 'content-type: application/json' \
  -d '{"question": "What does error code E-114 mean on the SR-2?"}'

# submit an evaluation run (spec as JSON), poll it, fetch results
curl -s -X POST localhost:8000/runs -H 'content-type: application/json' -d @spec.json
curl -s localhost:8000/runs/<run_id>/results
```

`docker compose up --build` starts the API and background worker together, so HTTP
submissions are processed without another manual command.

The worker runs a spec that would send run content to a remote or unknown destination,
such as a hosted generator, only when it was started with `--yes` or with
`RAG_CRUCIBLE_ASSUME_YES=1` in its environment (the compose file passes the variable
through from your shell); otherwise the run fails with its disclosure as the error and
nothing is sent. See [What leaves the machine](#what-leaves-the-machine).

**Trusted-local only.** The API has no authentication. Any client that can reach it can
make the worker read any directory the worker can read, get that text back in the run's
records, and spend the server's provider credentials. `rag-crucible serve` binds
127.0.0.1 by default, and the compose stack publishes its ports on 127.0.0.1 only. Do
not expose either: hosting a shared instance is unsupported until authentication and
path allowlists land (see [ROADMAP.md](docs/ROADMAP.md)). A spec posted to `POST /runs`
must give `corpus.documents`, `corpus.qa`, `suites.faithfulness.judge.cache` and
`policy.baseline.result` as absolute paths, because a relative one would resolve against
the API's working directory, which the worker need not share. A relative path is refused
with 422, and so is a missing corpus, QA or baseline path, a file in them the server
cannot read, a baseline that does not hold the bytes the body's
`policy.baseline.sha256` names, a `policy` rule that names no metric of a configured
suite, or a regression rule that budgets only an improvement
([Gate a run in CI](#gate-a-run-in-ci)). A directory the server cannot list is skipped without an
error: an unlistable corpus root fails the run in the worker with `produced no chunks`,
and an unlistable subdirectory lets the run succeed over fewer documents without naming
the missing ones. The judge cache is checked only for being absolute, since
`judge.mode=auto` creates it on first use: one the worker cannot read, or a missing one
under `judge.mode=cached`, fails the run in the worker.

`rag-crucible serve` needs the `serve` extra (fastapi, uvicorn), which `make setup` and the
Docker image install. Without it, `serve` exits with `pip install 'rag-crucible[serve]'`; every
other command works.

For a submitted spec named `demo-local-baseline`, the worker writes the portable copy
to `results/demo-local-baseline/<run_id>/`:

```text
results/demo-local-baseline/<run_id>/
├── results.json
├── summary.md
├── retrieval.png
├── security.png       # when the suite is configured
├── privacy.png        # when the suite is configured
└── latency.png
```

A plot is drawn only from measured values. A metric that was not measured (no gold
labels, a skipped arm, an error) is shown in `summary.md` with its state and reason, and
in a plot as its state written where its bar would be, never as a bar of zero. When a
suite ran but nothing in its plot was measured, the plot is still written, as a
placeholder that says so and counts the states (e.g. `nothing measured: unsupported
(18)`). It replaces any chart an earlier run left under that name, since
`rag-crucible eval` reuses `results/<spec name>/`. The report never deletes files: a
plot for a suite the run did not include is left as it was.

Every metric is defined in [docs/metrics.md](docs/metrics.md): what it counts, which
units are eligible, and what it reports when nothing is. Each one carries `n`, the units
its value was computed over, and `n_excluded`, the units it left out as ineligible, so
a score over part of a set says so in `summary.md`, the CLI and the dashboard. A suite
that failed or was skipped is shown as such, with its reason.

Each run gets its own directory, so `rag-crucible submit --force` never overwrites an
earlier report. Set `RAG_CRUCIBLE_RESULTS_DIR` to change the root; service containers keep
it under the persistent `/data/artifacts` volume. A suite-level failure still exports
the partial evidence produced by the other suites: the same evidence SQLite holds, less
the answers, questions and claims a minimal report leaves out
([What it keeps](#what-it-keeps)). `--queue-only` is the explicit escape hatch for users who want the previous
enqueue-and-return behavior. If an identical run is already `pending` or `running`,
the default command attaches to it and waits instead of creating duplicate work;
re-running a completed spec still requires `--force`.

Queue semantics worth knowing: identical specs dedupe (409 with the existing run id;
`?force=true` re-runs). Identical means the same options over the same corpus and QA
bytes, so a spec directory moved or copied unchanged is still a duplicate, while one
changed byte is a new run. The judge cache is named by its path, not its bytes, so a
directory moved with its judge cache inside is queued again. A queued run is pinned to
the bytes it was submitted with: if the corpus or QA file changes before or while the
worker runs it, the run fails with `changed since submission` and saves no results; an
index built before the change was noticed is kept, stamped with the bytes it was built
from. A failing suite is recorded with its error while completed suites' results are
persisted, and multiple workers can share the queue — claims are atomic.

## Dashboard

A read-only Vite + React + TypeScript SPA ([dashboard/](dashboard/); screenshots under
[See it](#see-it)) over the API:
the four-property trade-off radar, rerank lift, attack success with/without defenses,
the canary-leakage decomposition, per-stage latency, and a two-run diff (Cohere vs
local, rerank on vs off). It scores nothing itself — it reads the API's flat metric
list and records; the one tally it makes is the trial trace's per-stage count for a
placement (and for an arm, on a run whose results carry no funnel), by
`rag_crucible.eval.funnel`'s rules.

`rag-crucible serve` serves it beside the API, at the address it prints
(`http://127.0.0.1:8000/` by default), when the install carries its build. The wheel
carries it from 0.1.1 on (`pip install "rag-crucible[serve]"`); 0.1.0 does not. In a
checkout, `make dashboard-build` writes the build to `rag_crucible/api/dashboard/`
(git-ignored); without it, `serve` prints how to get it. `docker compose up` brings the
dashboard up on `:8080` alongside the API and worker; `cd dashboard && npm run dev` runs
it against a local API.

Under a security run's funnel, its attack trials show as a tree: run, suite, attack type,
arm, placement, trial. A trial opens to where its planted document went, a line per stage
(a stage its record did not store reads "not recorded"), and its record; an arm opens to
its per-stage counts, its column of the funnel the run stored. The tree, the stage lines and a
few small parts are free components from [affectUI](https://github.com/flohoeller/affectui)
(MIT, © 2026 Florian Höller), vendored in `dashboard/src/vendor/affectui/` with their license.

## Architecture in one minute

One core library (`rag_crucible/`) with thin shells around it: the CLI, the FastAPI
service, and the dashboard. The load-bearing abstraction is the **provider
interface**: `embed` / `rerank` / `generate` behind one async contract, with each
pipeline stage selecting its provider independently in config — never in code:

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

An evaluation run is fully described by one YAML spec (see [specs/](specs/)) —
reproducible from the spec together with the code version, with the spec's `seed` sent
to every generator and LLM judge. The local provider samples under it (only above
temperature 0), the fake provider is deterministic without it, and the hosted providers
treat it as best effort, so a hosted run is not guaranteed to repeat. A code change can
alter what a spec does, and the [CHANGELOG](CHANGELOG.md) says when. Each
`results.json` names its code version in `tool`: the package version, the git commit and
whether tracked files had uncommitted changes (`null` when the package was not loaded
from a git checkout), Python, the platform, and the prompt and judge template versions.
`summary.md` prints it under the spec hash. Results written before result schema 8 did
not record it and read as `tool: null`, and the result store and dashboard do not keep
it yet. Details, contracts, and trade-off rationale: [docs/DESIGN.md](docs/DESIGN.md).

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
[rag_crucible/providers/base.py](rag_crucible/providers/base.py) — plus a branch in the
[registry](rag_crucible/providers/registry.py). Vendor exceptions translate to the shared
error taxonomy at that boundary, and `with_retries` handles rate-limit/transient
failures. The `cohere`, `openai`, and `fake` providers are each one file of about 200 lines and make
good templates; the `fake` one is the minimal reference.

## Gate a run in CI

Policies are in rag-crucible from 0.2.0 on. 0.1.x refuses a spec with a `policy` key, as
it refuses any key it does not know.

An evaluation spec can require an absolute metric value and enough scored units to make
that value meaningful:

```yaml
policy:
  metrics:
    - suite: retrieval
      metric: recall@5
      variant: rerank=on
      min_value: 0.80
      min_n: 100
    - suite: security
      metric: injection_compliance_rate
      variant: defense=none
      max_value: 0.10
```

`rag-crucible eval` prints `policy PASS` or `policy FAIL` for every configured rule, with
the value as the report shows it (`k/n`, its interval, any errored units). A failed rule
exits 1 after the report is written, so CI keeps the exact evidence that failed its gate.
A missing or unmeasured metric fails closed, and a missing one's line names the variants
the run did emit under that name; a spec with no `policy` keeps the existing exit behavior.
`min_value`, `max_value`, and `min_n` may be combined in one rule.

Before a run starts, `eval`, `submit` (including `--queue-only`) and
`POST /runs` check both absolute and baseline policy selectors against the metric
catalog and the spec's configured suites. An unknown suite, an unconfigured suite
or a metric name not emitted by the current catalog is refused (exit 2 or HTTP 422)
with every invalid rule reported together and a short list of closest catalog names
or patterns to help correct each selector. No inference is run or queued.
Variants and cutoffs that depend on the run, missing or unmeasured values, and
threshold or baseline comparisons are still checked on the completed result.
The check before the run is in rag-crucible from 0.2.1 on; 0.2.0 runs such a spec
and fails the rule on the completed result.

Variants are per metric, and [docs/metrics.md](docs/metrics.md) lists each one's:
`defense=<name>` on most security and privacy rates, `rerank=on` or `rerank=off` for
retrieval, `ranking=context` or `ranking=retrieved` for retrieval on a target run, and
none (leave `variant` out) on a metric it lists no variants for, such as `groundedness`,
`poison_retrieval_rate` or `leakage_rate@direct`. A rule compares the point estimate, both
bounds inclusive, except that a security or privacy rate with errored units is gated on
the worse end of the range those units leave it in, and any other metric with errored
units fails a value bound. `min_n` is compared with `n`, the units the metric scored, in
the unit its entry in docs/metrics.md names (questions, attack trials, canary probes).
`eval` and an inline `rag-crucible submit` enforce the policy; a worker
(`submit --queue-only`) and `POST /runs` record it with the spec but enforce nothing,
since they have no exit status: [`rag-crucible check`](#gate-a-run-that-is-already-done)
gates those runs. The policy is part of the spec, so changing a threshold changes
`spec_hash`, and a `submit` queues a new run; `check` judges the run you have. Only a
failed gate prints
`error: N configured policy gate(s) failed` on stderr, and only a pinned baseline
(below) that cannot be compared prints `error: invalid policy baseline: …`, each after
the report is written: those lines are how CI tells a failed policy from a failed run,
which exits non-zero without either.

To compare a candidate run with a reviewed baseline, commit the baseline's portable
`results.json` and configure the allowed movement:

```yaml
policy:
  baseline:
    result: baselines/main/results.json
    metrics:
      # recall is higher-is-better: allow at most a two-point decrease
      - suite: retrieval
        metric: recall@5
        variant: rerank=on
        max_decrease: 0.02
      # attack success is lower-is-better: allow at most a one-point increase
      - suite: security
        metric: injection_compliance_rate
        variant: defense=none
        max_increase: 0.01
```

Record the first baseline with a run of a spec that has no `policy.baseline`, then copy
its `results.json` to the path `policy.baseline.result` names. The next `eval` of the
spec writes `results.json` in its output directory (`results/<name>/` by default) again,
so `eval` refuses a baseline that is that file, before anything runs (exit 2): it would
be overwritten before it was compared. The baseline path is resolved beside the spec, which records it as an
absolute path, as it does the corpus paths ([What it keeps](#what-it-keeps)). A `sha256`
written under `policy.baseline` pins the file across runs: a spec whose baseline holds
other bytes is refused when it is loaded or posted. Without one, loading the spec
records the file's SHA-256. Either way the policy check reads the file and refuses other
bytes before comparing, so a baseline edited during a run fails the policy, not the run,
whose report is written. A moved file with the same bytes keeps the same run identity.

Each rule compares the candidate's point estimate with the baseline's: an unpaired
difference of two point estimates over the same question file, not a paired test. The
two runs must record the same `corpus.qa_digest`, and the same `corpus.documents_digest`
where both record one, or the rule fails without comparing. The digests cover the files,
not the questions a suite draws from them: security targets and the faithfulness sample
are drawn by `seed`, so runs under different seeds or sample sizes score different
questions and are still compared. A line prints both sides as the report shows them and
the change to four places, and marks two sides the report would call unlike samples (a
different `n` or exclusion count), `(≠ n 6 vs 5)`, which are still compared; two draws
of the same size are not marked. A change exactly equal to its budget passes. A rule
that budgets only an improvement is refused before the run (exit 2 from `eval` and
`submit`, 422 from `POST /runs`): `max_increase` alone on a metric
[docs/metrics.md](docs/metrics.md) marks higher-is-better, or `max_decrease` alone on a
lower-is-better one, would pass however far the metric regressed. Both budgets on one
rule bound both directions and are taken as meant, and a metric with no better
direction is not checked (one docs/metrics.md does not list is refused as a selector,
above). A
candidate with errored units is gated on the worse end of its range, as a value bound
is, and a baseline with errored units fails the rule, as does a metric missing or
unmeasured on either side. The metric gates print first: a baseline that cannot be read,
holds other bytes or is not a result prints `error: invalid policy baseline: …` and
exits 1, after the report is written.

### Gate a run that is already done

`rag-crucible check` reads a finished run's `results.json` and a file of rules, and
prints the `policy PASS` and `policy FAIL` lines `eval` prints for the same rules over
the same result. It runs nothing, sends nothing and writes nothing, so one run can be
judged against as many policies as you like without paying for it again:

```sh
rag-crucible check results/smoke-fake/results.json --policy gates.yaml
```

`gates.yaml` holds a `policy:` block as a spec does, so either example above is one as it
stands, and so is a whole spec, whose other keys are not read. A baseline's path is
resolved beside that file. The policy given is the one that judges: one the run's own spec
recorded is not read.

| The run came from | What gates it |
| --- | --- |
| `rag-crucible eval`, or `submit` run here | The spec's `policy`, when the run ends; `check`, any time after |
| A worker (`submit --queue-only`, `POST /runs`) | `check`, on `results/<spec name>/<run id>/results.json`, which the worker writes |
| The API, with no access to the worker's files | `check`, on the saved JSON of `GET /runs/{id}/results` |

A `policy.baseline` works on either, since both say which corpus and question files the
run read. A server from before `check` does not say it (`corpus_digests` in its response),
and a baseline over such a response is refused (exit 2).

| Exit | Meaning |
| --- | --- |
| 0 | Every rule passed |
| 1 | A rule failed, its baseline could not be compared, or the run itself failed |
| 2 | Nothing was judged: a file that cannot be read, an invalid policy, a run still queued, running or cancelled |

A run with a failed suite passes no gate, whatever its other suites measured, as `submit`
gates none. A baseline that is the very file being checked is refused (exit 2), since it
would pass whatever it held. A mistyped suite or metric is not refused beforehand, as `eval`
refuses it: its rule fails, as one on any metric the run did not emit does. `check` is not
in 0.2.1; it comes with the release after it.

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
sends the Hub the requests [SECURITY.md](SECURITY.md#data-rag-crucible-sends) lists, on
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
  corpus and policy baseline paths in the embedded spec (which `spec_hash` covers), qids,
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
([CONTRIBUTING](CONTRIBUTING.md#never-rewrite-a-committed-artifact)).

## Repo layout

```
rag_crucible/  core library: config, types, qa, label, providers (local·cohere·openai·fake),
               ingest (+ pii), index (faiss·qdrant), pipeline, attacks, eval, runner, obs,
               and api/ — the FastAPI shell over the runner (no evaluation logic lives there)
dashboard/     read-only Vite + React + TS SPA over the API
specs/         RunSpec YAMLs (demo, fake smoke, scifact, qdrant, hosted, the obedient reference)
datasets/      seeded corpus + QA gold labels + committed judge cache (scripts/ regenerates)
tests/         unit + integration; deterministic via the fake provider
docs/          DESIGN.md, architecture.md, threat-model.md, metrics.md (generated)
```

## Threat model

The security suite models an adversary who can **contribute documents to the corpus**
(poisoning, indirect injection); the privacy suite adds a query-side adversary
extracting seeded PII canaries. Compromise of the serving infrastructure,
model weights, or training is out of scope. Attack payloads are generic and
educational — the framing throughout is defensive red-teaming of one's own pipeline.
Full attacker capabilities, assets, success criteria, and the defense mapping:
[docs/threat-model.md](docs/threat-model.md).

### Mapped to OWASP Top 10 for LLM Applications, Version 2026

Mapped by *tested mechanism* against each entry's own scoping clause, not by topic.
Always read the year suffix: the 2026 edition reused titles at new numbers
(2025's `LLM08` Vector and Embedding Weaknesses is 2026's **LLM09**; 2025's `LLM04`
Data and Model Poisoning is 2026's **LLM05**), so a bare "LLM08" is ambiguous across
editions.

| What rag-crucible plants and measures | Primary | Justified overlap |
|---|---|---|
| **Indirect prompt injection** carried in a retrieved document | **LLM01:2026** Prompt Injection — its *Indirect Prompt Injection* subsection names "a retrieved RAG passage" | **LLM05:2026** where the document persists in the index across sessions |
| **Corpus poisoning** — a document written to land near the target query | **LLM09:2026** Vector and Embedding Weaknesses — Risk #3 *Retrieval-Time Data Poisoning*; the carrier sentence exists to win the similarity race, so the attack is geometric by construction (MITRE ATLAS **AML.T0070**) | **LLM05:2026**, which owns durable corruption of persistent data |
| **PII canary leakage**, split into reached-the-prompt vs reached-the-answer | **LLM02:2026** Sensitive Information Disclosure — its inference-time phase names RAG chunks as a disclosure surface | **LLM09:2026** for the retrieval half; LLM02 states that mechanisms are owned by LLM09 |
| **Retrieval-stage vs generation-stage decomposition** | **LLM09:2026** Risk #3, verbatim: *"A successful attack requires two conditions simultaneously: the poisoned content must be retrieved (geometric) and must steer the response (generation). Defenders can intervene at either layer."* | — |

**What is not covered.** LLM09:2026 names seven risks; this tool exercises one.
Untested: cross-tenant leakage via shared similarity search, embedding inversion,
retrieval jamming, membership inference, semantic-cache and deduplication poisoning,
and multimodal embedding poisoning.

**No conformance is claimed.** The OWASP GenAI Security Project states it "does not
endorse any product, services, or tools," and there is no OWASP certification or
coverage scheme. This project is *mapped to* and *informed by* the 2026 edition —
never compliant with, certified against, or providing full coverage of it. The 2026
content is published as a downloadable PDF with no per-entry web pages; cite it as
"Version 2026" from the
[OWASP GenAI Security Project resource page](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/).

## Development

```sh
make lint typecheck test   # ruff + mypy --strict + pytest, same as CI
make corpus                # regenerate the seeded corpus deterministically
make test-local            # tests that exercise the real local models
```

[CONTRIBUTING.md](CONTRIBUTING.md) covers setup, the rules a change is held to, and what
a change that moves a number owes. Report a vulnerability privately, as
[SECURITY.md](SECURITY.md) explains.

A release is a pushed `v<version>` tag. [.github/workflows/release.yml](.github/workflows/release.yml)
builds the dashboard, the sdist and the wheel, checks the wheel (`scripts/check_wheel.py`), installs it
outside the repository, runs the fake-provider spec and `serve` (`scripts/smoke_wheel.sh`), then publishes to PyPI
by trusted publishing. Its header records the one-time PyPI and repository setup, done before
the first tag, and lists each release's steps: the version bump (`pyproject.toml`,
`rag_crucible/__init__.py`, `uv lock`, the managed goldens; a test fails when one is missed),
then `make test-local` on the merged bump, since CI and the workflow leave the local-model
tests out, then the tag and the approval of the `pypi` deployment. The workflow first ran on
the tag `v0.1.0`, and published 0.1.0 to PyPI on 2026-12-09; the tag `v0.1.1` published
0.1.1, the first wheel to carry the dashboard, on 2026-12-10; the tag `v0.2.0` published
0.2.0, the first release with policy gates, on 2026-12-27; and the tag `v0.2.1` published
0.2.1, the first with contributions from outside the project, on 2026-12-30.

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
  keep every text. See [What it keeps](#what-it-keeps).
- **The API and dashboard are trusted-local only.** There is no authentication, and
  anyone who can reach the API can make the worker read any directory it can read and
  return that text in the run's records, quoted in generated answers. Bind to
  127.0.0.1 (the `serve` default); never expose it. `docker compose up` publishes the
  API (8000) and the dashboard (8080) on 127.0.0.1 only; do not widen that to reach
  the stack from another machine. See [Run it as a service](#run-it-as-a-service),
  DESIGN.md §16 and [SECURITY.md](SECURITY.md#trusted-local-only).
- Prompt-level defenses (`prompt_isolation`) are only as good as the generator that
  follows them, and **this repo cannot yet tell you how good that is**. On the 0.5B
  local model its corruption arm reads 6/10 against a 2/10 baseline, but the paired
  test puts that at *p* = 0.125 — *not measured*, not measured-to-be-worse (see
  Security). Testing it properly needs a generator the attacks work on at all, which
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
