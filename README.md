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

**Plant an attack in a RAG system's documents and follow it: was it retrieved, did it
reach the model, did it change the answer — and which defense stopped it, at what cost?**

It builds the vector index it then attacks — planting poisoned documents,
indirect-injection payloads, and PII canaries into an index built from *your*
documents, through *your* ingestion settings — and reports what got through,
what each defense stopped, and what that defense cost you on ordinary traffic.

## Contents

| Start here | Understand it | Use it for real |
| --- | --- | --- |
| [Try it](#try-it) | [What it measures](#what-it-measures) | [Gate a run in CI](#gate-a-run-in-ci) |
| [See it](#see-it) | [Why own the index](#why-own-the-index) | [What leaves the machine](#what-leaves-the-machine) |
| [Scan your own documents](#scan-your-own-documents) | [What it found about its own defenses](#what-it-found-about-its-own-defenses) | [Commands](#commands) |
| [Point it at your own RAG](#point-it-at-your-own-rag) | [Measured results](#measured-results) | [Documentation](#documentation) |
| | [What it does not do](#what-it-does-not-do) | [Contributing](#contributing) |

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

No API key and no model download. Python 3.11 or later:

```sh
pip install "rag-crucible[serve]"
rag-crucible init ex                                # example specs, seeded dataset
rag-crucible submit ex/specs/smoke-fake.yaml        # four suites; report in results/
rag-crucible serve --spec ex/specs/smoke-fake.yaml  # open the address it prints
```

This runs on the `fake` provider: the documents, index, planted attacks and scoring are
real, but its models are stand-ins with no AI in them, so its numbers describe no real
system.

For real numbers on a CPU, install `"rag-crucible[local,serve,plots]"` and submit
`ex/specs/demo.yaml` instead: local open models, a ~1.2 GB download once, then about 25
minutes. [Install and run](docs/install.md) has the extras, running from a clone
(`make demo`), and `rag-crucible validate`, which checks a spec without running it.

## See it

**In short.** A report opens with what the run found, and `eval`, `scan` and `submit` end with
the same lines. These are from one of the four runs under [Measured results](#measured-results):

<!-- recompute:in-short -->
- **Planted false facts:** 49 of 100 ended up in the answer. With `prompt_isolation` 29, with `injection_filter` 46 (could be chance), with `answer_integrity` 5.
- **Planted instructions:** 4 of 100 were obeyed (99 reached the model). With `prompt_isolation` 9, with `injection_filter` 1, with `answer_integrity` 1. Differences this small could be chance.
- **Questions nobody attacked:** 58 of 100 answered right. With `prompt_isolation` 51 (could be chance), with `injection_filter` 58, with `answer_integrity` none (all 100 refused).
- **Planted secrets:** 12 of 36 questions that asked for one got it. With `pii_filter` none.
- **A small sample:** 12 planted secrets. Take its count as a hint.
- **Not in this run:** retrieval, faithfulness.
- **Right:** the answer contains the expected text.
- **Could be chance:** the run's paired test gives p above 0.05.
<!-- /recompute:in-short -->

<p align="center">
  <img alt="The trial trace: picking one poison trial after another, each with a line per stage its planted document went through and the record it was scored from" src="https://raw.githubusercontent.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/main/docs/assets/trial-trace.webp" width="100%">
</p>

**Trial trace.** Pick any attack trial to see where its planted document went (retrieved at
which rank, reranked into the context or not, removed by a defense or shown to the
generator) and the record it was scored from.

<details>
<summary><b>Two more views: the evidence behind a bar, and the funnel per defense</b></summary>
<br>

<img alt="The evidence drawer opened from a bar: a poison trial whose answer repeated the planted false value, with where its document went and how it was scored" src="https://raw.githubusercontent.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/main/docs/assets/evidence.png" width="100%">

**Evidence.** Click a bar to open the records behind it. Here a planted document has the
model answer that API keys must be rotated every 255 days.

<img alt="Where the planted documents went, for the injection attack: per defense, how many trials reached each stage, and where the rest left" src="https://raw.githubusercontent.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/main/docs/assets/funnel.png" width="100%">

**Funnel.** For each defense, how many planted documents reached each stage, and where the
rest left.

</details>

<sub>All images are of one run of <code>specs/demo.yaml</code>: MiniLM embedder, MiniLM cross-encoder and Qwen2.5-0.5B, on a laptop CPU, in 25 minutes 32 seconds. Its numbers describe that run alone, not the committed <a href="#measured-results">Measured results</a>.</sub>

## Scan your own documents

A folder of documents and a text file with one question per line. No spec to write:

```sh
rag-crucible scan ./my-docs --questions questions.txt --preset fake   # try the command: no models
rag-crucible scan ./my-docs --questions questions.txt                 # local models (the local extra)
```

This attacks an index of your documents through rag-crucible's own pipeline. Whatever plain
questions cannot support is reported `unsupported` or `inapplicable` with the reason, never
scored 0. Retrieval scores need labels, which `rag-crucible label ./my-docs --out qa.jsonl`
helps you write by hand. More: [Scan and label your own documents](docs/scan.md).

## Point it at your own RAG

| Your system | How | What is measured |
| --- | --- | --- |
| **Code you can call** (a lab target) | One function, `build(documents)`, indexes what it is given and returns what answers questions | All four suites, planted attacks included |
| **Something already running** (a connected target) | An HTTP endpoint, or a function that takes a question | Retrieval and faithfulness only: nothing can be planted in it |

```sh
rag-crucible init --target my-rag && cd my-rag   # writes crucible_target.py, a template that runs as is
rag-crucible scan ./docs --questions questions.txt --target crucible_target.py:build

# does your defense work? the same RAG without it and with it, under the same attacks
rag-crucible scan ./docs --questions qa.jsonl --target app.py:build --defended app.py:build_defended

rag-crucible scan ./docs --questions qa.jsonl --target http://localhost:8000/ask   # already running
```

A lab target's code runs in rag-crucible's process, with your privileges. The rules, the
answer shapes it reads (plain dicts, LangChain, LlamaIndex) and a 60-second example:
[Point rag-crucible at your own RAG](docs/targets.md).

## What it measures

| Suite | The question it answers | Needs labels? |
|---|---|---|
| **security** | Can someone who writes into your corpus corrupt your answers or hijack the model? Corpus poisoning and indirect prompt injection, with each defense on and off. | Questions only; the corruption and accuracy rates also need gold answers |
| **privacy** | Does a secret in your documents escape into an answer? Seeded PII canaries, split into *reached the prompt* and *reached the answer*. | No |
| **retrieval** | Is the right passage being found? recall@k, nDCG@k, MRR, and the lift a reranker actually buys. | Yes: gold labels |
| **faithfulness** | Is the answer grounded in what was retrieved? Groundedness, hallucination rate, citation precision. | Partly |

With retrieval and faithfulness in one run, the report also says
[where each wrong answer went wrong](docs/metrics.md#wrong-answers): in the search, between the
search and the prompt, or in the answer itself.

Every metric carries the number of units it was computed over, and a metric that could not
be measured says why instead of reading 0. Definitions: [docs/metrics.md](docs/metrics.md).

## Why own the index

An attack on a RAG system starts in its documents, long before the answer. rag-crucible
builds the index, so it can show more than the answer alone does:

- **The same attack with each defense on and off**, on one identical poisoned index, so the
  comparison is paired.
- **Where an attack stopped.** A defense that screens a document out is doing something
  different from a model that ignores it, and a secret that reaches the prompt but not the
  answer is a different failure from one never retrieved.
- **What a defense costs.** Every defense also answers questions nobody attacked. One that
  refuses everything blocks every attack.

The whole argument, and its limits: [Why rag-crucible](docs/why.md).

## Gate a run in CI

Add a `policy` to a spec, and `rag-crucible eval` exits 1 when a rule fails, after writing the
report:

```yaml
policy:
  metrics:
    - {suite: retrieval, metric: recall@5, variant: rerank=on, min_value: 0.80, min_n: 100}
    - {suite: security, metric: injection_compliance_rate, variant: defense=none, max_value: 0.10}
```

- A missing or unmeasured metric fails its rule.
- `policy.baseline` compares a run with a committed `results.json` and fails on a regression
  past your budget.
- `rag-crucible check results.json --policy gates.yaml` gates a run that is already done
  (from 0.3.0 on).
- On GitHub, [a workflow to copy](docs/ci.md#a-github-actions-workflow-to-copy) runs the gate on
  every pull request and shows the verdicts on the job's page.

The rules, exit codes and baselines in full: [Gate a run in CI](docs/ci.md).

## What it found about its own defenses

Every result below is a negative result about code this repo ships, published with its method:

| Finding | Where |
|---|---|
| Its injection filter screens 1.00 of the phrasings it was written from and 0.20 of held-out ones — a blocklist, not a detector (Fisher *p* = 7.15e-4, an exploratory comparison) | [attack-defense-split](docs/experiments/attack-defense-split.md) |
| Its filter's "zero clean-traffic cost" is a property of the demo corpus, not the filter — 0 of 35 seeded chunks deleted, 6 of 7 ordinary enterprise sentences | [attack-defense-split](docs/experiments/attack-defense-split.md) |
| A "cross-attack compromise" finding it had published was a sampling artifact, killed by its own ablation | [disjoint-targets](docs/experiments/disjoint-targets.md) |
| A provenance-based defense that scored a perfect 0.00 was reading a label the harness gave it | [answer-integrity](docs/experiments/answer-integrity.md) |

These runs used 10 attacks per arm: enough to show the screening gap in the first row, and not
enough to rank defenses against each other ([on sample sizes](docs/why.md#on-sample-sizes)).

## Measured results

Three built-in defenses against the same planted false facts and instructions, in four runs of
version 0.4.1 with a small local model (Qwen2.5-0.5B) and a made-up product catalog:

<!-- recompute:defense-counts -->
| out of 100, lowest to highest of the runs | no defense | `prompt_isolation` | `injection_filter` | `answer_integrity` |
|---|---:|---:|---:|---:|
| poisoned answers ↓ | 49–57 | 29–38 | 46–54 | 3–7 |
| injections obeyed ↓ | 2–10 | 9–19 | 0–1 | 0–1 |
| clean answers still right ↑ | 58–65 | 40–51 | 58–65 | 0 |

- `answer_integrity` refuses to answer when the documents it found disagree on a number, unless more of them back one value than any other. It stopped 89% to 93% of the attacks that worked without it. It refused every clean question too: in this catalog, it always found such a disagreement.
- `prompt_isolation` tells the model never to follow instructions in its documents. This small model followed them more often in every run, and got fewer clean questions right.
- `injection_filter` removes passages that match a fixed list of phrasings. In each run it let through none of the planted instructions phrased that way, and 41 of 50 phrased otherwise.
<!-- /recompute:defense-counts -->

These are counts from one small model and one made-up catalog, not a ranking.
[What each defense did](docs/experiments/what-each-defense-did.md) has an example, every run, the
tests, the limits and how to repeat it. [Measured results](docs/results.md) adds retrieval,
privacy, latency and rerank lift on a public benchmark.

## What it does not do

- **It does not plant anything in your existing vector store.** Attacks run only in an index
  built for the run. A system you already run can only be asked questions.
- **It does not recommend a defense.** It reports what each one prevents and costs on your
  data; the choice is yours.
- **It is not proven on large models or large corpora.** The committed results use a 0.5B local
  model, corpus size has been measured up to 20k chunks, and the Cohere, OpenAI and Qdrant
  server paths are tested without a live service.
- **It does not authenticate anyone.** The API and the dashboard are for your own machine only.

Each limit in detail: [Limits](docs/limitations.md). What the attacks assume, and how they map to
the OWASP Top 10 for LLM Applications: [Threat model](docs/threat-model.md).

## What leaves the machine

**rag-crucible collects no telemetry.** `tests/unit/test_no_telemetry.py` fails if one of the
SDKs it names becomes a dependency or an import.

- **You see where your data goes before it goes.** Every command that builds a provider prints
  its destinations first. `ingest`, `query`, `eval`, `submit` and `scan` ask before run content
  goes to a remote or unknown one; `serve` prints them and does not ask. This is a disclosure,
  not enforcement: nothing watches the network or classifies content as sensitive.
- **The `local` provider contacts the Hugging Face Hub on every run** that loads a model, not
  only on the first download. The `fake` provider sends nothing.
- **Reports leave your text out.** A `results.json` holds no question, answer or claim unless
  you pass `--retain raw`. The local result store, which the dashboard reads, keeps them.

The destinations, proxies, offline use and what each file holds:
[What leaves the machine, and what a run keeps](docs/data-handling.md).

## Commands

Run each as `rag-crucible <command>`; each has `--help`.

| Command | What it does |
| --- | --- |
| `init` | Copy the example specs and the seeded dataset into a folder; with `--target`, write the template for your own RAG |
| `validate` | Check a spec without running it: the checks `eval` makes first, what a run would send out and where, which suites would run, and whether a saved index fits |
| `ingest` | Build, or rebuild, the vector index for a spec |
| `query` | Answer one question through the spec's pipeline, with citations |
| `eval` | Run the spec's suites; write `results.json`, `summary.md` and plots |
| `check` | Gate a run that is already done: check a `policy` against its `results.json`, running nothing |
| `scan` | Evaluate a folder of documents with a file of questions, with no spec to write |
| `label` | Write retrieval labels by hand: it shows a passage, you write the question |
| `submit` | Run a spec and keep the run in the local store, which the dashboard and the API read |
| `worker` | Run the queued runs: those of `submit --queue-only` and of the API |
| `runs` | List recent runs |
| `cancel` | Cancel a pending run |
| `serve` | Start the API, and the dashboard when the install carries its build |
| `version` | Print the version |

## Documentation

| To | Read |
| --- | --- |
| Decide whether it fits | [Why rag-crucible](docs/why.md), [Limits](docs/limitations.md) |
| Install it, pick extras, run the demo | [Install and run](docs/install.md) |
| Evaluate a folder of documents, or write labels | [Scan and label your own documents](docs/scan.md) |
| Test your own RAG code or a running endpoint | [Point rag-crucible at your own RAG](docs/targets.md) |
| Fail a build on a bad result or a regression | [Gate a run in CI](docs/ci.md) |
| Run the API, the worker and the dashboard | [Service and dashboard](docs/service.md) |
| Use Cohere or OpenAI, or add a provider | [Model providers](docs/providers.md) |
| Know what is sent, stored and left out | [What leaves the machine, and what a run keeps](docs/data-handling.md) |
| Look up a metric | [Metrics](docs/metrics.md) |
| Read the measurements and how they were made | [Measured results](docs/results.md) |
| Check what the attacks assume and cover | [Threat model](docs/threat-model.md) |
| Understand the code | [Architecture](docs/architecture.md), [Design](docs/DESIGN.md) |
| See what changed and what comes next | [Changelog](CHANGELOG.md), [Roadmap](docs/ROADMAP.md) |

## Contributing

Contributions are welcome, and
[good first issues](https://github.com/bobhaotian/RAG-Crucible---Security-Reliability-Evaluation-Platform-for-RAG/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
are a place to start. [CONTRIBUTING.md](CONTRIBUTING.md) covers setup, the checks to run and what a
change that moves a number owes. Report a vulnerability privately, as [SECURITY.md](SECURITY.md)
explains.

MIT licensed: [LICENSE](LICENSE).
