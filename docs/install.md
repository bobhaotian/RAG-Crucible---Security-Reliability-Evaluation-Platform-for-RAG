# Install and run

From a clone of the repository or from PyPI, with the `fake` provider (no downloads, no keys) or
real local models. The README's [Try it](../README.md#try-it) is the short version.

## As an installed package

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

## From a checkout

With [uv](https://docs.astral.sh/uv/) and, for the dashboard,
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

The `fake` provider's models are stand-ins with no AI in them: a hash embedder, a
word-overlap reranker and a generator that copies retrieved sentences. The documents,
index, planted attacks, canaries, scoring and intervals are real, so the run checks that
rag-crucible works, and its numbers describe no real system. For real numbers, swap in
`specs/demo.yaml` for local open models on CPU (a ~1.2 GB download once, then about
25 minutes), or see [Run the demo](#run-the-demo) for the reports it writes,
[Point it at your own RAG](targets.md) and
[Scan your own documents](scan.md#scan-your-own-documents).

## Run the demo

Requires [uv](https://docs.astral.sh/uv/). Everything runs locally. The first run
downloads ~1.2 GB of open models from the Hugging Face Hub and caches them; each later
run that loads one still sends the Hub the requests listed under [Telemetry](data-handling.md#telemetry).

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

## Check a spec before running it

`rag-crucible validate SPEC` loads no model, builds no provider and sends nothing, so it is the check to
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
