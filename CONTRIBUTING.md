# Contributing to rag-crucible

rag-crucible is a measurement tool. Its whole value is numbers people can trust, so
most of this page is about keeping a change from moving a number without anyone
noticing. Small, well-evidenced pull requests are the easiest to review.

Found a security problem in this tool? Do not open an issue; see
[SECURITY.md](SECURITY.md). Found one in someone else's model, defense or product with
this tool? That goes to its vendor, also explained there.

## Set up

You need [uv](https://docs.astral.sh/uv/), and Node 20 for the dashboard.

```sh
uv sync            # core + dev tools: enough for every test CI runs
make setup         # adds the `local` extra (torch, sentence-transformers) for real models
cd dashboard && npm install
```

Use the Python uv installs (`.python-version` pins 3.12; CI also runs 3.11);
`pyproject.toml` tells uv to use only its own managed CPython. On macOS, a system or
Anaconda interpreter is a known source of OpenMP and MKL conflicts between faiss and
torch, which crash with a bare exit code and no traceback.
`rag_crucible/index/faiss_index.py`, the only place faiss is imported, holds the
guards; keep it the only one.

## Check your change

Run what CI runs, from the repository root:

```sh
make lint typecheck test              # ruff check + ruff format --check, mypy --strict, pytest
cd dashboard && npm run build && npm test   # when you touch dashboard/
```

CI also checks the wheel and the Docker image on every pull request. Run these too
before you open one that changes `pyproject.toml`, `uv.lock`, the `Dockerfile`, or a file the
wheel bundles (the three example specs, `datasets/seeded/`, the dashboard): a second console
script, for example, passes every check above and fails the wheel check.

```sh
make dashboard-build                # the dashboard's build, into rag_crucible/api/dashboard/ (git-ignored)
uv build --out-dir dist/ci          # the sdist, then the wheel from it; dist/ is git-ignored
uv run python scripts/check_wheel.py --require-dashboard dist/ci/*.whl  # only rag_crucible/ (examples and dashboard included) and one command
PYTHON=.venv/bin/python bash scripts/smoke_wheel.sh dist/ci/*.whl  # installs it outside the repo; init, ingest, eval, serve
docker build -t rag-crucible:ci .
docker run --rm rag-crucible:ci uv run --no-sync rag-crucible version
```

`tests/unit/test_contributing.py` fails if CI runs a check this section does not list.

`make test` uses the deterministic `fake` provider only, with no downloads, so it
gives the same result on every machine; it leaves out the few tests that load real
local models. `make test-local` runs only those tests, downloading the models on first
use. `make format` fixes lint and formatting.

A quick end-to-end check is `make demo-fake`. It writes a fresh run to
`artifacts/results/smoke-fake/`, which is git-ignored.

## The five rules

These come from the project plan and settle design arguments. A pull request that
breaks one will be asked to change, however useful the feature.

1. **Measurement integrity before metric count.** A small valid suite beats a large
   weak one. When a metric and a feature compete for the same day, the metric wins.
2. **Never invent a zero.** `unsupported`, `inapplicable`, `skipped`, `error`,
   `not_estimable` and a true zero are different states in the schema, the report,
   the API and the dashboard. A true zero must be measured. An empty sample never
   averages to 0.0, and a rate that is 0.0 by construction, whatever the run does, is
   not reported as measured (an abstention rate in an arm with no path that withholds
   an answer is `inapplicable`): each gets a state and a reason (see
   `rag_crucible/eval/measure.py`).
3. **Report, never recommend.** The tool gives a paired, honest comparison and the
   user decides. No "recommended" badge, no leaderboard the project owns, no ranking of
   third-party defenses on a corpus it chose.
4. **State the limit before a critic finds it.** Every published number carries its
   denominator, its interval, and what it does not establish. Prose included: a claim
   in the README, a docstring or a dashboard string is held to the same standard.
5. **Keep the release achievable.** Scope that cannot be finished by one developer
   ships as an abandoned repo. Anything off the critical path waits.

## Changes that move a number

If your change can alter any metric's value, state, `n` or `n_excluded`, a result
schema, a CLI flag, or documented behaviour:

- **Add a CHANGELOG entry** at the top of [CHANGELOG.md](CHANGELOG.md) saying what
  moves, for which specs, and why. Follow the existing entries.
- **Diff a smoke-fake run before and after.** Run
  `rag-crucible ingest specs/smoke-fake.yaml` and
  `rag-crucible eval specs/smoke-fake.yaml --out <scratch dir>` on both sides, compare
  every metric's value, state, `n` and `n_excluded`, and put the differences in the PR.
  Every difference must be intended.
- **Update the docs and tests in the same pull request.**
- **A bug fix comes with a test that fails without the fix.**

### Never rewrite a committed artifact

Everything under `results/` is historical evidence: the README and the experiment
pages cite those files, and tests read them. Do not regenerate, reformat or "fix" them,
even when the code that produced them was wrong. Measure again under a new run id, and
say in the docs which run a number comes from. Point evaluation output at scratch
(`--out`, `RAG_CRUCIBLE_RESULTS_DIR`, `RAG_CRUCIBLE_ARTIFACTS_DIR`; see
`rag_crucible/paths.py`). A bare `rag-crucible eval <spec>` writes to
`results/<spec name>/`, so pass `--out` unless you mean to add a new committed run.
A committed `results.json` must not contain an absolute home path
(`tests/unit/test_artifact_privacy.py` checks). A new committed run is written raw, on a
dataset the repository ships (`datasets/seeded`, `datasets/seeded-large`): a report
written with the default `--retain minimal` holds no answer or question, which the
experiment pages read. Use `rag-crucible submit --retain raw` for a run
`scripts/recompute_experiments.py --check` holds by its run-id folder (the defense
runs), and `rag-crucible eval --retain raw` otherwise. `tests/unit/test_artifact_privacy.py`
checks that a committed result that records a retention records `raw` on a shipped
dataset, and `--check` that a defense receipt does.

## Adding a metric

1. Emit it from its suite through `rag_crucible.eval.measure.rate` (or `not_measured`),
   with the state and reason an empty sample gets. Never return 0.0 for "nothing to
   measure", or for a rate that could not have been anything else in that arm.
2. Add its entry to `CATALOG` in `rag_crucible/eval/catalog.py`: what `n` counts, which
   units are eligible, what it reports when none are, which way is better, and the panel
   it is drawn in.
3. Regenerate the metric reference:

   ```sh
   uv run python -m rag_crucible.eval.catalog > docs/metrics.md
   ```

   `tests/integration/test_metric_catalog.py` fails when the catalog, the suites and
   `docs/metrics.md` disagree.
4. Give it the same panel and direction in `dashboard/src/metrics.ts` (`npm test` fails
   when either disagrees with `docs/metrics.md`), and a test in `dashboard/test/`.
5. Add the CHANGELOG entry: a new metric changes every run that emits it.

## Pull requests

- Branch from `main`; one topic per pull request.
- [Conventional commits](https://www.conventionalcommits.org/), as in the history:
  `fix(eval): ...`, `feat(cli): ...`, `docs: ...`, `test: ...`.
- Fill in the [pull request template](.github/pull_request_template.md).
  [docs/pull-request-workflow.md](docs/pull-request-workflow.md) describes review and
  merge.
- The project collects no telemetry. `tests/unit/test_no_telemetry.py` fails if one of
  the SDKs it names becomes a dependency or an import, or if `dashboard/index.html`
  loads anything from another origin. It cannot catch an SDK it does not name, so any
  analytics, tracing or crash-reporting code needs a discussion first.

## Questions

Ask about a number, a metric definition or a methodology choice with the
**Measurement question** issue template. Measurement questions are welcome: a number
you cannot explain is a finding.
