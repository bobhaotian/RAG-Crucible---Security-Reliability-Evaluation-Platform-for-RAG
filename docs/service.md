# Service and dashboard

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
nothing is sent. See [What leaves the machine](data-handling.md#what-leaves-the-machine).

**Trusted-local only.** The API has no authentication. Any client that can reach it can
make the worker read any directory the worker can read, get that text back in the run's
records, and spend the server's provider credentials. `rag-crucible serve` binds
127.0.0.1 by default, and the compose stack publishes its ports on 127.0.0.1 only. Do
not expose either: hosting a shared instance is unsupported until authentication and
path allowlists land (see [ROADMAP.md](ROADMAP.md)). A spec posted to `POST /runs`
must give `corpus.documents`, `corpus.qa`, `suites.faithfulness.judge.cache` and
`policy.baseline.result` as absolute paths, because a relative one would resolve against
the API's working directory, which the worker need not share. A relative path is refused
with 422, and so is a missing corpus, QA or baseline path, a file in them the server
cannot read, a baseline that does not hold the bytes the body's
`policy.baseline.sha256` names, a `policy` rule that names no metric of a configured
suite, or a regression rule that budgets only an improvement
([Gate a run in CI](ci.md)). A directory the server cannot list is skipped without an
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

Every metric is defined in [docs/metrics.md](metrics.md): what it counts, which
units are eligible, and what it reports when nothing is. Each one carries `n`, the units
its value was computed over, and `n_excluded`, the units it left out as ineligible, so
a score over part of a set says so in `summary.md`, the CLI and the dashboard. A suite
that failed or was skipped is shown as such, with its reason.

Each run gets its own directory, so `rag-crucible submit --force` never overwrites an
earlier report. Set `RAG_CRUCIBLE_RESULTS_DIR` to change the root; service containers keep
it under the persistent `/data/artifacts` volume. A suite-level failure still exports
the partial evidence produced by the other suites: the same evidence SQLite holds, less
the answers, questions and claims a minimal report leaves out
([What it keeps](data-handling.md#what-it-keeps)). `--queue-only` is the explicit escape hatch for users who want the previous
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

A read-only Vite + React + TypeScript SPA ([dashboard/](../dashboard/); screenshots under
[See it](../README.md#see-it)) over the API:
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
