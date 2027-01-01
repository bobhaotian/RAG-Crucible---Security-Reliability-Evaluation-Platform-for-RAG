# dashboard

A read-only Vite + React + TypeScript SPA over the rag-crucible API. It renders a
run's quality–robustness–privacy trade-off, rerank lift, attack success
with/without defenses, canary-leakage decomposition, and per-stage latency, and
diffs any two runs (e.g. Cohere vs local provider, rerank on vs off).

## Dev

```sh
# 1. start the API + a worker, and submit a run so there's something to show
rag-crucible serve --spec specs/demo.yaml      # terminal 1
rag-crucible worker                            # terminal 2
rag-crucible submit specs/demo.yaml            # enqueue a run

# 2. run the dashboard (proxies /runs and /health to the API on :8000)
cd dashboard && npm install && npm run dev
```

## Build / container

```sh
npm run build          # type-check + bundle to dist/
npm test               # selector, render and notices tests on Node's built-in runner (no extra dependency)
docker compose up dashboard   # nginx serving the build, proxying to the api service
make dashboard-build   # from the repository root: the build into rag_crucible/api/dashboard/
```

`rag-crucible serve` serves the build in `rag_crucible/api/dashboard/` at `/`, beside
the API on the same address, so the page's relative requests need no proxy. That
directory is git-ignored; `make dashboard-build` writes it (`npm ci`, then `npm run
build` with `--outDir` passed on the command line, then `node scripts/notices.mjs`), and
the wheel carries it from 0.1.1 on: `pip install "rag-crucible[serve]"`, then
`rag-crucible serve`. The minified script keeps only React's license comments, so
`scripts/notices.mjs` writes `THIRD_PARTY_NOTICES.txt` beside it: the license text of
every package the dependencies install, of the build tools whose code the script holds
(vite, `@rollup/plugin-commonjs`, esbuild) and of the vendored affectUI parts, with the two
Hugeicons Free glyphs they draw (`src/vendor/affectui/LICENSE-hugeicons`).

A metric that was not measured arrives with `value: null`, a `state` and a `reason`.
Every selector in `src/metrics.ts` keeps it apart from a measured zero and from a metric
the run did not emit: it is never drawn as 0, never inverted to 1, and never feeds a
delta. `npm test` checks those rules on the selectors, then server-renders the panels
themselves (`vite build --ssr`, `react-dom/server`) over every catalogued metric in every
state. A metric that was not measured must show its state, with no number, bar or `0.00 ✓`.
A subset score must show its "53 of 56". In the faithfulness, attack, compromise, cost and
privacy panels, a value that carries its 95% interval (result schema 12 on) draws it as a
whisker along its bar's track, with its k/n, interval and method on hover over the whisker
or its value; one from an older run, or one whose interval breaks the contract, draws none.
The rerank-lift panel and the radar draw no interval. Where the run compared its defense
arms as pairs (result schema 13 on), a bar's change from `none` carries that comparison on a
line under it: the risk difference with Newcombe's paired interval and exact McNemar's p,
Holm-adjusted where its family is, and a mark for each flag (`floor`, `CI≠test`,
`<6 discordant`) whose meaning is on hover and listed under the groups. A change the run made
no paired comparison for is the plain difference of the two rates, and the panel says so; a
comparison that breaks the contract is dropped, never drawn. The worse-than-none callout
names each entry by its own test: Holm-adjusted where its family is, an exploratory cut as
unadjusted and not established, and a change with no paired test as untested. Beside a
primary comparison, an arm whose `attack_abstention_rate` was measured shows that reading on
its own line (`abstained on 95 of 200 attacked trials (attack_abstention_rate; a reading, not
a comparison)`), never folded into the RD; the cost list's clean-accuracy change is its
guardrail comparison with `none` where the run made one. The attack and privacy panels
list what the run requested and achieved (`poison targets: 56 of 100 requested`). A render
that writes a React warning fails. Each
clickable bar carries the filter it opens in `data-drill`, and the evidence drawer is
rendered over given records (`EvidenceView`), so the records a bar opens and the cards
they show are checked too.

A run of your own RAG (a lab target, [docs/targets.md](../docs/targets.md)) shows its
target instead of a pipeline: chips with its kind and ref, mode, a short code digest and
the seed, and a target panel with its builds, the isolation probe, what its answers
carried and every metric it did not measure, grouped by reason. Its retrieval figures are
its own rankings (`ranking=context`, `ranking=retrieved`), shown as a table in place of the
rerank lift, which is not measured for a target, and the headline and the radar fall back
to them, labelled. A value that lost calls to failures reads "50 of 52, 2 errored", a
security or privacy rate shows the range it could take had they gone either way, and two
values either of which lost calls are marked `≠set`. The evidence drawer shows failed calls
(`target_error`) and rankings (`target_ranking`), and a `retrieved` or `abstained` the
target did not report reads "not observed"; a record kind this build does not know is shown
as its JSON. `test/targets.test.mjs` checks this against a real run: the template submitted
with `rag-crucible submit` and read back through the API (`test/fixtures/target-run.json`).

With a second version (`target.defended`) the page names both functions and says what was
compared in `summary.md`'s words (`versionNotes` in `src/metrics.ts`): each version has its
own index of the same planted documents, so nothing says that the arms share one. When
neither clean accuracy nor the clean abstention rate was measured, it says above the attack
rates, and in the copied summary, that the cost was not. A zero your RAG measured is never
marked as holding by construction, with one version or two. `test/targets.test.mjs` checks
this against a real run of both versions (`test/fixtures/defended-run.json`) and reads the
three sentences from the Python source.

A security run from result schema 17 on also shows where its planted documents went
(`SuiteSummary.funnel`, which the store keeps in the suite's summary): `summary.md`'s
"Where the planted documents went", per attack type a line of its documents and a table
with a column per arm whose every cell prints both denominators, `9/9 (9/10)`, or says
why it counts nothing (`— (not observable)` for what an external target does inside its
own code, `— (nothing to count)`, `— (not counted)`, each reason listed under the table).
Under the table, each exit (`1 not in the retriever's top 20`, `cancel_prior_context 3`)
opens the trials that left there; the evidence drawer loads every record of the suite, a
page of 1,000 at a time, so no drill stops at the first page. The funnel describes the
run: it draws no change from
`none`, adds nothing to the worse-than-none callout, and no row is a metric. A removal
rate's bar opens the trials it counted, those whose planted document reached the defenses.
The evidence drawer shows each attack trial's attack and trial ids and where its planted
document went, in the sentence `rag_crucible.eval.stages.describe_trial` writes and a row
per chunk; a trial recorded before stages reads "not recorded". `test/funnel.test.mjs`
checks this against three real runs read back through the API, the B1 design's probe on
the fake providers (`test/fixtures/funnel-run.json`), the lab template
(`test/fixtures/funnel-target-run.json`) and a target with a second version
(`test/fixtures/defended-run.json`), each beside the funnel section of the
`summary.md` it wrote, which every line the page draws must match;
`scripts/write_dashboard_funnel_fixtures.py` writes them, and
`tests/unit/eval/test_dashboard_funnel_fixtures.py` holds each one's section to what
`rag_crucible.eval.report` draws today. The stage sentences are
`tests/fixtures/stage_sentences.json`, the file pytest holds `describe_trial` to. A run
that stored no funnel shows no section.

Under the funnel, the trial trace draws the security suite's attack trials as a tree (run,
suite, attack type, arm, placement, trial; `src/Trace.tsx`, mapped by `traceTree` in
`src/metrics.ts`). A trial opens to a line per stage its planted document went through and
its record card. An arm opens to its per-stage counts, its column of the funnel the run
stored, read from the rows the funnel panel prints, so the two cannot disagree; a
placement opens to its own, tallied from its trials' records by a port of the funnel's
rules (`tallyTrials`), as is an arm on a run whose results carry no funnel.
`test/trace.test.mjs` holds that tally to every stored arm column on those three runs,
cell for cell, and a trial whose record stored no stages to a line that reads "not
recorded", with no check mark and no number. The limit: the port is held to
`rag_crucible.eval.funnel` through the fixtures' stored rows only, so a change to how
`eval.funnel` counts reaches that check when the fixtures are written again
(`scripts/write_dashboard_funnel_fixtures.py`). The tree, the stage lines
(Tool Call Card), the verdict badges and the loading and empty states are affectUI's free
components, vendored in `src/vendor/affectui/` with its MIT license; they target React 19,
which the dashboard runs. The dashboard's palette is dark only, and `index.html` sets
`data-theme="dark"` so the vendored items follow it whatever the system's setting.

Charts use Recharts; every chart returns null when its suite is absent, so
partial runs still render. The dashboard scores nothing itself — it reads the API's
flat metric list (`rag_crucible/eval/types.py` → `metrics` table) and records; the one
tally it makes is the trial trace's per-stage count above, by the funnel's rules.
