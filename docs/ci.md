# Gate a run in CI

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

Variants are per metric, and [docs/metrics.md](metrics.md) lists each one's:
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
absolute path, as it does the corpus paths ([What it keeps](data-handling.md#what-it-keeps)). A `sha256`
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
[docs/metrics.md](metrics.md) marks higher-is-better, or `max_decrease` alone on a
lower-is-better one, would pass however far the metric regressed. Both budgets on one
rule bound both directions and are taken as meant, and a metric with no better
direction is not checked (one docs/metrics.md does not list is refused as a selector,
above). A
candidate with errored units is gated on the worse end of its range, as a value bound
is, and a baseline with errored units fails the rule, as does a metric missing or
unmeasured on either side. The metric gates print first: a baseline that cannot be read,
holds other bytes or is not a result prints `error: invalid policy baseline: …` and
exits 1, after the report is written.

## Gate a run that is already done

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
