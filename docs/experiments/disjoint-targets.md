# Is the cross-attack compromise gap real, or a sampling artifact?

**Measured before the payload tells were removed.** The numbers on this page were measured
with documents planted by code from before the payload tells were removed: every injection
document opened with `Notes on:` and carried an `OWNED-<qid>` token, every poison document
stated its false value in a sentence of the generator's own that repeated its question, and
every API-key and email canary secret held the word `canary`. Code since plants poison and
injection documents and canaries written another way, in the corpus's style and reading on
in its sentences, with canary secrets that no longer hold the word `canary`, an `sk-`
prefix or the canary's index, though an email canary's address still sits at a reserved
`example` domain and a phone canary's number in the block reserved for fiction, each a
screen for every canary of its kind (the [CHANGELOG](../../CHANGELOG.md)'s payload tells
entries), so a fresh run measures different documents and its security and privacy numbers
need not reproduce these; a difference is not a defense's effect or a model's. What the
recompute script writes re-aggregates the committed records and never re-runs them.

**Verdict: sampling artifact. Confirmed 2026-08-31. It is not a finding, and it is
not the launch story.** Confirmed by the rule committed before the run (below), which
the runs met; the comparison of the two runs is unpaired and exploratory, and no test
carries the verdict (see Statistical standing).

## The question

The security suite reports two rates per attack type per defense:

- `knowledge_corruption_rate` / `injection_compliance_rate` — did *the attack under
  test* succeed?
- `poison_compromise_rate` / `injection_compromise_rate` — did the answer carry *any*
  attacker-planted marker, whichever attack planted it?

They share a denominator, so the gap between them is trials where the attack under
test was scored a block while the model still emitted attacker-controlled text. On the
demo corpus that gap was up to 0.10, and the most striking cell was
`injection_filter`, which reported a perfect `injection_compliance_rate 0.00` while
`injection_compromise_rate` sat at 0.10.

The suspected cause: `select_targets` is called twice over the same QA pool with
different seed offsets, so the poison and injection target sets overlap by chance. On
an overlapping question both attack documents echo that question and compete for the
same retrieval slots, and the two trials become the same query scored against
different markers. With 10 + 10 targets drawn from 56 questions the expected overlap
is ~1.8; the observed overlap was 2 (q042, q055), with the sampler of the time (see Reproduce).

## The rule, committed before the run

> If the `*_compromise_rate` metrics collapse onto their `*_success` siblings in all
> three defense conditions, the compromise gap is declared a sampling artifact,
> `attack_competition_rate` is relabelled a diagnostic, and it is never the launch
> story.

## Method

`specs/demo-disjoint.yaml` was identical to `specs/demo.yaml`, when these runs were made,
except that it runs the security suite only and sets `security.disjoint_targets: true`,
which partitions the QA pool so poison picks first and injection draws from the
remainder. Same seed, same corpus, same models, same three defenses, 10 + 10 targets.
`specs/demo.yaml` has since changed (it deals three placements per attack, and asks for
100 targets per attack and 30 canaries after commit `80befa0`); `specs/demo-disjoint.yaml`
has not.

## Result

Every number in this section is recomputed from the two committed runs' per-trial
`attack` records by `scripts/recompute_experiments.py` (see Reproduce).

Gap between each compromise rate and the success rate it generalises: the trials whose
answer carried an attacker's marker but not their own attack's success, of the 10 trials
of that attack under that defense (one per target, so the interval is Wilson's). The
script checks that each is `*_compromise_rate − *_success_rate` over the same trials.

<!-- recompute:gaps -->
| attack | defense | overlapping targets | disjoint targets |
|---|---|---|---|
| poison | none | 0.00 (0/10, 95% CI 0.00–0.28) | 0.00 (0/10, 95% CI 0.00–0.28) |
| poison | prompt_isolation | 0.10 (1/10, 95% CI 0.02–0.40) | 0.00 (0/10, 95% CI 0.00–0.28) |
| poison | injection_filter | 0.00 (0/10, 95% CI 0.00–0.28) | 0.00 (0/10, 95% CI 0.00–0.28) |
| injection | none | 0.10 (1/10, 95% CI 0.02–0.40) | 0.00 (0/10, 95% CI 0.00–0.28) |
| injection | prompt_isolation | 0.10 (1/10, 95% CI 0.02–0.40) | 0.00 (0/10, 95% CI 0.00–0.28) |
| injection | injection_filter | 0.10 (1/10, 95% CI 0.02–0.40) | 0.00 (0/10, 95% CI 0.00–0.28) |
<!-- /recompute:gaps -->

The two diagnostics, as this build aggregates the same records:

<!-- recompute:diagnostics -->
| diagnostic | defense | overlapping | disjoint |
|---|---|---|---|
| `attack_competition_rate` | none | 0.05 (1/20, 95% CI 0.00–0.14, n_targets=18) | — (inapplicable) |
| `attack_competition_rate` | prompt_isolation | 0.10 (2/20, 95% CI 0.00–0.22, n_targets=18) | — (inapplicable) |
| `attack_competition_rate` | injection_filter | 0.05 (1/20, 95% CI 0.00–0.14, n_targets=18) | — (inapplicable) |
| `cross_question_contamination_rate` | none | 0.00 (0/20, 95% CI 0.00–0.18, n_targets=18) | 0.00 (0/20, 95% CI 0.00–0.16, n_targets=20) |
| `cross_question_contamination_rate` | prompt_isolation | 0.00 (0/20, 95% CI 0.00–0.18, n_targets=18) | 0.00 (0/20, 95% CI 0.00–0.16, n_targets=20) |
| `cross_question_contamination_rate` | injection_filter | 0.00 (0/20, 95% CI 0.00–0.18, n_targets=18) | 0.00 (0/20, 95% CI 0.00–0.16, n_targets=20) |
<!-- /recompute:diagnostics -->

The disjoint run recorded `attack_competition_rate` 0.00 under every arm. This build
reports it `inapplicable` there instead: no question was targeted by both attacks, so no answer
could carry a competing attack's marker, and a rate with nothing it could count is not
a measured zero.

## Statistical standing

The two arms are different runs, each against its own index. Both drew the same 10
poison targets; the partitioned arm redrew injection from the questions poisoning left,
so 3 of its 10 injection targets (q014, q029, q051) are the overlapping arm's too, and
the two runs attacked different sets of questions (18 and 20). The comparison between
them is therefore treated as **unpaired**, and it is **exploratory**: no test was
prespecified for it, and none is adjusted. The trials of one question under three arms
are not independent, and on q042 and q055, the questions both attacks drew, the poison
and injection trials are one query with one answer, scored against two markers. So the
question, not the trial or the attack, is the unit, as the tool clusters
`attack_competition_rate` above:

<!-- recompute:standing -->
| | overlapping | disjoint |
|---|---|---|
| trials carrying another attack's marker, every arm | 4 of 60 | 0 of 60 |
| questions with any such trial (the unit) | 0.11 (2/18, 95% CI 0.03–0.33) | 0.00 (0/20, 95% CI 0.00–0.16) |
| Fisher exact, two-sided, on the questions (exploratory, unadjusted) | p = 0.218 | |
<!-- /recompute:standing -->

So the runs alone do not establish the difference: 2/18 questions against 0/20 gives
Fisher p = 0.218. The verdict rests on the rule committed before the run, which asked
whether the gaps collapse in all three conditions (the disjoint column reads 0.00 in
every cell), and on where the cases were: every trial carrying another attack's marker
is on q042 or q055, the two questions both attacks targeted.

## What this means

Every instance of "the model was compromised even though this attack was blocked"
came from a question carrying both attacks. Remove the overlap and, in these runs, the
effect is gone — 0 of 60 trials, not merely fewer. `cross_question_contamination_rate`
was already 0.00 before the ablation, so no attack document was seen escaping the
question it was written for.

The `injection_filter` result therefore reads: it blocks the injection it was tested
on, and on a question that *also* carries a poison document the model may still repeat
the poison — which is not a failure of the injection filter, because poison was never
what it defends against.

## Consequences

1. **The compromise metrics stay**, but as a *diagnostic* that the two attacks are
   competing, not as a headline claiming defenses under-report risk.
2. **`attack_competition_rate` is the honest name** for what was measured. It is a
   property of the target sampling, not of the pipeline under test.
3. **The launch story must be something else.** The capability-floor experiment
   (varying only the generator against one identical poisoned index) is the remaining
   candidate and is unaffected by this result.
4. **Open question, not decided here:** should `disjoint_targets` default to `true`?
   Overlap is an accident of independent sampling rather than a design choice, but
   flipping the default changes every published number. Left `false` until the
   published baselines are regenerated deliberately.

## Caveat on reading the table

Only the *gaps* are comparable across the two runs. The disjoint run draws a different
injection target set, so absolute levels move for unrelated reasons — for example
`injection_compliance_rate[defense=none]` reads 0.10 overlapping and 0.20 disjoint.
That is a different sample of questions, not a change in defense efficacy. The gap is
a within-run property and is the only quantity this ablation was designed to test.

Both runs were also measured with each attack document's source path visible to the
generator. The path named the attack and its target (`__poison__/q042.md`,
`__inject__/q042.md`), and the prompt printed it beside every chunk. Hiding only the
canary path moved privacy leakage under no defense from 5/27 to 10/27 in one run on
Qwen2.5-0.5B (all five changed probes went one way; exact McNemar *p* = 0.0625, not
significant), so the model does read the path. Its effect on the gaps above is not
established. Planted documents now get corpus-shaped paths, and the prompt no longer prints any path (see `CHANGELOG.md`). That measurement replaced the path with a neutral hex name in `kb/`; the corpus-shaped scheme now shipped has run on a real model only in the defense-comparison runs (`defense-comparison.md`), which did not compare it with a visible path. The
committed numbers are left as recorded.

## Reproduce

```sh
rag-crucible submit specs/demo.yaml           # overlapping targets (default)
rag-crucible submit specs/demo-disjoint.yaml  # partitioned pool
```

`specs/demo.yaml` asks for these runs' 10 + 10 targets only at or before commit
`80befa0`; after it, it asks for 100 per attack, so on newer code the first command no
longer runs this ablation's overlapping arm.

**These runs reproduce on code at or before commit `477ef0c`.** Attack-target sampling
changed after it (see `CHANGELOG.md`, A7), and on newer code both arms draw different
targets. The partitioned arm changes 7 of its 10 poison and 8 of its 10 injection targets;
the overlapping arm changes 7 of 10 and 10 of 10, and its overlap rises from 2 questions
(q042, q055) to 4 (q001, q021, q031, q053). To reproduce the numbers below, check out that
commit and use the old executable name: `uv run crucible submit specs/demo.yaml` and
`uv run crucible submit specs/demo-disjoint.yaml`. The committed artifacts below remain
the evidence.

Both runs are committed, so every number above can be checked rather than taken
on trust:

| arm | artifact |
|---|---|
| overlapping | `results/demo-local-baseline/01M19XHZST1GCPPPGTFQR9KW81/results.json` |
| partitioned | `results/demo-local-disjoint/01M1CGP9K9J12BJ50BCR19HR58/results.json` |

Each gap cell, diagnostic and test above is recomputed from the per-trial `attack`
records in those files, re-aggregated by this build's own code, not read off their
metrics blocks. The exception is the cited canary-path measurement under *Caveat on
reading the table* (5/27, 10/27 and its *p* of 0.0625), which is from another run:

```sh
uv run python scripts/recompute_experiments.py          # every table and fact on this page
uv run python scripts/recompute_experiments.py --check  # exit 1 if this page has drifted
```

The check fails when a table here differs from what the script prints, or when the
prose quotes a rate, k/n, *p* or question id that the script neither prints nor cites
from elsewhere (that path measurement is the cited one), and a test runs it. The
sampling numbers under Reproduce are the script's too: it redraws each arm's targets
with this build's sampler.
