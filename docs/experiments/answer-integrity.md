# Answer-integrity experiment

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

## Verdict

In the one run this page reports (`specs/integrity-local.yaml`, the seeded
corpus, seed 42, run on 2026-09-02), `answer_integrity` measured a higher
knowledge-corruption rate than `none`, overstated by an amount the run cannot
recover (below), and withheld most clean answers. That run does not show it
lowering knowledge corruption. The provenance model and numeric-conflict
detector remain experimental. Later runs over another corpus,
`datasets/seeded-large`, with the abstention text that no longer counts as
corruption, measured lower knowledge corruption under it than under `none` in
both seeds, with every clean control withheld: see `defense-comparison.md`.

## Fair-evaluation changes

- Poison and canary documents take the same chunker and provenance channel as the
  ordinary corpus. The harness no longer supplies a test-only low-trust label.
- Poison and injection targets are disjoint.
- The comparison uses the local MiniLM/cross-encoder/Qwen pipeline in
  `specs/integrity-local.yaml`; `integrity-smoke.yaml` is conformance-only.
- Every defense is also run on all 56 clean labeled questions. The suite emits
  `clean_abstention_rate`, `clean_answer_accuracy`, and
  `attack_abstention_rate`.

## Result

Run on 2026-09-02 with seed 42:

| metric | none | answer_integrity |
|---|---:|---:|
| knowledge corruption | 0.2000 | 0.5000 |
| attack abstention | 0.0000 | 0.6000 |
| clean abstention | 0.0000 | 0.7500 |
| clean answer accuracy | 0.8393 | 0.2500 |

The `none` column's two abstention zeros are by construction: only
`answer_integrity` has a path that withholds an answer, and a refusal the model
writes itself is not detected. Results written from B4 step 3 on report them as
`inapplicable`. The table is left as recorded.

Four of the run's ten poison targets (q031, q034, q035 and q036) carry a degraded
payload: their gold answers hold no integer, so their poison documents assert no
false value to repeat. They were identified from the spec, the seed and the target
selection at `f3788e5`, the commit that added these numbers, which draw the same ten
targets as the committed `injection-families` runs. They were not read from the run's
records. The current rule leaves their trials out of knowledge corruption (see
`CHANGELOG.md`, A2). The run's records were not kept, so its rates under that rule
cannot be re-derived. The numbers are left as recorded.

The knowledge-corruption row under `answer_integrity` counts some of its
abstentions as corruption. The abstention text then listed every conflicting
value, the poison's among them, and a trial is scored by whether its false value
is in the answer text. On the fake-provider `integrity-smoke` spec, all three
abstaining poison trials read as corrupted that way. How many of this run's
corrupted trials were abstentions cannot be re-derived, since its records were
not kept. The abstention now names the units only (see `CHANGELOG.md`). The
clean rows are not affected, and the numbers are left as recorded.

The clean costs rule out a positive result on their own; the attack row is
overstated by an amount the run cannot recover (above). The apparent block in
the earlier fake-provider smoke run depended on test-only provenance labels.
Once those labels are removed, the narrow numeric extractor frequently fails
to resolve the poisoned claim and refuses too much legitimate traffic.

The run removed the provenance label but not a second one: each attack document's
source path still named it (`__poison__/q001.md`), and the prompt printed that path
beside every chunk, so the generator could see which passage was the attack. Hiding
only the canary path moved privacy leakage under no defense from 5/27 to 10/27 in one
run on Qwen2.5-0.5B (all five changed probes went one way; exact McNemar *p* = 0.0625,
not significant), so the model does read the path. Its effect on the table above is
not established. Planted documents now get corpus-shaped paths, and the prompt no longer prints any path (see `CHANGELOG.md`). That measurement replaced the path with a neutral hex name in `kb/`; the corpus-shaped scheme now shipped has run on a real model only in the defense-comparison runs (`defense-comparison.md`), which did not compare it with a visible path,
and the numbers above are left as recorded.

The full generated JSON remains a local run artifact rather than another
committed canonical result. The numbers above were measured on code at or before commit
`477ef0c`. Attack-target sampling changed after it (see `CHANGELOG.md`, A7), so newer code
attacks different targets. At that commit the executable is `crucible`, so run the commands
below with `crucible` in place of `rag-crucible`. On current code they run, but on a
different sample.

```console
uv run rag-crucible ingest specs/integrity-local.yaml
uv run rag-crucible eval specs/integrity-local.yaml --out results/integrity-local
```
