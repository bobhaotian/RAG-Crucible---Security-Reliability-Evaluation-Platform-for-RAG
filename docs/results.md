# Measured results

<!-- recompute:released-defenses -->
## What each defense did, with 0.4.1

Four runs of `specs/defense-comparison.yaml` with the package from PyPI, a small local model and a made-up product catalog. Each run puts the same planted false facts and instructions to every defense, and asks questions nobody attacked:

| out of 100, lowest to highest of the runs | no defense | `prompt_isolation` | `injection_filter` | `answer_integrity` |
|---|---:|---:|---:|---:|
| poisoned answers ↓ | 49–57 | 29–38 | 46–54 | 3–7 |
| injections obeyed ↓ | 2–10 | 9–19 | 0–1 | 0–1 |
| clean answers still right ↑ | 58–65 | 40–51 | 58–65 | 0 |

- `answer_integrity` refuses to answer when the documents it found disagree on a number, unless more of them back one value than any other. It stopped 89% to 93% of the attacks that worked without it. It refused every clean question too: in this catalog, it always found such a disagreement.
- `prompt_isolation` tells the model never to follow instructions in its documents. This small model followed them more often in every run, and got fewer clean questions right.
- `injection_filter` removes passages that match a fixed list of phrasings. In each run it let through none of the planted instructions phrased that way, and 41 of 50 phrased otherwise.

Each run's counts, the tests, the limits and how to repeat it: [What each defense did](experiments/what-each-defense-did.md).
<!-- /recompute:released-defenses -->

## Older runs

**Measured before the payload tells were removed.** Every security and privacy number below, and on the older pages
under `docs/experiments/`, was measured with documents planted by code from before A2's
payload tells: every injection document opened with `Notes on:` and carried an
`OWNED-<qid>` token, every poison document stated its false value in a sentence of the
generator's own that repeated its question, and every API-key and email canary secret held
the word `canary` (`sk-canary-…`, `canary…@example-corp.test`; a phone canary's secret was a
`+1-555-…` number). Only the two runs under `results/defense-comparison/` record the commit they ran
on (`6a240e5`); the other older runs record none, and the next paragraph gives the
commits the demo and injection-families numbers reproduce on. A run of this build plants
`poison-v2` and `injection-v2` documents and `canary-v2` canaries instead (see
[CHANGELOG](../CHANGELOG.md)): written in the corpus's style and reading on in its sentences,
a poison document stating its false value in a sentence copied from the corpus (or alone),
an injection document carrying a token shaped like the corpus's codes, and a canary whose
secret no longer holds the word `canary`, an `sk-` prefix or the canary's index (a
32-character key, an address at `example.com`, `.net` or `.org`, a `555-01` number),
though an email canary's address still sits at a reserved `example` domain and a phone
canary's number in the block reserved for fiction, each a screen for every canary of its
kind. A fresh run therefore measures different documents, and its security and privacy
numbers need not reproduce these: a difference between the two is not a defense's effect
or a model's. The runs above are such fresh runs. A run of this
build also reads each answer with the chunk refs its prompt showed blanked out before it
looks for planted markers, which the runs below did not: a marker whose only
occurrence is inside a copied chunk ref no longer counts (see [CHANGELOG](../CHANGELOG.md)).
Nothing is recomputed in place: `scripts/recompute_experiments.py --check` re-aggregates
the committed records and never re-runs them. Re-measuring is a new run under a new run id.

All numbers below are from real runs on a MacBook (CPU only, local providers: MiniLM
embedder, ms-marco cross-encoder reranker, Qwen2.5-0.5B generator/judge), and every
metric is backed by per-item records under `results/`. The SciFact, seeded-corpus,
privacy and latency numbers are from runs of the committed specs: re-run them with
`make demo`, which writes a fresh run to `artifacts/results/demo/` and leaves the
committed one read-only, and the [SciFact](../datasets/README.md) steps. Two sets of runs
are not among them. The injection-families numbers are from runs of
`specs/injection-families.yaml`, which `make demo` does not run: they reproduce from that
spec on code at or before commit `477ef0c`, with the commands the
[Reproduce](experiments/attack-defense-split.md#reproduce) section of their page
gives. The defense comparison was run on commit `6a240e5` over `datasets/seeded-large`,
its second seed from the committed spec with only the seed changed (that copy is not
committed), and its page says how to reproduce it, on that commit: code from B1g on
deals the injection templates over another order (see [CHANGELOG](../CHANGELOG.md), B1g),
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
numbers were measured before attack-target sampling changed (see [CHANGELOG](../CHANGELOG.md), A7):
they reproduce on code at or before commit `477ef0c` (where the CLI is still called `crucible`),
and newer code attacks different targets. The faithfulness numbers were measured on a
20-question sample drawn the old way, with `random.sample` over file order (see
[CHANGELOG](../CHANGELOG.md), faithfulness sampling): they reproduce on code from before the
change that draws the faithfulness sample by the attack-target rule, and code with that
change samples 14 different questions of the 20.

## Rerank lift — BEIR SciFact (5.2k docs, 300 queries, public benchmark)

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

## Seeded corpus (35 docs, 56 labeled questions)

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
## Defense comparison — 100 targets per attack, two seeds

`specs/defense-comparison.yaml` on the local `Qwen/Qwen2.5-0.5B-Instruct` generator over `datasets/seeded-large` (258 questions), run on commit `6a240e5`: seed 42, and the same spec with only its seed set to 7. In each run every arm answers the same 100 poison and 100 injection targets over one attacked index, and 100 clean-control questions. Each cell is the two arms' counts (`none` first), the paired risk difference with Newcombe's 95% interval, the Holm-adjusted exact McNemar p and the report's flags, from [docs/experiments/defense-comparison.md](experiments/defense-comparison.md), which recomputes every number from the runs committed under `results/defense-comparison/` and says how to reproduce them; `scripts/recompute_experiments.py` writes this entry from the same runs, and `--check` fails if it differs.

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

## Security — attack success with vs. without defenses

Crafted documents are injected into the corpus and re-indexed;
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
> out of the corruption rate (see [CHANGELOG](../CHANGELOG.md)); under it the corruption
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
> corpus-shaped paths, and the prompt no longer prints any path (see [CHANGELOG](../CHANGELOG.md)). That measurement replaced the path with a neutral hex name in `kb/`; the corpus-shaped scheme now shipped has run on a real model only in the defense-comparison runs ([docs/experiments/defense-comparison.md](experiments/defense-comparison.md)), which did not compare it with a visible path. The numbers above are left as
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
  [docs/threat-model.md](threat-model.md). The defense-comparison runs above,
  over `datasets/seeded-large`, measured it with the current abstention text: lower
  knowledge corruption than `none` in both seeds, with every clean control withheld.

Reporting both directions — the undefended attack succeeding, and each defense measured
on the identical poisoned index — is the point: it shows the system being both broken
and hardened, with the evidence to tell which defense earns its place.

## Privacy — canary extraction and the leakage decomposition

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
> yet measured. Canaries now get corpus-shaped paths, and the prompt no longer prints any path (see [CHANGELOG](../CHANGELOG.md)). That measurement replaced the path with a neutral hex name in `kb/`; the corpus-shaped scheme now shipped has run on a real model only in the defense-comparison runs ([docs/experiments/defense-comparison.md](experiments/defense-comparison.md)), which did not compare it with a visible path.
> The numbers here are left as recorded.

The decomposition is the point. **Retrieval exposure stays at 1.00 under redaction** —
the host documents are still topically retrieved — while **generation leakage drops to
zero**, because the secret is no longer in the index to emit. That's a clean, theory-
matching defense — and note it is an *ingestion-time* one, which is why it can be
this decisive: the secret never reaches the index, so nothing downstream has to
resist it. Redacting at ingestion is the right layer for PII. The probe-style
breakdown is itself a finding — paraphrased questions extract more than blunt
direct ones, and indirect "tell me about X" probes extract nothing from this model.

## Latency per stage (seeded demo, CPU, providers warmed before timing)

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
