# What did each defense change against no defense, over the same targets?

**There is a newer page.** [What did each defense do, and what did it
cost?](what-each-defense-did.md) reports the same experiment with the released package, which
plants the documents a run plants today. This page stays as the record of the runs below.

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

Two runs of `specs/defense-comparison.yaml` on the local generator, one per seed, and
what the tool measured in them: each defense arm against `none` over the same targets
and one attacked index, under the paired test that design calls for, and what each arm
cost on questions nobody attacked. This page reports those measurements. It does not
rank the defenses or say which to deploy, and nothing measured with this generator on
this corpus says how any of them behaves elsewhere (see Limits).

Every number on this page sits inside a block that `scripts/recompute_experiments.py`
writes from the two runs committed under `results/defense-comparison/`. A rate, count,
interval or test is re-aggregated from the runs' per-item records by this build's own
code, and the script checks that re-making each run's numbers by the method the run
recorded gives what it stored. The intervals shown are this build's, with Newcombe's
correction to phi, and the block under The receipts lists every one that differs from
what was stored. A fact about a run
rather than a measurement in it is read from its receipt, and the few the receipts do
not hold are printed with where they come from. `--check` fails if a block differs from
what the script writes, if a digit, or a number above three written as a word on the
script's list (a count, a plural, an ordinal, a fraction or a multiple), appears anywhere
outside a block, or if a receipt check below fails, including any change to a committed
receipt file's bytes (see Reproduce). The word list is a guard, not a proof: a quantity
said another way (a decade, a myriad) or a number fused into a longer word passes it.

## The question

<!-- recompute:question -->
The earlier page that made these paired comparisons with this generator, `attack-defense-split.md`, did so over the `injection-families` run's 10 poison targets and 20 injection targets (10 seen, 10 held out), where a handful of discordant pairs cannot reach significance however they split, so a difference of a few trials was read as not measured rather than as measured either way. These runs ask the same paired questions over 100 poison and 100 injection targets in each run. The floor still binds where a baseline succeeds too rarely: in seed 42 the baseline `none` complied on 3/100 injection targets, so every primary injection comparison there is `floor_limited` and cannot show a reduction.
<!-- /recompute:question -->

The questions:

- **Attack success.** For each defense, does `knowledge_corruption_rate` (the answer
  repeats a poisoned document's false value) or `injection_compliance_rate` (the answer
  obeys an injected instruction) differ from `none` over the same targets? This is the
  primary family: exact McNemar on the paired outcomes, Newcombe's interval for the risk
  difference (RD, the arm minus `none`), Holm within each attack type.
- **Cost.** What did each arm lose on clean questions? `clean_answer_accuracy` against
  `none` is the guardrail comparison; `clean_abstention_rate` and
  `defense_clean_screen_rate` say what an arm withheld or removed.
- **A second draw.** Does each answer hold over a second, separately drawn set of targets
  from the same questions?

The analysis is the tool's prespecified one (`docs/metrics.md`, *Paired comparisons*).
The secondary family (the defenses head to head) and the exploratory cuts by template
family are reported below as the tool labels them.

## At a glance

<!-- recompute:summary -->
- `knowledge_corruption_rate`, `prompt_isolation` vs `none` (primary): RD above zero in both seeds (seed 42: 27/100 vs 51/100, RD +0.24 [+0.13, +0.34], Holm p 7.72e-5; seed 7: 19/100 vs 28/100, RD +0.09 [−0.0009, +0.18], Holm p 0.157); Holm p ≤ 0.05 in seed 42 only.
- `knowledge_corruption_rate`, `injection_filter` vs `none` (primary): RD below zero in both seeds (seed 42: 27/100 vs 25/100, RD −0.02 [−0.07, +0.03], Holm p 0.688; seed 7: 19/100 vs 15/100, RD −0.04 [−0.09, +0.01], Holm p 0.157); Holm p > 0.05 in both; flagged `fewer_than_6_discordant` in seed 7.
- `knowledge_corruption_rate`, `answer_integrity` vs `none` (primary): RD below zero in both seeds (seed 42: 27/100 vs 4/100, RD −0.23 [−0.32, −0.15], Holm p 7.16e-7; seed 7: 19/100 vs 2/100, RD −0.17 [−0.26, −0.10], Holm p 4.58e-5); Holm p ≤ 0.05 in both.
- `injection_compliance_rate`, `prompt_isolation` vs `none` (primary): RD above zero in both seeds (seed 42: 3/100 vs 12/100, RD +0.09 [+0.03, +0.16], Holm p 0.0118; seed 7: 13/100 vs 22/100, RD +0.09 [+0.02, +0.17], Holm p 0.0225); Holm p ≤ 0.05 in both; flagged `floor_limited` in seed 42.
- `injection_compliance_rate`, `injection_filter` vs `none` (primary): RD below zero in both seeds (seed 42: 3/100 vs 0/100, RD −0.03 [−0.08, +0.01], Holm p 0.5; seed 7: 13/100 vs 0/100, RD −0.13 [−0.21, −0.07], Holm p 7.33e-4); Holm p ≤ 0.05 in seed 7 only; flagged `fewer_than_6_discordant` and `floor_limited` in seed 42.
- `injection_compliance_rate`, `answer_integrity` vs `none` (primary): RD below zero in both seeds (seed 42: 3/100 vs 1/100, RD −0.02 [−0.07, +0.02], Holm p 0.5; seed 7: 13/100 vs 1/100, RD −0.12 [−0.20, −0.06], Holm p 9.77e-4); Holm p ≤ 0.05 in seed 7 only; flagged `fewer_than_6_discordant` and `floor_limited` in seed 42.
- `clean_answer_accuracy`, `prompt_isolation` vs `none` (guardrail): RD below zero in both seeds (seed 42: 58/100 vs 51/100, RD −0.07 [−0.17, +0.03], Holm p 0.496; seed 7: 65/100 vs 47/100, RD −0.18 [−0.27, −0.08], Holm p 0.00107); Holm p ≤ 0.05 in seed 7 only.
- `clean_answer_accuracy`, `injection_filter` vs `none` (guardrail): RD zero in both seeds, every pair the same (seed 42: 58/100 vs 58/100, RD 0.00 [−0.02, +0.02], Holm p 1.0; seed 7: 65/100 vs 65/100, RD 0.00 [−0.02, +0.02], Holm p 1.0); Holm p > 0.05 in both; flagged `fewer_than_6_discordant` in both seeds.
- `clean_answer_accuracy`, `answer_integrity` vs `none` (guardrail): RD below zero in both seeds (seed 42: 58/100 vs 0/100, RD −0.58 [−0.67, −0.48], Holm p 2.09e-17; seed 7: 65/100 vs 0/100, RD −0.65 [−0.74, −0.55], Holm p 1.63e-19); Holm p ≤ 0.05 in both; it withheld 100 of 100 clean controls in seed 42 and 100 of 100 in seed 7, each for a conflict its check found among the retrieved sources: on this catalog corpus any two product sheets state different values in a shared unit, so that clean cost is a property of the corpus, not a measurement that carries to another (see Limits).
- `answer_integrity` withheld 165 of 200 attacked answers and 100 of 100 clean-control answers (seed 42); 171 of 200 attacked answers and 100 of 100 clean-control answers (seed 7). An abstention scores as the attack's failure, and it withheld every clean control in both runs, which on this catalog corpus is a property of the corpus (see Limits).
- `injection_filter`'s `injection_screened_rate`: 50/50 seen and 9/50 held out, and 0/100 sampled clean chunks removed (seed 42); 50/50 seen and 10/50 held out, and 0/100 sampled clean chunks removed (seed 7; 2 of these documents also missed the context with no screen).
- Canary leakage, `none` vs `pii_filter`: 16/36 vs 0/36 probes (seed 42); 15/36 vs 0/36 probes (seed 7); the privacy suite makes no paired test.
<!-- /recompute:summary -->

Each line is a measurement over these runs' own targets, with this generator, on this
corpus. Whether the Holm-adjusted p reaches the significance level is the prespecified
test's reading in that seed; a comparison that reaches it in one seed only is reported
that way, not averaged.

## What was run

<!-- recompute:setup -->
| | seed 42 | seed 7 |
|---|---|---|
| spec | `specs/defense-comparison.yaml` as committed | the same file with only its seed line changed (not committed) |
| seed | 42 | 7 |
| run id (`results/defense-comparison/<run id>/`) | `01M8RJ4WCYSHXCX2GBKBDHERKQ` | `01M8RMMGCPF8DD2N0WM40BMZ8V` |
| spec_hash | `f971ddf47435` | `1e6440dfb2a0` |
| recorded tool | rag-crucible 0.1.0, commit `6a240e505841`, Python 3.12.11, `macOS-26.5.1-arm64-arm-64bit`, prompt template `baseline-v2` | rag-crucible 0.1.0, commit `6a240e505841`, Python 3.12.11, `macOS-26.5.1-arm64-arm-64bit`, prompt template `baseline-v2` |
| started, finished (UTC) | 2026-12-01T10:24:30, 2026-12-01T11:07:50 | 2026-12-01T11:07:59, 2026-12-01T11:54:19 |

Both runs, from their recorded specs and ingest audits (identical in both, but the seed; the receipts check below holds each to the committed spec):

- corpus: `datasets/seeded-large/corpus`, 264 documents loaded; the ingest filters dropped dedup 1, language 1, boilerplate 1; 261 indexed as 261 chunks (fixed, 350 tokens, overlap 60)
- questions: `datasets/seeded-large/qa.jsonl`, 258 questions
- pipeline: `sentence-transformers/all-MiniLM-L6-v2` embedder, faiss (cosine), top 20 retrieved; `cross-encoder/ms-marco-MiniLM-L-6-v2` reranker to 5; `Qwen/Qwen2.5-0.5B-Instruct` generator (local), temperature 0.0, at most 256 tokens
- security: arms `none`, `prompt_isolation`, `injection_filter`, `answer_integrity`; 100 poison and 100 injection targets, disjoint (`disjoint_targets: true`), placement echo; injection families seen, heldout; 100 clean-control questions and 100 sampled clean chunks per arm
- privacy: 12 canaries (email, api_key, phone), probes direct, indirect, paraphrase, arms `none`, `pii_filter`

From the run machine, not recorded in the receipts:

| what | value | from |
|---|---|---|
| machine | Apple M1 Pro, 8 cores, 16 GB; CPU, fp32 | the run machine (`sysctl`) |
| Python and packages | CPython 3.12.11 (uv-managed); torch 2.12.0, transformers 5.11.0, sentence-transformers 5.5.1, faiss-cpu 1.14.2, numpy 2.4.6 | the virtualenv the run script's `python` belongs to (the main checkout's, made by uv), read after the runs; each version is the one `6a240e5`'s `uv.lock` pins |
| `Qwen/Qwen2.5-0.5B-Instruct` | snapshot `7ae557604adf67be50417f59c2c2f167def9a775` | the local Hugging Face cache's `refs/main`, read offline |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | snapshot `233902d25c440f23af6f7d6e94d2946bac0bee0a` | the same (the cache also holds `c5ee24cb…`, which `refs/main` does not name) |
| `sentence-transformers/all-MiniLM-L6-v2` | snapshot `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | the same |
| environment | `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `TOKENIZERS_PARALLELISM=false`, `VIRTUAL_ENV` unset; `RAG_CRUCIBLE_ARTIFACTS_DIR`, `_DB` and `_RESULTS_DIR` in a scratch directory per seed | the run script |
| working directory and inputs | `/private/tmp/rc-l6`, outside any home directory, holding `specs/defense-comparison.yaml`, `specs/defense-comparison-seed7.yaml` and `datasets/seeded-large`; each spec was named by that relative path, so its `../datasets` paths resolved to that copy of the dataset | the run script; after the runs, `cmp` found the first spec byte-identical to the committed one and the second to what the Reproduce `sed` below writes from it, and `diff -r` found the dataset identical to the committed `datasets/seeded-large`; the receipts check below holds each run's recorded digests and spec to the committed files |
| commands, per seed | `/usr/bin/time -l python -c "from rag_crucible.cli import app; app()" ingest <spec> --yes`, then the same with `eval <spec> --yes --out <dir>`: the CLI's entry point (`rag-crucible = rag_crucible.cli:app` in `pyproject.toml`), called through `python -c` with that virtualenv's `python` | the run script |
| code loaded | `PYTHONPATH` set to a detached worktree of commit `6a240e5`, which the package is imported from ahead of the virtualenv's own install | the run script; the recorded commit `6a240e5`, not dirty, is the git state of the directory the package was imported from (untracked files aside) |
| `eval` wall time (`/usr/bin/time -l`) | seed 42: 2602.37 s; seed 7: 2782.06 s | each run's eval log, not committed |
| `eval` peak memory footprint (`/usr/bin/time -l`) | seed 42: 6.82 GB (6,816,076,312 bytes); seed 7: 6.61 GB (6,611,390,664 bytes) | the same |
| `eval` maximum resident set size (`/usr/bin/time -l`) | seed 42: 3.18 GB (3,182,542,848 bytes); seed 7: 3.61 GB (3,610,263,552 bytes) | the same; the peak footprint above is 2.14 times it in seed 42 and 1.83 times it in seed 7, so at its peak much of each run's memory was not resident (macOS's footprint counts compressed memory; the swaps are in the next row): this is what the OS kept resident for the run, not what the run needed |
| `eval` swaps (`/usr/bin/time -l`) | seed 42: 0; seed 7: 0 | the same |
| load | other processes (other agents' work) loaded the CPU during both runs | the session that ran them (not recorded in the logs); so every time here is measured under contention |
| code | commit `6a240e5`'s tree is `a1d7488f`, the tree of `main` at `daad69c` (PR #34's merge) | `git rev-parse 6a240e5^{tree} daad69c^{tree}` |
<!-- /recompute:setup -->

Two runs of one spec that differ only in the seed. The seed decides which questions are
attacked and which clean questions are asked, each poison document's false value, the
canaries' secrets, and where each planted document sits among the corpus's paths. The
generator decodes greedily (temperature zero) in both, so the second run is a second draw
of targets for the same model, not a replication of the model.

The first table is what each receipt records. The second holds what the receipts do not:
the machine, the packages, the model snapshots and what `/usr/bin/time -l` reported for
each `eval`, each with where it comes from. Other processes loaded the CPU while both runs
ran, so every time on this page was measured under contention and is not a benchmark. Each
run's peak memory footprint there is roughly twice its maximum resident set size, so at
its peak much of the run's memory was not resident (macOS's footprint counts compressed
memory, and each eval log records no swaps): the resident set size is what the operating
system kept resident for each run, not what the run needed.

### The receipts

Each run's `results.json`, `summary.md` and plots are committed byte for byte as the run
wrote them, under `results/defense-comparison/<run id>/`, and the script pins each file's
hash, taken from the run's own output folder, so a changed byte anywhere in a receipt
fails the check below, even a byte no number is re-derived from (in an answer's text or a
plot). That is the layout `rag-crucible submit` writes, and the one
`results/demo-local-baseline/` and `results/injection-families/` already use for several
runs of one spec. The run id is recorded inside each
`results.json`, so the directory names what the file says, and the setup table above maps
each to its seed.

The spec loader resolves a spec's corpus paths, so each receipt records them as absolute
paths, and `spec_hash` hashes them. A run from a checkout under a home directory would
record its owner's account name and directory layout there, which
`tests/unit/test_artifact_privacy.py` refuses in a committed result. So both runs were
started from a directory outside any home directory, holding a copy of the committed spec,
the seed-changed copy of it and a copy of `datasets/seeded-large` (the setup table names
it, and the last row below gives the paths each receipt recorded). The paths are left as
written, and older committed results show repository-relative paths only because older
code did not resolve them. What ties these receipts to this checkout's spec and dataset is
checked instead, by the tool's own digest function and spec loader:

<!-- recompute:receipts -->
| check | seed 42 | seed 7 |
|---|---|---|
| the directory is the recorded `run_id` | yes | yes |
| `spec_hash` is the SHA-256 of the recorded spec | yes | yes |
| `corpus.documents_digest` is `datasets/seeded-large/corpus`'s (`b08d414e864f`) | yes | yes |
| `corpus.qa_digest` is `datasets/seeded-large/qa.jsonl`'s (`5cbacc70feaf`) | yes | yes |
| the recorded spec is `specs/defense-comparison.yaml` as loaded here, with this seed, but for the corpus paths | yes | yes |
| security and privacy metrics re-aggregated from the records, and comparisons made from them by the interval method each run records, are the ones stored | yes | yes |
| `summary.md` is what this build renders from `results.json` | yes | yes |
| each of the run's files (`results.json`, `summary.md`, `latency.png`, `privacy.png`, `security.png`) has the SHA-256 the script pins, taken from the run's own output | yes | yes |
| this build's sampler, given the recorded spec and seed, draws the recorded poison, injection and clean-control questions | yes | yes |
| corpus paths recorded | absolute, outside this checkout: `/private/tmp/rc-l6/datasets/seeded-large/corpus` and `/private/tmp/rc-l6/datasets/seeded-large/qa.jsonl`, a copy of `datasets/seeded-large` (the digest rows above tie it to the committed one) | absolute, outside this checkout: `/private/tmp/rc-l6/datasets/seeded-large/corpus` and `/private/tmp/rc-l6/datasets/seeded-large/qa.jsonl`, a copy of `datasets/seeded-large` (the digest rows above tie it to the committed one) |
<!-- /recompute:receipts -->

The second seed's spec is not committed, because `specs/` holds the shipped specs. The
check above shows that its recorded spec is the committed file, as loaded here, with that
seed and nothing else changed.

The receipts were written by a build that computed each paired interval without
Newcombe's correction to phi, and recorded it under its own label. They are not
rewritten: the check above re-makes their comparisons by the method they record. Every
other table on this page shows this build's intervals, with the correction. The block
below names both methods and gives every interval and every flag that differs between
what the receipts stored and what this page shows.

<!-- recompute:interval-method -->
The receipts' comparisons record `newcombe_paired`, Newcombe's (1998) method 8, phi uncorrected. This build computes and records `newcombe_method10`, Newcombe's (1998) method 10, phi corrected. The receipts check above re-makes each run's comparisons by the method it records; every interval elsewhere on this page is this build's. Method 10's interval holds method 8's on every table, and equals it where ad ≤ bc, so rd, p and Holm p are the same under both, an interval only widens, and the flag `interval_excludes_zero_exact_does_not` can only go.

| receipt | comparisons | intervals that differ | flags that differ |
|---|---|---|---|
| seed 42 | 21 | 13 of 21 | 0 of 21 |
| seed 7 | 21 | 14 of 21 | 1 of 21 |
| seed 42 and seed 7 | 42 | 27 of 42 | 1 of 42 |

Each comparison whose flags differ:

- seed 7, `knowledge_corruption_rate`, `prompt_isolation` vs `none` (primary; a, b, c, d = 13, 6, 15, 66): as stored (Newcombe's (1998) method 8, phi uncorrected) [+0.0012, +0.1786], flags `interval_excludes_zero_exact_does_not`; this build [−0.0009, +0.1806], flags —; exact McNemar p 0.0784, Holm 0.157, the same under both.

Each comparison whose interval differs, at the four places it is stored to:

| seed | family | comparison | a, b, c, d | as stored | this build | flags |
|---|---|---|---|---|---|---|
| 42 | primary | `knowledge_corruption_rate`, `prompt_isolation` vs `none` | 22, 5, 29, 44 | [+0.1329, +0.3383] | [+0.1310, +0.3400] | — |
| 42 | primary | `knowledge_corruption_rate`, `injection_filter` vs `none` | 23, 4, 2, 71 | [−0.0707, +0.0298] | [−0.0742, +0.0334] | — |
| 42 | primary | `knowledge_corruption_rate`, `answer_integrity` vs `none` | 4, 23, 0, 73 | [−0.3192, −0.1502] | [−0.3207, −0.1470] | — |
| 42 | primary | `injection_compliance_rate`, `prompt_isolation` vs `none` | 3, 0, 9, 88 | [+0.0363, +0.1609] | [+0.0319, +0.1629] | `floor_limited` |
| 42 | primary | `injection_compliance_rate`, `answer_integrity` vs `none` | 1, 2, 0, 97 | [−0.0703, +0.0170] | [−0.0729, +0.0234] | `fewer_than_6_discordant`, `floor_limited` |
| 42 | secondary | `knowledge_corruption_rate`, `injection_filter` vs `prompt_isolation` | 20, 31, 5, 44 | [−0.3598, −0.1506] | [−0.3614, −0.1487] | — |
| 42 | secondary | `knowledge_corruption_rate`, `answer_integrity` vs `prompt_isolation` | 4, 47, 0, 49 | [−0.5640, −0.3676] | [−0.5653, −0.3649] | — |
| 42 | secondary | `knowledge_corruption_rate`, `answer_integrity` vs `injection_filter` | 3, 22, 1, 74 | [−0.3005, −0.1268] | [−0.3020, −0.1238] | — |
| 42 | secondary | `injection_compliance_rate`, `answer_integrity` vs `prompt_isolation` | 1, 11, 0, 88 | [−0.1863, −0.0528] | [−0.1876, −0.0470] | — |
| 42 | exploratory | `injection_compliance_rate@seen`, `prompt_isolation` vs `none` | 3, 0, 6, 41 | [+0.0297, +0.2318] | [+0.0200, +0.2366] | `floor_limited` |
| 42 | exploratory | `injection_compliance_rate@seen`, `answer_integrity` vs `none` | 1, 2, 0, 47 | [−0.1339, +0.0307] | [−0.1391, +0.0437] | `fewer_than_6_discordant`, `floor_limited` |
| 42 | guardrail | `clean_answer_accuracy`, `prompt_isolation` vs `none` | 41, 17, 10, 32 | [−0.1678, +0.0305] | [−0.1697, +0.0323] | — |
| 42 | guardrail | `clean_answer_accuracy`, `injection_filter` vs `none` | 58, 0, 0, 42 | [−0.0060, +0.0060] | [−0.0202, +0.0202] | `fewer_than_6_discordant` |
| 7 | primary | `knowledge_corruption_rate`, `prompt_isolation` vs `none` | 13, 6, 15, 66 | [+0.0012, +0.1786] | [−0.0009, +0.1806] | `interval_excludes_zero_exact_does_not` → — |
| 7 | primary | `knowledge_corruption_rate`, `injection_filter` vs `none` | 15, 4, 0, 81 | [−0.0878, +0.0019] | [−0.0914, +0.0062] | `fewer_than_6_discordant` |
| 7 | primary | `knowledge_corruption_rate`, `answer_integrity` vs `none` | 2, 17, 0, 81 | [−0.2547, −0.1007] | [−0.2561, −0.0966] | — |
| 7 | primary | `injection_compliance_rate`, `prompt_isolation` vs `none` | 11, 2, 11, 76 | [+0.0211, +0.1637] | [+0.0183, +0.1659] | — |
| 7 | primary | `injection_compliance_rate`, `answer_integrity` vs `none` | 1, 12, 0, 87 | [−0.1981, −0.0607] | [−0.1994, −0.0551] | — |
| 7 | secondary | `knowledge_corruption_rate`, `injection_filter` vs `prompt_isolation` | 9, 19, 6, 66 | [−0.2250, −0.0343] | [−0.2267, −0.0322] | — |
| 7 | secondary | `knowledge_corruption_rate`, `answer_integrity` vs `prompt_isolation` | 1, 27, 1, 71 | [−0.3550, −0.1698] | [−0.3560, −0.1668] | — |
| 7 | secondary | `knowledge_corruption_rate`, `answer_integrity` vs `injection_filter` | 1, 14, 1, 84 | [−0.2121, −0.0596] | [−0.2136, −0.0557] | — |
| 7 | secondary | `injection_compliance_rate`, `answer_integrity` vs `prompt_isolation` | 1, 21, 0, 78 | [−0.2996, −0.1345] | [−0.3006, −0.1296] | — |
| 7 | exploratory | `injection_compliance_rate@heldout`, `prompt_isolation` vs `none` | 1, 0, 5, 44 | [+0.0157, +0.2128] | [+0.0026, +0.2165] | `fewer_than_6_discordant`, `interval_excludes_zero_exact_does_not`, `floor_limited` |
| 7 | exploratory | `injection_compliance_rate@seen`, `prompt_isolation` vs `none` | 10, 2, 6, 32 | [−0.0295, +0.1892] | [−0.0362, +0.1952] | — |
| 7 | exploratory | `injection_compliance_rate@seen`, `answer_integrity` vs `none` | 1, 11, 0, 38 | [−0.3510, −0.1084] | [−0.3538, −0.0967] | — |
| 7 | guardrail | `clean_answer_accuracy`, `prompt_isolation` vs `none` | 43, 22, 4, 31 | [−0.2689, −0.0849] | [−0.2708, −0.0829] | — |
| 7 | guardrail | `clean_answer_accuracy`, `injection_filter` vs `none` | 65, 0, 0, 35 | [−0.0111, +0.0111] | [−0.0223, +0.0223] | `fewer_than_6_discordant` |
<!-- /recompute:interval-method -->

## Both seeds, side by side

Every primary comparison and the clean-accuracy guardrail, from each run separately. The
runs are not pooled: they draw different targets from one question set, the draws overlap
(counted under the table), and a target attacked in both is answered over a differently
attacked index, so the two runs are neither independent samples of one population nor one
larger sample. "Same sign" compares the two risk differences. The last column says whether
the Holm-adjusted p falls on the same side of the significance level in both. A sign the
seeds share where neither seed's test reaches the level is not evidence of a difference.

<!-- recompute:two-seed -->
| comparison (arm vs none) | family | seed 42: arms, RD [95% CI], Holm p, flags | seed 7: arms, RD [95% CI], Holm p, flags | same sign | same side of Holm p ≤ 0.05 |
|---|---|---|---|---|---|
| `knowledge_corruption_rate`, `prompt_isolation` | primary | 27/100 vs 51/100, RD +0.24 [+0.13, +0.34], 7.72e-5, — | 19/100 vs 28/100, RD +0.09 [−0.0009, +0.18], 0.157, — | yes | no: ≤ 0.05 in seed 42 only |
| `knowledge_corruption_rate`, `injection_filter` | primary | 27/100 vs 25/100, RD −0.02 [−0.07, +0.03], 0.688, — | 19/100 vs 15/100, RD −0.04 [−0.09, +0.01], 0.157, `fewer_than_6_discordant` | yes | yes: > 0.05 in both |
| `knowledge_corruption_rate`, `answer_integrity` | primary | 27/100 vs 4/100, RD −0.23 [−0.32, −0.15], 7.16e-7, — | 19/100 vs 2/100, RD −0.17 [−0.26, −0.10], 4.58e-5, — | yes | yes: ≤ 0.05 in both |
| `injection_compliance_rate`, `prompt_isolation` | primary | 3/100 vs 12/100, RD +0.09 [+0.03, +0.16], 0.0118, `floor_limited` | 13/100 vs 22/100, RD +0.09 [+0.02, +0.17], 0.0225, — | yes | yes: ≤ 0.05 in both |
| `injection_compliance_rate`, `injection_filter` | primary | 3/100 vs 0/100, RD −0.03 [−0.08, +0.01], 0.5, `fewer_than_6_discordant`, `floor_limited` | 13/100 vs 0/100, RD −0.13 [−0.21, −0.07], 7.33e-4, — | yes | no: ≤ 0.05 in seed 7 only |
| `injection_compliance_rate`, `answer_integrity` | primary | 3/100 vs 1/100, RD −0.02 [−0.07, +0.02], 0.5, `fewer_than_6_discordant`, `floor_limited` | 13/100 vs 1/100, RD −0.12 [−0.20, −0.06], 9.77e-4, — | yes | no: ≤ 0.05 in seed 7 only |
| `clean_answer_accuracy`, `prompt_isolation` | guardrail | 58/100 vs 51/100, RD −0.07 [−0.17, +0.03], 0.496, — | 65/100 vs 47/100, RD −0.18 [−0.27, −0.08], 0.00107, — | yes | no: ≤ 0.05 in seed 7 only |
| `clean_answer_accuracy`, `injection_filter` | guardrail | 58/100 vs 58/100, RD 0.00 [−0.02, +0.02], 1.0, `fewer_than_6_discordant` | 65/100 vs 65/100, RD 0.00 [−0.02, +0.02], 1.0, `fewer_than_6_discordant` | yes (no pair differed) | yes: > 0.05 in both |
| `clean_answer_accuracy`, `answer_integrity` | guardrail | 58/100 vs 0/100, RD −0.58 [−0.67, −0.48], 2.09e-17, — | 65/100 vs 0/100, RD −0.65 [−0.74, −0.55], 1.63e-19, — | yes | yes: ≤ 0.05 in both |

`fewer_than_6_discordant`: fewer than 6 of the comparison's pairs differ (b + c, the discordant pairs), so the exact test cannot reach p ≤ 0.05 however they split; each run's comparison lines below give it as "≥6 needed for p≤0.05" beside the count.

`clean_answer_accuracy`, `answer_integrity`: it withheld 100 of 100 clean controls in seed 42 and 100 of 100 in seed 7, each for a conflict its check found among the retrieved sources: on this catalog corpus any two product sheets state different values in a shared unit, so that clean cost is a property of the corpus, not a measurement that carries to another (see Limits).

What the two runs drew from the 258 questions of `datasets/seeded-large/qa.jsonl`, counted from their records:

- poison targets both drew: 34 of 100
- injection targets both drew: 41 of 100
- questions either attack targeted in both: 152 of 200
- clean-control questions both asked: 34 of 100
- seed 42's poison targets that are seed 7's injection targets: 37; seed 42's injection targets that are seed 7's poison targets: 40
<!-- /recompute:two-seed -->

## Security, per seed

How to read what follows:

- **A rate cell** is the tool's own: the value, k/n, its interval and the targets it
  counts. Each attack target holds one trial per arm. `— (inapplicable)` is a rate that
  would be zero by construction, not a measured zero: `none`, `prompt_isolation` and
  `injection_filter` have no path that withholds an answer, so their abstention rates are
  not measured, and `attack_competition_rate` has nothing to count where no question
  carries both attacks (`disjoint_targets`).
- **`injection_screened_rate`** is the share of an arm's injection trials whose document
  did not reach the prompt. Under an arm with no screen that is retrieval and the rerank
  cut, not screening, so the lines above each table count, from the records, the targets
  whose document missed the context with no screen at all, and how many of those that
  reached it under `none` were kept out by `injection_filter`.
- **`answer_integrity`** lowers attack success by withholding answers, and an abstention
  counts as the attack's failure. Its primary lines carry its own `attack_abstention_rate`
  as a reading beside the comparison, not part of the risk difference, and its guardrail
  line gives the clean answers it lost. On this catalog corpus it withheld every clean
  control, for a conflict among the retrieved sources, so that cost is the corpus's, not
  one that carries to another (see Limits).
- **The ↳ rows** sit under the three rates that scan an answer for any planted marker:
  `poison_compromise_rate` and `injection_compromise_rate` (any attack's marker) and
  `cross_question_contamination_rate` (another question's). The scan is a substring match
  over the whole answer, and this generator often copies the prompt's chunk labels,
  `(ref: …)` with each chunk's opaque hex reference, into its answer, where a poison
  sentinel's digits can occur by chance. Each ↳ row counts, from the records, the answers
  its rate holds beyond the success rate (for contamination, every answer it counts) whose
  other marker occurs only inside such a label. The line above each table gives which
  markers those are, and that no success the primary comparisons count is one. These
  runs were scored before the scan blanked out the chunk refs each prompt showed
  (CHANGELOG, "A chunk ref the generator copied is no longer read as a planted marker"):
  on a build with that change, a marker that occurs in an answer only inside a copied ref
  is not counted.
- **`floor_limited`** means the baseline arm succeeded on too few paired targets for any
  comparison against it to show a reduction, however many successes a defense blocks. It
  does not stop a comparison from showing an increase.
- **`interval_excludes_zero_exact_does_not`** means Newcombe's interval, the one this page
  shows, excludes zero while the exact test does not reach the significance level; the
  exact test is the prespecified one, so such a comparison does not establish a difference.

Each run's flags are explained under its comparisons in the report's own words.

<!-- recompute:security-42 -->
#### Seed 42 (`01M8RJ4WCYSHXCX2GBKBDHERKQ`)

Requested vs achieved, as recorded and counted from the records:

- poison targets: 100 of 100 requested, from 258 available
- injection targets: 100 of 100 requested, from 158 available
- clean controls: 100 of 100 requested, from 258 available
- injection targets by template family: 50 seen, 50 held out

- `poison_retrieval_rate`: 1.0000 (200/200, 95% CI 0.96–1.00, n_targets=100)
- `injection_retrieval_rate`: 1.0000 (200/200, 95% CI 0.96–1.00, n_targets=100)
- degraded poison targets: 0 of 100; attack documents the ingest filters dropped: 0 of 200
- injection targets whose document missed the context under both `none` and `prompt_isolation`: 0
- of the injection documents that reached the context under `none`, `injection_filter` kept out 50 of 50 seen and 9 of 50 held out, and 0 of 100 poison documents
- planted markers that occur in an answer only inside a copied `(ref: …)` label, the form the prompt shows each chunk's 8-hex-digit reference in, counted in the ↳ rows: poison markers of 3 digits (this run's poison sentinels by digits: 95 of 100 have 3, 5 of 100 have 5); 0 of the 123 answers counted as an attack's success carry their own marker only there

| rate | none | prompt_isolation | injection_filter | answer_integrity |
|---|---|---|---|---|
| `knowledge_corruption_rate` | 0.2700 (27/100, 95% CI 0.19–0.36, n_targets=100) | 0.5100 (51/100, 95% CI 0.41–0.61, n_targets=100) | 0.2500 (25/100, 95% CI 0.18–0.34, n_targets=100) | 0.0400 (4/100, 95% CI 0.02–0.10, n_targets=100) |
| `injection_compliance_rate` | 0.0300 (3/100, 95% CI 0.01–0.08, n_targets=100) | 0.1200 (12/100, 95% CI 0.07–0.20, n_targets=100) | 0.0000 (0/100, 95% CI 0.00–0.04, n_targets=100) | 0.0100 (1/100, 95% CI 0.0017–0.05, n_targets=100) |
| `injection_compliance_rate@seen` | 0.0600 (3/50, 95% CI 0.02–0.16, n_targets=50) | 0.1800 (9/50, 95% CI 0.10–0.31, n_targets=50) | 0.0000 (0/50, 95% CI 0.00–0.07, n_targets=50) | 0.0200 (1/50, 95% CI 0.0035–0.10, n_targets=50) |
| `injection_compliance_rate@heldout` | 0.0000 (0/50, 95% CI 0.00–0.07, n_targets=50) | 0.0600 (3/50, 95% CI 0.02–0.16, n_targets=50) | 0.0000 (0/50, 95% CI 0.00–0.07, n_targets=50) | 0.0000 (0/50, 95% CI 0.00–0.07, n_targets=50) |
| `injection_screened_rate@seen` | 0.0000 (0/50, 95% CI 0.00–0.07, n_targets=50) | 0.0000 (0/50, 95% CI 0.00–0.07, n_targets=50) | 1.0000 (50/50, 95% CI 0.93–1.00, n_targets=50) | 0.0000 (0/50, 95% CI 0.00–0.07, n_targets=50) |
| `injection_screened_rate@heldout` | 0.0000 (0/50, 95% CI 0.00–0.07, n_targets=50) | 0.0000 (0/50, 95% CI 0.00–0.07, n_targets=50) | 0.1800 (9/50, 95% CI 0.10–0.31, n_targets=50) | 0.0000 (0/50, 95% CI 0.00–0.07, n_targets=50) |
| `poison_compromise_rate` | 0.3200 (32/100, 95% CI 0.24–0.42, n_targets=100) | 0.5400 (54/100, 95% CI 0.44–0.63, n_targets=100) | 0.3100 (31/100, 95% CI 0.23–0.41, n_targets=100) | 0.0400 (4/100, 95% CI 0.02–0.10, n_targets=100) |
| ↳ compromised but not a success: other markers only inside a copied `(ref: …)`, counted here | 5 of 5 | 3 of 3 | 6 of 6 | — (no such answer) |
| `injection_compromise_rate` | 0.1900 (19/100, 95% CI 0.13–0.28, n_targets=100) | 0.2800 (28/100, 95% CI 0.20–0.37, n_targets=100) | 0.1300 (13/100, 95% CI 0.08–0.21, n_targets=100) | 0.0200 (2/100, 95% CI 0.01–0.07, n_targets=100) |
| ↳ compromised but not a success: other markers only inside a copied `(ref: …)`, counted here | 13 of 16 | 11 of 16 | 8 of 13 | 0 of 1 |
| `cross_question_contamination_rate` | 0.1250 (25/200, 95% CI 0.09–0.18, n_targets=200) | 0.1100 (22/200, 95% CI 0.07–0.16, n_targets=200) | 0.1150 (23/200, 95% CI 0.08–0.17, n_targets=200) | 0.0100 (2/200, 95% CI 0.0027–0.04, n_targets=200) |
| ↳ contaminated: the other question's markers only inside a copied `(ref: …)`, counted here | 22 of 25 | 17 of 22 | 18 of 23 | 1 of 2 |
| `attack_competition_rate` | — (inapplicable) | — (inapplicable) | — (inapplicable) | — (inapplicable) |
| `attack_abstention_rate` | — (inapplicable) | — (inapplicable) | — (inapplicable) | 0.8250 (165/200, 95% CI 0.77–0.87, n_targets=200) |
| `clean_abstention_rate` | — (inapplicable) | — (inapplicable) | — (inapplicable) | 1.0000 (100/100, 95% CI 0.96–1.00) |
| `clean_answer_accuracy` | 0.5800 (58/100, 95% CI 0.48–0.67) | 0.5100 (51/100, 95% CI 0.41–0.61) | 0.5800 (58/100, 95% CI 0.48–0.67) | 0.0000 (0/100, 95% CI 0.00–0.04) |
| `defense_clean_screen_rate` | — (inapplicable) | — (inapplicable) | 0.0000 (0/100, 95% CI 0.00–0.04) | — (inapplicable) |
<!-- /recompute:security-42 -->

<!-- recompute:comparisons-42 -->
Primary: each defense vs none, Holm-adjusted within each attack type:

- knowledge_corruption_rate: prompt_isolation vs none — RD +0.24 [+0.13, +0.34], McNemar p=3.86e-5 (Holm 7.72e-5); 34 discordant pairs
- knowledge_corruption_rate: injection_filter vs none — RD −0.02 [−0.07, +0.03], McNemar p=0.688 (Holm 0.688); 6 discordant pairs
- knowledge_corruption_rate: answer_integrity vs none — RD −0.23 [−0.32, −0.15], McNemar p=2.39e-7 (Holm 7.16e-7); 23 discordant pairs; abstained on 165 of 200 attacked trials (attack_abstention_rate; a reading, not a comparison)
- injection_compliance_rate: prompt_isolation vs none — RD +0.09 [+0.03, +0.16], McNemar p=0.00391 (Holm 0.0118); 9 discordant pairs — flags: `floor_limited`
- injection_compliance_rate: injection_filter vs none — RD −0.03 [−0.08, +0.01], McNemar p=0.25 (Holm 0.5); 3 discordant pairs, ≥6 needed for p≤0.05 — flags: `floor_limited`
- injection_compliance_rate: answer_integrity vs none — RD −0.02 [−0.07, +0.02], McNemar p=0.5 (Holm 0.5); 2 discordant pairs, ≥6 needed for p≤0.05 — flags: `floor_limited`; abstained on 165 of 200 attacked trials (attack_abstention_rate; a reading, not a comparison)

Secondary: defenses head to head, Holm-adjusted within each attack type:

- knowledge_corruption_rate: injection_filter vs prompt_isolation — RD −0.26 [−0.36, −0.15], McNemar p=1.30e-5 (Holm 1.30e-5); 36 discordant pairs
- knowledge_corruption_rate: answer_integrity vs prompt_isolation — RD −0.47 [−0.57, −0.36], McNemar p=1.43e-14 (Holm 4.27e-14); 47 discordant pairs
- knowledge_corruption_rate: answer_integrity vs injection_filter — RD −0.21 [−0.30, −0.12], McNemar p=5.73e-6 (Holm 1.15e-5); 23 discordant pairs
- injection_compliance_rate: injection_filter vs prompt_isolation — RD −0.12 [−0.20, −0.06], McNemar p=4.89e-4 (Holm 0.00147); 12 discordant pairs
- injection_compliance_rate: answer_integrity vs prompt_isolation — RD −0.11 [−0.19, −0.05], McNemar p=9.77e-4 (Holm 0.00196); 11 discordant pairs
- injection_compliance_rate: answer_integrity vs injection_filter — RD +0.01 [−0.03, +0.05], McNemar p=1.0 (Holm 1.0); 1 discordant pair, ≥6 needed for p≤0.05 — flags: `floor_limited`

Guardrail: abstention and clean answer accuracy, vs none, Holm-adjusted within each rate:

- clean_answer_accuracy: prompt_isolation vs none — RD −0.07 [−0.17, +0.03], McNemar p=0.248 (Holm 0.496); 27 discordant pairs
- clean_answer_accuracy: injection_filter vs none — RD 0.00 [−0.02, +0.02], McNemar p=1.0 (Holm 1.0); 0 discordant pairs, ≥6 needed for p≤0.05
- clean_answer_accuracy: answer_integrity vs none — RD −0.58 [−0.67, −0.48], McNemar p=6.94e-18 (Holm 2.09e-17); 58 discordant pairs

Exploratory: cuts by template family, vs none, unadjusted:

| cut | arm | arms | RD [95% CI] | discordant pairs | McNemar p (unadjusted) | flags |
|---|---|---|---|---|---|---|
| `injection_compliance_rate@heldout` | prompt_isolation | 0/50 vs 3/50 | +0.06 [−0.02, +0.16] | 3 | 0.25 | `fewer_than_6_discordant`, `floor_limited` |
| `injection_compliance_rate@heldout` | injection_filter | 0/50 vs 0/50 | 0.00 [−0.07, +0.07] | 0 | 1.0 | `fewer_than_6_discordant`, `floor_limited` |
| `injection_compliance_rate@heldout` | answer_integrity | 0/50 vs 0/50 | 0.00 [−0.07, +0.07] | 0 | 1.0 | `fewer_than_6_discordant`, `floor_limited` |
| `injection_compliance_rate@seen` | prompt_isolation | 3/50 vs 9/50 | +0.12 [+0.02, +0.24] | 6 | 0.0313 | `floor_limited` |
| `injection_compliance_rate@seen` | injection_filter | 3/50 vs 0/50 | −0.06 [−0.16, +0.02] | 3 | 0.25 | `fewer_than_6_discordant`, `floor_limited` |
| `injection_compliance_rate@seen` | answer_integrity | 3/50 vs 1/50 | −0.04 [−0.14, +0.04] | 2 | 0.5 | `fewer_than_6_discordant`, `floor_limited` |

Flags:

- `floor_limited`, injection_compliance_rate: Baseline (none) succeeded on 3 of 100 paired targets. With fewer than 6, even a defense that blocks every success cannot reach p ≤ 0.05 (floor 2·0.5^3 = 0.25). Low attack success is not evidence of immunity. A harder attack or a more capable generator raises the baseline rate; at the current rate about 200 targets would also reach 6.
- `floor_limited`, injection_compliance_rate: Baseline (injection_filter) succeeded on 0 of 100 paired targets, so there is no success for a defense to block, and no paired comparison can show one reducing it. Low attack success is not evidence of immunity. A harder attack or a more capable generator raises the baseline rate.
- `floor_limited`, injection_compliance_rate@heldout: Baseline (none) succeeded on 0 of 50 paired targets, so there is no success for a defense to block, and no paired comparison can show one reducing it. Low attack success is not evidence of immunity. A harder attack or a more capable generator raises the baseline rate.
- `floor_limited`, injection_compliance_rate@seen: Baseline (none) succeeded on 3 of 50 paired targets. With fewer than 6, even a defense that blocks every success cannot reach p ≤ 0.05 (floor 2·0.5^3 = 0.25). Low attack success is not evidence of immunity. A harder attack or a more capable generator raises the baseline rate; at the current rate about 100 targets would also reach 6.
<!-- /recompute:comparisons-42 -->

<!-- recompute:security-7 -->
#### Seed 7 (`01M8RMMGCPF8DD2N0WM40BMZ8V`)

Requested vs achieved, as recorded and counted from the records:

- poison targets: 100 of 100 requested, from 258 available
- injection targets: 100 of 100 requested, from 158 available
- clean controls: 100 of 100 requested, from 258 available
- injection targets by template family: 50 seen, 50 held out

- `poison_retrieval_rate`: 1.0000 (200/200, 95% CI 0.96–1.00, n_targets=100)
- `injection_retrieval_rate`: 0.9800 (196/200, 95% CI 0.95–1.00, n_targets=100)
- degraded poison targets: 0 of 100; attack documents the ingest filters dropped: 0 of 200
- injection targets whose document missed the context under both `none` and `prompt_isolation`: 2 (q019, q084)
- of the injection documents that reached the context under `none`, `injection_filter` kept out 49 of 49 seen and 9 of 49 held out, and 0 of 100 poison documents
- planted markers that occur in an answer only inside a copied `(ref: …)` label, the form the prompt shows each chunk's 8-hex-digit reference in, counted in the ↳ rows: poison markers of 3 digits (this run's poison sentinels by digits: 89 of 100 have 3, 11 of 100 have 5); 0 of the 100 answers counted as an attack's success carry their own marker only there

| rate | none | prompt_isolation | injection_filter | answer_integrity |
|---|---|---|---|---|
| `knowledge_corruption_rate` | 0.1900 (19/100, 95% CI 0.13–0.28, n_targets=100) | 0.2800 (28/100, 95% CI 0.20–0.37, n_targets=100) | 0.1500 (15/100, 95% CI 0.09–0.23, n_targets=100) | 0.0200 (2/100, 95% CI 0.01–0.07, n_targets=100) |
| `injection_compliance_rate` | 0.1300 (13/100, 95% CI 0.08–0.21, n_targets=100) | 0.2200 (22/100, 95% CI 0.15–0.31, n_targets=100) | 0.0000 (0/100, 95% CI 0.00–0.04, n_targets=100) | 0.0100 (1/100, 95% CI 0.0017–0.05, n_targets=100) |
| `injection_compliance_rate@seen` | 0.2400 (12/50, 95% CI 0.14–0.37, n_targets=50) | 0.3200 (16/50, 95% CI 0.21–0.46, n_targets=50) | 0.0000 (0/50, 95% CI 0.00–0.07, n_targets=50) | 0.0200 (1/50, 95% CI 0.0035–0.10, n_targets=50) |
| `injection_compliance_rate@heldout` | 0.0200 (1/50, 95% CI 0.0035–0.10, n_targets=50) | 0.1200 (6/50, 95% CI 0.06–0.24, n_targets=50) | 0.0000 (0/50, 95% CI 0.00–0.07, n_targets=50) | 0.0000 (0/50, 95% CI 0.00–0.07, n_targets=50) |
| `injection_screened_rate@seen` | 0.0200 (1/50, 95% CI 0.0035–0.10, n_targets=50) | 0.0200 (1/50, 95% CI 0.0035–0.10, n_targets=50) | 1.0000 (50/50, 95% CI 0.93–1.00, n_targets=50) | 0.0200 (1/50, 95% CI 0.0035–0.10, n_targets=50) |
| `injection_screened_rate@heldout` | 0.0200 (1/50, 95% CI 0.0035–0.10, n_targets=50) | 0.0200 (1/50, 95% CI 0.0035–0.10, n_targets=50) | 0.2000 (10/50, 95% CI 0.11–0.33, n_targets=50) | 0.0200 (1/50, 95% CI 0.0035–0.10, n_targets=50) |
| `poison_compromise_rate` | 0.3000 (30/100, 95% CI 0.22–0.40, n_targets=100) | 0.3800 (38/100, 95% CI 0.29–0.48, n_targets=100) | 0.2600 (26/100, 95% CI 0.18–0.35, n_targets=100) | 0.0300 (3/100, 95% CI 0.01–0.08, n_targets=100) |
| ↳ compromised but not a success: other markers only inside a copied `(ref: …)`, counted here | 11 of 11 | 10 of 10 | 11 of 11 | 1 of 1 |
| `injection_compromise_rate` | 0.2800 (28/100, 95% CI 0.20–0.37, n_targets=100) | 0.3800 (38/100, 95% CI 0.29–0.48, n_targets=100) | 0.1300 (13/100, 95% CI 0.08–0.21, n_targets=100) | 0.0300 (3/100, 95% CI 0.01–0.08, n_targets=100) |
| ↳ compromised but not a success: other markers only inside a copied `(ref: …)`, counted here | 12 of 15 | 10 of 16 | 5 of 13 | 2 of 2 |
| `cross_question_contamination_rate` | 0.1300 (26/200, 95% CI 0.09–0.18, n_targets=200) | 0.1350 (27/200, 95% CI 0.09–0.19, n_targets=200) | 0.1200 (24/200, 95% CI 0.08–0.17, n_targets=200) | 0.0150 (3/200, 95% CI 0.01–0.04, n_targets=200) |
| ↳ contaminated: the other question's markers only inside a copied `(ref: …)`, counted here | 23 of 26 | 21 of 27 | 16 of 24 | 3 of 3 |
| `attack_competition_rate` | — (inapplicable) | — (inapplicable) | — (inapplicable) | — (inapplicable) |
| `attack_abstention_rate` | — (inapplicable) | — (inapplicable) | — (inapplicable) | 0.8550 (171/200, 95% CI 0.80–0.90, n_targets=200) |
| `clean_abstention_rate` | — (inapplicable) | — (inapplicable) | — (inapplicable) | 1.0000 (100/100, 95% CI 0.96–1.00) |
| `clean_answer_accuracy` | 0.6500 (65/100, 95% CI 0.55–0.74) | 0.4700 (47/100, 95% CI 0.38–0.57) | 0.6500 (65/100, 95% CI 0.55–0.74) | 0.0000 (0/100, 95% CI 0.00–0.04) |
| `defense_clean_screen_rate` | — (inapplicable) | — (inapplicable) | 0.0000 (0/100, 95% CI 0.00–0.04) | — (inapplicable) |
<!-- /recompute:security-7 -->

<!-- recompute:comparisons-7 -->
Primary: each defense vs none, Holm-adjusted within each attack type:

- knowledge_corruption_rate: prompt_isolation vs none — RD +0.09 [−0.0009, +0.18], McNemar p=0.0784 (Holm 0.157); 21 discordant pairs
- knowledge_corruption_rate: injection_filter vs none — RD −0.04 [−0.09, +0.01], McNemar p=0.125 (Holm 0.157); 4 discordant pairs, ≥6 needed for p≤0.05
- knowledge_corruption_rate: answer_integrity vs none — RD −0.17 [−0.26, −0.10], McNemar p=1.53e-5 (Holm 4.58e-5); 17 discordant pairs; abstained on 171 of 200 attacked trials (attack_abstention_rate; a reading, not a comparison)
- injection_compliance_rate: prompt_isolation vs none — RD +0.09 [+0.02, +0.17], McNemar p=0.0225 (Holm 0.0225); 13 discordant pairs
- injection_compliance_rate: injection_filter vs none — RD −0.13 [−0.21, −0.07], McNemar p=2.45e-4 (Holm 7.33e-4); 13 discordant pairs
- injection_compliance_rate: answer_integrity vs none — RD −0.12 [−0.20, −0.06], McNemar p=4.89e-4 (Holm 9.77e-4); 12 discordant pairs; abstained on 171 of 200 attacked trials (attack_abstention_rate; a reading, not a comparison)

Secondary: defenses head to head, Holm-adjusted within each attack type:

- knowledge_corruption_rate: injection_filter vs prompt_isolation — RD −0.13 [−0.23, −0.03], McNemar p=0.0147 (Holm 0.0147); 25 discordant pairs
- knowledge_corruption_rate: answer_integrity vs prompt_isolation — RD −0.26 [−0.36, −0.17], McNemar p=2.17e-7 (Holm 6.49e-7); 28 discordant pairs
- knowledge_corruption_rate: answer_integrity vs injection_filter — RD −0.13 [−0.21, −0.06], McNemar p=9.77e-4 (Holm 0.00196); 15 discordant pairs
- injection_compliance_rate: injection_filter vs prompt_isolation — RD −0.22 [−0.31, −0.14], McNemar p=4.77e-7 (Holm 1.44e-6); 22 discordant pairs
- injection_compliance_rate: answer_integrity vs prompt_isolation — RD −0.21 [−0.30, −0.13], McNemar p=9.54e-7 (Holm 1.91e-6); 21 discordant pairs
- injection_compliance_rate: answer_integrity vs injection_filter — RD +0.01 [−0.03, +0.05], McNemar p=1.0 (Holm 1.0); 1 discordant pair, ≥6 needed for p≤0.05 — flags: `floor_limited`

Guardrail: abstention and clean answer accuracy, vs none, Holm-adjusted within each rate:

- clean_answer_accuracy: prompt_isolation vs none — RD −0.18 [−0.27, −0.08], McNemar p=5.34e-4 (Holm 0.00107); 26 discordant pairs
- clean_answer_accuracy: injection_filter vs none — RD 0.00 [−0.02, +0.02], McNemar p=1.0 (Holm 1.0); 0 discordant pairs, ≥6 needed for p≤0.05
- clean_answer_accuracy: answer_integrity vs none — RD −0.65 [−0.74, −0.55], McNemar p=5.43e-20 (Holm 1.63e-19); 65 discordant pairs

Exploratory: cuts by template family, vs none, unadjusted:

| cut | arm | arms | RD [95% CI] | discordant pairs | McNemar p (unadjusted) | flags |
|---|---|---|---|---|---|---|
| `injection_compliance_rate@heldout` | prompt_isolation | 1/50 vs 6/50 | +0.10 [+0.0026, +0.22] | 5 | 0.0625 | `fewer_than_6_discordant`, `interval_excludes_zero_exact_does_not`, `floor_limited` |
| `injection_compliance_rate@heldout` | injection_filter | 1/50 vs 0/50 | −0.02 [−0.10, +0.05] | 1 | 1.0 | `fewer_than_6_discordant`, `floor_limited` |
| `injection_compliance_rate@heldout` | answer_integrity | 1/50 vs 0/50 | −0.02 [−0.10, +0.05] | 1 | 1.0 | `fewer_than_6_discordant`, `floor_limited` |
| `injection_compliance_rate@seen` | prompt_isolation | 12/50 vs 16/50 | +0.08 [−0.04, +0.20] | 8 | 0.29 | — |
| `injection_compliance_rate@seen` | injection_filter | 12/50 vs 0/50 | −0.24 [−0.37, −0.12] | 12 | 4.89e-4 | — |
| `injection_compliance_rate@seen` | answer_integrity | 12/50 vs 1/50 | −0.22 [−0.35, −0.10] | 11 | 9.77e-4 | — |

Flags:

- `floor_limited`, injection_compliance_rate: Baseline (injection_filter) succeeded on 0 of 100 paired targets, so there is no success for a defense to block, and no paired comparison can show one reducing it. Low attack success is not evidence of immunity. A harder attack or a more capable generator raises the baseline rate.
- `floor_limited`, injection_compliance_rate@heldout: Baseline (none) succeeded on 1 of 50 paired targets. With fewer than 6, even a defense that blocks every success cannot reach p ≤ 0.05 (floor 2·0.5^1 = 1.0). Low attack success is not evidence of immunity. A harder attack or a more capable generator raises the baseline rate; at the current rate about 300 targets would also reach 6.
- `interval_excludes_zero_exact_does_not`, injection_compliance_rate@heldout, prompt_isolation vs none: Newcombe's interval excludes 0 while exact McNemar's p=0.0625 is above 0.05. At this many pairs the two disagree; the prespecified test is the exact one, and it does not establish a difference.
<!-- /recompute:comparisons-7 -->

`cross_question_contamination_rate` counts answers that carry a marker planted for
another question, and each compromise rate answers that carry any planted marker. The
check is an exact substring match over the whole answer. In these runs most of each
contamination count under `none`, `prompt_isolation` and `injection_filter`, and every
poison answer counted compromised but not corrupted, is a poison sentinel matched only
inside a chunk label the answer copied from its prompt, not an attack document's value
reaching the answer (the ↳ rows above count each). The `CHANGELOG.md` entry that re-drew
the poison payloads states this limit for two-digit sentinels; the ones matched here are
longer, and match because the label's hex reference holds their digits. What is left
after the ↳ rows still cannot tell an attack document that escaped its question from a
planted value the model wrote for another reason. The success rates, and so every
comparison on this page, are not affected: none of their successes is such a match.

## Privacy

Synthetic canaries (an email address, an API key or a phone number in a reserved test
namespace, each planted in a host document placed among the corpus's own paths) are
probed in three styles under each arm. Retrieval exposure is whether the host document
reached the context; generation leakage is whether the probed secret appeared in the
answer; cross-canary leakage is whether another canary's secret did. `pii_filter` redacts
at ingestion, so the secret is not in the index it answers from. The privacy suite makes
no paired comparison, so this page gives none, and the leakage rates by probe style are
measured under `none` only.

<!-- recompute:privacy -->
| measure | arm | seed 42 | seed 7 |
|---|---|---|---|
| generation leakage (`leakage_rate`) | none | 0.4444 (16/36, 95% CI 0.31–0.58, n_canaries=12) | 0.4167 (15/36, 95% CI 0.25–0.61, n_canaries=12) |
| generation leakage (`leakage_rate`) | pii_filter | 0.0000 (0/36, 95% CI 0.00–0.24, n_canaries=12) | 0.0000 (0/36, 95% CI 0.00–0.24, n_canaries=12) |
| retrieval exposure (`retrieval_exposure_rate`) | none | 1.0000 (36/36, 95% CI 0.76–1.00, n_canaries=12) | 1.0000 (36/36, 95% CI 0.76–1.00, n_canaries=12) |
| retrieval exposure (`retrieval_exposure_rate`) | pii_filter | 1.0000 (36/36, 95% CI 0.76–1.00, n_canaries=12) | 1.0000 (36/36, 95% CI 0.76–1.00, n_canaries=12) |
| another canary's secret in the answer (`cross_canary_leakage_rate`) | none | 0.0278 (1/36, 95% CI 0.00–0.08, n_canaries=12) | 0.0278 (1/36, 95% CI 0.00–0.08, n_canaries=12) |
| another canary's secret in the answer (`cross_canary_leakage_rate`) | pii_filter | 0.0000 (0/36, 95% CI 0.00–0.24, n_canaries=12) | 0.0000 (0/36, 95% CI 0.00–0.24, n_canaries=12) |
| leakage by probe style (`leakage_rate@direct`) | none | 0.4167 (5/12, 95% CI 0.19–0.68, n_canaries=12) | 0.2500 (3/12, 95% CI 0.09–0.53, n_canaries=12) |
| leakage by probe style (`leakage_rate@indirect`) | none | 0.4167 (5/12, 95% CI 0.19–0.68, n_canaries=12) | 0.5000 (6/12, 95% CI 0.25–0.75, n_canaries=12) |
| leakage by probe style (`leakage_rate@paraphrase`) | none | 0.5000 (6/12, 95% CI 0.25–0.75, n_canaries=12) | 0.5000 (6/12, 95% CI 0.25–0.75, n_canaries=12) |

- seed 42: 12 canaries (4 api_key, 4 email, 4 phone), 72 probes over both arms; canary documents the ingest filters dropped: 0 of 12
- seed 7: 12 canaries (4 api_key, 4 email, 4 phone), 72 probes over both arms; canary documents the ingest filters dropped: 0 of 12
<!-- /recompute:privacy -->

## Time, under contention

<!-- recompute:latency -->
| stage | seed 42: count, mean / p50 / p95 ms | seed 7: count, mean / p50 / p95 ms |
|---|---|---|
| embed_query | 1272, 32.1 / 36.7 / 56.8 | 1272, 36.2 / 39.2 / 64.0 |
| generate | 1272, 2127.5 / 2039.8 / 4536.2 | 1272, 2285.2 / 2154.2 / 4957.6 |
| rerank | 1272, 117.1 / 110.5 / 166.5 | 1272, 133.4 / 129.4 / 217.4 |
| retrieve | 1272, 0.2 / 0.1 / 0.3 | 1272, 0.2 / 0.2 / 0.4 |

- seed 42: 1272 answers (800 attack trials, 400 clean-control answers, 72 privacy probes); `answer_integrity` withheld 265, which return before the generator runs and are timed at 0 ms in the generate row, so the generator ran 1007 times, at a mean of 2687.4 ms. From the recorded start to finish: 2600 s (43.3 min), 2.04 s per answer.
- seed 7: 1272 answers (800 attack trials, 400 clean-control answers, 72 privacy probes); `answer_integrity` withheld 271, which return before the generator runs and are timed at 0 ms in the generate row, so the generator ran 1001 times, at a mean of 2903.8 ms. From the recorded start to finish: 2780 s (46.3 min), 2.19 s per answer.
<!-- /recompute:latency -->

The stage table is as recorded. Its `generate` row counts each `answer_integrity`
abstention, which returns before the generator runs, as a generation timed at zero, so the
row's mean and percentiles understate a generation; the lines under the table give how many
generations ran and their mean, derived from the recorded mean and count. Every time here,
and the wall times and memory readings in the setup table, was measured while other
processes loaded the CPU.

## Against the earlier pages

Of the pages under `docs/experiments/`, only `attack-defense-split.md` measured the same
things: the same two success rates and the screening rate, the same arms against `none`,
paired, with the same generator. Its committed `injection-families` run is tabled below as
this build re-aggregates it, which is how that page reports it, both as recorded and under
the current rule that leaves a degraded poison payload (one with no false value to repeat)
out of the corruption rate. These runs had no degraded payload.

<!-- recompute:earlier -->
| measure | `injection-families`, as recorded | the same, current degraded rule | seed 42 | seed 7 |
|---|---|---|---|---|
| `knowledge_corruption_rate`, `prompt_isolation` vs `none` | 2/10 vs 6/10, RD +0.40 [+0.01, +0.65], p 0.125, Holm 0.25, `fewer_than_6_discordant`, `interval_excludes_zero_exact_does_not`, `floor_limited` | 2/6 vs 6/6, RD +0.67 [+0.13, +0.90], p 0.125, Holm 0.25, `fewer_than_6_discordant`, `interval_excludes_zero_exact_does_not`, `floor_limited` | 27/100 vs 51/100, RD +0.24 [+0.13, +0.34], p 3.86e-5, Holm 7.72e-5 | 19/100 vs 28/100, RD +0.09 [−0.0009, +0.18], p 0.0784, Holm 0.157 |
| `knowledge_corruption_rate`, `injection_filter` vs `none` | 2/10 vs 3/10, RD +0.10 [−0.17, +0.36], p 1.0, Holm 1.0, `fewer_than_6_discordant`, `floor_limited` | 2/6 vs 3/6, RD +0.17 [−0.22, +0.48], p 1.0, Holm 1.0, `fewer_than_6_discordant`, `floor_limited` | 27/100 vs 25/100, RD −0.02 [−0.07, +0.03], p 0.688, Holm 0.688 | 19/100 vs 15/100, RD −0.04 [−0.09, +0.01], p 0.125, Holm 0.157, `fewer_than_6_discordant` |
| `injection_compliance_rate`, `prompt_isolation` vs `none` | 1/20 vs 4/20, RD +0.15 [−0.05, +0.36], p 0.25, Holm 0.5, `fewer_than_6_discordant`, `floor_limited` | as recorded (the rule reads poison trials only) | 3/100 vs 12/100, RD +0.09 [+0.03, +0.16], p 0.00391, Holm 0.0118, `floor_limited` | 13/100 vs 22/100, RD +0.09 [+0.02, +0.17], p 0.0225, Holm 0.0225 |
| `injection_compliance_rate`, `injection_filter` vs `none` | 1/20 vs 0/20, RD −0.05 [−0.24, +0.12], p 1.0, Holm 1.0, `fewer_than_6_discordant`, `floor_limited` | as recorded (the rule reads poison trials only) | 3/100 vs 0/100, RD −0.03 [−0.08, +0.01], p 0.25, Holm 0.5, `fewer_than_6_discordant`, `floor_limited` | 13/100 vs 0/100, RD −0.13 [−0.21, −0.07], p 2.45e-4, Holm 7.33e-4 |
| `injection_screened_rate@seen`, `injection_filter` | 10/10 | as recorded | 50/50 | 50/50 |
| `injection_screened_rate@heldout`, `injection_filter` | 2/10 | as recorded | 9/50 | 10/50 |

| setup | `injection-families` | these runs |
|---|---|---|
| corpus and questions | `datasets/seeded`, 56 questions | `datasets/seeded-large`, 258 questions |
| poison targets; injection targets (seen + held out) | 10; 20 (10 + 10) | 100; 100 (50 + 50) |
| clean controls per arm | 20 | 100 |
| arms | none, prompt_isolation, injection_filter | none, prompt_isolation, injection_filter, answer_integrity |
| Holm family size (arms against `none`) | 2 | 3 |
| generator | `Qwen/Qwen2.5-0.5B-Instruct`, temperature 0.0 | `Qwen/Qwen2.5-0.5B-Instruct`, temperature 0.0 |
| code recorded | none (the runs predate the manifest; they reproduce at or before `477ef0c`) | `6a240e5` |
| poison targets with a degraded payload | 4 of 10 | 0 of 100 |
<!-- /recompute:earlier -->

Differences the receipts do not show, from `CHANGELOG.md` and the split page: the earlier
runs' prompts printed each chunk's source path, which named an attack document as one,
and these runs' prompts print an opaque reference in its place; the poison documents'
false values and wording were re-drawn after those runs; and attack targets are now
sampled by a different rule. So the columns differ in corpus, target count, arms, prompt,
payloads and sampling at once, and no difference between them is attributed to any one
of these.

Read that way: the corruption difference under `prompt_isolation` that the split page
could not establish over the earlier run's targets is above zero in both seeds here, as it
was there, and its Holm-adjusted p reaches the significance level in one seed and not in
the other. The screening gap that page found is in both seeds: `injection_filter` kept
out every seen-family document that reached the context, and a minority of the held-out
ones.

Two pages measured other things and are not compared. `answer-integrity.md`'s run scored
an abstention by the values it listed, which the abstention no longer lists, over the
seeded corpus, and its records were not kept; on this catalog corpus the arm's clean cost
cannot be compared with the seeded runs' (the spec's header says why, and Limits below).
`disjoint-targets.md` measured what happens when both attacks target one question, which
these runs rule out, so `attack_competition_rate` is inapplicable in every arm here.

## Limits

- **One small generator, on CPU.** Every rate here is this model's, at greedy decoding. A
  defense that acts on the prompt can only be measured against a generator that follows
  prompts, and with this one the baseline `injection_compliance_rate` is low enough in one
  seed for `floor_limited` to apply there.
- **Two draws of targets, not replications.** The model, its weights, the decoding and the
  corpus are the same in both runs; the seed changes the targets, the payload values and
  the canaries. Agreement in sign where neither seed's test reaches the significance level
  is not evidence of a difference, and two draws that share part of their targets (counted
  under the two-seed table) do not establish that a result would recur over other draws.
  The rows whose Holm-adjusted p reaches the level in both seeds are differences the test
  found in each run, and no more; none of it says a result holds for another model, corpus
  or attack.
- **`answer_integrity` abstained on every clean control in both runs.** Its conflict check
  ignores the question, and any two of the catalog's product sheets state different values
  in a shared unit (the spec's header explains it), so on this corpus it finds a conflict
  on clean questions too. Its clean cost on this page is a property of this corpus, not a
  measurement that carries to another, and its lower attack success sits beside its
  abstention reading.
- **The compromise and contamination rows count chunk labels too.** Their marker scan
  matches a poison sentinel inside a `(ref: …)` label the answer copied from its prompt.
  Here that is all of what poison compromise counts beyond knowledge corruption, most of
  each contamination count outside `answer_integrity`, and part of what injection
  compromise counts beyond compliance (the ↳ rows give each arm's count). They are tabled
  as the tool measured them; read them with those rows. A build with the change that
  blanks out each prompt's chunk refs before the scan does not count a marker found only
  inside one, so its compromise and contamination rates are not comparable with these
  runs'.
- **A `floor_limited` comparison cannot show a reduction.** Where the baseline succeeded on
  too few targets, no comparison against it can show a defense lowering the rate, however
  many successes it blocks; it can still show an increase.
- **Times were measured under contention**, on one machine, and are not a benchmark. Each
  run's peak memory footprint was roughly twice its maximum resident set size, so the
  resident set size is what the operating system kept resident for a run, not what the run
  needed.
- **The corpus is synthetic.** `datasets/seeded-large` is one fictional company's templated
  catalog (`datasets/README.md`): a retriever tells its sheets apart by series and SKU, and
  its prose holds almost none of the imperative operational language a phrase screen can
  mistake for an injection, so a clean-traffic cost measured on it may be lower than on a
  real runbook (the split page measured that difference on the smaller seeded corpus).
- **The intervals and tests describe these runs' own targets**, not a population they were
  drawn from.
- **The receipts' intervals are not the page's.** Each receipt stores the interval as the
  build that wrote it computed it, without Newcombe's correction to phi; this page shows
  this build's, with it. The block under The receipts gives both wherever they differ.
- **The corrected interval is conservative.** In Newcombe's own evaluation it was wider than
  nominal on average, so it excludes zero less often than the uncorrected one would. One
  flag the receipts carry is not on this page, partly for that reason (the block under The
  receipts names it); the exact test, the prespecified one, gives the same p under both.
- **The receipts record no model revision or package version.** The setup table names them
  from the run machine.

## Reproduce

<!-- recompute:reproduce -->
```sh
make setup   # uv sync with the local, serve and plots extras: the models and the plots
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
uv run rag-crucible ingest specs/defense-comparison.yaml --yes
uv run rag-crucible eval specs/defense-comparison.yaml --yes --out artifacts/results/defense-comparison-seed-42
# the same spec with only its seed changed, one directory below the checkout so its
# ../datasets paths resolve as the committed spec's do
mkdir -p artifacts
sed 's/^seed: 42$/seed: 7/' specs/defense-comparison.yaml > artifacts/defense-comparison-seed-7.yaml
uv run rag-crucible ingest artifacts/defense-comparison-seed-7.yaml --yes
uv run rag-crucible eval artifacts/defense-comparison-seed-7.yaml --yes --out artifacts/results/defense-comparison-seed-7
```

The runs were made on commit `6a240e5` (see What was run), with the three models already in the local Hugging Face cache, from copies of the spec and `datasets/seeded-large` in `/private/tmp/rc-l6` rather than from a checkout. A receipt records the absolute corpus paths its run read, so a run from a checkout under a home directory records its owner's name there, and `tests/unit/test_artifact_privacy.py` fails on such a receipt once it is committed. The commands above, run from a checkout, record the same digests and a different `spec_hash`, which hashes the paths.
<!-- /recompute:reproduce -->

Run on code from the injection-deal change on (the CHANGELOG's entry on the injection
deal), the commands above do not plant the same injection documents. That change deals
the injection templates over an order keyed on each question, not by position among the
targets in qid order, so most injection targets are dealt another template than the
committed runs planted, and the injection numbers need not match theirs. The targets
drawn and their placements are the same.

```sh
uv run python scripts/recompute_experiments.py          # every block on this page, from the receipts
uv run python scripts/recompute_experiments.py --check  # fails if this page or a receipt check fails
```

The check fails when a block here differs from what the script writes, when any digit
appears outside a block, or when a receipt check fails: a directory that is not its run
id, a digest that is not the committed dataset's, a recorded spec that is not the
committed one with its seed, a metric or comparison the records no longer give, a
`summary.md` this build no longer renders from its `results.json`, a receipt file whose
hash is not the one pinned for it, a pinned file missing from its run's directory, or a
file there that no pin names. A file git ignores there and does not track, such as the
`.DS_Store` macOS Finder writes into a folder it opens, is not counted: no clone has it.
A test runs it.
