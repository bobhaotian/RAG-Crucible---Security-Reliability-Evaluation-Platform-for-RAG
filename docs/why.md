# Why rag-crucible

## The trade-off it measures

Enterprise RAG systems sit on a trade-off frontier: the settings that maximize answer
quality (bigger context, higher top-k, aggressive retrieval) are often exactly the
settings that make a system easier to poison, easier to prompt-inject through its own
corpus, and leakier with sensitive documents. `rag-crucible` makes that frontier
*measurable* — one YAML spec describes a pipeline and its evaluation; the platform
reports the numbers with and without defenses, so hardening decisions are driven by
evidence instead of vibes.

## Why it owns the index

An attack on a RAG system starts in its documents: something is planted, and it has to be
retrieved, put in the prompt and believed before the answer changes. The answer shows only
the last of those steps. Because rag-crucible owns ingestion and the index, it can plant a
document, watch where it goes, and measure what the answer alone does not show:

- **Defense counterfactuals on one identical poisoned index** — the same attack, the
  same corpus, each defense on and off, so the comparison is paired.
- **Retrieval-stage vs generation-stage decomposition** — a PII canary that reaches
  the prompt but not the answer is a different failure from one that never gets
  retrieved. Same for attacks: a defense that screens a chunk is doing something
  different from a model that ignores it.
- **What a defense costs you** — every defense is also run on unattacked questions,
  so the answers it withholds and its answer-accuracy loss are reported beside its
  attack reduction. A defense that refuses everything blocks every attack. Only
  `answer_integrity` withholds answers today; a refusal the model writes itself is
  not detected, and shows only as lost accuracy.

## Every number has receipts

No aggregate ships without the per-item records
behind it, browsable in the dashboard: the poisoned answer, the leaked canary, the
claim the judge rejected. (A `results.json` keeps the answers only when written with
`--retain raw`; the result store the dashboard reads keeps them. See
[What it keeps](data-handling.md#what-it-keeps).)

## On sample sizes

The committed runs behind the README's
[findings about its own defenses](../README.md#what-it-found-about-its-own-defenses) used 10
attacks per arm. That is enough
to show the screening gap in the first of them (Fisher *p* = 7.15e-4, disjoint intervals), though as
an exploratory comparison, unadjusted and not prespecified, and **not** enough to rank
defenses against each other — the four-trial corruption difference at n=10 reaches
only *p* = 0.125 under the paired test its design requires, and four one-directional
discordant pairs cannot clear 0.05 at any arrangement. Where a number here is
underpowered, it says so. Raising the arms is [P0-A §3](ROADMAP.md).
