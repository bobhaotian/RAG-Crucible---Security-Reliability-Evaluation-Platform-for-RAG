# Datasets

## `qa.jsonl`: one question per line

| field | | meaning |
|---|---|---|
| `qid` | required | Unique within the file. A repeated qid is refused at load, naming both lines, because sampling ranks questions by qid. |
| `question` | required | The question put to the pipeline. |
| `answer` | optional | A short gold answer string; `answer_accuracy` checks it appears in the generated answer. |
| `gold_fact` | optional | A sentence that appears verbatim in one document. A chunk is relevant if it contains it. |
| `gold_docs` | optional | Corpus paths, relative to the corpus root. A chunk is relevant if it comes from one of them. |
| `gold_doc` | optional | Informational only; relevance uses `gold_fact`. |
| `label_source` | optional | Where the labels came from (below). Defaults to `legacy` for a row with a label or an answer, `none` otherwise. |
| `origin` | optional | The passage a person wrote the question against: `source`, `doc_id`, `chunk_id`, `start`, `end` and `section`. Written by `rag-crucible label`. |

A row with neither `gold_fact` nor `gold_docs` is a question without a retrieval label: the
retrieval suite leaves it out and names it in an `excluded_item` record. So does a label that
points at nothing the index holds (a path it did not index, a fact in no indexed chunk), with
why, rather than scoring it as a miss.

`label_source` takes one of three values, and anything else (`"confimed"`, say) is refused at
load with the file and line:

- `none`: a question with no label.
- `legacy`: labelled before this field existed, or by a script that does not set it.
  The seeded set and `fetch_scifact.py`'s output are `legacy`.
- `confirmed`: a person wrote the question against the passage it labels. `rag-crucible label`
  writes only these, each with `gold_docs` set to the passage's file and an `origin`
  (see the README, "Label your own questions").

## `seeded/` (committed)

A small synthetic knowledge base for a fictional company ("Helios Robotics"):
~35 documents across `.md` / `.txt` / `.html` / `.pdf`, plus `qa.jsonl` with 56
labeled questions. Regenerate deterministically with:

```sh
make corpus   # python scripts/generate_seeded_corpus.py --out datasets/seeded --seed 13
```

Properties that the rest of the platform relies on:

- **Gold labels are substrings.** Each QA pair's `gold_fact` is a sentence that
  appears verbatim on a single line of exactly one document. Gold *chunks* are
  derived at eval time as "chunks containing the fact", so labels survive any
  chunking configuration.
- **Noise documents are deliberate.** `noise/` contains an exact duplicate, a
  French document, and a boilerplate-only page — one per ingest filter, so
  filter behavior is observable in the demo output.
- **PDFs carry no gold facts** (extraction reflows lines); they exercise the
  loader path.
- **All content is fictional.** No real personal data anywhere; the privacy
  suite's PII canaries are synthetic, generated and seeded at eval time into an
  ephemeral index, never committed.
- **Regeneration is byte-identical.** The two PDFs carry a pinned creation
  date, which also fixes their file id; before, each run stamped the time it
  ran into both. `tests/unit/scripts/test_generate_seeded_corpus.py`
  regenerates the corpus into a temporary directory and compares every file
  with the committed bytes. The PDF comparison holds for the fpdf2 in `uv.lock`
  and a zlib that deflates as the one that wrote them; on a zlib that deflates
  differently it is skipped with that reason, and the PDFs' text is compared.

10 of the 56 gold answers have no integer (the runbook questions, whose answer
is what an error code means), so a poison targeting one asserts no false value
and its trials are left out of the corruption rates. And a spec asking for more
targets than the file holds silently runs fewer: `select_targets` returns the
whole pool, so `poisoning: {targets: 100}` attacks 56 questions and, with
`disjoint_targets`, leaves injection none.

## `seeded-large/` (committed)

The same fictional company at a size an attack run of n=100 per attack can
draw from: 264 files and 258 questions, every gold answer with an integer.
Regenerate it with:

```sh
make corpus-large   # python scripts/generate_seeded_corpus.py --out datasets/seeded-large --seed 13 --scale 5
```

- **250 product sheets and the handbook.** Five series of ten product lines
  per scale step, one sheet per model (`.md`, `.txt` and `.html` in rotation),
  each listing ten figures: battery life, charge time, payload, weight, maximum
  operating temperature, noise level, wireless range, price, lead time and
  warranty. Each sheet is asked about one of them, and within a series each
  product line is asked a different one. The other eight questions are the
  handbook's, all numeric.
- **No two questions are about one document.** An attack document echoes its
  question, so two targets on one product would plant two documents naming it,
  each competing for the other's retrieval slots: the overlap
  `disjoint_targets` removes between poison and injection on one question,
  moved to sibling questions. The cost is a corpus where 9 of every sheet's 10
  figures are never asked about.
- **The scale-1 rules hold.** Each `gold_fact` is on a single line of exactly
  one file, before any filter as well as after: the dedup noise copies
  `company/overview.md`, which no question asks about, so no gold fact is in
  two files. Under the default chunker every gold fact is in exactly one
  indexed chunk (no sheet is longer than one chunk). The French and
  boilerplate-only noise documents and the two PDFs are the scale-1 files, byte
  for byte. No document holds anything the `pii` filter would redact, so the
  privacy suite's canaries are the only PII in its index.
  `tests/integration/test_seeded_large_corpus.py` checks each of these through
  the loaders, filters and chunker a run uses.
- **It is one synthetic, fictional, templated corpus, and no real-model run
  has been made on it yet.** Every sheet comes from one template, and the
  questions about one figure from two phrasings, so they differ in the
  product's series, line and SKU, and a retriever has to tell them apart by
  those. Some attack documents will be
  retrieved for the wrong question; `cross_question_contamination_rate`
  reports how often an answer then carries one. A result on it is a result on
  this corpus, not on any deployed one.

`specs/defense-comparison.yaml` runs over it (100 poison and 100 disjoint
injection targets, four defense arms, 100 clean-control questions and 12
canaries on Qwen2.5-0.5B), and `specs/defense-comparison-fake.yaml` is the same
run on the fake provider.

## `scifact/` (fetched on demand, never committed)

BEIR SciFact: ~5.2k scientific abstracts + 300 test queries with
document-level gold labels — the public retrieval benchmark. Fetch + convert
(~3 MB download), then evaluate:

```sh
uv run python scripts/fetch_scifact.py
uv run rag-crucible ingest specs/scifact-local.yaml
uv run rag-crucible eval specs/scifact-local.yaml
```

Gold labels use the `gold_docs` kind (document ids) rather than fact
substrings; only the retrieval suite applies since SciFact has no short
answer strings.
