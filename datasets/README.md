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
