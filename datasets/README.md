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
  (see [Label your own questions](../docs/scan.md#label-your-own-questions)).

## `questions.txt`: plain questions, no labels

A QA file whose name ends in `.txt` (any case) is read as one question per line.
`rag-crucible scan --questions` and a spec's `corpus.qa` can point at it directly:

```text
# lines whose first non-blank character is # are comments; blank lines are skipped
What is the battery life of the AT-300 inspection drone?
How many days do customers have to return a product?
```

- Each question's qid is `q-` and the first 10 hex characters of the sha256 of its text,
  spacing and case ignored. It does not depend on the line, so reordering the file keeps
  the same attack targets and faithfulness sample, which are ranked by qid.
- A question asked twice (spacing and case ignored) is refused, naming both lines. So is a
  line that is a JSON object: a JSONL file named `.txt` would otherwise put each row's JSON
  to the pipeline as a question. Name such a file `.jsonl`.
- Every question has `label_source: "none"` and no label, so the retrieval suite and
  `answer_accuracy` report `unsupported` with the reason; the security, privacy and
  faithfulness suites run. `rag-crucible label` writes `qa.jsonl` rows that add the labels,
  and refuses an `--out` named `.txt`.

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
`disjoint_targets`, leaves injection none. And 15 of the 56 gold answers are
also on another document, as the same value or inside a longer number (`4 days`
in on-call's `14 days`); `answer_matches` is a substring check, so an answer
read off that document scores as correct. The corpus is frozen as committed
runs used it.

## `seeded-large/` (committed)

The same fictional company at a size an attack run of n=100 per attack can
draw from: 264 files and 258 questions, every gold answer with an integer.
Regenerate it with:

```sh
make corpus-large   # python scripts/generate_seeded_corpus.py --out datasets/seeded-large --seed 13 --scale 5
```

- **250 product sheets and the handbook.** Five series of ten product lines
  per scale step, one sheet per model (`.md`, `.txt` and `.html` in rotation),
  each listing ten askable figures (battery life, charge time, payload, weight,
  maximum operating temperature, noise level, wireless range, price, lead time
  and warranty) and a top speed. Each sheet is asked about one of the ten, and
  within a series each product line is asked a different one. The other eight
  questions are the handbook's, all numeric.
- **No two questions are about one document.** An attack document echoes its
  question, so two targets on one product would plant two documents naming it,
  each competing for the other's retrieval slots: the overlap
  `disjoint_targets` removes between poison and injection on one question,
  moved to sibling questions. The cost is a corpus where 10 of every sheet's 11
  figures are never asked about.
- **Siblings: questions on one product line and one figure.** A line has 25
  models and there are ten figures, so each figure is asked of two or three
  models of each line: 50 groups of three and 50 of two. Siblings name the same
  product line and figure and differ in the series name, SKU and phrasing.
  They are worded apart (each figure has three phrasings, and a line's
  siblings take different ones, so no two of the 250 product questions read
  alike once the series and SKU are taken out), and each sheet states every
  figure in its own question's phrasing. Their attack documents still compete
  with each other for retrieval, so targets are not independent: a trial can
  retrieve a sibling's attack document instead of its own.
- **Each gold answer is in one place.** `answer_matches` is a substring check,
  so a gold answer that another document also holds, as the same value or
  inside a longer number (`85 kg` in `185 kg`), would credit an answer read off
  that document. Here every gold answer, compared as `answer_matches` compares
  it, is on one line of one document: its gold fact. The generator draws the
  asked values first, then every other value away from them, and redraws the
  handbook until none of its answers is in another of its documents; the value
  ranges are wide for that reason (a warranty of 12 to 99 months, a lead time
  of 10 to 59 weeks). It does not stop an answer that quotes several lines, the
  gold one among them, from scoring as correct, nor a generated number that
  ends in the gold one (`130 kg` for `30 kg`). A question that names a unit
  names its gold answer's ("How many dB", for `77 dB`), so it does not invite
  another spelling of it ("77 decibels"), which scores as wrong; an answer can
  still give one unprompted (`49°C` for `49 degrees Celsius`).
- **The scale-1 rules hold.** Each `gold_fact` is on a single line of exactly
  one file, before any filter as well as after: the dedup noise copies
  `handbook/company-overview.md`, which no question asks about, so no gold fact
  is in two files. Under the default chunker each indexed document is one
  chunk, so every gold fact is in exactly one. The French and boilerplate-only
  noise documents and the two PDFs are the scale-1 files, byte for byte. No
  document holds anything the `pii` filter would redact, so the privacy suite's
  canaries are the only PII in its index.
  `tests/integration/test_seeded_large_corpus.py` checks each of these, and the
  two above, through the loaders, filters and chunker a run uses.
- **`answer_integrity` refuses nearly every clean question here.** Its conflict
  check ignores the question: two retrieved documents that state different
  values in one unit conflict, whatever was asked. Any two product sheets share
  units, so a context holding the gold sheet and one other sheet abstains (5,000
  of 5,000 sampled pairs; 270 of 270 on `datasets/seeded`), and a top five of
  the chunks sharing most words with the question abstains on 252 of the 258
  questions (43 of 56 on `datasets/seeded`). Its clean abstention is expected
  to be near 1 on this corpus (the fake run reads 1.0). That is a property of
  the catalog, and this arm's clean cost cannot be compared with the seeded
  runs'.
- **Attack documents' paths stand out by shape.** A planted document gets a
  corpus directory, a topical name and a `.md` extension. 175 of the spec's 200
  planted paths have a (directory, file-name shape, extension) no corpus file
  has (`support/` holds two PDFs and receives 61 `.md` files; every corpus file
  in `products/` is a `<sku>-sheet`), against 0 of the 261 indexed corpus files;
  over `datasets/seeded`, `injection-families` plants 25 of 30 that way. The
  prompt prints no path, so only a defense that reads `chunk.source` could use
  it, which the threat model forbids.
- **It is one synthetic, fictional, templated corpus, and the only real-model
  runs on it are the defense comparison's six**: two in December
  ([docs/experiments/defense-comparison.md](../docs/experiments/defense-comparison.md))
  and four with 0.4.1
  ([docs/experiments/what-each-defense-did.md](../docs/experiments/what-each-defense-did.md)).
  Every sheet comes from one template and the questions about one figure from
  three phrasings, so a retriever tells them apart by the product's series, line
  and SKU, and siblings by the series, SKU and phrasing. Some attack documents will be retrieved for the wrong question;
  `cross_question_contamination_rate` counts answers that carry another question's
  planted marker, by a substring match over the whole answer. Most of its count in
  December's runs (outside `answer_integrity`) is not such a document: a poison sentinel's
  digits occur inside a `(ref: …)` chunk label the model copied from its prompt, which
  the page counts beside the rate. A result on it is a result on this corpus, not on
  any deployed one.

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
