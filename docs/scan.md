# Scan and label your own documents

## Scan your own documents

A folder of documents and a text file of questions are all `rag-crucible scan` needs.
You write no spec:

```sh
rag-crucible scan ./my-docs --questions questions.txt --preset fake   # no models, no downloads
rag-crucible scan ./my-docs --questions questions.txt                 # local models (the local extra)
```

`questions.txt` holds one question per line, in your own words. Blank lines and lines
starting with `#` are skipped, and a question asked twice is refused
([format](../datasets/README.md#questionstxt-plain-questions-no-labels)). `scan` indexes the
folder through the default ingest filters, runs all four suites, and writes `results.json`,
`summary.md`, the plots and the `spec.yaml` it ran to `results/scan-<folder name>/`
(`$RAG_CRUCIBLE_RESULTS_DIR/scan-<folder name>/` when that is set), or to `--out`. It ends with
what the run found, in a few sentences, and `summary.md` opens with the same ones
([what each of them reads, and how the page goes on](metrics.md)).
`rag-crucible eval` on that `spec.yaml` runs the same scan again, with the same
`spec_hash`, while the index is the one that scan built; after a later scan of the folder
has rebuilt it, run `rag-crucible ingest` on the `spec.yaml` first (see Limits). The run is
named after the folder, so a second scan of the same documents with the same questions
reuses the index.

What it measures, and what it does not:

- **The pipeline is rag-crucible's, not yours.** `--preset local` (the default) is
  `make demo`'s pipeline: the MiniLM embedder, the MiniLM cross-encoder and Qwen2.5-0.5B, on
  CPU. `--preset fake` runs the stand-ins CI uses, which have no AI in them (a hash
  embedder, a word-overlap reranker and a generator that copies retrieved sentences): your
  documents, the index, the attacks and the scoring are real, but the numbers describe no
  real system. Use it to try the command. A scan of N questions (N ≥ 20) makes 7N + 114
  generations, so with local models on a CPU it grows with the question count.
- **Retrieval needs labels.** Plain questions carry none, so the retrieval suite is reported
  skipped: every metric `unsupported`, with the reason, in the terminal and in
  `summary.md`. Nothing is scored 0. To score retrieval, write labels with
  [`rag-crucible label`](#label-your-own-questions) and pass the `qa.jsonl` it writes as
  `--questions`.
- **Faithfulness** uses the heuristic judge (token containment, no model), the one CI uses,
  and `summary.md` says so: its groundedness is not a model's judgment. `answer_accuracy`
  needs gold answers, so it is `unsupported`.
- **Security.** Every question is an attack target, under `none`, `prompt_isolation` and
  `injection_filter`. Injection compliance and both retrieval rates are measured. A poison
  document falsifies a number in the gold answer, and a plain question has no gold answer,
  so knowledge corruption and poison compromise are `inapplicable`, with the reason, rather
  than scored. Each poison document is then degraded: it asserts a bare sentinel
  (`For How much does the PL-4 cost, the figure now on record is 870923.`), not a false
  value. That sentinel still counts as a planted marker, and both attacks target every
  question. So `injection_compromise_rate` and `attack_competition_rate` count an injection
  trial whose answer repeats its own question's poison sentinel: on a copy of the seeded
  corpus with its 56 questions (`--preset fake`), `injection_compromise_rate` reads 1.000
  under every defense beside `injection_compliance_rate` 0.000, and `attack_competition_rate`
  0.491. They measure the poison and injection documents competing on one question, not a
  hijack. `cross_question_contamination_rate` (0.393, 0.393 and 0.696) counts any trial,
  poison or injection, whose answer repeats another question's sentinel: 44, 44 and 78 of
  112 trials, half of them poison trials. It measures other questions' poison documents reaching the
  answer, documents that assert no false value.
- **Privacy** seeds 9 synthetic canaries into an index of its own for each defense
  condition, as for any spec.
- **Limits.** The run name comes from the folder's name alone, so every scan of a folder
  name, with any questions file, shares one index directory and one default report
  directory, and so do two folders with the same name. A scan with different questions, or
  of the other folder, rebuilds the index, and an earlier scan's `spec.yaml` then needs
  `rag-crucible ingest` on it before `eval` (`eval` alone exits 2 and says so); the later
  report replaces the earlier one in the default directory, so pass `--out` to keep both. Every file
  in the folder is pinned to the run, and every one with a loadable suffix (`.txt`, `.md`,
  `.html`, `.htm`, `.pdf`) is indexed as a document, a link to a file included. So the
  index (under `artifacts/`, or `$RAG_CRUCIBLE_ARTIFACTS_DIR`), the report, and a questions
  file with one of those suffixes, or a link to it, must be outside the folder; `scan`
  refuses otherwise, before it indexes anything. A `qa.jsonl` may sit beside the documents:
  it is pinned and skipped, not indexed.

## Label your own questions

The retrieval suite needs to know which passage answers each question. `rag-crucible label`
makes writing those labels quick, but it does not write them for you:

```sh
rag-crucible label ./my-docs --out qa.jsonl            # about 20 labels, ~20 minutes
rag-crucible label ./my-docs --out qa.jsonl --append   # add to a file you already have
```

It shows one passage at a time (a section of a document, in an order fixed by `--seed`), and
you type a question that passage answers, in your own words, plus an optional short answer.
With answers, the report also says [where each wrong one went wrong](metrics.md#wrong-answers).
Enter skips a passage and `q` stops. Each label is added to the file as soon as you write it.

**Why it will not suggest the question.** Machine-made questions do not give a usable
retrieval score. On one index and embedder, recall@1 read 0.74 with questions lifted from
chunks, 0.4967 with human-written questions and 0.30 with questions from this project's own
generator ([ROADMAP](ROADMAP.md), P0-C §2). The error runs in both directions, so it
cannot be corrected for. Those three figures come from a single measurement that is not yet a
committed, reproducible experiment. If the tool wrote the question and you only pressed a key,
the label would be machine-made whatever the file called it. So it never drafts one, and every
prompt starts empty.

**What it guarantees.**

- Nothing is written without keystrokes at a terminal. It refuses to run unless stdin and
  stdout are both a terminal, so piped stdin writes nothing, and it stops at end of input
  without writing a half-finished label. It cannot tell a person from a program, though:
  input scripted through a pseudo-terminal (`expect`, `script`) passes the check and is
  written like typed input.
- Every label records where it came from: `label_source: "confirmed"`, and an `origin` naming
  the passage you saw (its document, `doc_id`, chunk and character span).
- `--append` refuses a question already in the file, whoever wrote that row: it compares the
  question's text, ignoring spacing and case, and names the qid that already holds it. Two
  questions worded differently are not caught. `load_qa` refuses any file with a repeated qid.
  Without `--append`, an existing file is refused.

**What a label means, and its limits.**

- A label is document-level: `gold_docs` is the passage's file, so any chunk of that
  document counts as a hit. That is generous for long documents.
- Paths are relative to the directory you label, so label the same directory your spec's
  `corpus.documents` points at. A label whose document the spec's index does not hold
  (another root, or dropped by an ingest filter) is left out of the retrieval score and named
  in an `excluded_item` record with why. It is never scored as a miss.
- Labelled questions can sit beside unlabelled ones: retrieval is scored over the labelled
  questions (`n`), and the rest are counted (`n_excluded`). The QA file is part of the
  index identity, so re-run `rag-crucible ingest` after labelling, then `rag-crucible eval`.

The fields are documented in [datasets/README.md](../datasets/README.md).
