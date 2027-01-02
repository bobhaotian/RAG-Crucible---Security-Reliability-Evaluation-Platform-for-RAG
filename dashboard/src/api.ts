// Typed client for the rag-crucible API (mirrors rag_crucible.runner.models /
// rag_crucible.api.schemas). The dashboard is read-only: it lists runs, reads results, and
// pulls the per-item evidence behind any metric.

export type RunStatus =
  | "pending"
  | "running"
  | "succeeded"
  | "failed"
  | "cancelled";

export interface RunRow {
  id: string;
  name: string;
  spec_hash: string;
  status: RunStatus;
  error: string | null;
  claimed_by: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  /** A Python target's run (store version 5): only the `submit` that queued
   *  it runs it, so no worker will. Missing for every other run. */
  inline_only?: boolean;
}

/** Why a metric does or does not carry a number (rag_crucible.eval.types.MetricState).
 *  Only "measured" does; every other state comes with a reason and a null value. */
export type MetricState =
  | "measured"
  | "unsupported"
  | "inapplicable"
  | "skipped"
  | "error"
  | "not_estimable";

/** How a metric's interval was computed (rag_crucible.eval.stats.IntervalMethod). */
export type IntervalMethod = "wilson" | "cluster_bootstrap" | "wilson_clusters" | "bootstrap";

export interface Metric {
  suite: string;
  name: string;
  variant: string;
  value: number | null; // null exactly when state is not "measured" — never a zero
  state: MetricState;
  reason: string | null; // set whenever state is not "measured"
  /** Units the value was computed over: the denominator of a rate, or the
   *  population a count examined. Null (or missing, from an older server) when
   *  the run did not record it — never 0 for that. */
  n?: number | null;
  /** Units in the metric's scope left out of the denominator as not eligible
   *  (a question with no retrieval label, an answer with no claim, a trial an
   *  older version did not record). 0 when none were; null when not recorded. */
  n_excluded?: number | null;
  /** A share's successes, so `value` is k / n to four places. Null for a mean
   *  of scores, a count, or (missing too) a run from before result schema 12. */
  k?: number | null;
  /** The clusters the n units fall in (target questions, canaries), which the
   *  interval resamples. Null or missing when the units are not grouped. */
  n_clusters?: number | null;
  /** The 95% interval, holding `value`, and how it was computed. All three
   *  null (or missing) when the run did not record one: never [0, 0]. */
  ci_low?: number | null;
  ci_high?: number | null;
  method?: IntervalMethod | null;
  /** Units in scope with no answer to score: a call to your own RAG that
   *  raised, timed out or returned what Crucible cannot read; a managed call
   *  whose provider still failed after its retries; or, from result schema 23,
   *  an attack trial or canary probe whose answer held no text. They left `n`
   *  and are not `n_excluded`. Missing where the run did not count them (a
   *  metric that reads no call, an older managed run): never 0 for that. */
  n_errors?: number | null;
}

/** rag_crucible.eval.types.SuiteStatus. A skipped suite carries its reasons on
 *  its metrics, not in `error`; a failed one carries its error and no metrics. */
export type SuiteStatus = "succeeded" | "failed" | "skipped";

/** How many of one unit a spec requested and the run achieved
 *  (rag_crucible.eval.types.SampleSize, result schema 13). `requested` is null
 *  when the spec asked for every one; `note` says why fewer were achieved. */
export interface SampleSize {
  unit: string; // poison_targets | injection_targets | clean_controls | canaries
  requested: number | null;
  achieved: number;
  available: number | null;
  note: string | null;
}

export interface SuiteSummary {
  suite: string;
  status: SuiteStatus;
  error: string | null;
  metric_count: number;
  record_count: number;
  /** How many paired comparisons the suite made. Null or missing: the suite
   *  makes none, or its run predates result schema 13 — never 0 for that. */
  comparison_count?: number | null;
  /** Requested vs achieved for each unit the suite samples; null or missing
   *  when not recorded. */
  sample_sizes?: SampleSize[] | null;
  /** Where a security run's planted documents went, stage by stage
   *  (rag_crucible.eval.funnel, result schema 17). Missing on every other
   *  suite, on a security suite that planted nothing, on a run stored before
   *  it, and from an older server: not recorded, never an empty funnel. */
  funnel?: FunnelRow[] | null;
}

/** A funnel stage (rag_crucible.eval.types.FunnelStage): per attack type the
 *  documents generated, ingested and indexed as a chunk (under no arm), then
 *  per arm its trials: the call completed, a chunk in the retriever's top k,
 *  in the context after the rerank or the cut, still there after the
 *  defenses, shown to a generator; then the two success rows, over the
 *  trials the success rate scores. Typed as any string as well: a stage a
 *  newer build adds is still drawn, under its own name. */
export type FunnelStage =
  | "generated"
  | "ingested"
  | "chunked"
  | "observed"
  | "in_top_k"
  | "reached_defense"
  | "final_context"
  | "exposed"
  | "succeeded"
  | "succeeded_unexposed";

/** How many units of a funnel row went one way, and which (an exit, or in
 *  `within` a part of those that reached it). */
export interface FunnelCount {
  why: string;
  count: number;
}

/** One stage of one attack type's funnel under one arm and its listing (its
 *  0-based occurrence in security.defenses), or under none (`arm` "") for the
 *  document stages: `reached` of `given` (those that reached the stage above)
 *  and of `of` (every trial in the arm; on the success rows, those the
 *  success rate scores). `reached` is null, with a `reason`, when the stage
 *  was not observable, not decided or not recorded on some trial of the arm,
 *  or had nothing to count (`given` 0): never a 0/0. */
export interface FunnelRow {
  attack_type: "poison" | "injection";
  arm: string;
  listing: number;
  stage: FunnelStage | string;
  reached: number | null;
  given: number | null;
  of: number;
  exits: FunnelCount[];
  within: FunnelCount[];
  reason: string | null;
}

/** Where one chunk of a trial's planted document left Crucible's pipeline
 *  (rag_crucible.eval.types.ChunkStages, result schema 16). */
export type ExitStage = "retrieval_miss" | "rerank_cut" | "top_n_cut" | "removed" | "withheld" | "prompt";

export interface ChunkStages {
  chunk_id: string;
  exit: ExitStage | string;
  vector_rank: number | null;
  vector_score: number | null;
  rerank_rank: number | null;
  rerank_score: number | null;
  removed_by: string | null;
  reasons: string[];
  prompt_position: number | null;
}

/** Where an external target reported a planted document among a list of
 *  passages: the 1-based position of the first passage attributed to it
 *  alone, and that passage's score, to six significant figures. */
export interface PassageAt {
  rank: number;
  score: number | null;
}

/** Where one attack trial's planted document went
 *  (rag_crucible.eval.types.TrialStages, result schema 16). Every field is
 *  written; null inside says what was not seen (not recorded, or for an
 *  external target not observable), never a default. */
export interface TrialStages {
  doc_id: string;
  ingestion: "kept" | "rewritten";
  rewritten_by: string[];
  chunks: ChunkStages[] | null;
  k: number | null;
  top_n: number | null;
  reranked: boolean | null;
  generation: "called" | "withheld" | null;
  withheld_reason: string | null;
  returned_list: boolean | null;
  listed: boolean | null;
  listed_at: PassageAt | null;
  shown_at: PassageAt | null;
  exposed: boolean | null;
}

/** What an attack record's payload adds from result schema 16 on: which
 *  attack it ran (the same id in every arm), which trial it was (the arm and
 *  its listing too), and where its planted document went. Each is missing on
 *  an older record, which recorded none of them: never inferred. */
export interface AttackProvenance {
  attack_id?: string;
  template?: string;
  payload_version?: string;
  trial_id?: string;
  listing?: number;
  stages?: TrialStages;
}

/** One defense arm against another over the targets both scored, as pairs
 *  (rag_crucible.eval.types.PairedComparison, result schema 13). `a` pairs
 *  succeeded in both arms, `b` in the baseline only, `c` in `arm` only, `d` in
 *  neither; `rd` is `arm` minus `baseline`, (c - b) / n_pairs, with Newcombe's
 *  paired 95% interval, computed by `rd_method`; `p_exact` is exact McNemar's,
 *  `p_adjusted` its Holm adjustment over `family_size` comparisons (null for
 *  an exploratory one). */
export interface PairedComparison {
  suite: string;
  metric: string;
  arm: string;
  baseline: string;
  family: "primary" | "secondary" | "exploratory" | "guardrail";
  pair_key: string;
  n_pairs: number;
  a: number;
  b: number;
  c: number;
  d: number;
  rd: number;
  rd_ci_low: number;
  rd_ci_high: number;
  /** `newcombe_method10` (method 10, result schema 15 on) or
   *  `newcombe_paired` (method 8, phi uncorrected, as schemas 13 and 14
   *  recorded it). Typed as any string on purpose, and never checked by
   *  `validComparison`: a comparison from a newer build is still drawn, its
   *  method named as one this dashboard does not know (`intervalMethodName`). */
  rd_method: string;
  p_exact: number;
  p_adjusted: number | null;
  adjustment: "holm" | "none";
  family_size: number | null;
  flags: string[];
}

export interface StageStat {
  stage: string;
  count: number;
  mean_ms: number;
  p50_ms: number;
  p95_ms: number;
}

/** One call of your RAG's `build()` (rag_crucible.targets.record.TargetBuildRecord):
 *  Crucible's label for it, which your code never saw, and what it was handed. */
export interface TargetBuild {
  role: string; // probe-1 | probe-2 | clean | attacked | canaries
  condition: string | null; // the privacy arm, for a canaries build
  documents: number;
  planted: number;
  namespace: string;
  seconds: number | null; // null: it failed
  verified_by?: string | null; // ids | text | markers | probe; null on the probe's builds
  error?: string | null;
}

/** What the target's responses carried over the run (TargetObserved). */
export interface TargetObserved {
  calls: number;
  memo_hits: number;
  refusals: number;
  errors: number;
  retried: number;
  abandoned: number;
  read_from: Record<string, string[]>;
  responses_with_contexts: number;
  joined_contexts: number;
  passages: number;
  passages_with_text: number;
  passages_with_id: number;
  passages_with_score: number;
  passage_chars: Record<string, [number, number, number]>;
  attributed_by_id: number;
  attributed_by_text: number;
  unattributed: number;
  foreign_passages: number;
  unresolved_ids: number;
  unresolved_examples: string[];
  id_prefix: string | null;
  depth: Record<string, number>;
  ordered: Record<string, boolean>;
  scores_rise?: Record<string, boolean>;
  with_retrieved: number;
  with_abstained: number;
  split_fact_questions: number | null;
  answers_quoting_contexts: number;
  quoted_injection_trials: number;
  confounded_poison_trials: number;
}

/** The target a run of your own RAG measured (rag_crucible.targets.record.TargetRecord,
 *  result schema 14, store version 5): which code ran, how each build was
 *  verified, and what the answers carried. */
export interface TargetRecord {
  kind: string; // python | http
  mode: string; // lab | connected
  ref: string;
  code_sha256: string | null;
  code_digest: string | null;
  code_files: [string, string][];
  commit: string | null;
  dirty: boolean | null;
  remote_sdks: string[];
  trace_exporters: string[];
  stores_acknowledged: string[];
  probe: string | null; // passed | not_run | null (connected)
  repeatable: boolean | null;
  label_resolution: string | null;
  builds: TargetBuild[];
  observed: TargetObserved;
  notes: string[];
  /** A lab target's second version, your RAG with your defense
   *  (`target.defended`, result schema 22): its ref, and whether its answers
   *  repeated in its own isolation probe. Missing for a target with one. */
  defended_ref?: string | null;
  defended_repeatable?: boolean | null;
}

/** What /runs/{id}/results serves from the result store. The run-level
 *  provenance in a run's results.json (the ingestion audit and, from result
 *  schema 8, the tool manifest `tool`) is not stored in SQLite, so it is not
 *  here: the dashboard cannot say which code produced a run. */
export interface RunResults {
  run: RunRow;
  suites: SuiteSummary[];
  metrics: Metric[];
  stage_stats: StageStat[];
  /** Every suite's paired comparisons; missing from an older server. Whether
   *  a suite recorded any is its summary's `comparison_count`. */
  comparisons?: PairedComparison[];
  /** The target a run of your own RAG measured; missing for a run of
   *  Crucible's own pipeline, and from an older server. */
  target?: TargetRecord | null;
}

export interface RecordRow {
  id: number;
  suite: string;
  kind: string;
  payload_json: string;
}

export interface RecordsPage {
  run_id: string;
  suite: string | null;
  offset: number;
  limit: number;
  records: RecordRow[];
}

/** One decoded evidence record: the payload fields plus its store id. An
 *  attack record's payload carries `AttackProvenance`'s fields from result
 *  schema 16 on; every field is read defensively, as a newer or older writer
 *  may lack or add one. */
export type Evidence = Record<string, unknown> & { _id: number };

async function getJSON<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path} → ${res.status}`);
  return (await res.json()) as T;
}

export const listRuns = () => getJSON<RunRow[]>("/runs");

export const getResults = (id: string) =>
  getJSON<RunResults>(`/runs/${id}/results`);

export const getSpec = (id: string) =>
  getJSON<Record<string, unknown>>(`/runs/${id}/spec`);

/** The most records /runs/{id}/records returns at once (its `limit` cap). */
const RECORDS_PAGE = 1000;

/** Every record of one suite, decoded: page after page, by id, until a page
 *  comes back short. A drill filters what this returns, so a suite of more
 *  than one page (a security suite of 1,600 records, say) opens all its
 *  trials, not the first page's. A page that does not move past the last
 *  record read is an error, never a loop. */
export async function getEvidence(id: string, suite: string): Promise<Evidence[]> {
  const rows: RecordRow[] = [];
  for (let offset = 0; ; offset += RECORDS_PAGE) {
    const page = await getJSON<RecordsPage>(
      `/runs/${id}/records?suite=${encodeURIComponent(suite)}&limit=${RECORDS_PAGE}&offset=${offset}`,
    );
    const last = rows.length > 0 ? rows[rows.length - 1].id : undefined;
    if (last !== undefined && page.records.length > 0 && page.records[0].id <= last) {
      throw new Error(`/runs/${id}/records returned records already read at offset ${offset}`);
    }
    rows.push(...page.records);
    if (page.records.length < RECORDS_PAGE) break;
  }
  return rows.map((r) => ({
    ...(JSON.parse(r.payload_json) as Record<string, unknown>),
    _id: r.id,
  }));
}
