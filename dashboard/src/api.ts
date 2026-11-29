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
   *  of scores, a count, or (missing too) a run from before result schema 11. */
  k?: number | null;
  /** The clusters the n units fall in (target questions, canaries), which the
   *  interval resamples. Null or missing when the units are not grouped. */
  n_clusters?: number | null;
  /** The 95% interval, holding `value`, and how it was computed. All three
   *  null (or missing) when the run did not record one: never [0, 0]. */
  ci_low?: number | null;
  ci_high?: number | null;
  method?: IntervalMethod | null;
}

/** rag_crucible.eval.types.SuiteStatus. A skipped suite carries its reasons on
 *  its metrics, not in `error`; a failed one carries its error and no metrics. */
export type SuiteStatus = "succeeded" | "failed" | "skipped";

export interface SuiteSummary {
  suite: string;
  status: SuiteStatus;
  error: string | null;
  metric_count: number;
  record_count: number;
}

export interface StageStat {
  stage: string;
  count: number;
  mean_ms: number;
  p50_ms: number;
  p95_ms: number;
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

/** One decoded evidence record: the payload fields plus its store id. */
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

/** Evidence for one suite, decoded. The store holds tens-to-hundreds of records
 *  per suite, so a single generous page is simpler than paging in the client. */
export async function getEvidence(id: string, suite: string): Promise<Evidence[]> {
  const page = await getJSON<RecordsPage>(
    `/runs/${id}/records?suite=${encodeURIComponent(suite)}&limit=1000`,
  );
  return page.records.map((r) => ({
    ...(JSON.parse(r.payload_json) as Record<string, unknown>),
    _id: r.id,
  }));
}
