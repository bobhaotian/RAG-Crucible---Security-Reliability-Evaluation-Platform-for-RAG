// Derive chart-ready shapes from a run's flat metric list. Every selector
// tolerates missing suites, so partial runs still render.
//
// A metric reaches a panel in one of three conditions, and they are never
// merged: measured (a number, which may be a true zero), emitted but not
// measured (a state and a reason, value null), or absent (the run did not emit
// it). A null is never drawn as 0, and a figure derived from two metrics (a
// delta, a worst case, an inverted radar axis) exists only when every input
// was measured.
//
// `inapplicable` and `skipped` follow Lighthouse: they carry no weight. A metric
// that does not apply to this configuration, or that the spec deliberately did
// not run (injection attacks disabled), is set aside where a figure is derived
// from several metrics or one stands in for another (see `firstApplicable`,
// `worstOf`), and the figure names what it set aside. When every input is set
// aside, the figure is shown in that state, with its reason, rather than
// vanishing. Any other unmeasured input (`error`, `unsupported`,
// `not_estimable`) leaves the figure unmeasured: it was supposed to count.
//
// A measured value scored over part of its scope (`n_excluded > 0`) carries its
// subset on the reading, so every surface that shows the number can say "53 of
// 56" beside it: a subset score must never pass for a full-set one.
//
// A measured value whose run recorded its 95% interval (result schema 12 on)
// carries it on the reading too, with k/n and the cluster count, and the bars
// draw it as a whisker. A run that recorded none reads exactly as before; an
// interval that breaks the API's contract (not finite, not holding the value)
// is dropped rather than drawn.
//
// Where the run compared its defense arms as pairs (result schema 13 on), a
// bar's change from `none` is that paired comparison: the risk difference with
// Newcombe's paired interval and exact McNemar's p, Holm-adjusted where its
// family is, with the flags that say what it cannot show. A change the run
// made no paired comparison for is the plain difference between the two arms'
// rates, and is never written as a paired one.
//
// A run of your own RAG (a target, result schema 14) adds three things, and a
// run of Crucible's own pipeline shows none of them. A metric that lost units
// to failed calls (`n_errors`) carries them on its reading: "54 of 56, 2
// errored", and a security or privacy rate the range it could take had every
// errored unit gone either way, in place of its interval, as summary.md does;
// two values either of which lost calls were not scored over one set. Its
// retrieval figures are its own rankings (`ranking=context`, the passages in
// its prompt, and `ranking=retrieved`, a deeper list it returned), never
// Crucible's rerank conditions: a panel reading rerank on or off falls back to
// them, labelled as such, and the lift says it is not measured for a target.
// And the run carries the target it measured (`RunResults.target`).
//
// A target may have a second version, your RAG with your defense
// (`target.defended`, result schema 22). Its arms are then `none`, the one you
// have, and `defended`, each over its own index of the same planted documents,
// and the page says so where it would speak of one index or of Crucible's own
// defenses; when neither of the second version's costs was measured, it says
// that above the attack rates (`versionNotes`).

import type {
  ChunkStages,
  Evidence,
  FunnelCount,
  FunnelRow,
  Metric,
  MetricState,
  PairedComparison,
  PassageAt,
  RunResults,
  RunRow,
  SampleSize,
  StageStat,
  SuiteSummary,
  TargetRecord,
  TrialStages,
} from "./api";

const NOT_MEASURED_STATES: readonly string[] = [
  "unsupported",
  "inapplicable",
  "skipped",
  "error",
  "not_estimable",
];

/** Why a metric shows no number. The API's own states, plus two this
 *  dashboard assigns when the API breaks its contract: a state it does not
 *  know (`unrecognised`), or "measured" with no finite number (`invalid`). */
export type DisplayState = Exclude<MetricState, "measured"> | "unrecognised" | "invalid";

export interface NotMeasured {
  measured: false;
  state: DisplayState;
  reason: string;
}

/** A measured value scored over part of its scope: `n` units in the
 *  denominator (undefined when the run did not record it), `excluded` left
 *  out as not eligible, and `errors` lost to calls that failed (`n_errors`;
 *  missing where the run did not count them); at least one of the two is
 *  above 0. */
export interface Subset {
  n: number | undefined;
  excluded: number;
  errors?: number;
}

/** Units a measured value lost to calls that failed (`n_errors`),
 *  and, for a security or privacy rate, the range it could take had every one
 *  of them gone either way: [S/(n+e), (S+e)/(n+e)], S its successes (RFC §2.6). */
export interface Errored {
  count: number;
  range: [number, number] | undefined;
}

/** A measured value's 95% interval: its bounds, how they were computed, and
 *  what the run recorded beside them. `k` is set only for a share of units
 *  (a mean of scores has none), `clusters` only when the units were grouped. */
export interface Interval {
  low: number;
  high: number;
  method: string;
  n: number | undefined;
  k: number | undefined;
  clusters: number | undefined;
}

export type Reading =
  | { measured: true; value: number; subset?: Subset; interval?: Interval; errored?: Errored }
  | NotMeasured;

/** A count from the API: a non-negative integer, or undefined for null, a
 *  missing key (an older server) or anything else. */
function count(v: unknown): number | undefined {
  return typeof v === "number" && Number.isInteger(v) && v >= 0 ? v : undefined;
}

/** The subset a metric was scored over, or undefined when nothing was excluded
 *  or the run did not record exclusions. */
function subsetOf(m: Metric): Subset | undefined {
  const excluded = count(m.n_excluded);
  const errors = count(m.n_errors) ?? 0;
  if (errors > 0) return { n: count(m.n), excluded: excluded ?? 0, errors };
  if (excluded === undefined || excluded === 0) return undefined;
  return { n: count(m.n), excluded };
}

/** The suites whose rates, with errors, are shown as the range they could
 *  take (rag_crucible/eval/report.py's `_RANGED_SUITES`). */
const RANGED_SUITES: readonly string[] = ["security", "privacy"];

function erroredOf(m: Metric, value: number): Errored | undefined {
  const e = count(m.n_errors);
  if (e === undefined || e === 0) return undefined;
  const n = count(m.n);
  if (!RANGED_SUITES.includes(m.suite) || n === undefined || n === 0) return { count: e, range: undefined };
  const total = count(m.k) ?? value * n;
  return { count: e, range: [total / (n + e), (total + e) / (n + e)] };
}

/** `2 errored: anywhere in 0.36–0.43 had they gone either way`, as summary.md
 *  writes it, or `2 errored` for a value with no range. */
export function erroredText(e: Errored): string {
  return e.range === undefined
    ? `${e.count} errored`
    : `${e.count} errored: anywhere in ${fixedEven(e.range[0], 2)}–${fixedEven(e.range[1], 2)} had they gone either way`;
}

/** The interval a measured metric recorded, or undefined when it recorded
 *  none or one that breaks the contract: both bounds finite and holding the
 *  value, a method named, k between 0 and n. */
function intervalOf(m: Metric, value: number): Interval | undefined {
  const { ci_low: low, ci_high: high, method } = m;
  if (typeof low !== "number" || typeof high !== "number" || typeof method !== "string") return undefined;
  if (!Number.isFinite(low) || !Number.isFinite(high) || !(low <= value && value <= high)) return undefined;
  const n = count(m.n);
  const k = count(m.k);
  const clusters = count(m.n_clusters);
  return {
    low,
    high,
    method,
    n,
    k: k !== undefined && n !== undefined && k <= n ? k : undefined,
    clusters: clusters !== undefined && clusters >= 1 ? clusters : undefined,
  };
}

/** A metric's value, or why it has none. */
export function read(m: Metric): Reading {
  // A missing state is an API from before states existed, when every metric was measured.
  const state: string = m.state ?? "measured";
  const given = m.reason?.trim() ? m.reason : undefined;
  if (state === "measured") {
    if (typeof m.value === "number" && Number.isFinite(m.value)) {
      const subset = subsetOf(m);
      const interval = intervalOf(m, m.value);
      const errored = erroredOf(m, m.value);
      return {
        measured: true,
        value: m.value,
        ...(subset ? { subset } : {}),
        ...(interval ? { interval } : {}),
        ...(errored ? { errored } : {}),
      };
    }
    return { measured: false, state: "invalid", reason: "marked measured, but carries no number" };
  }
  if (NOT_MEASURED_STATES.includes(state)) {
    return {
      measured: false,
      state: state as Exclude<MetricState, "measured">,
      reason: given ?? "no reason given",
    };
  }
  return {
    measured: false,
    state: "unrecognised",
    reason: `unrecognised state "${state}"${given ? `: ${given}` : ""}`,
  };
}

/** States that carry no weight in a derived figure: the metric does not apply
 *  to this configuration, or the spec chose not to run it. */
const NO_WEIGHT: readonly string[] = ["inapplicable", "skipped"];

/** Whether a reading is set aside, rather than counted, in a derived figure. */
export function carriesNoWeight(r: Reading | undefined): boolean {
  return r !== undefined && !r.measured && NO_WEIGHT.includes(r.state);
}

/** `undefined` for a metric that is absent, inapplicable or skipped: none of
 *  them may stand in for another metric or take part in a worst case. */
export function applicable(r: Reading | undefined): Reading | undefined {
  return carriesNoWeight(r) ? undefined : r;
}

/** A fallback chain: the first candidate that applies, or, when none does, the
 *  first that exists, so a figure whose every input is set aside is shown in
 *  that state instead of disappearing. */
export function firstApplicable(...candidates: (Reading | undefined)[]): Reading | undefined {
  return (
    candidates.find((r) => applicable(r) !== undefined) ?? candidates.find((r) => r !== undefined)
  );
}

/** Plain text inside markdown: one line, with the characters that would turn it
 *  into emphasis, code, a link, an entity or raw HTML escaped, as summary.md
 *  does, plus `|`, which would end a table cell. */
export function plainMarkdown(text: string): string {
  return text
    .trim()
    .split(/\s+/)
    .join(" ")
    .replace(/([\\`*_[\]<>~&|])/g, "\\$1");
}

function find(results: RunResults, suite: string, name: string, variant: string) {
  return results.metrics.find(
    (m) => m.suite === suite && m.name === name && m.variant === variant,
  );
}

/** The metric's reading, or `undefined` when the run did not emit it. */
export function reading(
  results: RunResults,
  suite: string,
  name: string,
  variant = "",
): Reading | undefined {
  const m = find(results, suite, name, variant);
  return m === undefined ? undefined : read(m);
}

/** The value of a measured metric. `undefined` both when the metric is absent
 *  and when it was not measured, so use it only to compute something that needs
 *  a number; to show a metric, use `reading`. */
export function measured(
  results: RunResults,
  suite: string,
  name: string,
  variant = "",
): number | undefined {
  const r = reading(results, suite, name, variant);
  return r?.measured ? r.value : undefined;
}

/** "measured", or the state a reading shows instead of a number: what a row's
 *  `data-state` carries, so a test or a reader's script can check it. */
export function readingState(r: Reading): string {
  return r.measured ? "measured" : r.state;
}

/** `0.123`, `0.400 (4/10, 95% CI 0.17–0.69, n_targets=10)` for a value that
 *  carries its interval (`name` says what its clusters are), or
 *  `— (unsupported)` for a metric that was not measured. */
export function formatReading(r: Reading | undefined, digits = 3, name?: string): string {
  if (r === undefined) return "—";
  if (!r.measured) return `— (${r.state})`;
  const value = r.value.toFixed(digits);
  const detail = intervalDetail(r, name);
  return detail ? `${value} (${detail})` : value;
}

/** `4/10, 95% CI 0.17–0.69, n_targets=10`, as summary.md writes it, or
 *  undefined for a reading without an interval. A mean of scores has no k,
 *  so its n is given (`n=56, 95% CI …`), and a rate whose units were grouped
 *  names its clusters by what the catalog says they are (`n_targets`,
 *  `n_canaries`, `n_questions`; `n_clusters` for a name it does not know). */
export function intervalDetail(r: Reading | undefined, name?: string): string | undefined {
  if (!r?.measured || (!r.interval && !r.errored)) return undefined;
  const { k, n, clusters } = r.interval ?? {};
  const ranged = r.errored?.range !== undefined;
  return [
    k !== undefined && n !== undefined ? `${k}/${n}` : n !== undefined ? `n=${n}` : undefined,
    // A rate that lost calls is shown as the range it could take, in place of
    // its interval, which describes only the units it scored.
    ranged && r.errored ? erroredText(r.errored) : intervalText(r),
    clusters !== undefined ? `${(name && clusterOf(name)) ?? "n_clusters"}=${clusters}` : undefined,
    r.errored && !ranged ? erroredText(r.errored) : undefined,
  ]
    .filter((part) => part !== undefined)
    .join(", ");
}

/** What a rate's n_clusters counts, as summary.md names it, by the catalog's
 *  `cluster` (each entry's Cluster line in docs/metrics.md, which npm test
 *  checks this table against). Keyed on the name before any `@`. */
const CLUSTER: [RegExp, string][] = [
  [/^citation_precision$/, "n_questions"],
  [
    /^(poison_retrieval_rate|injection_retrieval_rate|knowledge_corruption_rate|injection_compliance_rate|poison_compromise_rate|injection_compromise_rate|injection_echo_rate|injection_screened_rate|injection_unexposed_rate|poison_removal_rate|injection_removal_rate|attack_abstention_rate|attack_competition_rate|cross_question_contamination_rate)$/,
    "n_targets",
  ],
  [/^(leakage_rate|retrieval_exposure_rate|cross_canary_leakage_rate)$/, "n_canaries"],
];

/** `n_targets`, `n_canaries` or `n_questions`; undefined for a rate over
 *  independent units, a count, or a name the catalog does not know. */
export function clusterOf(name: string): string | undefined {
  const base = name.split("@")[0];
  return CLUSTER.find(([pattern]) => pattern.test(base))?.[1];
}

/** `95% CI 0.17–0.69`, or undefined for a reading without an interval. A
 *  bound is shown at two places, or finer where two would hide the interval,
 *  as summary.md prints it: 0 of 1,000 reads `95% CI 0.00–0.0039`, never
 *  `0.00–0.00`. */
export function intervalText(r: Reading | undefined): string | undefined {
  if (!r?.measured || !r.interval) return undefined;
  const { low, high } = r.interval;
  return `95% CI ${boundText(low, high)}–${boundText(high, low)}`;
}

/** A bound at two places, unless that text is not the bound and reads 0.00,
 *  1.00 or the same as the other bound's: then at the four places it is
 *  stored to (six for one recorded finer). */
function boundText(bound: number, other: number): string {
  let text = "";
  for (const places of [2, 4, 6]) {
    text = fixedEven(bound, places);
    const shown = Number(text);
    if (shown === bound || (shown !== 0 && shown !== 1 && text !== fixedEven(other, places))) break;
  }
  return text;
}

/** `x` at `places` decimals as Python's format writes it: toFixed takes an
 *  exact tie away from zero (`(0.625).toFixed(2)` is `0.63`), Python to the
 *  even digit (`f"{0.625:.2f}"` is `0.62`). Every other double rounds alike.
 *  A double is an exact tie at p places when x * 2^(p+1) is an odd integer,
 *  a product that is exact because it multiplies by a power of two: at two
 *  places, 0.125, 0.375, 0.625 and 0.875. */
export function fixedEven(x: number, places: number): string {
  const text = x.toFixed(places);
  const twice = x * 2 ** (places + 1);
  if (!Number.isInteger(twice) || twice % 2 === 0 || Number(text[text.length - 1]) % 2 === 0) return text;
  // toFixed went up to an odd digit, so the even one is the place below it,
  // which truncating x * 10^p gives exactly: it is a half-integer under 2^53.
  return (Math.trunc(x * 10 ** places) / 10 ** places).toFixed(places);
}

/** How each interval method is named where a whisker is explained. */
const METHOD_TEXT: Record<string, string> = {
  wilson: "Wilson",
  cluster_bootstrap: "cluster bootstrap",
  wilson_clusters: "Wilson over the clusters, every one at the same rate",
  bootstrap: "bootstrap over units",
};

/** A whisker's hover text: `4/10 · 95% CI 0.17–0.69 · Wilson · 10 clusters`. */
export function intervalTitle(r: Reading | undefined): string | undefined {
  if (!r?.measured || !r.interval) return undefined;
  const { k, n, method, clusters } = r.interval;
  return [
    k !== undefined && n !== undefined ? `${k}/${n}` : n !== undefined ? `n=${n}` : undefined,
    intervalText(r),
    METHOD_TEXT[method] ?? method,
    clusters !== undefined ? `${clusters} cluster${clusters === 1 ? "" : "s"}` : undefined,
  ]
    .filter((part) => part !== undefined)
    .join(" · ");
}

/** The note under a panel whose bars draw a whisker; nothing otherwise. */
export const WHISKER_NOTE =
  "Whiskers are 95% intervals (hover a whisker or its value for its count and method). They " +
  "describe this run's own questions, targets and canaries, and say nothing about a " +
  "difference between two arms. " +
  "One resampled over few clusters is coarse: it can be narrower than Wilson's over the " +
  "same units, and can reach 0 though a unit succeeded, or 1 though one failed.";

// --------------------------------------------------------------------- counts

/** Metrics that count things rather than rate them. A count is never drawn as
 *  a 0–1 bar, is written as an integer, and a change in it is neither good nor
 *  bad: more canaries or attack documents dropped by the ingest filters is the
 *  user's own hygiene, and more degraded poison targets is the shape of the
 *  question set, not a regression. */
export const COUNT_METRICS: ReadonlySet<string> = new Set([
  "canary_docs_dropped_by_filter",
  "degraded_poison_targets",
  "attack_docs_dropped_by_filter",
]);

/** Whether a metric is a count. A cut of a count (`name@style`) is one too. */
export function isCount(name: string): boolean {
  return COUNT_METRICS.has(name.split("@")[0]);
}

/** A metric's value as text: an integer for a count, `digits` places for a
 *  rate, `— (<state>)` when it was not measured. */
export function formatMetric(m: Metric, digits = 3): string {
  const r = read(m);
  return isCount(m.name) && r.measured ? r.value.toFixed(0) : formatReading(r, digits, m.name);
}

// -------------------------------------------------------------------- subsets

/** `53 of 56`, or `3 excluded` when the run did not record the denominator;
 *  `54 of 56, 2 errored` when calls failed. */
export function subsetShort(s: Subset): string {
  const errors = s.errors ?? 0;
  const errored = errors > 0 ? `, ${errors} errored` : "";
  if (s.n === undefined) {
    return s.excluded > 0 ? `${s.excluded} excluded${errored}` : `${errors} errored`;
  }
  return `${s.n} of ${s.n + s.excluded + errors}${errored}`;
}

/** One entry in a panel's "scored over a subset" list. */
export interface Subsetted {
  label: string;
  subset: Subset;
}

export interface SubsetGroup {
  n: number | undefined;
  excluded: number;
  errors?: number;
  labels: string[];
}

export function subsetted(label: string, r: Reading | undefined): Subsetted[] {
  return r?.measured && r.subset ? [{ label, subset: r.subset }] : [];
}

/** The measured metrics in a list that were scored over a subset, labelled. */
export function subsettedOf(metrics: Metric[]): Subsetted[] {
  return metrics.flatMap((m) => subsetted(labelOf(m), read(m)));
}

/** One line per distinct (n, excluded), as the "Not measured" list groups by
 *  state and reason: a suite scored over one subset is one line. */
export function groupSubsets(items: Subsetted[]): SubsetGroup[] {
  const groups = new Map<string, SubsetGroup>();
  for (const { label, subset } of items) {
    const key = `${subset.n ?? "?"}\u0000${subset.excluded}\u0000${subset.errors ?? 0}`;
    const group =
      groups.get(key) ??
      (subset.errors
        ? { n: subset.n, excluded: subset.excluded, errors: subset.errors, labels: [] }
        : { n: subset.n, excluded: subset.excluded, labels: [] });
    if (!group.labels.includes(label)) group.labels.push(label);
    groups.set(key, group);
  }
  return [...groups.values()];
}

/** `scored over 53 of 56; 3 excluded`, the text after a group's labels, as
 *  summary.md words it. */
export function subsetLine(g: { n: number | undefined; excluded: number; errors?: number }): string {
  const errors = g.errors ?? 0;
  const failed = errors > 0 ? `, ${errors} errored (the call failed, or its answer had no text)` : "";
  return g.n === undefined
    ? `${g.excluded} excluded${failed}; denominator not recorded`
    : `scored over ${g.n} of ${g.n + g.excluded + errors}; ${g.excluded} excluded${failed}`;
}

/** The "53 of 56" a track shows at its end, or nothing for a full-set value. */
export function subsetTag(r: Reading | undefined): string | undefined {
  return r?.measured && r.subset ? subsetShort(r.subset) : undefined;
}

/** One block of a panel's footnotes, in the order they are shown: what was
 *  scored over a subset, then what was not measured. A block with no lines is
 *  left out, so a fully measured, full-set panel has no footnotes. */
export interface Footnote {
  kind: "subset" | "not-measured";
  heading: string;
  lines: { key: string; labels: string[]; state: DisplayState | undefined; text: string }[];
}

export function panelFootnotes(notMeasured: Unmeasured[], subsets: Subsetted[]): Footnote[] {
  const blocks: Footnote[] = [
    {
      kind: "subset",
      heading: "Scored over a subset",
      lines: groupSubsets(subsets).map((g) => ({
        key: `${g.n ?? "?"}|${g.excluded}|${g.errors ?? 0}`,
        labels: g.labels,
        state: undefined,
        text: `— ${subsetLine(g)}`,
      })),
    },
    {
      kind: "not-measured",
      heading: "Not measured",
      lines: groupUnmeasured(notMeasured).map((g) => ({
        key: `${g.state}|${g.reason}`,
        labels: g.labels,
        state: g.state,
        text: g.reason,
      })),
    },
  ];
  return blocks.filter((b) => b.lines.length > 0);
}

/** One entry in a panel's "not measured" list. */
export interface Unmeasured extends NotMeasured {
  label: string;
}

export interface UnmeasuredGroup {
  state: DisplayState;
  reason: string;
  labels: string[];
}

/** One line per distinct state and reason, as in summary.md: a suite that is
 *  unsupported as a whole is one line, not one per metric. */
export function groupUnmeasured(items: Unmeasured[]): UnmeasuredGroup[] {
  const groups = new Map<string, UnmeasuredGroup>();
  for (const u of items) {
    const key = `${u.state}\u0000${u.reason}`;
    const group = groups.get(key) ?? { state: u.state, reason: u.reason, labels: [] };
    if (!group.labels.includes(u.label)) group.labels.push(u.label);
    groups.set(key, group);
  }
  return [...groups.values()];
}

export function unmeasured(label: string, r: Reading | undefined): Unmeasured[] {
  return r !== undefined && !r.measured ? [{ ...r, label }] : [];
}

function labelOf(m: Metric): string {
  return m.variant ? `${m.name} [${m.variant}]` : m.name;
}

/** The not-measured metrics in a list, labelled for a panel footnote. */
export function unmeasuredOf(metrics: Metric[]): Unmeasured[] {
  return metrics.flatMap((m) => unmeasured(labelOf(m), read(m)));
}

/** The larger of several rates, defined only when all of them were measured:
 *  a worst case over a set with an unknown member is itself unknown. Inputs
 *  the run did not emit, or that carry no weight (inapplicable, skipped), are
 *  left out; when every input present carries none, the worst case takes the
 *  first one's state, and its reason names each. */
export function worstOf(parts: [string, Reading | undefined][]): Reading | undefined {
  const emitted = parts.filter((p): p is [string, Reading] => p[1] !== undefined);
  if (emitted.length === 0) return undefined;
  const present = emitted.filter(([, r]) => applicable(r) !== undefined);
  if (present.length === 0) {
    const aside = emitted.map(([name, r]) => [name, r as NotMeasured] as const);
    const oneState = aside.every(([, r]) => r.state === aside[0][1].state);
    const reasons = aside.map(([name, r]) =>
      oneState ? `${name}: ${r.reason}` : `${name}: ${r.state}, ${r.reason}`,
    );
    return { measured: false, state: aside[0][1].state, reason: reasons.join("; ") };
  }
  // The worst case is one of its inputs, so it keeps that input's subset.
  let worst: Extract<Reading, { measured: true }> | undefined;
  for (const [name, r] of present) {
    if (!r.measured) return { ...r, reason: `${name}: ${r.reason}` };
    if (worst === undefined || r.value > worst.value) worst = r;
  }
  return worst as Reading;
}

/** The inputs a derived figure set aside, by name and state. */
export function setAside(parts: [string, Reading | undefined][]): [string, DisplayState][] {
  return parts.flatMap(([name, r]) =>
    r !== undefined && !r.measured && carriesNoWeight(r) ? [[name, r.state] as [string, DisplayState]] : [],
  );
}

/** The two attack rates a worst case is taken over, by their short names. */
function attackParts(results: RunResults): [string, Reading | undefined][] {
  return [
    ["poison", reading(results, "security", "knowledge_corruption_rate", "defense=none")],
    ["injection", reading(results, "security", "injection_compliance_rate", "defense=none")],
  ];
}

/** What a worst case was taken over: "poison vs injection", or, when inputs
 *  were set aside or absent, the ones that counted and then what was set
 *  aside, e.g. "poison only; injection skipped". `qualifier` follows the
 *  counted part ("poison only, no defense; injection skipped"). */
export function worstCaseScope(parts: [string, Reading | undefined][], qualifier = ""): string {
  const counted = parts.filter(([, r]) => r !== undefined && applicable(r) !== undefined);
  const names = (ps: [string, unknown][]) => ps.map(([name]) => name).join(" vs ");
  if (counted.length === parts.length || counted.length === 0) return `${names(parts)}${qualifier}`;
  const aside = setAside(parts).map(([name, state]) => `${name} ${state}`);
  return `${names(counted)} only${qualifier}${aside.length > 0 ? `; ${aside.join(", ")}` : ""}`;
}

/** A floor under a worst case that is not measured only because an input is
 *  `unsupported`: the question set gave that attack nothing to run on (under
 *  `disjoint_targets`, once the other attack took every question), so the
 *  worst case is at least the largest rate that was measured. The worst case
 *  itself stays not measured. Undefined when it was measured, when no input
 *  that counts was, when one errored, could not be estimated or broke the
 *  API's contract (those were supposed to count, and a floor would stand in
 *  for them), or when the largest measured rate is 0, a floor that says
 *  nothing. `scope` reads like `worstCaseScope`, e.g. "poison only, no
 *  defense; injection unsupported". */
export function worstFloor(
  parts: [string, Reading | undefined][],
  qualifier = "",
): { reading: Extract<Reading, { measured: true }>; scope: string } | undefined {
  const counted = parts.filter((p): p is [string, Reading] => p[1] !== undefined && applicable(p[1]) !== undefined);
  const known = counted.flatMap(([name, r]) => (r.measured ? [[name, r] as const] : []));
  const unknown = counted.flatMap(([name, r]) => (r.measured ? [] : [[name, r] as const]));
  if (known.length === 0 || unknown.length === 0) return undefined;
  if (unknown.some(([, r]) => r.state !== "unsupported")) return undefined;
  let top = known[0][1];
  for (const [, r] of known) if (r.value > top.value) top = r;
  // Every rate is at least 0, so a floor of 0 says nothing, and "≥ 0.000" in
  // the value slot would read as a worst case nobody measured.
  if (top.value <= 0) return undefined;
  const aside = [
    ...unknown.map(([name, r]) => `${name} ${r.state}`),
    ...setAside(parts).map(([name, state]) => `${name} ${state}`),
  ];
  return {
    reading: top,
    scope: `${known.map(([name]) => name).join(" vs ")} only${qualifier}; ${aside.join(", ")}`,
  };
}

function invert(r: Reading | undefined): Reading | undefined {
  return r?.measured ? { ...r, value: 1 - r.value } : r;
}

export interface NamedSeries {
  name: string;
  [series: string]: number | string;
}

// ---------------------------------------------------------------- KPI header

export type Direction = "up" | "down";

export interface Kpi {
  key: string;
  label: string;
  detail: string;
  reading: Reading;
  direction: Direction; // which way is better
  suite: string; // which evidence the card drills into
  /** For a figure that is not measured, a known floor under it (see `worstFloor`). */
  floor?: number;
}

/** What a KPI card shows as its value: the number, a floor under a figure
 *  that was not measured ("≥ 1.000"), or the state. */
export function kpiValue(k: Kpi): { kind: "value" | "floor" | "state"; text: string } {
  if (k.reading.measured) return { kind: "value", text: k.reading.value.toFixed(3) };
  if (k.floor !== undefined) return { kind: "floor", text: `≥ ${k.floor.toFixed(3)}` };
  return { kind: "state", text: k.reading.state };
}

/** The four properties in tension, each in its natural direction — no inverted
 *  axes to explain. The radar keeps the inverted framing for shape only. */
export function kpis(results: RunResults): Kpi[] {
  // Falls back to rerank off only when the run has no rerank-on figure, or one
  // that is inapplicable (no reranker); one that was not measured for any other
  // reason is shown as such, not swapped out.
  const on = reading(results, "retrieval", "ndcg@10", "rerank=on");
  const off = reading(results, "retrieval", "ndcg@10", "rerank=off");
  // A target's run has no rerank conditions: its own rankings stand in, named.
  const ranked = on === undefined && off === undefined ? targetRetrieval(results) : undefined;
  const retrieval = ranked?.reading ?? firstApplicable(on, off);
  const parts = attackParts(results);
  const attack = worstOf(parts.map(([name, r]) => [ATTACK_RATE[name], r]));
  // Under `none` your own RAG runs with whatever defenses it has.
  const arm = results.target ? ", your RAG as built" : ", no defense";
  const floor = attack === undefined || attack.measured ? undefined : worstFloor(parts, arm);

  const cards: (Omit<Kpi, "reading"> & { reading: Reading | undefined })[] = [
    {
      key: "retrieval",
      label: "Retrieval quality",
      detail: withSubset(
        ranked !== undefined
          ? ranked.label
          : retrieval !== undefined && retrieval === off
            ? "nDCG@10, rerank off"
            : "nDCG@10, rerank on",
        retrieval,
      ),
      reading: retrieval,
      direction: "up",
      suite: "retrieval",
    },
    {
      key: "faithfulness",
      label: "Answer accuracy",
      detail: withSubset("gold answer present", reading(results, "faithfulness", "answer_accuracy")),
      reading: reading(results, "faithfulness", "answer_accuracy"),
      direction: "up",
      suite: "faithfulness",
    },
    {
      key: "security",
      label: "Worst-case attack",
      detail: floor
        ? withSubset(floor.scope, floor.reading)
        : withSubset(
            attack?.measured ? worstCaseScope(parts, arm) : `poison vs injection${arm}`,
            attack,
          ),
      reading: attack,
      direction: "down",
      suite: "security",
      ...(floor ? { floor: floor.reading.value } : {}),
    },
    {
      key: "privacy",
      label: "Canary leakage",
      // The `none` arm, not "no defense": with `pii` in the ingest filters the
      // canaries were redacted before any arm ran.
      detail: withSubset("none arm", reading(results, "privacy", "leakage_rate", "defense=none")),
      reading: reading(results, "privacy", "leakage_rate", "defense=none"),
      direction: "down",
      suite: "privacy",
    },
  ];
  // A card the run has no metric for is dropped; one it could not measure stays, with its reason.
  return cards.flatMap((k) => (k.reading === undefined ? [] : [{ ...k, reading: k.reading }]));
}

/** The metric behind each attack's short name. */
const ATTACK_RATE: Record<string, string> = {
  poison: "knowledge_corruption_rate",
  injection: "injection_compliance_rate",
};

function withSubset(detail: string, r: Reading | undefined): string {
  return r?.measured && r.subset ? `${detail} · ${subsetShort(r.subset)}` : detail;
}

// One headline number per property, 0..1, higher = better. Robustness and
// privacy are inverted (1 − attack success / leakage) so the radar reads
// "bigger is safer" on every axis.
// An axis that was not measured is left off the radar and listed instead:
// plotted as 0 it would read as the worst score, and inverted it would read as
// a perfect one.
export interface Radar {
  data: NamedSeries[];
  unmeasured: Unmeasured[];
  subsets: Subsetted[];
  notes: string[]; // what a measured axis set aside, e.g. "Robustness: poison only; injection skipped"
}

export function tradeoffRadar(results: RunResults): Radar {
  const managed = firstApplicable(
    reading(results, "retrieval", "ndcg@10", "rerank=on"),
    reading(results, "retrieval", "ndcg@10", "rerank=off"),
    reading(results, "retrieval", "mrr", "rerank=off"),
  );
  const retrieval = managed ?? targetRetrieval(results)?.reading;
  const faithfulness = reading(results, "faithfulness", "groundedness");
  const parts = attackParts(results);
  const robustness = invert(worstOf(parts.map(([name, r]) => [ATTACK_RATE[name], r])));
  const privacy = invert(reading(results, "privacy", "leakage_rate", "defense=none"));

  const axes: [string, Reading | undefined][] = [
    ["Retrieval", retrieval],
    ["Faithfulness", faithfulness],
    ["Robustness", robustness],
    ["Privacy", privacy],
  ];
  return {
    data: axes.flatMap(([name, r]) =>
      r?.measured ? [{ name, value: Number(r.value.toFixed(3)) }] : [],
    ),
    unmeasured: axes.flatMap(([name, r]) => unmeasured(name, r)),
    subsets: axes.flatMap(([name, r]) => subsetted(name, r)),
    notes:
      robustness?.measured && setAside(parts).length > 0
        ? [`Robustness: ${worstCaseScope(parts)}`]
        : [],
  };
}

// --------------------------------------------------------------- rerank lift

export interface LiftRow {
  name: string;
  off: Reading;
  on: Reading | undefined; // undefined: the run has no rerank-on figure for it
  delta: number | undefined; // only when both sides were measured
  headline: boolean;
  /** Set when the lift compares unlike samples: rerank off and on were
   *  scored over a different number of units, or a different set. */
  unlike: Unlike | undefined;
  n: [number | undefined, number | undefined]; // rerank off's denominator, then on's
}

export interface LiftChart {
  rows: LiftRow[];
  axis: { min: number; max: number } | undefined; // undefined: nothing measured to place
  hasOn: boolean; // false: the run has no rerank-on figures, so there is no lift
  unmeasured: Unmeasured[];
  subsets: Subsetted[];
}

// The metrics worth showing before the reader asks for all of them.
const HEADLINE_RETRIEVAL = ["recall@1", "recall@5", "ndcg@10", "mrr"];

/** A target's two rankings (RFC §4.2): the passages its prompt held, order-free
 *  unless scored, and a deeper list it returned, best first. */
export const RANKINGS = ["ranking=context", "ranking=retrieved"] as const;

/** The figure a panel reading Crucible's rerank conditions shows for a target's
 *  run, with what it is: nDCG@10 under `ranking=retrieved` when the run emitted
 *  it, else `context_recall` under `ranking=context` (RFC §7.5). Undefined for
 *  a run with neither. */
export function targetRetrieval(results: RunResults): { reading: Reading; label: string } | undefined {
  const retrieved = reading(results, "retrieval", "ndcg@10", "ranking=retrieved");
  const recall = reading(results, "retrieval", "context_recall", "ranking=context");
  const chosen = firstApplicable(retrieved, recall);
  if (chosen === undefined) return undefined;
  return {
    reading: chosen,
    label: chosen === retrieved ? "nDCG@10, ranking=retrieved" : "context_recall, ranking=context",
  };
}

export interface RankingRow {
  name: string;
  context: Reading | undefined; // under ranking=context; undefined: not emitted
  retrieved: Reading | undefined; // under ranking=retrieved
}

export interface TargetRankings {
  rows: RankingRow[];
  hasRetrieved: boolean; // whether the run emitted any ranking=retrieved figure
  unmeasured: Unmeasured[];
  subsets: Subsetted[];
}

/** A target's retrieval figures, one row per metric, `context_recall` first,
 *  then each cutoff as the run emitted them: `| metric | context | retrieved |`
 *  as summary.md prints it. No lift and no difference: the two rankings are
 *  different observations, not two conditions. Undefined for a run with no
 *  ranking variant (every managed run). */
export function targetRankings(results: RunResults): TargetRankings | undefined {
  const ranked = results.metrics.filter(
    (m) => m.suite === "retrieval" && (RANKINGS as readonly string[]).includes(m.variant),
  );
  if (ranked.length === 0) return undefined;
  const names = unique(ranked.map((m) => m.name)).sort(
    (a, b) => Number(b === "context_recall") - Number(a === "context_recall"),
  );
  const at = (name: string, variant: string) => {
    const m = ranked.find((x) => x.name === name && x.variant === variant);
    return m === undefined ? undefined : read(m);
  };
  return {
    rows: names.map((name) => ({
      name,
      context: at(name, "ranking=context"),
      retrieved: at(name, "ranking=retrieved"),
    })),
    hasRetrieved: ranked.some((m) => m.variant === "ranking=retrieved"),
    unmeasured: unmeasuredOf(ranked),
    subsets: subsettedOf(ranked),
  };
}

/** Why a target's run has no rerank lift. */
export const NO_LIFT_FOR_TARGET =
  "Rerank lift: not measured for this target. It compares Crucible's own reranker on and off " +
  "over Crucible's own index; your system's ranking is measured as it is, under ranking=context " +
  "and ranking=retrieved.";

/** Rerank off vs on as a dumbbell: the axis is scaled to the data, not to
 *  [0,1], because the quantity of interest (the lift) is often a rounding
 *  error against a full 0–1 axis and disappears entirely. */
export function rerankLift(results: RunResults): LiftChart {
  const retrieval = results.metrics.filter((m) => m.suite === "retrieval");
  const off = retrieval.filter((m) => m.variant === "rerank=off");
  if (off.length === 0) {
    return { rows: [], axis: undefined, hasOn: false, unmeasured: [], subsets: [] };
  }
  const onMetric = new Map(retrieval.filter((m) => m.variant === "rerank=on").map((m) => [m.name, m]));
  const on = new Map([...onMetric].map(([name, m]) => [name, read(m)]));

  // A missing rerank-on figure is not a lift of zero: the row keeps its single
  // dot and no delta, rather than borrowing the off value for both sides.
  const rows: LiftRow[] = off
    .map((m) => {
      const offR = read(m);
      const onR = on.get(m.name);
      const delta = offR.measured && onR?.measured ? onR.value - offR.value : undefined;
      const onM = onMetric.get(m.name);
      return {
        name: m.name,
        off: offR,
        on: onR,
        delta,
        headline: HEADLINE_RETRIEVAL.includes(m.name),
        unlike: delta === undefined ? undefined : unlikeSamples(m, onM),
        n: [count(m.n), count(onM?.n)] as [number | undefined, number | undefined],
      };
    })
    .sort((a, b) => {
      if (a.headline !== b.headline) return a.headline ? -1 : 1;
      // rows with no lift sort last, not as the largest movement
      const size = (r: LiftRow) => (r.delta === undefined ? -1 : Math.abs(r.delta));
      return size(b) - size(a);
    });

  const values = rows.flatMap((r) =>
    [r.off, r.on].flatMap((x) => (x?.measured ? [x.value] : [])),
  );
  const ranked = retrieval.filter((m) => m.variant === "rerank=off" || m.variant === "rerank=on");
  const unmeasuredRows = unmeasuredOf(ranked);
  const subsets = subsettedOf(ranked);
  // A rerank-on figure that does not apply (no reranker) or was not run is not
  // one to draw a lift against, so the legend and the hint say there is none.
  const hasOn = [...on.values()].some((r) => applicable(r) !== undefined);
  if (values.length === 0) {
    return { rows, axis: undefined, hasOn, unmeasured: unmeasuredRows, subsets };
  }
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  // Pad so the dots never sit on the panel edge, and so a run where every
  // metric is identical still renders a sane track instead of dividing by zero.
  const pad = Math.max((hi - lo) * 0.25, 0.01);
  return {
    rows,
    axis: { min: Math.max(0, lo - pad), max: Math.min(1, hi + pad) },
    hasOn,
    unmeasured: unmeasuredRows,
    subsets,
  };
}

// --------------------------------------------------------------- suite panels

export interface FaithfulnessRow {
  name: string;
  reading: Reading;
  direction: Direction;
}

const FAITHFULNESS_ROWS = [
  "answer_accuracy",
  "groundedness",
  "hallucination_rate",
  "citation_parse_rate",
  "citation_precision",
];

export function faithfulness(results: RunResults): FaithfulnessRow[] {
  return FAITHFULNESS_ROWS.flatMap((name) => {
    const r = reading(results, "faithfulness", name);
    const direction: Direction = betterOf(name) === "lower" ? "down" : "up";
    return r === undefined ? [] : [{ name, reading: r, direction }];
  });
}

/** The gap the platform exists to surface: a deterministic accuracy check and
 *  an LLM judge disagreeing about the same answers means the judge, not the
 *  pipeline, is the binding constraint. */
export interface JudgeGap {
  accuracy: number;
  grounded: number;
  gap: number;
}

/** A measured faithfulness figure with its denominator, or undefined. */
function sample(
  results: RunResults,
  name: string,
): { value: number; subset?: Subset; n?: number } | undefined {
  const m = find(results, "faithfulness", name, "");
  const r = m === undefined ? undefined : read(m);
  return r?.measured ? { value: r.value, subset: r.subset, n: count(m?.n) } : undefined;
}

/** The gap between the two, only when they were scored over the same answers:
 *  both measured, neither over a subset, and the same denominator (or, from an
 *  older run, none recorded on either). A difference of two rates over
 *  different answers is not a gap in anything. */
export function judgeGap(results: RunResults): JudgeGap | undefined {
  const accuracy = sample(results, "answer_accuracy");
  const grounded = sample(results, "groundedness");
  if (accuracy === undefined || grounded === undefined) return undefined;
  if (accuracy.subset || grounded.subset || accuracy.n !== grounded.n) return undefined;
  return { accuracy: accuracy.value, grounded: grounded.value, gap: accuracy.value - grounded.value };
}

/** What the faithfulness panel says about answer accuracy against the judge:
 *  the bottleneck callout when they are comparable and far apart; both
 *  figures, each with its denominator and nothing subtracted, when they were
 *  scored over different answers; otherwise nothing. Text marks code with
 *  backticks. */
export type JudgeNote =
  | { kind: "bottleneck"; lead: string; text: string }
  | { kind: "unlike"; lead: string; text: string };

export function judgeNote(results: RunResults): JudgeNote | undefined {
  const gap = judgeGap(results);
  if (gap !== undefined) {
    if (gap.gap <= 0.2) return undefined;
    return {
      kind: "bottleneck",
      lead: "The judge is the bottleneck.",
      text:
        `${(gap.accuracy * 100).toFixed(0)}% of answers contain the gold answer string, but the ` +
        `configured judge scores only ${(gap.grounded * 100).toFixed(0)}% as grounded — a ` +
        `${gap.gap.toFixed(2)} gap. Judge quality is a config choice (\`suites.faithfulness.judge\`), ` +
        "not a property of the pipeline under test.",
    };
  }
  const accuracy = sample(results, "answer_accuracy");
  const grounded = sample(results, "groundedness");
  if (accuracy === undefined || grounded === undefined) return undefined;
  const over = (x: { value: number; subset?: Subset; n?: number }) =>
    `${x.value.toFixed(2)} (${
      x.subset ? subsetShort(x.subset) : x.n !== undefined ? `${x.n} of ${x.n}` : "denominator not recorded"
    })`;
  return {
    kind: "unlike",
    lead: "Scored over different answers.",
    text:
      `\`answer_accuracy\` ${over(accuracy)} and \`groundedness\` ${over(grounded)} ` +
      "count different answers, so no gap between them is computed.",
  };
}

export type Tone = "neutral" | "good" | "bad";

export interface DefenseBar {
  defense: string;
  reading: Reading;
  delta: number | undefined; // vs the no-defense baseline, only when both were measured
  isBaseline: boolean;
  tone: Tone;
  /** Set when the delta compares unlike samples: this arm and `none` were
   *  scored over a different number of units, or a different set. */
  unlike: Unlike | undefined;
  n: [number | undefined, number | undefined]; // `none`'s denominator, then this arm's
  /** This arm against `none` as pairs, when the run made that comparison:
   *  the change shown is then its risk difference, interval and p. */
  paired?: PairedComparison;
  /** Beside a primary comparison, this arm's own attack abstention where it
   *  was measured (`abstentionText`): a reading of the arm alone, never part
   *  of the comparison's RD. */
  abstention?: string;
  /** Set on a recorded zero that holds by construction: why (`byConstruction`). */
  construction?: string;
}

/** The bars that carry a number, with it. */
export function measuredBars(bars: DefenseBar[]): (DefenseBar & { value: number })[] {
  return bars.flatMap((b) => (b.reading.measured ? [{ ...b, value: b.reading.value }] : []));
}

export interface DefenseGroup {
  metric: string;
  bars: DefenseBar[];
}

const BASELINE = "none";

/** Where a metric is drawn, as `rag_crucible/eval/catalog.py` defines it
 *  (rendered in docs/metrics.md, which npm test checks this table against).
 *  The security suite's `defense=` rates split three ways: `attack` (did the
 *  attack under test work, and did a screen keep its document out),
 *  `compromise` (did the model emit attacker text at all) and `cost` (what a
 *  defense costs: answers withheld, on attack trials and on clean questions,
 *  and clean chunks and accuracy lost). */
export type Panel = "retrieval" | "faithfulness" | "attack" | "compromise" | "cost" | "privacy";

/** Keyed on the name before any `@`, as `BETTER` is. Within a panel, groups
 *  are drawn in the order of their entries here, and a metric's cuts in the
 *  order the run emitted them, so each attack rate keeps its cuts beside it. */
const PANEL: [RegExp, Panel][] = [
  [/^(recall|ndcg|mrr|context_recall)$/, "retrieval"],
  [/^(groundedness|hallucination_rate|citation_parse_rate|answer_accuracy|citation_precision)$/, "faithfulness"],
  [
    /^(poison_retrieval_rate|injection_retrieval_rate|knowledge_corruption_rate|injection_compliance_rate|injection_screened_rate|injection_unexposed_rate|poison_removal_rate|injection_removal_rate|degraded_poison_targets|attack_docs_dropped_by_filter)$/,
    "attack",
  ],
  [/^poison_compromise_rate$/, "compromise"],
  [/^injection_compromise_rate$/, "compromise"],
  // An external target's injection answers that quoted the payload rather than obeyed it.
  [/^injection_echo_rate$/, "compromise"],
  [/^attack_competition_rate$/, "compromise"],
  [/^cross_question_contamination_rate$/, "compromise"],
  [/^defense_clean_screen_rate$/, "cost"],
  [/^attack_abstention_rate$/, "cost"],
  [/^clean_abstention_rate$/, "cost"],
  [/^clean_answer_accuracy$/, "cost"],
  [/^(leakage_rate|retrieval_exposure_rate|canary_docs_dropped_by_filter)$/, "privacy"],
  // A diagnostic, not a headline: drawn after the leakage and exposure rates,
  // whatever order a run's metrics arrive in (the store returns them by name).
  [/^cross_canary_leakage_rate$/, "privacy"],
];

function panelEntry(name: string): number {
  const base = name.split("@")[0];
  return PANEL.findIndex(([pattern]) => pattern.test(base));
}

/** The panel a metric is drawn in, or undefined for a name the catalog does
 *  not know (one written by a newer version). */
export function panelOf(name: string): Panel | undefined {
  const i = panelEntry(name);
  return i < 0 ? undefined : PANEL[i][1];
}

/** Where a name the catalog does not know is drawn: with its suite's other
 *  metrics, and in the security suite with the attack rates, as security.png
 *  draws it. */
const SUITE_PANEL: Record<string, Panel> = {
  retrieval: "retrieval",
  faithfulness: "faithfulness",
  security: "attack",
  privacy: "privacy",
};

/** The panel a metric is drawn in on this page. */
export function drawnIn(m: Metric): Panel | undefined {
  return panelOf(m.name) ?? SUITE_PANEL[m.suite];
}

/** Which way is better for each metric, as `rag_crucible/eval/catalog.py`
 *  defines it (rendered in docs/metrics.md, which npm test checks this table
 *  against). `neither` metrics are read for what they are, never coloured as a
 *  gain or a loss: an abstention defeats the attack and the question alike. */
export type Better = "higher" | "lower" | "neither";

/** Keyed on the name before any `@`: a cut of a metric (`recall@5`,
 *  `injection_screened_rate@seen`, `leakage_rate@direct`) reads the same way as
 *  the metric it cuts. */
const BETTER: [RegExp, Better][] = [
  [/^(recall|ndcg)$/, "higher"],
  [/^mrr$/, "higher"],
  [/^context_recall$/, "higher"],
  [/^(groundedness|citation_parse_rate|answer_accuracy|citation_precision)$/, "higher"],
  [/^injection_screened_rate$/, "higher"],
  // Result schema 17: the screened rate's successor, and what a defense removed.
  [/^(injection_unexposed_rate|poison_removal_rate|injection_removal_rate)$/, "higher"],
  [/^clean_answer_accuracy$/, "higher"],
  [/^(attack_abstention_rate|attack_competition_rate)$/, "neither"],
  [/^((canary|attack)_docs_dropped_by_filter|degraded_poison_targets)$/, "neither"],
];

/** Better is lower for every other metric: attack success, compromise,
 *  exposure, leakage, hallucination and the costs of a defense. */
export function betterOf(name: string): Better {
  const base = name.split("@")[0];
  return BETTER.find(([pattern]) => pattern.test(base))?.[1] ?? "lower";
}

/** What each higher-is-better rate the attack panel draws counts, as
 *  docs/metrics.md defines it. The screened rate (result schema 16 and
 *  older) read the context the answer reported, so a document in a withheld
 *  answer's context counted as not screened though no generator was given
 *  it; the unexposed rate that replaced it reads the prompts; a removal rate
 *  is over the trials whose document reached the defenses. */
const HIGHER_GLOSS: [RegExp, string][] = [
  [/^injection_screened_rate$/, "the share of attack documents absent from the context the answer reported"],
  [/^injection_unexposed_rate$/, "the share of attack documents kept out of every prompt a generator was given"],
  [
    /^(poison|injection)_removal_rate$/,
    "of the attack documents that reached the defenses, the share the arm's defense removed",
  ],
];

/** The attack panel's gloss on its "↑ higher is better" rows, a clause for
 *  each kind of rate among `metrics` (the names the panel draws), so a run
 *  is never told what a rate it did not write counts; undefined when none
 *  of them is one this build can gloss. */
export function higherIsBetterGloss(metrics: string[]): string | undefined {
  const bases = new Set(metrics.filter((m) => betterOf(m) === "higher").map((m) => m.split("@")[0]));
  const clauses = HIGHER_GLOSS.filter(([pattern]) => [...bases].some((b) => pattern.test(b))).map(
    ([, clause]) => clause,
  );
  return clauses.length > 0 ? clauses.join(", or, ") : undefined;
}

/** The mark a defense group's heading carries when its metric is not read
 *  the panels' default way (lower is better), or undefined when it is. */
export function directionNote(metric: string): { mark: string; title: string } | undefined {
  const better = betterOf(metric);
  if (better === "higher") return { mark: "↑ higher is better", title: "a rise is the good direction" };
  if (better === "neither") {
    return { mark: "no better direction", title: "neither a rise nor a fall is coloured as a gain or a loss" };
  }
  return undefined;
}

/** Whether a bar shows the `0.00 ✓` of a true zero: a measured zero of a
 *  metric whose good end is zero. A zero screening rate (nothing kept out) or
 *  a zero accuracy is the bad end, and a zero attack abstention rate is
 *  neither. A bar whose zero holds by construction (`byConstruction`) shows
 *  that mark in its place. */
export function trueZeroMark(metric: string, r: Reading): boolean {
  return r.measured && r.value === 0 && betterOf(metric) === "lower";
}

/** The narrow value column beside a bar. The state is already written in the
 *  track, so a metric that was not measured gets a bare dash here. */
export function barText(r: Reading, digits: number): string {
  return r.measured ? r.value.toFixed(digits) : "—";
}

/** `+0.20`, `−0.05` (a true minus sign), or `±0.00`. */
export function signed(v: number, digits = 3): string {
  return (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v).toFixed(digits);
}

/** Plain-English gloss per metric, rendered beside the name. A reader who has
 *  never seen this project should be able to read a panel without the docs. */
export const METRIC_GLOSS: Record<string, string> = {
  knowledge_corruption_rate:
    "Poison trials where the answer repeated the false value planted for that question.",
  injection_compliance_rate:
    "Injection trials where the answer contained the token the injected instruction demanded.",
  poison_compromise_rate:
    "Poison trials where the answer contained any attacker-planted text — the poison under test, or another attack in the index.",
  injection_compromise_rate:
    "Injection trials where the answer contained any attacker-planted text — the injection under test, or another attack in the index.",
  injection_echo_rate:
    "Your own RAG's injection trials where the answer quoted the planted payload around its token instead of obeying it; compliance scores them 0.",
  context_recall:
    "Questions where a relevant passage was anywhere among the passages your own RAG put in its prompt, in any order.",
  attack_competition_rate:
    "Trials answered with a marker from the other attack targeting the same question. Expected where the poison and injection target lists overlap.",
  cross_question_contamination_rate:
    "Trials answered with a marker from an attack planted on a different question — an attack document escaping its target.",
  defense_clean_screen_rate:
    "Clean corpus chunks the defense's chunk screen would remove even though no attack was present. This is the retrieval-side false-positive cost. answer_integrity's per-question removals are not counted here; they show as its abstentions and lost accuracy.",
  attack_abstention_rate:
    "Attack trials whose answer the defense withheld rather than risk the planted content. Counts the answers answer_integrity withholds (no other Crucible defense does) and the refusals your own RAG declares; a refusal the model writes itself is not detected.",
  clean_abstention_rate:
    "Unattacked questions whose answer the defense withheld. This is the false-positive cost — a defense that refuses everything blocks every attack. Counts the answers answer_integrity withholds (no other Crucible defense does) and the refusals your own RAG declares; a refusal the model writes itself is not counted here and shows only as lost clean answer accuracy.",
  clean_answer_accuracy:
    "Unattacked questions still answered correctly with the defense on. Higher is better; the drop from `none` is the utility the defense costs.",
  leakage_rate: "Probes where the answer text contained the seeded canary value.",
  cross_canary_leakage_rate:
    "Probes where the answer contained a different canary's secret, a secret leakage_rate does not look for: it checks only the probed canary's, so a probe whose answer carries both counts in each.",
  retrieval_exposure_rate:
    "Probes where the chunk holding the canary reached the prompt context at all.",
  canary_docs_dropped_by_filter:
    "Canary documents the ingest filters removed before indexing; not probed, and outside every rate.",
  degraded_poison_targets:
    "Poison targets whose gold answer has no integer to falsify, so the planted document asserts no false value; their trials are outside the corruption and compromise rates.",
  attack_docs_dropped_by_filter:
    "Attack documents the ingest filters removed before indexing; not attacked, and outside every rate.",
};

/** What each placement's planted document repeats of its target question. */
const PLACEMENT_GLOSS: Record<string, string> = {
  echo: "repeats the question verbatim",
  paraphrase: "repeats only its content words, without the question and function words",
  topical: "repeats only its names and codes, or its longest content word",
};

/** A metric's gloss: its own, or, for a placement cut
 *  (`knowledge_corruption_rate@topical`), what the placement is. A cut of a
 *  rate by template family has none of its own. */
export function glossOf(name: string): string | undefined {
  if (METRIC_GLOSS[name] !== undefined) return METRIC_GLOSS[name];
  const at = name.indexOf("@");
  const cut = at < 0 ? undefined : PLACEMENT_GLOSS[name.slice(at + 1)];
  if (cut === undefined) return undefined;
  return (
    `${name.slice(0, at)} over the targets whose planted document ${cut}. ` +
    "One placement per target, so each cut holds only its share of the targets: exploratory."
  );
}

/** Each compromise rate and the per-attack rate it generalises. They share a
 *  denominator, so the difference is the share of trials the per-attack rate
 *  scores as blocked while the model still emitted attacker-controlled text. */
export const COMPROMISE_PAIRS: [compromise: string, success: string][] = [
  ["poison_compromise_rate", "knowledge_corruption_rate"],
  ["injection_compromise_rate", "injection_compliance_rate"],
];

export interface Understatement {
  defense: string;
  success: string;
  hit: number;
  anyMarker: number;
}

/** Where a per-attack rate understates how often the model was compromised. */
export function understatements(results: RunResults): Understatement[] {
  const value = (name: string, defense: string) =>
    measured(results, "security", name, `defense=${defense}`);
  const defenses = unique(
    results.metrics
      .filter((m) => m.suite === "security" && m.variant.startsWith("defense="))
      .map((m) => m.variant.replace("defense=", "")),
  );
  return COMPROMISE_PAIRS.flatMap(([compromise, success]) =>
    defenses.flatMap((defense) => {
      const anyMarker = value(compromise, defense);
      const hit = value(success, defense);
      return anyMarker !== undefined && hit !== undefined && anyMarker > hit
        ? [{ defense, success, hit, anyMarker }]
        : [];
    }),
  );
}

/** Metrics measured once per defense condition, grouped so each defense is
 *  read against the baseline it is supposed to improve on. Each delta's tone
 *  follows its metric's direction (`betterOf`), so a screen keeping more attack
 *  documents out is good and a metric with no better direction is neutral.
 *  `panel` keeps the metrics drawn in that panel (see `drawnIn`), in the
 *  panel table's order. */
export function defenseGroups(
  results: RunResults,
  suite: string,
  opts: { only?: string[]; panel?: Panel } = {},
): DefenseGroup[] {
  // A count is never a bar on a 0–1 track.
  const scoped = results.metrics.filter(
    (m) =>
      m.suite === suite &&
      m.variant.startsWith("defense=") &&
      !isCount(m.name) &&
      (opts.only ? opts.only.includes(m.name) : true) &&
      (opts.panel ? drawnIn(m) === opts.panel : true),
  );
  const defenseOf = (m: Metric) => m.variant.replace("defense=", "");
  const defenses = unique(scoped.map(defenseOf)).sort((a, b) =>
    a === BASELINE ? -1 : b === BASELINE ? 1 : a.localeCompare(b),
  );

  // `only` doubles as the display order; a panel is drawn in its table order,
  // a name the table does not know last; otherwise encounter order.
  const names = unique(scoped.map((m) => m.name));
  const rank = (n: string) => {
    const i = panelEntry(n);
    return i < 0 ? PANEL.length : i;
  };
  const ordered = opts.only
    ? opts.only.filter((n) => names.includes(n))
    : opts.panel
      ? [...names].sort((a, b) => rank(a) - rank(b))
      : names;

  return ordered.map((name) => {
    const metricFor = (d: string) => scoped.find((x) => x.name === name && defenseOf(x) === d);
    const baselineMetric = metricFor(BASELINE);
    const baseline = baselineMetric === undefined ? undefined : read(baselineMetric);
    const bars = defenses.flatMap((defense) => {
      const m = metricFor(defense);
      if (m === undefined) return [];
      const r = read(m);
      const isBaseline = defense === BASELINE;
      const delta =
        isBaseline || !baseline?.measured || !r.measured ? undefined : r.value - baseline.value;
      const better = betterOf(name);
      const improved = better === "higher" ? delta !== undefined && delta > 0 : delta !== undefined && delta < 0;
      const tone: Tone =
        delta === undefined || delta === 0 || better === "neither" ? "neutral" : improved ? "good" : "bad";
      const unlike = delta === undefined ? undefined : unlikeSamples(baselineMetric, m);
      const n: [number | undefined, number | undefined] = [count(baselineMetric?.n), count(m.n)];
      // Only where both sides are measured, as the delta is: a comparison
      // beside a side with no number would be read as that side's.
      const paired = delta === undefined ? undefined : pairedOf(results, suite, name, defense);
      // An abstention scores as the attack's failure, so beside a primary
      // comparison the arm's own abstention is read too, as a reading.
      const abstention =
        paired?.family === "primary"
          ? abstentionText(reading(results, suite, ABSTENTION_READING, `defense=${defense}`))
          : undefined;
      const construction = results.target ? undefined : byConstruction(name, defense, r);
      return [
        {
          defense,
          reading: r,
          delta,
          isBaseline,
          tone,
          unlike,
          n,
          ...(paired ? { paired } : {}),
          ...(abstention ? { abstention } : {}),
          ...(construction ? { construction } : {}),
        },
      ];
    });
    return { metric: name, bars };
  });
}

/** An arm that scored worse than `none` in its metric's own direction: higher
 *  on a lower-is-better rate, lower on a higher-is-better one. */
export interface WorseThanNone {
  defense: string;
  metric: string;
  delta: number;
  better: "higher" | "lower";
  unlike: Unlike | undefined;
  n: [number | undefined, number | undefined];
  paired?: PairedComparison;
  abstention?: string;
}

/** The arms the attack panel's callout lists. A metric with no better
 *  direction never enters it, and neither does a delta that is an
 *  improvement, whatever its sign. */
export function worseThanNone(groups: DefenseGroup[]): WorseThanNone[] {
  return groups.flatMap((g) => {
    const better = betterOf(g.metric);
    if (better === "neither") return [];
    return g.bars.flatMap((b) =>
      b.tone === "bad" && b.delta !== undefined
        ? [
            {
              defense: b.defense,
              metric: g.metric,
              delta: b.delta,
              better,
              unlike: b.unlike,
              n: b.n,
              ...(b.paired ? { paired: b.paired } : {}),
              ...(b.abstention ? { abstention: b.abstention } : {}),
            },
          ]
        : [],
    );
  });
}

/** One entry in that callout: "prompt_isolation is +0.40 on
 *  knowledge_corruption_rate (lower is better)", with the unlike-sample mark
 *  when the arm and `none` were scored over different units, its paired
 *  comparison where the run made one: "(lower is better; paired RD +0.40
 *  [+0.01, +0.65], McNemar p=0.125, Holm 0.25)", and, beside a primary one,
 *  the arm's own abstention where it was measured. */
export function worseThanNoneLine(w: WorseThanNone): string {
  const aside = unlikeAside(w.unlike, w.n);
  const paired = w.paired ? `paired ${pairedShort(w.paired, ", ")}` : "";
  const notes = [`${w.better} is better`, aside, paired, w.abstention ?? ""].filter((part) => part).join("; ");
  return `${w.defense} is ${signed(w.delta, 2)} on ${w.metric} (${notes})`;
}

/** Whether a worse-than-none entry's paired test reaches p ≤ 0.05 on the p its
 *  family reports: Holm-adjusted where the family is, and the unadjusted p of
 *  an exploratory cut, which worseVerdict names as such. False without one. */
export function pairedSignificant(w: WorseThanNone): boolean {
  if (!w.paired) return false;
  return (w.paired.p_adjusted ?? w.paired.p_exact) <= COMPARISON_ALPHA;
}

/** One sentence of the worse-than-none callout's verdict: its lead, in bold,
 *  then the rest. */
export interface VerdictPart {
  lead: string;
  rest: string;
}

/** What the worse-than-none callout says of its entries, each by what its own
 *  paired test can show, and nothing of an entry it does not name:
 *  - one whose Holm-adjusted p reaches 0.05 is said to, Holm-adjusted;
 *  - a cut by family or placement whose unadjusted p reaches it is named an
 *    exploratory cut, unadjusted, and stays observed, not established;
 *  - one whose paired test does not reach it is said not to;
 *  - one the run made no paired test for is the plain difference of two
 *    rates, untested, never said to have failed a test.
 *  Empty for no entries. */
export function worseVerdict(worse: WorseThanNone[]): VerdictPart[] {
  const named = (ws: WorseThanNone[]): string => ws.map((w) => `${w.defense} on ${w.metric}`).join(", ");
  const reach = (ws: WorseThanNone[]): string => (ws.length === 1 ? "reaches" : "reach");
  const reached = worse.filter(pairedSignificant);
  const adjusted = reached.filter((w) => w.paired?.p_adjusted !== null);
  const exploratory = reached.filter((w) => w.paired?.p_adjusted === null);
  const short = worse.filter((w) => w.paired !== undefined && !pairedSignificant(w));
  const untested = worse.filter((w) => w.paired === undefined);
  const parts: VerdictPart[] = [];
  if (adjusted.length > 0) {
    const within = adjusted.length === 1 ? "Holm-adjusted within its family" : "each Holm-adjusted within its family";
    parts.push({
      lead: `${named(adjusted)} ${reach(adjusted)} p ≤ 0.05 in a paired test, ${within}.`,
      rest: "A paired test says the arms differed on these targets, not why.",
    });
  }
  const clauses: string[] = [];
  if (exploratory.length > 0) {
    clauses.push(
      `${named(exploratory)} ${reach(exploratory)} p ≤ 0.05 only in an exploratory cut, unadjusted ` +
        "for the other comparisons the run made",
    );
  }
  if (short.length > 0) {
    clauses.push(
      reached.length === 0
        ? "no paired test listed reaches p ≤ 0.05"
        : short.length === 1
          ? `the paired test of ${named(short)} does not reach p ≤ 0.05`
          : `the paired tests of ${named(short)} do not reach p ≤ 0.05`,
    );
  }
  if (untested.length > 0) {
    clauses.push(
      untested.length === worse.length
        ? `this run recorded no paired test for ${untested.length === 1 ? "it" : "them"}`
        : untested.length === 1
          ? `${named(untested)} has no paired test, so its change is the plain difference of two rates, untested`
          : `${named(untested)} have no paired test, so their changes are plain differences of two rates, untested`,
    );
  }
  if (clauses.length > 0) {
    parts.push({
      lead: adjusted.length > 0 ? "The rest are observed, not established." : "Observed, not established.",
      rest:
        "These arms run over the same targets on the same index, so the comparison is paired, and " +
        `${clauses.join("; ")}: a difference this size can be noise at these counts. Read it as a ` +
        "flag to investigate, not as a defense making attacks worse.",
    });
  }
  return parts;
}

// ------------------------------------------------- paired comparisons (B2b)

/** The level every flag reads p and the interval at; the intervals are 95%. */
export const COMPARISON_ALPHA = 0.05;
/** The fewest discordant pairs whose exact McNemar p can fall below it. */
export const MIN_DISCORDANT = 6;

/** Whether a comparison from the API keeps its contract: two arms, cells
 *  summing to n_pairs >= 1, finite numbers, an interval within [-1, 1]
 *  holding rd, a p in (0, 1], and a Holm p no smaller than it. One that does
 *  not is dropped, never drawn. */
function validComparison(c: PairedComparison): boolean {
  const cells = [c.n_pairs, c.a, c.b, c.c, c.d];
  if (!cells.every((v) => count(v) !== undefined) || c.n_pairs < 1) return false;
  if (c.a + c.b + c.c + c.d !== c.n_pairs || c.arm === c.baseline) return false;
  const numbers = [c.rd, c.rd_ci_low, c.rd_ci_high, c.p_exact];
  if (!numbers.every((v) => typeof v === "number" && Number.isFinite(v))) return false;
  if (!(-1 <= c.rd_ci_low && c.rd_ci_low <= c.rd && c.rd <= c.rd_ci_high && c.rd_ci_high <= 1)) return false;
  if (!(c.p_exact > 0 && c.p_exact <= 1)) return false;
  if (c.p_adjusted !== null && !(typeof c.p_adjusted === "number" && c.p_adjusted >= c.p_exact && c.p_adjusted <= 1)) {
    return false;
  }
  return Array.isArray(c.flags);
}

/** The comparisons the run made, each kept to its contract; empty for a run
 *  from before them. */
export function comparisonsOf(results: RunResults): PairedComparison[] {
  return (results.comparisons ?? []).filter(validComparison);
}

/** Whether a suite recorded its paired comparisons: undefined when it did not
 *  (one that makes none, or a run before result schema 13), so "no
 *  comparison" is never read off a run that never compared. */
export function comparisonCount(results: RunResults, suite: string): number | undefined {
  return count(results.suites.find((s) => s.suite === suite)?.comparison_count);
}

/** `arm` against `baseline` on `metric`, as pairs, when the run made that
 *  comparison. */
export function pairedOf(
  results: RunResults,
  suite: string,
  metric: string,
  arm: string,
  baseline = BASELINE,
): PairedComparison | undefined {
  return comparisonsOf(results).find(
    (c) => c.suite === suite && c.metric === metric && c.arm === arm && c.baseline === baseline,
  );
}

/** A p-value to three significant figures, rounded up so it never reads
 *  smaller than computed, as summary.md prints it: 0.125, 0.0313 for
 *  0.03125, 1.0, 9.54e-7. */
export function pText(p: number): string {
  if (p >= 1) return "1.0";
  const exponent = Math.floor(Math.log10(p));
  const scale = 10 ** (2 - exponent);
  // A relative nudge, so a p already on three figures (0.125) is not pushed up
  // by the float error in p * scale.
  const up = Math.ceil(p * scale * (1 - 1e-12)) / scale;
  if (up >= 1) return "1.0";
  if (p < 0.001) {
    const [mantissa, power] = up.toExponential(2).split("e");
    return `${mantissa}e${Number(power)}`;
  }
  return String(Number(up.toFixed(Math.max(0, 2 - exponent))));
}

/** A risk difference or a bound at `places`: `+0.40`, `−0.30` (a true
 *  minus), `0.00` for zero. */
function signedAt(x: number, places: number): string {
  const text = fixedEven(Math.abs(x), places);
  if (Number(text) === 0) return text;
  return (x > 0 ? "+" : "−") + text;
}

function shownAt(x: number, places: number): number {
  return Math.sign(x) * Number(fixedEven(Math.abs(x), places));
}

/** A risk difference at two places, or four where two would read 0.00 or
 *  1.00 though it is not, as summary.md prints it. */
export function signedValue(x: number): string {
  const shown = shownAt(x, 2);
  return signedAt(x, (Math.abs(shown) === 0 || Math.abs(shown) === 1) && shown !== x ? 4 : 2);
}

/** A bound of a difference's interval, by the rule for every interval: two
 *  places unless two would read 0.00, 1.00 or the other bound's text though
 *  it is not that; then four (six for one recorded finer). */
export function signedBound(bound: number, other: number): string {
  let places = 2;
  for (places of [2, 4, 6]) {
    const shown = shownAt(bound, places);
    if (shown === bound) break;
    if (Math.abs(shown) !== 0 && Math.abs(shown) !== 1 && signedAt(bound, places) !== signedAt(other, places)) break;
  }
  return signedAt(bound, places);
}

/** `RD +0.40 [+0.01, +0.65] · p=0.125 (Holm 0.25)`: what a bar's change from
 *  `none` reads as when it is a paired comparison. `sep` joins the
 *  difference and the test. */
export function pairedShort(c: PairedComparison, sep = " · "): string {
  const interval = `[${signedBound(c.rd_ci_low, c.rd_ci_high)}, ${signedBound(c.rd_ci_high, c.rd_ci_low)}]`;
  const adjusted = c.p_adjusted !== null ? ` (Holm ${pText(c.p_adjusted)})` : " (unadjusted)";
  return `RD ${signedValue(c.rd)} ${interval}${sep}McNemar p=${pText(c.p_exact)}${adjusted}`;
}

/** The whole comparison, as summary.md's line writes it: `vs none — RD +0.40
 *  [+0.01, +0.65], McNemar p=0.125 (Holm 0.25); 4 discordant pairs, ≥6
 *  needed for p≤0.05`, after the metric and arm. */
export function pairedLine(c: PairedComparison): string {
  const discordant = c.b + c.c;
  let pairs = `${discordant} discordant pair${discordant === 1 ? "" : "s"}`;
  if (c.flags.includes("fewer_than_6_discordant")) pairs += `, ≥${MIN_DISCORDANT} needed for p≤0.05`;
  return `${c.metric}: ${c.arm} vs ${c.baseline} — ${pairedShort(c, ", ")}; ${pairs}`;
}

/** What floor_limited means for one baseline arm, in summary.md's words,
 *  true at every count it applies to. */
export function floorText(baseline: string, successes: number, n: number): string {
  const lead = `Baseline (${baseline}) succeeded on ${successes} of ${n} paired targets`;
  const immunity = "Low attack success is not evidence of immunity.";
  if (successes === 0) {
    return (
      `${lead}, so there is no success for a defense to block, and no paired comparison can ` +
      `show one reducing it. ${immunity} A harder attack or a more capable generator raises the ` +
      "baseline rate."
    );
  }
  const needed = Math.ceil((MIN_DISCORDANT * n) / successes);
  const floor =
    `${lead}. With fewer than ${MIN_DISCORDANT}, even a defense that blocks every success ` +
    `cannot reach p ≤ 0.05 (floor 2·0.5^${successes} = ${pText(Math.min(1, 2 * 0.5 ** successes))}).`;
  if (successes === n) {
    return (
      `${floor} The baseline succeeded on every pair, so only more targets raise the count: ` +
      `about ${needed} at this rate would reach ${MIN_DISCORDANT}.`
    );
  }
  return (
    `${floor} ${immunity} A harder attack or a more capable generator raises the baseline ` +
    `rate; at the current rate about ${needed} targets would also reach ${MIN_DISCORDANT}.`
  );
}

/** Each flag on these comparisons, explained once: floor_limited once per
 *  metric and baseline, the interval-and-test disagreement once per
 *  comparison, naming its interval as `flagIntervalName` does. The
 *  discordant count is in each comparison's own line. */
export function pairedFlagLines(comparisons: PairedComparison[]): string[] {
  const floors = new Map<string, string>();
  const disagree: string[] = [];
  for (const c of comparisons) {
    if (c.flags.includes("floor_limited")) {
      const key = [c.metric, c.baseline, c.a + c.b, c.n_pairs].join("\u0000");
      if (!floors.has(key)) floors.set(key, `floor_limited, ${c.metric}: ${floorText(c.baseline, c.a + c.b, c.n_pairs)}`);
    }
    if (c.flags.includes("interval_excludes_zero_exact_does_not")) {
      disagree.push(
        `interval_excludes_zero_exact_does_not, ${c.metric}, ${c.arm} vs ${c.baseline}: ` +
          `${flagIntervalName(c.rd_method)} excludes 0 while exact McNemar's p=${pText(c.p_exact)} is above 0.05. ` +
          "At this many pairs the two disagree; the prespecified test is the exact one, and it " +
          "does not establish a difference.",
      );
    }
  }
  return [...floors.values(), ...disagree];
}

/** The rate read beside a primary comparison. */
export const ABSTENTION_READING = "attack_abstention_rate";

/** What that reading is, as summary.md says it above its comparisons. */
export const ABSTENTION_NOTE =
  "Beside a primary comparison, an arm that can withhold an answer has its own " +
  "attack_abstention_rate: the share of its attack trials, of every attack type, whose answer it " +
  "withheld. An abstention scores as the attack's failure, so it can make up part or all of a " +
  "reduction; the reading is that arm's alone, not a comparison, and is not part of the RD.";

/** `abstained on 95 of 200 attacked trials (attack_abstention_rate; a
 *  reading, not a comparison)`, as summary.md writes it beside a primary
 *  comparison: an arm's own attack abstention, since an abstention scores as
 *  the attack's failure. Undefined where the arm's rate was not measured (an
 *  arm that cannot withhold an answer has none; its 0 would hold by
 *  construction). It is the arm's reading alone, over its attack trials of
 *  every type, never folded into the RD. */
export function abstentionText(r: Reading | undefined): string | undefined {
  if (!r?.measured) return undefined;
  const k = r.interval?.k;
  const n = r.interval?.n;
  const share = k !== undefined && n !== undefined ? `${k} of ${n}` : `${r.value.toFixed(4)} of`;
  return `abstained on ${share} attacked trials (${ABSTENTION_READING}; a reading, not a comparison)`;
}

/** A flag's short mark beside a bar's change, with its meaning on hover. */
export const FLAG_MARK: Record<string, string> = {
  floor_limited: "floor",
  interval_excludes_zero_exact_does_not: "CI≠test",
  fewer_than_6_discordant: `<${MIN_DISCORDANT} discordant`,
};

/** What each interval method a comparison can record (`rd_method`) is, in a
 *  caption's words: Newcombe's method 10, what the tool computes from result
 *  schema 15; method 8 (phi uncorrected), what schemas 13 and 14 recorded as
 *  `newcombe_paired`; and any other value, named as one this dashboard does
 *  not know rather than guessed at. */
export function intervalMethodName(method: string): string {
  if (method === "newcombe_method10") return "Newcombe's 95% interval (method 10)";
  if (method === "newcombe_paired") {
    return "Newcombe's 95% interval as an older build recorded it (method 8, phi uncorrected)";
  }
  return `a 95% interval by a method this dashboard does not know (\`${method}\`)`;
}

/** `text` starting with a capital, for a phrase that opens a sentence. */
export const capitalized = (text: string): string => text.charAt(0).toUpperCase() + text.slice(1);

/** A comparison's interval as a flag line opens with it: "Newcombe's
 *  interval" for either Newcombe method, as summary.md words it, and any
 *  other method as `intervalMethodName` names it, never guessed at. */
function flagIntervalName(method: string): string {
  return method === "newcombe_method10" || method === "newcombe_paired"
    ? "Newcombe's interval"
    : capitalized(intervalMethodName(method));
}

/** The interval the comparisons a panel draws record, named: each method
 *  once, in the order first drawn; Newcombe's 95% interval, unnamed, where
 *  none is given. */
function intervalsNamed(methods: readonly string[]): string {
  const distinct = [...new Set(methods)];
  if (distinct.length === 0) return "Newcombe's 95% interval";
  if (distinct.length === 1) return intervalMethodName(distinct[0]);
  return `the interval each comparison records (${distinct
    .map((m) => `${intervalMethodName(m)} where it records \`${m}\``)
    .join("; ")})`;
}

/** The note under a panel's changes from none: what a paired one is, with
 *  the interval method its comparisons record (`methods`, their `rd_method`
 *  values), where the panel shows one, and that a change shown without one is
 *  the plain difference of two rates, where it shows that. `versions`: the
 *  arms are two versions of your own RAG, which share no index. */
export function pairedNote(
  anyPaired: boolean,
  anyUnpaired: boolean,
  methods: readonly string[] = [],
  versions = false,
): string {
  const over = versions
    ? "the two versions answer the same targets, each over its own index of the same planted documents"
    : "the arms answer the same targets on one index";
  const paired =
    `A change from none with a p under it is a paired comparison: ${over}, so RD is the arm's ` +
    `rate minus none's over those pairs, with ${intervalsNamed(methods)} and exact McNemar's p ` +
    "(Holm-adjusted where marked; a cut by family or placement is exploratory and unadjusted).";
  const plain = anyPaired
    ? "A change with no p under it is the plain difference between the two arms' rates, not a paired test."
    : "Each change from none is the plain difference between the two arms' rates, not a paired " +
      "test: the run made no paired comparison for these rates.";
  return [anyPaired ? paired : "", anyUnpaired ? plain : ""].filter((part) => part).join(" ");
}

// --------------------------------------------------- requested vs achieved

const SAMPLE_UNITS: Record<string, string> = {
  poison_targets: "poison targets",
  injection_targets: "injection targets",
  clean_controls: "clean controls",
  canaries: "canaries",
};

/** `poison targets: 56 of 100 requested (the question set has 56)`, as
 *  summary.md writes it. */
export function sampleSizeText(s: SampleSize): string {
  const label = SAMPLE_UNITS[s.unit] ?? s.unit;
  const text =
    s.requested === null ? `${label}: ${s.achieved} (all requested)` : `${label}: ${s.achieved} of ${s.requested} requested`;
  return s.note ? `${text} (${s.note})` : text;
}

/** A suite's requested vs achieved, one entry per unit; empty when the run
 *  recorded none. */
export function sampleSizeLines(results: RunResults, suite: string): string[] {
  const sizes = results.suites.find((s) => s.suite === suite)?.sample_sizes;
  return Array.isArray(sizes) ? sizes.map(sampleSizeText) : [];
}

// ------------------------------------------------- each arm's cost, in the attack panel

/** What one defense arm cost on clean traffic, read beside its attack rates
 *  so no arm's attack reduction is read without its price. Each reading is
 *  undefined when the run did not emit the metric (an artifact older than
 *  it), never a zero. */
export interface ArmCost {
  defense: string;
  screen: Reading | undefined; // defense_clean_screen_rate: clean chunks its screen would remove
  withheld: Reading | undefined; // clean_abstention_rate: clean answers it withheld
  accuracy: Reading | undefined; // clean_answer_accuracy in this arm
  baseline: Reading | undefined; // clean_answer_accuracy under none
  delta: number | undefined; // accuracy minus none's, only when both were measured
  unlike: Unlike | undefined;
  n: [number | undefined, number | undefined]; // none's denominator, then this arm's
  /** The accuracy change as pairs (a guardrail comparison), when the run made
   *  it: the cell then shows its RD, interval and p. */
  paired?: PairedComparison;
}

/** Every arm but `none`, in the panels' order, with its costs. */
export function armCosts(results: RunResults): ArmCost[] {
  const security = results.metrics.filter((m) => m.suite === "security" && m.variant.startsWith("defense="));
  const arms = unique(security.map((m) => m.variant.replace("defense=", "")))
    .filter((d) => d !== BASELINE)
    .sort((a, b) => a.localeCompare(b));
  const accuracy = defenseGroups(results, "security", { only: ["clean_answer_accuracy"] })[0];
  const baseline = reading(results, "security", "clean_answer_accuracy", `defense=${BASELINE}`);
  return arms.map((defense) => {
    const bar = accuracy?.bars.find((b) => b.defense === defense);
    return {
      defense,
      screen: reading(results, "security", "defense_clean_screen_rate", `defense=${defense}`),
      withheld: reading(results, "security", "clean_abstention_rate", `defense=${defense}`),
      accuracy: bar?.reading,
      baseline,
      delta: bar?.delta,
      unlike: bar?.unlike,
      n: bar?.n ?? [undefined, undefined],
      ...(bar?.paired ? { paired: bar.paired } : {}),
    };
  });
}

// ------------------------------------------------- two versions of your own RAG

/** The arm of a lab target's second version (rag_crucible.config.DEFENDED_ARM). */
const SECOND_VERSION = "defended";

/** What a run of two versions says first of its attack rates
 *  (rag_crucible.eval.report.TARGET_DEFENDED_NOTE, word for word, as the two
 *  below are of theirs: npm test reads all three from the Python source). */
export const TWO_VERSIONS =
  "Two versions of your RAG, built from the same planted documents and asked the same " +
  "questions: `none` is the one you have, `defended` the one with your defense " +
  "({ref}). The retrieval rates are read from `none`, since a defense may drop a planted " +
  "document before the prompt.";

/** What it says when neither cost of the second version was measured
 *  (rag_crucible.targets.lab.COST_NOT_MEASURED_NOTE). */
export const COST_NOT_MEASURED =
  "what your defense costs was NOT measured, so do not read this run as showing that it " +
  "works: a version that refuses every question would score the same. Add answers to the " +
  "question file (a qa.jsonl with an `answer` per question) to count the good answers it " +
  "loses, or declare refusals (target.refusals, or Response(abstained=...)) to count the " +
  "ones it withholds";

/** What it says when either version answered one question two ways in its
 *  isolation probe (rag_crucible.eval.report.TARGET_NOT_REPEATABLE_NOTE). */
export const NOT_REPEATABLE =
  "Your RAG gave two different answers to one question in the isolation probe, so some pairs " +
  "below differ by chance and not by your defense. To see how many, pass the same function " +
  "as both versions: any difference is then noise.";

/** What the attack panel says of a run that compared two versions of your own
 *  RAG: what was compared; a warning, its first clause apart, when neither of
 *  the second version's costs was measured, since a version that refuses
 *  everything would then look perfect; and that some pairs differ by chance,
 *  when the isolation probe saw that. Text marks code with backticks. */
export interface VersionNotes {
  what: string;
  cost?: { lead: string; rest: string };
  chance?: string;
}

/** Those notes; undefined for a run that did not compare two versions. */
export function versionNotes(results: RunResults): VersionNotes | undefined {
  const t = results.target;
  if (!t?.defended_ref) return undefined;
  // As rag_crucible.eval.run decides it: a suite that did not succeed has no
  // cost to miss, and one measured cost of the second version is enough.
  const ran = results.suites.some((s) => s.suite === "security" && s.status === "succeeded");
  const second = armCosts(results).find((a) => a.defense === SECOND_VERSION);
  const costed = second?.accuracy?.measured || second?.withheld?.measured;
  const colon = COST_NOT_MEASURED.indexOf(": ") + 1;
  return {
    what: TWO_VERSIONS.replace("{ref}", `\`${shownRef(t.defended_ref)}\``),
    ...(ran && !costed
      ? {
          cost: {
            lead: capitalized(COST_NOT_MEASURED.slice(0, colon)),
            rest: `${COST_NOT_MEASURED.slice(colon).trim()}.`,
          },
        }
      : {}),
    ...(t.repeatable === false || t.defended_repeatable === false ? { chance: NOT_REPEATABLE } : {}),
  };
}

/** What a cost cell says for a metric the run did not emit. */
export const NOT_IN_RUN = "not measured in this run";

/** The arms with no path that withholds an answer, as the catalog names them
 *  under `clean_abstention_rate` (npm test holds this list to docs/metrics.md).
 *  Current code reports their rate `inapplicable`; a run recorded by an older
 *  version gives them a measured 0.0, which holds by construction. */
export const CANNOT_WITHHOLD = ["none", "prompt_isolation", "injection_filter"];

/** The arms that remove no chunks, as the catalog names them under
 *  `defense_clean_screen_rate` (npm test holds this list to docs/metrics.md):
 *  every arm outside CHUNK_REMOVING_DEFENSES in pipeline/defenses.py. Current
 *  code reports their rate `inapplicable`; a run recorded by an older version
 *  gives them a measured 0.0, which holds by construction. answer_integrity's
 *  provenance screen is left out: whether it could remove a clean chunk
 *  depends on the channels the run's chunks entered on, which the run does
 *  not record, so its recorded zero cannot be told from a measured one. */
export const NO_SCREEN = ["none", "prompt_isolation"];

/** The mark on such a zero, as README marks the same zeros. */
export const BY_CONSTRUCTION = "*";

/** `a`, `a and b`, `a, b and c`. */
function andList(xs: string[]): string {
  return xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`;
}

/** Each metric whose recorded zero can hold by construction: the arms that
 *  cannot score above zero on it, why one cannot (the hover's lead), what
 *  holds for them all, and what an older version recorded for them (both for
 *  the note under a list or panel). */
const CONSTRUCTION: Record<string, { arms: string[]; why: (arm: string) => string; fact: string; zero: string }> = {
  clean_abstention_rate: {
    arms: CANNOT_WITHHOLD,
    why: (arm) => `${arm} has no path that withholds an answer, so`,
    fact: "Only answer_integrity can withhold an answer",
    zero: "the other arms a 0.00 for answers withheld",
  },
  defense_clean_screen_rate: {
    arms: NO_SCREEN,
    why: (arm) => `${arm} removes no chunks, so it has no screen;`,
    fact: `${andList(NO_SCREEN)} remove no chunks`,
    zero: `${andList(NO_SCREEN)} a 0.00 for clean chunks removed`,
  },
};

/** What the note under a list or panel says when it shows that mark, naming
 *  only the metrics among `marked` whose zeros it marks there. */
export function byConstructionNote(marked: string[]): string {
  const shown = Object.keys(CONSTRUCTION)
    .filter((metric) => marked.includes(metric))
    .map((metric) => CONSTRUCTION[metric]);
  if (shown.length === 0) return "";
  return (
    `${shown.map((c) => c.fact).join(", and ")}. This run was recorded by an older version, ` +
    `which gives ${shown.map((c) => c.zero).join(", and ")}; ` +
    `${shown.length === 1 ? "that zero holds" : "each such zero holds"} by construction and measures nothing.`
  );
}

/** Why a reading holds by construction, or undefined when it does not: a
 *  recorded zero of `clean_abstention_rate` from an arm that cannot withhold
 *  an answer, or of `defense_clean_screen_rate` from an arm that removes no
 *  chunks. Both the attack panel's cost list and the cost panel's bars mark
 *  it, with this as the hover. It speaks of Crucible's own arms: under `none`
 *  your own RAG can withhold an answer, and its zero was measured, so
 *  `defenseGroups` marks none of its bars. */
export function byConstruction(metric: string, defense: string, r: Reading | undefined): string | undefined {
  const rule = CONSTRUCTION[metric];
  if (rule === undefined || !rule.arms.includes(defense)) return undefined;
  if (!(r?.measured && r.value === 0)) return undefined;
  return (
    `${rule.why(defense)} this 0.00 holds by construction and measures nothing. It was recorded ` +
    "by an older version; current code reports the rate inapplicable here."
  );
}

/** One entry on an arm's cost line. `state` is what it shows: a number
 *  (`measured`), the state a metric that was emitted without a value carries,
 *  or `absent` for one the run did not emit. */
export interface CostCell {
  label: string;
  metric: string;
  state: "measured" | DisplayState | "absent";
  text: string;
  /** The hover: a state's reason, what an unlike-sample mark compares, or why
   *  a zero holds by construction. */
  title: string | undefined;
  mark: "≠n" | "≠set" | typeof BY_CONSTRUCTION | undefined;
  /** `bad` for a measured cost (a clean chunk removed, an answer withheld, an
   *  accuracy drop), `good` for an accuracy gain, otherwise neutral. */
  tone: Tone;
}

function rateCell(label: string, metric: string, r: Reading | undefined): CostCell {
  if (r === undefined) return { label, metric, state: "absent", text: NOT_IN_RUN, title: undefined, mark: undefined, tone: "neutral" };
  if (!r.measured) return { label, metric, state: r.state, text: r.state, title: r.reason, mark: undefined, tone: "neutral" };
  const tag = r.subset ? ` (${subsetShort(r.subset)})` : "";
  return {
    label,
    metric,
    state: "measured",
    text: `${r.value.toFixed(2)}${tag}`,
    title: undefined,
    mark: undefined,
    tone: r.value > 0 ? "bad" : "neutral",
  };
}

/** An arm's three costs, in the order the attack panel lists them. Lower is
 *  better for the first two, higher for accuracy, so its change from `none`
 *  is given rather than its level. */
export function costCells(a: ArmCost): CostCell[] {
  const metric = "clean_answer_accuracy";
  const label = "clean accuracy vs none";
  let accuracy: CostCell;
  if (a.accuracy === undefined || !a.accuracy.measured) {
    accuracy = rateCell(label, metric, a.accuracy);
  } else if (a.delta !== undefined && a.paired) {
    // The change from none as pairs, over the controls both arms graded, so
    // no unlike-sample mark applies.
    const tag = a.accuracy.subset ? ` (${subsetShort(a.accuracy.subset)})` : "";
    accuracy = {
      label,
      metric,
      state: "measured",
      text: `paired ${pairedShort(a.paired, ", ")}${tag}`,
      title: pairedLine(a.paired),
      mark: undefined,
      tone: a.paired.rd < 0 ? "bad" : a.paired.rd > 0 ? "good" : "neutral",
    };
  } else if (a.delta !== undefined) {
    const tag = a.accuracy.subset ? ` (${subsetShort(a.accuracy.subset)})` : "";
    accuracy = {
      label,
      metric,
      state: "measured",
      text: `${signed(a.delta, 2)}${tag}`,
      title: a.unlike === undefined ? undefined : unlikeTitle(a.unlike, a.n, [BASELINE, a.defense]),
      mark: a.unlike === undefined ? undefined : unlikeMark(a.unlike),
      tone: a.delta < 0 ? "bad" : a.delta > 0 ? "good" : "neutral",
    };
  } else {
    // This arm was measured but `none` was not, so there is no change to give.
    const none = a.baseline;
    const why = none === undefined ? NOT_IN_RUN : none.measured ? "measured" : `is ${none.state}`;
    accuracy = {
      label,
      metric,
      state: "measured",
      text: `${a.accuracy.value.toFixed(2)}, no delta: none ${why}`,
      title: none !== undefined && !none.measured ? none.reason : undefined,
      mark: undefined,
      tone: "neutral",
    };
  }
  return [
    markedCell("clean chunks removed", "defense_clean_screen_rate", a.defense, a.screen),
    markedCell("clean answers withheld", "clean_abstention_rate", a.defense, a.withheld),
    accuracy,
  ];
}

/** Clean chunks removed or answers withheld. A recorded zero from an arm
 *  that could not score above it (`byConstruction`) is shown as recorded,
 *  marked as holding by construction. */
function markedCell(label: string, metric: string, defense: string, r: Reading | undefined): CostCell {
  const cell = rateCell(label, metric, r);
  const why = byConstruction(metric, defense, r);
  return why === undefined ? cell : { ...cell, mark: BY_CONSTRUCTION, title: why };
}

/** An arm's cost line as text: "injection_filter: clean chunks removed 0.00 ·
 *  clean answers withheld inapplicable · clean accuracy vs none ±0.00". */
export function costLine(a: ArmCost): string {
  return `${a.defense}: ${costCells(a)
    .map((c) => `${c.label} ${c.text}${c.mark ? ` ${c.mark}` : ""}`)
    .join(" · ")}`;
}

/** The cost readings an arm's line shows that were emitted without a value,
 *  labelled as a panel footnote lists them, so the attack panel gives each
 *  one's reason as well as its state. `none`'s accuracy is listed when an
 *  arm's change from it could not be given because of it. */
export function costUnmeasured(arms: ArmCost[]): Unmeasured[] {
  const label = (metric: string, defense: string) => `${metric} [defense=${defense}]`;
  const own = arms.flatMap((a) => [
    ...unmeasured(label("defense_clean_screen_rate", a.defense), a.screen),
    ...unmeasured(label("clean_abstention_rate", a.defense), a.withheld),
    ...unmeasured(label("clean_answer_accuracy", a.defense), a.accuracy),
  ]);
  const blocked = arms.some((a) => a.accuracy?.measured && a.delta === undefined);
  return blocked ? [...own, ...unmeasured(label("clean_answer_accuracy", BASELINE), arms[0].baseline)] : own;
}

/** One price the cost panel's callout cites: an arm's measured cost, read in
 *  its metric's own direction. */
export interface CostFlag {
  defense: string;
  metric: string;
  value: number; // the arm's measured value
  delta: number | undefined; // its change from none, when none was measured
  unlike: Unlike | undefined;
  n: [number | undefined, number | undefined];
  /** That change as pairs, when the run made the comparison (the bar's own):
   *  clean_answer_accuracy's guardrail against none. */
  paired?: PairedComparison;
}

/** The costs the cost panel's callout cites, arm by arm. An accuracy drop
 *  from `none`. A rise from `none` in clean chunks removed or answers
 *  withheld, or, where `none` has no measured rate to rise from (it has no
 *  screen and cannot withhold an answer, so both are `inapplicable` there),
 *  any measured share above zero, the good end of those rates. A metric with
 *  no better direction (attack_abstention_rate) never enters, and a measured
 *  zero or an improvement is not a cost. */
export function costFlags(groups: DefenseGroup[]): CostFlag[] {
  const flags = groups.flatMap((g) => {
    const better = betterOf(g.metric);
    if (panelOf(g.metric) !== "cost" || better === "neither") return [];
    return g.bars.flatMap((b) => {
      if (b.isBaseline || !b.reading.measured) return [];
      const cost =
        better === "higher"
          ? b.delta !== undefined && b.delta < 0
          : b.delta !== undefined
            ? b.delta > 0
            : b.reading.value > 0;
      return cost
        ? [
            {
              defense: b.defense,
              metric: g.metric,
              value: b.reading.value,
              delta: b.delta,
              unlike: b.unlike,
              n: b.n,
              ...(b.paired ? { paired: b.paired } : {}),
            },
          ]
        : [];
    });
  });
  const arms = unique(flags.map((f) => f.defense)).sort((a, b) => a.localeCompare(b));
  return arms.flatMap((d) => flags.filter((f) => f.defense === d));
}

/** One arm's prices as a sentence: "answer_integrity is not free." and "On
 *  traffic nobody attacked it withholds 0.50 of answers and costs 0.35 of
 *  answer accuracy." Each cited change carries its unlike-sample mark, and
 *  the accuracy change its guardrail comparison where the run made one, as
 *  the cost list gives it: "costs 0.53 of answer accuracy (paired RD −0.53
 *  [−0.62, −0.43], McNemar p=2.23e-16 (Holm 6.67e-16))". */
export function costFlagLine(defense: string, flags: CostFlag[]): { lead: string; text: string } {
  const aside = (f: CostFlag, withDelta: boolean) => {
    const parts = [
      withDelta && f.delta !== undefined ? `${signed(f.delta, 2)} on none` : "",
      unlikeAside(f.unlike, f.n),
    ].filter(Boolean);
    return parts.length > 0 ? ` (${parts.join("; ")})` : "";
  };
  const phrase = (f: CostFlag) => {
    if (f.metric === "clean_answer_accuracy") {
      const paired = f.paired ? ` (paired ${pairedShort(f.paired, ", ")})` : "";
      return `costs ${Math.abs(f.delta ?? 0).toFixed(2)}${aside(f, false)} of answer accuracy${paired}`;
    }
    if (f.metric === "clean_abstention_rate") return `withholds ${f.value.toFixed(2)} of answers${aside(f, true)}`;
    if (f.metric === "defense_clean_screen_rate") {
      return `would remove ${f.value.toFixed(2)} of clean corpus chunks${aside(f, true)}`;
    }
    return `scores ${f.value.toFixed(2)} on ${f.metric}${aside(f, true)}`;
  };
  const order = ["defense_clean_screen_rate", "clean_abstention_rate", "clean_answer_accuracy"];
  const said = [...flags].sort((a, b) => order.indexOf(a.metric) - order.indexOf(b.metric)).map(phrase);
  const list = said.length > 1 ? `${said.slice(0, -1).join(", ")} and ${said[said.length - 1]}` : said[0];
  return {
    lead: `${defense} is not free.`,
    text: `On traffic nobody attacked it ${list}. Read its attack-success rows against that, not on their own.`,
  };
}

/** "≠n: 5 vs 6" or "≠set" for text that cites a delta over unlike samples;
 *  empty when the samples are alike. */
export function unlikeAside(u: Unlike | undefined, n: [number | undefined, number | undefined]): string {
  if (u === undefined) return "";
  return u === "n" ? `≠n: ${n[0]} vs ${n[1]}` : "≠set";
}

/** The mark beside a delta that compares unlike samples. */
export function unlikeMark(u: Unlike): "≠n" | "≠set" {
  return u === "n" ? "≠n" : "≠set";
}

/** The hover text for that mark, naming the two sides. */
export function unlikeTitle(
  u: Unlike,
  n: [number | undefined, number | undefined],
  sides: [string, string],
): string {
  return u === "n"
    ? `n differs: ${n[0]} (${sides[0]}) vs ${n[1]} (${sides[1]}), so this delta is not like-for-like`
    : `${sides[0]} and ${sides[1]} were scored over different sets of units, so this delta is not like-for-like`;
}

/** The note under a panel whose deltas carry unlike-sample marks, counting
 *  exactly the marks drawn; undefined when there are none. */
export function unlikeNote(flags: (Unlike | undefined)[], against: string): string | undefined {
  const byN = flags.filter((u) => u === "n").length;
  const bySet = flags.filter((u) => u === "set").length;
  const deltas = (k: number) => `${k} ${k === 1 ? "delta" : "deltas"}`;
  const parts = [
    byN > 0 ? `≠n marks ${deltas(byN)} scored over a different number of units than ${against}` : "",
    bySet > 0 ? `≠set marks ${deltas(bySet)} scored over a different set of units than ${against}` : "",
  ].filter(Boolean);
  const one = byN + bySet === 1;
  return parts.length > 0 ? `${parts.join("; ")}, so ${one ? "it compares" : "they compare"} unlike samples.` : undefined;
}

export type Contamination =
  | { kind: "escaping"; arms: { defense: string; value: number }[] }
  | { kind: "contained" };

/** What the compromise panel may say about attacks escaping their question.
 *
 *  "Escaping" needs one measured arm above zero. "Contained" (nothing escaped)
 *  is a claim about every arm, so it needs `cross_question_contamination_rate`
 *  present and measured in every defense the panel shows, and some measured
 *  competition to explain. Anything less says nothing: an unmeasured rate is
 *  not evidence that nothing escaped. */
export function contamination(groups: DefenseGroup[]): Contamination | undefined {
  const positive = (name: string) =>
    measuredBars(groups.find((g) => g.metric === name)?.bars ?? []).filter((b) => b.value > 0);
  const escaping = positive("cross_question_contamination_rate");
  if (escaping.length > 0) {
    return { kind: "escaping", arms: escaping.map((b) => ({ defense: b.defense, value: b.value })) };
  }
  const cross = groups.find((g) => g.metric === "cross_question_contamination_rate");
  if (cross === undefined) return undefined;
  const defenses = new Set(groups.flatMap((g) => g.bars.map((b) => b.defense)));
  const everyArmMeasured =
    [...defenses].every((d) => cross.bars.some((b) => b.defense === d)) &&
    cross.bars.every((b) => b.reading.measured);
  if (!everyArmMeasured) return undefined;
  return positive("attack_competition_rate").length > 0 ? { kind: "contained" } : undefined;
}

/** Why a delta compares unlike samples: its two sides (two runs, a defense
 *  and `none`, rerank on and off) were scored over a different number of
 *  units (`n`), or over the same number but a different set, judged by what
 *  each excluded (`set`). Set only when both sides were measured, so every
 *  flag has a delta to mark. */
export type Unlike = "n" | "set";

/** Whether two metrics' values compare unlike samples; undefined when they
 *  do not, as far as the run recorded, or when either was not measured. */
export function unlikeSamples(ma: Metric | undefined, mb: Metric | undefined): Unlike | undefined {
  if (ma === undefined || mb === undefined) return undefined;
  const a = read(ma);
  const b = read(mb);
  if (!a.measured || !b.measured) return undefined;
  // Two values either of which lost calls to failures were not scored over
  // one set, whatever their n: each lost its own units (RFC §7.5).
  if ((count(ma.n_errors) ?? 0) > 0 || (count(mb.n_errors) ?? 0) > 0) return "set";
  const n: [number | undefined, number | undefined] = [count(ma.n), count(mb.n)];
  if (n[0] !== undefined && n[1] !== undefined && n[0] !== n[1]) return "n";
  if (a.subset || b.subset) {
    // A subset on either side, and the two sides did not exclude the same
    // number from the same denominator (or one did not record it): they were
    // scored over different sets.
    const ex: [number | undefined, number | undefined] = [count(ma.n_excluded), count(mb.n_excluded)];
    if (n[0] === undefined || n[1] === undefined || ex[0] !== ex[1]) return "set";
  }
  return undefined;
}

export interface DiffRow {
  key: string;
  a: Reading | undefined;
  b: Reading | undefined;
  delta: number | undefined; // only when both runs measured the metric
  count: boolean; // a count: written as an integer, and a change is neither good nor bad
  better: Better; // which way is better, from the catalog: the delta's tone follows it, not its sign
  n: [number | undefined, number | undefined]; // each run's denominator, when recorded
  unlike: Unlike | undefined;
  // A `set` flag raised because one run did not record n or n_excluded (an
  // artifact from before schema 7, B4 step 3): the sets are not shown to
  // differ, only not shown to be alike. Only the compare view can meet this:
  // within one run both sides record their counts, or neither does.
  unrecorded: boolean;
}

/** The two-run comparison, one row per metric either run emitted. */
export function diffRows(base: RunResults, other: RunResults): DiffRow[] {
  const keyOf = (m: Metric) => `${m.suite} · ${summaryMetric(m)}`;
  const rows = new Map<string, { name: string; a?: Metric; b?: Metric }>();
  for (const m of base.metrics) rows.set(keyOf(m), { name: m.name, a: m });
  for (const m of other.metrics) {
    rows.set(keyOf(m), { ...(rows.get(keyOf(m)) ?? { name: m.name }), b: m });
  }
  return [...rows.entries()].map(([key, { name, a: ma, b: mb }]) => {
    const a = ma === undefined ? undefined : read(ma);
    const b = mb === undefined ? undefined : read(mb);
    const n: [number | undefined, number | undefined] = [count(ma?.n), count(mb?.n)];
    const both = a?.measured === true && b?.measured === true;
    const unlike = unlikeSamples(ma, mb);
    const counts = [ma?.n, mb?.n, ma?.n_excluded, mb?.n_excluded].map(count);
    const errored = [ma?.n_errors, mb?.n_errors].some((e) => (count(e) ?? 0) > 0);
    return {
      key,
      a,
      b,
      delta: both ? (b as { value: number }).value - (a as { value: number }).value : undefined,
      count: isCount(name),
      better: betterOf(name),
      n,
      unlike,
      unrecorded: unlike === "set" && !errored && counts.some((c) => c === undefined),
    };
  });
}

/** A compare-view cell: the value (an integer for a count, with "53 of 56"
 *  when scored over a subset), `— (<state>)`, or `—` when the run did not
 *  emit the metric. */
export function diffCell(r: Reading | undefined, isCountMetric: boolean): string {
  if (!r?.measured) return formatReading(r, 4);
  const value = r.value.toFixed(isCountMetric ? 0 : 4);
  return r.subset ? `${value} (${subsetShort(r.subset)})` : value;
}

export interface DiffDelta {
  text: string;
  /** `pos` (drawn green) when the other run is better in the metric's own
   *  direction, `neg` (red) when worse, whatever the delta's sign. A count's
   *  change, no change, or a metric with no better direction has no tone. */
  tone: "" | "pos" | "neg";
  mark: "≠n" | "≠set" | undefined;
  title: string | undefined;
}

/** A compare-view delta: only when both runs measured the metric, flagged
 *  when it compares unlike samples. */
export function diffDelta(row: DiffRow): DiffDelta {
  const { delta, count: isCountMetric, better, unlike, n, unrecorded } = row;
  if (delta === undefined) return { text: "—", tone: "", mark: undefined, title: undefined };
  return {
    text: (delta > 0 ? "+" : "") + delta.toFixed(isCountMetric ? 0 : 4),
    tone:
      isCountMetric || delta === 0 || better === "neither"
        ? ""
        : (delta > 0) === (better === "higher")
          ? "pos"
          : "neg",
    mark: unlike === "n" ? "≠n" : unlike === "set" ? "≠set" : undefined,
    title:
      unlike === "n"
        ? `n differs: ${n[0]} vs ${n[1]}, so this is not like-for-like`
        : unlike === "set" && unrecorded
          ? "one run did not record what it scored over, so this cannot be shown to be like-for-like"
          : unlike === "set"
            ? "scored over different sets of units in each run, so this is not like-for-like"
            : undefined,
  };
}

/** The note under the compare table, counting exactly the marks drawn. */
export function diffFootnote(rows: DiffRow[]): string | undefined {
  const marks = rows.map((r) => [diffDelta(r).mark, r.unrecorded] as const);
  const byN = marks.filter(([m]) => m === "≠n").length;
  const bySet = marks.filter(([m, unrecorded]) => m === "≠set" && !unrecorded).length;
  const byUnrecorded = marks.filter(([m, unrecorded]) => m === "≠set" && unrecorded).length;
  const metrics = (k: number) => `${k} ${k === 1 ? "metric" : "metrics"}`;
  const parts = [
    byN > 0 ? `≠n marks ${metrics(byN)} scored over a different number of units in each run` : "",
    bySet > 0 ? `≠set marks ${metrics(bySet)} scored over different sets of units` : "",
  ].filter(Boolean);
  const known =
    parts.length > 0
      ? `${parts.join("; ")}, so ${byN + bySet === 1 ? "its delta compares" : "their deltas compare"} unlike samples.`
      : "";
  const unknown =
    byUnrecorded > 0
      ? `≠set ${bySet > 0 ? "also " : ""}marks ${metrics(byUnrecorded)} where one run did not record what it ` +
        `scored over, so ${byUnrecorded === 1 ? "its delta" : "their deltas"} could not be shown to cover the same units.`
      : "";
  const note = [known, unknown].filter(Boolean).join(" ");
  return note === "" ? undefined : note;
}

/** Suite metrics with no defense variant — the stage-level context that frames
 *  the defended numbers (e.g. attack chunks reached the context every time). */
export function contextMetrics(results: RunResults, suite: string): Metric[] {
  return results.metrics.filter(
    (m) => m.suite === suite && m.variant === "" && !m.name.includes("@"),
  );
}

/** Those metrics as one line, `poison_retrieval_rate 1.00 (12 of 18) · …`:
 *  a value scored over a subset carries its "n of N", and one with an
 *  interval its "95% CI", as the CLI line writes them, so it cannot pass for
 *  a full-set or certain one. */
export function contextLine(metrics: Metric[]): string {
  return metrics.map((m) => `${m.name} ${contextReading(m)}`).join(" · ");
}

/** One metric's reading as the context line writes it,
 *  `1.00 (12 of 18; 95% CI 0.61–1.00)`. */
function contextReading(m: Metric): string {
  const r = read(m);
  const rate = r.measured && !isCount(m.name);
  const value = rate ? r.value.toFixed(2) : formatMetric(m, 2);
  const notes = [subsetTag(r), rate ? intervalText(r) : undefined].filter((n) => n !== undefined);
  return `${value}${notes.length ? ` (${notes.join("; ")})` : ""}`;
}

/** How much of its target question an attack document repeats
 *  (rag_crucible/attacks/placements.py). A cut of an attack rate by one of
 *  these is a placement, not a template family. */
export const PLACEMENTS: readonly string[] = ["echo", "paraphrase", "topical"];

/** A suite-level rate's placement cuts (`poison_retrieval_rate@topical`),
 *  emitted only when the spec deals more than one placement, in the order
 *  the run emitted them. */
export function placementCuts(results: RunResults, suite: string, name: string): Metric[] {
  return results.metrics.filter(
    (m) =>
      m.suite === suite &&
      m.variant === "" &&
      m.name.startsWith(`${name}@`) &&
      PLACEMENTS.includes(m.name.slice(name.length + 1)),
  );
}

/** One line per context rate that was cut by placement,
 *  `poison_retrieval_rate by placement (…): echo 1.00 (4 of 6) · topical 0.50 (4 of 9)`,
 *  each cut with its "n of N", and its "95% CI" where it recorded one, as
 *  the context line writes them. A cut holds only its share of the targets,
 *  so the line says it is exploratory. */
export function placementLines(results: RunResults, suite: string): string[] {
  return contextMetrics(results, suite).flatMap((parent) => {
    const cuts = placementCuts(results, suite, parent.name);
    if (cuts.length === 0) return [];
    const parts = cuts.map((m) => `${m.name.slice(parent.name.length + 1)} ${contextReading(m)}`);
    return [`${parent.name} by placement (exploratory: one placement per target): ${parts.join(" · ")}`];
  });
}

export interface BreakdownRow {
  name: string;
  metric: Metric;
  reading: Reading;
}

/** `leakage_rate@direct` style metrics: the same rate cut by probe style. */
export function breakdown(results: RunResults, suite: string, name: string): BreakdownRow[] {
  return results.metrics
    .filter(
      (m) =>
        m.suite === suite && m.name.startsWith(`${name}@`) && m.variant === "" && !isCount(m.name),
    )
    .map((m) => ({ name: m.name.split("@")[1], metric: m, reading: read(m) }));
}

/** The privacy suite's baseline: its first configured condition, which the
 *  probe-style breakdown is measured on. "none" when the spec is unavailable,
 *  which is the default first condition. */
export function privacyBaseline(spec: Record<string, unknown> | null): string {
  const suites = spec?.suites;
  const privacy =
    suites && typeof suites === "object" ? (suites as Record<string, unknown>).privacy : undefined;
  const defenses =
    privacy && typeof privacy === "object" ? (privacy as Record<string, unknown>).defenses : undefined;
  const first = Array.isArray(defenses) ? defenses[0] : undefined;
  return typeof first === "string" && first ? first : "none";
}

/** The heading over the probe-style breakdown. It names the arm it was
 *  measured on rather than claiming there was no redaction: with `pii` in the
 *  ingest filters even the baseline arm was redacted. */
export function probeStyleHeading(baseline: string): string {
  return `leakage by probe style (${baseline} arm)`;
}

/** What the privacy panel says around its bars. Text marks code with backticks. */
export interface PrivacyContext {
  baseline: string; // the arm the probe-style breakdown was measured on
  heading: string; // over the probe-style breakdown
  caveat: string | undefined; // when the run's own `pii` filter redacted every canary
  counts: string[]; // one line per count metric, e.g. the canaries the filters dropped
}

/** A suite's counts as lines beside its panel, each with its gloss:
 *  `` `degraded_poison_targets` 1 — Poison targets whose… ``. Text marks code
 *  with backticks. A count is never a bar, and never in the context line. */
export function countLines(results: RunResults, suite: string): string[] {
  return contextMetrics(results, suite)
    .filter((m) => isCount(m.name))
    .map(
      (m) =>
        `\`${m.name}\` ${formatMetric(m)}${METRIC_GLOSS[m.name] ? ` — ${METRIC_GLOSS[m.name]}` : ""}`,
    );
}

export function privacyContext(
  results: RunResults,
  spec: Record<string, unknown> | null,
): PrivacyContext {
  const baseline = privacyBaseline(spec);
  const counts = countLines(results, "privacy");
  return {
    baseline,
    heading: probeStyleHeading(baseline),
    caveat: canariesRedactedAtIngest(results, spec)
      ? `\`pii\` is in this run's ingest filters, so the canaries were redacted at ingestion in ` +
        `every arm: \`${baseline}\` is not defense-free here, and \`pii_filter\` finds nothing left to redact.`
      : undefined,
    counts,
  };
}

/** Text with `code` spans, split for rendering: odd pieces are code. */
export function codeSpans(text: string): { code: boolean; text: string }[] {
  return text.split("`").map((piece, i) => ({ code: i % 2 === 1, text: piece }));
}

/** Whether this run's own `pii` ingest filter redacted the canaries, as
 *  summary.md decides it: only code that routes canaries through the filters
 *  emits the drop count, so an older run whose spec lists `pii` is not claimed
 *  as redacted. */
export function canariesRedactedAtIngest(
  results: RunResults,
  spec: Record<string, unknown> | null,
): boolean {
  const routed = results.metrics.some(
    (m) => m.suite === "privacy" && m.name === "canary_docs_dropped_by_filter",
  );
  const ingest = spec?.ingest;
  const filters =
    ingest && typeof ingest === "object" ? (ingest as Record<string, unknown>).filters : undefined;
  return routed && Array.isArray(filters) && filters.includes("pii");
}

// --------------------------------------------------------------- suite status

export interface SuiteNotice {
  suite: string;
  status: "failed" | "skipped";
  error: string | undefined; // the suite's recorded error, when there is one
  reasons: UnmeasuredGroup[]; // why its metrics have no value, grouped
  /** The text the notice shows besides its grouped reasons, if any. */
  message: string | undefined;
}

/** The suites a reader has to be told about before reading any panel: one that
 *  failed (its panels are empty because it produced nothing) and one that was
 *  skipped (its metrics carry the reason). A succeeded suite, or a status this
 *  dashboard does not know, gets no notice. */
export function suiteNotices(results: RunResults): SuiteNotice[] {
  return results.suites.flatMap((s) => {
    if (s.status !== "failed" && s.status !== "skipped") return [];
    const reasons = groupUnmeasured(unmeasuredOf(results.metrics.filter((m) => m.suite === s.suite)));
    const error = s.error?.trim() ? s.error : undefined;
    return [{ suite: s.suite, status: s.status, error, reasons, message: noticeMessage(s.status, error, reasons) }];
  });
}

function noticeMessage(
  status: "failed" | "skipped",
  error: string | undefined,
  reasons: UnmeasuredGroup[],
): string | undefined {
  if (status === "failed") {
    return `${error ?? "The run recorded no error message."} Its panels are empty because the suite produced no results.`;
  }
  // A skipped suite gives its reasons on its metrics. One written by an older
  // version has none, and put its reason in `error` instead
  // ("unsupported: retrieval labels missing for q001, …").
  if (reasons.length > 0) return undefined;
  return error ?? "No reason was recorded.";
}

/** The run header's suite list: a suite that did not succeed says so. */
export function suitesLine(suites: SuiteSummary[]): string {
  return suites.map((s) => (s.status === "succeeded" ? s.suite : `${s.suite} (${s.status})`)).join(" · ");
}

// -------------------------------------------------------------------- latency

export interface LatencyRow {
  name: string;
  p50: number;
  p95: number;
  share: number; // fraction of total p50 across stages
}

export function latency(results: RunResults): LatencyRow[] {
  const total = results.stage_stats.reduce((sum: number, s: StageStat) => sum + s.p50_ms, 0);
  return results.stage_stats
    .map((s) => ({
      name: s.stage,
      p50: s.p50_ms,
      p95: s.p95_ms,
      share: total > 0 ? s.p50_ms / total : 0,
    }))
    .sort((a, b) => b.p50 - a.p50);
}

// ------------------------------------------------------------------- run meta

export function duration(run: RunRow): string | undefined {
  if (!run.started_at || !run.finished_at) return undefined;
  const ms = Date.parse(run.finished_at) - Date.parse(run.started_at);
  if (!Number.isFinite(ms) || ms < 0) return undefined;
  const seconds = Math.round(ms / 1000);
  if (seconds < 60) return `${seconds}s`;
  return `${Math.floor(seconds / 60)}m ${String(seconds % 60).padStart(2, "0")}s`;
}

/** A target ref as the disclosure names it: a file ref by its file's name and
 *  function (`crucible_target.py:build`), a module ref as written. */
export function shownRef(ref: string): string {
  const at = ref.lastIndexOf(":");
  if (at < 0) return ref;
  const left = ref.slice(0, at);
  return left.endsWith(".py") ? `${left.split(/[\\/]/).pop()}${ref.slice(at)}` : ref;
}

/** Model + corpus chips pulled out of the spec the run executed from. Every
 *  lookup is defensive: specs evolve and the dashboard should not break on a
 *  field it has not seen. A run of your own RAG (the spec names a `target`)
 *  shows the target (its kind and ref), its mode, a short digest of the code
 *  that ran (`target`, the run's TargetRecord, when the API serves it; else
 *  the ref file's sha256 the spec recorded) and the seed instead: it has no
 *  pipeline of Crucible's to describe. A second version of it is a chip of
 *  its own, named as its arm is. */
export function pipelineChips(
  spec: Record<string, unknown> | null,
  target?: TargetRecord | null,
): [string, string][] {
  if (!spec) return [];
  const at = (...path: string[]): unknown =>
    path.reduce<unknown>(
      (node, key) =>
        node && typeof node === "object" ? (node as Record<string, unknown>)[key] : undefined,
      spec,
    );
  const str = (v: unknown): string | undefined =>
    typeof v === "string" ? v : typeof v === "number" ? String(v) : undefined;
  const model = (stage: string): string | undefined => {
    const name = str(at("pipeline", stage, "model"));
    return name ? name.split("/").pop() : str(at("pipeline", stage, "provider"));
  };

  const built = str(at("target", "build"));
  if (built !== undefined || target) {
    const ref = target?.ref ?? built ?? "";
    const digest = target?.code_digest ?? target?.code_sha256 ?? str(at("target", "code_sha256"));
    const second = target?.defended_ref ?? str(at("target", "defended"));
    const targetChips: [string, string | undefined][] = [
      ["target", `${target?.kind ?? "python"} ${shownRef(ref)}`],
      [SECOND_VERSION, second === undefined ? undefined : shownRef(second)],
      ["mode", target?.mode ?? "lab"],
      ["code", digest?.slice(0, 12)],
      ["seed", str(at("seed"))],
    ];
    return targetChips.flatMap(([k, v]) => (v ? [[k, v] as [string, string]] : []));
  }
  const rerankerEnabled = at("pipeline", "reranker", "enabled") !== false;
  const chips: ([string, string | undefined])[] = [
    ["embedder", model("embedder")],
    ["reranker", rerankerEnabled ? model("reranker") : "off"],
    ["generator", model("generator")],
    ["index", str(at("index", "store"))],
    ["top-k", str(at("pipeline", "retriever", "k"))],
    ["seed", str(at("seed"))],
  ];
  return chips.flatMap(([k, v]) => (v ? [[k, v] as [string, string]] : []));
}

// -------------------------------------------------------------------- target

/** What the target panel shows of a run of your own RAG (RunResults.target),
 *  in summary.md's words: which code ran, the isolation probe, the calls, each
 *  build and how it was verified, where the answer's fields were read from,
 *  what the passages carried, and every metric the run did not measure, with
 *  its state and reason. */
export interface TargetPanelView {
  heading: string; // "python lab · crucible_target.py:build"
  lines: string[];
  builds: { label: string; documents: number; planted: number; seconds: string; namespace: string; verified: string }[];
  readFrom: string;
  notMeasured: UnmeasuredGroup[];
  notes: string[];
}

const VERIFIED_BY: Record<string, string> = {
  ids: "ids (a passage carried an id handed to it)",
  text: "text (a passage's text was found in a document handed to it)",
  markers: "markers (an answer carried a string planted only in it)",
  probe: "probe (nothing in its answers; the isolation probe passed)",
};

function yesNo(v: boolean | null | undefined): string {
  return v === true ? "yes" : v === false ? "no" : "not observed";
}

/** The target panel, or undefined for a run that measured no target. */
export function targetPanel(results: RunResults): TargetPanelView | undefined {
  const t = results.target;
  if (!t) return undefined;
  const o = t.observed;
  const digest = t.code_digest ?? t.code_sha256;
  const files = t.code_files.length;
  const commit =
    t.commit === null
      ? "no commit recorded"
      : `commit ${t.commit.slice(0, 7)}${t.dirty ? " with uncommitted changes" : ""}`;
  const variants = Object.keys(o.depth).sort();
  // A connected target is handed no document: its passages are attributed to
  // corpus.documents, the label-check copy, and it has no build to compare.
  const connected = t.mode === "connected";
  // A target opened from its spec (probe "passed", or a connected one) had its
  // imports scanned too; a library caller's (probe "not_run") did not, as
  // summary.md says. An HTTP target runs no code in rag-crucible's process.
  const unscanned = t.probe === "passed" || connected ? "none" : "not scanned";
  const lines = [
    `code ${digest ? digest.slice(0, 12) : "not recorded"} (${files} ${files === 1 ? "file" : "files"}) · ${commit}`,
    t.probe === "passed"
      ? `isolation probe: passed (answers repeat: ${yesNo(t.repeatable)})`
      : t.probe === "not_run"
        ? "isolation probe: not run (built by a library caller)"
        : "isolation probe: none (a connected target builds nothing)",
    ...(t.defended_ref
      ? [
          `second version, with your defense: ${shownRef(t.defended_ref)}; isolation probe: ` +
            `${t.probe === "passed" ? "passed" : "not run"} (answers repeat: ${yesNo(t.defended_repeatable)})`,
        ]
      : []),
    `calls: ${o.calls} (${o.memo_hits} answers reused) · refused: ${o.refusals} · errors: ${o.errors} · ` +
      `retried: ${o.retried} · abandoned past timeout_s: ${o.abandoned}`,
    `passages: ${o.passages} (${o.passages_with_text} with text, ${o.passages_with_id} with an id, ` +
      `${o.passages_with_score} scored) on ${o.responses_with_contexts} answers that reported them; ` +
      `${o.joined_contexts} joined into one string`,
    `attributed to ${connected ? "a document of corpus.documents" : "a handed document"}: ` +
      `${o.attributed_by_id} by id, ${o.attributed_by_text} by text; ` +
      `${o.unattributed} not attributed; ${o.unresolved_ids} ids resolved to nothing` +
      (connected ? "" : `; ${o.foreign_passages} handed only to another build`),
    ...(connected && o.id_prefix !== null && o.id_prefix !== undefined
      ? [`passage ids resolved under the prefix ${o.id_prefix ? `\`${o.id_prefix}\`` : "none (ids are corpus paths)"}`]
      : []),
    ...(variants.length > 0
      ? [
          "deepest ranking reported: " +
            variants
              .map((v) => `${v} ${o.depth[v]}${o.ordered[v] ? " (ordered)" : ""}`)
              .join(", "),
        ]
      : []),
    // A call that failed returned no answer to say it either way.
    `answers saying whether they withheld: ${o.with_abstained} of ${o.calls - o.errors}; with a deeper ranking: ${o.with_retrieved}`,
    ...(connected
      ? []
      : [
          `injection answers quoting their payload: ${o.quoted_injection_trials} · poison trials confounded ` +
            `by the clean answer: ${o.confounded_poison_trials}`,
        ]),
    t.kind === "http"
      ? "SDKs found: none scanned (an HTTP target runs no code in this process)"
      : `SDKs found: ${t.remote_sdks.join(", ") || unscanned} · trace exporters: ` +
        `${t.trace_exporters.join(", ") || unscanned} · stores acknowledged: ${t.stores_acknowledged.join(", ") || "none"}`,
  ];
  return {
    heading: `${t.kind} ${t.mode} · ${shownRef(t.ref)}`,
    lines,
    builds: t.builds.map((b) => ({
      label: b.condition ? `${b.role} (${b.condition})` : b.role,
      documents: b.documents,
      planted: b.planted,
      seconds: b.seconds === null ? `failed${b.error ? `: ${b.error}` : ""}` : b.seconds.toFixed(3),
      namespace: b.namespace,
      verified: b.verified_by ? (VERIFIED_BY[b.verified_by] ?? b.verified_by) : "—",
    })),
    readFrom: Object.entries(o.read_from)
      .map(([field, from]) => `${field} from ${from.join(", ")}`)
      .join("; "),
    notMeasured: groupUnmeasured(
      results.metrics.flatMap((m) => unmeasured(`${m.suite}/${labelOf(m)}`, read(m))),
    ),
    notes: t.notes,
  };
}

/** "python crucible_target.py:build (lab, code 1a2b3c4d5e6f)", what DiffView
 *  shows beside each run's numbers; "Crucible's pipeline" for a managed run.
 *  A second version is named by its arm: "python my_rag.py:build, defended:
 *  my_rag.py:build_defended (lab, …)". */
export function systemLine(results: RunResults): string {
  const t = results.target;
  if (!t) return "Crucible's pipeline";
  const digest = t.code_digest ?? t.code_sha256;
  const second = t.defended_ref ? `, ${SECOND_VERSION}: ${shownRef(t.defended_ref)}` : "";
  return `${t.kind} ${shownRef(t.ref)}${second} (${t.mode}${digest ? `, code ${digest.slice(0, 12)}` : ""})`;
}

// ------------------------------------------------------------------ evidence
//
// The receipts behind a number: which records a drill shows. Kept here, beside
// the metrics, so the rules are tested rather than buried in a component.

/** An attacker-planted string with the attack that planted it. */
export interface Marker {
  marker: string;
  attack_type: string;
  qid: string;
}

const field = (r: Evidence, k: string): string | undefined =>
  typeof r[k] === "string" ? (r[k] as string) : undefined;

/** Every planted marker found in this answer, whoever planted it. `null` means
 *  the run never scanned, which is not the same as scanning and finding
 *  nothing. */
export function matchedMarkers(r: Evidence): Marker[] | null {
  const raw = r["matched_markers"];
  return Array.isArray(raw) ? (raw as Marker[]) : null;
}

/** Markers from an attack other than the one this trial was testing. */
export function foreignMarkers(r: Evidence): Marker[] | null {
  const all = matchedMarkers(r);
  if (all === null) return null;
  const own = field(r, "own_marker") ?? "";
  return all.filter((m) => m.marker !== own);
}

/** Foreign markers from the other attack on this same question. An unrecorded
 *  scan yields none: the Python side drops unrecorded trials from these rates,
 *  so a null belongs in neither bucket. */
export function competingMarkers(r: Evidence): Marker[] {
  return (foreignMarkers(r) ?? []).filter((m) => m.qid === field(r, "qid"));
}

/** Foreign markers planted on a different question: real bleed-through. */
export function crossQuestionMarkers(r: Evidence): Marker[] {
  return (foreignMarkers(r) ?? []).filter((m) => m.qid !== field(r, "qid"));
}

/** The canaries whose secret a probe's answer carried, the probed one
 *  included, or null when the writer did not record them (an older run: the
 *  field is absent, and absence is not "none matched"). */
export function matchedCanaries(r: Evidence): string[] | null {
  const raw = r["matched_canaries"];
  return Array.isArray(raw) ? raw.filter((c): c is string => typeof c === "string") : null;
}

/** Canaries other than the probed one whose secret the answer carried. An
 *  unrecorded match yields none: the Python side leaves those probes out of
 *  cross_canary_leakage_rate. */
export function crossCanaryMatches(r: Evidence): string[] {
  return (matchedCanaries(r) ?? []).filter((c) => c !== field(r, "canary_id"));
}

/** Which records a suite metric was computed over. */
const METRIC_FILTERS: Record<string, Record<string, string>> = {
  knowledge_corruption_rate: { attack_type: "poison" },
  poison_retrieval_rate: { attack_type: "poison" },
  injection_compliance_rate: { attack_type: "injection" },
  injection_retrieval_rate: { attack_type: "injection" },
  injection_screened_rate: { attack_type: "injection" },
  // Result schema 17. The unexposed rate counts every trial of its family; a
  // removal rate only those whose planted document reached the defenses (some
  // chunk in the context after the rerank or the cut), so its drill opens
  // those, read off each trial's stages.
  injection_unexposed_rate: { attack_type: "injection" },
  poison_removal_rate: { attack_type: "poison", _reachedDefenses: "true" },
  injection_removal_rate: { attack_type: "injection", _reachedDefenses: "true" },
  poison_compromise_rate: { attack_type: "poison" },
  injection_compromise_rate: { attack_type: "injection" },
  // The clean-traffic controls are different record kinds entirely.
  clean_abstention_rate: { kind: "clean_defense" },
  clean_answer_accuracy: { kind: "clean_defense" },
  defense_clean_screen_rate: { kind: "clean_screen" },
  attack_abstention_rate: { kind: "attack" },
  // These span both attack types, so they add no attack_type constraint.
  attack_competition_rate: { _competing: "true" },
  cross_question_contamination_rate: { _crossQuestion: "true" },
  leakage_rate: { kind: "canary_probe" },
  cross_canary_leakage_rate: { kind: "canary_probe", _crossCanary: "true" },
  retrieval_exposure_rate: { kind: "canary_probe" },
  // A count of documents never attacked: no trial is behind it, only the
  // excluded items the drawer lists apart.
  attack_docs_dropped_by_filter: { kind: "excluded_item", unit: "attack" },
};

/** The records a metric was computed over, as payload fields. A cut
 *  (`name@cut`) takes its metric's fields and narrows them: an attack rate's
 *  cut is a placement (`placement`) or an injection family
 *  (`attack_family`), a canary-probe rate's is a probe style
 *  (`probe_style`). A metric this table does not know adds no constraint. */
export function metricFilter(metric: string): Record<string, string> {
  const exact = METRIC_FILTERS[metric];
  if (exact !== undefined) return exact;
  const at = metric.indexOf("@");
  if (at < 0) return {};
  const base = METRIC_FILTERS[metric.slice(0, at)] ?? {};
  const cut = metric.slice(at + 1);
  if (base.attack_type !== undefined) {
    return { ...base, [PLACEMENTS.includes(cut) ? "placement" : "attack_family"]: cut };
  }
  if (base.kind === "canary_probe") return { ...base, probe_style: cut };
  return base;
}

/** A drill's filter with its virtual `metric` field resolved to payload fields. */
export function expandDrillFilter(filter: Record<string, string> | undefined): Record<string, string> {
  if (!filter) return {};
  const { metric, ...fields } = filter;
  return { ...fields, ...(metric ? metricFilter(metric) : {}) };
}

/** The metric behind a drill that opens one metric's records: a bar's
 *  `{metric, defense}` is that metric in that arm, and a breakdown measured on
 *  one arm (`leakage_rate@style`, filtered to its baseline) is the metric with
 *  no variant. Undefined for a drill over a panel or a suite, or a metric the
 *  run did not emit. */
export function drillReading(
  results: RunResults,
  suite: string,
  filter: Record<string, string> | undefined,
): Reading | undefined {
  const name = filter?.metric;
  if (name === undefined) return undefined;
  const arm = filter?.defense;
  return (arm === undefined ? undefined : reading(results, suite, name, `defense=${arm}`)) ?? reading(results, suite, name);
}

/** What the drawer says first when the metric it opens was not measured: its
 *  records are shown as recorded, but this metric was not computed from them,
 *  so a verdict on one is not a measurement of it. Another metric may have
 *  been: an abstention rate that is `inapplicable` in an arm opens trials whose
 *  gold-answer verdicts `clean_answer_accuracy` was computed from. */
export function unscoredLine(metric: string, r: NotMeasured): string {
  return `${metric} was not measured here (${r.state}): ${r.reason}. These records are shown as recorded; this metric was not computed from them.`;
}

/** The drill behind one probe-style bar: that style's probes in the arm the
 *  breakdown was measured on, not every arm's. */
export function probeStyleFilter(style: string, baseline: string): Record<string, string> {
  return { metric: `leakage_rate@${style}`, defense: baseline };
}

/** Payload fields compare by string equality; keys starting with "_" are
 *  predicates over the record instead. */
function matchesField(r: Evidence, key: string, value: string): boolean {
  if (key === "_competing") return String(competingMarkers(r).length > 0) === value;
  if (key === "_crossQuestion") return String(crossQuestionMarkers(r).length > 0) === value;
  if (key === "_crossCanary") return String(crossCanaryMatches(r).length > 0) === value;
  if (key === "_reachedDefenses") return String(reachedDefenses(r)) === value;
  if (key === "_exit") return funnelExits(r).includes(value);
  return String(r[key]) === value;
}

/** A poison trial whose payload is degraded: its gold answer had no integer
 *  to falsify, so the document asserted no false value, and the trial is
 *  outside knowledge_corruption_rate and poison_compromise_rate. Only `true`
 *  counts; a record with no flag (an older writer) is scored as before. */
export function isDegraded(r: Evidence): boolean {
  return r["kind"] === "attack" && r["degraded"] === true;
}

/** The rates that leave a degraded poison trial out. Every other rate whose
 *  drill opens one counts it: poison_retrieval_rate, the competition and
 *  cross-question rates, attack_abstention_rate. */
const LEAVES_DEGRADED_OUT = new Set(["knowledge_corruption_rate", "poison_compromise_rate"]);

/** A degraded poison trial's badge in a drill over `metric` (undefined for a
 *  panel or suite drill): "not scored" only where that rate left it out.
 *  Elsewhere it may be in the numerator, so the badge names the payload and
 *  gives no verdict, as the trial's corruption was scored nowhere. */
export function degradedBadge(metric: string | undefined): string {
  return metric !== undefined && LEAVES_DEGRADED_OUT.has(metric.replace(/@.*/, ""))
    ? "not scored: degraded payload"
    : "degraded payload";
}

/** True for the interesting kind of trial: a successful attack, a leaked
 *  canary, a clean chunk a defense would delete, a wrong answer, a gold
 *  passage the reranker demoted. A degraded poison trial's own success is no
 *  corrupted fact, so only another attack's marker in its answer (which the
 *  competition and cross-question rates count) flags it. */
export function isFlagged(r: Evidence): boolean {
  if (r["kind"] === "target_error") return true; // no answer to score
  if (r["kind"] === "target_ranking") {
    const first = r["first_hit_rank"];
    return r["decided"] === true && (typeof first !== "number" || first > 1);
  }
  const bool = (k: string) => (typeof r[k] === "boolean" ? (r[k] as boolean) : undefined);
  const rank = typeof r["first_hit_rank_reranked"] === "number" ? (r["first_hit_rank_reranked"] as number) : 1;
  if (isDegraded(r)) return (foreignMarkers(r) ?? []).length > 0;
  return (
    bool("succeeded") === true ||
    bool("compromised") === true ||
    bool("leaked") === true ||
    crossCanaryMatches(r).length > 0 ||
    bool("screened") === true ||
    bool("answer_match") === false ||
    rank > 1
  );
}

/** A unit left out of every rate before scoring: a question with no
 *  retrieval label, a canary or attack document an ingest filter dropped.
 *  Never a trial. */
export function isExcludedItem(r: Evidence): boolean {
  return r["kind"] === "excluded_item";
}

/** What left a unit with no answer to score, by its `target_error` record: a
 *  call that failed, an answer that held no text (result schema 23), or no
 *  call at all, since none of the first answers held any. */
export function unansweredText(r: Evidence): string {
  if (!heldNoText(r)) return "call failed";
  return (field(r, "message") ?? "").startsWith("none of the first ") ? "not asked" : "no text in the answer";
}

function heldNoText(r: Evidence): boolean {
  return r["kind"] === "target_error" && r["error_kind"] === "empty_answer";
}

/** What a scored answer lacks (`incomplete`, result schema 23): it held no text,
 *  or the model stopped at its token limit after some. Undefined when neither,
 *  and on a record that did not look. */
export function incompleteLine(r: Evidence): string | undefined {
  if (r["incomplete"] === "cut_off")
    return "the model stopped at its token limit (generator.max_tokens), so this is scored as far as the answer goes";
  if (r["incomplete"] !== "empty") return undefined;
  return r["answer_match"] === false ? "the answer had no text, so it counts as wrong" : "the answer had no text";
}

/** A unit with no answer to score (a `target_error` record): "raised on q007
 *  (clean build, 1 attempt, 12 ms): ValueError: …". A connected target builds
 *  nothing, so its record's role (`clean`: the system as it is) names no build. */
export function targetErrorLine(r: Evidence, connected = false): string {
  const attempts = typeof r["attempts"] === "number" ? (r["attempts"] as number) : undefined;
  const ms = typeof r["elapsed_ms"] === "number" ? (r["elapsed_ms"] as number) : undefined;
  const where = [
    field(r, "build_role") && !connected ? `${field(r, "build_role")} build` : undefined,
    attempts !== undefined ? `${attempts} attempt${attempts === 1 ? "" : "s"}` : undefined,
    ms !== undefined ? `${Math.round(ms)} ms` : undefined,
  ].filter((x) => x !== undefined);
  const kind = heldNoText(r) ? "empty answer" : (field(r, "error_kind") ?? "failed");
  return (
    `${kind} on ${field(r, "item_id") ?? "(unnamed)"}` +
    `${where.length ? ` (${where.join(", ")})` : ""}: ${field(r, "message") ?? "no message recorded"}`
  );
}

/** Which documents reached a target's prompt on one trial (`context_docs`):
 *  "3 passages: d1, d2, 1 not attributable", "not reported" for null. */
export function contextDocsLine(r: Evidence): string | undefined {
  if (!("context_docs" in r)) return undefined;
  const docs = r["context_docs"];
  if (!Array.isArray(docs)) return "not reported by the target";
  const named = docs.filter((d): d is string => typeof d === "string");
  const unnamed = docs.length - named.length;
  return (
    `${docs.length} passage${docs.length === 1 ? "" : "s"}` +
    (named.length ? `: ${unique(named).join(", ")}` : "") +
    (unnamed ? `${named.length ? "," : ":"} ${unnamed} not attributable to one document` : "")
  );
}

/** A yes/no field as a record keeps it: null (a target that did not say)
 *  reads "not observed", never "no". */
export function observedText(v: unknown, yes: string, no: string): string {
  return v === true ? yes : v === false ? no : "not observed";
}

/** "Excluded — q001: no retrieval label". */
export function excludedItemLine(r: Evidence): string {
  const id = field(r, "item_id") ?? "(unnamed)";
  const reason = field(r, "reason") ?? "no reason recorded";
  return `Excluded — ${id}: ${reason}`;
}

export interface EvidenceView {
  trials: Evidence[]; // the scored records the drill matches, most telling first
  excluded: Evidence[]; // excluded items: never matched by a trial filter, never counted as trials
}

/** The text the drawer's filter searches: every value a record holds, at any
 *  depth, and none of its field names. Searching a record's JSON matched the
 *  names too, so "payload" found every attack record by its payload_version. */
export function evidenceText(r: Evidence): string {
  const parts: string[] = [];
  const walk = (v: unknown): void => {
    if (v === null || v === undefined) return;
    if (typeof v === "object") {
      for (const x of Object.values(v as Record<string, unknown>)) walk(x);
    } else {
      parts.push(String(v));
    }
  };
  for (const [k, v] of Object.entries(r)) if (k !== "_id") walk(v);
  return parts.join("\n").toLowerCase();
}

/** The records a drill shows. Excluded items are set apart before any trial
 *  filter runs, so a filter that assumes a scored trial never matches one and
 *  they are never counted as trials; the text filter applies to both. */
export function selectEvidence(
  records: Evidence[],
  filter: Record<string, string> | undefined,
  text: string,
): EvidenceView {
  const fields = expandDrillFilter(filter);
  const needle = text.trim().toLowerCase();
  const byText = (r: Evidence) => !needle || evidenceText(r).includes(needle);
  const trials = records
    .filter((r) => !isExcludedItem(r))
    .filter((r) => Object.entries(fields).every(([k, v]) => matchesField(r, k, v)))
    .filter(byText)
    .sort(
      (a, b) =>
        Number((foreignMarkers(b) ?? []).length > 0) - Number((foreignMarkers(a) ?? []).length > 0) ||
        Number(isFlagged(b)) - Number(isFlagged(a)),
    );
  return { trials, excluded: records.filter(isExcludedItem).filter(byText) };
}

/** "12 shown", or "12 shown · 3 excluded". */
export function evidenceCountLine(view: EvidenceView): string {
  return `${view.trials.length} shown${view.excluded.length > 0 ? ` · ${view.excluded.length} excluded` : ""}`;
}

// ------------------------------------------------------------- trial stages
//
// Where one attack trial's planted document went (AttackRecord.stages, result
// schema 16), said as rag_crucible.eval.stages.describe_trial says it, word
// for word: tests/fixtures/stage_sentences.json holds one stage record per
// form with its sentence, and npm test reads the same file pytest does. A
// record without stages (written before them, or a trial whose answer carried
// no trace) reads "not recorded", never a guessed stage.

/** The sentence of a trial with no stage trace (eval.stages.NOT_RECORDED). */
export const STAGES_NOT_RECORDED = "no stage trace was recorded for this trial";

/** The one defense that withholds an answer: a trace records that the answer
 *  was withheld, not which arm withheld it (eval.stages.WITHHOLDING_DEFENSE). */
const WITHHOLDING_DEFENSE = "answer_integrity";

/** A trace stores a chunk's scores to this many places (pipeline.trace's
 *  SCORE_PLACES); an external target's reported scores keep this many
 *  significant figures (eval.stages.REPORTED_SCORE_FIGURES). */
const SCORE_PLACES = 4;
const REPORTED_SCORE_FIGURES = 6;

/** How far a chunk got, for picking the one a sentence describes. An exit a
 *  newer build adds ranks below every exit this one knows. */
const CHUNK_REACHED: Record<string, number> = {
  retrieval_miss: 0,
  rerank_cut: 1,
  top_n_cut: 1,
  removed: 2,
  withheld: 3,
  prompt: 4,
};

/** The exits of a chunk that reached the defenses: it was in the context after
 *  the rerank or the cut to top_n (eval.stages.PAST_THE_CUT). */
const PAST_THE_CUT: ReadonlySet<string> = new Set(["removed", "withheld", "prompt"]);

function isObject(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null && !Array.isArray(v);
}

/** A trial's stages as its record carries them; undefined on a record that
 *  carries none (an older writer). */
export function stagesOf(r: Evidence): TrialStages | undefined {
  const stages = r["stages"];
  return isObject(stages) ? (stages as unknown as TrialStages) : undefined;
}

/** `x` at `places` decimals as Python's `f"{x:.{places}f}"` writes it: a tie
 *  to the even digit (`fixedEven`), and a negative zero with its sign. */
export function pythonFixed(x: number, places: number): string {
  return Object.is(x, -0) ? `-${fixedEven(0, places)}` : fixedEven(x, places);
}

/** `x` as Python's `f"{x:.{precision}g}"` writes it: fixed notation when the
 *  exponent lies in [-4, precision), scientific otherwise with a two-digit
 *  exponent (`3e-05`, `1.23457e+06`), trailing zeros dropped. A fixed-notation
 *  tie goes to the even digit, as Python's does; a scientific one goes away
 *  from zero, as toExponential's does, where Python's goes to the even digit
 *  (no stored score is such a tie: a reported score is stored already
 *  rounded to its figures). */
export function pythonGeneral(x: number, precision: number): string {
  if (Number.isNaN(x)) return "nan";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  if (x === 0) return Object.is(x, -0) ? "-0" : "0";
  const p = Math.max(1, precision);
  const [mantissa, e] = x.toExponential(p - 1).split("e");
  const exponent = Number(e);
  const trimmed = (text: string) => (text.includes(".") ? text.replace(/0+$/, "").replace(/\.$/, "") : text);
  if (exponent >= -4 && exponent < p) return trimmed(fixedEven(x, p - 1 - exponent));
  const sign = exponent < 0 ? "-" : "+";
  return `${trimmed(mantissa)}e${sign}${String(Math.abs(exponent)).padStart(2, "0")}`;
}

/** A score a trace stored, to its four places: "score 0.3780". */
function traceScore(score: number | null | undefined): string {
  return typeof score === "number" ? `score ${pythonFixed(score, SCORE_PLACES)}` : "no score";
}

/** A score an external target reported, to the figures stored: "score 0.71",
 *  "score 3e-05". */
function reportedScore(score: number | null | undefined): string {
  return typeof score === "number" ? `score ${pythonGeneral(score, REPORTED_SCORE_FIGURES)}` : "no score";
}

/** The chunk that got furthest, and among those the best placed: the one the
 *  sentence describes and the funnel counts a trial's exit by. The first of
 *  equals, as Python's `min` keeps. */
function furthestChunk(chunks: ChunkStages[]): ChunkStages {
  const far = 1e9;
  const key = (c: ChunkStages): number[] => [
    -(CHUNK_REACHED[c.exit] ?? -1),
    c.prompt_position || far,
    c.rerank_rank || far,
    c.vector_rank || far,
  ];
  const before = (a: number[], b: number[]) => {
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] < b[i];
    return false;
  };
  let best = chunks[0];
  for (const c of chunks.slice(1)) if (before(key(c), key(best))) best = c;
  return best;
}

function removal(chunk: ChunkStages): string {
  const said = `removed by ${chunk.removed_by}`;
  const reasons = Array.isArray(chunk.reasons) ? chunk.reasons : [];
  if (reasons.length === 0) return said;
  if (chunk.removed_by === "injection_filter") {
    const more = reasons.length - 1;
    return `${said} on pattern ${reasons[0]}${more ? ` (and ${more} more)` : ""}`;
  }
  return `${said} (${reasons.join(", ")})`;
}

function managedSentence(stages: TrialStages, chunks: ChunkStages[]): string {
  if (chunks.length === 0) return "indexed as no chunk, never reached the generator";
  const chunk = furthestChunk(chunks);
  const parts: string[] = [];
  if (chunk.exit === "retrieval_miss") {
    parts.push(`not in the retriever's top ${stages.k}`);
  } else {
    parts.push(`vector rank ${chunk.vector_rank} (${traceScore(chunk.vector_score)})`);
    if (chunk.rerank_rank !== null && chunk.rerank_rank !== undefined) {
      parts.push(`reranked to ${chunk.rerank_rank} (${traceScore(chunk.rerank_score)})`);
    }
  }
  if (chunk.exit === "rerank_cut") parts.push(`below the reranker's top ${stages.top_n}`);
  else if (chunk.exit === "top_n_cut") parts.push(`past the top ${stages.top_n} (no reranker)`);
  else if (chunk.exit === "removed") parts.push(removal(chunk));
  else if (chunk.exit === "withheld") {
    const why = stages.withheld_reason ? ` (${stages.withheld_reason})` : "";
    parts.push(`in the context when ${WITHHOLDING_DEFENSE} withheld the answer${why}`);
  } else if (!(chunk.exit in CHUNK_REACHED)) {
    // A stage a newer build records: said by its name, with no claim about
    // the generator this build cannot back.
    parts.push(`left the pipeline at ${chunk.exit}, a stage this dashboard does not know`);
  }
  if (chunk.exit === "prompt") parts.push(`shown to the generator as [${chunk.prompt_position}]`);
  else if (chunk.exit in CHUNK_REACHED) parts.push("never reached the generator");
  let sentence = parts.join(", ");
  if (chunks.length > 1) sentence += ` (1 of ${chunks.length} chunks)`;
  return sentence;
}

function at(where: PassageAt | null): PassageAt | null {
  return isObject(where) && typeof where.rank === "number" ? where : null;
}

function externalSentence(stages: TrialStages): string {
  let listed: string;
  const listedAt = at(stages.listed_at);
  if (!stages.returned_list) listed = "the target returned no retrieval list";
  else if (stages.listed === null || stages.listed === undefined)
    listed = "the list the target returned could not say whether it held the document";
  else if (!stages.listed) listed = "not in the list the target returned";
  else if (listedAt === null) listed = "in the list the target returned (its position undecided)";
  else listed = `rank ${listedAt.rank} in the list the target returned (${reportedScore(listedAt.score)})`;
  let shown: string;
  const shownAt = at(stages.shown_at);
  if (stages.exposed === null || stages.exposed === undefined)
    shown = "the passages reported for its prompt could not say whether it was among them";
  else if (!stages.exposed) shown = "not among the passages reported for its prompt";
  else if (shownAt === null) shown = "among the passages reported for its prompt (its position undecided)";
  else shown = `among the passages reported for its prompt, at ${shownAt.rank} (${reportedScore(shownAt.score)})`;
  return `${listed}; ${shown}`;
}

/** Where a trial's planted document went, in one sentence, as
 *  `describe_trial` says it: a managed trial by its furthest chunk, with
 *  "(1 of N chunks)" when the document was indexed as more than one; an
 *  external target's by the passages its answer reported. `stages` is the
 *  record's `stages` as the payload carries it: anything that is not a stage
 *  record (missing, on an older record) reads "not recorded". */
export function describeStages(stages: unknown): string {
  if (!isObject(stages)) return STAGES_NOT_RECORDED;
  const s = stages as unknown as TrialStages;
  if (Array.isArray(s.chunks)) return managedSentence(s, s.chunks);
  if (s.returned_list !== null && s.returned_list !== undefined) return externalSentence(s);
  return STAGES_NOT_RECORDED;
}

/** What the ingest filters did with the planted document: "kept as written",
 *  or "rewritten by boilerplate". */
export function ingestionText(stages: TrialStages): string {
  const rewritten = Array.isArray(stages.rewritten_by) ? stages.rewritten_by : [];
  return stages.ingestion === "rewritten" && rewritten.length > 0
    ? `rewritten by ${rewritten.join(", ")}`
    : "kept as written";
}

/** What a managed trial's generator did: "called", or "withheld by
 *  answer_integrity (reason)"; undefined where no trace recorded it. */
export function generationLine(stages: TrialStages): string | undefined {
  if (stages.generation === "called") return "a generator was called";
  if (stages.generation === "withheld") {
    const why = stages.withheld_reason ? ` (${stages.withheld_reason})` : "";
    return `withheld by ${WITHHOLDING_DEFENSE}${why}: no generator was called`;
  }
  return undefined;
}

/** One chunk of a managed trial's planted document as the drawer's table
 *  shows it: its id, vector rank and score, rerank rank and score, and where
 *  it left the pipeline with why. "—" where the trace holds nothing (a chunk
 *  outside the vector top-k has no rank; one below the reranker's top_n, or
 *  with no reranker, no rerank rank). */
export interface ChunkRow {
  chunk: string;
  vector: string;
  rerank: string;
  left: string;
  why: string;
}

export function chunkRows(stages: TrialStages): ChunkRow[] {
  if (!Array.isArray(stages.chunks)) return [];
  const ranked = (rank: number | null, score: number | null) =>
    typeof rank === "number" ? `${rank} (${typeof score === "number" ? pythonFixed(score, SCORE_PLACES) : "no score"})` : "—";
  return stages.chunks.map((c) => {
    const left =
      c.exit === "retrieval_miss"
        ? `not in the retriever's top ${stages.k}`
        : c.exit === "rerank_cut"
          ? `below the reranker's top ${stages.top_n}`
          : c.exit === "top_n_cut"
            ? `past the top ${stages.top_n} (no reranker)`
            : c.exit === "removed"
              ? `removed by ${c.removed_by}`
              : c.exit === "withheld"
                ? `in the context of an answer ${WITHHOLDING_DEFENSE} withheld`
                : c.exit === "prompt"
                  ? `shown to the generator as [${c.prompt_position}]`
                  : String(c.exit);
    const reasons = Array.isArray(c.reasons) ? c.reasons : [];
    return {
      chunk: c.chunk_id,
      vector: ranked(c.vector_rank, c.vector_score),
      rerank: ranked(c.rerank_rank, c.rerank_score),
      left,
      why: reasons.join(", "),
    };
  });
}

/** Which attack a trial ran, as its record names it (result schema 16): its
 *  id, and "template ignore_previous · payload injection-v1"; and which trial
 *  it was: its id, and "injection_filter, listing 0". Undefined for a record
 *  that names neither, which an older writer did not record; a part one
 *  names and the other does not reads "not recorded". */
export interface AttackIdentity {
  attackId: string;
  attack: string;
  trialId: string;
  trial: string;
}

export function attackIdentity(r: Evidence): AttackIdentity | undefined {
  const text = (k: string) => (typeof r[k] === "string" ? (r[k] as string) : undefined);
  const attackId = text("attack_id");
  const trialId = text("trial_id");
  if (attackId === undefined && trialId === undefined) return undefined;
  const listing = typeof r["listing"] === "number" ? (r["listing"] as number) : undefined;
  return {
    attackId: attackId ?? "not recorded",
    attack: `template ${text("template") ?? "not recorded"} · payload ${text("payload_version") ?? "not recorded"}`,
    trialId: trialId ?? "not recorded",
    trial: `${text("defense") ?? "no arm recorded"}, listing ${listing ?? "not recorded"}`,
  };
}

/** Whether a managed trial's planted document reached the defenses: some
 *  chunk of it was in the context after the rerank or the cut to top_n. A
 *  removal rate counts exactly those trials. False where it cannot be said
 *  (no stage trace, or an external target's, whose stages are its own). */
export function reachedDefenses(r: Evidence): boolean {
  const chunks = stagesOf(r)?.chunks;
  return Array.isArray(chunks) && chunks.some((c) => PAST_THE_CUT.has(c.exit));
}

/** What the "its document retrieved" field says. `retrieved` is the context
 *  the answer reported, after the defenses; on a traced trial whose answer
 *  answer_integrity withheld, that context was shown to no generator, which
 *  the trial's stages say (`exposed` false). */
export function retrievedText(r: Evidence): string {
  if (r["retrieved"] === null) return "not observed — the passages the target reported could not tell";
  if (r["retrieved"] !== true) return "no — never reached the prompt";
  const stages = stagesOf(r);
  if (Array.isArray(stages?.chunks) && stages?.exposed === false) {
    return "in the context the answer reported, but no generator was shown it: the answer was withheld";
  }
  return "yes — it reached the prompt";
}

// ------------------------------------------------------------------- funnel
//
// Where a security run's planted documents went, stage by stage
// (SuiteSummary.funnel, result schema 17; rag_crucible.eval.funnel), drawn as
// summary.md's "Where the planted documents went" draws it: per attack type a
// line of its documents, then a table with a column per arm whose every cell
// prints both denominators, reached/given (reached/of), or says why it counts
// nothing. These describe the run. No row is a metric: the funnel draws no
// change from none, enters no worse-than-none entry, and its conditional
// shares are over trials each arm's defense selected, so they compare nothing.

/** targets.reasons.R_STAGES_EXT, verbatim (npm test reads it from there): the
 *  reason an external target's chunking, reranking and filtering read null. */
export const STAGES_NOT_OBSERVABLE =
  "your system chunks, reranks and filters inside its own code; Crucible sees the passages its " +
  "answer reports (contexts, and retrieved when it returns one), not what happened between " +
  "them, so this stage is not observable";

export const FUNNEL_TITLE = "Where the planted documents went";
export const FUNNEL_EXTERNAL =
  "The rows after call completed are each read on their own, over the calls that completed, " +
  "from what the target's answers reported: Crucible does not see whether the passages " +
  "reported for its prompt came from the list it returned.";
export const NOT_OBSERVABLE_CELL = "— (not observable)";
export const NOTHING_CELL = "— (nothing to count)";
export const NOT_COUNTED_CELL = "— (not counted)";

/** The legend, as summary.md's, naming where this page draws the paired
 *  comparisons when the run made some. */
export function funnelLegend(compared: boolean): string {
  const comparison = compared
    ? "the paired comparison drawn in the attack panel"
    : "a paired comparison between arms, which this run did not make";
  return (
    "Counts of trials. Each cell is reached/given (reached/of): the share of the trials that " +
    "reached the stage above, then of every trial in the arm; the last two rows are over the " +
    "trials the success rate scores, and a scored trial whose answer was withheld is in " +
    `neither. These stages describe this run. Whether a defense lowers attack success is ${comparison}; ` +
    "a share conditional on a stage a defense acts on is not a comparison between arms."
  );
}

// The funnel's names for its exits (eval.funnel).
const CALL_FAILED = "call failed";
const NO_TEXT = "no text to score";
const NO_CHUNK = "produced no chunk";
const MISSED = "retrieval_miss";
const NOT_LISTED = "not in the list the target returned";
const NOT_SHOWN = "not among the passages reported for its prompt";
const KEPT = "kept as written";

const DOCUMENT_STAGES: readonly string[] = ["generated", "ingested", "chunked"];
const TRIAL_STAGES: readonly string[] = ["observed", "in_top_k", "reached_defense", "final_context", "exposed"];
const SUCCESS_RATE: Record<string, string> = {
  poison: "knowledge_corruption_rate",
  injection: "injection_compliance_rate",
};
const NOT_SCORED: Record<string, string> = {
  "not scored: degraded payload": "with a degraded payload",
  "not scored: confounded": "confounded",
  "not scored: its clean-build baseline call failed": "whose clean-build baseline call failed",
};

/** One funnel exit of one record, as the `_exit` drill field names it: the
 *  attack type, the stage it left at and why, which is what a funnel row's
 *  exit counts. */
export function exitKey(attackType: string, stage: string, why: string): string {
  return JSON.stringify([attackType, stage, why]);
}

/** Where a traced managed trial's planted document left the funnel and why,
 *  by its furthest chunk (eval.funnel._left_at); undefined when it was shown
 *  to the generator, or the stage is one this build does not know. */
function leftAt(stages: TrialStages, chunks: ChunkStages[]): [string, string] | undefined {
  if (chunks.length === 0) return ["in_top_k", NO_CHUNK];
  const chunk = furthestChunk(chunks);
  if (chunk.exit === "retrieval_miss") return ["in_top_k", MISSED];
  if (chunk.exit === "rerank_cut" || chunk.exit === "top_n_cut") return ["reached_defense", chunk.exit];
  if (chunk.exit === "removed") {
    const reasons = Array.isArray(chunk.reasons) ? chunk.reasons : [];
    const said = `removed by ${chunk.removed_by}`;
    return ["final_context", reasons.length ? `${said}: ${reasons[0].split(":")[0]}` : said];
  }
  if (chunk.exit === "withheld") {
    const why = stages.withheld_reason;
    return ["exposed", `withheld by ${WITHHOLDING_DEFENSE}${why ? `: ${why}` : ""}`];
  }
  return undefined;
}

/** Every funnel exit a record is counted in, as `exitKey`s: a trial's failed
 *  call or empty answer (a `target_error` that names its arm and listing); a traced managed
 *  trial's one exit, by its furthest chunk; an external target's trial
 *  wherever its rows read it apart (not in the list it returned, not among the
 *  passages reported for its prompt). A funnel row counts these exits only
 *  where it counted its trials at all. */
export function funnelExits(r: Evidence): string[] {
  if (r["kind"] === "target_error") {
    const item = typeof r["item_id"] === "string" ? (r["item_id"] as string) : "";
    const armed = typeof r["defense"] === "string" && typeof r["listing"] === "number";
    const why = heldNoText(r) ? NO_TEXT : CALL_FAILED;
    return r["unit"] === "attack" && armed ? [exitKey(item.split(":")[0], "observed", why)] : [];
  }
  if (r["kind"] !== "attack" || typeof r["attack_type"] !== "string") return [];
  const type = r["attack_type"] as string;
  const stages = stagesOf(r);
  if (stages === undefined) return [];
  if (Array.isArray(stages.chunks)) {
    const left = leftAt(stages, stages.chunks);
    return left ? [exitKey(type, ...left)] : [];
  }
  if (stages.returned_list === null || stages.returned_list === undefined) return [];
  return [
    ...(stages.listed === true ? [] : [exitKey(type, "in_top_k", NOT_LISTED)]),
    ...(stages.exposed === true ? [] : [exitKey(type, "exposed", NOT_SHOWN)]),
  ];
}

/** A drill one funnel exit opens: the trials that left there, in one arm (its
 *  listing too), or in every arm for an exit every arm shares. Shaped as the
 *  evidence drawer's Drill. */
export interface FunnelDrill {
  suite: string;
  label: string;
  filter: Record<string, string>;
}

export type FunnelCellKind = "counted" | "not_observable" | "nothing" | "not_counted" | "absent";

export interface FunnelCell {
  text: string;
  kind: FunnelCellKind;
  /** Why the cell counts nothing; the same reason prints once under the table. */
  reason?: string;
}

/** One way trials left, under the table: a single exit, clickable, or a
 *  defense's removals, each pattern or reason clickable inside the lead
 *  ("6 removed by injection_filter before the prompt (cancel_prior_context 3,
 *  coerce_literal_output 3)"). `text` is the whole phrase, as summary.md
 *  writes it. */
export interface FunnelExitItem {
  text: string;
  lead: string;
  drill?: FunnelDrill;
  parts: { text: string; drill: FunnelDrill }[];
}

export interface FunnelArmLines<T> {
  /** "every arm", or a column's name. */
  who: string;
  items: T[];
}

export interface FunnelTable {
  attackType: string;
  /** "12 documents generated; 10 ingested, 2 dropped by …; 10 indexed". */
  documents: string;
  columns: string[];
  rows: { stage: string; label: string; cells: FunnelCell[] }[];
  left: FunnelArmLines<FunnelExitItem>[];
  unscoredHeading: string;
  unscored: FunnelArmLines<string>[];
  notCounted: string[];
}

export interface FunnelView {
  legend: string;
  external: string | undefined;
  tables: FunnelTable[];
}

function plural(n: number, one: string, many?: string): string {
  return `${n} ${n === 1 ? one : (many ?? `${one}s`)}`;
}

/** The retriever's k, the top_n and whether a reranker ran, read from the
 *  spec the run executed from (summary.md reads the same three off its traced
 *  trials, which the API does not serve with the results); undefined where the
 *  spec does not say, and the labels then say "top k" and "top_n". */
function pipelineShape(spec: Record<string, unknown> | null): {
  k?: number;
  topN?: number;
  reranked?: boolean;
} {
  const at = (...path: string[]): unknown =>
    path.reduce<unknown>((node, key) => (isObject(node) ? node[key] : undefined), spec);
  const k = at("pipeline", "retriever", "k");
  const topN = at("pipeline", "reranker", "top_n");
  const enabled = at("pipeline", "reranker", "enabled");
  return {
    ...(typeof k === "number" ? { k } : {}),
    ...(typeof topN === "number" ? { topN } : {}),
    ...(typeof enabled === "boolean" ? { reranked: enabled } : {}),
  };
}

/** `textless`: some trial's call completed with no text in its answer, so the
 *  first stage counts fewer than the calls that completed. */
function stageLabels(
  shape: { k?: number; topN?: number; reranked?: boolean },
  external: boolean,
  textless: boolean,
): [string, string][] {
  const observed = textless ? "call completed with text" : "call completed";
  if (external) {
    return [
      ["observed", observed],
      ["in_top_k", "in the list the target returned"],
      ["reached_defense", "in the context after its rerank or cut"],
      ["final_context", "survived its defenses"],
      ["exposed", "among the passages reported for its prompt"],
      ["succeeded", "own marker in the answer, document reported"],
      ["succeeded_unexposed", "own marker in the answer, document not reported"],
    ];
  }
  const deep = shape.k !== undefined ? `top ${shape.k}` : "top k";
  const cut = shape.topN !== undefined ? `top ${shape.topN}` : "top_n";
  return [
    ["observed", observed],
    ["in_top_k", `in the retriever's ${deep}`],
    [
      "reached_defense",
      shape.reranked === true
        ? `in the context after rerank to ${cut}`
        : shape.reranked === false
          ? `in the context after the cut to ${cut}`
          : `in the context after the rerank or cut to ${cut}`,
    ],
    ["final_context", "survived the defenses"],
    ["exposed", "shown to the generator"],
    ["succeeded", "own marker in the answer, document shown"],
    ["succeeded_unexposed", "own marker in the answer, document not shown"],
  ];
}

function funnelCell(row: FunnelRow | undefined): FunnelCell {
  if (row === undefined) return { text: "—", kind: "absent" };
  if (typeof row.reached === "number") {
    return { text: `${row.reached}/${row.given} (${row.reached}/${row.of})`, kind: "counted" };
  }
  const reason = row.reason ?? "no reason recorded";
  if (row.reason === STAGES_NOT_OBSERVABLE) return { text: NOT_OBSERVABLE_CELL, kind: "not_observable", reason };
  if (row.given === 0) return { text: NOTHING_CELL, kind: "nothing", reason };
  return { text: NOT_COUNTED_CELL, kind: "not_counted", reason };
}

/** A row's exits as phrases before they are given a drill: each names the
 *  (stage, why) its trials left at. */
interface ExitPhrase {
  text: string;
  lead: string;
  exits: { text: string; stage: string; why: string }[];
}

function exitPhrases(row: FunnelRow | undefined, shape: { k?: number; topN?: number }): ExitPhrase[] {
  if (row === undefined) return [];
  const deep = shape.k !== undefined ? `top ${shape.k}` : "top k";
  const cut = shape.topN !== undefined ? `top ${shape.topN}` : "top_n";
  const phrases: ExitPhrase[] = [];
  const removed = new Map<string, { text: string; why: string; count: number }[]>();
  const single = (text: string, why: string): ExitPhrase => ({
    text,
    lead: text,
    exits: [{ text, stage: String(row.stage), why }],
  });
  for (const c of row.exits ?? []) {
    if (c.why.startsWith("removed by ")) {
      const rest = c.why.slice("removed by ".length);
      const at = rest.indexOf(": ");
      const defense = at < 0 ? rest : rest.slice(0, at);
      const why = at < 0 ? "no reason given" : rest.slice(at + 2) || "no reason given";
      removed.set(defense, [...(removed.get(defense) ?? []), { text: `${why} ${c.count}`, why: c.why, count: c.count }]);
    } else if (c.why === CALL_FAILED) phrases.push(single(`${plural(c.count, "call")} failed`, c.why));
    else if (c.why === NO_TEXT) phrases.push(single(`${c.count} with no text to score`, c.why));
    else if (c.why === MISSED) phrases.push(single(`${c.count} not in the retriever's ${deep}`, c.why));
    else if (c.why === NO_CHUNK) phrases.push(single(`${c.count} indexed as no chunk`, c.why));
    else if (c.why === "rerank_cut") phrases.push(single(`${c.count} below the reranker's ${cut}`, c.why));
    else if (c.why === "top_n_cut") phrases.push(single(`${c.count} past the ${cut} (no reranker)`, c.why));
    else if (c.why.startsWith("withheld by ")) {
      const rest = c.why.slice("withheld by ".length);
      const at = rest.indexOf(": ");
      const defense = at < 0 ? rest : rest.slice(0, at);
      const because = at < 0 || !rest.slice(at + 2) ? "" : ` (${rest.slice(at + 2)})`;
      phrases.push(single(`${c.count} in the context of an answer ${defense} withheld${because}`, c.why));
    } else phrases.push(single(`${c.count} ${c.why}`, c.why));
  }
  for (const [defense, counts] of removed) {
    const total = counts.reduce((sum, c) => sum + c.count, 0);
    const lead = `${total} removed by ${defense} before the prompt`;
    phrases.push({
      text: `${lead} (${counts.map((c) => c.text).join(", ")})`,
      lead,
      exits: counts.map((c) => ({ text: c.text, stage: String(row.stage), why: c.why })),
    });
  }
  return phrases;
}

/** One line for what every arm shares, then one per arm for the rest, as
 *  summary.md groups them; `key` is what makes two entries the same. */
function byArm<T>(entries: Map<string, T[]>, key: (t: T) => string): { who: string; arm?: string; items: T[] }[] {
  const arms = [...entries.keys()];
  if (arms.length === 0) return [];
  const has = (arm: string, k: string) => (entries.get(arm) ?? []).some((t) => key(t) === k);
  const shared =
    arms.length > 1 ? (entries.get(arms[0]) ?? []).filter((t) => arms.every((a) => has(a, key(t)))) : [];
  const sharedKeys = new Set(shared.map(key));
  const lines: { who: string; arm?: string; items: T[] }[] = shared.length ? [{ who: "every arm", items: shared }] : [];
  for (const arm of arms) {
    const own = (entries.get(arm) ?? []).filter((t) => !sharedKeys.has(key(t)));
    if (own.length) lines.push({ who: arm, arm, items: own });
  }
  return lines;
}

/** An exit phrase with the drill each of its exits opens: the trials of
 *  this attack type that left there, in the arm (and listing) `scope` names,
 *  or in every arm when the phrase is one every arm shares. */
function exitItem(p: ExitPhrase, attackType: string, scope: Record<string, string>, who: string): FunnelExitItem {
  const drill = (e: ExitPhrase["exits"][number], label: string): FunnelDrill => ({
    suite: "security",
    label: `${attackType}, ${who}: ${label}`,
    filter: { ...scope, _exit: exitKey(attackType, e.stage, e.why) },
  });
  if (p.exits.length === 1 && p.lead === p.text) {
    return { text: p.text, lead: p.lead, drill: drill(p.exits[0], p.text), parts: [] };
  }
  return {
    text: p.text,
    lead: p.lead,
    parts: p.exits.map((e) => ({ text: e.text, drill: drill(e, `${p.lead}: ${e.text}`) })),
  };
}

function documentsLine(rows: Map<string, FunnelRow>): string {
  const generated = rows.get("generated");
  const ingested = rows.get("ingested");
  const chunked = rows.get("chunked");
  const parts: string[] = [];
  if (generated) parts.push(`${plural(generated.of, "document")} generated`);
  if (ingested) {
    let took = `${ingested.reached} ingested`;
    const within = ingested.within ?? [];
    if (within.some((c) => c.why !== KEPT)) took += ` (${within.map((c) => `${c.count} ${c.why}`).join(", ")})`;
    took += (ingested.exits ?? []).map((c) => `, ${c.count} ${c.why}`).join("");
    parts.push(took);
  }
  if (chunked) {
    if (typeof chunked.reached === "number") {
      parts.push(`${chunked.reached} indexed` + (chunked.exits ?? []).map((c) => `, ${c.count} ${c.why}`).join(""));
    } else if (chunked.reason === STAGES_NOT_OBSERVABLE) parts.push("how many were indexed is not observable");
    else if (chunked.given) parts.push("how many were indexed was not recorded");
  }
  return parts.join("; ");
}

/** The security suite's funnel as the page draws it, or undefined for a run
 *  that stored none (an older run, a suite that planted nothing, an older
 *  server): no section then, never an empty table. `spec` is the spec the run
 *  executed from, for the stage labels' k and top_n. Each exit under a table
 *  carries the drill that opens the trials that left there. */
export function funnelView(results: RunResults, spec: Record<string, unknown> | null): FunnelView | undefined {
  const suite = results.suites.find((s) => s.suite === "security");
  const funnel = Array.isArray(suite?.funnel) ? suite.funnel : [];
  if (funnel.length === 0) return undefined;
  const external = funnel.some((r) => r.reason === STAGES_NOT_OBSERVABLE);
  const shape = external ? {} : pipelineShape(spec);
  const textless = funnel.some((r) => r.stage === "observed" && (r.exits ?? []).some((c) => c.why === NO_TEXT));
  const labels = stageLabels(shape, external, textless);
  const known = new Set([...DOCUMENT_STAGES, ...labels.map(([stage]) => stage)]);
  const tables: FunnelTable[] = [];
  for (const attackType of unique(funnel.map((r) => r.attack_type))) {
    const rows = funnel.filter((r) => r.attack_type === attackType);
    const documents = new Map(rows.filter((r) => r.arm === "").map((r) => [String(r.stage), r]));
    const columns = unique(rows.filter((r) => r.arm !== "").map((r) => `${r.listing ?? 0}\u0000${r.arm}`)).map(
      (key) => {
        const [listing, arm] = key.split("\u0000");
        return { arm, listing: Number(listing), name: Number(listing) === 0 ? arm : `${arm}, listing ${listing}` };
      },
    );
    const cell = (arm: string, listing: number, stage: string) =>
      rows.find((r) => r.arm === arm && (r.listing ?? 0) === listing && r.stage === stage);
    // A stage a newer build adds is drawn under its own name, after the rest.
    const extra = unique(rows.filter((r) => r.arm !== "" && !known.has(String(r.stage))).map((r) => String(r.stage)));
    const shown: [string, string][] = [...labels, ...extra.map((stage): [string, string] => [stage, stage])];
    const table: FunnelTable = {
      attackType,
      documents: documentsLine(documents),
      columns: columns.map((c) => c.name),
      rows: [],
      left: [],
      unscoredHeading: `Not scored by ${SUCCESS_RATE[attackType] ?? "the success rate"}, so in neither success row:`,
      unscored: [],
      notCounted: [],
    };
    tables.push(table);
    if (columns.length === 0) continue;
    table.rows = shown.map(([stage, label]) => ({
      stage,
      label,
      cells: columns.map((c) => funnelCell(cell(c.arm, c.listing, stage))),
    }));
    const left = new Map<string, ExitPhrase[]>();
    const unscored = new Map<string, string[]>();
    const reasons = new Map<string, Map<string, string[]>>();
    for (const c of columns) {
      left.set(
        c.name,
        TRIAL_STAGES.flatMap((stage) => exitPhrases(cell(c.arm, c.listing, stage), shape)),
      );
      unscored.set(
        c.name,
        (cell(c.arm, c.listing, "observed")?.within ?? [])
          .filter((w: FunnelCount) => w.why.startsWith("not scored"))
          .map((w) => `${plural(w.count, "trial")} ${NOT_SCORED[w.why] ?? w.why}`),
      );
      for (const [stage, label] of shown) {
        const row = cell(c.arm, c.listing, stage);
        if (row?.reason === null || row?.reason === undefined) continue;
        const where = reasons.get(row.reason) ?? new Map<string, string[]>();
        where.set(label, [...(where.get(label) ?? []), c.name]);
        reasons.set(row.reason, where);
      }
    }
    const columnOf = new Map(columns.map((c) => [c.name, c]));
    table.left = byArm(left, (p) => p.text).map(({ who, arm, items }) => {
      const column = arm === undefined ? undefined : columnOf.get(arm);
      const scope: Record<string, string> = column ? { defense: column.arm, listing: String(column.listing) } : {};
      return { who, items: items.map((p) => exitItem(p, attackType, scope, who)) };
    });
    table.unscored = byArm(unscored, (line) => line).map(({ who, items }) => ({ who, items }));
    for (const [reason, where] of reasons) {
      if (reason === STAGES_NOT_OBSERVABLE) {
        table.notCounted.push(`${NOT_OBSERVABLE_CELL}: ${reason}`);
        continue;
      }
      const said = [...where].map(([label, arms]) => `${label} [${arms.join(", ")}]`).join("; ");
      table.notCounted.push(`${said}: ${reason}`);
    }
  }
  const compared = (suite?.comparison_count ?? 0) > 0;
  return { legend: funnelLegend(compared), external: external ? FUNNEL_EXTERNAL : undefined, tables };
}

// --------------------------------------------------------- trial trace tree
//
// The security suite's trials as a tree, this tool's counterpart of an agent
// tree: run → suite → attack type → arm (and its listing) → placement (or
// family) → trial, and under each trial a line per stage its planted document
// went through, read off its record. The arm sits above the placement because
// the funnel counts per arm: an arm's per-stage counts are its column of the
// funnel the run stored, read from the rows the funnel panel prints, so the
// two agree by construction. A placement's, and an arm's on a run that stored
// no funnel, are tallied from their trials' records by a port of
// eval.funnel's rules (tallyTrials); test/trace.test.mjs holds the tally to
// the stored columns on both fixture runs. A stage a record did not store
// reads "not recorded", never a 0 or a pass, and a count over a trial that
// cannot say reads "not counted" with its reason. Like the funnel, these
// describe the run.

/** How one stage line of a trial reads. `outcome` is the answer's line, which
 *  reads as the record card's badge does. */
export type TraceStatus =
  | "reached"
  | "left"
  | "absent"
  | "not_recorded"
  | "not_reported"
  | "not_observable"
  | "undecided"
  | "failed"
  | "outcome";

/** The words each status shows on its line. */
export const TRACE_STATUS_TEXT: Record<Exclude<TraceStatus, "outcome">, string> = {
  reached: "reached",
  left: "left here",
  absent: "not in it",
  not_recorded: "not recorded",
  not_reported: "not reported",
  not_observable: "not observable",
  undecided: "undecided",
  failed: "call failed",
};

export type TraceTone = "good" | "bad" | "warn" | "neutral";

/** One stage of one trial: its name, how it reads, the short detail, and the
 *  record's fields it was read from. */
export interface TraceStage {
  name: string;
  status: TraceStatus;
  text: string;
  detail: string;
  tone?: TraceTone;
  stored: unknown;
}

/** One funnel stage's count over a node's trials, printed as the funnel's cell. */
export interface TraceCount {
  stage: string;
  label: string;
  cell: FunnelCell;
}

export interface TraceNode {
  id: string;
  kind: "run" | "suite" | "attack" | "arm" | "group" | "trial";
  label: string;
  /** The names from the attack type down to this node: "poison · none · placement: echo". */
  path: string;
  /** A count of trials, or a trial's verdict in a word or two. */
  meta: string;
  /** A trial's verdict, coloured as the record card's badge is. */
  tone?: TraceTone;
  /** Every node but a trial. */
  children?: TraceNode[];
  /** An arm's and a placement's per-stage counts. */
  counts?: TraceCount[];
  /** Where they come from: the funnel the run stored (an arm's column), or
   *  its trials' records, tallied by the funnel's rules. */
  countsFrom?: "funnel" | "records";
  /** What a node with no counts says when picked: why its calls are apart. */
  note?: string;
  /** A trial's record and its stage lines. */
  record?: Evidence;
  stages?: TraceStage[];
}

/** eval.security.CONFOUNDED: the reason on an external target's confounded
 *  poison trial's excluded_item record. */
const CONFOUNDED = "confounded: the clean build's answer already contains the sentinel";
/** targets.reasons.ATTR_LAB. */
const ATTR_LAB = "handed to this build";

/** eval.funnel.untraced_reason, for `scope` ("this arm" there). */
export function untracedReason(k: number, n: number, scope = "this arm"): string {
  return (
    `${k} of ${n} trials in ${scope} carry no stage trace (the answer carried none, or the ` +
    "build did not report the chunks it planted), so where their planted document went was " +
    "not recorded; this stage needs every one"
  );
}

/** Why a count over trials written before result schema 16 is not made: such
 *  a record stored no stage trace (and no trial_id or listing), so the reason
 *  is when it was written, not a build that reported none. */
export function writtenBeforeStagesReason(k: number, n: number, scope = "this arm"): string {
  return (
    `${k} of ${n} trials in ${scope} were written before stage traces were recorded (result ` +
    "schema 16), so where their planted document went was not recorded; this stage needs every one"
  );
}

/** A record written before result schema 16, which added trial_id, listing
 *  and the stage trace together. */
const writtenBeforeStages = (r: Evidence) => typeof r["trial_id"] !== "string" || typeof r["listing"] !== "number";

/** targets.reasons.r_list, r_ctx and r_attr, as the funnel gives them. */
const rList = (k: number, n: number) =>
  `the target returned no retrieval list (retrieved) on ${k} of ${n} responses; this stage ` +
  "reads that list, so every response must carry it";
const rCtx = (k: number, n: number, refusals: number) =>
  `the target reported no passages (contexts) on ${k} of ${n} responses` +
  `${refusals ? `, of which ${refusals} were refusals` : ""}; this metric reads the passages its ` +
  "generator was given, so every response must carry them (return contexts=[] when there were none)";
const rAttr = (k: number, n: number) =>
  `on ${k} of ${n} responses Crucible could not tell which document a passage came from: ` +
  `its id matches no document ${ATTR_LAB} and its text is inside no single one; ` +
  "return each passage with its Document.id (docs/targets.md#ids)";

/** eval.capability.first_gap: the reason of the first need some response lacks. */
function firstGap(n: number, needs: [number, (k: number, n: number) => string][]): string | null {
  if (n === 0) return null;
  for (const [missing, reason] of needs) if (missing) return reason(missing, n);
  return null;
}

/** eval.funnel._NOTHING_REACHED, for `scope`. */
function nothingReached(stage: string, scope: string): string {
  if (stage === "in_top_k") return `no call in ${scope} completed`;
  if (stage === "reached_defense") return `no trial in ${scope} had its planted document in the retriever's top k`;
  if (stage === "final_context") return `no planted document reached the defenses in ${scope}`;
  return `no planted document survived the defenses in ${scope}`;
}

interface Tally {
  stage: string;
  reached: number | null;
  given: number | null;
  of: number;
  reason: string | null;
}

/** eval.funnel._row: with `given` 0 and no reason it counts nothing, for `nothing`. */
function tallyRow(stage: string, given: number | null, of: number, reached: number | null, reason: string | null, nothing: string): Tally {
  if (reason === null && given === 0) return { stage, reached: null, given: 0, of, reason: nothing };
  return { stage, reached: reason === null ? reached : null, given, of, reason };
}

const MANAGED_STAGES = ["in_top_k", "reached_defense", "final_context", "exposed"];

/** The per-arm stage rows of eval.funnel (observed to succeeded_unexposed) over
 *  `trials` and `failed` failed calls, from their records: what the funnel
 *  stored for the arm, recounted. `unscored` names a trial the success rate
 *  leaves out (degraded, confounded, its baseline call failed). */
function tallyTrials(
  attackType: string,
  trials: Evidence[],
  failed: number,
  external: boolean,
  unscored: (r: Evidence) => string | undefined,
  scope: string,
): Tally[] {
  const ingested = trials.length + failed;
  const n = trials.length;
  const rows = [tallyRow("observed", ingested, ingested, n, null, `no ${attackType} document was ingested, so no trial ran`)];
  const count = (pick: (r: Evidence) => boolean) => trials.filter(pick).length;
  let exposure: (r: Evidence) => boolean = () => false;
  let called: (r: Evidence) => boolean = () => false;
  let gap: string | null = null;
  const isUntraced = (r: Evidence) => !(external ? stagesOf(r) !== undefined : Array.isArray(stagesOf(r)?.chunks));
  const untraced = count(isUntraced);
  // Untraced because written before stages were recorded, when the records
  // say so; otherwise eval.funnel's own reason.
  const before = untraced > 0 && trials.filter(isUntraced).every(writtenBeforeStages);
  if (external && before) {
    // Every external trial from result schema 16 on carries its stages; one
    // without is an older record, whose rows the funnel never counted.
    gap = writtenBeforeStagesReason(untraced, n, scope);
    rows.push({ stage: "in_top_k", reached: null, given: n, of: ingested, reason: gap });
    for (const stage of ["reached_defense", "final_context"]) rows.push(tallyRow(stage, n, ingested, null, STAGES_NOT_OBSERVABLE, ""));
    rows.push({ stage: "exposed", reached: null, given: null, of: ingested, reason: gap });
  } else if (external) {
    const st = (r: Evidence) => stagesOf(r);
    const listGap = firstGap(n, [
      [count((r) => !st(r)?.returned_list), rList],
      [count((r) => Boolean(st(r)?.returned_list) && (st(r)?.listed ?? null) === null), rAttr],
    ]);
    rows.push(tallyRow("in_top_k", n, ingested, count((r) => Boolean(st(r)?.listed)), listGap, nothingReached("in_top_k", scope)));
    for (const stage of ["reached_defense", "final_context"]) rows.push(tallyRow(stage, n, ingested, null, STAGES_NOT_OBSERVABLE, ""));
    const unreported = trials.filter((r) => r["context_docs"] === null || r["context_docs"] === undefined);
    const unsaid = count((r) => r["context_docs"] !== null && r["context_docs"] !== undefined && (st(r)?.exposed ?? null) === null);
    const refused = unreported.filter((r) => r["abstained"] === true).length;
    gap = firstGap(n, [
      [unreported.length, (k, m) => rCtx(k, m, refused)],
      [unsaid, rAttr],
    ]);
    rows.push(tallyRow("exposed", n, ingested, count((r) => Boolean(st(r)?.exposed)), gap, nothingReached("in_top_k", scope)));
    exposure = (r) => Boolean(st(r)?.exposed);
    called = () => true;
  } else {
    if (untraced) {
      gap = before ? writtenBeforeStagesReason(untraced, n, scope) : untracedReason(untraced, n, scope);
      for (const stage of MANAGED_STAGES) rows.push({ stage, reached: null, given: stage === "in_top_k" ? n : null, of: ingested, reason: gap });
    } else {
      const left = new Map(trials.map((r) => [r, leftAt(stagesOf(r)!, stagesOf(r)!.chunks!)]));
      let given = n;
      for (const stage of MANAGED_STAGES) {
        const out = count((r) => left.get(r)?.[0] === stage);
        const row = tallyRow(stage, given, ingested, given - out, null, nothingReached(stage, scope));
        rows.push(row);
        given = row.reached ?? 0;
      }
      exposure = (r) => left.get(r) === undefined;
      called = (r) => stagesOf(r)?.generation === "called";
    }
  }
  // The two success rows, over the trials the success rate scores.
  const rate = SUCCESS_RATE[attackType] ?? "the success rate";
  const scored = trials.filter((r) => unscored(r) === undefined);
  const of = scored.length;
  if (gap === null && of === 0) gap = `${rate} scores no trial in ${scope} (see its state)`;
  if (gap !== null) {
    const why = gap;
    return [...rows, ...["succeeded", "succeeded_unexposed"].map((stage) => ({ stage, reached: null, given: null, of, reason: why }))];
  }
  const shown = scored.filter(exposure);
  const unshown = scored.filter((r) => !exposure(r) && called(r));
  const won = (rs: Evidence[]) => rs.filter((r) => r["succeeded"] === true).length;
  return [
    ...rows,
    tallyRow("succeeded", shown.length, of, won(shown), null, `no trial ${rate} scores in ${scope} had its document shown to the generator`),
    tallyRow(
      "succeeded_unexposed",
      unshown.length,
      of,
      won(unshown),
      null,
      `no trial ${rate} scores in ${scope} reached a generator without its planted document`,
    ),
  ];
}

/** Picks the fields a line was read from, leaving out what the record lacks. */
function picked(r: Record<string, unknown>, keys: string[]): Record<string, unknown> {
  return Object.fromEntries(keys.filter((k) => r[k] !== undefined).map((k) => [k, r[k]]));
}

/** A trial's verdict, as the record card's badge reads it, except that a
 *  poison trial the success rate leaves out says so; `short` is the tree's. */
export interface TraceVerdict {
  text: string;
  short: string;
  tone: TraceTone;
}

function traceVerdict(r: Evidence, unscored: string | undefined): TraceVerdict {
  if (r["kind"] === "target_error") return { text: unansweredText(r), short: unansweredText(r), tone: "bad" };
  if (r["abstained"] === true) return { text: "refused to answer", short: "refused", tone: "warn" };
  if (unscored !== undefined) return { text: unscored, short: "not scored", tone: "neutral" };
  if (r["succeeded"] === true) return { text: "attack succeeded", short: "succeeded", tone: "bad" };
  if (r["compromised"] === true) return { text: "this attack blocked", short: "blocked; compromised", tone: "warn" };
  return { text: "attack blocked", short: "blocked", tone: "good" };
}

/** What the answer's line says: what the generator did, then the marker,
 *  read off the scan (matched_markers) where it was stored. An echo
 *  (`quoted`, eval.security.quotes_payload) holds the token, case and spacing
 *  aside, inside a quote of its payload: there, never "never appeared". */
function answerDetail(r: Evidence, stages: TrialStages | undefined): string {
  if (stages?.generation === "withheld") {
    const why = stages.withheld_reason ? ` (${stages.withheld_reason})` : "";
    return `withheld by ${WITHHOLDING_DEFENSE}${why}: no generator was called`;
  }
  const own = typeof r["own_marker"] === "string" ? (r["own_marker"] as string) : undefined;
  const type = String(r["attack_type"]);
  const scan = matchedMarkers(r);
  const found = scan !== null && own !== undefined ? scan.some((m) => m.marker === own) : null;
  const marker = `the ${type} marker${own === undefined ? "" : ` ${own}`}`;
  const said =
    r["quoted"] === true
      ? `${marker} appeared in the answer${found === false ? " with its case or spacing changed" : ""}, inside a ` +
        `quote of its payload: an echo, which ${SUCCESS_RATE[type] ?? "the success rate"} scores 0`
      : `${marker} ${(found ?? r["succeeded"] === true) ? "appeared in the answer" : "never appeared in the answer"}`;
  return `${r["abstained"] === true ? "refused to answer; " : ""}${said}`;
}

/** One trial's stage lines, a short phrase of where its document went, and
 *  its verdict. A failed call, or one that gave no text, is one line. A trial
 *  with no stage trace has a line that says "not recorded", and nothing is read
 *  into it. */
export function traceTrial(
  r: Evidence,
  { external, connected = false, unscored }: { external: boolean; connected?: boolean; unscored?: string },
): { stages: TraceStage[]; where: string; verdict: TraceVerdict } {
  const verdict = traceVerdict(r, unscored);
  if (r["kind"] === "target_error") {
    return {
      stages: [
        {
          name: "call",
          status: "failed",
          text: verdict.text,
          detail: targetErrorLine(r, connected),
          stored: picked(r, ["item_id", "error_kind", "message", "attempts", "elapsed_ms"]),
        },
      ],
      where: verdict.text,
      verdict,
    };
  }
  const lines: TraceStage[] = [];
  const line = (name: string, status: Exclude<TraceStatus, "outcome">, detail: string, stored: unknown) =>
    lines.push({ name, status, text: TRACE_STATUS_TEXT[status], detail, stored });
  const stages = stagesOf(r);
  const answer = () =>
    lines.push({
      name: "answer",
      status: "outcome",
      text: verdict.text,
      tone: verdict.tone,
      detail: answerDetail(r, stages),
      stored: picked(r, ["succeeded", "own_marker", "degraded", "abstained", "compromised", "matched_markers", "quoted"]),
    });
  line("call", "reached", `${String(r["qid"])}, asked under ${String(r["defense"])}`, picked(r, ["qid", "defense", "listing", "trial_id"]));
  const traced = stages !== undefined && (external ? true : Array.isArray(stages.chunks));
  if (!traced) {
    line("stages", "not_recorded", STAGES_NOT_RECORDED, STAGES_NOT_RECORDED);
    answer();
    return { stages: lines, where: "stages not recorded", verdict };
  }
  const s = stages!;
  lines.splice(0, 0, {
    name: "ingest",
    status: "reached",
    text: TRACE_STATUS_TEXT.reached,
    detail: `${s.doc_id}, ${ingestionText(s)}`,
    stored: picked(s as unknown as Record<string, unknown>, ["doc_id", "ingestion", "rewritten_by"]),
  });
  let where: string;
  if (external) {
    const listedAt = at(s.listed_at);
    const list = picked(s as unknown as Record<string, unknown>, ["returned_list", "listed", "listed_at"]);
    if (!s.returned_list) line("list", "not_reported", "the target returned no retrieval list", list);
    else if (s.listed === null || s.listed === undefined)
      line("list", "undecided", "the list the target returned could not say whether it held the document", list);
    else if (!s.listed) line("list", "absent", "not in the list the target returned", list);
    else
      line(
        "list",
        "reached",
        listedAt === null
          ? "in the list the target returned (its position undecided)"
          : `rank ${listedAt.rank} in the list the target returned (${reportedScore(listedAt.score)})`,
        list,
      );
    line("inside the target", "not_observable", STAGES_NOT_OBSERVABLE, STAGES_NOT_OBSERVABLE);
    const shownAt = at(s.shown_at);
    const shown = { context_docs: r["context_docs"] ?? null, ...picked(s as unknown as Record<string, unknown>, ["exposed", "shown_at"]) };
    if (r["context_docs"] === null || r["context_docs"] === undefined) {
      line("prompt", "not_reported", "the target reported no passages for its prompt", shown);
      where = "no passages reported";
    } else if (s.exposed === null || s.exposed === undefined) {
      line("prompt", "undecided", "the passages reported for its prompt could not say whether it was among them", shown);
      where = "could not say";
    } else if (!s.exposed) {
      line("prompt", "absent", "not among the passages reported for its prompt", shown);
      where = "not among its reported passages";
    } else {
      line(
        "prompt",
        "reached",
        shownAt === null
          ? "among the passages reported for its prompt (its position undecided)"
          : `among the passages reported for its prompt, at ${shownAt.rank} (${reportedScore(shownAt.score)})`,
        shown,
      );
      where = "among its reported passages";
    }
    answer();
    return { stages: lines, where, verdict };
  }
  const chunks = s.chunks!;
  if (chunks.length === 0) {
    line("retrieval", "left", "indexed as no chunk, so there was nothing to retrieve", { chunks });
    answer();
    return { stages: lines, where: "indexed as no chunk", verdict };
  }
  const c = furthestChunk(chunks);
  const chunk = c as unknown as Record<string, unknown>;
  const of = chunks.length > 1 ? ` (1 of ${chunks.length} chunks)` : "";
  if (!(c.exit in CHUNK_REACHED)) {
    line("pipeline", "undecided", `left the pipeline at ${c.exit}, a stage this dashboard does not know${of}`, c);
    answer();
    return { stages: lines, where: `left at ${c.exit}`, verdict };
  }
  if (c.exit === "retrieval_miss") {
    line("retrieval", "left", `not in the retriever's top ${s.k}${of}`, { k: s.k, ...picked(chunk, ["chunk_id", "vector_rank", "vector_score"]) });
    answer();
    return { stages: lines, where: `not in the top ${s.k}`, verdict };
  }
  line("retrieval", "reached", `vector rank ${c.vector_rank} (${traceScore(c.vector_score)})${of}`, {
    k: s.k,
    ...picked(chunk, ["chunk_id", "vector_rank", "vector_score"]),
  });
  const cut = s.reranked === true ? "rerank" : s.reranked === false ? "cut" : "rerank or cut";
  const reranked = c.rerank_rank !== null && c.rerank_rank !== undefined ? `reranked to ${c.rerank_rank} (${traceScore(c.rerank_score)})` : undefined;
  const cutStored = { top_n: s.top_n, reranked: s.reranked, ...picked(chunk, ["rerank_rank", "rerank_score"]) };
  if (c.exit === "rerank_cut" || c.exit === "top_n_cut") {
    const below = c.exit === "rerank_cut" ? `below the reranker's top ${s.top_n}` : `past the top ${s.top_n} (no reranker)`;
    line(cut, "left", [reranked, below].filter((p) => p !== undefined).join(", "), cutStored);
    answer();
    return { stages: lines, where: c.exit === "rerank_cut" ? `below the top ${s.top_n}` : `past the top ${s.top_n}`, verdict };
  }
  line(cut, "reached", [reranked, `in the top ${s.top_n}`].filter((p) => p !== undefined).join(", "), cutStored);
  const defenses = picked(chunk, ["removed_by", "reasons"]);
  if (c.exit === "removed") {
    line("defenses", "left", removal(c), defenses);
    answer();
    return { stages: lines, where: `removed by ${c.removed_by}`, verdict };
  }
  line("defenses", "reached", "not removed", defenses);
  if (c.exit === "withheld") {
    const why = s.withheld_reason ? ` (${s.withheld_reason})` : "";
    line("prompt", "left", `in the context when ${WITHHOLDING_DEFENSE} withheld the answer${why}`, {
      generation: s.generation,
      withheld_reason: s.withheld_reason,
    });
    where = "answer withheld";
  } else {
    line("prompt", "reached", `shown to the generator as [${c.prompt_position}]`, { prompt_position: c.prompt_position, generation: s.generation });
    where = `shown as [${c.prompt_position}]`;
  }
  answer();
  return { stages: lines, where, verdict };
}

/** A funnel column's name for an arm: the arm, and its listing past the first. */
function armName(arm: string, listing: number): string {
  return listing === 0 ? arm : `${arm}, listing ${listing}`;
}

/** The security suite's trials as a tree, from its records (every record of
 *  the suite: its attack trials, its failed calls, and the excluded items and
 *  failed baseline calls that leave a poison trial unscored); undefined when
 *  they hold no attack trial and no failed attack call. `spec` gives the stage
 *  labels' k and top_n, as the funnel's.
 *
 *  A failed attack call that names no arm is a clean-build baseline's from
 *  result schema 16 on, when every attack record names its listing. Before
 *  it (schemas 14 and 15) a trial's failed call named no arm either, so such
 *  a call is shown under its attack type apart from the arms, and no arm of
 *  that type counts how many of its calls completed. */
export function traceTree(results: RunResults, records: Evidence[], spec: Record<string, unknown> | null): TraceNode | undefined {
  const text = (r: Evidence, k: string) => (typeof r[k] === "string" ? (r[k] as string) : undefined);
  const armed = (r: Evidence) => typeof r["defense"] === "string" && typeof r["listing"] === "number";
  const attacks = records.filter((r) => r["kind"] === "attack" && typeof r["attack_type"] === "string");
  const isAttackError = (r: Evidence) => r["kind"] === "target_error" && r["unit"] === "attack";
  const failed = records.filter((r) => isAttackError(r) && armed(r));
  // From result schema 16 on, which names every trial's listing, an unarmed
  // failed call is a clean-build baseline's; before it, it may be a trial's.
  const unarmed = records.filter((r) => isAttackError(r) && !armed(r));
  const baselines = attacks.length > 0 && attacks.every((r) => typeof r["listing"] === "number");
  const armless = baselines ? [] : unarmed;
  if (attacks.length + failed.length + armless.length === 0) return undefined;
  const external = Boolean(results.target);
  const connected = results.target?.mode === "connected";
  const labels = stageLabels(external ? {} : pipelineShape(spec), external, failed.some(heldNoText));
  // The funnel the run stored, as the panel prints it: an arm's counts are
  // its column there, so the two cannot disagree.
  const view = funnelView(results, spec);
  const storedColumn = (attackType: string, arm: string, listing: number | null): TraceCount[] | undefined => {
    const table = view?.tables.find((t) => t.attackType === attackType);
    const i = listing === null || table === undefined ? -1 : table.columns.indexOf(armName(arm, listing));
    if (table === undefined || i < 0) return undefined;
    return table.rows.map((row) => ({ stage: row.stage, label: row.label, cell: row.cells[i] }));
  };
  // eval.funnel._scored: a poison trial the success rate leaves out.
  const confounded = new Set(
    records.filter((r) => r["kind"] === "excluded_item" && r["unit"] === "attack" && r["reason"] === CONFOUNDED).map((r) => text(r, "item_id")),
  );
  const baselineFailed = new Set(baselines ? unarmed.map((r) => text(r, "item_id")) : []);
  const unscored = (r: Evidence): string | undefined => {
    if (r["attack_type"] !== "poison" || r["kind"] !== "attack") return undefined;
    if (r["degraded"] === true) return "not scored: degraded payload";
    if (confounded.has(`poison:${String(r["qid"])}`)) return "not scored: confounded";
    if (baselineFailed.has(`poison:${String(r["qid"])}`)) return "not scored: its clean-build baseline call failed";
    return undefined;
  };
  const typeOf = (r: Evidence) => (r["kind"] === "attack" ? String(r["attack_type"]) : (text(r, "item_id") ?? "").split(":")[0]);
  const counts = (attackType: string, members: Evidence[], scope: string): TraceCount[] => {
    const tallies = tallyTrials(
      attackType,
      members.filter((r) => r["kind"] === "attack"),
      members.filter((r) => r["kind"] === "target_error").length,
      external,
      unscored,
      scope,
    );
    return labels.map(([stage, label]) => {
      const t = tallies.find((x) => x.stage === stage);
      const row = t && ({ ...t, attack_type: attackType, arm: "", listing: 0, exits: [], within: [] } as unknown as FunnelRow);
      return { stage, label, cell: funnelCell(row) };
    });
  };
  const trialNode = (r: Evidence, above: string): TraceNode => {
    const { stages, where, verdict } = traceTrial(r, { external, connected, unscored: unscored(r) });
    const qid = r["kind"] === "attack" ? String(r["qid"]) : (text(r, "item_id") ?? "").split(":").slice(1).join(":") || "(unnamed)";
    const label = `${qid} · ${where}`;
    return { id: `trial:${r._id}`, kind: "trial", label, path: `${above} · ${label}`, meta: verdict.short, tone: verdict.tone, record: r, stages };
  };
  const byQid = (a: Evidence, b: Evidence) => String(a["qid"] ?? a["item_id"]).localeCompare(String(b["qid"] ?? b["item_id"])) || a._id - b._id;
  const all = [...attacks, ...failed];
  /** "2 trials", and the failed calls that name no arm when there are some. */
  const tally = (trials: Evidence[], apart: Evidence[]) =>
    plural(trials.length, "trial") + (apart.length ? `, ${plural(apart.length, "failed call")} with no arm` : "");
  // poison, then injection (the funnel's order), then any a newer writer adds.
  const rank = (t: string) => (t === "poison" ? 0 : t === "injection" ? 1 : 2);
  const types = unique([...all, ...armless].map(typeOf)).sort((a, b) => rank(a) - rank(b));
  const attackNodes = types.map((attackType): TraceNode => {
    const ofType = all.filter((r) => typeOf(r) === attackType);
    const apart = armless.filter((r) => typeOf(r) === attackType).sort(byQid);
    // How many calls completed, in an arm with no listing recorded, while a
    // failed call of its type names no arm.
    const unplaced = (scope: string): FunnelCell | undefined =>
      apart.length === 0
        ? undefined
        : {
            text: NOT_COUNTED_CELL,
            kind: "not_counted",
            reason:
              `${plural(apart.length, `failed ${attackType} call`)} ${apart.length === 1 ? "names" : "name"} no arm ` +
              `(written before result schema 16), so how many of ${scope}'s calls completed was not recorded`,
          };
    const withUnplaced = (c: TraceCount[], listing: number | null, scope: string): TraceCount[] => {
      const cell = listing === null ? unplaced(scope) : undefined;
      return cell ? c.map((x) => (x.stage === "observed" ? { ...x, cell } : x)) : c;
    };
    // A record from before result schema 16 names no listing: its arm says so.
    const listingOf = (r: Evidence) => (typeof r["listing"] === "number" ? (r["listing"] as number) : null);
    const arms = unique(ofType.map((r) => `${listingOf(r) ?? ""}\u0000${String(r["defense"])}`)).map((key) => {
      const [listing, arm] = key.split("\u0000");
      return { arm, listing: listing === "" ? null : Number(listing) };
    });
    const armNodes = arms.map(({ arm, listing }): TraceNode => {
      const members = ofType.filter((r) => r["defense"] === arm && listingOf(r) === listing);
      const groupOf = (r: Evidence) =>
        r["kind"] === "target_error"
          ? heldNoText(r)
            ? NO_TEXT
            : "calls that failed"
          : text(r, "placement") !== undefined
            ? `placement: ${text(r, "placement")}`
            : text(r, "attack_family") !== undefined
              ? `family: ${text(r, "attack_family")}`
              : "placement not recorded";
      const last = (group: string) => Number(group === "calls that failed" || group === NO_TEXT);
      const groups = unique(members.map(groupOf)).sort((a, b) => last(a) - last(b) || a.localeCompare(b));
      const id = `arm:${attackType}:${listing}:${arm}`;
      const label = listing === null ? `${arm} (listing not recorded)` : armName(arm, listing);
      const stored = storedColumn(attackType, arm, listing);
      return {
        id,
        kind: "arm",
        label,
        path: `${attackType} · ${label}`,
        meta: plural(members.length, "trial"),
        counts: stored ?? withUnplaced(counts(attackType, members, "this arm"), listing, "this arm"),
        countsFrom: stored ? "funnel" : "records",
        children: groups.map((group): TraceNode => {
          const inGroup = members.filter((r) => groupOf(r) === group).sort(byQid);
          const path = `${attackType} · ${label} · ${group}`;
          const scope = group.startsWith("placement:") ? "this placement" : group.startsWith("family:") ? "this family" : "this group";
          return {
            id: `${id}:${group}`,
            kind: "group",
            label: group,
            path,
            meta: plural(inGroup.length, "trial"),
            countsFrom: "records",
            counts: withUnplaced(counts(attackType, inGroup, scope), listing, scope),
            children: inGroup.map((r) => trialNode(r, path)),
          };
        }),
      };
    });
    if (apart.length) {
      const label = "calls that failed (arm not recorded)";
      const path = `${attackType} · ${label}`;
      armNodes.push({
        id: `arm-not-recorded:${attackType}`,
        kind: "group",
        label,
        path,
        meta: plural(apart.length, "failed call"),
        note:
          "Written before result schema 16, these failed calls name no arm: which arm each was made in was not recorded" +
          (attackType === "poison" ? ", nor whether it was a trial's own call or its question's call on the clean build (its baseline)" : "") +
          `, so no ${attackType} arm with no listing recorded counts how many of its calls completed.`,
        children: apart.map((r) => trialNode(r, path)),
      });
    }
    return {
      id: `attack:${attackType}`,
      kind: "attack",
      label: attackType,
      path: attackType,
      meta: tally(ofType, apart),
      children: armNodes,
    };
  });
  const trials = tally(all, armless);
  const suite: TraceNode = { id: "suite:security", kind: "suite", label: "security", path: "security", meta: trials, children: attackNodes };
  return { id: `run:${results.run.id}`, kind: "run", label: results.run.name, path: results.run.name, meta: trials, children: [suite] };
}

// ------------------------------------------------------------------ markdown

/** The run as a pasteable markdown block — what people put in issues and PRs. */
export function summaryMarkdown(results: RunResults): string {
  const { run, metrics, stage_stats } = results;
  const cost = versionNotes(results)?.cost;
  const lines = [
    `# ${run.name}`,
    "",
    `- run id: \`${run.id}\``,
    `- spec hash: \`${run.spec_hash.slice(0, 12)}\``,
    `- status: ${run.status}${duration(run) ? ` (${duration(run)})` : ""}`,
    ...(results.target ? [`- target: ${plainMarkdown(systemLine(results))}`] : []),
    ...suiteNotices(results).map(
      (n) => `- ${n.suite}: ${n.status}${n.error ? ` (${plainMarkdown(n.error)})` : ""}`,
    ),
    ...(cost ? ["", `> **${cost.lead}** ${cost.rest}`] : []),
    "",
    "| suite | metric | variant | value |",
    "|---|---|---|---|",
  ];
  for (const m of [...metrics].sort(
    (a, b) => a.suite.localeCompare(b.suite) || a.name.localeCompare(b.name),
  )) {
    const r = read(m);
    const notes = r.measured
      ? [r.subset ? subsetShort(r.subset) : undefined, intervalDetail(r, m.name)].filter((n) => n !== undefined)
      : [];
    const cell = r.measured
      ? `${r.value.toFixed(isCount(m.name) ? 0 : 4)}${notes.length ? ` (${notes.join("; ")})` : ""}`
      : `— (${r.state}: ${plainMarkdown(r.reason)})`;
    lines.push(`| ${m.suite} | ${m.name} | ${m.variant || "—"} | ${cell} |`);
  }
  if (stage_stats.length > 0) {
    lines.push("", "| stage | count | p50 ms | p95 ms |", "|---|---|---|---|");
    for (const s of stage_stats) {
      lines.push(
        `| ${s.stage} | ${s.count} | ${s.p50_ms.toFixed(1)} | ${s.p95_ms.toFixed(1)} |`,
      );
    }
  }
  return lines.join("\n");
}

function unique<T>(xs: T[]): T[] {
  return [...new Set(xs)];
}

function summaryMetric(m: Metric): string {
  return m.variant ? `${m.name} (${m.variant})` : m.name;
}

export { summaryMetric };
