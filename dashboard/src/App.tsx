import { useCallback, useEffect, useState } from "react";
import type { RunResults, RunRow } from "./api";
import { getResults, getSpec, listRuns } from "./api";
import {
  AttackSuccess,
  Compromise,
  DefenseCost,
  Faithfulness,
  Latency,
  PrivacyLeakage,
  RerankLift,
  TradeoffRadar,
} from "./charts";
import { PanelBoundary } from "./Boundary";
import { DiffView } from "./DiffView";
import { Funnel } from "./Funnel";
import { TargetPanel } from "./Target";
import { TrialTrace } from "./Trace";
import type { Drill } from "./Evidence";
import { EvidenceDrawer } from "./Evidence";
import {
  duration,
  kpiValue,
  kpis,
  pipelineChips,
  readingState,
  suiteNotices,
  suitesLine,
  summaryMarkdown,
  targetRankings,
} from "./metrics";

/** The selected run — and any open evidence view — live in the URL, so "the
 *  attacks that succeeded under prompt_isolation" is a link someone can paste
 *  into an issue rather than a click path they have to describe. */
function runFromUrl(): string | null {
  return new URLSearchParams(window.location.search).get("run");
}

function drillFromUrl(): Drill | null {
  const params = new URLSearchParams(window.location.search);
  const suite = params.get("drill");
  if (!suite) return null;
  const raw = params.get("df");
  let filter: Record<string, string> | undefined;
  if (raw) {
    try {
      filter = JSON.parse(raw) as Record<string, string>;
    } catch {
      filter = undefined;
    }
  }
  return { suite, label: params.get("dl") ?? `${suite} evidence`, filter };
}

function syncUrl(run: string | null, drill: Drill | null): void {
  const url = new URL(window.location.href);
  const set = (key: string, value: string | null) =>
    value === null ? url.searchParams.delete(key) : url.searchParams.set(key, value);
  set("run", run);
  set("drill", drill?.suite ?? null);
  set("dl", drill?.label ?? null);
  set("df", drill?.filter ? JSON.stringify(drill.filter) : null);
  window.history.replaceState(null, "", url);
}

export default function App() {
  const [runs, setRuns] = useState<RunRow[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(runFromUrl());
  const [results, setResults] = useState<RunResults | null>(null);
  const [spec, setSpec] = useState<Record<string, unknown> | null>(null);
  const [compareMode, setCompareMode] = useState(false);
  const [drill, setDrill] = useState<Drill | null>(drillFromUrl());

  useEffect(() => {
    listRuns()
      .then((rows) => {
        setRuns(rows);
        setSelected((current) => {
          if (current && rows.some((r) => r.id === current)) return current;
          return rows.find((r) => r.status === "succeeded")?.id ?? null;
        });
      })
      .catch((e) => setError(String(e)));
  }, []);

  useEffect(() => {
    if (!selected) return;
    setResults(null);
    setSpec(null);
    getResults(selected)
      .then(setResults)
      .catch((e) => setError(String(e)));
    // The spec is a nice-to-have: an older API without /spec should not blank
    // out the run view.
    getSpec(selected)
      .then(setSpec)
      .catch(() => setSpec(null));
  }, [selected]);

  useEffect(() => syncUrl(selected, drill), [selected, drill]);

  const onDrill = useCallback((d: Drill) => setDrill(d), []);

  return (
    <div className="layout">
      <aside className="sidebar">
        <h1>rag-crucible</h1>
        <p className="subtitle">RAG evaluation runs</p>
        <label className="compare-toggle">
          <input
            type="checkbox"
            checked={compareMode}
            onChange={(e) => setCompareMode(e.target.checked)}
          />
          Compare two runs
        </label>
        <ul className="runs">
          {runs.map((r) => (
            <li key={r.id}>
              <button
                className={r.id === selected ? "run active" : "run"}
                onClick={() => {
                  setSelected(r.id);
                  setDrill(null);
                }}
              >
                <span className={`status ${r.status}`}>{r.status}</span>
                <span className="run-name">{r.name}</span>
                <span className="run-id">
                  {r.id.slice(0, 10)}
                  {duration(r) ? ` · ${duration(r)}` : ""}
                </span>
              </button>
            </li>
          ))}
          {runs.length === 0 && !error && <li className="empty">No runs yet.</li>}
        </ul>
        {error && <p className="error">{error}</p>}
      </aside>

      <main className="content">
        {compareMode ? (
          // Keyed on the base run and the toggle; DiffView keys its own table on the
          // compared run, so the run picker survives a table that throws.
          <PanelBoundary key={`compare-${selected ?? ""}-${String(compareMode)}`} title="Compare runs">
            <DiffView runs={runs} baseId={selected} />
          </PanelBoundary>
        ) : results ? (
          <SingleRun results={results} spec={spec} onDrill={onDrill} />
        ) : (
          <p className="placeholder">Select a run.</p>
        )}
      </main>

      {drill && results && selected && (
        <PanelBoundary
          key={`evidence-${selected}-${drill.suite}-${drill.label}-${JSON.stringify(drill.filter ?? {})}`}
          title="Evidence"
          variant="drawer"
          onClose={() => setDrill(null)}
        >
          <EvidenceDrawer
            runId={selected}
            results={results}
            drill={drill}
            onClose={() => setDrill(null)}
          />
        </PanelBoundary>
      )}
    </div>
  );
}

export function SingleRun({
  results,
  spec,
  onDrill,
}: {
  results: RunResults;
  spec: Record<string, unknown> | null;
  onDrill: (d: Drill) => void;
}) {
  const { run, suites } = results;
  const chips = pipelineChips(spec, results.target);
  // A target's run has its own rankings, not Crucible's rerank conditions.
  const retrievalTitle =
    results.target || (targetRankings(results) && !results.metrics.some((m) => m.variant === "rerank=off"))
      ? "Retrieval: your rankings"
      : "Rerank lift";

  return (
    <>
      <header className="run-header">
        <h2>{run.name}</h2>
        <span className={`status ${run.status}`}>{run.status}</span>
        {duration(run) && <span className="suites">{duration(run)}</span>}
        <code>{run.id}</code>
        <code title="spec hash">#{run.spec_hash.slice(0, 12)}</code>
        <span className="suites">{suitesLine(suites) || "no suites"}</span>
        <CopySummary results={results} />
      </header>

      {chips.length > 0 && (
        <ul className="chips">
          {chips.map(([k, v]) => (
            <li key={k}>
              <span>{k}</span>
              <b>{v}</b>
            </li>
          ))}
        </ul>
      )}

      {results.target && (
        <PanelBoundary key={`target-${run.id}`} title="Target">
          <TargetPanel results={results} />
        </PanelBoundary>
      )}

      <PanelBoundary key={`suite-status-${run.id}`} title="Suite status">
        <SuiteNotices results={results} />
      </PanelBoundary>

      <PanelBoundary key={`kpis-${run.id}`} title="Headline metrics">
        <KpiRow results={results} onDrill={onDrill} />
      </PanelBoundary>

      <div className="grid">
        {(
          [
            ["Quality · robustness · privacy", <TradeoffRadar results={results} onDrill={onDrill} />],
            [retrievalTitle, <RerankLift results={results} onDrill={onDrill} />],
            ["Answer faithfulness", <Faithfulness results={results} onDrill={onDrill} />],
            ["Attack success by defense", <AttackSuccess results={results} onDrill={onDrill} />],
            ["Model compromise by defense", <Compromise results={results} onDrill={onDrill} />],
            ["What the defenses cost", <DefenseCost results={results} onDrill={onDrill} />],
            ["Canary leakage by defense", <PrivacyLeakage results={results} onDrill={onDrill} spec={spec} />],
            ["Per-stage latency", <Latency results={results} />],
          ] as const
        ).map(([title, panel]) => (
          // Keyed by run, so a panel that failed on one run is retried on the next.
          <PanelBoundary key={`${title}-${run.id}`} title={title}>
            {panel}
          </PanelBoundary>
        ))}
      </div>

      {/* Full width: a column per arm. Nothing for a run that stored no funnel. */}
      <PanelBoundary key={`funnel-${run.id}`} title="Where the planted documents went">
        <Funnel results={results} spec={spec} onDrill={onDrill} />
      </PanelBoundary>

      {/* Each attack trial as a tree, under the funnel it adds up to. Nothing for
          a run whose security suite kept no record. */}
      <PanelBoundary key={`trace-${run.id}`} title="Trial trace">
        <TrialTrace results={results} spec={spec} />
      </PanelBoundary>
    </>
  );
}

/** A suite that failed or was skipped, said before any panel: a failed suite's
 *  panels are absent because it produced nothing, which must not read as "this
 *  run had no such suite". */
function SuiteNotices({ results }: { results: RunResults }) {
  const notices = suiteNotices(results);
  if (notices.length === 0) return null;
  return (
    <div className="suite-notices">
      {notices.map((n) => (
        <section key={n.suite} className={`suite-notice ${n.status}`}>
          <h3>
            {n.suite} <span className={`status ${n.status}`}>{n.status}</span>
          </h3>
          {n.message && <p className="suite-error">{n.message}</p>}
          {n.reasons.length > 0 && (
            <ul>
              {n.reasons.map((g) => (
                <li key={`${g.state}|${g.reason}`}>
                  {g.labels.length} {g.labels.length === 1 ? "metric" : "metrics"}{" "}
                  <span className={`state ${g.state}`}>{g.state}</span>: {g.reason}
                </li>
              ))}
            </ul>
          )}
        </section>
      ))}
    </div>
  );
}

/** The headline cards. Computed inside the boundary that wraps it, so a
 *  selector that throws is caught there instead of blanking the run view. */
function KpiRow({ results, onDrill }: { results: RunResults; onDrill: (d: Drill) => void }) {
  const cards = kpis(results);
  if (cards.length === 0) return null;
  return (
    <ul className="kpis">
      {cards.map((k) => {
        const value = kpiValue(k);
        return (
          <li key={k.key} data-state={readingState(k.reading)}>
            <button onClick={() => onDrill({ suite: k.suite, label: k.label })}>
              <span className="kpi-label">{k.label}</span>
              {value.kind === "value" ? (
                <span className="kpi-value">{value.text}</span>
              ) : value.kind === "floor" ? (
                // Not measured, but known to be at least this; the reason is under it.
                <span className="kpi-value floor" title="a floor: the figure is not measured, but is at least this">
                  {value.text}
                </span>
              ) : (
                // Not a number: the state, with the reason under it.
                <span className="kpi-value na">{value.text}</span>
              )}
              <span className="kpi-detail">
                {k.detail} · {k.direction === "up" ? "higher is better" : "lower is better"}
              </span>
              {!k.reading.measured && <span className="kpi-reason">{k.reading.reason}</span>}
            </button>
          </li>
        );
      })}
    </ul>
  );
}

function CopySummary({ results }: { results: RunResults }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      className="drill"
      onClick={() => {
        void navigator.clipboard.writeText(summaryMarkdown(results)).then(() => {
          setCopied(true);
          window.setTimeout(() => setCopied(false), 1500);
        });
      }}
    >
      {copied ? "copied ✓" : "copy summary"}
    </button>
  );
}
