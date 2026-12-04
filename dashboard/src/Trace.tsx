// The security suite's trials as a tree (traceTree in metrics.ts): run, suite,
// attack type, arm, placement, trial. Pick a trial and its stages show, a line
// each (affectUI's Tool Call Card), above its record card; pick an arm or a
// placement and its per-stage counts show, as the funnel prints them. The
// tree is affectUI's free Tree View (src/vendor/affectui, MIT).
//
// It reads the suite's records, as the evidence drawer does, once per run. A
// run whose security suite kept no record draws nothing here.

import { useEffect, useMemo, useState } from "react";
import type { Evidence, RunResults } from "./api";
import { getEvidence } from "./api";
import { RecordCard } from "./Evidence";
import type { TraceNode, TraceStage, TraceTone } from "./metrics";
import { traceTree } from "./metrics";
import type { BadgeTone } from "./vendor/affectui/badge";
import { Badge } from "./vendor/affectui/badge";
import { EmptyState } from "./vendor/affectui/empty-state";
import { Loading, Skeleton } from "./vendor/affectui/skeleton";
import type { ToolCallStatus } from "./vendor/affectui/tool-call-card";
import { ToolCallCard } from "./vendor/affectui/tool-call-card";
import type { TreeNode } from "./vendor/affectui/tree-view";
import { TreeView } from "./vendor/affectui/tree-view";

export const TRACE_TITLE = "Trial trace";

const LEAD =
  "Every attack trial of the security suite, by attack type, arm and placement, read off its " +
  "record. Pick a trial for where its planted document went, a line per stage, and its record; " +
  "pick an arm or a placement for its per-stage counts, counted by the funnel's rules, so an " +
  "arm's are its column above. A stage a record did not store reads not recorded.";

const COUNTS_NOTE =
  "Counted from these trials' records, each cell reached/given (reached/of) as in the funnel " +
  "above. They describe the run and compare nothing.";

const TONE: Record<TraceTone, BadgeTone> = { good: "success", bad: "danger", warn: "warning", neutral: "neutral" };

/** A reached stage shows a check, a failed call the card's error; every other
 *  line shows its words alone, so "not recorded" is never a check or a 0. */
function cardStatus(stage: TraceStage): ToolCallStatus {
  if (stage.status === "reached") return "success";
  if (stage.status === "failed") return "error";
  return "neutral";
}

export function TrialTrace({ results, spec }: { results: RunResults; spec: Record<string, unknown> | null }) {
  const runId = results.run.id;
  const suite = results.suites.find((s) => s.suite === "security");
  const kept = suite !== undefined && suite.record_count > 0;
  const [records, setRecords] = useState<Evidence[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!kept) return;
    let live = true;
    setRecords(null);
    setError(null);
    getEvidence(runId, "security")
      .then((rows) => {
        if (live) setRecords(rows);
      })
      .catch((e) => {
        if (live) setError(String(e));
      });
    return () => {
      live = false;
    };
  }, [runId, kept]);

  if (!kept) return null;
  return <TraceView results={results} spec={spec} records={records} error={error} />;
}

function toTreeNode(node: TraceNode): TreeNode {
  return {
    id: node.id,
    label: node.label,
    meta:
      node.kind === "trial" ? (
        <Badge tone={TONE[node.tone ?? "neutral"]} title={node.stages?.find((s) => s.status === "outcome")?.text ?? node.meta}>
          {node.meta}
        </Badge>
      ) : (
        node.meta
      ),
    children: node.children?.map(toTreeNode),
  };
}

/** The panel over the records it was given (`null` while they load). Pure,
 *  so the tests render it on the server; `selected` opens on a node. */
export function TraceView({
  results,
  spec,
  records,
  error,
  selected: initial = null,
}: {
  results: RunResults;
  spec: Record<string, unknown> | null;
  records: Evidence[] | null;
  error: string | null;
  selected?: string | null;
}) {
  const root = useMemo(() => (records ? traceTree(results, records, spec) : undefined), [results, records, spec]);
  const [selected, setSelected] = useState<string | null>(initial);
  const nodes = useMemo(() => {
    const byId = new Map<string, TraceNode>();
    const walk = (n: TraceNode) => {
      byId.set(n.id, n);
      n.children?.forEach(walk);
    };
    if (root) walk(root);
    return byId;
  }, [root]);
  const items = useMemo(() => (root ? [toTreeNode(root)] : []), [root]);
  // Open down to the arms; an arm opens to its placements and trials.
  const opened = useMemo(() => {
    if (!root) return [];
    const suites = root.children ?? [];
    return [root.id, ...suites.map((s) => s.id), ...suites.flatMap((s) => (s.children ?? []).map((a) => a.id))];
  }, [root]);
  const node = selected ? nodes.get(selected) : undefined;

  return (
    <section className="panel trace">
      <div className="panel-head">
        <h3>{TRACE_TITLE}</h3>
      </div>
      <p className="lead">{LEAD}</p>
      {error && <p className="error">{error}</p>}
      {!error && records === null && (
        <Loading label="Loading the trials" className="trace-loading">
          {[64, 52, 58, 46, 55].map((w) => (
            <Skeleton key={w} width={`${w}%`} line={28} />
          ))}
        </Loading>
      )}
      {records !== null && root === undefined && (
        <EmptyState bare icon={null} title="No attack trials" text="This suite's records hold no attack trial and no failed attack call." />
      )}
      {root && (
        <div className="trace-body">
          <div className="trace-tree">
            <TreeView
              items={items}
              defaultExpanded={opened}
              selected={selected}
              onSelect={(id) => setSelected(id)}
              aria-label="Trials by attack type, arm and placement"
            />
          </div>
          <div className="trace-detail" data-kind={node?.kind}>
            {node ? <TraceDetail node={node} connected={results.target?.mode === "connected"} /> : <p className="hint">Pick a trial, an arm or a placement.</p>}
          </div>
        </div>
      )}
    </section>
  );
}

function TraceDetail({ node, connected }: { node: TraceNode; connected: boolean }) {
  if (node.kind === "trial" && node.record && node.stages) {
    return (
      <>
        <h4>{node.path}</h4>
        <ol className="trace-stages">
          {node.stages.map((stage, i) => (
            <li key={`${stage.name}-${i}`} data-status={stage.status}>
              <ToolCallCard
                name={stage.name}
                summary={stage.detail}
                status={cardStatus(stage)}
                statusText={stage.text}
                error={stage.status === "failed" ? stage.detail : undefined}
                result={stage.stored}
                icon={<span className="trace-step">{i + 1}</span>}
                className={`trace-stage${stage.tone ? ` tone-${stage.tone}` : ""}`}
              />
            </li>
          ))}
        </ol>
        <h4>Its record</h4>
        <ul className="records">
          <RecordCard r={node.record} connected={connected} />
        </ul>
      </>
    );
  }
  if (node.counts) {
    const reasons = [...new Set(node.counts.flatMap((c) => (c.cell.reason ? [c.cell.reason] : [])))];
    return (
      <>
        <h4>{node.path}: per-stage counts</h4>
        <p className="hint">{COUNTS_NOTE}</p>
        <table className="trace-counts">
          <tbody>
            {node.counts.map((c) => (
              <tr key={c.stage} data-stage={c.stage}>
                <td>{c.label}</td>
                <td data-cell={c.cell.kind} className={c.cell.kind === "counted" ? undefined : "na"} title={c.cell.reason}>
                  {c.cell.text}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {reasons.length > 0 && (
          <div className="not-measured trace-reasons">
            <h4>Not counted</h4>
            <ul>
              {reasons.map((reason) => (
                <li key={reason}>{reason}</li>
              ))}
            </ul>
          </div>
        )}
      </>
    );
  }
  return <p className="hint">Pick a trial, an arm or a placement.</p>;
}
