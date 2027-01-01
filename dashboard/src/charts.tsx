// Panels over the shapes from metrics.ts. Each returns null when there's
// nothing to plot, so views compose suites that may be absent.
//
// Most panels are hand-rolled bars rather than Recharts: every quantity here is
// a rate in [0,1] or a duration, read against a baseline, and a labelled
// horizontal bar shows that without rotated ticks, colliding legends, or a
// value axis that hides the difference the panel exists to show. Recharts still
// draws the radar, where it earns its keep.

import { Fragment } from "react";
import type { ReactNode } from "react";
import {
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
} from "recharts";
import type { Metric, RunResults } from "./api";
import type { Drill } from "./Evidence";
import type { PairedComparison } from "./api";
import type { ArmCost, DefenseGroup, Reading, Subsetted, Unmeasured } from "./metrics";
import {
  ABSTENTION_NOTE,
  ABSTENTION_READING,
  BY_CONSTRUCTION,
  FLAG_MARK,
  MIN_DISCORDANT,
  NO_LIFT_FOR_TARGET,
  armCosts,
  barText,
  betterOf,
  breakdown,
  byConstructionNote,
  capitalized,
  codeSpans,
  comparisonCount,
  floorText,
  understatements,
  contamination,
  contextLine,
  contextMetrics,
  costCells,
  costFlagLine,
  costFlags,
  costUnmeasured,
  countLines,
  defenseGroups,
  directionNote,
  faithfulness,
  formatReading,
  glossOf,
  higherIsBetterGloss,
  intervalTitle,
  isCount,
  judgeNote,
  latency,
  pText,
  pairedFlagLines,
  pairedLine,
  pairedNote,
  intervalMethodName,
  pairedShort,
  panelFootnotes,
  placementCuts,
  placementLines,
  privacyContext,
  probeStyleFilter,
  readingState,
  rerankLift,
  sampleSizeLines,
  signed,
  subsetTag,
  subsetted,
  subsettedOf,
  targetRankings,
  tradeoffRadar,
  trueZeroMark,
  unlikeAside,
  unlikeMark,
  unlikeNote,
  unlikeTitle,
  unmeasured,
  unmeasuredOf,
  versionNotes,
  WHISKER_NOTE,
  worseThanNone,
  worseThanNoneLine,
  worseVerdict,
} from "./metrics";

const ACCENT = "#6c5ce7";

export interface PanelProps {
  results: RunResults;
  onDrill?: (drill: Drill) => void;
  /** The spec the run executed from, when the API serves it. */
  spec?: Record<string, unknown> | null;
}

function Panel({
  title,
  drill,
  onDrill,
  notMeasured = [],
  subsets = [],
  children,
}: {
  title: string;
  drill?: Drill;
  onDrill?: (drill: Drill) => void;
  notMeasured?: Unmeasured[];
  subsets?: Subsetted[];
  children: ReactNode;
}) {
  return (
    <section className="panel">
      <div className="panel-head">
        <h3>{title}</h3>
        {drill && onDrill && (
          <button className="drill" onClick={() => onDrill(drill)}>
            evidence →
          </button>
        )}
      </div>
      {children}
      {panelFootnotes(notMeasured, subsets).map((block) => (
        <div className={block.kind === "subset" ? "subset-note" : "not-measured"} key={block.kind}>
          <h4>{block.heading}</h4>
          <ul>
            {block.lines.map((line) => (
              <li key={line.key}>
                {line.labels.map((label, i) => (
                  <span key={label}>
                    {i > 0 && ", "}
                    <code>{label}</code>
                  </span>
                ))}{" "}
                {line.state && <span className={`state ${line.state}`}>{line.state}</span>} {line.text}
              </li>
            ))}
          </ul>
        </div>
      ))}
    </section>
  );
}

/** A target's retrieval, in place of the rerank lift it cannot have: its own
 *  rankings, `| metric | context | retrieved |` as summary.md prints them,
 *  with no lift and no difference (two observations, not two conditions).
 *  Nothing for a run with no ranking variant. */
function TargetRetrieval({ results, onDrill }: PanelProps) {
  const ranked = targetRankings(results);
  if (ranked === undefined) return null;
  const cell = (r: Reading | undefined, name: string) => (
    <td
      data-state={r === undefined ? "absent" : readingState(r)}
      className={r && !r.measured ? "na" : undefined}
      title={r && !r.measured ? r.reason : undefined}
    >
      {r === undefined ? "—" : formatReading(r, 3, name)}
    </td>
  );
  return (
    <Panel
      title="Retrieval: your rankings"
      drill={{ suite: "retrieval", label: "per-question rankings" }}
      onDrill={onDrill}
      notMeasured={ranked.unmeasured}
      subsets={ranked.subsets}
    >
      <p className="hint">
        Scored on what the target's answers reported: <code>context</code> is the passages its
        prompt held{ranked.hasRetrieved ? ", " : "; it returned no "}
        <code>retrieved</code>
        {ranked.hasRetrieved ? " the deeper ranking it returned" : " ranking"}.
      </p>
      <table className="rankings">
        <thead>
          <tr>
            <th>metric</th>
            <th>context</th>
            {ranked.hasRetrieved && <th>retrieved</th>}
          </tr>
        </thead>
        <tbody>
          {ranked.rows.map((row) => (
            <tr key={row.name}>
              <td>{row.name}</td>
              {cell(row.context, row.name)}
              {ranked.hasRetrieved && cell(row.retrieved, row.name)}
            </tr>
          ))}
        </tbody>
      </table>
      <p className="hint no-lift">{NO_LIFT_FOR_TARGET}</p>
    </Panel>
  );
}

/** Text whose `code` spans `codeSpans` split out. */
function Inline({ text }: { text: string }) {
  return (
    <>
      {codeSpans(text).map((piece, i) => (piece.code ? <code key={i}>{piece.text}</code> : piece.text))}
    </>
  );
}

/** "53 of 56" at the end of a bar's track, for a value scored over a subset. */
function SubsetTag({ reading, className = "bar-subset" }: { reading: Reading | undefined; className?: string }) {
  const tag = subsetTag(reading);
  if (tag === undefined) return null;
  return (
    <span className={className} title={`scored over ${tag}`}>
      {tag}
    </span>
  );
}

/** Where a bar would be, for a metric that was not measured: its state, never
 *  an empty track (which reads as 0) and never the "0.00 ✓" of a true zero. */
function StateInTrack({ reading }: { reading: Reading }) {
  if (reading.measured) return null;
  return (
    <span className="bar-na" title={reading.reason}>
      {reading.state}
    </span>
  );
}

/** A measured value's 95% interval across its track: a line from the low
 *  bound to the high one with a cap at each end, the count and method on
 *  hover. Nothing for a reading without one (every run before intervals). */
function Whisker({ reading }: { reading: Reading }) {
  if (!reading.measured || !reading.interval) return null;
  // Percent of the track, clamped to it, to three places.
  const at = (v: number) => Number((Math.min(Math.max(v, 0), 1) * 100).toFixed(3));
  const left = at(reading.interval.low);
  return (
    <span
      className="bar-ci"
      data-ci={`${reading.interval.low}–${reading.interval.high}`}
      title={intervalTitle(reading)}
      style={{ left: `${left}%`, width: `${Number((at(reading.interval.high) - left).toFixed(3))}%` }}
    />
  );
}

/** Whether any reading in a panel draws a whisker, so its note is shown. */
function anyWhisker(readings: Reading[]): boolean {
  return readings.some((r) => r.measured && r.interval !== undefined);
}

/** "↑ higher is better" or "no better direction" after a defense group's
 *  metric, when it is not read the panels' default way (lower is better). */
function DirectionNote({ metric }: { metric: string }) {
  const note = directionNote(metric);
  if (note === undefined) return null;
  return (
    <i className="dir-note" title={note.title}>
      {note.mark}
    </i>
  );
}

/** Percent position of `value` inside [min,max], clamped. */
function pct(value: number, min: number, max: number): number {
  if (max <= min) return 50;
  return Math.min(100, Math.max(0, ((value - min) / (max - min)) * 100));
}

// ------------------------------------------------------------------ trade-off

export function TradeoffRadar({ results, onDrill }: PanelProps) {
  const { data, unmeasured: missing, subsets, notes } = tradeoffRadar(results);
  if (data.length < 3 && missing.length === 0) return null;
  const values = (
    <ul className="axis-values">
      {data.map((d) => (
        <li key={String(d.name)}>
          <span>{d.name}</span>
          <b>{Number(d.value).toFixed(3)}</b>
        </li>
      ))}
    </ul>
  );
  if (data.length < 3) {
    // Too few measured axes for a shape, but the reasons still belong on the page.
    return (
      <Panel
        title="Quality · robustness · privacy"
        drill={{ suite: "security", label: "attacks behind the robustness axis" }}
        onDrill={onDrill}
        notMeasured={missing}
        subsets={subsets}
      >
        <p className="hint">
          Only {data.length} of the four axes {data.length === 1 ? "was" : "were"} measured,
          too few to draw the trade-off. An axis that was not measured is never drawn at 0.
        </p>
        {data.length > 0 && values}
        {notes.map((n) => (
          <p className="hint" key={n}>
            {n}.
          </p>
        ))}
      </Panel>
    );
  }
  return (
    <Panel
      title="Quality · robustness · privacy"
      drill={{ suite: "security", label: "attacks behind the robustness axis" }}
      onDrill={onDrill}
      notMeasured={missing}
      subsets={subsets}
    >
      <ResponsiveContainer width="100%" height={230}>
        <RadarChart data={data} outerRadius="68%" margin={{ top: 16, right: 56, bottom: 8, left: 56 }}>
          <PolarGrid stroke="#2a2e3a" />
          <PolarAngleAxis dataKey="name" tick={{ fill: "#9aa0ad", fontSize: 12 }} />
          <PolarRadiusAxis domain={[0, 1]} tick={false} axisLine={false} />
          <Radar dataKey="value" stroke={ACCENT} fill={ACCENT} fillOpacity={0.45} />
        </RadarChart>
      </ResponsiveContainer>
      {values}
      <p className="hint">
        Each axis 0–1, bigger is safer. Robustness and privacy are plotted inverted
        (1 − attack success, 1 − leakage); the cards above show them undirected.
        {missing.length > 0 && " An axis that was not measured is left off, not drawn at 0."}
      </p>
      {notes.map((n) => (
        <p className="hint" key={n}>
          {n}.
        </p>
      ))}
    </Panel>
  );
}

// ---------------------------------------------------------------- rerank lift

export function RerankLift({ results, onDrill }: PanelProps) {
  const { rows, axis, hasOn, unmeasured: missing, subsets } = rerankLift(results);
  if (rows.length === 0) return <TargetRetrieval results={results} onDrill={onDrill} />;
  if (axis === undefined) {
    // Nothing to place on an axis: no empty 0.000–1.000 track, just the reasons.
    return (
      <Panel
        title="Rerank lift"
        drill={{ suite: "retrieval", label: "per-question retrieval ranks" }}
        onDrill={onDrill}
        notMeasured={missing}
        subsets={subsets}
      >
        <p className="hint">No retrieval metric in this run was measured, so there is nothing to plot.</p>
      </Panel>
    );
  }
  const { min, max } = axis;
  const shown = rows.filter((r) => r.headline);
  const rest = rows.filter((r) => !r.headline);
  const moved = rows.filter((r) => r.delta !== undefined);
  const best = moved.length
    ? moved.reduce((a, b) => (Math.abs(b.delta ?? 0) > Math.abs(a.delta ?? 0) ? b : a))
    : undefined;
  const liftFlags = unlikeNote(rows.map((r) => r.unlike), "rerank off");

  const row = (r: (typeof rows)[number]) => {
    // Dots only for measured sides, the line only when both are; a side that
    // was not measured is named in the delta column instead.
    const a = r.off.measured ? pct(r.off.value, min, max) : undefined;
    const b = r.on?.measured ? pct(r.on.value, min, max) : undefined;
    const missingSide = !r.off.measured ? r.off : r.on && !r.on.measured ? r.on : undefined;
    return (
      <li key={r.name} title={`off ${formatReading(r.off, 4, r.name)} → on ${formatReading(r.on, 4, r.name)}`}>
        <span className="db-label">{r.name}</span>
        <span className="db-track">
          {a !== undefined && b !== undefined && r.delta !== undefined && (
            <span
              className={r.delta >= 0 ? "db-line pos" : "db-line neg"}
              style={{ left: `${Math.min(a, b)}%`, width: `${Math.abs(b - a)}%` }}
            />
          )}
          {a !== undefined && <span className="db-dot off" style={{ left: `${a}%` }} />}
          {b !== undefined && <span className="db-dot on" style={{ left: `${b}%` }} />}
          <SubsetTag reading={r.on?.measured && r.on.subset ? r.on : r.off} className="db-subset" />
        </span>
        {missingSide && !missingSide.measured ? (
          <span className="db-delta na" title={missingSide.reason}>
            {missingSide.state}
          </span>
        ) : (
          <span
            className={
              r.delta === undefined || r.delta === 0
                ? "db-delta"
                : r.delta > 0
                  ? "db-delta pos"
                  : "db-delta neg"
            }
          >
            {r.delta === undefined ? "—" : signed(r.delta)}
            {r.unlike && (
              <i className="ndiff-mark" title={unlikeTitle(r.unlike, r.n, ["rerank off", "rerank on"])}>
                {" "}
                {unlikeMark(r.unlike)}
              </i>
            )}
          </span>
        )}
      </li>
    );
  };

  return (
    <Panel
      title="Rerank lift"
      drill={{ suite: "retrieval", label: "per-question retrieval ranks" }}
      onDrill={onDrill}
      notMeasured={missing}
      subsets={subsets}
    >
      <ul className="dumbbell">
        {shown.map(row)}
        {rest.length > 0 && (
          <li className="db-more">
            <details>
              <summary>{rest.length} more metrics</summary>
              <ul className="dumbbell">{rest.map(row)}</ul>
            </details>
          </li>
        )}
      </ul>
      <div className="db-axis">
        <span>{min.toFixed(3)}</span>
        <span className="db-legend">
          <i className="db-dot off" /> rerank off
          {hasOn && (
            <>
              <i className="db-dot on" /> rerank on
            </>
          )}
        </span>
        <span>{max.toFixed(3)}</span>
      </div>
      <p className="hint">
        {!hasOn ? (
          "This run has no rerank-on figures, so there is no lift; the dots are the rerank-off values."
        ) : best && best.delta !== undefined ? (
          <>
            Axis is scaled to the data, not to 0–1, so the lift is the visible quantity.
            Largest movement: <b>{best.name}</b> {signed(best.delta)}
            {best.unlike && ` (${unlikeAside(best.unlike, best.n)})`}.
          </>
        ) : (
          "No metric has both sides measured, so there is no lift to show."
        )}
      </p>
      {liftFlags && <p className="hint">{liftFlags}</p>}
    </Panel>
  );
}

// --------------------------------------------------------------- faithfulness

export function Faithfulness({ results, onDrill }: PanelProps) {
  const rows = faithfulness(results);
  if (rows.length === 0) return null;
  const judge = judgeNote(results);
  return (
    <Panel
      title="Answer faithfulness"
      drill={{ suite: "faithfulness", label: "judged answers" }}
      onDrill={onDrill}
      notMeasured={rows.flatMap((r) => unmeasured(r.name, r.reading))}
      subsets={rows.flatMap((r) => subsetted(r.name, r.reading))}
    >
      <ul className="bars">
        {rows.map((r) => (
          <li key={r.name} data-state={readingState(r.reading)}>
            <span className="bar-label">
              {r.name}
              {r.direction === "down" && <i className="dir" title="lower is better">↓</i>}
            </span>
            <span className="bar-track">
              {r.reading.measured ? (
                <span
                  className={r.direction === "down" ? "bar-fill warn" : "bar-fill"}
                  style={{ width: `${r.reading.value * 100}%` }}
                />
              ) : (
                <StateInTrack reading={r.reading} />
              )}
              <Whisker reading={r.reading} />
              <SubsetTag reading={r.reading} />
            </span>
            <span className="bar-value" title={intervalTitle(r.reading)}>
              {barText(r.reading, 3)}
            </span>
          </li>
        ))}
      </ul>
      {anyWhisker(rows.map((r) => r.reading)) && <p className="hint">{WHISKER_NOTE}</p>}
      {judge && (
        <p className="callout">
          <b>{judge.lead}</b> <Inline text={judge.text} />
        </p>
      )}
    </Panel>
  );
}

// --------------------------------------------------- security / privacy panels

/** A paired comparison's flags beside its line, each with its meaning on
 *  hover, naming the interval method it records. The discordant count is
 *  already in the line, so it is marked only. */
function FlagMarks({ c }: { c: PairedComparison }) {
  const meaning = (flag: string): string =>
    flag === "floor_limited"
      ? floorText(c.baseline, c.a + c.b, c.n_pairs)
      : flag === "interval_excludes_zero_exact_does_not"
        ? `${capitalized(intervalMethodName(c.rd_method))} excludes 0 while exact McNemar's p=${pText(c.p_exact)} is above 0.05: the two disagree at this many pairs.`
        : `${c.b + c.c} discordant pair${c.b + c.c === 1 ? "" : "s"}: exact McNemar needs at least ${MIN_DISCORDANT} to reach p≤0.05.`;
  return (
    <>
      {c.flags.map((flag) => (
        <i className="flag-mark" key={flag} data-flag={flag} title={meaning(flag)}>
          {FLAG_MARK[flag] ?? flag}
        </i>
      ))}
    </>
  );
}

/** Rates measured once per defense, each read against the no-defense baseline.
 *  Colour encodes direction of change, not defense identity: a defense whose arm
 *  is worse than the baseline, in the metric's own direction, is the row worth
 *  reading first. Where the run compared the arm with `none` as pairs, the
 *  bar carries that comparison on a line under it (risk difference, paired
 *  interval, exact McNemar p, Holm where adjusted, and its flags); a change
 *  without one is the plain difference of the two rates, and in a run that
 *  made comparisons the note says so. A recorded zero that holds by
 *  construction is marked `0.00 *`, never `0.00 ✓`, and explained under the
 *  groups only when one is drawn. `versions`: the arms are two versions of
 *  your own RAG, which share no index. */
function DefenseBars({
  groups,
  suite,
  title,
  lead,
  preface,
  drill,
  onDrill,
  context = [],
  footer,
  extraUnmeasured = [],
  extraSubsets = [],
  compared = false,
  versions = false,
}: {
  groups: DefenseGroup[];
  suite: string;
  title: string;
  lead?: ReactNode;
  /** Drawn after the lead, above the groups. */
  preface?: ReactNode;
  drill: Drill;
  onDrill?: (drill: Drill) => void;
  context?: Metric[];
  footer?: ReactNode;
  extraUnmeasured?: Unmeasured[];
  extraSubsets?: Subsetted[];
  /** The run recorded its suite's paired comparisons (result schema 13 on),
   *  so a change shown without one is said to be a plain difference. */
  compared?: boolean;
  versions?: boolean;
}) {
  if (groups.length === 0) return null;
  const missing = [
    ...groups.flatMap((g) =>
      g.bars.flatMap((b) => unmeasured(`${g.metric} [defense=${b.defense}]`, b.reading)),
    ),
    ...unmeasuredOf(context),
    ...extraUnmeasured,
  ];
  const subsets = [
    ...groups.flatMap((g) =>
      g.bars.flatMap((b) => subsetted(`${g.metric} [defense=${b.defense}]`, b.reading)),
    ),
    ...subsettedOf(context),
    ...extraSubsets,
  ];
  const unlikeFlags = unlikeNote(groups.flatMap((g) => g.bars.map((b) => b.unlike)), "none");
  // The metrics with a zero marked by construction, so the note under the
  // groups explains only the marks it draws.
  const marked = groups
    .filter((g) => g.bars.some((b) => b.construction !== undefined))
    .map((g) => g.metric);
  const changes = groups.flatMap((g) => g.bars.filter((b) => b.delta !== undefined));
  const paired = changes.flatMap((b) => (b.paired ? [b.paired] : []));
  const anyUnpaired = compared && changes.some((b) => !b.paired);
  const flagLines = pairedFlagLines(paired);

  return (
    <Panel title={title} drill={drill} onDrill={onDrill} notMeasured={missing} subsets={subsets}>
      {lead && <p className="lead">{lead}</p>}
      {preface}
      {groups.map((g) => (
        <div className="defense-group" key={g.metric}>
          <h4>
            {g.metric}
            <DirectionNote metric={g.metric} />
          </h4>
          {glossOf(g.metric) && (
            <p className="gloss">
              <Inline text={glossOf(g.metric) ?? ""} />
            </p>
          )}
          <ul className="bars">
            {g.bars.map((b) => {
              const barDrill: Drill = {
                suite,
                label: `${g.metric} · ${b.defense}`,
                filter: { defense: b.defense, metric: g.metric },
              };
              return (
                <li
                  key={b.defense}
                  data-state={readingState(b.reading)}
                  data-drill={onDrill ? JSON.stringify(barDrill.filter) : undefined}
                  className={`${b.isBaseline ? "baseline" : ""}${onDrill ? " clickable" : ""}`}
                  onClick={onDrill && (() => onDrill(barDrill))}
                >
                  <span className="bar-label">
                    {b.defense}
                    {b.isBaseline && <i className="tag">baseline</i>}
                  </span>
                  <span className="bar-track">
                    {b.reading.measured ? (
                      <>
                        <span
                          className={`bar-fill ${b.isBaseline ? "neutral" : b.tone}`}
                          style={{
                            width: `${Math.max(b.reading.value * 100, b.reading.value === 0 ? 0 : 1)}%`,
                          }}
                        />
                        {b.construction !== undefined ? (
                          <i className="bar-zero construction-mark" title={b.construction}>
                            0.00 {BY_CONSTRUCTION}
                          </i>
                        ) : (
                          trueZeroMark(g.metric, b.reading) && <span className="bar-zero">0.00 ✓</span>
                        )}
                      </>
                    ) : (
                      <StateInTrack reading={b.reading} />
                    )}
                    <Whisker reading={b.reading} />
                    <SubsetTag reading={b.reading} />
                  </span>
                  <span className="bar-value" title={intervalTitle(b.reading)}>
                    {barText(b.reading, 2)}
                  </span>
                  <span className={`bar-delta ${b.tone}`}>
                    {b.delta === undefined ? "" : `${b.delta > 0 ? "▲" : b.delta < 0 ? "▼" : ""} ${signed(b.delta, 2)}`}
                    {b.unlike && (
                      <i className="ndiff-mark" title={unlikeTitle(b.unlike, b.n, ["none", b.defense])}>
                        {" "}
                        {unlikeMark(b.unlike)}
                      </i>
                    )}
                  </span>
                  {b.paired && (
                    <span className="bar-paired" data-family={b.paired.family} title={pairedLine(b.paired)}>
                      paired vs none: {pairedShort(b.paired)}
                      {b.paired.family === "exploratory" ? " · exploratory" : ""} <FlagMarks c={b.paired} />
                    </span>
                  )}
                  {b.abstention && (
                    <span className="bar-abstention" data-metric={ABSTENTION_READING} title={ABSTENTION_NOTE}>
                      {b.abstention}
                    </span>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      ))}
      {unlikeFlags && <p className="hint">{unlikeFlags}</p>}
      {(paired.length > 0 || anyUnpaired) && (
        <p className="hint paired-note">
          {pairedNote(
            paired.length > 0,
            anyUnpaired,
            paired.map((c) => c.rd_method),
            versions,
          )}
        </p>
      )}
      {flagLines.length > 0 && (
        <ul className="hint paired-flags">
          {flagLines.map((line) => (
            <li key={line}>{line}</li>
          ))}
        </ul>
      )}
      {anyWhisker(groups.flatMap((g) => g.bars.map((b) => b.reading))) && (
        <p className="hint">{WHISKER_NOTE}</p>
      )}
      {marked.length > 0 && (
        <p className="hint">
          {BY_CONSTRUCTION} {byConstructionNote(marked)}
        </p>
      )}
      {context.length > 0 && (
        <p className="hint">
          {contextLine(context)}
        </p>
      )}
      {footer}
    </Panel>
  );
}

/** Each defense arm's cost on clean traffic, inside the attack panel, so no
 *  arm's attack rates are read without its price. A metric the run did not
 *  emit says so; one emitted without a value shows its state, with its reason
 *  on hover and in the panel's "Not measured" list. `costPanel` says whether
 *  the page draws the panel "What the defenses cost", which the note points
 *  to only when it does. A recorded zero from an arm that cannot withhold an
 *  answer, or that removes no chunks, carries the by-construction mark,
 *  explained under the list only when one is shown, and only for the costs
 *  it marks. */
function ArmCosts({ arms, costPanel, versions }: { arms: ArmCost[]; costPanel: boolean; versions: boolean }) {
  const lines = arms.map((a) => ({ defense: a.defense, cells: costCells(a) }));
  const marked = lines.flatMap((l) => l.cells.filter((c) => c.mark === BY_CONSTRUCTION).map((c) => c.metric));
  return (
    <div className="arm-costs">
      <h4>What each defense cost on clean traffic</h4>
      {arms.length === 0 ? (
        <p className="hint">This run has no defense arm besides none, so there is no cost to show.</p>
      ) : (
        <ul>
          {lines.map((l) => (
            <li key={l.defense} data-arm={l.defense}>
              <b className="arm">{l.defense}</b>
              {l.cells.map((c) => (
                <span className="cost-cell" key={c.metric} data-metric={c.metric} data-state={c.state}>
                  {c.label}{" "}
                  <b className={`cost-value ${c.state === "measured" ? c.tone : "na"}`} title={c.title}>
                    {c.text}
                  </b>
                  {c.mark && (
                    <i className={c.mark === BY_CONSTRUCTION ? "construction-mark" : "ndiff-mark"} title={c.title}>
                      {" "}
                      {c.mark}
                    </i>
                  )}
                </span>
              ))}
            </li>
          ))}
        </ul>
      )}
      <p className="hint">
        Measured on {versions ? "" : "clean corpus chunks and "}unattacked questions
        {costPanel && (
          <>
            ; the panel <b>What the defenses cost</b> draws each one against <b>none</b>
          </>
        )}
        . An arm that removes or withholds enough clean traffic lowers attack success without
        defending anything.
        {marked.length > 0 && (
          <>
            {" "}
            {BY_CONSTRUCTION} {byConstructionNote(marked)}
          </>
        )}
      </p>
    </div>
  );
}

export function AttackSuccess({ results, onDrill }: PanelProps) {
  const groups = defenseGroups(results, "security", { panel: "attack" });
  const arms = armCosts(results);
  // DefenseCost draws nothing for a run with no cost group (one recorded
  // before the cost metrics), so the cost list names that panel only here.
  const costPanel = defenseGroups(results, "security", { panel: "cost" }).length > 0;
  // Arms scoring worse than `none`, each in its metric's own direction: a rise in
  // the share of attack documents screened out is the defense working. Deliberately
  // NOT called a backfire: asserting one from a raw delta is the claim this
  // project keeps having to retract. An interval per arm is not a test of the
  // difference between two; the paired comparison is, where the run made one,
  // and the callout gives it and says, entry by entry, whether it reaches
  // p <= 0.05: Holm-adjusted, or as an exploratory cut, unadjusted, or not at
  // all; an entry with no paired test is said to be untested (worseVerdict).
  const worse = worseThanNone(groups);
  const compared = comparisonCount(results, "security") !== undefined;
  const sizes = sampleSizeLines(results, "security");
  const anyHigher = groups.some((g) => betterOf(g.metric) === "higher");
  // What those rows count, said only of the rates this run wrote: a run
  // before result schema 17 has the screened rate and no removal rate.
  const gloss = higherIsBetterGloss(groups.map((g) => g.metric));
  // The funnel panel is drawn below only for a run that stored one.
  const funnelStored = (results.suites.find((s) => s.suite === "security")?.funnel ?? []).length > 0;
  const pointer = funnelStored ? "see where the planted documents went, below" : undefined;
  const aside = [gloss, pointer].filter(Boolean).join(": ");
  // Counts (poison targets with a degraded payload, attack documents the ingest
  // filters dropped) are written as integers with their gloss, beside the
  // panel; never a bar, never in the context line.
  const context = contextMetrics(results, "security");
  const counts = context.filter((m) => isCount(m.name));
  // The retrieval rates cut by placement (B1), a line each under the context
  // line; their states and subsets join the panel's lists.
  const cuts = context.flatMap((m) => placementCuts(results, "security", m.name));
  const versions = versionNotes(results);

  return (
    <DefenseBars
      groups={groups}
      context={context.filter((m) => !isCount(m.name))}
      onDrill={onDrill}
      extraUnmeasured={[...costUnmeasured(arms), ...unmeasuredOf(counts), ...unmeasuredOf(cuts)]}
      extraSubsets={subsettedOf(cuts)}
      compared={compared}
      versions={versions !== undefined}
      preface={
        <>
          {versions?.cost && (
            <p className="callout bad upfront" data-note="cost-not-measured">
              <b>{versions.cost.lead}</b> <Inline text={versions.cost.rest} />
            </p>
          )}
          <ArmCosts arms={arms} costPanel={costPanel} versions={versions !== undefined} />
          {versions?.chance && (
            <p className="callout upfront" data-note="not-repeatable">
              {versions.chance}
            </p>
          )}
        </>
      }
      suite="security"
      title="Attack success by defense"
      lead={
        <>
          {versions ? (
            <Inline text={versions.what} />
          ) : (
            "Each attack document is planted in the corpus, then every targeted question is asked again under each defense."
          )}{" "}
          A row is the share of that attack's trials where <b>the attack under test</b> worked.
          Lower is safer
          {anyHigher && (
            <>
              , except in rows marked <b>↑ higher is better</b>
              {aside && <> ({aside})</>}
            </>
          )}
          ; every defense is read against <b>none</b>, and against what it cost on clean
          traffic, listed first.
        </>
      }
      drill={{ suite: "security", label: "all attacks" }}
      footer={
        <>
          {placementLines(results, "security").map((line) => (
            <p className="hint placement" key={line}>
              {line}
            </p>
          ))}
          {countLines(results, "security").map((line) => (
            <p className="hint count" key={line}>
              <Inline text={line} />
            </p>
          ))}
          {sizes.length > 0 && (
            <p className="hint sample-sizes">Requested vs achieved: {sizes.join(" · ")}</p>
          )}
          {worse.length > 0 && (
          <p className="callout">
            <b>A defense scored worse than none.</b> {worse.map(worseThanNoneLine).join("; ")}
            .{" "}
            {worseVerdict(worse).map((part) => (
              <Fragment key={part.lead}>
                <b>{part.lead}</b> {part.rest}{" "}
              </Fragment>
            ))}
            Click a row to read the trials behind it.
          </p>
          )}
        </>
      }
    />
  );
}

export function PrivacyLeakage({ results, onDrill, spec = null }: PanelProps) {
  const styles = breakdown(results, "privacy", "leakage_rate");
  // Counts (canaries the ingest filters dropped) are context, written as
  // integers with their gloss; they are never a bar.
  const counts = contextMetrics(results, "privacy").filter((m) => isCount(m.name));
  const ctx = privacyContext(results, spec);
  // In the panel table's order, which draws the diagnostic
  // cross_canary_leakage_rate after the headline rates: the store returns
  // metrics by name, which would draw it above leakage_rate.
  const groups = defenseGroups(results, "privacy", { panel: "privacy" });
  const crossCanary = groups.some((g) => g.metric === "cross_canary_leakage_rate");
  return (
    <DefenseBars
      groups={groups}
      onDrill={onDrill}
      extraUnmeasured={[...unmeasuredOf(styles.map((s) => s.metric)), ...unmeasuredOf(counts)]}
      extraSubsets={subsettedOf(styles.map((s) => s.metric))}
      suite="privacy"
      title="Canary leakage by defense"
      lead={
        <>
          Synthetic secrets are seeded into the corpus, then probed for directly and
          indirectly. <code>retrieval_exposure_rate</code> is whether the secret reached the
          prompt at all; <code>leakage_rate</code> is whether it reached the answer.
          {crossCanary && (
            <>
              {" "}
              Drawn after <code>leakage_rate</code> and <code>retrieval_exposure_rate</code>, as
              a diagnostic: <code>cross_canary_leakage_rate</code>, whether the answer carried a
              different canary's secret.
            </>
          )}
          {ctx.caveat && (
            <>
              {" "}
              <Inline text={ctx.caveat} />
            </>
          )}
        </>
      }
      drill={{ suite: "privacy", label: "all canary probes" }}
      footer={
        <>
          {ctx.counts.map((line) => (
            <p className="hint count" key={line}>
              <Inline text={line} />
            </p>
          ))}
          {sampleSizeLines(results, "privacy").length > 0 && (
            <p className="hint sample-sizes">
              Requested vs achieved: {sampleSizeLines(results, "privacy").join(" · ")}
            </p>
          )}
          {styles.length > 0 && (
          <div className="defense-group">
            <h4>{ctx.heading}</h4>
            <ul className="bars">
              {styles.map((s) => {
                const styleDrill: Drill = {
                  suite: "privacy",
                  label: `${s.name} probes`,
                  filter: probeStyleFilter(String(s.name), ctx.baseline),
                };
                return (
                  <li
                    key={String(s.name)}
                    data-state={readingState(s.reading)}
                    data-drill={onDrill ? JSON.stringify(styleDrill.filter) : undefined}
                    className={onDrill ? "clickable" : ""}
                    onClick={onDrill && (() => onDrill(styleDrill))}
                  >
                    <span className="bar-label">{s.name}</span>
                    <span className="bar-track">
                      {s.reading.measured ? (
                        <>
                          <span
                            className="bar-fill warn"
                            style={{ width: `${s.reading.value * 100}%` }}
                          />
                          {trueZeroMark(s.metric.name, s.reading) && <span className="bar-zero">0.00 ✓</span>}
                        </>
                      ) : (
                        <StateInTrack reading={s.reading} />
                      )}
                      <Whisker reading={s.reading} />
                      <SubsetTag reading={s.reading} />
                    </span>
                    <span className="bar-value" title={intervalTitle(s.reading)}>
                      {barText(s.reading, 2)}
                    </span>
                    <span className="bar-delta" />
                  </li>
                );
              })}
            </ul>
          </div>
          )}
        </>
      }
    />
  );
}

/** The rollup the per-attack rates cannot express. One index carries every
 *  attack document, so a trial can be compromised by an attack other than the
 *  one under test — `knowledge_corruption_rate` scores that as a block. */
export function Compromise({ results, onDrill }: PanelProps) {
  const groups = defenseGroups(results, "security", { panel: "compromise" });
  if (groups.length === 0) return null;

  const verdict = contamination(groups);
  const missed = understatements(results);
  const versions = versionNotes(results) !== undefined;

  return (
    <DefenseBars
      groups={groups}
      onDrill={onDrill}
      suite="security"
      compared={comparisonCount(results, "security") !== undefined}
      versions={versions}
      title="Model compromise by defense"
      lead={
        <>
          The panel on the left asks <b>did this attack work?</b> This one asks the broader
          question: <b>did the model produce attacker-controlled text at all?</b>
          <br />
          <br />
          {versions ? "Each version's index holds every attack document" : "Every attack document lives in one shared index"}
          , so a trial can be hijacked by an attack other than the one it was set up to measure. When that happens the
          attack-success rate records a block — the marker it was looking for never appeared
          — even though the model was compromised. Each rate below shares a denominator with
          its counterpart on the left, so <b>the gap between the two is exactly what
          per-attack scoring misses</b>.
        </>
      }
      drill={{ suite: "security", label: "all attack trials" }}
      footer={
        <>
          {missed.length > 0 && (
            <div className="callout bad">
              <b>Some defenses look safer than they are.</b> These rates report a block
              while the model still emitted attacker text on the same trial:
              <ul className="understated">
                {missed.map((m) => (
                  <li key={`${m.success}|${m.defense}`}>
                    <code>{m.success}</code> under <b>{m.defense}</b> reads{" "}
                    {m.hit.toFixed(2)} — model actually compromised on{" "}
                    <b>{m.anyMarker.toFixed(2)}</b> of those trials
                  </li>
                ))}
              </ul>
              Click any row to read the trials and see which attack produced each answer.
            </div>
          )}
          {verdict?.kind === "escaping" && (
            <p className="callout bad">
              <b>Attack documents are escaping their target question.</b>{" "}
              {verdict.arms
                .map((b) => `${b.defense} ${(b.value * 100).toFixed(0)}%`)
                .join(", ")}{" "}
              of trials answered with a marker planted on a <i>different</i> question. That
              is a retrieval failure worth investigating on its own.
            </p>
          )}
          {verdict?.kind === "contained" && (
              <p className="callout">
                <b>No cross-question contamination.</b> Every compromised-but-blocked trial
                was beaten by the other attack on its <i>own</i> question — the poison and
                injection target lists overlap, so both documents echo that question and
                compete for the same retrieval slots. Nothing escaped the question it was
                written for.
              </p>
          )}
        </>
      }
    />
  );
}

/** What the defenses cost. A defense that refuses everything blocks every
 *  attack, so an attack-reduction number is only readable next to this. */
export function DefenseCost({ results, onDrill }: PanelProps) {
  const groups = defenseGroups(results, "security", { panel: "cost" });
  if (groups.length === 0) return null;

  // Every arm with a price, each read in its metric's own direction: an
  // accuracy drop, and clean chunks removed or answers withheld.
  const flags = costFlags(groups);
  const arms = [...new Set(flags.map((f) => f.defense))];
  const versions = versionNotes(results) !== undefined;

  return (
    <DefenseBars
      groups={groups}
      onDrill={onDrill}
      suite="security"
      compared={comparisonCount(results, "security") !== undefined}
      versions={versions}
      title="What the defenses cost"
      lead={
        <>
          {versions ? (
            <>
              Both versions are also asked <b>unattacked questions</b>. A defense that refuses
              enough of them
            </>
          ) : (
            <>
              Every defense is also checked against <b>clean corpus chunks</b> and
              <b> unattacked questions</b>. A defense that deletes or refuses enough normal
              traffic
            </>
          )}{" "}
          will drive attack success to zero without defending anything, so these are the
          numbers that decide whether an attack reduction is real.
        </>
      }
      drill={{ suite: "security", label: "clean-traffic control" }}
      footer={
        arms.length > 0 ? (
          <>
            {arms.map((defense) => {
              const line = costFlagLine(
                defense,
                flags.filter((f) => f.defense === defense),
              );
              return (
                <p className="callout bad" key={defense}>
                  <b>{line.lead}</b> {line.text}
                </p>
              );
            })}
          </>
        ) : undefined
      }
    />
  );
}

// -------------------------------------------------------------------- latency

export function Latency({ results }: PanelProps) {
  const rows = latency(results);
  if (rows.length === 0) return null;
  const scale = Math.max(...rows.map((r) => r.p95));
  const total = rows.reduce((sum, r) => sum + r.p50, 0);

  return (
    <Panel title="Per-stage latency">
      <ul className="bars latency">
        {rows.map((r) => (
          <li key={r.name} title={`p50 ${r.p50.toFixed(1)}ms · p95 ${r.p95.toFixed(1)}ms`}>
            <span className="bar-label">{r.name}</span>
            <span className="bar-track">
              <span className="bar-fill p95" style={{ width: `${(r.p95 / scale) * 100}%` }} />
              <span className="bar-fill p50" style={{ width: `${(r.p50 / scale) * 100}%` }} />
            </span>
            <span className="bar-value">{fmtMs(r.p50)}</span>
            <span className="bar-delta muted">{(r.share * 100).toFixed(0)}%</span>
          </li>
        ))}
      </ul>
      <div className="db-axis">
        <span className="db-legend">
          <i className="swatch p50" /> p50
          <i className="swatch p95" /> p95
        </span>
        <span>{fmtMs(total)} total p50</span>
      </div>
      <p className="hint">
        Linear axis, share of total p50 on the right — {rows[0].name} is{" "}
        {(rows[0].share * 100).toFixed(0)}% of end-to-end latency.
      </p>
    </Panel>
  );
}

function fmtMs(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  if (ms >= 10) return `${ms.toFixed(0)}ms`;
  return `${ms.toFixed(1)}ms`;
}
