// Where a security run's planted documents went, stage by stage
// (SuiteSummary.funnel, result schema 17): summary.md's "Where the planted
// documents went", drawn from the same rows. Per attack type its documents,
// then a table with a column per arm whose every cell prints both
// denominators, reached/given (reached/of), or says why it counts nothing;
// then where the trials left, each exit opening the trials that left there.
//
// These describe the run. No row is a metric, and nothing here is compared:
// the funnel draws no change from none, adds no worse-than-none entry, and
// says that a share conditional on a stage a defense acts on is not a
// comparison between arms. A run that stored no funnel (an older run, or a
// suite that planted nothing) draws nothing here.

import type { Drill } from "./Evidence";
import type { FunnelExitItem } from "./metrics";
import { FUNNEL_TITLE, funnelView } from "./metrics";
import type { RunResults } from "./api";

export function Funnel({
  results,
  spec,
  onDrill,
}: {
  results: RunResults;
  spec: Record<string, unknown> | null;
  onDrill?: (drill: Drill) => void;
}) {
  const view = funnelView(results, spec);
  if (view === undefined) return null;
  return (
    <section className="panel funnel">
      <div className="panel-head">
        <h3>{FUNNEL_TITLE}</h3>
      </div>
      <p className="lead">{view.legend}</p>
      {view.external && <p className="lead">{view.external}</p>}
      {view.tables.map((t) => (
        <div className="funnel-attack" key={t.attackType} data-attack={t.attackType}>
          <p className="funnel-documents">
            <b>{t.attackType}</b>: {t.documents}
          </p>
          {t.columns.length > 0 && (
            <div className="diff-scroll">
              <table className="funnel-table">
                <thead>
                  <tr>
                    <th>stage</th>
                    {t.columns.map((name) => (
                      <th key={name}>{name}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {t.rows.map((row) => (
                    <tr key={row.stage} data-stage={row.stage}>
                      <td>{row.label}</td>
                      {row.cells.map((cell, i) => (
                        <td
                          key={t.columns[i]}
                          data-cell={cell.kind}
                          className={cell.kind === "counted" ? undefined : "na"}
                          title={cell.reason}
                        >
                          {cell.text}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {t.left.length > 0 && (
            <div className="funnel-left">
              <h4>Left the funnel (click an exit for its trials)</h4>
              <ul>
                {t.left.map((line) => (
                  <li key={line.who}>
                    {line.who}:{" "}
                    {line.items.map((item, i) => (
                      <span key={item.text}>
                        {i > 0 && "; "}
                        <ExitItem item={item} onDrill={onDrill} />
                      </span>
                    ))}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {t.unscored.length > 0 && (
            <div className="funnel-unscored">
              <h4>{t.unscoredHeading}</h4>
              <ul>
                {t.unscored.map((line) => (
                  <li key={line.who}>
                    {line.who}: {line.items.join("; ")}
                  </li>
                ))}
              </ul>
            </div>
          )}
          {t.notCounted.length > 0 && (
            <div className="not-measured funnel-not-counted">
              <h4>Not counted</h4>
              <ul>
                {t.notCounted.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      ))}
    </section>
  );
}

/** One exit, or one defense's removals with each pattern or reason a button
 *  of its own: each opens the trials that left there. */
function ExitItem({ item, onDrill }: { item: FunnelExitItem; onDrill?: (drill: Drill) => void }) {
  const button = (text: string, drill: Drill) => (
    <button
      className="funnel-exit"
      data-drill={JSON.stringify(drill.filter)}
      onClick={() => onDrill?.(drill)}
      title={`open these trials: ${drill.label}`}
    >
      {text}
    </button>
  );
  if (item.drill) return button(item.text, item.drill);
  return (
    <>
      {item.lead} (
      {item.parts.map((part, i) => (
        <span key={part.text}>
          {i > 0 && ", "}
          {button(part.text, part.drill)}
        </span>
      ))}
      )
    </>
  );
}
