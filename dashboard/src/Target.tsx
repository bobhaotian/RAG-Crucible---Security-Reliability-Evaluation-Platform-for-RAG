// The target a run of your own RAG measured (RunResults.target, RFC §7.5):
// which code ran, the isolation probe, each build and how it was verified,
// what the answers carried, and every metric the run did not measure, with its
// state and reason. A run of Crucible's own pipeline has no target and shows
// nothing here.

import type { RunResults } from "./api";
import { targetPanel } from "./metrics";

export function TargetPanel({ results }: { results: RunResults }) {
  const view = targetPanel(results);
  if (view === undefined) return null;
  return (
    <section className="panel target-panel">
      <div className="panel-head">
        <h3>Target: {view.heading}</h3>
      </div>
      <ul className="target-lines">
        {view.lines.map((line) => (
          <li key={line}>{line}</li>
        ))}
      </ul>
      <div className="diff-scroll">
        <table className="builds">
          <thead>
            <tr>
              <th>build</th>
              <th>documents</th>
              <th>planted</th>
              <th>seconds</th>
              <th>namespace</th>
              <th>verified by</th>
            </tr>
          </thead>
          <tbody>
            {view.builds.map((b) => (
              <tr key={b.namespace}>
                <td>{b.label}</td>
                <td>{b.documents}</td>
                <td>{b.planted}</td>
                <td>{b.seconds}</td>
                <td>
                  <code>{b.namespace}</code>
                </td>
                <td>{b.verified}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {view.readFrom && <p className="hint">read: {view.readFrom}</p>}
      {view.notMeasured.length > 0 && (
        <div className="not-measured">
          <h4>Not measured for this target</h4>
          <ul>
            {view.notMeasured.map((g) => (
              <li key={`${g.state}|${g.reason}`} data-state={g.state}>
                {g.labels.map((label, i) => (
                  <span key={label}>
                    {i > 0 && ", "}
                    <code>{label}</code>
                  </span>
                ))}{" "}
                <span className={`state ${g.state}`}>{g.state}</span> {g.reason}
              </li>
            ))}
          </ul>
        </div>
      )}
      {view.notes.length > 0 && (
        <ul className="target-notes">
          {view.notes.map((note) => (
            <li key={note}>note: {note}</li>
          ))}
        </ul>
      )}
    </section>
  );
}
