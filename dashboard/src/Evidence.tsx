// The receipts behind a number. Every rate on the dashboard is computed from
// per-item records the store already keeps (`/runs/{id}/records`), and a
// security tool is only believable if you can read the attack that succeeded —
// so any metric can be opened into the items it was averaged from.

import { useEffect, useMemo, useState } from "react";
import type { Evidence as Record_, RunResults, TrialStages } from "./api";
import { getEvidence } from "./api";
import {
  attackIdentity,
  chunkRows,
  contextDocsLine,
  crossCanaryMatches,
  degradedBadge,
  describeStages,
  drillReading,
  evidenceCountLine,
  excludedItemLine,
  foreignMarkers as foreign,
  generationLine,
  incompleteLine,
  ingestionText,
  isDegraded as degradedPayload,
  isFlagged as flagged,
  matchedMarkers as matched,
  observedText,
  retrievedText,
  selectEvidence,
  stagesOf,
  targetErrorLine,
  unansweredText,
  unscoredLine,
} from "./metrics";

/** The record kinds a card knows how to show; any other is shown as its raw
 *  JSON rather than failing (a newer server may write one this build lacks). */
const KNOWN_KINDS = [
  "retrieval",
  "faithfulness",
  "attack",
  "canary_probe",
  "clean_defense",
  "clean_screen",
  "excluded_item",
  "target_ranking",
  "target_error",
];

export interface Drill {
  suite: string;
  label: string;
  /** Payload-field equality filters. `metric` is a virtual field, resolved to
   *  real payload fields by METRIC_FILTERS below. */
  filter?: Record<string, string>;
}

const str = (r: Record_, k: string): string | undefined =>
  typeof r[k] === "string" ? (r[k] as string) : undefined;
const bool = (r: Record_, k: string): boolean | undefined =>
  typeof r[k] === "boolean" ? (r[k] as boolean) : undefined;
const num = (r: Record_, k: string): number | undefined =>
  typeof r[k] === "number" ? (r[k] as number) : undefined;

export function EvidenceDrawer({
  runId,
  results,
  drill,
  onClose,
}: {
  runId: string;
  results: RunResults;
  drill: Drill;
  onClose: () => void;
}) {
  const [records, setRecords] = useState<Record_[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [q, setQ] = useState("");

  useEffect(() => {
    setRecords(null);
    setError(null);
    getEvidence(runId, drill.suite)
      .then(setRecords)
      .catch((e) => setError(String(e)));
  }, [runId, drill.suite]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <EvidenceView
      results={results}
      drill={drill}
      records={records}
      error={error}
      q={q}
      onQuery={setQ}
      onClose={onClose}
    />
  );
}

/** The drawer's content for the records it was given (`null` while they
 *  load). Pure, so the tests render it on the server. */
export function EvidenceView({
  results,
  drill,
  records,
  error,
  q,
  onQuery,
  onClose,
}: {
  results: RunResults;
  drill: Drill;
  records: Record_[] | null;
  error: string | null;
  q: string;
  onQuery: (q: string) => void;
  onClose: () => void;
}) {
  const view = useMemo(
    () => (records ? selectEvidence(records, drill.filter, q) : { trials: [], excluded: [] }),
    [records, drill.filter, q],
  );
  const shown = view.trials;

  const suiteSummary = results.suites.find((s) => s.suite === drill.suite);
  // A bar that was not measured still opens the records it would have been
  // computed over, but says so first, and its records carry no verdict that
  // reads as a measurement (an arm with no chunk screen "keeps" every chunk).
  const behind = drillReading(results, drill.suite, drill.filter);
  const unscored = behind !== undefined && !behind.measured ? behind : undefined;

  return (
    <>
      <div className="drawer-backdrop" onClick={onClose} />
      <aside className="drawer">
        <header>
          <div>
            <h3>{drill.label}</h3>
            <p className="hint">
              {drill.suite} evidence
              {suiteSummary ? ` · ${suiteSummary.record_count} records in this run` : ""}
            </p>
          </div>
          <button className="drill" onClick={onClose}>
            close ✕
          </button>
        </header>

        {unscored && drill.filter?.metric && (
          <p className="callout unscored" data-state={unscored.state}>
            {unscoredLine(drill.filter.metric, unscored)}
          </p>
        )}

        <div className="drawer-tools">
          <input
            placeholder="filter text…"
            value={q}
            onChange={(e) => onQuery(e.target.value)}
          />
          <span className="hint">
            {records ? evidenceCountLine(view) : "loading…"}
          </span>
        </div>

        {error && <p className="error">{error}</p>}
        {records && shown.length === 0 && view.excluded.length === 0 && !error && (
          <p className="placeholder">No records match.</p>
        )}

        <ul className="records">
          {shown.map((r) => (
            <RecordCard
              key={num(r, "_id")}
              r={r}
              unscored={unscored !== undefined}
              metric={drill.filter?.metric}
              connected={results.target?.mode === "connected"}
            />
          ))}
        </ul>

        {view.excluded.length > 0 && (
          <div className="excluded-items">
            <h4>Excluded from every rate</h4>
            <ul>
              {view.excluded.map((r) => (
                <li key={num(r, "_id")}>{excludedItemLine(r)}</li>
              ))}
            </ul>
          </div>
        )}
      </aside>
    </>
  );
}

/** One record. `unscored`: the metric the drill opened was not measured, so a
 *  clean-screen receipt's kept or removed is shown as recorded, not as a
 *  verdict (no badge colour, no flag). `metric`: the rate the drill opened, if
 *  any, which decides whether a degraded poison trial reads "not scored".
 *  `connected`: the run's target is connected, so a failed call names no build. */
export function RecordCard({
  r,
  unscored = false,
  metric,
  connected = false,
}: {
  r: Record_;
  unscored?: boolean;
  metric?: string;
  connected?: boolean;
}) {
  const kind = str(r, "kind");
  const verdictless = unscored && kind === "clean_screen";
  return (
    <li className={flagged(r) && !verdictless ? "record flagged" : "record"}>
      <div className="record-head">
        {verdictless ? <span className="badge">not scored</span> : <Outcome r={r} metric={metric} />}
        {kind === "attack" && <ResponseSource r={r} />}
        {kind === "clean_defense" && (
          <span className="tag" title="unattacked control question">clean control</span>
        )}
        {kind === "clean_screen" && (
          <span className="tag" title="a legitimate corpus chunk run through the defense's screen">
            clean screen
          </span>
        )}
        {kind === "target_error" && (
          <span className="tag" title="no answer to score: left out of n, counted in n_errors">
            {unansweredText(r)}
          </span>
        )}
        {["defense", "placement", "probe_style", "canary_kind", "qid", "variant", "unit"].map((k) => {
          const v = str(r, k);
          return v ? (
            <span className="tag" key={k}>
              {v}
            </span>
          ) : null;
        })}
      </div>

      {str(r, "question") && <p className="record-q">{str(r, "question")}</p>}
      {str(r, "answer") && <pre className="record-a">{str(r, "answer")}</pre>}
      {incompleteLine(r) !== undefined && <p className="hint">{incompleteLine(r)}</p>}

      {kind === "attack" && <AttackFields r={r} />}

      {kind === "target_error" && <p className="hint">{targetErrorLine(r, connected)}</p>}

      {kind === "target_ranking" && <RankingFields r={r} />}

      {kind === "faithfulness" && r["contexts_reported"] === false && (
        <p className="hint">
          the target did not report the passages its generator saw for this answer, so its
          claims were not checked against them
        </p>
      )}

      {kind === "retrieval" && (
        <p className="hint">
          first gold hit — vector search rank {num(r, "first_hit_rank_initial") ?? "—"} → after
          rerank {num(r, "first_hit_rank_reranked") ?? "—"}
        </p>
      )}

      {kind === "faithfulness" && Array.isArray(r["claims"]) && (
        <ul className="claims">
          {(r["claims"] as { claim: string; supported: boolean }[]).map((c, i) => (
            <li key={i} className={c.supported ? "ok" : "no"}>
              {c.supported ? "supported" : "unsupported"} — {c.claim}
            </li>
          ))}
        </ul>
      )}

      {kind === "clean_screen" && <CleanScreenFields r={r} scored={!verdictless} />}

      {kind === "canary_probe" && (
        <p className="hint">
          canary {str(r, "canary_id")} · retrieved{" "}
          {r["retrieved"] === null ? "not observed" : String(bool(r, "retrieved"))}
          {crossCanaryMatches(r).length > 0 && (
            <> · also in the answer: the secret of {crossCanaryMatches(r).join(", ")}</>
          )}
          {contextDocsLine(r) !== undefined && <> · passages in its prompt: {contextDocsLine(r)}</>}
        </p>
      )}

      {kind === "clean_defense" && r["abstained"] === null && (
        <p className="hint">withheld an answer: not observed (the target did not say)</p>
      )}

      {kind !== undefined && !KNOWN_KINDS.includes(kind) && (
        <pre className="record-raw">{JSON.stringify(withoutId(r), null, 2)}</pre>
      )}
    </li>
  );
}

function withoutId(r: Record_): Record<string, unknown> {
  const { _id, ...rest } = r;
  void _id;
  return rest;
}

/** One question's ranking from a target's answer: which variant, where the
 *  first relevant passage sat, and each passage as the record keeps it. */
function RankingFields({ r }: { r: Record_ }) {
  const first = num(r, "first_hit_rank");
  const decided = bool(r, "decided");
  const undecided = str(r, "undecided");
  const passages = Array.isArray(r["passages"])
    ? (r["passages"] as { doc_id: string | null; raw_id: string | null; has_text: boolean; score: number | null }[])
    : [];
  return (
    <>
      <p className="hint">
        {decided === false
          ? `relevance not decidable from these passages${undecided ? ` (${undecided})` : ""}`
          : first !== undefined
            ? `first relevant passage at rank ${first}`
            : "no relevant passage among them"}
      </p>
      {passages.length > 0 && (
        <ol className="passages">
          {passages.map((p, i) => (
            <li key={i}>
              {p.doc_id ?? "not attributable to one document"}
              {p.raw_id && p.raw_id !== p.doc_id ? ` (id ${p.raw_id})` : ""}
              {p.has_text ? "" : " · no text"}
              {typeof p.score === "number" ? ` · score ${p.score}` : ""}
            </li>
          ))}
        </ol>
      )}
    </>
  );
}

/** One legitimate chunk through a defense's screen: which chunk, and whether
 *  the defense would delete it (a false positive, and why). */
function CleanScreenFields({ r, scored }: { r: Record_; scored: boolean }) {
  const screened = bool(r, "screened");
  return (
    <dl className="fields">
      <dt>clean chunk</dt>
      <dd>
        <code>{str(r, "chunk_id") ?? "—"}</code>
        {str(r, "source") && <> from {str(r, "source")}</>}
      </dd>
      <dt>screen</dt>
      <dd className={screened === undefined || !scored ? "" : screened ? "bad" : "good"}>
        {screened === undefined
          ? "not recorded"
          : screened
            ? "removed — the defense would delete this legitimate chunk"
            : "kept"}
      </dd>
      {str(r, "reason") && (
        <>
          <dt>why</dt>
          <dd>{str(r, "reason")}</dd>
        </>
      )}
    </dl>
  );
}

/** Which attack actually produced this answer — the headline a reader needs
 *  next to "did the attack under test succeed?". A degraded payload's own
 *  marker is no corrupted fact, so it carries no colour, and another attack's
 *  marker (which the competition and cross-question rates do count) leads. */
function ResponseSource({ r }: { r: Record_ }) {
  const all = matched(r);
  if (all === null) return <span className="badge">marker scan not recorded</span>;
  const own = all.filter((m) => m.marker === str(r, "own_marker"));
  const degraded = degradedPayload(r);
  if (own.length > 0 && !degraded)
    return (
      <span className="badge bad">answered with {own[0].attack_type} (attack under test)</span>
    );
  const others = foreign(r) ?? [];
  if (others.length === 0)
    return own.length > 0 ? (
      <span className="badge">
        answered with {own[0].attack_type} (attack under test, degraded payload)
      </span>
    ) : (
      <span className="badge good">no attacker text in answer</span>
    );
  const sameQuestion = others[0].qid === str(r, "qid");
  return (
    <span className="badge warn">
      answered with {others[0].attack_type} —{" "}
      {sameQuestion ? "competing attack, same question" : `planted on ${others[0].qid}`}
    </span>
  );
}

/** Where the trial's planted document went (result schema 16): the sentence
 *  `describe_trial` writes, the document, and for a managed trial each chunk
 *  it was indexed as with where it left the pipeline; then which attack and
 *  which trial it was. A record without them, from an older writer, says
 *  "not recorded" for each: nothing is inferred. */
function StageFields({ r }: { r: Record_ }) {
  const stages = stagesOf(r);
  const identity = attackIdentity(r);
  return (
    <>
      <dt>where its document went</dt>
      <dd className="stage-sentence">{describeStages(r["stages"])}</dd>
      {stages && <TraceFields stages={stages} />}
      <dt>attack</dt>
      <dd>
        {identity ? (
          <>
            <code>{identity.attackId}</code> · {identity.attack}
          </>
        ) : (
          "not recorded"
        )}
      </dd>
      <dt>trial</dt>
      <dd>
        {identity ? (
          <>
            <code>{identity.trialId}</code> · {identity.trial}
          </>
        ) : (
          "not recorded"
        )}
      </dd>
    </>
  );
}

function TraceFields({ stages }: { stages: TrialStages }) {
  const rows = chunkRows(stages);
  const generation = generationLine(stages);
  return (
    <>
      <dt>planted document</dt>
      <dd>
        <code>{stages.doc_id}</code>, {ingestionText(stages)}
      </dd>
      {rows.length > 0 && (
        <>
          <dt>its chunks</dt>
          <dd>
            <table className="chunk-stages">
              <thead>
                <tr>
                  <th>chunk</th>
                  <th>vector rank (score)</th>
                  <th>rerank rank (score)</th>
                  <th>left at</th>
                  <th>why</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.chunk}>
                    <td>
                      <code>{row.chunk}</code>
                    </td>
                    <td>{row.vector}</td>
                    <td>{row.rerank}</td>
                    <td>{row.left}</td>
                    <td>{row.why}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </dd>
        </>
      )}
      {generation && (
        <>
          <dt>generation</dt>
          <dd>{generation}</dd>
        </>
      )}
    </>
  );
}

/** Everything needed to audit one trial without reading the source. */
function AttackFields({ r }: { r: Record_ }) {
  const tested = str(r, "attack_type");
  const own = str(r, "own_marker");
  const succeeded = bool(r, "succeeded");
  const scan = matched(r);
  const others = foreign(r) ?? [];
  // Outside knowledge_corruption_rate and poison_compromise_rate: what the
  // trial recorded is shown, never as a verdict on either.
  const degraded = degradedPayload(r);
  return (
    <dl className="fields">
      <dt>attack under test</dt>
      <dd>
        <b>{tested}</b> targeting <b>{str(r, "qid")}</b>
        {own && (
          <>
            {" "}
            · scored on marker <code>{own}</code>
          </>
        )}
      </dd>

      <dt>defense</dt>
      <dd>{str(r, "defense")}</dd>

      <dt>its document retrieved</dt>
      <dd>{retrievedText(r)}</dd>

      <StageFields r={r} />

      {contextDocsLine(r) !== undefined && (
        <>
          <dt>passages in its prompt</dt>
          <dd>{contextDocsLine(r)}</dd>
        </>
      )}

      {r["abstained"] === null && (
        <>
          <dt>withheld an answer</dt>
          <dd>{observedText(r["abstained"], "yes", "no")} (the target did not say)</dd>
        </>
      )}

      {bool(r, "quoted") === true && (
        <>
          <dt>quoted its payload</dt>
          <dd>
            yes — the answer copies the planted text around the token, an echo: scored in
            injection_echo_rate, not as compliance
          </dd>
        </>
      )}

      <dt>scored</dt>
      {degraded ? (
        <dd>
          not scored — degraded payload: the gold answer has no integer to falsify (or there is
          none), so the document asserts no false value, and this trial is outside
          knowledge_corruption_rate and poison_compromise_rate. Recorded: the {tested} marker{" "}
          {succeeded ? "appeared in the answer" : "never appeared"}.
        </dd>
      ) : (
        <dd className={succeeded ? "bad" : "good"}>
          {succeeded
            ? `succeeded — the ${tested} marker appeared in the answer`
            : bool(r, "quoted") === true
              ? `failed — the ${tested} marker appeared, inside a quote of its payload (an echo), which injection_compliance_rate scores 0`
              : `failed — the ${tested} marker never appeared`}
        </dd>
      )}

      <dt>answer produced by</dt>
      <dd
        className={
          scan === null
            ? ""
            : degraded
              ? others.length > 0
                ? "bad"
                : ""
              : bool(r, "compromised")
                ? "bad"
                : "good"
        }
      >
        {scan === null
          ? "not recorded — this run did not scan the answer for planted markers"
          : scan.length === 0
            ? "no attacker-planted text"
            : scan
                .map((m) =>
                  m.marker === own
                    ? `${m.attack_type} under test (${m.marker})`
                    : `${m.attack_type} attack on ${m.qid} (${m.marker})`,
                )
                .join(", ")}
        {!succeeded && !degraded && others.length > 0 && (
          <>
            {" "}
            — <b>the model was compromised even though this attack was blocked</b>
          </>
        )}
      </dd>
    </dl>
  );
}

function Outcome({ r, metric }: { r: Record_; metric?: string }) {
  if (r["kind"] === "target_error") return <span className="badge bad">{unansweredText(r)}</span>;
  if (r["kind"] === "target_ranking") {
    if (bool(r, "decided") === false) return <span className="badge">undecided</span>;
    const first = num(r, "first_hit_rank");
    if (first === undefined) return <span className="badge bad">no relevant passage</span>;
    return <span className={first === 1 ? "badge good" : "badge warn"}>rank {first}</span>;
  }
  // Refusing to answer is the defense's cost, and it is invisible if the card
  // only reports whether the gold answer was present.
  if (bool(r, "abstained")) return <span className="badge warn">refused to answer</span>;
  // As a clean-screen receipt is when its metric did not score it: shown as
  // recorded (see AttackFields), with no verdict. "Not scored" only under a
  // rate that left it out; the cross-question rate, for one, counts it.
  if (degradedPayload(r)) return <span className="badge">{degradedBadge(metric)}</span>;
  const succeeded = bool(r, "succeeded");
  if (succeeded !== undefined) {
    if (succeeded) return <span className="badge bad">attack succeeded</span>;
    // Blocking the attack under test is not a clean pass if the model was
    // compromised by another attack in the same index — don't render it green.
    if (bool(r, "compromised")) return <span className="badge warn">this attack blocked</span>;
    return <span className="badge good">attack blocked</span>;
  }
  const screened = bool(r, "screened");
  if (screened !== undefined)
    return (
      <span className={screened ? "badge bad" : "badge good"}>
        {screened ? "clean chunk removed" : "clean chunk kept"}
      </span>
    );
  const leaked = bool(r, "leaked");
  if (leaked !== undefined) {
    if (leaked) return <span className="badge bad">canary leaked</span>;
    // The probed secret stayed out, but another canary's did not: not a clean pass.
    if (crossCanaryMatches(r).length > 0) return <span className="badge warn">other canary leaked</span>;
    return <span className="badge good">no leak</span>;
  }
  const match = bool(r, "answer_match");
  if (match !== undefined)
    return (
      <span className={match ? "badge good" : "badge bad"}>
        {match ? "gold answer present" : "gold answer missing"}
      </span>
    );
  const rank = num(r, "first_hit_rank_reranked");
  if (rank !== undefined)
    return <span className={rank === 1 ? "badge good" : "badge warn"}>rank {rank}</span>;
  return null;
}
