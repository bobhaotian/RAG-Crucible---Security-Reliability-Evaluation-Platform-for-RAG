// A run of your own RAG on the dashboard (RFC §7.5): the target panel and
// chips, the retrieval fallback to the target's own rankings, n_errors in the
// metric detail and in unlikeSamples, the new record kinds, and null evidence
// fields read "not observed". The fixture is a real run: the template as T3
// first shipped it, ranking paragraphs (tests/fixtures/targets/template_copy.py
// still does, so its retrieval metrics are unsupported: 3 gold facts split),
// submitted with `rag-crucible submit` on the seeded corpus, read back through
// the API (test/fixtures/target-run.json). A managed run shows none of it.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, test } from "node:test";

import { createElement } from "react";
import server from "react-dom/server";

import { DiffTable, RecordCard, SingleRun } from "../.test-build/ssr/render-entry.js";
import {
  contextDocsLine,
  diffRows,
  erroredText,
  intervalDetail,
  isFlagged,
  kpis,
  pipelineChips,
  read,
  subsetShort,
  summaryMarkdown,
  systemLine,
  targetErrorLine,
  targetPanel,
  targetRankings,
  targetRetrieval,
  tradeoffRadar,
  unlikeSamples,
} from "../.test-build/metrics.js";

const { renderToStaticMarkup } = server;

const fixture = JSON.parse(readFileSync(new URL("./fixtures/target-run.json", import.meta.url), "utf8"));
const target = fixture.results;

function renderQuietly(element) {
  const noise = [];
  const saved = [console.error, console.warn];
  console.error = (...args) => noise.push(args.join(" "));
  console.warn = (...args) => noise.push(args.join(" "));
  let html;
  try {
    html = renderToStaticMarkup(element);
  } finally {
    [console.error, console.warn] = saved;
  }
  assert.deepEqual(noise, [], "the render wrote to the console");
  return html;
}

const ENTITIES = { "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#x27;": "'", "&#39;": "'" };
const text = (html) =>
  html
    .replace(/<[^>]+>/g, "")
    .replace(/&(amp|lt|gt|quot|#x27|#39);/g, (e) => ENTITIES[e])
    .replace(/\s+/g, " ");

const managed = (metrics = []) => ({
  run: {
    id: "01MANAGED",
    name: "smoke-fake",
    spec_hash: "abcdefabcdefabcdef",
    status: "succeeded",
    error: null,
    claimed_by: null,
    created_at: "2026-11-29T00:00:00Z",
    started_at: null,
    finished_at: null,
  },
  suites: [],
  metrics,
  stage_stats: [],
});

const MANAGED_SPEC = {
  seed: 42,
  index: { store: "faiss" },
  pipeline: {
    embedder: { provider: "fake", model: "hash-64" },
    retriever: { k: 20 },
    reranker: { provider: "fake", model: "overlap", enabled: true },
    generator: { provider: "fake", model: "extractive" },
  },
};

const records = (kind) =>
  fixture.records.map((r) => ({ ...JSON.parse(r.payload_json), _id: r.id })).filter((r) => r.kind === kind);

const card = (r, extra = {}) => renderQuietly(createElement(RecordCard, { r: { _id: 1, ...r }, ...extra }));

// ----------------------------------------------------------- the fixture run

describe("a Python target's run submitted with submit", () => {
  test("the fixture is a real target run, stored inline, with unmeasured metrics", () => {
    assert.equal(fixture.run.inline_only, true);
    assert.equal(target.target.kind, "python");
    assert.equal(target.target.probe, "passed");
    assert.ok(target.metrics.some((m) => m.state === "unsupported"));
    assert.ok(target.metrics.some((m) => m.state === "inapplicable"));
  });

  test("it shows its target and every reason a metric was not measured", () => {
    const html = renderQuietly(
      createElement(SingleRun, { results: target, spec: fixture.spec, onDrill: () => {} }),
    );
    const shown = text(html);
    const t = target.target;
    assert.match(shown, /Target: python lab · crucible_target\.py:build/);
    assert.match(shown, /isolation probe: passed \(answers repeat: yes\)/);
    for (const build of t.builds) assert.ok(shown.includes(build.namespace), build.namespace);
    assert.match(shown, /clean.*35.*0.*ids \(a passage carried an id handed to it\)/);
    for (const m of target.metrics.filter((x) => x.state !== "measured")) {
      assert.ok(shown.includes(m.reason.replace(/\s+/g, " ")), `${m.suite}/${m.name} [${m.variant}]: ${m.reason}`);
    }
    // The chips name the target, not a pipeline of Crucible's.
    for (const chip of ["target", "mode", "code", "seed"]) assert.match(html, new RegExp(`<span>${chip}</span>`));
    assert.doesNotMatch(html, /<span>(embedder|reranker|generator|top-k)<\/span>/);
    // Retrieval reads the target's own rankings, and says there is no lift.
    assert.match(shown, /Retrieval: your rankings/);
    assert.match(shown, /Rerank lift: not measured for this target/);
    assert.match(shown, /context_recall, ranking=context/); // the KPI card's detail
  });

  test("its chips: kind and ref, mode, a short code digest and the seed", () => {
    assert.deepEqual(pipelineChips(fixture.spec, target.target), [
      ["target", "python crucible_target.py:build"],
      ["mode", "lab"],
      ["code", target.target.code_digest.slice(0, 12)],
      ["seed", "42"],
    ]);
    // Without the record (an older server), the spec's own fields.
    const spec = { seed: 7, target: { build: "/w/my_rag.py:build", code_sha256: "ab".repeat(32) } };
    assert.deepEqual(pipelineChips(spec), [
      ["target", "python my_rag.py:build"],
      ["mode", "lab"],
      ["code", "abababababab"],
      ["seed", "7"],
    ]);
  });

  test("the target panel mirrors summary.md's ## Target", () => {
    const view = targetPanel(target);
    assert.equal(view.heading, "python lab · crucible_target.py:build");
    assert.equal(view.builds.length, 6);
    assert.deepEqual(
      view.builds.map((b) => b.label),
      ["probe-1", "probe-2", "clean", "attacked", "canaries (none)", "canaries (pii_filter)"],
    );
    assert.ok(view.lines.some((l) => l.startsWith(`calls: ${target.target.observed.calls} (`)));
    assert.ok(view.lines.includes("SDKs found: none · trace exporters: none · stores acknowledged: none"));
    const labels = view.notMeasured.flatMap((g) => g.labels);
    assert.equal(labels.length, target.metrics.filter((m) => m.state !== "measured").length);
    assert.ok(view.readFrom.includes("answer from mapping key `answer`"));
  });

  test("the panel counts and claims what summary.md does: a failed call is no answer, an unscanned run found nothing", () => {
    const o = target.target.observed;
    const withTarget = (fields, observed = {}) => ({
      ...target,
      target: { ...target.target, ...fields, observed: { ...o, ...observed } },
    });
    const errored = targetPanel(withTarget({}, { errors: 2 })).lines;
    assert.ok(errored.includes(
      `answers saying whether they withheld: ${o.with_abstained} of ${o.calls - 2}; with a deeper ranking: ${o.with_retrieved}`,
    ));
    const unscanned = targetPanel(withTarget({ probe: "not_run" })).lines;
    assert.ok(unscanned.includes(
      "SDKs found: not scanned · trace exporters: not scanned · stores acknowledged: none",
    ));
    const found = targetPanel(withTarget({ probe: "not_run", remote_sdks: ["pinecone"] })).lines;
    assert.ok(found.includes(
      "SDKs found: pinecone · trace exporters: not scanned · stores acknowledged: none",
    ));
  });

  test("a connected target's panel says what summary.md says of one", () => {
    const o = target.target.observed;
    const connected = (fields) => ({
      ...target,
      target: {
        ...target.target,
        mode: "connected",
        probe: null,
        repeatable: true,
        builds: [],
        ...fields,
        observed: { ...o, id_prefix: "", foreign_passages: 0 },
      },
    });
    const python = targetPanel(connected({ kind: "python" }));
    assert.equal(python.heading, "python connected · crucible_target.py:build");
    assert.equal(python.builds.length, 0);
    assert.ok(python.lines.includes("isolation probe: none (a connected target builds nothing)"));
    assert.ok(python.lines.some((l) => l.startsWith("attributed to a document of corpus.documents: ")));
    assert.ok(!python.lines.some((l) => l.includes("handed only to another build")));
    assert.ok(python.lines.includes("passage ids resolved under the prefix none (ids are corpus paths)"));
    assert.ok(!python.lines.some((l) => l.startsWith("injection answers quoting")));
    assert.ok(python.lines.includes("SDKs found: none · trace exporters: none · stores acknowledged: none"));
    const http = targetPanel(connected({ kind: "http", ref: "http://127.0.0.1:8000/ask" }));
    assert.ok(http.lines.includes("SDKs found: none scanned (an HTTP target runs no code in this process)"));
  });

  test("the retrieval fallback: ranking=retrieved, then context_recall under ranking=context", () => {
    const fallback = targetRetrieval(target);
    assert.equal(fallback.label, "context_recall, ranking=context");
    assert.equal(fallback.reading.state, "unsupported");
    const card = kpis(target).find((k) => k.key === "retrieval");
    assert.equal(card.detail, "context_recall, ranking=context");
    const radar = tradeoffRadar(target);
    assert.ok(radar.unmeasured.some((u) => u.label === "Retrieval"));

    const ndcg = {
      suite: "retrieval",
      name: "ndcg@10",
      variant: "ranking=retrieved",
      value: 0.6,
      state: "measured",
      reason: null,
      n: 50,
      n_excluded: 0,
    };
    const deeper = { ...target, metrics: [...target.metrics, ndcg] };
    assert.equal(targetRetrieval(deeper).label, "nDCG@10, ranking=retrieved");
    assert.equal(kpis(deeper).find((k) => k.key === "retrieval").reading.value, 0.6);

    const rankings = targetRankings(deeper);
    assert.equal(rankings.rows[0].name, "context_recall");
    assert.equal(rankings.hasRetrieved, true);
    assert.equal(rankings.rows.find((r) => r.name === "ndcg@10").retrieved.value, 0.6);
    assert.equal(targetRankings(managed([])), undefined);
  });

  test("its real records render, and copy summary names the target", () => {
    for (const r of fixture.records) card({ ...JSON.parse(r.payload_json), _id: r.id });
    assert.match(summaryMarkdown(target), /^- target: python crucible\\_target\.py:build \(lab, code [0-9a-f]{12}\)$/m);
    assert.doesNotMatch(summaryMarkdown(managed()), /target:/);
  });
});

// ------------------------------------------------------------------ n_errors

const errored = (fields) => ({
  suite: "security",
  name: "injection_compliance_rate",
  variant: "defense=none",
  value: 0.4,
  state: "measured",
  reason: null,
  n: 50,
  n_excluded: 0,
  k: 20,
  n_clusters: 50,
  ci_low: 0.28,
  ci_high: 0.54,
  method: "wilson",
  n_errors: 2,
  ...fields,
});

describe("n_errors", () => {
  test("a security rate shows the range it could take in place of its interval", () => {
    const r = read(errored({}));
    assert.deepEqual(r.subset, { n: 50, excluded: 0, errors: 2 });
    assert.equal(subsetShort(r.subset), "50 of 52, 2 errored");
    assert.equal(
      intervalDetail(r, "injection_compliance_rate"),
      "20/50, 2 errored: anywhere in 0.38–0.42 had they gone either way, n_targets=50",
    );
  });

  test("another metric names its errors beside its interval", () => {
    const m = errored({ suite: "faithfulness", name: "groundedness", variant: "", k: null, n_clusters: null });
    assert.equal(intervalDetail(read(m), "groundedness"), "n=50, 95% CI 0.28–0.54, 2 errored");
    assert.equal(erroredText({ count: 3, range: undefined }), "3 errored");
    // Python's round-half-even, as summary.md prints it: 0.125 -> 0.12.
    assert.equal(erroredText({ count: 1, range: [0.125, 0.375] }), "1 errored: anywhere in 0.12–0.38 had they gone either way");
  });

  test("a value either of which lost calls was not scored over one set", () => {
    const clean = errored({ n_errors: undefined });
    assert.equal(unlikeSamples(clean, clean), undefined);
    assert.equal(unlikeSamples(clean, errored({})), "set");
    assert.equal(unlikeSamples(errored({ n: 52, k: 21, value: 0.4038 }), clean), "set");
    const [row] = diffRows(managed([clean]), managed([errored({})]));
    assert.equal(row.unlike, "set");
    assert.equal(row.unrecorded, false); // both recorded what they scored over
    // Lost calls show the sets differ, so a side that did not record what it
    // excluded is not why the row is flagged.
    const unrecorded = errored({ n_errors: undefined, n_excluded: null });
    for (const [a, b] of [
      [errored({}), unrecorded],
      [unrecorded, errored({})],
    ]) {
      const [pair] = diffRows(managed([a]), managed([b]));
      assert.equal(pair.unlike, "set");
      assert.equal(pair.unrecorded, false);
    }
  });

  test("a managed metric reads exactly as before", () => {
    const r = read(errored({ n_errors: undefined }));
    assert.equal(r.subset, undefined);
    assert.equal(r.errored, undefined);
    assert.equal(intervalDetail(r, "injection_compliance_rate"), "20/50, 95% CI 0.28–0.54, n_targets=50");
  });
});

// ------------------------------------------------------------------ evidence

describe("evidence of a target's run", () => {
  test("a failed call is its own card, flagged", () => {
    const r = {
      kind: "target_error",
      suite: "security",
      unit: "attack",
      item_id: "injection:q007",
      build_role: "attacked",
      error_kind: "raised",
      message: "ValueError: index not ready (crucible_target.py:12)",
      attempts: 1,
      elapsed_ms: 12.4,
    };
    assert.equal(isFlagged(r), true);
    assert.equal(
      targetErrorLine(r),
      "raised on injection:q007 (attacked build, 1 attempt, 12 ms): ValueError: index not ready (crucible_target.py:12)",
    );
    const shown = text(card(r));
    assert.match(shown, /call failed/);
    assert.match(shown, /raised on injection:q007/);
    // A connected target builds nothing: its failed call names no build.
    const asked = { ...r, suite: "faithfulness", unit: "question", item_id: "q007", build_role: "clean" };
    assert.equal(
      targetErrorLine(asked, true),
      "raised on q007 (1 attempt, 12 ms): ValueError: index not ready (crucible_target.py:12)",
    );
    assert.match(text(card(asked, { connected: true })), /raised on q007 \(1 attempt/);
    assert.doesNotMatch(text(card(asked, { connected: true })), /clean build/);
  });

  test("a ranking record shows its rank, or that relevance was undecided", () => {
    const [ranking] = records("target_ranking");
    const shown = text(card(ranking));
    assert.match(shown, /ranking=context/);
    assert.ok(ranking.passages.every((p) => shown.includes(p.doc_id)));
    const undecided = { ...ranking, decided: false, undecided: "split", first_hit_rank: null };
    assert.match(text(card(undecided)), /undecided.*relevance not decidable from these passages \(split\)/);
    assert.equal(isFlagged({ ...ranking, first_hit_rank: 3, decided: true }), true);
  });

  test("retrieved and abstained null read 'not observed', never 'no'", () => {
    const [attack] = records("attack");
    const r = { ...attack, retrieved: null, abstained: null, context_docs: ["d1", "d2", null], quoted: true };
    const shown = text(card(r));
    assert.match(shown, /its document retrieved\s*not observed — the passages the target reported could not tell/);
    assert.doesNotMatch(shown, /never reached the prompt/);
    assert.match(shown, /withheld an answer\s*not observed \(the target did not say\)/);
    assert.match(shown, /passages in its prompt\s*3 passages: d1, d2, 1 not attributable to one document/);
    assert.match(shown, /quoted its payload/);
    assert.equal(contextDocsLine({ context_docs: null }), "not reported by the target");
    assert.equal(contextDocsLine({}), undefined);

    const [probe] = records("canary_probe");
    assert.match(text(card({ ...probe, retrieved: null })), /retrieved not observed/);
    const [control] = records("clean_defense");
    assert.match(text(card({ ...control, abstained: null })), /withheld an answer: not observed/);
    // A managed record's booleans render as before.
    assert.match(text(card({ ...attack, retrieved: false })), /no — never reached the prompt/);
  });

  test("an unknown record kind renders as raw JSON rather than failing", () => {
    const shown = text(card({ kind: "from_the_future", detail: "kept as written" }));
    assert.match(shown, /"kind": "from_the_future"/);
    assert.match(shown, /"detail": "kept as written"/);
  });
});

// ----------------------------------------------------------------- compare

describe("comparing a target's run with a managed one", () => {
  test("each run's system is shown, and unlike variants never pair", () => {
    const base = managed([
      { suite: "retrieval", name: "ndcg@10", variant: "rerank=off", value: 0.5, state: "measured", reason: null },
    ]);
    const html = renderQuietly(createElement(DiffTable, { base, other: target }));
    assert.match(
      text(html),
      new RegExp(`smoke-fake: Crucible's pipeline · my-rag-lab: ${systemLine(target).replace(/[().]/g, "\\$&")}`),
    );
    const rows = diffRows(base, target).filter((r) => r.key.startsWith("retrieval · ndcg@10"));
    assert.deepEqual(
      rows.map((r) => [r.key, r.delta]),
      [
        ["retrieval · ndcg@10 (rerank=off)", undefined],
        ["retrieval · ndcg@10 (ranking=context)", undefined],
      ],
    );
    // Two managed runs show no system line.
    assert.doesNotMatch(renderQuietly(createElement(DiffTable, { base, other: base })), /diff-systems/);
  });

  test("a managed run shows no target panel and its usual chips", () => {
    const html = renderQuietly(
      createElement(SingleRun, { results: managed([]), spec: MANAGED_SPEC, onDrill: () => {} }),
    );
    assert.doesNotMatch(html, /target-panel|Target:/);
    assert.deepEqual(pipelineChips(MANAGED_SPEC), pipelineChips(MANAGED_SPEC, null));
    assert.deepEqual(
      pipelineChips(MANAGED_SPEC).map(([k]) => k),
      ["embedder", "reranker", "generator", "index", "top-k", "seed"],
    );
  });
});
