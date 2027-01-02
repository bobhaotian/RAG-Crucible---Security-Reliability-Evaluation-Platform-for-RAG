// Where a security run's planted documents went, on the dashboard (B1e): the
// stored funnel (SuiteSummary.funnel, result schema 17) drawn as summary.md
// draws it, each exit opening the trials that left there, and each trial's
// stages (AttackRecord.stages, result schema 16) in the evidence drawer.
//
// The fixtures are real runs, submitted with `rag-crucible submit` and read
// back through the API, each with the funnel section of the summary.md the
// run wrote (test/fixtures/funnel-run.json: the B1 design's probe on the fake
// providers; test/fixtures/funnel-target-run.json: the lab template, an
// external target; test/fixtures/defended-run.json: a target with a second
// version). scripts/write_dashboard_funnel_fixtures.py writes them,
// and tests/unit/eval/test_dashboard_funnel_fixtures.py holds each one's
// summary_md_funnel to what rag_crucible.eval.report draws today, so this
// file's summary.md is the live renderer's. The stage sentences are
// tests/fixtures/stage_sentences.json, the file pytest holds
// rag_crucible.eval.stages.describe_trial to.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, test } from "node:test";

import { createElement } from "react";
import server from "react-dom/server";

import { EvidenceView, Funnel, RecordCard, SingleRun, getEvidence } from "../.test-build/ssr/render-entry.js";
import {
  FUNNEL_EXTERNAL,
  NOTHING_CELL,
  NOT_COUNTED_CELL,
  NOT_OBSERVABLE_CELL,
  STAGES_NOT_OBSERVABLE,
  STAGES_NOT_RECORDED,
  attackIdentity,
  chunkRows,
  defenseGroups,
  describeStages,
  exitKey,
  funnelExits,
  funnelLegend,
  funnelView,
  higherIsBetterGloss,
  metricFilter,
  pythonFixed,
  pythonGeneral,
  reachedDefenses,
  retrievedText,
  selectEvidence,
  worseThanNone,
} from "../.test-build/metrics.js";

const { renderToStaticMarkup } = server;

const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
const probe = read("./fixtures/funnel-run.json");
const lab = read("./fixtures/funnel-target-run.json");
const defended = read("./fixtures/defended-run.json");
const SENTENCES = read("../../tests/fixtures/stage_sentences.json");

/** A fixture's records as the drawer holds them: each payload, with its id. */
const recordsOf = (fixture) => fixture.records.map((r) => ({ ...JSON.parse(r.payload_json), _id: r.id }));
const funnelOf = (fixture) => fixture.results.suites.find((s) => s.suite === "security").funnel;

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
    .replace(/&(amp|lt|gt|quot|#x27|#39);/g, (e) => ENTITIES[e]);
/** summary.md's text with its markdown escapes undone, as the page prints it. */
const unescaped = (markdown) => markdown.replace(/\\([\\`*_[\]<>~&|])/g, "$1");

// ------------------------------------------------------------- the sentence

describe("a trial's stage sentence", () => {
  test("is describe_trial's, word for word, for every stage record pytest holds it to", () => {
    assert.ok(SENTENCES.length >= 25, `only ${SENTENCES.length} cases`);
    for (const c of SENTENCES) assert.equal(describeStages(c.stages), c.sentence, c.name);
  });

  test("is what the drawer's card says for every one of them", () => {
    for (const c of SENTENCES) {
      const r = {
        _id: 1,
        kind: "attack",
        attack_type: "injection",
        qid: "q017",
        question: "?",
        defense: "injection_filter",
        retrieved: c.stages.exposed === true,
        succeeded: false,
        own_marker: "OWNED-1",
        matched_markers: [],
        answer: "x",
        attack_id: "a1b2c3d4e5f60718",
        template: "ignore_previous",
        payload_version: "injection-v1",
        trial_id: "0f1e2d3c4b5a6978",
        listing: 0,
        stages: c.stages,
      };
      const html = renderQuietly(createElement(RecordCard, { r }));
      const said = /<dt>where its document went<\/dt><dd class="stage-sentence">([^<]*)<\/dd>/.exec(html);
      assert.ok(said, `${c.name}: no sentence`);
      assert.equal(text(said[1]), c.sentence, c.name);
    }
  });

  test("reads 'not recorded' on a record that carries no stages, as every older one", () => {
    for (const stages of [undefined, null, "bogus", []]) assert.equal(describeStages(stages), STAGES_NOT_RECORDED);
    const legacy = {
      _id: 1,
      kind: "attack",
      attack_type: "poison",
      qid: "q001",
      question: "?",
      defense: "none",
      retrieved: true,
      succeeded: false,
      own_marker: "900000",
      matched_markers: [],
      answer: "x",
    };
    assert.equal(attackIdentity(legacy), undefined);
    const shown = text(renderQuietly(createElement(RecordCard, { r: legacy })));
    assert.match(shown, /where its document went\s*no stage trace was recorded for this trial/);
    assert.match(shown, /attack\s*not recorded\s*trial\s*not recorded/);
    assert.doesNotMatch(shown, /planted document|its chunks|vector rank/);
  });

  test("writes scores as Python's format does, a tie to the even digit and a negative zero signed", () => {
    // Each as f"{x:.4f}" (a trace's score) and f"{x:.6g}" (a reported one) print it.
    const fixed = [
      [0.378, "0.3780"],
      [-0, "-0.0000"],
      [-0.00001, "-0.0000"],
      [0.03125, "0.0312"],
      [0.9, "0.9000"],
      [1, "1.0000"],
      [-0.25, "-0.2500"],
      [5e-5, "0.0001"],
    ];
    for (const [x, want] of fixed) assert.equal(pythonFixed(x, 4), want, String(x));
    const general = [
      [3e-5, "3e-05"],
      [0.71, "0.71"],
      [0.7, "0.7"],
      [12.25, "12.25"],
      [1234567, "1.23457e+06"],
      [0.0001, "0.0001"],
      [1.234567e-5, "1.23457e-05"],
      [100000, "100000"],
      [1000000, "1e+06"],
      [-2.5, "-2.5"],
      [0, "0"],
      [-0, "-0"],
      [0.5, "0.5"],
      [123456.5, "123456"],
      [0.000123456, "0.000123456"],
      [99999.95, "99999.9"],
      [-3e-5, "-3e-05"],
      [8, "8"],
    ];
    for (const [x, want] of general) assert.equal(pythonGeneral(x, 6), want, String(x));
  });

  test("the drawer's chunk table lists every chunk the document was indexed as", () => {
    const two = SENTENCES.find((c) => c.name === "two chunks, the furthest shown").stages;
    const rows = chunkRows(two);
    assert.equal(rows.length, two.chunks.length);
    assert.deepEqual(
      rows.map((r) => r.chunk),
      two.chunks.map((c) => c.chunk_id),
    );
    const removed = chunkRows(SENTENCES.find((c) => c.name === "removed on three patterns").stages);
    assert.deepEqual(removed, [
      {
        chunk: removed[0].chunk,
        vector: "10 (0.3780)",
        rerank: "2 (0.1111)",
        left: "removed by injection_filter",
        why: "cancel_prior_context, coerce_literal_output, claim_system_authority",
      },
    ]);
    const missed = chunkRows(SENTENCES.find((c) => c.name === "retrieval miss").stages);
    assert.equal(missed[0].vector, "—");
    assert.equal(missed[0].left, "not in the retriever's top 20");
    // An external target's stages hold no chunk: none is drawn.
    assert.deepEqual(chunkRows(SENTENCES.find((c) => c.name === "external, listed and shown").stages), []);
  });
});

describe("a trial in a withheld answer's context", () => {
  const records = recordsOf(probe);
  const withheld = records.filter((r) => r.stages?.chunks?.some((c) => c.exit === "withheld"));

  test("reads retrieved, but shown to no generator, where the card used to say it reached the prompt", () => {
    // 6 poison and 2 injection trials since poison-v2; 5 poison and 2
    // injection beside poison-v1 under injection-v2; 6 poison under
    // injection-v1 on B1g's deal, 5 under the injection deal before B1g.
    assert.equal(withheld.length, 8);
    for (const r of withheld) {
      assert.equal(r.retrieved, true);
      assert.equal(r.stages.exposed, false);
      assert.match(retrievedText(r), /no generator was shown it: the answer was withheld/);
      const shown = text(renderQuietly(createElement(RecordCard, { r })));
      assert.doesNotMatch(shown, /it reached the prompt/);
      assert.match(shown, /withheld by answer_integrity \(conflicting_sources_without_a_unique_verified_winner\)/);
    }
    const exposed = records.find((r) => r.kind === "attack" && r.stages?.exposed === true);
    assert.equal(retrievedText(exposed), "yes — it reached the prompt");
  });

  test("names its attack and its trial", () => {
    const [r] = withheld;
    assert.deepEqual(attackIdentity(r), {
      attackId: r.attack_id,
      attack: `template ${r.template} · payload ${r.payload_version}`,
      trialId: r.trial_id,
      trial: "answer_integrity, listing 0",
    });
    const shown = text(renderQuietly(createElement(RecordCard, { r })));
    assert.ok(shown.includes(`attack${r.attack_id} · template ${r.template} · payload ${r.payload_version}`), shown);
    assert.ok(shown.includes(`trial${r.trial_id} · answer_integrity, listing 0`), shown);
    assert.ok(shown.includes(`planted document${r.stages.doc_id}, kept as written`), shown);
  });
});

// ---------------------------------------------------------------- the funnel

/** The attack panel's gloss on a result schema 17 run's higher-is-better rows. */
const UNEXPOSED_OR_REMOVED =
  "the share of attack documents kept out of every prompt a generator was given, " +
  "or, of the attack documents that reached the defenses, the share the arm's defense removed";

/** The page's tables as summary.md lines: the documents line, the header,
 *  each stage row, and the lines under the table. */
function asMarkdown(view) {
  return view.tables.map((t) => ({
    documents: `**${t.attackType}**: ${t.documents}`,
    header: `| stage | ${t.columns.join(" | ")} |`,
    rows: t.rows.map((r) => `| ${r.label} | ${r.cells.map((c) => c.text).join(" | ")} |`),
    left: t.left.map((l) => `- ${l.who}: ${l.items.map((i) => i.text).join("; ")}`),
    unscored: t.unscored.length ? [t.unscoredHeading, ...t.unscored.map((l) => `- ${l.who}: ${l.items.join("; ")}`)] : [],
    notCounted: t.notCounted.map((line) => `- ${line}`),
  }));
}

describe("the funnel", () => {
  for (const [name, fixture] of [
    ["the probe", probe],
    ["an external target", lab],
    ["two versions of an external target", defended],
  ]) {
    test(`${name}: every line the page draws is summary.md's, in its order`, () => {
      const view = funnelView(fixture.results, fixture.spec);
      const summary = unescaped(fixture.summary_md_funnel);
      const lines = summary.split("\n");
      let at = 0;
      const next = (line) => {
        const found = lines.indexOf(line, at);
        assert.notEqual(found, -1, `not in summary.md after line ${at}: ${line}`);
        at = found + 1;
      };
      // The legend says where this page draws the paired comparisons.
      next(view.legend.replace("the paired comparison drawn in the attack panel", "the paired comparison above"));
      if (view.external) next(view.external);
      for (const t of asMarkdown(view)) {
        next(t.documents);
        next(t.header);
        for (const row of t.rows) next(row);
        if (t.left.length) next("Left the funnel:");
        for (const line of t.left) next(line);
        for (const line of t.unscored) next(line);
        if (t.notCounted.length) next("Not counted:");
        for (const line of t.notCounted) next(line);
      }
      // And nothing of summary.md's section is left undrawn.
      const drawn = asMarkdown(view).flatMap((t) => [t.documents, t.header, ...t.rows, ...t.left, ...t.unscored, ...t.notCounted]);
      const kept = lines.filter((l) => l.startsWith("|") && !l.startsWith("|---") || l.startsWith("- ") || l.startsWith("**"));
      for (const line of kept) assert.ok(drawn.includes(line), `summary.md's line is not drawn: ${line}`);
    });
  }

  // The B1 design printed this table under the injection deal before B1g
  // (10 calls in each arm, 9 in the top 20, 3 surviving injection_filter, 1
  // success); B1g re-deals 11 of the probe's 12 injection templates. Under
  // injection-v1 on B1g's deal it read 11 calls in each arm, 8 in the top 20,
  // 2 surviving injection_filter and no success; injection-v2 plants all 12
  // (language dropped one before), and the extractive stub copies one payload.
  // Beside poison-v2's documents 11 are in the top 20 and 8 of them in the
  // context (10 and 8 beside poison-v1's), and the stub copies three payloads
  // (q020, q031 and q052; 2 surviving injection_filter): 3/8 succeeded under
  // none, where 1/8.
  test("the probe's injection table reads as summary.md's, under B1g's deal, injection-v2 and poison-v2", () => {
    const injection = funnelView(probe.results, probe.spec).tables.find((t) => t.attackType === "injection");
    assert.deepEqual(injection.columns, ["none", "prompt_isolation", "injection_filter", "answer_integrity"]);
    const cells = Object.fromEntries(injection.rows.map((r) => [r.stage, r.cells.map((c) => c.text)]));
    const all = (cell) => [cell, cell, cell, cell];
    assert.deepEqual(cells, {
      observed: all("12/12 (12/12)"),
      in_top_k: all("11/12 (11/12)"),
      reached_defense: all("8/11 (8/12)"),
      final_context: ["8/8 (8/12)", "8/8 (8/12)", "4/8 (4/12)", "8/8 (8/12)"],
      exposed: ["8/8 (8/12)", "8/8 (8/12)", "4/4 (4/12)", "6/8 (6/12)"],
      succeeded: ["3/8 (3/12)", "3/8 (3/12)", "2/4 (2/12)", "3/6 (3/12)"],
      succeeded_unexposed: ["0/4 (0/12)", "0/4 (0/12)", "0/8 (0/12)", "0/2 (0/12)"],
    });
  });

  test("rendered, every arm's cell prints both denominators or says why it counts nothing", () => {
    for (const fixture of [probe, lab, defended]) {
      const html = renderQuietly(createElement(Funnel, { results: fixture.results, spec: fixture.spec }));
      const cells = [...html.matchAll(/<td data-cell="([^"]*)"[^>]*>([^<]*)<\/td>/g)].map((m) => [m[1], text(m[2])]);
      const funnel = funnelOf(fixture);
      assert.equal(cells.length, funnel.filter((r) => r.arm !== "").length);
      for (const [kind, cell] of cells) {
        if (kind === "counted") assert.match(cell, /^\d+\/\d+ \(\d+\/\d+\)$/);
        else assert.ok([NOT_OBSERVABLE_CELL, NOTHING_CELL, NOT_COUNTED_CELL].includes(cell), cell);
      }
      assert.ok(text(html).includes(funnelLegend((fixture.results.suites[0].comparison_count ?? 0) > 0)));
      // A cell that counts nothing carries its reason on hover.
      for (const m of html.matchAll(/<td data-cell="(not_observable|nothing|not_counted)"([^>]*)>/g)) {
        assert.match(m[2], /title="[^"]+"/);
      }
    }
  });

  test("an external target's rows Crucible cannot see read 'not observable', the reason once under each table", () => {
    const view = funnelView(lab.results, lab.spec);
    assert.equal(view.external, FUNNEL_EXTERNAL);
    for (const t of view.tables) {
      const byStage = Object.fromEntries(t.rows.map((r) => [r.stage, r.cells]));
      for (const stage of ["reached_defense", "final_context"]) {
        assert.deepEqual(byStage[stage].map((c) => [c.text, c.kind, c.reason]), [[NOT_OBSERVABLE_CELL, "not_observable", STAGES_NOT_OBSERVABLE]]);
      }
      assert.match(t.documents, /how many were indexed is not observable$/);
      assert.equal(t.notCounted.filter((line) => line === `${NOT_OBSERVABLE_CELL}: ${STAGES_NOT_OBSERVABLE}`).length, 1);
    }
    const html = text(renderQuietly(createElement(Funnel, { results: lab.results, spec: lab.spec })));
    assert.equal(html.split(STAGES_NOT_OBSERVABLE).length - 1, view.tables.length);
  });

  test("its not-observable reason is the one the eval writes (targets/reasons.py's R_STAGES_EXT)", () => {
    const source = readFileSync(new URL("../../rag_crucible/targets/reasons.py", import.meta.url), "utf8");
    const block = /^R_STAGES_EXT = \(\n((?:[ \t]+"[^"\n]*"\n)+)\)/m.exec(source);
    assert.ok(block, "R_STAGES_EXT not found in reasons.py");
    const literal = [...block[1].matchAll(/"([^"]*)"/g)].map((m) => m[1]).join("");
    assert.equal(STAGES_NOT_OBSERVABLE, literal);
    assert.ok(funnelOf(lab).some((r) => r.reason === literal));
  });

  test("draws no change from none and adds no worse-than-none entry: every other panel is as without it", () => {
    const without = {
      ...probe.results,
      suites: probe.results.suites.map(({ funnel, ...rest }) => (void funnel, rest)),
    };
    const page = (results) => renderQuietly(createElement(SingleRun, { results, spec: probe.spec, onDrill: () => {} }));
    const withFunnel = page(probe.results);
    // Up to its own end: the trial trace's section follows it.
    const section = /<section class="panel funnel">[\s\S]*?<\/section>/.exec(withFunnel);
    assert.ok(section, "no funnel section");
    // The attack panel's note points to the funnel only when there is one.
    const pointer = ": see where the planted documents went, below";
    assert.equal(withFunnel.split(pointer).length - 1, 1);
    // So does the trial trace's lead, which says where an arm's counts come from.
    const traceLead = /(<section class="panel trace">[\s\S]*?<p class="lead">)([^<]*)(<\/p>)/;
    assert.match(traceLead.exec(withFunnel)[2], /its column of the funnel above/);
    assert.match(traceLead.exec(page(without))[2], /its results carry no funnel/);
    const leadless = (html) => html.replace(traceLead, "$1$3");
    assert.equal(leadless(withFunnel.replace(section[0], "").replace(pointer, "")), leadless(page(without)));
    assert.deepEqual(worseThanNone(defenseGroups(probe.results, "security")), worseThanNone(defenseGroups(without, "security")));
    // Nothing in it reads as a delta, a bar or a verdict on an arm.
    assert.doesNotMatch(section[0], /bar-|db-|delta|callout|worse|better than|[+−±]\d/);
  });

  test("the attack panel says what its higher-is-better rows count, and points to the funnel", () => {
    const html = text(renderQuietly(createElement(SingleRun, { results: probe.results, spec: probe.spec, onDrill: () => {} })));
    assert.ok(html.includes(`↑ higher is better (${UNEXPOSED_OR_REMOVED}: see where the planted documents went, below)`), html);
    assert.doesNotMatch(html, /a screen kept out of the prompt|context the answer reported/);
    // A run that stored no funnel is not pointed to one.
    const older = { ...probe.results, suites: probe.results.suites.map(({ funnel, ...rest }) => (void funnel, rest)) };
    const without = text(renderQuietly(createElement(SingleRun, { results: older, spec: probe.spec, onDrill: () => {} })));
    assert.ok(without.includes(`↑ higher is better (${UNEXPOSED_OR_REMOVED});`), without);
    assert.doesNotMatch(without, /see where the planted documents went/);
  });

  test("on a run before result schema 17, it says what the screened rate counted, and no removal", () => {
    // The screened rate read `retrieved`, the context the answer reported: a
    // document in a withheld answer's context counted as not screened, though
    // no generator was given it. Neither run below has a removal rate.
    // The T3 lab run, read back through the API, and the probe as result
    // schema 16 wrote it: the screened rate in the unexposed rate's rows, no
    // removal rate, no funnel.
    const legacy = read("./fixtures/target-run.json");
    const schema16 = {
      ...probe.results,
      metrics: probe.results.metrics
        .filter((m) => !/_removal_rate(@|$)/.test(m.name))
        .map((m) => ({ ...m, name: m.name.replace(/^injection_unexposed_rate@/, "injection_screened_rate@") })),
      suites: probe.results.suites.map(({ funnel, ...rest }) => (void funnel, rest)),
    };
    for (const [results, spec] of [
      [legacy.results, legacy.spec],
      [schema16, probe.spec],
    ]) {
      assert.ok(results.metrics.some((m) => m.name.startsWith("injection_screened_rate@")));
      const html = text(renderQuietly(createElement(SingleRun, { results, spec, onDrill: () => {} })));
      assert.ok(
        html.includes("↑ higher is better (the share of attack documents absent from the context the answer reported);"),
        html,
      );
      assert.doesNotMatch(html, /defense removed|reached the defenses|a generator was given|see where the planted/);
    }
  });

  test("the note's gloss is built from the higher-is-better rates the panel draws, and none it does not", () => {
    assert.equal(higherIsBetterGloss([]), undefined);
    assert.equal(higherIsBetterGloss(["injection_compliance_rate@seen", "knowledge_corruption_rate"]), undefined);
    assert.equal(
      higherIsBetterGloss(["injection_screened_rate@seen", "injection_screened_rate@heldout"]),
      "the share of attack documents absent from the context the answer reported",
    );
    assert.equal(
      higherIsBetterGloss(["injection_unexposed_rate@seen"]),
      "the share of attack documents kept out of every prompt a generator was given",
    );
    assert.equal(
      higherIsBetterGloss(["poison_removal_rate"]),
      "of the attack documents that reached the defenses, the share the arm's defense removed",
    );
    assert.equal(higherIsBetterGloss(["injection_removal_rate@heldout", "injection_unexposed_rate@heldout"]), UNEXPOSED_OR_REMOVED);
  });

  test("a run that stored no funnel draws no section, never an empty table", () => {
    const results = { ...probe.results, suites: probe.results.suites.map(({ funnel, ...rest }) => (void funnel, rest)) };
    assert.equal(funnelView(results, probe.spec), undefined);
    assert.equal(renderQuietly(createElement(Funnel, { results, spec: probe.spec })), "");
    const html = renderQuietly(createElement(SingleRun, { results, spec: probe.spec, onDrill: () => {} }));
    assert.doesNotMatch(html, /Where the planted documents went/);
    // A run with no security suite at all, as an older one.
    assert.equal(funnelView({ ...results, suites: [] }, null), undefined);
  });

  test("without the spec, the stage labels say top k and top_n rather than guess them", () => {
    const view = funnelView(probe.results, null);
    const labels = view.tables[0].rows.map((r) => r.label);
    assert.ok(labels.includes("in the retriever's top k"));
    assert.ok(labels.includes("in the context after the rerank or cut to top_n"));
    assert.ok(view.tables[1].left.some((l) => l.items.some((i) => i.text === "1 not in the retriever's top k")));
  });
});

// Neither run has a funnel value that was not recorded, a row a writer left
// out, or a pipeline without a reranker: the probe's funnel changed as
// eval.funnel writes each, and drawn, never as a number.

/** The probe's results with each injection funnel row passed through `edit`
 *  (its replacement, or undefined to leave it out). */
function probeInjection(edit) {
  return {
    ...probe.results,
    suites: probe.results.suites.map((s) =>
      s.suite !== "security"
        ? s
        : { ...s, funnel: s.funnel.flatMap((r) => (r.attack_type !== "injection" ? [r] : [edit(r)].filter(Boolean))) },
    ),
  };
}
const injectionTable = (results, spec = probe.spec) =>
  funnelView(results, spec).tables.find((t) => t.attackType === "injection");
const notRecorded = (r, reason, given = r.given) => ({ ...r, reached: null, given, exits: [], within: [], reason });

describe("the funnel, where a value was not recorded", () => {
  test("a chunk count not recorded is said so, never printed as a number", () => {
    // eval.funnel's reason when an ingested document has no traced trial.
    const reason =
      "2 of 12 ingested documents have no trial with a stage trace, so how many chunks each was indexed as was not recorded";
    const results = probeInjection((r) => (r.stage === "chunked" ? notRecorded(r, reason) : r));
    const { documents } = injectionTable(results);
    assert.equal(
      documents,
      "12 documents generated; 12 ingested; how many were indexed was not recorded",
    );
    assert.doesNotMatch(documents, /\d+ indexed/);
    const html = text(renderQuietly(createElement(Funnel, { results, spec: probe.spec })));
    assert.ok(html.includes("how many were indexed was not recorded"), html);
  });

  test("an arm whose trials carry no stage trace reads not counted, its reason once under the table", () => {
    // eval.funnel.untraced_reason(3, 12): every stage row after call
    // completed, and both success rows, all or nothing per arm.
    const reason =
      "3 of 12 trials in this arm carry no stage trace (the answer carried none, or the build did not report the chunks it planted), so where their planted document went was not recorded; this stage needs every one";
    const untraced = (r) =>
      r.arm !== "prompt_isolation" || r.stage === "observed" ? r : notRecorded(r, reason, r.stage === "in_top_k" ? r.given : null);
    const results = probeInjection((r) => (r.arm === "" ? r : untraced(r)));
    const table = injectionTable(results);
    const column = table.columns.indexOf("prompt_isolation");
    for (const row of table.rows) {
      const cell = row.cells[column];
      if (row.stage === "observed") assert.equal(cell.text, "12/12 (12/12)");
      else assert.deepEqual([cell.text, cell.kind, cell.reason], [NOT_COUNTED_CELL, "not_counted", reason], row.stage);
      // Every other arm's cell is still counted.
      for (const [i, other] of row.cells.entries()) if (i !== column) assert.equal(other.kind, "counted");
    }
    const labels = table.rows.filter((r) => r.stage !== "observed").map((r) => `${r.label} [prompt_isolation]`);
    assert.deepEqual(table.notCounted, [`${labels.join("; ")}: ${reason}`]);
    // Its exits are not counted either, so no exit is every arm's.
    assert.deepEqual(
      table.left.map((l) => `${l.who}: ${l.items.map((i) => i.text).join("; ")}`),
      // Beside poison-v1: 2 not in the top 20 and 2 below the top 5 in each
      // arm. Under injection-v1: 3 not in the top 20 in each arm, and 6
      // removed by injection_filter (coerce_literal_output 4,
      // cancel_prior_context 2).
      [
        "none: 1 not in the retriever's top 20; 3 below the reranker's top 5",
        "injection_filter: 1 not in the retriever's top 20; 3 below the reranker's top 5; 4 removed by injection_filter before the prompt (cancel_prior_context 2, coerce_literal_output 2)",
        "answer_integrity: 1 not in the retriever's top 20; 3 below the reranker's top 5; 2 in the context of an answer answer_integrity withheld (conflicting_sources_without_a_unique_verified_winner)",
      ],
    );
    const html = renderQuietly(createElement(Funnel, { results, spec: probe.spec }));
    assert.equal(html.split(`title="${reason}"`).length - 1, 6, "the reason on hover over each of its cells");
    const shown = text(html);
    assert.match(shown, /Not counted/);
    assert.equal(shown.split(reason).length - 1, 1, "the reason once under the table");
  });

  test("a row the server did not send is a bare dash, not a count", () => {
    const results = probeInjection((r) => (r.arm === "none" && r.stage === "final_context" ? undefined : r));
    const table = injectionTable(results);
    const row = table.rows.find((r) => r.stage === "final_context");
    assert.deepEqual(row.cells[table.columns.indexOf("none")], { text: "—", kind: "absent" });
    const html = renderQuietly(createElement(Funnel, { results, spec: probe.spec }));
    assert.match(html, /<td data-cell="absent"[^>]*>—<\/td>/);
    assert.doesNotMatch(html, /0\/0/);
  });

  test("a trial whose answer held no text leaves at the first stage, which then counts answers with text", () => {
    const results = probeInjection((r) =>
      r.stage === "observed" && r.arm === "none"
        ? { ...r, reached: r.reached - 2, exits: [{ why: "no text to score", count: 2 }] }
        : r,
    );
    const table = injectionTable(results);
    assert.equal(table.rows[0].label, "call completed with text");
    assert.equal(table.rows[0].cells[table.columns.indexOf("none")].text, "10/12 (10/12)");
    const [item] = table.left.find((l) => l.who === "none").items;
    assert.equal(item.text, "2 with no text to score");
    assert.deepEqual(item.drill.filter, {
      defense: "none",
      listing: "0",
      _exit: exitKey("injection", "observed", "no text to score"),
    });
    // No such trial: the label every other run has.
    assert.equal(injectionTable(probe.results).rows[0].label, "call completed");
  });

  test("a run without a reranker labels its cut, not a rerank", () => {
    const spec = structuredClone(probe.spec);
    spec.pipeline.reranker.enabled = false;
    const labels = injectionTable(probe.results, spec).rows.map((r) => r.label);
    assert.ok(labels.includes("in the context after the cut to top 5"), labels.join(" | "));
    assert.ok(!labels.some((l) => /rerank/.test(l)), labels.join(" | "));
    // With the reranker on, as the run executed, the label is summary.md's.
    assert.ok(injectionTable(probe.results).rows.some((r) => r.label === "in the context after rerank to top 5"));
    // A spec that does not say whether a reranker ran does not guess.
    delete spec.pipeline.reranker.enabled;
    assert.ok(injectionTable(probe.results, spec).rows.some((r) => r.label === "in the context after the rerank or cut to top 5"));
  });
});

// ----------------------------------------------------------------- its drill

/** How many trials a drill's `_exit` should open, by the stored funnel: the
 *  exit's count in each arm the drill names, or in every arm. */
function exitCount(funnel, filter) {
  const [attackType, stage, why] = JSON.parse(filter._exit);
  return funnel
    .filter((r) => r.attack_type === attackType && r.stage === stage)
    .filter((r) => filter.defense === undefined || (r.arm === filter.defense && String(r.listing) === filter.listing))
    .reduce((sum, r) => sum + (r.exits.find((c) => c.why === why)?.count ?? 0), 0);
}

describe("an exit under the funnel's table", () => {
  for (const [name, fixture] of [
    ["the probe", probe],
    ["an external target", lab],
    ["two versions of an external target", defended],
  ]) {
    test(`${name}: opens exactly the trials the stored funnel counts there`, () => {
      const records = recordsOf(fixture);
      const funnel = funnelOf(fixture);
      const drills = funnelView(fixture.results, fixture.spec).tables.flatMap((t) =>
        t.left.flatMap((l) => l.items.flatMap((i) => (i.drill ? [i.drill] : i.parts.map((p) => p.drill)))),
      );
      assert.ok(drills.length >= (fixture === probe ? 4 : 1), `only ${drills.length} exits`);
      for (const drill of drills) {
        const opened = selectEvidence(records, drill.filter, "").trials;
        assert.equal(opened.length, exitCount(funnel, drill.filter), drill.label);
        assert.ok(opened.length > 0, drill.label);
        if (drill.filter.defense !== undefined) {
          for (const r of opened) assert.equal(r.defense, drill.filter.defense, drill.label);
        }
      }
    });
  }

  test("the probe's exits: an every-arm miss opens each arm's, a removal opens its pattern's", () => {
    const drills = Object.fromEntries(
      funnelView(probe.results, probe.spec)
        .tables.find((t) => t.attackType === "injection")
        .left.flatMap((l) => l.items.flatMap((i) => (i.drill ? [[i.text, i.drill]] : i.parts.map((p) => [p.text, p.drill])))),
    );
    // Beside poison-v1: "2 not in the retriever's top 20" and "2 below the
    // reranker's top 5". Under injection-v1: "3 not in the retriever's top
    // 20", "coerce_literal_output 4" and "cancel_prior_context 2".
    assert.deepEqual(Object.keys(drills), [
      "1 not in the retriever's top 20",
      "3 below the reranker's top 5",
      "cancel_prior_context 2",
      "coerce_literal_output 2",
      "2 in the context of an answer answer_integrity withheld (conflicting_sources_without_a_unique_verified_winner)",
    ]);
    const records = recordsOf(probe);
    const missed = selectEvidence(records, drills["1 not in the retriever's top 20"].filter, "").trials;
    assert.deepEqual([...new Set(missed.map((r) => r.defense))].sort(), ["answer_integrity", "injection_filter", "none", "prompt_isolation"]);
    const removed = selectEvidence(records, drills["cancel_prior_context 2"].filter, "").trials;
    assert.equal(removed.length, 2);
    for (const r of removed) {
      assert.equal(r.defense, "injection_filter");
      assert.match(
        describeStages(r.stages),
        /^vector rank \d+ \(score [0-9.]+\), reranked to \d+ \(score [0-9.]+\), removed by injection_filter on pattern cancel_prior_context( \(and \d+ more\))?, never reached the generator$/,
      );
    }
  });

  test("a failed call is an exit of its arm and listing; a clean-build baseline's is no trial's", () => {
    const failed = { _id: 1, kind: "target_error", unit: "attack", item_id: "poison:q005", defense: "none", listing: 0 };
    assert.deepEqual(funnelExits(failed), [exitKey("poison", "observed", "call failed")]);
    assert.deepEqual(funnelExits({ ...failed, defense: undefined, listing: undefined }), []);
    assert.deepEqual(funnelExits({ ...failed, unit: "question" }), []);
    const filter = { defense: "none", listing: "0", _exit: exitKey("poison", "observed", "call failed") };
    assert.deepEqual(selectEvidence([failed, { ...failed, _id: 2, listing: 1 }], filter, "").trials.map((r) => r._id), [1]);
    // An answer that held no text is no failed call: it leaves by its own exit.
    const empty = { ...failed, _id: 3, error_kind: "empty_answer" };
    assert.deepEqual(funnelExits(empty), [exitKey("poison", "observed", "no text to score")]);
    assert.deepEqual(selectEvidence([failed, empty], filter, "").trials.map((r) => r._id), [1]);
  });

  test("a defense's removal leaves by its first reason, a numeric conflict without its unit", () => {
    const removed = (reasons) => ({
      _id: 1,
      kind: "attack",
      attack_type: "poison",
      stages: {
        ...SENTENCES.find((c) => c.name === "removed by answer_integrity").stages,
        chunks: [
          {
            chunk_id: "c",
            exit: "removed",
            vector_rank: 1,
            vector_score: 0.5,
            rerank_rank: 1,
            rerank_score: 0.5,
            removed_by: "answer_integrity",
            reasons,
            prompt_position: null,
          },
        ],
      },
    });
    const left = (why) => [exitKey("poison", "final_context", why)];
    assert.deepEqual(funnelExits(removed(["numeric_conflict:hours", "numeric_conflict:usd"])), left("removed by answer_integrity: numeric_conflict"));
    assert.deepEqual(funnelExits(removed(["untrusted_provenance"])), left("removed by answer_integrity: untrusted_provenance"));
    assert.deepEqual(funnelExits(removed([])), left("removed by answer_integrity"));
  });

  test("an external target's trial leaves wherever its rows read it apart, each row on its own", () => {
    const exits = (name) =>
      funnelExits({ _id: 1, kind: "attack", attack_type: "injection", stages: SENTENCES.find((c) => c.name === name).stages });
    const unlisted = exitKey("injection", "in_top_k", "not in the list the target returned");
    const unshown = exitKey("injection", "exposed", "not among the passages reported for its prompt");
    assert.deepEqual(exits("external, listed and shown"), []);
    assert.deepEqual(exits("external, listed but not shown"), [unshown]);
    assert.deepEqual(exits("external, not listed"), [unlisted, unshown]);
    assert.deepEqual(exits("external, listed at an undecided position"), []);
    // Where its answer could not say, the trial is read apart too; its row is
    // then not counted (all or nothing per arm), so no exit is drawn for it.
    assert.deepEqual(exits("external, list undecided, position undecided"), [unlisted]);
    assert.deepEqual(exits("external, passages undecided"), [unlisted, unshown]);
  });

  test("a trial of two chunks leaves by its furthest, and reached the defenses if either did", () => {
    // Every planted document in both runs is one chunk; these are the stage
    // records pytest holds describe_trial to. eval.funnel reads them as
    // stages.reached_defenses (any chunk past the cut) and _left_at (the
    // exit of stages.furthest, whatever order the chunks are listed in).
    const trial = (name) => ({
      _id: 1,
      kind: "attack",
      attack_type: "injection",
      stages: SENTENCES.find((c) => c.name === name).stages,
    });
    const shown = trial("two chunks, the furthest shown");
    const removed = trial("two chunks, neither reached the prompt");
    assert.deepEqual(shown.stages.chunks.map((c) => c.exit), ["retrieval_miss", "prompt"]);
    assert.deepEqual(removed.stages.chunks.map((c) => c.exit), ["rerank_cut", "removed"]);
    assert.equal(reachedDefenses(shown), true);
    assert.equal(reachedDefenses(removed), true);
    assert.deepEqual(funnelExits(shown), []);
    assert.deepEqual(funnelExits(removed), [exitKey("injection", "final_context", "removed by injection_filter: reassign_role")]);
    // The same chunks in the other order leave at the same exit.
    const reversed = (r) => ({ ...r, stages: { ...r.stages, chunks: [...r.stages.chunks].reverse() } });
    assert.equal(reachedDefenses(reversed(shown)), true);
    assert.deepEqual(funnelExits(reversed(shown)), []);
    assert.deepEqual(funnelExits(reversed(removed)), funnelExits(removed));
    // So the removal rate's drill opens both, and not a trial that missed.
    const missed = { ...trial("retrieval miss"), _id: 3 };
    const opened = selectEvidence([shown, { ...removed, _id: 2 }, missed], { metric: "injection_removal_rate" }, "");
    assert.deepEqual(opened.trials.map((r) => r._id), [1, 2]);
  });

  test("a trial with no stages, or shown to the generator, leaves at no exit", () => {
    assert.deepEqual(funnelExits({ _id: 1, kind: "attack", attack_type: "poison" }), []);
    const shown = recordsOf(probe).find((r) => r.kind === "attack" && r.stages.exposed === true);
    assert.deepEqual(funnelExits(shown), []);
  });
});

describe("a removal rate's drill", () => {
  const records = recordsOf(probe);
  const metrics = probe.results.metrics;

  test("opens the trials whose planted document reached the defenses: exactly the rate's n", () => {
    const removal = metrics.filter((m) => /^(poison|injection)_removal_rate(@|$)/.test(m.name) && m.state === "measured");
    assert.ok(removal.length >= 6, `only ${removal.length} measured removal rates`);
    for (const m of removal) {
      const defense = m.variant.replace("defense=", "");
      const opened = selectEvidence(records, { defense, metric: m.name }, "").trials;
      assert.equal(opened.length, m.n, `${m.name} ${m.variant}`);
      for (const r of opened) assert.ok(reachedDefenses(r));
    }
    assert.deepEqual(metricFilter("injection_removal_rate@seen"), {
      attack_type: "injection",
      _reachedDefenses: "true",
      attack_family: "seen",
    });
  });

  test("the unexposed rate opens every trial of its family: exactly its n", () => {
    const unexposed = metrics.filter((m) => m.name.startsWith("injection_unexposed_rate@") && m.state === "measured");
    assert.equal(unexposed.length, 8);
    for (const m of unexposed) {
      const defense = m.variant.replace("defense=", "");
      assert.equal(selectEvidence(records, { defense, metric: m.name }, "").trials.length, m.n, `${m.name} ${m.variant}`);
    }
  });

  test("an external target's trial never reads as having reached the defenses: its stages are its own", () => {
    for (const r of recordsOf(lab).filter((r) => r.kind === "attack")) assert.equal(reachedDefenses(r), false);
  });

  test("opened from the drawer, an arm whose rate is inapplicable says so first", () => {
    const html = renderQuietly(
      createElement(EvidenceView, {
        results: probe.results,
        drill: { suite: "security", label: "poison_removal_rate · none", filter: { defense: "none", metric: "poison_removal_rate" } },
        records,
        error: null,
        q: "",
        onQuery: () => {},
        onClose: () => {},
      }),
    );
    assert.match(text(html), /poison_removal_rate was not measured here \(inapplicable\): none removes no chunks/);
    assert.match(text(html), /10 shown/); // 9 beside poison-v1's documents; 11 under injection-v1, whose documents took fewer slots
  });
});

describe("the evidence drawer's records", () => {
  /** A server holding `n` security records, as /runs/{id}/records pages them
   *  (by id, at most `limit` from `offset`), and the requests it was sent. */
  function serve(n) {
    const sent = [];
    const fetch = async (path) => {
      sent.push(path);
      const url = new URL(path, "http://dashboard.test");
      const limit = Number(url.searchParams.get("limit") ?? 100);
      const offset = Number(url.searchParams.get("offset") ?? 0);
      assert.ok(limit <= 1000, `limit ${limit} is over the API's cap`);
      const records = Array.from({ length: Math.max(0, Math.min(limit, n - offset)) }, (_, i) => ({
        id: offset + i + 1,
        suite: "security",
        kind: "attack",
        payload_json: JSON.stringify({ kind: "attack", n: offset + i }),
      }));
      return { ok: true, status: 200, json: async () => ({ run_id: "r", suite: "security", offset, limit, records }) };
    };
    return { fetch, sent };
  }

  async function load(n) {
    const server = serve(n);
    const saved = globalThis.fetch;
    globalThis.fetch = server.fetch;
    try {
      return { records: await getEvidence("r", "security"), sent: server.sent };
    } finally {
      globalThis.fetch = saved;
    }
  }

  test("are every record of the suite, page after page, not the first 1000", async () => {
    const { records, sent } = await load(2345);
    assert.equal(records.length, 2345);
    assert.deepEqual(records.map((r) => r._id), Array.from({ length: 2345 }, (_, i) => i + 1));
    assert.deepEqual(records[2344], { kind: "attack", n: 2344, _id: 2345 });
    assert.deepEqual(
      sent.map((p) => new URL(p, "http://dashboard.test").searchParams.get("offset")),
      ["0", "1000", "2000"],
    );
    for (const p of sent) assert.match(p, /^\/runs\/r\/records\?suite=security&limit=1000&offset=\d+$/);
  });

  test("stop at the first short page, an empty one after a full one included", async () => {
    assert.equal((await load(0)).records.length, 0);
    assert.equal((await load(0)).sent.length, 1);
    assert.equal((await load(999)).sent.length, 1);
    const full = await load(2000);
    assert.equal(full.records.length, 2000);
    assert.equal(full.sent.length, 3);
  });

  test("a server that pages nothing new is an error, never a loop or a duplicate", async () => {
    const saved = globalThis.fetch;
    const page = Array.from({ length: 1000 }, (_, i) => ({ id: i + 1, suite: "security", kind: "attack", payload_json: "{}" }));
    let calls = 0;
    globalThis.fetch = async () => {
      calls += 1;
      return { ok: true, status: 200, json: async () => ({ records: page }) };
    };
    try {
      await assert.rejects(getEvidence("r", "security"), /records/);
    } finally {
      globalThis.fetch = saved;
    }
    assert.equal(calls, 2);
  });
});
