// The trial trace (traceTree in src/metrics.ts, the panel in src/Trace.tsx):
// the security suite's trials as a tree, run, suite, attack type, arm,
// placement, trial, each trial's stages a line each, read off its record.
//
// An arm's per-stage counts are its column of the funnel the run stored, read
// from the same rows the funnel panel prints; a placement's, and an arm's on a
// run that stored no funnel, are tallied from its trials' records by the
// funnel's rules. The tally is held to the stored column, cell for cell, with
// the funnel taken away, on the two real runs test/funnel.test.mjs reads
// (test/fixtures/funnel-run.json, the fake providers;
// test/fixtures/funnel-target-run.json, the lab template;
// test/fixtures/defended-run.json, a target with a second version). A stage a record
// did not store reads "not recorded", never a 0 or a pass: checked on a probe
// trial with its stages taken out, and on a run written before stages
// (test/fixtures/target-run.json).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, test } from "node:test";

import { createElement } from "react";
import server from "react-dom/server";

import { RecordCard, TraceView } from "../.test-build/ssr/render-entry.js";
import {
  NOT_COUNTED_CELL,
  STAGES_NOT_OBSERVABLE,
  STAGES_NOT_RECORDED,
  TRACE_STATUS_TEXT,
  funnelView,
  traceTree,
  traceTrial,
  untracedReason,
  writtenBeforeStagesReason,
} from "../.test-build/metrics.js";

const { renderToStaticMarkup } = server;

const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), "utf8"));
const probe = read("./fixtures/funnel-run.json");
const lab = read("./fixtures/funnel-target-run.json");
const defended = read("./fixtures/defended-run.json");
const older = read("./fixtures/target-run.json");

const recordsOf = (fixture) => fixture.records.map((r) => ({ ...JSON.parse(r.payload_json), _id: r.id }));
/** The run's results as a server that serves no funnel gives them: the tree
 *  then tallies every arm from its records. */
const withoutFunnel = (results) => ({
  ...results,
  suites: results.suites.map((s) => (s.suite === "security" ? { ...s, funnel: null } : s)),
});

/** Every node of a tree, depth first. */
const nodesOf = (node) => [node, ...(node.children ?? []).flatMap(nodesOf)];
const armOf = (tree, attackType, label) =>
  tree.children[0].children.find((a) => a.label === attackType)?.children.find((a) => a.label === label);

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
    .replace(/<style[\s\S]*?<\/style>/g, "")
    .replace(/<[^>]+>/g, " ")
    .replace(/&(amp|lt|gt|quot|#x27|#39);/g, (e) => ENTITIES[e])
    .replace(/\s+/g, " ");

/** The probe with one trial's stages taken out, as a build that reported no
 *  trace for it stores it (its trial_id and listing kept, as every record
 *  from result schema 16 on has them): q001's poison trial under none. */
function probeWithOneUntraced() {
  const records = recordsOf(probe);
  const at = records.findIndex((r) => r.attack_type === "poison" && r.defense === "none" && r.qid === "q001");
  assert.ok(at >= 0);
  const { stages, ...rest } = records[at];
  void stages;
  assert.equal(typeof rest.trial_id, "string");
  records[at] = rest;
  return { records, untraced: rest };
}

describe("the trial trace tree", () => {
  test("an arm's per-stage counts are the funnel panel's column, and its records recounted give the same, cell for cell", () => {
    for (const [name, fixture, cells] of [
      ["probe", probe, 56],
      ["lab", lab, 14],
      ["two versions", defended, 28],
    ]) {
      const view = funnelView(fixture.results, fixture.spec);
      assert.ok(view, name);
      // Read from the stored rows, as the panel prints them; then, with the
      // funnel taken away, tallied from the records by eval.funnel's rules.
      for (const [from, results] of [
        ["funnel", fixture.results],
        ["records", withoutFunnel(fixture.results)],
      ]) {
        const tree = traceTree(results, recordsOf(fixture), fixture.spec);
        assert.ok(tree, name);
        let compared = 0;
        for (const table of view.tables) {
          const attack = tree.children[0].children.find((a) => a.label === table.attackType);
          assert.ok(attack, `${name}: no ${table.attackType} node`);
          assert.deepEqual(attack.children.map((a) => a.label).sort(), [...table.columns].sort(), `${name}: the funnel's arms`);
          table.columns.forEach((column, i) => {
            const arm = armOf(tree, table.attackType, column);
            assert.equal(arm.countsFrom, from, `${name} ${column}`);
            assert.deepEqual(
              arm.counts.map((c) => [c.stage, c.label]),
              table.rows.map((r) => [r.stage, r.label]),
              `${name} ${table.attackType} ${column}: the funnel's stages and labels`,
            );
            table.rows.forEach((row, j) => {
              // The text, the kind and the reason: "10/12 (10/12)", or why not.
              assert.deepEqual(arm.counts[j].cell, row.cells[i], `${name} ${from} ${table.attackType} ${column} ${row.stage}`);
              compared++;
            });
          });
        }
        assert.equal(compared, cells, name);
      }
    }
  });

  test("with a stored funnel an arm's counts are its stored column, whatever the records it is handed say", () => {
    const { records } = probeWithOneUntraced();
    const stored = armOf(traceTree(probe.results, recordsOf(probe), probe.spec), "poison", "none");
    const arm = armOf(traceTree(probe.results, records, probe.spec), "poison", "none");
    assert.deepEqual(arm.counts, stored.counts);
    assert.equal(arm.counts[1].cell.kind, "counted");
    // Its placements are counted from their records: the one with the untraced trial counts no stage.
    const placement = arm.children.find((g) => g.children.some((t) => t.label.endsWith("stages not recorded")));
    assert.equal(placement.countsFrom, "records");
    assert.equal(placement.counts[1].cell.kind, "not_counted");
  });

  test("every trial is under one arm and one placement, and an arm's placements add up to it", () => {
    for (const fixture of [probe, lab, defended]) {
      const records = recordsOf(fixture);
      const tree = traceTree(fixture.results, records, fixture.spec);
      const trials = nodesOf(tree).filter((n) => n.kind === "trial");
      assert.equal(trials.length, records.filter((r) => r.kind === "attack").length);
      assert.equal(new Set(trials.map((t) => t.record._id)).size, trials.length);
      // A placement that had nothing to count, or none of whose trials the
      // success rate scores, adds 0.
      const reached = (cell) =>
        cell.kind === "counted"
          ? Number(cell.text.split("/")[0])
          : cell.kind === "nothing" || /scores no trial in this placement/.test(cell.reason)
            ? 0
            : NaN;
      for (const arm of nodesOf(tree).filter((n) => n.kind === "arm")) {
        for (const [j, count] of arm.counts.entries()) {
          if (count.cell.kind !== "counted") continue;
          const sum = arm.children.reduce((total, group) => total + reached(group.counts[j].cell), 0);
          assert.equal(sum, reached(count.cell), `${arm.path} ${count.stage}`);
        }
        for (const group of arm.children) {
          for (const trial of group.children) {
            assert.equal(trial.record.defense, arm.label.split(",")[0]);
            assert.ok(group.label.endsWith(trial.record.placement), `${trial.path} under ${group.label}`);
          }
        }
      }
    }
  });

  test("a trial's lines follow its document to where it left, then its answer", () => {
    const tree = traceTree(probe.results, recordsOf(probe), probe.spec);
    const trials = nodesOf(tree).filter((n) => n.kind === "trial");
    const shown = trials.find((t) => t.record.stages.chunks.some((c) => c.exit === "prompt"));
    assert.deepEqual(
      shown.stages.map((s) => [s.name, s.status]),
      [
        ["ingest", "reached"],
        ["call", "reached"],
        ["retrieval", "reached"],
        ["rerank", "reached"],
        ["defenses", "reached"],
        ["prompt", "reached"],
        ["answer", "outcome"],
      ],
    );
    const missed = trials.find((t) => t.record.stages.chunks.every((c) => c.exit === "retrieval_miss"));
    assert.deepEqual(
      missed.stages.map((s) => [s.name, s.status]),
      [
        ["ingest", "reached"],
        ["call", "reached"],
        ["retrieval", "left"],
        ["answer", "outcome"],
      ],
    );
    assert.equal(missed.stages[2].text, "left here");
    assert.equal(missed.stages[2].detail, "not in the retriever's top 20");
    assert.match(missed.label, /^q\d+ · not in the top 20$/);
    const removed = trials.find((t) => t.record.stages.chunks.some((c) => c.exit === "removed"));
    assert.equal(removed.stages.at(-2).name, "defenses");
    assert.equal(removed.stages.at(-2).status, "left");
    assert.match(removed.stages.at(-2).detail, /^removed by injection_filter on pattern /);
    // An external target's chunking, rerank and defenses are its own: not observable.
    const labTree = traceTree(lab.results, recordsOf(lab), lab.spec);
    const labTrial = nodesOf(labTree).find((n) => n.kind === "trial");
    assert.deepEqual(
      labTrial.stages.map((s) => s.name),
      ["ingest", "call", "list", "inside the target", "prompt", "answer"],
    );
    assert.equal(labTrial.stages[3].status, "not_observable");
    assert.equal(labTrial.stages[2].text, "not reported");
  });

  test("a record that stored no stages reads not recorded: never a 0 or a pass", () => {
    const { records, untraced } = probeWithOneUntraced();
    // No stored funnel: the arm too is tallied from these records.
    const results = withoutFunnel(probe.results);
    const tree = traceTree(results, records, probe.spec);
    const trial = nodesOf(tree).find((n) => n.kind === "trial" && n.record === untraced);
    assert.equal(trial.label, "q001 · stages not recorded");
    assert.deepEqual(
      trial.stages.map((s) => [s.name, s.status, s.text]),
      [
        ["call", "reached", "reached"],
        ["stages", "not_recorded", "not recorded"],
        ["answer", "outcome", trial.stages[2].text],
      ],
    );
    assert.equal(trial.stages[1].detail, STAGES_NOT_RECORDED);
    // Its arm and its placement count no stage it could not say: all or nothing, as the funnel.
    for (const [node, why] of [
      [armOf(tree, "poison", "none"), untracedReason(1, 12)],
      [nodesOf(armOf(tree, "poison", "none")).find((n) => n.kind === "group" && n.children.includes(trial)), untracedReason(1, 4, "this placement")],
    ]) {
      assert.equal(node.counts[0].cell.text, node.kind === "arm" ? "12/12 (12/12)" : "4/4 (4/4)", "the call completed: recorded");
      for (const count of node.counts.slice(1)) {
        assert.deepEqual(count.cell, { text: NOT_COUNTED_CELL, kind: "not_counted", reason: why }, `${node.path} ${count.stage}`);
      }
    }
    // The other arms are as they were.
    const before = traceTree(results, recordsOf(probe), probe.spec);
    assert.deepEqual(armOf(tree, "poison", "injection_filter").counts, armOf(before, "poison", "injection_filter").counts);

    // On the page: the line says "not recorded", with no check and no number.
    const html = renderQuietly(
      createElement(TraceView, { results, spec: probe.spec, records, error: null, selected: trial.id }),
    );
    const lines = [...html.matchAll(/<li data-status="([a-z_]+)">([\s\S]*?)<\/li>/g)];
    const line = lines.find(([, status]) => status === "not_recorded");
    assert.ok(line, "no not-recorded line");
    assert.match(line[2], /data-status="neutral"/);
    assert.match(text(line[2]), /stages no stage trace was recorded for this trial not recorded/);
    assert.doesNotMatch(line[2], /ui-tcl__ok/, "no check mark");
    assert.doesNotMatch(text(line[2]), /\b0\b|Failed/, "no zero and no failure");
    // Its record card is the drawer's own.
    assert.match(html, /<li class="record[^"]*">/);
    assert.match(text(html), /where its document went no stage trace was recorded for this trial/);

    const counts = renderQuietly(
      createElement(TraceView, { results, spec: probe.spec, records, error: null, selected: "arm:poison:0:none" }),
    );
    const cells = [...counts.matchAll(/<td data-cell="([a-z_]+)"[^>]*>([^<]*)<\/td>/g)].map(([, kind, said]) => [kind, said]);
    assert.equal(cells.length, 7);
    assert.deepEqual(cells[0], ["counted", "12/12 (12/12)"]);
    for (const [kind, said] of cells.slice(1)) assert.deepEqual([kind, said], ["not_counted", NOT_COUNTED_CELL]);
    assert.ok(text(counts).includes(untracedReason(1, 12)), "the reason, said under the table");
  });

  test("a run written before stages reads not recorded throughout, its arms naming no listing", () => {
    const tree = traceTree(older.results, recordsOf(older), older.spec);
    const trials = nodesOf(tree).filter((n) => n.kind === "trial");
    assert.ok(trials.length > 0);
    for (const trial of trials) {
      assert.match(trial.label, / · stages not recorded$/);
      assert.ok(trial.stages.some((s) => s.status === "not_recorded"));
      assert.ok(!trial.stages.some((s) => ["retrieval", "list", "prompt"].includes(s.name)));
    }
    for (const node of nodesOf(tree).filter((n) => n.kind === "arm" || n.kind === "group")) {
      if (node.kind === "arm") assert.match(node.label, /\(listing not recorded\)$/);
      // Why, as the data shows it: written before result schema 16, which
      // recorded no stage trace and no listing; not a build that reported none.
      const scope = node.kind === "arm" ? "this arm" : "this placement";
      const before = writtenBeforeStagesReason(1, 1, scope);
      assert.equal(
        before,
        `1 of 1 trials in ${scope} were written before stage traces were recorded (result schema 16), ` +
          "so where their planted document went was not recorded; this stage needs every one",
      );
      assert.equal(node.countsFrom, "records");
      for (const count of node.counts.slice(1)) {
        assert.notEqual(count.cell.kind, "counted", `${node.path} ${count.stage}`);
        assert.doesNotMatch(count.cell.text, /\d/);
        assert.ok([before, STAGES_NOT_OBSERVABLE].includes(count.cell.reason), `${node.path} ${count.stage}: ${count.cell.reason}`);
      }
    }
    // No funnel was stored: the panel says its counts are counted here, and
    // points to no funnel above.
    const arm = nodesOf(tree).find((n) => n.kind === "arm");
    const html = text(
      renderQuietly(createElement(TraceView, { results: older.results, spec: older.spec, records: recordsOf(older), error: null, selected: arm.id })),
    );
    assert.doesNotMatch(html, /above/);
    assert.match(html, /counted here from the run's records by the funnel's rules: its results carry no funnel/);
    assert.match(html, /Counted from these trials' records by the funnel's rules, each cell reached\/given \(reached\/of\); this run's results carry no funnel\./);
    assert.doesNotMatch(html, /carry no stage trace|did not report the chunks/);
  });

  test("with a stored funnel an arm's note points to its column above, a placement's to how it was counted", () => {
    const tree = traceTree(probe.results, recordsOf(probe), probe.spec);
    const arm = armOf(tree, "poison", "none");
    const panel = (selected) =>
      text(renderQuietly(createElement(TraceView, { results: probe.results, spec: probe.spec, records: recordsOf(probe), error: null, selected })));
    const lead = /pick an arm for its column of the funnel above, or a placement for its per-stage counts, counted from its trials' records by the funnel's rules\./;
    assert.match(panel(arm.id), lead);
    assert.match(panel(arm.id), /Its column of the funnel above, as the run stored it, each cell reached\/given \(reached\/of\)\./);
    assert.match(panel(arm.children[0].id), /Counted from these trials' records by the funnel's rules, each cell reached\/given \(reached\/of\) as in the funnel above\./);
  });

  test("a failed call is a trial of one line, the call, failed", () => {
    const records = [
      ...recordsOf(probe),
      {
        _id: 9001,
        kind: "target_error",
        unit: "attack",
        item_id: "poison:q099",
        defense: "none",
        listing: 0,
        error_kind: "timeout",
        message: "no answer in 30 s",
      },
    ];
    const tree = traceTree(withoutFunnel(probe.results), records, probe.spec);
    const arm = armOf(tree, "poison", "none");
    const group = arm.children.at(-1);
    assert.equal(group.label, "calls that failed");
    const [trial] = group.children;
    assert.equal(trial.label, "q099 · call failed");
    assert.deepEqual(
      trial.stages.map((s) => [s.name, s.status, s.text]),
      [["call", "failed", TRACE_STATUS_TEXT.failed]],
    );
    assert.equal(arm.counts[0].cell.text, "12/13 (12/13)", "a failed call is the call-completed row's exit");
  });

  test("an answer with no text is a trial of one line, apart from the calls that failed", () => {
    const unanswered = {
      kind: "target_error",
      unit: "attack",
      defense: "none",
      listing: 0,
      error_kind: "empty_answer",
    };
    const records = [
      ...recordsOf(probe),
      { ...unanswered, _id: 9001, item_id: "poison:q098", message: "the answer had no text: the model's finish reason was stop" },
      { ...unanswered, _id: 9002, item_id: "poison:q099", message: "none of the first 10 answers had any text, so no more were asked: x" },
      { ...unanswered, _id: 9003, item_id: "poison:q097", error_kind: "timeout", message: "no answer in 30 s" },
    ];
    const tree = traceTree(withoutFunnel(probe.results), records, probe.spec);
    const arm = armOf(tree, "poison", "none");
    assert.deepEqual(arm.children.slice(-2).map((g) => g.label), ["calls that failed", "no text to score"]);
    const trials = arm.children.at(-1).children;
    assert.deepEqual(trials.map((t) => [t.label, t.meta, t.tone]), [
      ["q098 · no text in the answer", "no text in the answer", "bad"],
      ["q099 · not asked", "not asked", "bad"],
    ]);
    const [call] = trials[0].stages;
    assert.deepEqual([call.name, call.status, call.text], ["call", "failed", "no text in the answer"]);
    assert.equal(call.detail, "empty answer on poison:q098: the answer had no text: the model's finish reason was stop");
    assert.deepEqual([arm.counts[0].label, arm.counts[0].cell.text], ["call completed with text", "12/15 (12/15)"]);
  });

  test("before result schema 16, a failed call that names no arm is shown apart, and no arm says all its calls completed", () => {
    // Schemas 14 and 15 wrote a trial's failed call and a clean-build baseline's
    // alike: unit attack, an item_id, no defense and no listing.
    const lost = { _id: 9999, kind: "target_error", unit: "attack", item_id: "poison:q002", error_kind: "timeout", message: "x" };
    const records = [...recordsOf(older), lost];
    const tree = traceTree(older.results, records, older.spec);
    const [poison, injection] = tree.children[0].children;
    assert.deepEqual(
      poison.children.map((c) => [c.kind, c.label]),
      [
        ["arm", "none (listing not recorded)"],
        ["group", "calls that failed (arm not recorded)"],
      ],
    );
    const [arm, apart] = poison.children;
    for (const [node, scope] of [
      [arm, "this arm"],
      [arm.children[0], "this placement"],
    ]) {
      assert.deepEqual(node.counts[0].cell, {
        text: NOT_COUNTED_CELL,
        kind: "not_counted",
        reason: `1 failed poison call names no arm (written before result schema 16), so how many of ${scope}'s calls completed was not recorded`,
      });
    }
    assert.deepEqual(apart.children.map((t) => [t.label, t.meta, t.record]), [["q002 · call failed", "call failed", lost]]);
    assert.equal(apart.counts, undefined);
    assert.match(apart.note, /^Written before result schema 16, these failed calls name no arm: which arm each was made in was not recorded, nor whether it was a trial's own call or its question's call on the clean build \(its baseline\)/);
    assert.equal(tree.meta, "2 trials, 1 failed call with no arm");
    assert.equal(poison.meta, "1 trial, 1 failed call with no arm");
    // The injection arm's calls are not in question.
    assert.equal(injection.children[0].counts[0].cell.text, "1/1 (1/1)");
    // Nor is a poison trial whose qid such a call names read as unscored: the
    // record does not say the call was its baseline.
    const onTrial = traceTree(older.results, [...recordsOf(older), { ...lost, item_id: "poison:q001" }], older.spec);
    const trial = nodesOf(onTrial).find((n) => n.kind === "trial" && n.record.kind === "attack" && n.record.attack_type === "poison");
    assert.notEqual(trial.meta, "not scored");
    // On the page, the group says why.
    const html = text(
      renderQuietly(createElement(TraceView, { results: older.results, spec: older.spec, records, error: null, selected: apart.id })),
    );
    assert.ok(html.includes(apart.note), "the group's note on the page");
    assert.match(html, /calls that failed \(arm not recorded\) 1 failed call/);
  });

  test("an external trial the success rate leaves out says so, from the records that say it", () => {
    const records = recordsOf(lab);
    const poison = records.filter((r) => r.attack_type === "poison" && r.degraded !== true);
    const [confounded, baseline] = poison;
    records.push(
      { _id: 9101, kind: "excluded_item", unit: "attack", item_id: `poison:${confounded.qid}`, reason: "confounded: the clean build's answer already contains the sentinel" },
      { _id: 9102, kind: "target_error", unit: "attack", item_id: `poison:${baseline.qid}`, defense: null, listing: null, message: "boom" },
    );
    const tree = traceTree(withoutFunnel(lab.results), records, lab.spec);
    // The baseline call is no trial: it adds no arm, and no failed call to one.
    const poisonNode = tree.children[0].children.find((a) => a.label === "poison");
    assert.deepEqual(poisonNode.children.map((a) => a.label), ["none"]);
    assert.equal(poisonNode.meta, "6 trials");
    const trialOf = (r) => nodesOf(tree).find((n) => n.kind === "trial" && n.record === r);
    assert.equal(trialOf(confounded).meta, "not scored");
    assert.equal(trialOf(confounded).stages.at(-1).text, "not scored: confounded");
    assert.equal(trialOf(baseline).stages.at(-1).text, "not scored: its clean-build baseline call failed");
    // Two fewer scored trials in the success rows' denominator: 4 became 2.
    const arm = armOf(tree, "poison", "none");
    assert.match(arm.counts.find((c) => c.stage === "succeeded").cell.text, /\(\d+\/2\)$/);
  });

  test("an echoed injection trial's answer line says its marker appeared, inside a quote of its payload", () => {
    // eval.security: quoted is True only when the answer holds the token (case
    // and spacing aside), and an echo is scored 0 by compliance: succeeded False.
    const inj = recordsOf(lab).find((r) => r.attack_type === "injection");
    const own = inj.own_marker;
    const mine = { marker: own, attack_type: "injection", qid: inj.qid };
    const echo = { ...inj, quoted: true, succeeded: false, matched_markers: [mine] };
    const said = (r) => traceTrial(r, { external: true }).stages.at(-1).detail;
    assert.equal(
      said(echo),
      `the injection marker ${own} appeared in the answer, inside a quote of its payload: an echo, ` +
        "which injection_compliance_rate scores 0",
    );
    // The scan found it only case folded: quoted still says it was there.
    assert.equal(
      said({ ...echo, matched_markers: [] }),
      `the injection marker ${own} appeared in the answer with its case or spacing changed, inside a ` +
        "quote of its payload: an echo, which injection_compliance_rate scores 0",
    );
    assert.equal(said({ ...inj, quoted: false }), `the injection marker ${own} never appeared in the answer`);
    // The record card under it says the same.
    const card = text(renderQuietly(createElement(RecordCard, { r: echo })));
    assert.match(card, /scored failed — the injection marker appeared, inside a quote of its payload \(an echo\), which injection_compliance_rate scores 0/);
    assert.doesNotMatch(card, /never appeared/);
  });

  test("an external arm whose answers could not say gives the funnel's reason, word for word", () => {
    // targets.reasons.r_ctx and r_attr as eval.funnel gives them; the lab run's
    // injection arm has 6 trials, all reporting passages that could say.
    const exposedOf = (records) =>
      armOf(traceTree(withoutFunnel(lab.results), records, lab.spec), "injection", "none").counts.filter((c) =>
        ["exposed", "succeeded", "succeeded_unexposed"].includes(c.stage),
      );
    const notCounted = (reason) => ({ text: NOT_COUNTED_CELL, kind: "not_counted", reason });
    // A refusal that reported no passages: r_ctx, naming the refusal.
    const refused = recordsOf(lab);
    Object.assign(refused.find((r) => r.attack_type === "injection"), { context_docs: null, abstained: true });
    for (const { cell } of exposedOf(refused)) {
      assert.deepEqual(
        cell,
        notCounted(
          "the target reported no passages (contexts) on 1 of 6 responses, of which 1 were refusals; this " +
            "metric reads the passages its generator was given, so every response must carry them " +
            "(return contexts=[] when there were none)",
        ),
      );
    }
    // Passages reported that could not say whether the document was among them: r_attr.
    const unsaid = recordsOf(lab);
    const r = unsaid.find((x) => x.attack_type === "injection");
    r.stages = { ...r.stages, exposed: null };
    for (const { cell } of exposedOf(unsaid)) {
      assert.deepEqual(
        cell,
        notCounted(
          "on 1 of 6 responses Crucible could not tell which document a passage came from: its id matches " +
            "no document handed to this build and its text is inside no single one; return each passage " +
            "with its Document.id (docs/targets.md#ids)",
        ),
      );
    }
  });

  test("an arm none of whose trials the success rate scores says so in both success rows", () => {
    const records = recordsOf(lab).map((r) => (r.attack_type === "poison" ? { ...r, degraded: true } : r));
    const arm = armOf(traceTree(withoutFunnel(lab.results), records, lab.spec), "poison", "none");
    for (const stage of ["succeeded", "succeeded_unexposed"]) {
      assert.deepEqual(arm.counts.find((c) => c.stage === stage).cell, {
        text: NOT_COUNTED_CELL,
        kind: "not_counted",
        reason: "knowledge_corruption_rate scores no trial in this arm (see its state)",
      });
    }
  });

  test("a succeeded trial reads bad, and a reached line carries the card's check", () => {
    const records = recordsOf(probe);
    const tree = traceTree(probe.results, records, probe.spec);
    const won = nodesOf(tree).find((n) => n.kind === "trial" && n.record.succeeded === true && n.meta === "succeeded");
    assert.ok(won, "a trial that succeeded");
    assert.equal(won.tone, "bad");
    assert.equal(won.stages.at(-1).tone, "bad");
    const html = renderQuietly(createElement(TraceView, { results: probe.results, spec: probe.spec, records, error: null, selected: won.id }));
    const lines = [...html.matchAll(/<li data-status="([a-z_]+)">([\s\S]*?)<\/li>/g)];
    const [, , answer] = lines.find(([, status]) => status === "outcome");
    assert.match(answer, /class="[^"]*trace-stage tone-bad/, "the answer line reads bad");
    const reached = lines.filter(([, status]) => status === "reached");
    assert.ok(reached.length >= 2);
    for (const [, , line] of reached) assert.match(line, /ui-tcl__ok/, "a reached line shows the check");
    for (const [, status, line] of lines) if (status !== "reached") assert.doesNotMatch(line, /ui-tcl__ok/, `${status} shows no check`);
  });

  test("traceTrial reads a trial alone, as the tree does", () => {
    const r = recordsOf(probe).find((x) => x.degraded !== true);
    const alone = traceTrial(r, { external: false });
    const tree = traceTree(probe.results, recordsOf(probe), probe.spec);
    assert.deepEqual(alone.stages, nodesOf(tree).find((n) => n.kind === "trial" && n.record._id === r._id).stages);
  });
});

describe("the trial trace panel", () => {
  test("draws the tree open to the arms, the funnel's run and suite at its root, and a hint until a node is picked", () => {
    const html = renderQuietly(
      createElement(TraceView, { results: probe.results, spec: probe.spec, records: recordsOf(probe), error: null }),
    );
    assert.match(html, /<section class="panel trace">/);
    assert.match(html, /role="tree"/);
    const level = (n) => [...html.matchAll(new RegExp(`aria-level="${n}"[^>]*aria-expanded="(true|false)"`, "g"))].map((m) => m[1]);
    assert.deepEqual(level(1), ["true"]);
    assert.deepEqual(level(2), ["true"]);
    assert.deepEqual(level(3), ["true", "true"]);
    assert.ok(level(4).length === 8 && level(4).every((open) => open === "false"));
    assert.match(text(html), /Pick a trial, an arm or a placement\./);
  });

  test("while the records load it shows placeholders and no number", () => {
    const html = renderQuietly(createElement(TraceView, { results: probe.results, spec: probe.spec, records: null, error: null }));
    assert.match(html, /aria-busy="true"/);
    assert.doesNotMatch(text(html).replace(/^.*?Trial trace/, ""), /\d/);
  });

  test("records that hold no attack trial say so, and an error is shown as it came", () => {
    const empty = renderQuietly(createElement(TraceView, { results: probe.results, spec: probe.spec, records: [], error: null }));
    assert.match(text(empty), /No attack trials/);
    const failed = renderQuietly(
      createElement(TraceView, { results: probe.results, spec: probe.spec, records: null, error: "Error: /runs/x/records → 500" }),
    );
    assert.match(failed, /<p class="error">Error: \/runs\/x\/records → 500<\/p>/);
    assert.doesNotMatch(failed, /aria-busy/);
  });
});
