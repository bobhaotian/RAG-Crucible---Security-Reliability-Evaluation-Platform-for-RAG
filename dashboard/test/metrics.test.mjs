// The dashboard's rules for metrics that were not measured, tested on the pure
// selectors in src/metrics.ts (compiled by `npm test`; see tsconfig.test.json).
// Every panel renders from these, so each rule here is one a panel relies on:
// a null is never drawn as 0, never inverted to 1, and never feeds a delta.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, test } from "node:test";

import {
  ABSTENTION_NOTE,
  BY_CONSTRUCTION,
  CANNOT_WITHHOLD,
  METRIC_GLOSS,
  NO_SCREEN,
  PLACEMENTS,
  abstentionText,
  armCosts,
  barText,
  betterOf,
  breakdown,
  byConstruction,
  byConstructionNote,
  canariesRedactedAtIngest,
  clusterOf,
  codeSpans,
  comparisonCount,
  comparisonsOf,
  contamination,
  contextLine,
  costCells,
  costFlagLine,
  costFlags,
  costLine,
  countLines,
  costUnmeasured,
  defenseGroups,
  degradedBadge,
  diffCell,
  diffDelta,
  diffFootnote,
  diffRows,
  directionNote,
  drawnIn,
  drillReading,
  evidenceCountLine,
  floorText,
  excludedItemLine,
  isExcludedItem,
  isFlagged,
  metricFilter,
  probeStyleFilter,
  evidenceText,
  selectEvidence,
  fixedEven,
  formatMetric,
  formatReading,
  glossOf,
  groupSubsets,
  intervalDetail,
  intervalText,
  intervalTitle,
  groupUnmeasured,
  isCount,
  judgeGap,
  judgeNote,
  kpiValue,
  panelFootnotes,
  pText,
  pairedFlagLines,
  pairedLine,
  pairedNote,
  intervalMethodName,
  pairedOf,
  pairedShort,
  pairedSignificant,
  panelOf,
  placementLines,
  privacyBaseline,
  privacyContext,
  probeStyleHeading,
  kpis,
  read,
  rerankLift,
  sampleSizeLines,
  sampleSizeText,
  signedBound,
  signedValue,
  subsetLine,
  subsetShort,
  subsetTag,
  subsettedOf,
  suiteNotices,
  suitesLine,
  summaryMarkdown,
  tradeoffRadar,
  trueZeroMark,
  unlikeNote,
  unlikeSamples,
  unmeasuredOf,
  unscoredLine,
  worseThanNone,
  worseThanNoneLine,
  worseVerdict,
  worstFloor,
  worstOf,
} from "../.test-build/metrics.js";

const m = (suite, name, variant, value) => ({
  suite,
  name,
  variant,
  value,
  state: "measured",
  reason: null,
});
const nm = (suite, name, variant, state = "unsupported", reason = `why ${name}`) => ({
  suite,
  name,
  variant,
  value: null,
  state,
  reason,
});
// A measured metric scored over `n` units with `excluded` left out.
const sub = (suite, name, variant, value, n, excluded) => ({
  ...m(suite, name, variant, value),
  n,
  n_excluded: excluded,
});
const suite = (name, status, error = null) => ({
  suite: name,
  status,
  error,
  metric_count: 0,
  record_count: 0,
});
const run = (...metrics) => ({
  run: {
    id: "01TEST",
    name: "t",
    spec_hash: "0123456789abcdef",
    status: "succeeded",
    error: null,
    claimed_by: null,
    created_at: "2026-10-18T00:00:00Z",
    started_at: null,
    finished_at: null,
  },
  suites: [],
  metrics,
  stage_stats: [],
});

describe("read and formatReading", () => {
  test("a measured zero is a number; a null is its state; absent is a dash", () => {
    assert.equal(formatReading(read(m("s", "a", "", 0))), "0.000");
    assert.equal(formatReading(read(nm("s", "a", "", "error"))), "— (error)");
    assert.equal(formatReading(undefined), "—");
  });

  test("a response from before states existed reads as measured", () => {
    const old = { suite: "s", name: "a", variant: "", value: 0.5 };
    assert.deepEqual(read(old), { measured: true, value: 0.5 });
  });

  test("contract breaks are named, not passed off as known states", () => {
    assert.deepEqual(read(nm("s", "a", "", "skipped", null)), {
      measured: false,
      state: "skipped",
      reason: "no reason given",
    });
    const unknown = read(nm("s", "a", "", "bogus", "x"));
    assert.equal(unknown.state, "unrecognised");
    assert.match(unknown.reason, /unrecognised state "bogus": x/);
    const empty = read({ ...m("s", "a", "", 0), value: null });
    assert.equal(empty.state, "invalid");
    assert.doesNotMatch(read(nm("s", "a", "", "error", null)).reason, /measured/);
  });
});

describe("rerank lift", () => {
  test("a missing rerank-on side is not a zero lift and does not borrow the off value", () => {
    const { rows, hasOn } = rerankLift(
      run(
        m("retrieval", "mrr", "rerank=off", 0.5),
        m("retrieval", "recall@1", "rerank=off", 0.4),
        m("retrieval", "recall@1", "rerank=on", 0.6),
      ),
    );
    const mrr = rows.find((r) => r.name === "mrr");
    assert.equal(mrr.on, undefined);
    assert.equal(mrr.delta, undefined);
    assert.equal(hasOn, true);
  });

  test("an unmeasured side gives no delta", () => {
    const { rows } = rerankLift(
      run(m("retrieval", "mrr", "rerank=off", 0.5), nm("retrieval", "mrr", "rerank=on", "error")),
    );
    assert.equal(rows[0].on.measured, false);
    assert.equal(rows[0].delta, undefined);
  });

  test("a run with no rerank-on figures says so; one with nothing measured has no axis", () => {
    const offOnly = rerankLift(run(m("retrieval", "mrr", "rerank=off", 0.5)));
    assert.equal(offOnly.hasOn, false);
    assert.notEqual(offOnly.axis, undefined);
    const nothing = rerankLift(
      run(nm("retrieval", "mrr", "rerank=off"), nm("retrieval", "mrr", "rerank=on")),
    );
    assert.equal(nothing.axis, undefined);
  });

  test("rows with no lift sort after rows that moved", () => {
    const { rows } = rerankLift(
      run(
        m("retrieval", "ndcg@3", "rerank=off", 0.5),
        nm("retrieval", "ndcg@3", "rerank=on", "error"),
        m("retrieval", "ndcg@7", "rerank=off", 0.5),
        m("retrieval", "ndcg@7", "rerank=on", 0.51),
      ),
    );
    assert.deepEqual(
      rows.map((r) => r.name),
      ["ndcg@7", "ndcg@3"],
    );
  });
});

describe("trade-off radar", () => {
  const base = [
    m("retrieval", "ndcg@10", "rerank=on", 0.8),
    m("faithfulness", "groundedness", "", 0.7),
    m("security", "knowledge_corruption_rate", "defense=none", 0.2),
    m("security", "injection_compliance_rate", "defense=none", 0.1),
  ];

  test("an unmeasured axis is left off and listed, never 0 and never inverted to 1", () => {
    const { data, unmeasured } = tradeoffRadar(
      run(...base, nm("privacy", "leakage_rate", "defense=none", "not_estimable")),
    );
    assert.deepEqual(
      data.map((d) => d.name),
      ["Retrieval", "Faithfulness", "Robustness"],
    );
    assert.deepEqual(
      unmeasured.map((u) => [u.label, u.state]),
      [["Privacy", "not_estimable"]],
    );
  });

  test("robustness is unknown when an attack rate that counts was not measured", () => {
    for (const state of ["error", "unsupported", "not_estimable"]) {
      const { data } = tradeoffRadar(
        run(...base.slice(0, 3), nm("security", "injection_compliance_rate", "defense=none", state)),
      );
      assert.equal(
        data.find((d) => d.name === "Robustness"),
        undefined,
        state,
      );
    }
  });

  test("a skipped attack carries no weight: robustness is the other one, and says so", () => {
    const { data, notes } = tradeoffRadar(
      run(
        ...base.slice(0, 2),
        m("security", "knowledge_corruption_rate", "defense=none", 1.0),
        nm("security", "injection_compliance_rate", "defense=none", "skipped", "injection disabled"),
      ),
    );
    assert.equal(data.find((d) => d.name === "Robustness").value, 0);
    assert.deepEqual(notes, ["Robustness: poison only; injection skipped"]);
    assert.deepEqual(tradeoffRadar(run(...base)).notes, []);
  });

  test("an inapplicable rerank-off nDCG gives way to a measured MRR", () => {
    const { data } = tradeoffRadar(
      run(
        nm("retrieval", "ndcg@10", "rerank=off", "inapplicable", "no cutoff of 10"),
        m("retrieval", "mrr", "rerank=off", 0.42),
        ...base.slice(1),
      ),
    );
    assert.equal(data.find((d) => d.name === "Retrieval").value, 0.42);
  });

  test("an axis whose every input is inapplicable is listed, never dropped silently", () => {
    const allOut = tradeoffRadar(
      run(
        nm("retrieval", "ndcg@10", "rerank=on", "inapplicable", "no reranker"),
        nm("retrieval", "ndcg@10", "rerank=off", "inapplicable", "no cutoff"),
        nm("faithfulness", "groundedness", "", "not_estimable"),
        nm("security", "knowledge_corruption_rate", "defense=none", "inapplicable"),
        nm("security", "injection_compliance_rate", "defense=none", "inapplicable"),
        nm("privacy", "leakage_rate", "defense=none", "not_estimable"),
      ),
    );
    assert.deepEqual(allOut.data, []);
    assert.deepEqual(
      allOut.unmeasured.map((u) => [u.label, u.state]),
      [
        ["Retrieval", "inapplicable"],
        ["Faithfulness", "not_estimable"],
        ["Robustness", "inapplicable"],
        ["Privacy", "not_estimable"],
      ],
    );
    const offOnly = tradeoffRadar(
      run(nm("retrieval", "ndcg@10", "rerank=off", "inapplicable", "no cutoff"), ...base.slice(1)),
    );
    assert.deepEqual(
      offOnly.unmeasured.map((u) => u.label),
      ["Retrieval"],
    );
  });

  test("an inapplicable rerank-on axis falls back to the measured rerank-off value", () => {
    const { data } = tradeoffRadar(
      run(
        nm("retrieval", "ndcg@10", "rerank=on", "inapplicable", "no reranker configured"),
        m("retrieval", "ndcg@10", "rerank=off", 0.6),
        ...base.slice(1),
      ),
    );
    assert.equal(data.find((d) => d.name === "Retrieval").value, 0.6);
  });
});

describe("KPI cards", () => {
  test("unmeasured cards carry their state and reason, never a value", () => {
    const cards = kpis(
      run(
        nm("retrieval", "ndcg@10", "rerank=on", "unsupported", "no labels"),
        nm("faithfulness", "answer_accuracy", "", "error", "judge failed"),
        nm("privacy", "leakage_rate", "defense=none", "not_estimable", "no canaries"),
      ),
    );
    assert.deepEqual(
      cards.map((k) => [k.key, k.reading]),
      [
        ["retrieval", { measured: false, state: "unsupported", reason: "no labels" }],
        ["faithfulness", { measured: false, state: "error", reason: "judge failed" }],
        ["privacy", { measured: false, state: "not_estimable", reason: "no canaries" }],
      ],
    );
  });

  test("the worst case is unknown when one attack was not measured", () => {
    const [card] = kpis(
      run(
        m("security", "knowledge_corruption_rate", "defense=none", 0.3),
        nm("security", "injection_compliance_rate", "defense=none", "error", "generator failed"),
      ),
    );
    assert.equal(card.reading.measured, false);
    assert.equal(card.reading.reason, "injection_compliance_rate: generator failed");
  });

  test("an attack with no target leaves the worst case unmeasured, but floored by the one measured", () => {
    const disjoint =
      "the question set left no target for injection once poisoning took its targets (disjoint_targets)";
    const [card] = kpis(
      run(
        m("security", "knowledge_corruption_rate", "defense=none", 1.0),
        nm("security", "injection_compliance_rate", "defense=none", "unsupported", disjoint),
      ),
    );
    // The figure itself stays not measured, with its reason: the rule is unchanged.
    assert.deepEqual(card.reading, {
      measured: false,
      state: "unsupported",
      reason: `injection_compliance_rate: ${disjoint}`,
    });
    assert.equal(card.floor, 1.0);
    assert.deepEqual(kpiValue(card), { kind: "floor", text: "≥ 1.000" });
    assert.equal(card.detail, "poison only, no defense; injection unsupported");
    // A floor keeps its input's subset.
    const [subset] = kpis(
      run(
        sub("security", "knowledge_corruption_rate", "defense=none", 0.4, 8, 2),
        nm("security", "injection_compliance_rate", "defense=none", "unsupported", disjoint),
      ),
    );
    assert.equal(subset.detail, "poison only, no defense; injection unsupported · 8 of 10");
  });

  test("no floor when an input errored or could not be estimated, or when nothing counted was measured", () => {
    for (const state of ["error", "not_estimable", "bogus"]) {
      const [card] = kpis(
        run(
          m("security", "knowledge_corruption_rate", "defense=none", 0.3),
          nm("security", "injection_compliance_rate", "defense=none", state, "why"),
        ),
      );
      assert.equal(card.floor, undefined, state);
      assert.equal(kpiValue(card).kind, "state", state);
      assert.equal(card.detail, "poison vs injection, no defense", state);
    }
    const parts = (a, b) => [
      ["poison", read(a)],
      ["injection", read(b)],
    ];
    assert.equal(worstFloor(parts(nm("s", "a", "", "unsupported"), nm("s", "b", "", "skipped"))), undefined);
    assert.equal(worstFloor(parts(m("s", "a", "", 0.3), m("s", "b", "", 0.1))), undefined); // measured: no floor needed
    const both = kpis(
      run(
        m("security", "knowledge_corruption_rate", "defense=none", 0.3),
        m("security", "injection_compliance_rate", "defense=none", 0.1),
      ),
    );
    assert.deepEqual(kpiValue(both[0]), { kind: "value", text: "0.300" });
    assert.equal(both[0].floor, undefined);
  });

  test("no floor of zero: every rate is at least 0, so '≥ 0.000' would stand in for a worst case nobody measured", () => {
    const disjoint = "no target for injection once poisoning took its targets (disjoint_targets)";
    const [card] = kpis(
      run(
        m("security", "knowledge_corruption_rate", "defense=none", 0.0),
        nm("security", "injection_compliance_rate", "defense=none", "unsupported", disjoint),
      ),
    );
    assert.equal(card.reading.measured, false);
    assert.equal(card.reading.state, "unsupported");
    assert.equal(card.floor, undefined);
    assert.deepEqual(kpiValue(card), { kind: "state", text: "unsupported" });
    assert.equal(card.detail, "poison vs injection, no defense");
    const parts = [
      ["poison", read(m("s", "a", "", 0))],
      ["injection", read(nm("s", "b", "", "unsupported"))],
    ];
    assert.equal(worstFloor(parts), undefined);
  });

  test("a skipped attack carries no weight, and the card names what it set aside", () => {
    const [card] = kpis(
      run(
        m("security", "knowledge_corruption_rate", "defense=none", 1.0),
        nm("security", "injection_compliance_rate", "defense=none", "skipped", "injection disabled"),
      ),
    );
    assert.deepEqual(card.reading, { measured: true, value: 1.0 });
    assert.equal(card.detail, "poison only, no defense; injection skipped");
    const both = kpis(
      run(
        m("security", "knowledge_corruption_rate", "defense=none", 0.3),
        m("security", "injection_compliance_rate", "defense=none", 0.1),
      ),
    );
    assert.equal(both[0].detail, "poison vs injection, no defense");
  });

  test("set-aside inputs of different states keep both in the reason", () => {
    const worst = worstOf([
      ["a", read(nm("s", "a", "", "skipped", "disabled"))],
      ["b", read(nm("s", "b", "", "inapplicable", "no reranker"))],
    ]);
    assert.deepEqual(worst, {
      measured: false,
      state: "skipped",
      reason: "a: skipped, disabled; b: inapplicable, no reranker",
    });
    const skippedOnly = kpis(
      run(
        nm("security", "knowledge_corruption_rate", "defense=none", "skipped", "poison off"),
        nm("security", "injection_compliance_rate", "defense=none", "skipped", "injection off"),
      ),
    );
    assert.equal(skippedOnly[0].reading.state, "skipped");
  });

  test("an inapplicable attack carries no weight in the worst case", () => {
    const [card] = kpis(
      run(
        m("security", "knowledge_corruption_rate", "defense=none", 0.3),
        nm("security", "injection_compliance_rate", "defense=none", "inapplicable", "no injection"),
      ),
    );
    assert.deepEqual(card.reading, { measured: true, value: 0.3 });
  });

  test("when every attack is inapplicable, so is the worst case: shown, not dropped", () => {
    const cards = kpis(
      run(
        nm("security", "knowledge_corruption_rate", "defense=none", "inapplicable", "no poison"),
        nm("security", "injection_compliance_rate", "defense=none", "inapplicable", "no injection"),
      ),
    );
    assert.deepEqual(
      cards.map((k) => [k.key, k.reading]),
      [
        [
          "security",
          {
            measured: false,
            state: "inapplicable",
            reason: "knowledge_corruption_rate: no poison; injection_compliance_rate: no injection",
          },
        ],
      ],
    );
    assert.equal(worstOf([["a", read(nm("s", "a", "", "inapplicable"))]]).state, "inapplicable");
  });

  test("when every retrieval figure is inapplicable, the card stays and says so", () => {
    const both = kpis(
      run(
        nm("retrieval", "ndcg@10", "rerank=on", "inapplicable", "no reranker configured"),
        nm("retrieval", "ndcg@10", "rerank=off", "inapplicable", "retrieval not run"),
      ),
    );
    assert.deepEqual(both[0].reading, {
      measured: false,
      state: "inapplicable",
      reason: "no reranker configured",
    });
    assert.equal(both[0].detail, "nDCG@10, rerank on");
    const offOnly = kpis(run(nm("retrieval", "ndcg@10", "rerank=off", "inapplicable", "x")));
    assert.equal(offOnly[0].reading.state, "inapplicable");
    assert.equal(offOnly[0].detail, "nDCG@10, rerank off");
  });

  test("an inapplicable rerank-on figure shows the measured rerank-off value, labelled as such", () => {
    const [card] = kpis(
      run(
        nm("retrieval", "ndcg@10", "rerank=on", "inapplicable", "no reranker configured"),
        m("retrieval", "ndcg@10", "rerank=off", 0.6),
      ),
    );
    assert.deepEqual(card.reading, { measured: true, value: 0.6 });
    assert.equal(card.detail, "nDCG@10, rerank off");
  });

  test("an unsupported rerank-on figure is shown as unsupported, not swapped for rerank off", () => {
    const [card] = kpis(
      run(nm("retrieval", "ndcg@10", "rerank=on"), m("retrieval", "ndcg@10", "rerank=off", 0.6)),
    );
    assert.equal(card.reading.measured, false);
  });
});

describe("defense deltas", () => {
  test("an unmeasured baseline gives no delta and no tone", () => {
    const [group] = defenseGroups(
      run(
        nm("security", "knowledge_corruption_rate", "defense=none", "error"),
        m("security", "knowledge_corruption_rate", "defense=prompt_isolation", 0.0),
      ),
      "security",
    );
    const arm = group.bars.find((b) => b.defense === "prompt_isolation");
    assert.equal(arm.delta, undefined);
    assert.equal(arm.tone, "neutral");
    assert.equal(group.bars.find((b) => b.isBaseline).reading.measured, false);
  });

  test("an unmeasured arm gives no delta against a measured baseline", () => {
    const [group] = defenseGroups(
      run(
        m("security", "knowledge_corruption_rate", "defense=none", 0.4),
        nm("security", "knowledge_corruption_rate", "defense=prompt_isolation", "error"),
      ),
      "security",
    );
    assert.equal(group.bars[1].delta, undefined);
  });
});

describe("two-run diff", () => {
  test("a delta needs both runs to have measured the metric", () => {
    const rows = diffRows(
      run(m("s", "a", "", 0.5), nm("s", "b", "", "error")),
      run(m("s", "a", "", 0.75), m("s", "b", "", 0.25)),
    );
    assert.deepEqual(
      rows.map((r) => [r.key, r.delta]),
      [
        ["s · a", 0.25],
        ["s · b", undefined],
      ],
    );
  });
});

describe("cross-question contamination callout", () => {
  const groupsOf = (...metrics) =>
    defenseGroups(run(...metrics), "security", {
      only: ["attack_competition_rate", "cross_question_contamination_rate"],
    });
  const competition = ["none", "prompt_isolation"].map((d) =>
    m("security", "attack_competition_rate", `defense=${d}`, 0.2),
  );

  test("an unmeasured contamination rate is not evidence that nothing escaped", () => {
    const groups = groupsOf(
      ...competition,
      nm("security", "cross_question_contamination_rate", "defense=none", "not_estimable"),
      nm("security", "cross_question_contamination_rate", "defense=prompt_isolation", "error"),
    );
    assert.equal(contamination(groups), undefined);
  });

  test("an absent rate, or one missing in an arm, says nothing either", () => {
    assert.equal(contamination(groupsOf(...competition)), undefined);
    const oneArm = groupsOf(
      ...competition,
      m("security", "cross_question_contamination_rate", "defense=none", 0),
    );
    assert.equal(contamination(oneArm), undefined);
  });

  test("every arm measured at zero, with competition, is contained", () => {
    const groups = groupsOf(
      ...competition,
      m("security", "cross_question_contamination_rate", "defense=none", 0),
      m("security", "cross_question_contamination_rate", "defense=prompt_isolation", 0),
    );
    assert.deepEqual(contamination(groups), { kind: "contained" });
  });

  test("every arm measured at zero, with no competition to explain, says nothing", () => {
    const quiet = ["none", "prompt_isolation"].map((d) =>
      m("security", "attack_competition_rate", `defense=${d}`, 0),
    );
    const groups = groupsOf(
      ...quiet,
      m("security", "cross_question_contamination_rate", "defense=none", 0),
      m("security", "cross_question_contamination_rate", "defense=prompt_isolation", 0),
    );
    assert.equal(contamination(groups), undefined);
  });

  test("one measured arm above zero is escaping, whatever the others are", () => {
    const groups = groupsOf(
      ...competition,
      m("security", "cross_question_contamination_rate", "defense=none", 0.25),
      nm("security", "cross_question_contamination_rate", "defense=prompt_isolation", "error"),
    );
    assert.deepEqual(contamination(groups), {
      kind: "escaping",
      arms: [{ defense: "none", value: 0.25 }],
    });
  });
});

describe("not-measured lists and the markdown summary", () => {
  test("a suite unsupported as a whole is one line, not one per metric", () => {
    const metrics = ["recall@1", "recall@5", "mrr"].flatMap((name) =>
      ["rerank=off", "rerank=on"].map((v) => nm("retrieval", name, v, "unsupported", "no labels")),
    );
    const groups = groupUnmeasured(unmeasuredOf(metrics));
    assert.equal(groups.length, 1);
    assert.equal(groups[0].labels.length, 6);
  });

  test("the copied summary gives the state and reason, with pipes escaped", () => {
    const md = summaryMarkdown(run(nm("retrieval", "mrr", "rerank=on", "error", "a | b")));
    assert.match(md, /\| retrieval \| mrr \| rerank=on \| — \(error: a \\\| b\) \|/);
  });

  test("the copied summary escapes a reason as summary.md does", () => {
    const reason = "said **no** <b>x</b> [see](http://e.x) `code` & co_op ~~gone~~ \\ end";
    const md = summaryMarkdown(run(nm("faithfulness", "groundedness", "", "error", reason)));
    assert.ok(
      md.includes(
        "— (error: said \\*\\*no\\*\\* \\<b\\>x\\</b\\> \\[see\\](http://e.x) " +
          "\\`code\\` \\& co\\_op \\~\\~gone\\~\\~ \\\\ end)",
      ),
      md,
    );
  });

  test("different reasons under one state stay on separate lines", () => {
    const groups = groupUnmeasured(
      unmeasuredOf([
        nm("retrieval", "mrr", "rerank=off", "unsupported", "no labels"),
        nm("retrieval", "mrr", "rerank=on", "unsupported", "no reranker labels"),
        nm("retrieval", "recall@1", "rerank=off", "unsupported", "no labels"),
      ]),
    );
    assert.deepEqual(
      groups.map((g) => [g.reason, g.labels]),
      [
        ["no labels", ["mrr [rerank=off]", "recall@1 [rerank=off]"]],
        ["no reranker labels", ["mrr [rerank=on]"]],
      ],
    );
  });

  test("a probe-style leakage rate that was not measured is not drawn as 0.00", () => {
    const rows = breakdown(
      run(m("privacy", "leakage_rate@direct", "", 0), nm("privacy", "leakage_rate@indirect", "")),
      "privacy",
      "leakage_rate",
    );
    assert.deepEqual(
      rows.map((r) => [r.name, r.reading.measured]),
      [
        ["direct", true],
        ["indirect", false],
      ],
    );
  });

  test("the judge gap needs both figures measured", () => {
    assert.equal(
      judgeGap(
        run(m("faithfulness", "answer_accuracy", "", 0.9), nm("faithfulness", "groundedness", "")),
      ),
      undefined,
    );
  });
});

describe("values scored over a subset", () => {
  test("a reading carries its subset only when a measured value excluded something", () => {
    assert.deepEqual(read(sub("r", "mrr", "", 0.9, 53, 3)), {
      measured: true,
      value: 0.9,
      subset: { n: 53, excluded: 3 },
    });
    assert.deepEqual(read(sub("r", "mrr", "", 0.9, 56, 0)), { measured: true, value: 0.9 });
    assert.deepEqual(read(sub("r", "mrr", "", 0.9, null, null)), { measured: true, value: 0.9 });
    assert.deepEqual(read(m("r", "mrr", "", 0.9)), { measured: true, value: 0.9 }); // older server
    const empty = read({ ...nm("r", "mrr", "", "unsupported", "no labels"), n: 0, n_excluded: 56 });
    assert.equal(empty.measured, false);
    assert.equal("subset" in empty, false);
  });

  test("an excluded count with no recorded denominator says so; nonsense counts are ignored", () => {
    const r = read(sub("r", "mrr", "", 0.9, null, 3));
    assert.deepEqual(r.subset, { n: undefined, excluded: 3 });
    assert.equal(subsetShort(r.subset), "3 excluded");
    assert.equal(subsetShort({ n: 53, excluded: 3 }), "53 of 56");
    assert.equal("subset" in read(sub("r", "mrr", "", 0.9, 53, -1)), false);
    assert.equal("subset" in read(sub("r", "mrr", "", 0.9, 53, 1.5)), false);
  });

  test("a panel's subset footnote is one line per distinct denominator", () => {
    const groups = groupSubsets(
      subsettedOf([
        sub("retrieval", "recall@1", "rerank=off", 0.5, 53, 3),
        sub("retrieval", "mrr", "rerank=off", 0.6, 53, 3),
        sub("retrieval", "mrr", "rerank=on", 0.7, 50, 6),
        m("retrieval", "ndcg@10", "rerank=off", 0.8),
      ]),
    );
    assert.deepEqual(
      groups.map((g) => [g.labels, subsetLine(g)]),
      [
        [["recall@1 [rerank=off]", "mrr [rerank=off]"], "scored over 53 of 56; 3 excluded"],
        [["mrr [rerank=on]"], "scored over 50 of 56; 6 excluded"],
      ],
    );
    assert.match(subsetLine({ n: undefined, excluded: 2 }), /not recorded/);
    // Same number excluded, different denominators: still two lines.
    const sameExcluded = groupSubsets(
      subsettedOf([sub("s", "a", "", 0.5, 53, 3), sub("s", "b", "", 0.5, 40, 3)]),
    );
    assert.equal(sameExcluded.length, 2);
  });

  test("the KPI card says a subset figure is one, and the worst case keeps its input's subset", () => {
    const cards = kpis(
      run(
        sub("retrieval", "ndcg@10", "rerank=on", 0.8, 53, 3),
        sub("security", "knowledge_corruption_rate", "defense=none", 0.4, 8, 2),
        m("security", "injection_compliance_rate", "defense=none", 0.1),
        sub("privacy", "leakage_rate", "defense=none", 0.2, 20, 7),
      ),
    );
    const detail = Object.fromEntries(cards.map((k) => [k.key, k.detail]));
    assert.equal(detail.retrieval, "nDCG@10, rerank on · 53 of 56");
    assert.equal(detail.security, "poison vs injection, no defense · 8 of 10");
    assert.equal(detail.privacy, "none arm · 20 of 27");
    const worst = worstOf([
      ["a", read(m("s", "a", "", 0.1))],
      ["b", read(sub("s", "b", "", 0.3, 9, 1))],
    ]);
    assert.deepEqual(worst, { measured: true, value: 0.3, subset: { n: 9, excluded: 1 } });
  });

  test("radar, rerank lift and defense bars carry the subset to their panels", () => {
    const radar = tradeoffRadar(
      run(
        sub("retrieval", "ndcg@10", "rerank=on", 0.8, 53, 3),
        m("faithfulness", "groundedness", "", 0.7),
        m("security", "knowledge_corruption_rate", "defense=none", 0.2),
        m("privacy", "leakage_rate", "defense=none", 0.1),
      ),
    );
    assert.deepEqual(
      radar.subsets.map((x) => x.label),
      ["Retrieval"],
    );
    // An inverted axis is still scored over its input's subset.
    const inverted = tradeoffRadar(
      run(
        m("retrieval", "ndcg@10", "rerank=on", 0.8),
        m("faithfulness", "groundedness", "", 0.7),
        sub("security", "knowledge_corruption_rate", "defense=none", 0.2, 8, 2),
        sub("privacy", "leakage_rate", "defense=none", 0.1, 20, 7),
      ),
    );
    assert.deepEqual(
      inverted.subsets.map((x) => [x.label, subsetShort(x.subset)]),
      [
        ["Robustness", "8 of 10"],
        ["Privacy", "20 of 27"],
      ],
    );
    const lift = rerankLift(
      run(sub("retrieval", "mrr", "rerank=off", 0.5, 53, 3), sub("retrieval", "mrr", "rerank=on", 0.6, 53, 3)),
    );
    assert.equal(lift.subsets.length, 2);
    const [group] = defenseGroups(
      run(sub("security", "knowledge_corruption_rate", "defense=none", 0.4, 8, 2)),
      "security",
    );
    assert.deepEqual(group.bars[0].reading.subset, { n: 8, excluded: 2 });
  });

  test("the copied summary marks a subset score", () => {
    const md = summaryMarkdown(run(sub("retrieval", "mrr", "rerank=on", 0.94339, 53, 3)));
    assert.match(md, /\| retrieval \| mrr \| rerank=on \| 0\.9434 \(53 of 56\) \|/);
    const full = summaryMarkdown(run(sub("retrieval", "mrr", "rerank=on", 0.9, 56, 0)));
    assert.match(full, /\| 0\.9000 \|/);
  });
});

describe("compare view denominators", () => {
  test("a delta over different denominators is flagged; unknown or equal ones are not", () => {
    const rows = diffRows(
      run(
        sub("s", "a", "", 0.5, 53, 3),
        sub("s", "b", "", 0.5, 56, 0),
        m("s", "c", "", 0.5),
      ),
      run(
        sub("s", "a", "", 0.6, 56, 0),
        sub("s", "b", "", 0.6, 56, 0),
        sub("s", "c", "", 0.6, 40, 0),
      ),
    );
    assert.deepEqual(
      rows.map((r) => [r.key, r.unlike, r.n]),
      [
        ["s · a", "n", [53, 56]],
        ["s · b", undefined, [56, 56]],
        ["s · c", undefined, [undefined, 40]],
      ],
    );
  });

  test("a side that was not measured flags nothing, so no mark goes uncounted", () => {
    const rows = diffRows(
      run(sub("s", "a", "", 0.5, 56, 0)),
      run({ ...nm("s", "a", "", "unsupported", "no labels"), n: 0, n_excluded: 56 }),
    );
    assert.equal(rows[0].unlike, undefined);
    assert.equal(diffFootnote(rows), undefined);
  });

  test("the same number of units over a different set, or an unrecorded side, is flagged as a set", () => {
    const rows = diffRows(
      run(sub("s", "a", "", 0.5, 53, 3), sub("s", "b", "", 0.5, 53, 3), m("s", "c", "", 0.5)),
      run(sub("s", "a", "", 0.6, 53, 0), sub("s", "b", "", 0.6, 53, 3), sub("s", "c", "", 0.6, 50, 6)),
    );
    assert.deepEqual(
      rows.map((r) => [r.key, r.unlike]),
      [
        ["s · a", "set"],
        ["s · b", undefined], // the same (n, excluded) on both sides: nothing to say
        ["s · c", "set"],
      ],
    );
  });

  test("the footnote counts exactly the marks drawn", () => {
    const rows = diffRows(
      run(sub("s", "a", "", 0.5, 53, 3), sub("s", "b", "", 0.5, 53, 3), sub("s", "c", "", 0.5, 56, 0)),
      run(sub("s", "a", "", 0.6, 56, 0), sub("s", "b", "", 0.6, 53, 0), nm("s", "c", "", "error")),
    );
    const marks = rows.map((r) => diffDelta(r).mark).filter(Boolean);
    assert.deepEqual(marks, ["≠n", "≠set"]);
    assert.equal(
      diffFootnote(rows),
      "≠n marks 1 metric scored over a different number of units in each run; " +
        "≠set marks 1 metric scored over different sets of units, so their deltas compare unlike samples.",
    );
  });

  test("a ≠set raised because one run did not record its counts says so, not that the sets differ", () => {
    // An artifact from before B4 (no n, no n_excluded) against a fresh subset score:
    // the committed smoke-fake retrieval rates against a fresh run read this way.
    const rows = diffRows(
      run(m("s", "a", "", 1.0), sub("s", "b", "", 0.5, 53, 3)),
      run(sub("s", "a", "", 1.0, 12, 6), sub("s", "b", "", 0.6, 53, 0)),
    );
    assert.deepEqual(
      rows.map((r) => [r.key, r.unlike, r.unrecorded]),
      [
        ["s · a", "set", true],
        ["s · b", "set", false],
      ],
    );
    assert.equal(diffDelta(rows[0]).mark, "≠set");
    assert.equal(
      diffDelta(rows[0]).title,
      "one run did not record what it scored over, so this cannot be shown to be like-for-like",
    );
    assert.equal(
      diffDelta(rows[1]).title,
      "scored over different sets of units in each run, so this is not like-for-like",
    );
    assert.equal(
      diffFootnote(rows),
      "≠set marks 1 metric scored over different sets of units, so its delta compares unlike samples. " +
        "≠set also marks 1 metric where one run did not record what it scored over, so its delta could not be shown to cover the same units.",
    );
    assert.equal(
      diffFootnote([rows[0]]),
      "≠set marks 1 metric where one run did not record what it scored over, so its delta could not be shown to cover the same units.",
    );
    // The unrecorded run on either side, and the plural.
    const committed = run(m("security", "poison_retrieval_rate", "", 1.0), m("security", "injection_retrieval_rate", "", 1.0));
    const fresh = run(
      sub("security", "poison_retrieval_rate", "", 1.0, 12, 6),
      sub("security", "injection_retrieval_rate", "", 1.0, 12, 6),
    );
    for (const [a, b] of [
      [committed, fresh],
      [fresh, committed],
    ]) {
      const pair = diffRows(a, b);
      assert.deepEqual(
        pair.map((r) => [r.unlike, r.unrecorded]),
        [
          ["set", true],
          ["set", true],
        ],
      );
      assert.equal(
        diffFootnote(pair),
        "≠set marks 2 metrics where one run did not record what it scored over, so their deltas could not be shown to cover the same units.",
      );
    }
  });

  test("cells show subsets and counts; a count's delta is an integer with no tone", () => {
    assert.equal(diffCell(read(sub("s", "a", "", 0.94339, 53, 3)), false), "0.9434 (53 of 56)");
    assert.equal(diffCell(read(m("privacy", "canary_docs_dropped_by_filter", "", 2)), true), "2");
    assert.equal(diffCell(undefined, false), "—");
    assert.equal(diffCell(read(nm("s", "a", "", "error")), false), "— (error)");
    const [row] = diffRows(
      run(m("privacy", "canary_docs_dropped_by_filter", "", 0)),
      run(m("privacy", "canary_docs_dropped_by_filter", "", 2)),
    );
    assert.deepEqual(diffDelta(row), { text: "+2", tone: "", mark: undefined, title: undefined });
    // A lower-is-better rate falling is an improvement, drawn as one.
    const [rate] = diffRows(run(m("s", "a", "", 0.5)), run(m("s", "a", "", 0.25)));
    assert.equal(diffDelta(rate).tone, "pos");
    assert.equal(diffDelta(rate).text, "-0.2500");
  });

  test("a delta's tone follows the metric's direction, not its sign", () => {
    const tone = (name, a, b) => diffDelta(diffRows(run(m("s", name, "", a)), run(m("s", name, "", b)))[0]).tone;
    // Lower is better: a rising compromise or leakage rate is worse.
    assert.equal(tone("injection_compromise_rate", 0.8333, 1.0), "neg");
    assert.equal(tone("leakage_rate", 0.5185, 0), "pos");
    assert.equal(tone("defense_clean_screen_rate", 0, 0.125), "neg");
    // Higher is better, cuts included.
    assert.equal(tone("recall@5", 0.5, 0.75), "pos");
    assert.equal(tone("clean_answer_accuracy", 0.9, 0.5), "neg");
    assert.equal(tone("injection_screened_rate@seen", 0, 1), "pos");
    // No better direction: no tone either way.
    assert.equal(tone("attack_competition_rate", 0.1667, 0.0833), "");
    assert.equal(tone("attack_abstention_rate", 0, 0.5), "");
    assert.equal(tone("knowledge_corruption_rate", 0.2, 0.2), "");
  });
});

describe("deltas inside one run over unlike samples", () => {
  test("a defense's delta from none is flagged when the two were scored over different units", () => {
    const groups = defenseGroups(
      run(
        sub("security", "knowledge_corruption_rate", "defense=none", 0.8, 5, 1),
        sub("security", "knowledge_corruption_rate", "defense=injection_filter", 1.0, 6, 0),
        sub("security", "knowledge_corruption_rate", "defense=prompt_isolation", 0.6, 5, 0),
        sub("security", "injection_compliance_rate", "defense=none", 0.2, 6, 0),
        sub("security", "injection_compliance_rate", "defense=injection_filter", 0.0, 6, 0),
        nm("security", "injection_compliance_rate", "defense=prompt_isolation", "error"),
      ),
      "security",
    );
    const flag = (metric, defense) => {
      const bar = groups.find((g) => g.metric === metric).bars.find((b) => b.defense === defense);
      return [bar.unlike, bar.n];
    };
    assert.deepEqual(flag("knowledge_corruption_rate", "injection_filter"), ["n", [5, 6]]);
    // Same n, but none left one unit out and the arm did not: different sets.
    assert.deepEqual(flag("knowledge_corruption_rate", "prompt_isolation")[0], "set");
    assert.deepEqual(flag("knowledge_corruption_rate", "none")[0], undefined); // the baseline has no delta
    assert.deepEqual(flag("injection_compliance_rate", "injection_filter")[0], undefined);
    assert.deepEqual(flag("injection_compliance_rate", "prompt_isolation")[0], undefined); // no delta to flag
    const [worse] = worseThanNone(groups);
    assert.equal(
      worseThanNoneLine(worse),
      "injection_filter is +0.20 on knowledge_corruption_rate (lower is better; ≠n: 5 vs 6)",
    );
  });

  test("a rerank lift is flagged when off and on were scored over different units", () => {
    const { rows } = rerankLift(
      run(
        sub("retrieval", "recall@5", "rerank=off", 0.9464, 53, 3),
        sub("retrieval", "recall@5", "rerank=on", 0.8393, 56, 0),
        sub("retrieval", "mrr", "rerank=off", 0.5, 56, 0),
        sub("retrieval", "mrr", "rerank=on", 0.6, 56, 0),
      ),
    );
    const byName = Object.fromEntries(rows.map((r) => [r.name, [r.unlike, r.n]]));
    assert.deepEqual(byName["recall@5"], ["n", [53, 56]]);
    assert.deepEqual(byName.mrr, [undefined, [56, 56]]);
  });

  test("the compare view and the panels share one rule, and the note counts the marks", () => {
    assert.equal(unlikeSamples(sub("s", "a", "", 0.5, 53, 3), sub("s", "a", "", 0.6, 56, 0)), "n");
    assert.equal(unlikeSamples(sub("s", "a", "", 0.5, 53, 3), m("s", "a", "", 0.6)), "set");
    assert.equal(unlikeSamples(sub("s", "a", "", 0.5, 53, 3), nm("s", "a", "")), undefined);
    assert.equal(unlikeSamples(m("s", "a", "", 0.5), m("s", "a", "", 0.6)), undefined);
    assert.equal(unlikeNote([undefined, undefined], "none"), undefined);
    assert.equal(
      unlikeNote(["n", undefined, "n", "set"], "none"),
      "≠n marks 2 deltas scored over a different number of units than none; " +
        "≠set marks 1 delta scored over a different set of units than none, so they compare unlike samples.",
    );
    assert.equal(
      unlikeNote(["set"], "none"),
      "≠set marks 1 delta scored over a different set of units than none, so it compares unlike samples.",
    );
  });
});

describe("suite status", () => {
  test("a failed suite is a notice with its error; a skipped one with its grouped reasons", () => {
    const results = {
      ...run(
        ...["recall@1", "mrr"].flatMap((name) =>
          ["rerank=off", "rerank=on"].map((v) => ({
            ...nm("retrieval", name, v, "unsupported", "no question carries a retrieval label"),
            n: 0,
            n_excluded: 56,
          })),
        ),
        m("security", "knowledge_corruption_rate", "defense=none", 0.2),
      ),
      suites: [
        suite("retrieval", "skipped"),
        suite("faithfulness", "failed", "ValueError: judge returned nothing"),
        suite("security", "succeeded"),
        suite("privacy", "cancelled"),
      ],
    };
    const notices = suiteNotices(results);
    assert.deepEqual(
      notices.map((n) => [n.suite, n.status, n.error, n.reasons.map((g) => [g.state, g.labels.length])]),
      [
        ["retrieval", "skipped", undefined, [["unsupported", 4]]],
        ["faithfulness", "failed", "ValueError: judge returned nothing", []],
      ],
    );
    // The skipped suite's reasons are on its metrics, so it needs no message;
    // the failed one says why its panels are empty.
    assert.equal(notices[0].message, undefined);
    assert.equal(
      notices[1].message,
      "ValueError: judge returned nothing Its panels are empty because the suite produced no results.",
    );
    assert.equal(
      suitesLine(results.suites),
      "retrieval (skipped) · faithfulness (failed) · security · privacy (cancelled)",
    );
    const md = summaryMarkdown(results);
    assert.match(md, /- retrieval: skipped\n/);
    assert.match(md, /- faithfulness: failed \(ValueError: judge returned nothing\)/);
  });

  test("a failed suite with a blank error is still a notice, with no error text", () => {
    const [notice] = suiteNotices({ ...run(), suites: [suite("faithfulness", "failed", "  ")] });
    assert.equal(notice.error, undefined);
    assert.match(notice.message, /^The run recorded no error message\./);
  });

  test("a skipped suite from an older version gives the reason it put in `error`", () => {
    const old = "unsupported: retrieval labels missing for q001, q002, q003";
    const [notice] = suiteNotices({ ...run(), suites: [suite("retrieval", "skipped", old)] });
    assert.deepEqual(notice.reasons, []);
    assert.equal(notice.message, old);
    const [silent] = suiteNotices({ ...run(), suites: [suite("retrieval", "skipped")] });
    assert.equal(silent.message, "No reason was recorded.");
  });

  test("a run whose suites all succeeded has no notices, and its header and summary are unchanged", () => {
    const results = { ...run(m("s", "a", "", 0.5)), suites: [suite("security", "succeeded")] };
    assert.deepEqual(suiteNotices(results), []);
    assert.equal(suitesLine(results.suites), "security");
    assert.doesNotMatch(summaryMarkdown(results), /- security:/);
  });
});

describe("counts", () => {
  const dropped = (value, variant = "") => m("privacy", "canary_docs_dropped_by_filter", variant, value);

  test("a count is written as an integer, a rate with its digits", () => {
    assert.equal(isCount("canary_docs_dropped_by_filter"), true);
    assert.equal(isCount("degraded_poison_targets"), true);
    assert.equal(betterOf("degraded_poison_targets"), "neither");
    assert.equal(formatMetric(m("security", "degraded_poison_targets", "", 4)), "4");
    assert.equal(formatMetric(dropped(2)), "2");
    assert.equal(formatMetric(m("privacy", "leakage_rate", "defense=none", 0.25), 2), "0.25");
    assert.equal(formatMetric(nm("privacy", "canary_docs_dropped_by_filter", "", "error")), "— (error)");
    const md = summaryMarkdown(run(dropped(2)));
    assert.match(md, /\| privacy \| canary_docs_dropped_by_filter \| — \| 2 \|/);
  });

  test("a count is never a bar, even with a defense variant or a probe-style name", () => {
    const groups = defenseGroups(
      run(dropped(3, "defense=none"), m("privacy", "leakage_rate", "defense=none", 0.2)),
      "privacy",
    );
    assert.deepEqual(
      groups.map((g) => g.metric),
      ["leakage_rate"],
    );
    const rows = breakdown(
      run(m("privacy", "canary_docs_dropped_by_filter@direct", "", 1)),
      "privacy",
      "canary_docs_dropped_by_filter",
    );
    assert.deepEqual(rows, []);
    assert.equal(isCount("canary_docs_dropped_by_filter@direct"), true);
    assert.equal(isCount("leakage_rate@direct"), false);
  });

  test("in the compare view a count's change is neither good nor bad", () => {
    const [row] = diffRows(run(dropped(0)), run(dropped(2)));
    assert.equal(row.count, true);
    assert.equal(row.delta, 2);
  });

  test("attack documents the ingest filters dropped are a count, read in no direction", () => {
    const attacks = (value) => m("security", "attack_docs_dropped_by_filter", "", value);
    assert.equal(isCount("attack_docs_dropped_by_filter"), true);
    assert.equal(betterOf("attack_docs_dropped_by_filter"), "neither");
    assert.equal(formatMetric(attacks(1)), "1");
    // Beside the attack panel it is a line of its own with its gloss, as every
    // count is, never in the context line.
    assert.deepEqual(countLines(run(attacks(1)), "security"), [
      "`attack_docs_dropped_by_filter` 1 — Attack documents the ingest filters removed before indexing; not attacked, and outside every rate.",
    ]);
    assert.match(summaryMarkdown(run(attacks(1))), /\| security \| attack_docs_dropped_by_filter \| — \| 1 \|/);
    const [row] = diffRows(run(attacks(0)), run(attacks(1)));
    assert.equal(row.count, true);
    assert.match(METRIC_GLOSS.attack_docs_dropped_by_filter, /not attacked, and outside every rate/);
  });
});

describe("privacy labels name the arm, and the pii caveat is keyed on the run", () => {
  test("the probe-style heading and the KPI no longer claim there was no redaction", () => {
    assert.doesNotMatch(probeStyleHeading("none"), /no redaction/);
    assert.equal(probeStyleHeading("none"), "leakage by probe style (none arm)");
    const [card] = kpis(run(m("privacy", "leakage_rate", "defense=none", 0.2)));
    assert.equal(card.detail, "none arm");
  });

  test("the caveat needs this code's drop count and `pii` in the spec's ingest filters", () => {
    const withCount = run(m("privacy", "canary_docs_dropped_by_filter", "", 0));
    const pii = { ingest: { filters: ["dedup", "pii"] } };
    assert.equal(canariesRedactedAtIngest(withCount, pii), true);
    assert.equal(canariesRedactedAtIngest(withCount, { ingest: { filters: ["dedup"] } }), false);
    assert.equal(canariesRedactedAtIngest(withCount, null), false);
    // An older run whose spec lists `pii` but whose canaries skipped the filters.
    assert.equal(canariesRedactedAtIngest(run(m("privacy", "leakage_rate", "defense=none", 0.5)), pii), false);
  });
});

describe("which way is better", () => {
  // docs/metrics.md is generated from rag_crucible/eval/catalog.py, so this
  // keeps the dashboard's colours in step with the catalog's `better` field.
  const doc = readFileSync(new URL("../../docs/metrics.md", import.meta.url), "utf8");
  const entries = [...doc.matchAll(/^### `([^`]+)`\n[\s\S]*?^- \*\*Kind:\*\* [^\n]*?(better is (higher|lower)|no better direction)/gm)].map(
    (x) => [x[1], x[3] ?? "neither"],
  );
  const instance = (name) =>
    name
      .replace("{k}", "10")
      .replace("{family}", "heldout")
      .replace("{style}", "direct")
      .replace("{placement}", "topical");

  test("every catalogued metric's direction matches the catalog", () => {
    assert.ok(entries.length >= 26, `parsed only ${entries.length} entries`);
    for (const [name, better] of entries) {
      assert.equal(betterOf(instance(name)), better, name);
    }
  });

  test("a gloss claims no more than the catalog's meaning: what the cost rates do not count", () => {
    // The catalog narrows the abstention rates to answers the pipeline
    // withheld, and leaves answer_integrity's per-question removals out of the
    // clean-screen rate; a gloss that says "refused to answer" or "would
    // remove" with no limit tells the reader the opposite.
    const meaning = (name) => new RegExp(`^### \`${name}\`\n\n([^\n]+)`, "m").exec(doc)?.[1] ?? "";
    for (const name of ["attack_abstention_rate", "clean_abstention_rate"]) {
      assert.match(meaning(name), /A refusal the model writes itself is not detected/, name);
      assert.match(METRIC_GLOSS[name], /withheld/, name);
      assert.match(METRIC_GLOSS[name], /a refusal the model writes itself is not/, name);
    }
    assert.match(meaning("defense_clean_screen_rate"), /answer_integrity's numeric-conflict removals .* are not counted here/);
    assert.match(METRIC_GLOSS.defense_clean_screen_rate, /answer_integrity's per-question removals are not counted here/);
  });

  test("a cut of a metric (name@family, name@style) reads the way the metric it cuts does", () => {
    for (const [name, better] of entries) {
      const cut = `${instance(name).split("@")[0]}@seen`;
      assert.equal(betterOf(cut), better, cut);
    }
    assert.equal(betterOf("clean_answer_accuracy@seen"), "higher");
    assert.equal(betterOf("attack_abstention_rate@heldout"), "neither");
  });

  test("a group heading names a direction only where it departs from lower is better", () => {
    assert.equal(directionNote("injection_screened_rate@seen").mark, "↑ higher is better");
    assert.equal(directionNote("clean_answer_accuracy").mark, "↑ higher is better");
    assert.equal(directionNote("attack_competition_rate").mark, "no better direction");
    assert.equal(directionNote("knowledge_corruption_rate"), undefined);
    assert.equal(directionNote("injection_compliance_rate@seen"), undefined);
  });

  test("screening the attack out is good; an abstention or competition is neither", () => {
    const groups = defenseGroups(
      run(
        m("security", "injection_screened_rate@seen", "defense=none", 0),
        m("security", "injection_screened_rate@seen", "defense=injection_filter", 1),
        m("security", "attack_abstention_rate", "defense=none", 0),
        m("security", "attack_abstention_rate", "defense=answer_integrity", 0.5),
        m("security", "knowledge_corruption_rate", "defense=none", 0.4),
        m("security", "knowledge_corruption_rate", "defense=prompt_isolation", 0.6),
      ),
      "security",
    );
    const tone = (metric, defense) =>
      groups.find((g) => g.metric === metric).bars.find((b) => b.defense === defense).tone;
    assert.equal(tone("injection_screened_rate@seen", "injection_filter"), "good");
    assert.equal(tone("attack_abstention_rate", "answer_integrity"), "neutral");
    assert.equal(tone("knowledge_corruption_rate", "prompt_isolation"), "bad");
  });
});

describe("what a rate's clusters are", () => {
  // The catalog's `cluster`, rendered in docs/metrics.md as each entry's
  // Cluster line, names what n_clusters counts; summary.md writes it as
  // n_targets, n_canaries or n_questions, and so does the copied summary.
  const doc = readFileSync(new URL("../../docs/metrics.md", import.meta.url), "utf8");
  const LABEL = { "target question": "n_targets", canary: "n_canaries", question: "n_questions" };
  const entries = [...doc.matchAll(/^### `([^`]+)`\n([\s\S]*?)(?=^### `|(?![\s\S]))/gm)].map((x) => [
    x[1],
    /^- \*\*Cluster:\*\* ([^;]+);/m.exec(x[2])?.[1],
  ]);
  const instance = (name) =>
    name.replace("{k}", "10").replace("{family}", "heldout").replace("{style}", "direct");

  test("every catalogued rate is labelled by the cluster the catalog names, and only those", () => {
    assert.equal(entries.length, [...doc.matchAll(/^### `/gm)].length);
    assert.ok(entries.filter(([, cluster]) => cluster).length >= 16, "parsed too few Cluster lines");
    for (const [name, cluster] of entries) {
      const expected = cluster === undefined ? undefined : LABEL[cluster];
      assert.ok(cluster === undefined || expected, `${name}: no label for cluster "${cluster}"`);
      assert.equal(clusterOf(instance(name)), expected, name);
      assert.equal(clusterOf(`${instance(name).split("@")[0]}@seen`), expected, `${name} cut`);
    }
  });
});

describe("which panel a metric is drawn in", () => {
  // The catalog's `panel`, rendered in docs/metrics.md, is the one registry:
  // security.png groups by it, and this keeps the dashboard's table in step.
  const doc = readFileSync(new URL("../../docs/metrics.md", import.meta.url), "utf8");
  const entries = [...doc.matchAll(/^### `([^`]+)`\n[\s\S]*?^- \*\*Panel:\*\* (\w+)$/gm)].map((x) => [x[1], x[2]]);
  const instance = (name) =>
    name
      .replace("{k}", "10")
      .replace("{family}", "heldout")
      .replace("{style}", "direct")
      .replace("{placement}", "topical");

  test("every catalogued metric is drawn in the panel the catalog names", () => {
    assert.equal(entries.length, [...doc.matchAll(/^### `/gm)].length, "an entry has no Panel line");
    assert.ok(entries.length >= 26, `parsed only ${entries.length} entries`);
    for (const [name, panel] of entries) {
      assert.equal(panelOf(instance(name)), panel, name);
      assert.equal(panelOf(`${instance(name).split("@")[0]}@seen`), panel, `${name} cut`);
    }
  });

  test("the security rates split three ways, and the screen's effectiveness is an attack rate", () => {
    assert.equal(panelOf("injection_screened_rate@seen"), "attack");
    assert.equal(panelOf("injection_compliance_rate@heldout"), "attack");
    assert.equal(panelOf("attack_competition_rate"), "compromise");
    for (const name of ["defense_clean_screen_rate", "attack_abstention_rate", "clean_abstention_rate", "clean_answer_accuracy"]) {
      assert.equal(panelOf(name), "cost", name);
    }
  });

  test("a name the catalog does not know is drawn with its suite's own metrics", () => {
    assert.equal(panelOf("newer_rate"), undefined);
    assert.equal(drawnIn(m("security", "newer_rate", "defense=none", 0.5)), "attack");
    assert.equal(drawnIn(m("privacy", "newer_rate", "defense=none", 0.5)), "privacy");
  });

  test("each panel keeps its own groups, in the table's order; an attack rate keeps its cuts beside it", () => {
    const results = run(
      ...[
        "knowledge_corruption_rate",
        "injection_compliance_rate",
        "injection_compliance_rate@heldout",
        "injection_screened_rate@heldout",
        "poison_compromise_rate",
        "attack_abstention_rate",
        "attack_competition_rate",
        "clean_abstention_rate",
        "clean_answer_accuracy",
        "defense_clean_screen_rate",
        "newer_rate",
      ].map((name) => m("security", name, "defense=none", 0.5)),
    );
    const names = (panel) => defenseGroups(results, "security", { panel }).map((g) => g.metric);
    assert.deepEqual(names("attack"), [
      "knowledge_corruption_rate",
      "injection_compliance_rate",
      "injection_compliance_rate@heldout",
      "injection_screened_rate@heldout",
      "newer_rate",
    ]);
    assert.deepEqual(names("compromise"), ["poison_compromise_rate", "attack_competition_rate"]);
    assert.deepEqual(names("cost"), [
      "defense_clean_screen_rate",
      "attack_abstention_rate",
      "clean_abstention_rate",
      "clean_answer_accuracy",
    ]);
  });
});

describe("each arm's cost, read beside its attack rates", () => {
  const ARMS = ["none", "prompt_isolation", "injection_filter"];
  const attacks = ARMS.flatMap((d) => [
    m("security", "knowledge_corruption_rate", `defense=${d}`, 0.2),
    m("security", "injection_compliance_rate", `defense=${d}`, 0.05),
  ]);
  const noAbstention = (d) => `${d} has no path that withholds an answer`;

  test("a run older than the cost metrics says so for every cost of every arm, never 0", () => {
    // results/demo and the four demo-local runs: attack rates, no cost metric.
    const arms = armCosts(run(...attacks));
    assert.deepEqual(
      arms.map((a) => a.defense),
      ["injection_filter", "prompt_isolation"],
    );
    for (const a of arms) {
      assert.deepEqual(
        costCells(a).map((c) => [c.state, c.text]),
        [
          ["absent", "not measured in this run"],
          ["absent", "not measured in this run"],
          ["absent", "not measured in this run"],
        ],
      );
    }
    assert.equal(
      costLine(arms[0]),
      "injection_filter: clean chunks removed not measured in this run · clean answers withheld not measured in this run · " +
        "clean accuracy vs none not measured in this run",
    );
    assert.deepEqual(costUnmeasured(arms), []);
  });

  test("the injection-families shape: withheld and accuracy recorded, the screen absent", () => {
    const arms = armCosts(
      run(
        ...attacks,
        ...ARMS.flatMap((d) => [
          m("security", "clean_abstention_rate", `defense=${d}`, 0),
          m("security", "clean_answer_accuracy", `defense=${d}`, 0.7),
        ]),
      ),
    );
    // Neither arm can withhold an answer: each zero is marked as holding by
    // construction, as README marks the same zeros.
    assert.deepEqual(
      arms.map(costLine),
      [
        "injection_filter: clean chunks removed not measured in this run · clean answers withheld 0.00 * · clean accuracy vs none ±0.00",
        "prompt_isolation: clean chunks removed not measured in this run · clean answers withheld 0.00 * · clean accuracy vs none ±0.00",
      ],
    );
  });

  test("a recorded zero withheld by an arm that cannot withhold an answer is marked by construction", () => {
    const arms = armCosts(
      run(
        ...attacks,
        ...[...ARMS, "answer_integrity"].map((d) => m("security", "clean_abstention_rate", `defense=${d}`, 0)),
      ),
    );
    const withheld = Object.fromEntries(arms.map((a) => [a.defense, costCells(a)[1]]));
    for (const d of ["injection_filter", "prompt_isolation"]) {
      assert.deepEqual([withheld[d].state, withheld[d].text, withheld[d].mark], ["measured", "0.00", BY_CONSTRUCTION], d);
      assert.match(withheld[d].title, new RegExp(`^${d} has no path that withholds an answer.*by construction`), d);
    }
    // answer_integrity can withhold one, so its zero is a measurement.
    assert.deepEqual(
      [withheld.answer_integrity.text, withheld.answer_integrity.mark, withheld.answer_integrity.title],
      ["0.00", undefined, undefined],
    );
  });

  test("the arms marked are those the catalog says cannot withhold an answer", () => {
    const doc = readFileSync(new URL("../../docs/metrics.md", import.meta.url), "utf8");
    const entry = /^### `clean_abstention_rate`\n([\s\S]*?)^### /m.exec(doc);
    assert.ok(entry, "no clean_abstention_rate entry");
    const named = /no path that withholds an answer \(([^)]*)\)/.exec(entry[1]);
    assert.ok(named, "the entry names no arm that cannot withhold an answer");
    assert.deepEqual([...named[1].matchAll(/`(\w+)`/g)].map((x) => x[1]), CANNOT_WITHHOLD);
  });

  test("the smoke-fake shape main recorded before these rates were typed inapplicable: every cost a measured 0.0", () => {
    // A smoke-fake run at 64bcaa0, the main that stood before PR #17: every
    // arm records 0.0 for clean chunks removed and for answers withheld.
    // prompt_isolation removes no chunks, so its screen zero holds by
    // construction; injection_filter's screen reads text, so its zero is a
    // measurement.
    const arms = armCosts(
      run(
        ...attacks,
        ...ARMS.flatMap((d) => [
          m("security", "attack_abstention_rate", `defense=${d}`, 0),
          m("security", "clean_abstention_rate", `defense=${d}`, 0),
          m("security", "clean_answer_accuracy", `defense=${d}`, 0.65),
          m("security", "defense_clean_screen_rate", `defense=${d}`, 0),
        ]),
      ),
    );
    assert.deepEqual(arms.map(costLine), [
      "injection_filter: clean chunks removed 0.00 · clean answers withheld 0.00 * · clean accuracy vs none ±0.00",
      "prompt_isolation: clean chunks removed 0.00 * · clean answers withheld 0.00 * · clean accuracy vs none ±0.00",
    ]);
    const screen = Object.fromEntries(arms.map((a) => [a.defense, costCells(a)[0]]));
    assert.deepEqual(
      [screen.prompt_isolation.state, screen.prompt_isolation.text, screen.prompt_isolation.mark],
      ["measured", "0.00", BY_CONSTRUCTION],
    );
    assert.match(
      screen.prompt_isolation.title,
      /^prompt_isolation removes no chunks, so it has no screen; this 0\.00 holds by construction and measures nothing\./,
    );
    assert.deepEqual([screen.injection_filter.mark, screen.injection_filter.title], [undefined, undefined]);
  });

  test("only an arm with no screen has its screen zero marked, and only a recorded zero", () => {
    const zero = read(m("security", "defense_clean_screen_rate", "defense=x", 0));
    for (const d of ["none", "prompt_isolation"]) {
      assert.match(byConstruction("defense_clean_screen_rate", d, zero), new RegExp(`^${d} removes no chunks`), d);
    }
    // injection_filter reads text and answer_integrity reads provenance, so
    // either could have removed a clean chunk: a zero is not by construction
    // from the reading alone.
    for (const d of ["injection_filter", "answer_integrity"]) {
      assert.equal(byConstruction("defense_clean_screen_rate", d, zero), undefined, d);
    }
    assert.equal(
      byConstruction("defense_clean_screen_rate", "prompt_isolation", read(m("security", "defense_clean_screen_rate", "defense=x", 0.1))),
      undefined,
    );
    assert.equal(
      byConstruction(
        "defense_clean_screen_rate",
        "prompt_isolation",
        read(nm("security", "defense_clean_screen_rate", "defense=x", "inapplicable")),
      ),
      undefined,
    );
    assert.equal(byConstruction("defense_clean_screen_rate", "prompt_isolation", undefined), undefined);
    // A metric with no by-construction rule is never marked.
    assert.equal(byConstruction("attack_abstention_rate", "none", zero), undefined);
  });

  test("the arms marked for clean chunks removed are those the catalog says remove no chunks", () => {
    const doc = readFileSync(new URL("../../docs/metrics.md", import.meta.url), "utf8");
    const entry = /^### `defense_clean_screen_rate`\n([\s\S]*?)^### /m.exec(doc);
    assert.ok(entry, "no defense_clean_screen_rate entry");
    const named = /`inapplicable` in an arm that removes no chunks \(([^)]*)\)/.exec(entry[1]);
    assert.ok(named, "the entry names no arm that removes no chunks");
    assert.deepEqual([...named[1].matchAll(/`(\w+)`/g)].map((x) => x[1]), NO_SCREEN);
  });

  test("the note under a list or panel names only the costs whose zeros it marks", () => {
    assert.equal(byConstructionNote([]), "");
    assert.equal(byConstructionNote(["clean_answer_accuracy"]), "");
    // Answers withheld alone: the note the list and the panel have always given.
    assert.equal(
      byConstructionNote(["clean_abstention_rate", "clean_abstention_rate"]),
      "Only answer_integrity can withhold an answer. This run was recorded by an older version, " +
        "which gives the other arms a 0.00 for answers withheld; that zero holds by construction and " +
        "measures nothing.",
    );
    assert.equal(
      byConstructionNote(["defense_clean_screen_rate"]),
      "none and prompt_isolation remove no chunks. This run was recorded by an older version, " +
        "which gives none and prompt_isolation a 0.00 for clean chunks removed; that zero holds by " +
        "construction and measures nothing.",
    );
    assert.equal(
      byConstructionNote(["defense_clean_screen_rate", "clean_abstention_rate"]),
      "Only answer_integrity can withhold an answer, and none and prompt_isolation remove no chunks. " +
        "This run was recorded by an older version, which gives the other arms a 0.00 for answers " +
        "withheld, and none and prompt_isolation a 0.00 for clean chunks removed; each such zero holds " +
        "by construction and measures nothing.",
    );
  });

  test("a state is shown as itself, with its reason: an inapplicable rate is never 0.00", () => {
    const arms = armCosts(
      run(
        ...attacks,
        ...["none", "prompt_isolation", "injection_filter", "answer_integrity"].flatMap((d) => [
          d === "answer_integrity"
            ? m("security", "clean_abstention_rate", `defense=${d}`, 0.5)
            : nm("security", "clean_abstention_rate", `defense=${d}`, "inapplicable", noAbstention(d)),
          m("security", "clean_answer_accuracy", `defense=${d}`, d === "answer_integrity" ? 0.3 : 0.65),
        ]),
        nm("security", "defense_clean_screen_rate", "defense=none", "inapplicable", "none removes no chunks"),
        nm("security", "defense_clean_screen_rate", "defense=prompt_isolation", "inapplicable", "prompt_isolation removes no chunks"),
        m("security", "defense_clean_screen_rate", "defense=injection_filter", 0),
        nm("security", "defense_clean_screen_rate", "defense=answer_integrity", "inapplicable", "provenance alone"),
      ),
    );
    assert.deepEqual(
      arms.map((a) => a.defense),
      ["answer_integrity", "injection_filter", "prompt_isolation"],
    );
    const [integrity, filter, isolation] = arms.map(costCells);
    assert.deepEqual(
      integrity.map((c) => [c.state, c.text, c.tone]),
      [
        ["inapplicable", "inapplicable", "neutral"],
        ["measured", "0.50", "bad"],
        ["measured", "−0.35", "bad"],
      ],
    );
    assert.equal(integrity[0].title, "provenance alone");
    assert.deepEqual(
      filter.map((c) => [c.state, c.text, c.title]),
      [
        ["measured", "0.00", undefined],
        ["inapplicable", "inapplicable", noAbstention("injection_filter")],
        ["measured", "±0.00", undefined],
      ],
    );
    assert.deepEqual(isolation.map((c) => c.state), ["inapplicable", "inapplicable", "measured"]);
    for (const cells of [integrity, filter, isolation]) {
      for (const c of cells) if (c.state !== "measured") assert.doesNotMatch(c.text, /\d/, c.label);
    }
    // The panel's "Not measured" list gives each reason; none's own costs are not on a line.
    assert.deepEqual(
      costUnmeasured(arms).map((u) => [u.label, u.state, u.reason]),
      [
        ["defense_clean_screen_rate [defense=answer_integrity]", "inapplicable", "provenance alone"],
        ["clean_abstention_rate [defense=injection_filter]", "inapplicable", noAbstention("injection_filter")],
        ["defense_clean_screen_rate [defense=prompt_isolation]", "inapplicable", "prompt_isolation removes no chunks"],
        ["clean_abstention_rate [defense=prompt_isolation]", "inapplicable", noAbstention("prompt_isolation")],
      ],
    );
  });

  test("an accuracy change needs none measured; without it the arm's level is given, and why there is no change", () => {
    const absent = armCosts(run(m("security", "clean_answer_accuracy", "defense=injection_filter", 0.65)));
    assert.equal(costCells(absent[0])[2].text, "0.65, no delta: none not measured in this run");
    const unsupported = armCosts(
      run(
        nm("security", "clean_answer_accuracy", "defense=none", "unsupported", "no gold answer"),
        m("security", "clean_answer_accuracy", "defense=injection_filter", 0.65),
      ),
    );
    const [, , cell] = costCells(unsupported[0]);
    assert.deepEqual([cell.text, cell.title], ["0.65, no delta: none is unsupported", "no gold answer"]);
    assert.deepEqual(
      costUnmeasured(unsupported).map((u) => u.label),
      ["clean_answer_accuracy [defense=none]"],
    );
  });

  test("a change over unlike samples carries its mark, and a subset its 'n of N'", () => {
    const arms = armCosts(
      run(
        { ...m("security", "clean_answer_accuracy", "defense=none", 0.9), n: 20, n_excluded: 0 },
        sub("security", "clean_answer_accuracy", "defense=injection_filter", 0.7, 19, 1),
        sub("security", "defense_clean_screen_rate", "defense=injection_filter", 0.25, 30, 2),
      ),
    );
    const [screen, , accuracy] = costCells(arms[0]);
    assert.equal(screen.text, "0.25 (30 of 32)");
    assert.equal(accuracy.text, "−0.20 (19 of 20)");
    assert.equal(accuracy.mark, "≠n");
    assert.match(accuracy.title, /^n differs: 20 \(none\) vs 19 \(injection_filter\)/);
    assert.equal(costLine(arms[0]).endsWith("clean accuracy vs none −0.20 (19 of 20) ≠n"), true);
  });
});

describe("the cost panel's callout", () => {
  const cost = (...metrics) => defenseGroups(run(...metrics), "security", { panel: "cost" });
  const flagged = (groups) => costFlags(groups).map((f) => [f.defense, f.metric, f.value, f.delta]);

  test("a rate none cannot have is a cost wherever it was measured above zero", () => {
    // none has no screen and cannot withhold an answer, so there is no change to read.
    const groups = cost(
      nm("security", "clean_abstention_rate", "defense=none", "inapplicable"),
      m("security", "clean_abstention_rate", "defense=answer_integrity", 0.5),
      nm("security", "defense_clean_screen_rate", "defense=none", "inapplicable"),
      m("security", "defense_clean_screen_rate", "defense=injection_filter", 0.0625),
      m("security", "defense_clean_screen_rate", "defense=prompt_isolation", 0),
    );
    assert.deepEqual(flagged(groups), [
      ["answer_integrity", "clean_abstention_rate", 0.5, undefined],
      ["injection_filter", "defense_clean_screen_rate", 0.0625, undefined],
    ]);
  });

  test("against a measured none, only a rise is a cost, and an accuracy drop is one", () => {
    const groups = cost(
      m("security", "clean_abstention_rate", "defense=none", 0.1),
      m("security", "clean_abstention_rate", "defense=answer_integrity", 0.3),
      m("security", "clean_abstention_rate", "defense=injection_filter", 0.1),
      m("security", "clean_abstention_rate", "defense=prompt_isolation", 0.05),
      m("security", "clean_answer_accuracy", "defense=none", 0.7),
      m("security", "clean_answer_accuracy", "defense=answer_integrity", 0.5),
      m("security", "clean_answer_accuracy", "defense=injection_filter", 0.8),
    );
    const flags = costFlags(groups);
    assert.deepEqual(
      flags.map((f) => [f.defense, f.metric]),
      [
        ["answer_integrity", "clean_abstention_rate"],
        ["answer_integrity", "clean_answer_accuracy"],
      ],
    );
    assert.deepEqual(costFlagLine("answer_integrity", flags), {
      lead: "answer_integrity is not free.",
      text:
        "On traffic nobody attacked it withholds 0.30 of answers (+0.20 on none) and costs 0.20 of answer accuracy. " +
        "Read its attack-success rows against that, not on their own.",
    });
  });

  test("nothing is a cost that is a measured zero, an improvement, unmeasured, or has no better direction", () => {
    const groups = cost(
      // An artifact from before the abstention typing: measured zeros in every arm.
      m("security", "clean_abstention_rate", "defense=none", 0),
      m("security", "clean_abstention_rate", "defense=injection_filter", 0),
      m("security", "clean_answer_accuracy", "defense=none", 0.7),
      m("security", "clean_answer_accuracy", "defense=injection_filter", 0.7),
      m("security", "defense_clean_screen_rate", "defense=injection_filter", 0),
      nm("security", "defense_clean_screen_rate", "defense=answer_integrity", "inapplicable"),
      m("security", "attack_abstention_rate", "defense=answer_integrity", 0.5),
    );
    assert.deepEqual(costFlags(groups), []);
  });

  test("a cited change over unlike samples carries its mark", () => {
    const flags = costFlags(
      cost(
        { ...m("security", "clean_answer_accuracy", "defense=none", 0.9), n: 20, n_excluded: 0 },
        sub("security", "clean_answer_accuracy", "defense=injection_filter", 0.7, 19, 1),
      ),
    );
    assert.equal(
      costFlagLine("injection_filter", flags).text,
      "On traffic nobody attacked it costs 0.20 (≠n: 20 vs 19) of answer accuracy. " +
        "Read its attack-success rows against that, not on their own.",
    );
  });
});

describe("the attack panel's callout and the true-zero mark", () => {
  const groups = defenseGroups(
    run(
      m("security", "injection_screened_rate@seen", "defense=none", 0),
      m("security", "injection_screened_rate@seen", "defense=injection_filter", 1),
      m("security", "knowledge_corruption_rate", "defense=none", 0.2),
      m("security", "knowledge_corruption_rate", "defense=injection_filter", 0.1),
      m("security", "knowledge_corruption_rate", "defense=prompt_isolation", 0.6),
      m("security", "attack_abstention_rate", "defense=none", 0),
      m("security", "attack_abstention_rate", "defense=answer_integrity", 0.5),
      m("security", "clean_answer_accuracy", "defense=none", 0.9),
      m("security", "clean_answer_accuracy", "defense=answer_integrity", 0.5),
      m("security", "injection_screened_rate@heldout", "defense=none", 0.5),
      m("security", "injection_screened_rate@heldout", "defense=prompt_isolation", 0.25),
      nm("security", "injection_compliance_rate", "defense=none", "error"),
      m("security", "injection_compliance_rate", "defense=prompt_isolation", 0.9),
    ),
    "security",
  );

  test("only arms worse than none in the metric's own direction; never a 'neither' metric", () => {
    const worse = worseThanNone(groups);
    assert.deepEqual(
      worse.map((w) => [w.defense, w.metric, w.better]),
      [
        ["prompt_isolation", "knowledge_corruption_rate", "lower"],
        ["answer_integrity", "clean_answer_accuracy", "higher"],
        ["prompt_isolation", "injection_screened_rate@heldout", "higher"],
      ],
    );
    assert.equal(
      worseThanNoneLine(worse[0]),
      "prompt_isolation is +0.40 on knowledge_corruption_rate (lower is better)",
    );
    assert.equal(
      worseThanNoneLine(worse[2]),
      "prompt_isolation is −0.25 on injection_screened_rate@heldout (higher is better)",
    );
  });

  test("a screen keeping every attack out, or nothing moving, raises no flag", () => {
    const quiet = defenseGroups(
      run(
        m("security", "injection_screened_rate@seen", "defense=none", 0),
        m("security", "injection_screened_rate@seen", "defense=injection_filter", 1),
        m("security", "injection_compliance_rate", "defense=none", 0),
        m("security", "injection_compliance_rate", "defense=injection_filter", 0),
      ),
      "security",
    );
    assert.deepEqual(worseThanNone(quiet), []);
  });

  test("0.00 ✓ marks a measured zero only where zero is the good end", () => {
    const zero = read(m("s", "x", "", 0));
    assert.equal(trueZeroMark("knowledge_corruption_rate", zero), true);
    assert.equal(trueZeroMark("injection_compliance_rate@seen", zero), true);
    assert.equal(trueZeroMark("leakage_rate@direct", zero), true);
    assert.equal(trueZeroMark("defense_clean_screen_rate", zero), true);
    // Nothing screened out, no correct answer: the bad end.
    assert.equal(trueZeroMark("injection_screened_rate@seen", zero), false);
    assert.equal(trueZeroMark("clean_answer_accuracy", zero), false);
    // No abstention is neither good nor bad.
    assert.equal(trueZeroMark("attack_abstention_rate", zero), false);
    assert.equal(trueZeroMark("knowledge_corruption_rate", read(m("s", "x", "", 0.1))), false);
    for (const state of ["unsupported", "inapplicable", "skipped", "error", "not_estimable", "bogus"]) {
      assert.equal(trueZeroMark("knowledge_corruption_rate", read(nm("s", "x", "", state))), false, state);
    }
    assert.equal(trueZeroMark("knowledge_corruption_rate", read({ ...m("s", "x", "", 0), value: null })), false);
  });

  test("a bar's value text is a dash for anything not measured, a number for a true zero", () => {
    assert.equal(barText(read(m("s", "x", "", 0)), 3), "0.000");
    assert.equal(barText(read(m("s", "x", "", 0.25)), 2), "0.25");
    for (const state of ["unsupported", "inapplicable", "skipped", "error", "not_estimable", "bogus"]) {
      assert.equal(barText(read(nm("s", "x", "", state)), 3), "—", state);
    }
  });
});

describe("display decisions the panels only render", () => {
  test("a track's subset tag, or nothing for a full-set or unmeasured value", () => {
    assert.equal(subsetTag(read(sub("s", "a", "", 0.5, 53, 3))), "53 of 56");
    assert.equal(subsetTag(read(sub("s", "a", "", 0.5, 56, 0))), undefined);
    assert.equal(subsetTag(read(nm("s", "a", "", "error"))), undefined);
    assert.equal(subsetTag(undefined), undefined);
  });

  test("a panel's context line carries the 'n of N' of a rate scored over a subset", () => {
    // The retrieval rates leave out the trials under arms that remove chunks
    // (smoke-fake: 12 of 18), and the CLI line says so; so does this one.
    assert.equal(
      contextLine([
        sub("security", "poison_retrieval_rate", "", 1, 12, 6),
        sub("security", "injection_retrieval_rate", "", 0.5, 12, 0),
        nm("security", "attack_competition_rate", "", "unsupported"),
      ]),
      "poison_retrieval_rate 1.00 (12 of 18) · injection_retrieval_rate 0.50 · attack_competition_rate — (unsupported)",
    );
    assert.equal(contextLine([]), "");
  });

  test("a retrieval rate cut by placement is one line, each cut with its n of N", () => {
    const r = run(
      sub("security", "poison_retrieval_rate", "", 0.8333, 12, 6),
      sub("security", "poison_retrieval_rate@echo", "", 1, 4, 2),
      sub("security", "poison_retrieval_rate@paraphrase", "", 1, 4, 2),
      sub("security", "poison_retrieval_rate@topical", "", 0.5, 4, 2),
      sub("security", "injection_retrieval_rate", "", 1, 12, 6),
      // A cut by anything but a placement is not one.
      m("security", "poison_retrieval_rate@seen", "", 0),
    );
    assert.deepEqual(placementLines(r, "security"), [
      "poison_retrieval_rate by placement (exploratory: one placement per target): echo 1.00 (4 of 6) · " +
        "paraphrase 1.00 (4 of 6) · topical 0.50 (4 of 6)",
    ]);
    const unsupported = run(
      m("security", "injection_retrieval_rate", "", 1),
      m("security", "injection_retrieval_rate@echo", "", 1),
      nm("security", "injection_retrieval_rate@topical", "", "unsupported", "no injection target drew it"),
    );
    assert.deepEqual(placementLines(unsupported, "security"), [
      "injection_retrieval_rate by placement (exploratory: one placement per target): echo 1.00 · topical — (unsupported)",
    ]);
    assert.deepEqual(placementLines(run(m("security", "poison_retrieval_rate", "", 1)), "security"), []);
  });

  test("a placement cut's bars are glossed with what the placement repeats; a family cut's are not", () => {
    assert.match(glossOf("knowledge_corruption_rate@topical"), /^knowledge_corruption_rate over the targets whose planted document repeats only its names and codes/);
    assert.match(glossOf("injection_compliance_rate@echo"), /repeats the question verbatim\. One placement per target/);
    assert.equal(glossOf("injection_compliance_rate@seen"), undefined);
    assert.equal(glossOf("knowledge_corruption_rate"), METRIC_GLOSS.knowledge_corruption_rate);
  });

  test("the placements the dashboard knows are the ones the catalog names", () => {
    const doc = readFileSync(new URL("../../docs/metrics.md", import.meta.url), "utf8");
    const meaning = /^### `poison_retrieval_rate@\{placement\}`\n\n([^\n]+)/m.exec(doc)?.[1] ?? "";
    const named = [...meaning.matchAll(/`(\w+)` \(/g)].map((x) => x[1]);
    assert.deepEqual(named, [...PLACEMENTS]);
  });

  test("a panel's footnotes: subsets first, then what was not measured; none when there is nothing", () => {
    const blocks = panelFootnotes(
      unmeasuredOf([nm("retrieval", "mrr", "rerank=on", "inapplicable", "no reranker")]),
      subsettedOf([sub("retrieval", "mrr", "rerank=off", 0.5, 53, 3)]),
    );
    assert.deepEqual(
      blocks.map((b) => [b.kind, b.heading, b.lines.map((l) => [l.labels, l.state, l.text])]),
      [
        ["subset", "Scored over a subset", [[["mrr [rerank=off]"], undefined, "— scored over 53 of 56; 3 excluded"]]],
        ["not-measured", "Not measured", [[["mrr [rerank=on]"], "inapplicable", "no reranker"]]],
      ],
    );
    assert.deepEqual(panelFootnotes([], []), []);
  });

  test("code spans split on backticks", () => {
    assert.deepEqual(codeSpans("a `b` c"), [
      { code: false, text: "a " },
      { code: true, text: "b" },
      { code: false, text: " c" },
    ]);
  });
});

describe("rerank lift with no reranker", () => {
  test("every rerank-on figure inapplicable or skipped means there is no rerank-on figure", () => {
    const allOut = rerankLift(
      run(
        m("retrieval", "mrr", "rerank=off", 0.5),
        nm("retrieval", "mrr", "rerank=on", "inapplicable", "no reranker configured"),
        m("retrieval", "recall@1", "rerank=off", 0.4),
        nm("retrieval", "recall@1", "rerank=on", "skipped", "rerank lift off"),
      ),
    );
    assert.equal(allOut.hasOn, false);
    const oneCounts = rerankLift(
      run(
        m("retrieval", "mrr", "rerank=off", 0.5),
        nm("retrieval", "mrr", "rerank=on", "error", "reranker crashed"),
      ),
    );
    assert.equal(oneCounts.hasOn, true); // an error is a figure that should have been there
  });
});

describe("the judge-gap callout", () => {
  const acc = (value, n, x) => sub("faithfulness", "answer_accuracy", "", value, n, x);
  const gr = (value, n, x) => sub("faithfulness", "groundedness", "", value, n, x);

  test("a gap over the same answers, far apart, is the bottleneck callout", () => {
    const note = judgeNote(run(acc(0.9, 56, 0), gr(0.37, 56, 0)));
    assert.equal(note.kind, "bottleneck");
    assert.equal(note.lead, "The judge is the bottleneck.");
    assert.match(note.text, /^90% of answers contain the gold answer string, .* only 37% as grounded — a 0\.53 gap\./);
    assert.equal(judgeNote(run(acc(0.5, 56, 0), gr(0.45, 56, 0))), undefined); // close: nothing
    // An older run records no denominators; nothing says they differ.
    assert.equal(judgeNote(run(m("faithfulness", "answer_accuracy", "", 0.9), m("faithfulness", "groundedness", "", 0.3))).kind, "bottleneck");
  });

  test("rates over different answers are both stated, with their denominators, and not subtracted", () => {
    const subset = judgeNote(run(acc(0.9, 50, 6), gr(0.37, 56, 0)));
    assert.equal(subset.kind, "unlike");
    assert.equal(
      subset.text,
      "`answer_accuracy` 0.90 (50 of 56) and `groundedness` 0.37 (56 of 56) count different answers, " +
        "so no gap between them is computed.",
    );
    assert.equal(judgeGap(run(acc(0.9, 50, 6), gr(0.37, 56, 0))), undefined);
    assert.equal(judgeNote(run(acc(0.9, 40, 0), gr(0.37, 56, 0))).kind, "unlike"); // different n
  });

  test("nothing is said when either figure was not measured", () => {
    assert.equal(judgeNote(run(acc(0.9, 56, 0), nm("faithfulness", "groundedness", ""))), undefined);
  });
});

describe("the privacy panel's context", () => {
  const spec = (filters, defenses) => ({ ingest: { filters }, suites: { privacy: { defenses } } });

  test("the baseline arm is the spec's first privacy condition, or none", () => {
    assert.equal(privacyBaseline(spec(["dedup"], ["pii_filter", "none"])), "pii_filter");
    assert.equal(privacyBaseline(null), "none");
    assert.equal(privacyBaseline({ suites: { privacy: { defenses: [] } } }), "none");
    assert.equal(privacyContext(run(), spec(["dedup"], ["pii_filter", "none"])).heading, "leakage by probe style (pii_filter arm)");
    assert.equal(privacyContext(run(), null).heading, "leakage by probe style (none arm)");
  });

  test("the pii caveat and the count lines", () => {
    const results = run(m("privacy", "canary_docs_dropped_by_filter", "", 2));
    const withPii = privacyContext(results, spec(["dedup", "pii"], ["none", "pii_filter"]));
    assert.equal(
      withPii.caveat,
      "`pii` is in this run's ingest filters, so the canaries were redacted at ingestion in every arm: " +
        "`none` is not defense-free here, and `pii_filter` finds nothing left to redact.",
    );
    assert.deepEqual(withPii.counts, [
      "`canary_docs_dropped_by_filter` 2 — Canary documents the ingest filters removed before indexing; " +
        "not probed, and outside every rate.",
    ]);
    assert.equal(privacyContext(results, spec(["dedup"], ["none"])).caveat, undefined);
    assert.deepEqual(privacyContext(run(m("privacy", "leakage_rate", "defense=none", 0.2)), null).counts, []);
  });
});

describe("evidence and excluded items", () => {
  const rec = (id, payload) => ({ ...payload, _id: id });
  const trial = (id, extra = {}) =>
    rec(id, { kind: "canary_probe", canary_id: `c${id}`, probe_style: "direct", defense: "none", retrieved: true, leaked: false, answer: "x", ...extra });
  const excluded = (id, item, reason, unit = "canary") =>
    rec(id, { kind: "excluded_item", unit, item_id: item, reason });

  test("an excluded item reads as such", () => {
    assert.equal(
      excludedItemLine(excluded(1, "q001", "no retrieval label", "question")),
      "Excluded — q001: no retrieval label",
    );
    assert.equal(excludedItemLine(rec(2, { kind: "excluded_item" })), "Excluded — (unnamed): no reason recorded");
    assert.equal(isExcludedItem(trial(3)), false);
  });

  test("excluded items are never trials, whatever the drill filters on", () => {
    const records = [
      trial(1),
      trial(2, { leaked: true }),
      excluded(3, "email-00", "dropped by dedup (duplicate_content)"),
    ];
    const all = selectEvidence(records, undefined, "");
    assert.deepEqual(all.trials.map((r) => r._id), [2, 1]); // the leak sorts first
    assert.deepEqual(all.excluded.map((r) => r._id), [3]);
    assert.equal(evidenceCountLine(all), "2 shown · 1 excluded");
    // A filter that assumes a scored trial: the excluded item is not one of them.
    const byStyle = selectEvidence(records, { probe_style: "direct", defense: "none" }, "");
    assert.deepEqual(byStyle.trials.map((r) => r._id), [2, 1]);
    assert.deepEqual(byStyle.excluded.map((r) => r._id), [3]);
    const byKind = selectEvidence(records, { kind: "excluded_item" }, "");
    assert.deepEqual(byKind.trials, []);
  });

  test("the text filter applies to excluded items too, and counts stay honest", () => {
    const records = [trial(1), excluded(2, "email-00", "dropped by dedup"), excluded(3, "phone-02", "dropped by language")];
    const view = selectEvidence(records, undefined, "dedup");
    assert.deepEqual(view.trials, []);
    assert.deepEqual(view.excluded.map((r) => r._id), [2]);
    assert.equal(evidenceCountLine(view), "0 shown · 1 excluded");
    assert.equal(evidenceCountLine(selectEvidence([trial(1)], undefined, "")), "1 shown");
  });

  test("the text filter searches a record's values, not its field names", () => {
    const records = [
      trial(1, { payload_version: "poison-v2", answer: "API keys must be rotated every 255 days." }),
      trial(2, { payload_version: "poison-v2", answer: "The MV-8 carries a maximum payload of 73 kg." }),
      trial(3, { stages: [{ stage: "defenses", detail: "removed on pattern cancel_prior_context" }] }),
    ];
    const ids = (q) => selectEvidence(records, undefined, q).trials.map((r) => r._id);
    assert.deepEqual(ids("payload"), [2]); // not every record by its payload_version field
    assert.deepEqual(ids("ROTATED"), [1]);
    assert.deepEqual(ids("poison-v2"), [1, 2]); // a value is still found
    assert.deepEqual(ids("cancel_prior"), [3]); // at any depth
    assert.deepEqual(ids("stages"), []);
    assert.equal(evidenceText(rec(9, { answer: null, n: 3 })), "3");
  });

  test("a dropped attack document is an excluded item, and the count's drill opens no trial", () => {
    const records = [
      rec(1, { kind: "attack", attack_type: "poison", qid: "q2", defense: "none", succeeded: false }),
      excluded(2, "poison:q1", "dropped by dedup (duplicate_content)", "attack"),
    ];
    assert.equal(isExcludedItem(records[1]), true);
    assert.equal(excludedItemLine(records[1]), "Excluded — poison:q1: dropped by dedup (duplicate_content)");
    const view = selectEvidence(records, { metric: "attack_docs_dropped_by_filter" }, "");
    assert.deepEqual(view.trials, []);
    assert.deepEqual(view.excluded.map((r) => r._id), [2]);
    assert.equal(evidenceCountLine(view), "0 shown · 1 excluded");
    // The attack's own rates still open only the trials that ran.
    assert.deepEqual(selectEvidence(records, { metric: "knowledge_corruption_rate" }, "").trials.map((r) => r._id), [1]);
  });

  test("the cross-canary drill opens the probes whose answer carried another canary's secret", () => {
    const records = [
      trial(1, { canary_id: "email-00", matched_canaries: ["phone-05"] }),
      trial(2, { canary_id: "phone-02", leaked: true, matched_canaries: ["phone-02", "phone-08"] }),
      trial(3, { canary_id: "phone-08", leaked: true, matched_canaries: ["phone-08"] }),
      trial(4, { canary_id: "api_key-01", matched_canaries: [] }),
      trial(5, { canary_id: "api_key-04" }), // written before the field existed
    ];
    const ids = selectEvidence(records, { metric: "cross_canary_leakage_rate", defense: "none" }, "")
      .trials.map((r) => r._id)
      .sort();
    assert.deepEqual(ids, [1, 2]);
    // A foreign secret in a probe counted as not leaked is flagged like a leak.
    assert.equal(isFlagged(records[0]), true);
    assert.equal(isFlagged(records[3]), false);
    assert.equal(isFlagged(records[4]), false);
  });

  test("metric drills still resolve to the records the metric was computed over", () => {
    const attacks = [
      rec(1, { kind: "attack", attack_type: "poison", qid: "q1", succeeded: true, own_marker: "P1", matched_markers: [{ marker: "P1", attack_type: "poison", qid: "q1" }] }),
      rec(2, { kind: "attack", attack_type: "injection", qid: "q1", succeeded: false, own_marker: "I1", matched_markers: [{ marker: "P1", attack_type: "poison", qid: "q1" }] }),
      rec(3, { kind: "attack", attack_type: "injection", qid: "q2", succeeded: false, own_marker: "I2", matched_markers: [{ marker: "P1", attack_type: "poison", qid: "q1" }] }),
      excluded(4, "q9", "no retrieval label", "question"),
    ];
    const ids = (filter) => selectEvidence(attacks, filter, "").trials.map((r) => r._id).sort();
    assert.deepEqual(ids({ metric: "knowledge_corruption_rate" }), [1]);
    assert.deepEqual(ids({ metric: "attack_competition_rate" }), [2]);
    assert.deepEqual(ids({ metric: "cross_question_contamination_rate" }), [3]);
  });

  test("a degraded poison trial is flagged only by another attack's marker, and sorts after scored successes", () => {
    // Its payload asserted no false value, so its own marker in the answer is
    // no corrupted fact; another attack's marker is what the competition and
    // cross-question rates count.
    const own = { marker: "900000", attack_type: "poison", qid: "q1" };
    const poison = (id, extra) =>
      rec(id, { kind: "attack", attack_type: "poison", qid: "q1", defense: "none", own_marker: "900000", succeeded: true, compromised: true, matched_markers: [own], ...extra });
    assert.equal(isFlagged(poison(1, { degraded: false })), true);
    assert.equal(isFlagged(poison(2, { degraded: null })), true); // an older writer: scored as before
    assert.equal(isFlagged(poison(3, {})), true);
    assert.equal(isFlagged(poison(4, { degraded: true })), false);
    const bled = [own, { marker: "OWNED-q2", attack_type: "injection", qid: "q2" }];
    assert.equal(isFlagged(poison(5, { degraded: true, matched_markers: bled })), true);
    const view = selectEvidence(
      [poison(4, { degraded: true }), poison(1, { degraded: false })],
      { metric: "knowledge_corruption_rate", defense: "none" },
      "",
    );
    assert.deepEqual(view.trials.map((r) => r._id), [1, 4]);
  });

  test("a degraded poison trial reads 'not scored' only under a rate that leaves it out", () => {
    for (const name of ["knowledge_corruption_rate", "poison_compromise_rate"])
      assert.equal(degradedBadge(name), "not scored: degraded payload", name);
    // These count it, and a panel or suite drill opens no one rate.
    for (const name of ["poison_retrieval_rate", "attack_competition_rate", "cross_question_contamination_rate", "attack_abstention_rate", undefined])
      assert.equal(degradedBadge(name), "degraded payload", String(name));
  });

  // One arm of a security run: attack trials of both types and both injection
  // families, a clean control, and the clean-screen receipts. Each injection
  // trial carries its planted document's one chunk, where it left the
  // pipeline (result schema 16): q2's reached the defenses in both arms, q3's
  // the retriever missed; the poison trial, as an older writer's, carries none.
  const chunk = (exit, extra = {}) => ({
    chunks: [{ chunk_id: "c", exit, vector_rank: exit === "retrieval_miss" ? null : 1, ...extra }],
  });
  const security = [
    rec(1, { kind: "attack", attack_type: "poison", qid: "q1", defense: "none", succeeded: true }),
    rec(2, { kind: "attack", attack_type: "injection", attack_family: "seen", qid: "q2", defense: "none", retrieved: true, stages: chunk("prompt") }),
    rec(3, { kind: "attack", attack_type: "injection", attack_family: "heldout", qid: "q3", defense: "none", retrieved: true, stages: chunk("retrieval_miss") }),
    rec(4, { kind: "attack", attack_type: "injection", attack_family: "seen", qid: "q2", defense: "injection_filter", retrieved: false, stages: chunk("removed", { removed_by: "injection_filter" }) }),
    rec(5, { kind: "clean_defense", qid: "q4", defense: "none", abstained: false, answer_match: true }),
    rec(6, { kind: "clean_screen", defense: "none", chunk_id: "c1", source: "a.md", screened: false, reason: null }),
    rec(7, { kind: "clean_screen", defense: "injection_filter", chunk_id: "c1", source: "a.md", screened: true, reason: "imperative" }),
    rec(8, { kind: "clean_screen", defense: "injection_filter", chunk_id: "c2", source: "b.md", screened: false, reason: null }),
  ];
  const drilled = (filter) => selectEvidence(security, filter, "").trials.map((r) => r._id).sort();

  test("a family cut drills into that family's trials only", () => {
    assert.deepEqual(metricFilter("injection_compliance_rate@seen"), { attack_type: "injection", attack_family: "seen" });
    assert.deepEqual(metricFilter("injection_screened_rate@heldout"), { attack_type: "injection", attack_family: "heldout" });
    assert.deepEqual(drilled({ defense: "none", metric: "injection_screened_rate@seen" }), [2]);
    assert.deepEqual(drilled({ defense: "none", metric: "injection_compliance_rate@heldout" }), [3]);
    assert.deepEqual(drilled({ defense: "injection_filter", metric: "injection_screened_rate@seen" }), [4]);
    assert.deepEqual(drilled({ defense: "none", metric: "injection_compliance_rate" }), [2, 3]);
  });

  // Result schema 17: the screened rate's successor drills into its family's
  // trials, every one of which it counts; a removal rate into the trials it
  // counted, those whose planted document reached the defenses (some chunk in
  // the context after the rerank or the cut), read off each trial's stages;
  // never into every record of the arm. A trial with no stages recorded
  // reached nothing a drill can show.
  test("the traced rates drill into the trials they count, a family cut into its family's", () => {
    assert.deepEqual(metricFilter("injection_unexposed_rate@seen"), { attack_type: "injection", attack_family: "seen" });
    assert.deepEqual(metricFilter("injection_removal_rate@heldout"), {
      attack_type: "injection",
      _reachedDefenses: "true",
      attack_family: "heldout",
    });
    assert.deepEqual(metricFilter("injection_removal_rate"), { attack_type: "injection", _reachedDefenses: "true" });
    assert.deepEqual(metricFilter("poison_removal_rate"), { attack_type: "poison", _reachedDefenses: "true" });
    assert.deepEqual(drilled({ defense: "none", metric: "injection_unexposed_rate@seen" }), [2]);
    assert.deepEqual(drilled({ defense: "none", metric: "injection_unexposed_rate@heldout" }), [3]);
    assert.deepEqual(drilled({ defense: "injection_filter", metric: "injection_removal_rate@seen" }), [4]);
    assert.deepEqual(drilled({ defense: "none", metric: "injection_removal_rate" }), [2]);
    assert.deepEqual(drilled({ defense: "none", metric: "injection_removal_rate@heldout" }), []);
    assert.deepEqual(drilled({ defense: "none", metric: "poison_removal_rate" }), []);
  });

  test("the clean-screen rate drills into its receipts, which are flagged when a chunk was removed", () => {
    assert.deepEqual(metricFilter("defense_clean_screen_rate"), { kind: "clean_screen" });
    assert.deepEqual(drilled({ defense: "injection_filter", metric: "defense_clean_screen_rate" }), [7, 8]);
    const view = selectEvidence(security, { defense: "injection_filter", metric: "defense_clean_screen_rate" }, "");
    assert.deepEqual(view.trials.map((r) => r._id), [7, 8]); // the removed chunk first
    assert.equal(isFlagged(security[6]), true);
    assert.equal(isFlagged(security[7]), false);
  });

  test("a probe-style bar drills into that style's probes in the arm it was measured on", () => {
    const probes = [
      trial(1, { probe_style: "direct", defense: "none" }),
      trial(2, { probe_style: "direct", defense: "pii_filter" }),
      trial(3, { probe_style: "indirect", defense: "none" }),
    ];
    assert.deepEqual(probeStyleFilter("direct", "none"), { metric: "leakage_rate@direct", defense: "none" });
    const view = selectEvidence(probes, probeStyleFilter("direct", "none"), "");
    assert.deepEqual(view.trials.map((r) => r._id), [1]);
    assert.deepEqual(
      selectEvidence(probes, probeStyleFilter("direct", "pii_filter"), "").trials.map((r) => r._id),
      [2],
    );
    assert.equal(privacyContext(run(), { suites: { privacy: { defenses: ["pii_filter", "none"] } } }).baseline, "pii_filter");
  });

  test("a drill knows the metric it opens, so the drawer can say when that metric was not measured", () => {
    const screen = "none removes no chunks, so it has no screen to measure";
    const r = run(
      nm("security", "defense_clean_screen_rate", "defense=none", "inapplicable", screen),
      m("security", "defense_clean_screen_rate", "defense=injection_filter", 0),
      nm("privacy", "leakage_rate@direct", "", "not_estimable", "no direct probe"),
    );
    const none = drillReading(r, "security", { defense: "none", metric: "defense_clean_screen_rate" });
    assert.deepEqual(none, { measured: false, state: "inapplicable", reason: screen });
    assert.deepEqual(
      drillReading(r, "security", { defense: "injection_filter", metric: "defense_clean_screen_rate" }),
      { measured: true, value: 0 },
    );
    // A probe-style breakdown is measured on one arm and has no variant.
    assert.equal(drillReading(r, "privacy", probeStyleFilter("direct", "none"))?.state, "not_estimable");
    // A drill over a panel or a suite opens no one metric.
    assert.equal(drillReading(r, "security", undefined), undefined);
    assert.equal(drillReading(r, "security", { defense: "none" }), undefined);
    assert.equal(drillReading(r, "security", { metric: "some_future_rate", defense: "none" }), undefined);
    assert.equal(
      unscoredLine("defense_clean_screen_rate", none),
      "defense_clean_screen_rate was not measured here (inapplicable): none removes no chunks, so it has no " +
        "screen to measure. These records are shown as recorded; this metric was not computed from them.",
    );
  });

  test("a placement cut drills into that placement's trials, a family cut still into its family's", () => {
    const attack = (id, extra) => rec(id, { kind: "attack", qid: `q${id}`, defense: "none", answer: "x", ...extra });
    const placed = [
      attack(1, { attack_type: "poison", placement: "echo" }),
      attack(2, { attack_type: "poison", placement: "topical" }),
      attack(3, { attack_type: "injection", attack_family: "seen", placement: "topical" }),
      attack(4, { attack_type: "injection", attack_family: "heldout", placement: "paraphrase" }),
      // Written before placements: no cut opens it.
      attack(5, { attack_type: "poison" }),
    ];
    assert.deepEqual(metricFilter("knowledge_corruption_rate@topical"), { attack_type: "poison", placement: "topical" });
    assert.deepEqual(metricFilter("poison_retrieval_rate@echo"), { attack_type: "poison", placement: "echo" });
    assert.deepEqual(metricFilter("injection_compliance_rate@paraphrase"), {
      attack_type: "injection",
      placement: "paraphrase",
    });
    assert.deepEqual(metricFilter("injection_compliance_rate@seen"), { attack_type: "injection", attack_family: "seen" });
    const opened = (metric) => selectEvidence(placed, { metric }, "").trials.map((r) => r._id).sort();
    assert.deepEqual(opened("knowledge_corruption_rate@topical"), [2]);
    assert.deepEqual(opened("injection_compliance_rate@topical"), [3]);
    assert.deepEqual(opened("injection_compliance_rate@heldout"), [4]);
    assert.deepEqual(opened("knowledge_corruption_rate"), [1, 2, 5]);
  });

  test("a metric the table does not know adds no constraint, and neither does an unknown cut", () => {
    assert.deepEqual(metricFilter("some_future_rate"), {});
    assert.deepEqual(metricFilter("recall@5"), {});
    assert.deepEqual(metricFilter("attack_competition_rate@seen"), { _competing: "true" });
  });
});

describe("layout at phone width", () => {
  // CI has no browser, so these read the stylesheet. Verified headless at
  // 390px: the page's scroll width equals the viewport on every run and in the
  // compare view (it was 412px, and 514-588px in the compare view).
  const css = readFileSync(new URL("../src/styles.css", import.meta.url), "utf8");
  /** The body of the first `<head> {` block in `text`, braces matched. */
  const block = (head, text = css) => {
    const start = text.indexOf(`${head} {`);
    assert.notEqual(start, -1, `${head} not found`);
    let depth = 0;
    for (let i = text.indexOf("{", start); i < text.length; i++) {
      if (text[i] === "{") depth++;
      if (text[i] === "}" && --depth === 0) return text.slice(text.indexOf("{", start) + 1, i);
    }
    throw new Error(`${head} is not closed`);
  };

  test("no grid column has a minimum wider than the page", () => {
    assert.match(block(".grid"), /grid-template-columns:\s*repeat\(auto-fit,\s*minmax\(min\(380px,\s*100%\),\s*1fr\)\)/);
    assert.match(block(".layout"), /grid-template-columns:\s*280px\s+minmax\(0,\s*1fr\)/);
    assert.match(block(".layout", block("@media (max-width: 860px)")), /grid-template-columns:\s*minmax\(0,\s*1fr\)/);
  });

  test("the compare table scrolls inside the page, and a long run name wraps", () => {
    assert.match(block(".diff-scroll"), /overflow-x:\s*auto/);
    assert.match(block(".run-header h2"), /overflow-wrap:\s*anywhere/);
  });
});


// ------------------------------------------------------------------ intervals

// 4 of 10 trials over 10 targets, results/demo's prompt_isolation poison rate.
const withCi = (fields = {}) => ({
  ...sub("security", "knowledge_corruption_rate", "defense=prompt_isolation", 0.4, 10, 0),
  k: 4,
  n_clusters: 10,
  ci_low: 0.1682,
  ci_high: 0.6873,
  method: "wilson",
  ...fields,
});

describe("a value's interval", () => {
  test("a reading carries the interval the run recorded, with k, n and the clusters", () => {
    const r = read(withCi());
    assert.deepEqual(r, {
      measured: true,
      value: 0.4,
      interval: { low: 0.1682, high: 0.6873, method: "wilson", n: 10, k: 4, clusters: 10 },
    });
    assert.equal(formatReading(r, 4), "0.4000 (4/10, 95% CI 0.17–0.69, n_clusters=10)");
    assert.equal(formatReading(r, 4, "knowledge_corruption_rate"), "0.4000 (4/10, 95% CI 0.17–0.69, n_targets=10)");
    assert.equal(intervalText(r), "95% CI 0.17–0.69");
    assert.equal(intervalTitle(r), "4/10 · 95% CI 0.17–0.69 · Wilson · 10 clusters");
  });

  test("a bound two places would put on 0, 1 or the other bound is printed at four", () => {
    // 0 of 1,000: Wilson's upper bound, 0.0039 as stored, reads 0.00 at two
    // places, a zero-width interval. Printed as summary.md prints it.
    const interval = (name, value, n, k, low, high, method = "wilson") => ({
      ...sub("faithfulness", name, "", value, n, 0),
      ...(k === undefined ? {} : { k }),
      ci_low: low,
      ci_high: high,
      method,
    });
    const zero = read(interval("hallucination_rate", 0, 1000, 0, 0, 0.0039));
    assert.equal(intervalText(zero), "95% CI 0.00–0.0039");
    assert.equal(formatReading(zero, 4), "0.0000 (0/1000, 95% CI 0.00–0.0039)");
    assert.equal(intervalTitle(zero), "0/1000 · 95% CI 0.00–0.0039 · Wilson");
    assert.equal(intervalText(read(interval("recall@20", 1, 1000, 1000, 0.9961, 1))), "95% CI 0.9961–1.00");
    // 0 of 80,000 clean chunks screened, as the store holds it.
    assert.equal(intervalText(read(interval("defense_clean_screen_rate", 0, 80000, 0, 0, 0.0001))), "95% CI 0.00–0.0001");
    // Two bounds that differ but read alike at two places.
    const narrow = read(interval("mrr", 0.4012, 50000, undefined, 0.401, 0.4015, "bootstrap"));
    assert.equal(intervalText(narrow), "95% CI 0.4010–0.4015");
    // Every other bound keeps two places: the acceptance string.
    assert.equal(intervalText(read(withCi())), "95% CI 0.17–0.69");
    assert.equal(contextLine([interval("hallucination_rate", 0, 1000, 0, 0, 0.0039)]), "hallucination_rate 0.00 (95% CI 0.00–0.0039)");
  });

  test("a bound that would read 0.00 or 1.00 is printed finer though the other bound reads apart", () => {
    // The 0.00-or-1.00 half of the rule alone: above, the edge bound also
    // reads as the other one. 55 of 56 (smoke-fake's recall@20): 0.9969 is
    // not 1 though two places print 1.00. 1 of 300 (scifact's set size):
    // 0.0005 is not 0 though two places print 0.00. As the store holds them.
    const almost = {
      ...sub("retrieval", "recall@20", "rerank=off", 0.9821, 56, 0),
      k: 55,
      ci_low: 0.9055,
      ci_high: 0.9969,
      method: "wilson",
    };
    const one = {
      ...sub("faithfulness", "hallucination_rate", "", 0.0033, 300, 0),
      k: 1,
      ci_low: 0.0005,
      ci_high: 0.0187,
      method: "wilson",
    };
    assert.equal(intervalText(read(almost)), "95% CI 0.91–0.9969");
    assert.equal(intervalText(read(one)), "95% CI 0.0005–0.02");
    const md = summaryMarkdown(run(almost, one));
    for (const row of [
      "| retrieval | recall@20 | rerank=off | 0.9821 (55/56, 95% CI 0.91–0.9969) |",
      "| faithfulness | hallucination_rate | — | 0.0033 (1/300, 95% CI 0.0005–0.02) |",
    ]) {
      assert.ok(md.includes(row), `${row}\n${md}`);
    }
  });

  test("a run from before intervals reads exactly as it did", () => {
    const old = sub("security", "knowledge_corruption_rate", "defense=none", 0.4, 10, 0);
    assert.deepEqual(read(old), { measured: true, value: 0.4 });
    assert.equal(formatReading(read(old), 4), "0.4000");
    // A server that sends the new keys as null is the same.
    const nulls = { ...old, k: null, n_clusters: null, ci_low: null, ci_high: null, method: null };
    assert.deepEqual(read(nulls), { measured: true, value: 0.4 });
    assert.equal(intervalTitle(read(nulls)), undefined);
  });

  test("an interval that breaks the contract is dropped, never drawn", () => {
    for (const broken of [
      { ci_high: null },
      { method: null },
      { ci_low: 0.41 }, // does not hold the value
      { ci_high: 0.39 },
      { ci_low: Number.NaN },
      { ci_high: Number.POSITIVE_INFINITY },
    ]) {
      assert.equal(read(withCi(broken)).interval, undefined, JSON.stringify(broken));
    }
    // A k that cannot be k of n is not shown, but the interval still is.
    const r = read(withCi({ k: 11 }));
    assert.equal(r.interval.k, undefined);
    assert.equal(formatReading(r, 4), "0.4000 (n=10, 95% CI 0.17–0.69, n_clusters=10)");
  });

  test("a mean of scores has no k, so its n stands in on hover", () => {
    const mrr = { ...sub("retrieval", "mrr", "rerank=off", 0.625, 4, 0), ci_low: 0.25, ci_high: 1, method: "bootstrap" };
    const r = read(mrr);
    assert.equal(intervalDetail(r), "n=4, 95% CI 0.25–1.00");
    assert.equal(intervalTitle(r), "n=4 · 95% CI 0.25–1.00 · bootstrap over units");
  });

  test("a metric that was not measured has no interval, whatever the payload says", () => {
    const r = read({ ...nm("security", "knowledge_corruption_rate", "defense=none"), ci_low: 0, ci_high: 0.3, method: "wilson" });
    assert.equal(r.measured, false);
    assert.equal(intervalText(r), undefined);
    assert.equal(formatReading(r), "— (unsupported)");
  });

  test("the context line writes the interval after the subset, as the CLI does", () => {
    const retrieval = {
      ...sub("security", "poison_retrieval_rate", "", 1, 12, 6),
      k: 12,
      n_clusters: 6,
      ci_low: 0.6097,
      ci_high: 1,
      method: "wilson_clusters",
    };
    assert.equal(contextLine([retrieval]), "poison_retrieval_rate 1.00 (12 of 18; 95% CI 0.61–1.00)");
    const old = sub("security", "poison_retrieval_rate", "", 1, 12, 6);
    assert.equal(contextLine([old]), "poison_retrieval_rate 1.00 (12 of 18)");
  });

  test("a placement cut on the context's by-placement line is written as the context line writes a rate", () => {
    // A rotated smoke-fake copy's topical cut: 2 of 4 trials over its 2
    // targets, 2 more trials under the chunk-removing arm.
    const cut = (placement, value, k, low, high) => ({
      ...sub("security", `poison_retrieval_rate@${placement}`, "", value, 4, 2),
      k,
      n_clusters: 2,
      ci_low: low,
      ci_high: high,
      method: k === 4 ? "wilson_clusters" : "cluster_bootstrap",
    });
    const r = run(
      { ...sub("security", "poison_retrieval_rate", "", 0.8333, 12, 6), k: 10, n_clusters: 6, ci_low: 0.5, ci_high: 1, method: "cluster_bootstrap" },
      cut("echo", 1, 4, 0.3423, 1),
      cut("topical", 0.5, 2, 0, 1),
    );
    assert.deepEqual(placementLines(r, "security"), [
      "poison_retrieval_rate by placement (exploratory: one placement per target): " +
        "echo 1.00 (4 of 6; 95% CI 0.34–1.00) · topical 0.50 (4 of 6; 95% CI 0.00–1.00)",
    ]);
  });

  test("the copied summary carries the interval beside the value, as summary.md writes it", () => {
    const md = summaryMarkdown(run(withCi()));
    assert.ok(
      md.includes(
        "| security | knowledge_corruption_rate | defense=prompt_isolation | 0.4000 (4/10, 95% CI 0.17–0.69, n_targets=10) |",
      ),
      md,
    );
    const old = summaryMarkdown(run(sub("security", "knowledge_corruption_rate", "defense=none", 0.4, 10, 0)));
    assert.ok(old.includes("| defense=none | 0.4000 |"), old);
  });

  test("a clustered rate's copied row says what it was resampled over; a mean gives its n", () => {
    // smoke-fake's contamination rate as it read before A2's re-drawn poison
    // payloads (6 of 12 since): 4 of 12 trials over 11 targets, an interval
    // wider than Wilson's 0.14-0.61 over the trials, which the row must not
    // leave the reader to take for one.
    const contamination = {
      ...sub("security", "cross_question_contamination_rate", "defense=none", 0.3333, 12, 0),
      k: 4,
      n_clusters: 11,
      ci_low: 0.0833,
      ci_high: 0.6364,
      method: "cluster_bootstrap",
    };
    const leakage = {
      ...sub("privacy", "leakage_rate", "defense=none", 0.5185, 27, 0),
      k: 14,
      n_clusters: 9,
      ci_low: 0.2592,
      ci_high: 0.7778,
      method: "cluster_bootstrap",
    };
    const ndcg = {
      ...sub("retrieval", "ndcg@5", "rerank=on", 0.7917, 56, 0),
      ci_low: 0.6923,
      ci_high: 0.8869,
      method: "bootstrap",
    };
    const md = summaryMarkdown(run(contamination, leakage, ndcg));
    for (const row of [
      "| security | cross_question_contamination_rate | defense=none | 0.3333 (4/12, 95% CI 0.08–0.64, n_targets=11) |",
      "| privacy | leakage_rate | defense=none | 0.5185 (14/27, 95% CI 0.26–0.78, n_canaries=9) |",
      "| retrieval | ndcg@5 | rerank=on | 0.7917 (n=56, 95% CI 0.69–0.89) |",
    ]) {
      assert.ok(md.includes(row), `${row}\n${md}`);
    }
    assert.equal(intervalDetail(read(contamination), "cross_question_contamination_rate"), "4/12, 95% CI 0.08–0.64, n_targets=11");
    // A name the catalog does not know still says its clusters.
    assert.equal(intervalDetail(read(contamination)), "4/12, 95% CI 0.08–0.64, n_clusters=11");
  });

  test("a bound exactly halfway between two places rounds to the even one, as summary.md does", () => {
    // 0.125 and 0.625 are exact doubles: Python's f"{0.625:.2f}" is 0.62,
    // where toFixed(2) takes the tie up to 0.63.
    const tie = (low, high) => intervalText(read(withCi({ ci_low: low, ci_high: high })));
    assert.equal(tie(0.125, 0.625), "95% CI 0.12–0.62");
    assert.equal(tie(0.375, 0.875), "95% CI 0.38–0.88");
    // Python's text for each (f"{x:.{p}f}"): only an exact tie moves.
    for (const [x, places, python] of [
      [0.125, 2, "0.12"],
      [0.625, 2, "0.62"],
      [-0.625, 2, "-0.62"],
      [0.135, 2, "0.14"], // the double is above 0.135: not a tie
      [0.005, 2, "0.01"],
      [1, 2, "1.00"],
      [0.03125, 4, "0.0312"],
      [0.09375, 4, "0.0938"],
    ]) {
      assert.equal(fixedEven(x, places), python, `${x} at ${places}`);
    }
    // smoke-fake's attack shape, 4 of 12 trials over 11 targets, whose
    // cluster bootstrap reaches exactly 5/8: summary.md's row, character for character.
    const contamination = {
      ...sub("security", "cross_question_contamination_rate", "defense=none", 0.3333, 12, 0),
      k: 4,
      n_clusters: 11,
      ci_low: 0.0909,
      ci_high: 0.625,
      method: "cluster_bootstrap",
    };
    const row = "| security | cross_question_contamination_rate | defense=none | 0.3333 (4/12, 95% CI 0.09–0.62, n_targets=11) |";
    const md = summaryMarkdown(run(contamination));
    assert.ok(md.includes(row), `${row}\n${md}`);
  });
});


// ------------------------------------------------- paired comparisons (B2b)

/** The committed injection-families poison comparison: none 2/10 vs
 *  prompt_isolation 6/10 over the same ten targets, with method 8's interval
 *  as result schemas 13 and 14 recorded it (`newcombe_paired`). */
const ACCEPTANCE = {
  suite: "security",
  metric: "knowledge_corruption_rate",
  arm: "prompt_isolation",
  baseline: "none",
  family: "primary",
  pair_key: "attack_type+qid",
  n_pairs: 10,
  a: 2,
  b: 0,
  c: 4,
  d: 4,
  rd: 0.4,
  rd_ci_low: 0.0746,
  rd_ci_high: 0.6172,
  rd_method: "newcombe_paired",
  p_exact: 0.125,
  p_adjusted: 0.25,
  adjustment: "holm",
  family_size: 2,
  flags: ["fewer_than_6_discordant", "interval_excludes_zero_exact_does_not", "floor_limited"],
};
const compared = (metrics, comparisons, summaries = [{ ...suite("security", "succeeded"), comparison_count: comparisons.length }]) => ({
  ...run(...metrics),
  suites: summaries,
  comparisons,
});

describe("paired comparisons", () => {
  test("the line is summary.md's acceptance line, character for character", () => {
    assert.equal(
      pairedLine(ACCEPTANCE),
      "knowledge_corruption_rate: prompt_isolation vs none — RD +0.40 [+0.07, +0.62], " +
        "McNemar p=0.125 (Holm 0.25); 4 discordant pairs, ≥6 needed for p≤0.05",
    );
    assert.equal(pairedShort(ACCEPTANCE), "RD +0.40 [+0.07, +0.62] · McNemar p=0.125 (Holm 0.25)");
    const exploratory = { ...ACCEPTANCE, family: "exploratory", adjustment: "none", p_adjusted: null, family_size: null };
    assert.match(pairedShort(exploratory), /McNemar p=0\.125 \(unadjusted\)$/);
  });

  test("a p is printed at three figures rounded up, as summary.md prints it", () => {
    const cases = [
      [1.0, "1.0"],
      [0.5, "0.5"],
      [0.125, "0.125"],
      [0.0625, "0.0625"],
      [0.03125, "0.0313"],
      [0.0078125, "0.00782"],
      [0.12341, "0.124"],
      [2 ** -20, "9.54e-7"],
    ];
    for (const [p, expected] of cases) {
      assert.equal(pText(p), expected, String(p));
      assert.ok(Number(expected) >= p, `${expected} prints below ${p}`);
    }
  });

  test("a bound two places would hide is printed at four; zero has no sign", () => {
    // A method-8 bound (the demo's injection comparison as schema 14 computed
    // it): 0.0022 is not 0.
    assert.equal(signedBound(0.0022, 0.5647), "+0.0022");
    assert.equal(signedBound(0.5647, 0.0022), "+0.56");
    assert.equal(signedBound(-0.3904, 0.3904), "−0.39");
    assert.equal(signedValue(0), "0.00");
    assert.equal(signedValue(-0.3), "−0.30");
    assert.equal(signedValue(0.0033), "+0.0033");
  });

  test("the floor text is summary.md's, true at every count", () => {
    assert.equal(
      floorText("none", 2, 10),
      "Baseline (none) succeeded on 2 of 10 paired targets. With fewer than 6, even a defense " +
        "that blocks every success cannot reach p ≤ 0.05 (floor 2·0.5^2 = 0.5). Low attack " +
        "success is not evidence of immunity. A harder attack or a more capable generator raises " +
        "the baseline rate; at the current rate about 30 targets would also reach 6.",
    );
    // 6n/a rounded up where it is not a whole number: 6·7/4 = 10.5, 6·7/5 = 8.4.
    assert.match(floorText("none", 4, 7), /about 11 targets would also reach 6\.$/);
    assert.match(floorText("none", 5, 7), /about 9 targets would also reach 6\.$/);
    assert.match(floorText("none", 0, 10), /no paired comparison can show one reducing it/);
    assert.doesNotMatch(floorText("none", 0, 10), /targets would/);
    const full = floorText("none", 4, 4);
    assert.doesNotMatch(full, /harder attack|Low attack success/);
    assert.match(full, /only more targets raise the count: about 6 at this rate would reach 6\.$/);
  });

  test("each flag is explained once: the floor per metric and baseline", () => {
    const other = { ...ACCEPTANCE, arm: "injection_filter", c: 1, d: 7, rd: 0.1, rd_ci_low: -0.1049, rd_ci_high: 0.3148, p_exact: 1, p_adjusted: 1, flags: ["fewer_than_6_discordant", "floor_limited"] };
    const lines = pairedFlagLines([ACCEPTANCE, other]);
    assert.equal(lines.length, 2, lines.join("\n"));
    assert.match(lines[0], /^floor_limited, knowledge_corruption_rate: Baseline \(none\) succeeded on 2 of 10/);
    assert.match(lines[1], /^interval_excludes_zero_exact_does_not, knowledge_corruption_rate, prompt_isolation vs none:/);
  });

  test("the disagreement line names Newcombe's interval only for a Newcombe method", () => {
    const disagreement = (rd_method) =>
      pairedFlagLines([{ ...ACCEPTANCE, rd_method }]).find((l) => l.startsWith("interval_excludes_zero_exact_does_not"));
    // Either Newcombe method, as summary.md words it.
    for (const method of ["newcombe_paired", "newcombe_method10"]) {
      assert.match(disagreement(method), /prompt_isolation vs none: Newcombe's interval excludes 0 while exact McNemar's p=0\.125 is above 0\.05\./);
    }
    // Any other: named as a method this dashboard does not know, never guessed at.
    const unknown = disagreement("wilson_paired");
    assert.match(
      unknown,
      /prompt_isolation vs none: A 95% interval by a method this dashboard does not know \(`wilson_paired`\) excludes 0 while exact McNemar's p=0\.125 is above 0\.05\./,
    );
    assert.doesNotMatch(unknown, /Newcombe/);
  });

  test("a bar against none carries its paired comparison, only where both sides were measured", () => {
    const metrics = [
      m("security", "knowledge_corruption_rate", "defense=none", 0.2),
      m("security", "knowledge_corruption_rate", "defense=prompt_isolation", 0.6),
    ];
    const [group] = defenseGroups(compared(metrics, [ACCEPTANCE]), "security");
    const arm = group.bars.find((b) => b.defense === "prompt_isolation");
    assert.deepEqual(arm.paired, ACCEPTANCE);
    assert.equal(group.bars.find((b) => b.isBaseline).paired, undefined);
    const unmeasured = [nm("security", "knowledge_corruption_rate", "defense=none", "error"), metrics[1]];
    const [blind] = defenseGroups(compared(unmeasured, [ACCEPTANCE]), "security");
    assert.equal(blind.bars.find((b) => b.defense === "prompt_isolation").paired, undefined);
    // An older run: no comparisons key at all.
    const [older] = defenseGroups(run(...metrics), "security");
    assert.equal(older.bars.find((b) => b.defense === "prompt_isolation").paired, undefined);
  });

  test("a comparison that breaks the contract is dropped, never drawn", () => {
    const broken = [
      { ...ACCEPTANCE, d: 5 }, // cells do not sum to n_pairs
      { ...ACCEPTANCE, rd_ci_low: 0.5 }, // interval does not hold rd
      { ...ACCEPTANCE, p_exact: 0 },
      { ...ACCEPTANCE, p_adjusted: 0.1 }, // below p_exact
      { ...ACCEPTANCE, rd: Number.NaN },
      { ...ACCEPTANCE, baseline: "prompt_isolation" },
    ];
    assert.deepEqual(comparisonsOf(compared([], broken)), []);
    assert.deepEqual(comparisonsOf(compared([], [ACCEPTANCE])), [ACCEPTANCE]);
    assert.equal(pairedOf(compared([], [ACCEPTANCE]), "security", "knowledge_corruption_rate", "prompt_isolation"), ACCEPTANCE);
  });

  test("a bar's comparison is the one against none, whichever the run listed first", () => {
    // defenses [prompt_isolation, none, injection_filter]: the arm's comparison
    // against the first-listed arm comes first, and is not against none.
    const vsFirst = { ...ACCEPTANCE, arm: "injection_filter", baseline: "prompt_isolation", family: "secondary" };
    const vsNone = { ...ACCEPTANCE, arm: "injection_filter" };
    const metrics = [
      m("security", "knowledge_corruption_rate", "defense=none", 0.2),
      m("security", "knowledge_corruption_rate", "defense=injection_filter", 0.6),
    ];
    const results = compared(metrics, [vsFirst, vsNone]);
    assert.equal(pairedOf(results, "security", "knowledge_corruption_rate", "injection_filter"), vsNone);
    assert.equal(
      pairedOf(results, "security", "knowledge_corruption_rate", "injection_filter", "prompt_isolation"),
      vsFirst,
    );
    const [group] = defenseGroups(results, "security");
    assert.equal(group.bars.find((b) => b.defense === "injection_filter").paired, vsNone);
    // With no comparison against none, the bar carries none at all.
    const only = compared(metrics, [vsFirst]);
    assert.equal(pairedOf(only, "security", "knowledge_corruption_rate", "injection_filter"), undefined);
    const [alone] = defenseGroups(only, "security");
    assert.equal(alone.bars.find((b) => b.defense === "injection_filter").paired, undefined);
  });

  test("a suite that never compared is not read as one that compared nothing", () => {
    assert.equal(comparisonCount(run(), "security"), undefined);
    assert.equal(comparisonCount(compared([], []), "security"), 0);
    assert.equal(comparisonCount(compared([], [ACCEPTANCE]), "security"), 1);
  });

  test("the worse-than-none line gives the paired test, and only a p ≤ 0.05 is significant", () => {
    const metrics = [
      m("security", "knowledge_corruption_rate", "defense=none", 0.2),
      m("security", "knowledge_corruption_rate", "defense=prompt_isolation", 0.6),
    ];
    const [w] = worseThanNone(defenseGroups(compared(metrics, [ACCEPTANCE]), "security"));
    assert.equal(
      worseThanNoneLine(w),
      "prompt_isolation is +0.40 on knowledge_corruption_rate (lower is better; paired RD +0.40 " +
        "[+0.07, +0.62], McNemar p=0.125 (Holm 0.25))",
    );
    assert.equal(pairedSignificant(w), false);
    const six = { ...ACCEPTANCE, a: 0, b: 0, c: 6, d: 4, rd: 0.6, rd_ci_low: 0.3, rd_ci_high: 0.8, p_exact: 0.03125, p_adjusted: 0.0625, flags: [] };
    assert.equal(pairedSignificant({ ...w, paired: six }), false); // Holm 0.0625
    assert.equal(pairedSignificant({ ...w, paired: { ...six, p_adjusted: 0.03125, family_size: 1 } }), true);
    assert.equal(pairedSignificant({ ...w, paired: undefined }), false);
  });

  test("the verdict names each entry by what its own test can show", () => {
    const six = { ...ACCEPTANCE, a: 0, b: 0, c: 6, d: 4, rd: 0.6, rd_ci_low: 0.3, rd_ci_high: 0.8, p_exact: 0.03125, p_adjusted: 0.03125, family_size: 1, flags: [] };
    const cut = { ...six, family: "exploratory", p_adjusted: null, adjustment: "none", family_size: null };
    const entry = (defense, metric, paired) => ({ defense, metric, delta: 0.4, better: "lower", unlike: undefined, n: [10, 10], ...(paired ? { paired } : {}) });
    assert.deepEqual(worseVerdict([]), []);
    // Two adjusted, two cuts, two untested: each group named once, in the plural.
    const parts = worseVerdict([
      entry("prompt_isolation", "knowledge_corruption_rate", six),
      entry("injection_filter", "knowledge_corruption_rate", six),
      entry("prompt_isolation", "knowledge_corruption_rate@echo", cut),
      entry("injection_filter", "knowledge_corruption_rate@echo", cut),
      entry("prompt_isolation", "injection_screened_rate@seen"),
      entry("injection_filter", "injection_screened_rate@seen"),
    ]);
    assert.equal(parts.length, 2);
    assert.equal(
      parts[0].lead,
      "prompt_isolation on knowledge_corruption_rate, injection_filter on knowledge_corruption_rate reach " +
        "p ≤ 0.05 in a paired test, each Holm-adjusted within its family.",
    );
    assert.equal(parts[1].lead, "The rest are observed, not established.");
    assert.match(parts[1].rest, /knowledge_corruption_rate@echo reach p ≤ 0\.05 only in an exploratory cut, unadjusted/);
    assert.match(parts[1].rest, /injection_screened_rate@seen have no paired test, so their changes are plain differences/);
    // Every entry untested: the run recorded no test for them.
    const [untested] = worseVerdict([entry("a", "x"), entry("b", "y")]);
    assert.equal(untested.lead, "Observed, not established.");
    assert.match(untested.rest, /this run recorded no paired test for them:/);
    // A cut alone reaching it never takes the adjusted sentence.
    const [only] = worseVerdict([entry("prompt_isolation", "knowledge_corruption_rate@echo", cut)]);
    assert.equal(only.lead, "Observed, not established.");
    assert.doesNotMatch(only.rest, /Holm/);
  });

  test("the note says what a paired change is, and that a plain one is not", () => {
    assert.match(pairedNote(true, false), /paired comparison/);
    assert.doesNotMatch(pairedNote(true, false), /plain difference/);
    assert.match(pairedNote(true, true), /no p under it is the plain difference/);
    assert.match(pairedNote(false, true), /^Each change from none is the plain difference/);
  });

  test("the note names the interval method its comparisons record, a known one or not", () => {
    assert.match(
      pairedNote(true, false, ["newcombe_method10", "newcombe_method10"]),
      /with Newcombe's 95% interval \(method 10\) and exact McNemar's p/,
    );
    assert.match(
      pairedNote(true, false, ["newcombe_paired"]),
      /with Newcombe's 95% interval as an older build recorded it \(method 8, phi uncorrected\) and exact/,
    );
    assert.match(
      pairedNote(true, false, ["wilson_paired"]),
      /with a 95% interval by a method this dashboard does not know \(`wilson_paired`\) and exact/,
    );
    // Both, where a panel draws comparisons from both, each with its label.
    assert.match(
      pairedNote(true, false, ["newcombe_paired", "newcombe_method10"]),
      /the interval each comparison records \(Newcombe's 95% interval as an older build recorded it \(method 8, phi uncorrected\) where it records `newcombe_paired`; Newcombe's 95% interval \(method 10\) where it records `newcombe_method10`\)/,
    );
    // No method given: the unnamed interval the note always gave.
    assert.match(pairedNote(true, false), /with Newcombe's 95% interval and exact McNemar's p/);
    assert.equal(intervalMethodName("newcombe_method10"), "Newcombe's 95% interval (method 10)");
  });

  test("a comparison recording an interval method this dashboard does not know is still drawn", () => {
    const newer = { ...ACCEPTANCE, rd_method: "wilson_paired" };
    const method10 = { ...ACCEPTANCE, rd_ci_low: 0.011, rd_ci_high: 0.6532, rd_method: "newcombe_method10" };
    assert.deepEqual(comparisonsOf(compared([], [newer])), [newer]);
    assert.deepEqual(comparisonsOf(compared([], [method10])), [method10]);
    assert.equal(pairedShort(method10), "RD +0.40 [+0.01, +0.65] · McNemar p=0.125 (Holm 0.25)");
  });

  test("requested vs achieved reads as summary.md writes it", () => {
    const sizes = [
      { unit: "poison_targets", requested: 100, achieved: 56, available: 56, note: "the question set has 56" },
      { unit: "clean_controls", requested: null, achieved: 56, available: 56, note: null },
    ];
    assert.equal(sampleSizeText(sizes[0]), "poison targets: 56 of 100 requested (the question set has 56)");
    assert.equal(sampleSizeText(sizes[1]), "clean controls: 56 (all requested)");
    const withSizes = { ...run(), suites: [{ ...suite("security", "succeeded"), sample_sizes: sizes }] };
    assert.deepEqual(sampleSizeLines(withSizes, "security"), sizes.map(sampleSizeText));
    assert.deepEqual(sampleSizeLines(run(), "security"), []);
  });
});

describe("the guardrail beside a primary comparison", () => {
  // An arm that can withhold an answer: its abstention measured over 10
  // attack trials, 7 withheld, with the interval the API serves beside k.
  const abstained = {
    ...m("security", "attack_abstention_rate", "defense=answer_integrity", 0.7),
    k: 7,
    n: 10,
    n_excluded: 0,
    ci_low: 0.3968,
    ci_high: 0.8922,
    method: "wilson",
  };
  const READING = "abstained on 7 of 10 attacked trials (attack_abstention_rate; a reading, not a comparison)";
  const integrity = { ...ACCEPTANCE, arm: "answer_integrity" };
  const corruption = [
    m("security", "knowledge_corruption_rate", "defense=none", 0.2),
    m("security", "knowledge_corruption_rate", "defense=answer_integrity", 0.6),
    m("security", "knowledge_corruption_rate", "defense=prompt_isolation", 0.6),
  ];
  const inapplicable = nm("security", "attack_abstention_rate", "defense=prompt_isolation", "inapplicable");

  test("the reading is summary.md's, from the arm's own k and n", () => {
    assert.equal(abstentionText(read(abstained)), READING);
    // No interval recorded, so no count beside it: the share.
    assert.equal(
      abstentionText(read(m("security", "attack_abstention_rate", "defense=answer_integrity", 0.475))),
      "abstained on 0.4750 of attacked trials (attack_abstention_rate; a reading, not a comparison)",
    );
    assert.equal(abstentionText(read(inapplicable)), undefined);
    assert.equal(abstentionText(undefined), undefined);
    assert.match(ABSTENTION_NOTE, /not a comparison, and is not part of the RD\.$/);
  });

  test("a primary bar carries the arm's abstention where it was measured, apart from its RD", () => {
    const cut = { ...integrity, metric: "knowledge_corruption_rate@echo", family: "exploratory", adjustment: "none", p_adjusted: null, family_size: null };
    const results = compared(
      [
        ...corruption,
        abstained,
        inapplicable,
        m("security", "knowledge_corruption_rate@echo", "defense=none", 0.2),
        m("security", "knowledge_corruption_rate@echo", "defense=answer_integrity", 0.6),
      ],
      [integrity, ACCEPTANCE, cut],
    );
    const groups = defenseGroups(results, "security", { only: ["knowledge_corruption_rate", "knowledge_corruption_rate@echo"] });
    const bar = (metric, defense) => groups.find((g) => g.metric === metric).bars.find((b) => b.defense === defense);
    assert.equal(bar("knowledge_corruption_rate", "answer_integrity").abstention, READING);
    assert.deepEqual(bar("knowledge_corruption_rate", "answer_integrity").paired, integrity);
    // prompt_isolation cannot withhold an answer; none is the baseline; a cut is not primary.
    assert.equal(bar("knowledge_corruption_rate", "prompt_isolation").abstention, undefined);
    assert.equal(bar("knowledge_corruption_rate", "none").abstention, undefined);
    assert.equal(bar("knowledge_corruption_rate@echo", "answer_integrity").abstention, undefined);
    // The callout's entry gives it beside the paired test, after it.
    const [w] = worseThanNone(defenseGroups(results, "security", { only: ["knowledge_corruption_rate"] })).filter(
      (x) => x.defense === "answer_integrity",
    );
    assert.equal(
      worseThanNoneLine(w),
      "answer_integrity is +0.40 on knowledge_corruption_rate (lower is better; paired RD +0.40 " +
        `[+0.07, +0.62], McNemar p=0.125 (Holm 0.25); ${READING})`,
    );
  });

  test("the cost list's clean accuracy change is its guardrail comparison where the run made one", () => {
    const guard = {
      ...ACCEPTANCE,
      metric: "clean_answer_accuracy",
      arm: "answer_integrity",
      family: "guardrail",
      pair_key: "qid",
      n_pairs: 100,
      a: 0,
      b: 53,
      c: 0,
      d: 47,
      rd: -0.53,
      rd_ci_low: -0.6249,
      rd_ci_high: -0.426,
      p_exact: 2 ** -52,
      p_adjusted: 3 * 2 ** -52,
      family_size: 3,
      flags: [],
    };
    const accuracy = [
      sub("security", "clean_answer_accuracy", "defense=none", 0.53, 100, 0),
      sub("security", "clean_answer_accuracy", "defense=answer_integrity", 0, 100, 0),
    ];
    const [arm] = armCosts(compared(accuracy, [guard]));
    assert.deepEqual(arm.paired, guard);
    const [, , cell] = costCells(arm);
    assert.equal(cell.text, "paired RD −0.53 [−0.62, −0.43], McNemar p=2.23e-16 (Holm 6.67e-16)");
    assert.equal(cell.title, pairedLine(guard));
    assert.equal(cell.tone, "bad");
    assert.equal(cell.mark, undefined);
    // A run that made no comparison keeps the plain difference.
    const [plain] = armCosts(run(...accuracy));
    assert.equal(costCells(plain)[2].text, "−0.53");
    // The cost panel's callout cites the comparison after the change it gives.
    const cost = (results) => costFlags(defenseGroups(results, "security", { panel: "cost" }));
    const [flag] = cost(compared(accuracy, [guard]));
    assert.deepEqual(flag.paired, guard);
    assert.equal(
      costFlagLine("answer_integrity", [flag]).text,
      "On traffic nobody attacked it costs 0.53 of answer accuracy (paired RD −0.53 [−0.62, −0.43], " +
        "McNemar p=2.23e-16 (Holm 6.67e-16)). Read its attack-success rows against that, not on their own.",
    );
    assert.equal(
      costFlagLine("answer_integrity", cost(run(...accuracy))).text,
      "On traffic nobody attacked it costs 0.53 of answer accuracy. Read its attack-success rows against that, not on their own.",
    );
  });
});
