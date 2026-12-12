// scripts/notices.mjs, which `make dashboard-build` runs to write the build's
// THIRD_PARTY_NOTICES.txt: a section for every package the dependencies install,
// with its license text, for the build tools whose code the script holds and for
// the vendored affectUI parts; and no file at all for a directory with no build.

import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, describe, test } from "node:test";
import { fileURLToPath } from "node:url";

const script = fileURLToPath(new URL("../scripts/notices.mjs", import.meta.url));
const root = fileURLToPath(new URL("..", import.meta.url));
const scratch = mkdtempSync(join(tmpdir(), "notices-"));
after(() => rmSync(scratch, { recursive: true, force: true }));

function build() {
  const out = mkdtempSync(join(scratch, "build-"));
  writeFileSync(join(out, "index.html"), "<!doctype html>");
  execFileSync(process.execPath, [script, out], { cwd: root, stdio: "pipe" });
  return readFileSync(join(out, "THIRD_PARTY_NOTICES.txt"), "utf8");
}

describe("the build's third-party notices", () => {
  const text = build();

  test("name every package the dependencies install, with its version", () => {
    const lock = JSON.parse(readFileSync(join(root, "package-lock.json"), "utf8"));
    const installed = Object.entries(lock.packages)
      .filter(([path, entry]) => path !== "" && !entry.dev && !entry.devOptional)
      .map(([path, entry]) => `${path.split("node_modules/").pop()} ${entry.version} (`);
    assert.ok(installed.length > 0);
    for (const heading of installed) {
      assert.ok(text.includes(`\n${heading}`), `no section for ${heading}`);
    }
  });

  test("carry the license text itself, not only the license's name", () => {
    // Each line below is its package's own copyright line.
    assert.match(text, /Copyright OpenJS Foundation and other contributors/); // lodash
    assert.match(text, /Copyright \(c\) Meta Platforms, Inc\. and affiliates\./); // react
    assert.match(text, /Copyright 2010-2021 Mike Bostock/); // d3-scale
    assert.match(text, /Copyright \(c\) 2026 Florian Höller \(adfects\)/); // affectUI
    assert.match(text, /Copyright \(c\) 2025 Hugeicons/); // the glyphs affectUI draws
  });

  test("cover the build tools' code and the vendored affectUI parts", () => {
    assert.match(text, /\nvite [\d.]+ \(MIT\): its module preload polyfill\n/);
    assert.match(text, /\n## @rollup\/plugin-commonjs\n/);
    assert.match(text, /\nesbuild [\d.]+ \(MIT\): its helpers\n/);
    assert.match(text, /\naffectUI parts, vendored in the dashboard's src\/vendor\/affectui\/ \(MIT\)\n/);
    assert.match(text, /\nHugeicons Free \(MIT\): the two glyphs the vendored affectUI parts draw inline\n/);
    // Vite's own license, not the licenses of what Vite's artifact bundles.
    assert.doesNotMatch(text, /# Licenses of bundled dependencies/);
  });

  test("are the same on every run", () => {
    assert.equal(build(), text);
  });
});

test("a directory with no build gets no notices", () => {
  const out = mkdtempSync(join(scratch, "empty-"));

  const run = spawnSync(process.execPath, [script, out], { cwd: root, encoding: "utf8" });

  assert.equal(run.status, 1);
  assert.match(run.stderr, /holds no index\.html: build the dashboard first/);
  assert.equal(existsSync(join(out, "THIRD_PARTY_NOTICES.txt")), false);
});
