// Writes THIRD_PARTY_NOTICES.txt into a build of the dashboard; `make
// dashboard-build` runs it after `vite build`. The build's script is minified
// and keeps only React's license comments, while the licenses of the code it
// holds (MIT, ISC, BSD-3-Clause) ask for their notices in every copy, and the
// wheel and the sdist are copies.
//
// The file holds the license text of:
// - every package the dashboard's `dependencies` install (package-lock.json's
//   entries not marked dev). A package with no license file at its root is
//   listed with its package.json license and author; one with neither stops
//   the build. The list may name packages whose code the build does not hold
//   (type declarations, say): it is what npm installs for the dependencies,
//   not what the bundler kept.
// - the build tools whose own code `vite build` writes into the script: vite's
//   module preload polyfill, @rollup/plugin-commonjs's interop helpers (vite
//   bundles that plugin, and its license is a section of vite's LICENSE.md)
//   and esbuild's helpers.
// - the affectUI parts vendored in src/vendor/affectui/, and the two Hugeicons
//   Free glyphs they draw inline (tree-view.tsx's chevron, empty-state.tsx's file
//   icon), under Hugeicons' MIT license (src/vendor/affectui/LICENSE-hugeicons).
//
// Usage, from dashboard/: node scripts/notices.mjs OUT_DIR
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const NAME = "THIRD_PARTY_NOTICES.txt";
const LICENSE_FILE = /^(licen[cs]e|copying)([.-].*)?$/i;
const RULE = "=".repeat(78);
// vite's LICENSE.md: its own license, then this heading, then one section per
// bundled dependency, each opening with "## <name>" and closed by a dashed line.
const VITE_BUNDLED = "\n# Licenses of bundled dependencies";
const VITE_SECTION_END = "\n---------------------------------------\n";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");

function fail(message) {
  console.error(`notices: ${message}`);
  process.exit(1);
}

function readJson(path) {
  return JSON.parse(readFileSync(path, "utf8"));
}

function licenseName(manifest) {
  const license = manifest.license;
  return typeof license === "object" && license !== null ? license.type : license;
}

function author(manifest) {
  const who = manifest.author;
  return typeof who === "string" ? who : who?.name;
}

// A package's license text: its license files, else what its package.json says.
function licenseText(dir, manifest) {
  const files = readdirSync(dir)
    .filter((name) => LICENSE_FILE.test(name))
    .sort();
  if (files.length > 0) {
    return files.map((name) => readFileSync(join(dir, name), "utf8").trim()).join("\n\n");
  }
  if (!licenseName(manifest)) {
    fail(`${manifest.name} has no license file and no license in its package.json`);
  }
  const by = author(manifest);
  return [
    `License: ${licenseName(manifest)} (from its package.json; the package has no license file).`,
    by ? `Author: ${by}.` : "",
  ]
    .filter(Boolean)
    .join("\n");
}

function installed(path) {
  const dir = join(root, path);
  if (!existsSync(join(dir, "package.json"))) {
    fail(`${path} is not installed: run npm ci`);
  }
  return { dir, manifest: readJson(join(dir, "package.json")) };
}

function viteSection(text, heading) {
  const start = text.indexOf(`\n${heading}\n`);
  if (start < 0) fail(`vite's LICENSE.md has no "${heading}" section`);
  const end = text.indexOf(VITE_SECTION_END, start);
  return text.slice(start, end < 0 ? undefined : end).trim();
}

function section(title, text) {
  return `${RULE}\n${title}\n${RULE}\n\n${text}\n`;
}

const outDir = process.argv[2];
if (!outDir) {
  console.error("usage: node scripts/notices.mjs OUT_DIR");
  process.exit(2);
}
if (!existsSync(join(outDir, "index.html"))) {
  fail(`${outDir} holds no index.html: build the dashboard first`);
}

const lock = readJson(join(root, "package-lock.json"));
const packages = [];
for (const [path, entry] of Object.entries(lock.packages ?? {})) {
  if (path === "" || entry.dev || entry.devOptional) continue;
  if (entry.optional && !existsSync(join(root, path, "package.json"))) continue;
  const { dir, manifest } = installed(path);
  packages.push({ manifest, text: licenseText(dir, manifest) });
}
// Code-unit order, not the locale's, so every machine writes the same file.
const key = ({ manifest }) => `${manifest.name}@${manifest.version}`;
packages.sort((a, b) => (key(a) < key(b) ? -1 : key(a) > key(b) ? 1 : 0));

const vite = installed("node_modules/vite");
const viteLicense = readFileSync(join(vite.dir, "LICENSE.md"), "utf8");
const esbuild = installed("node_modules/esbuild");
const affectui = readFileSync(join(root, "src", "vendor", "affectui", "LICENSE"), "utf8");
const hugeicons = readFileSync(
  join(root, "src", "vendor", "affectui", "LICENSE-hugeicons"),
  "utf8",
);

const parts = [
  "Third-party notices for the rag-crucible dashboard's build\n\n" +
    "The files in this directory are built from the rag-crucible dashboard\n" +
    "(MIT, the repository's LICENSE) and hold code from the software below:\n" +
    "the packages the dashboard's dependencies install, which may include some\n" +
    "whose code the build does not hold; the code its build tools write into\n" +
    "the page's script; and the affectUI parts vendored in its source, with\n" +
    "the Hugeicons Free glyphs they draw.\n",
  ...packages.map(({ manifest, text }) =>
    section(`${manifest.name} ${manifest.version} (${licenseName(manifest)})`, text),
  ),
  section(
    `vite ${vite.manifest.version} (${licenseName(vite.manifest)}): its module preload polyfill`,
    viteLicense.split(VITE_BUNDLED)[0].trim(),
  ),
  section(
    `@rollup/plugin-commonjs, bundled in vite ${vite.manifest.version}: its interop helpers`,
    viteSection(viteLicense, "## @rollup/plugin-commonjs"),
  ),
  section(
    `esbuild ${esbuild.manifest.version} (${licenseName(esbuild.manifest)}): its helpers`,
    licenseText(esbuild.dir, esbuild.manifest),
  ),
  section("affectUI parts, vendored in the dashboard's src/vendor/affectui/ (MIT)", affectui.trim()),
  section(
    "Hugeicons Free (MIT): the two glyphs the vendored affectUI parts draw inline",
    hugeicons.trim(),
  ),
];
writeFileSync(join(outDir, NAME), parts.join("\n"));
console.log(`notices: wrote ${NAME}: ${packages.length} packages, 3 build tools, affectUI, Hugeicons`);
