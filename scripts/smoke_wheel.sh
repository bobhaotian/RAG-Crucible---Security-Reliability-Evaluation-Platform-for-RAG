#!/usr/bin/env bash
# Install a built wheel into a fresh virtualenv outside the repository and run
# what a new user runs: `init`, then `ingest` and `eval` on the fake-provider
# spec, first with no extras (no plots; `serve` and a local-model spec print
# their install hints) and then with [plots] (plots are drawn). CI and the
# release workflow run it.
#
# Usage: scripts/smoke_wheel.sh dist/rag_crucible-*.whl
# PYTHON picks the interpreter for the virtualenv (default: python3). The work
# directory, under $TMPDIR, is removed on success and kept on failure.
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "usage: $0 WHEEL" >&2
    exit 2
fi
wheel="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
work="$(mktemp -d "${TMPDIR:-/tmp}/rag-crucible-smoke.XXXXXX")"
echo "smoke_wheel: working in $work"
"${PYTHON:-python3}" -m venv "$work/venv"
bin="$work/venv/bin"
"$bin/python" -m pip install --quiet --disable-pip-version-check "$wheel"

cd "$work"
export RAG_CRUCIBLE_ARTIFACTS_DIR="$work/artifacts" RAG_CRUCIBLE_RESULTS_DIR="$work/results"
unset RAG_CRUCIBLE_DB

"$bin/rag-crucible" init ex
"$bin/rag-crucible" ingest ex/specs/smoke-fake.yaml
"$bin/rag-crucible" eval ex/specs/smoke-fake.yaml --out out | tee eval.log
grep -q "^plots: not drawn, because matplotlib is not installed" eval.log
grep -q "^- plots: not drawn, because matplotlib is not installed" out/summary.md
test -f out/results.json
test ! -e out/retrieval.png

# Without [serve], `serve` must exit 2 with the hint at once, never start.
limit=""
if command -v timeout > /dev/null; then limit="timeout 60"; fi
status=0
$limit "$bin/rag-crucible" serve 2> serve.log || status=$?
cat serve.log
test "$status" -eq 2
grep -q "pip install 'rag-crucible\[serve\]'" serve.log

# Without [local], a local-model spec must stop with the pip command.
status=0
"$bin/rag-crucible" ingest ex/specs/demo.yaml 2> local.log || status=$?
cat local.log
test "$status" -eq 1
grep -q "pip install 'rag-crucible\[local\]'" local.log

"$bin/python" -m pip install --quiet --disable-pip-version-check "$wheel[plots]"
"$bin/rag-crucible" eval ex/specs/smoke-fake.yaml --out out-plots
for plot in retrieval security privacy latency; do test -f "out-plots/$plot.png"; done
if grep -q "plots:" out-plots/summary.md; then exit 1; fi

cd /
rm -rf "$work"
echo "smoke_wheel: ok"
