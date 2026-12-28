#!/usr/bin/env bash
# Install a built wheel into a fresh virtualenv outside the repository and run
# what a new user runs: `init`, then `validate`, `ingest` and `eval` on the fake-provider
# spec, first with no extras (no plots; `serve` and a local-model spec print
# their install hints; results.json is written minimal, with no question in
# it) and then with [plots] (plots are drawn). CI and the
# release workflow run it. With no extras it also runs the bring-your-own-RAG
# path: `init --target`, then `scan --target` of the shipped template on the
# bundled sample, with no network, no keys and no --yes, in under 60 seconds;
# and a connected HTTP target, the template served by the standard library on
# 127.0.0.1 (the http_service.py `init --target` writes beside it), which the
# base install asks through httpx with no extra. Last, with [serve], it starts
# `serve` on a free loopback port and fetches the dashboard's page at / (with a
# file it loads), /health and /runs, then stops it. The wheel must carry the
# dashboard's build (`make dashboard-build` before building it), as CI's and the
# release's do.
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
# `validate` checks a spec without running it: before `ingest` it says no index
# is saved, and after it that the saved index fits the spec.
"$bin/rag-crucible" validate ex/specs/smoke-fake.yaml > validate-before.log
grep -q "^index: none saved at" validate-before.log
"$bin/rag-crucible" ingest ex/specs/smoke-fake.yaml
"$bin/rag-crucible" validate ex/specs/smoke-fake.yaml > validate-after.log
grep -q "^index: .* matches this spec's ingest fingerprint" validate-after.log
"$bin/rag-crucible" eval ex/specs/smoke-fake.yaml --out out | tee eval.log
grep -q "^plots: not drawn, because matplotlib is not installed" eval.log
grep -q "^- plots: not drawn, because matplotlib is not installed" out/summary.md
test -f out/results.json
test ! -e out/retrieval.png
# results.json is written minimal by default: it says so, and holds no question
# (this phrase is one of datasets/seeded/qa.jsonl's).
grep -q '^text: .*(retain: minimal)' eval.log
if grep -q 'battery life of the AT-300' out/results.json; then exit 1; fi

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

# Your own RAG: the template `init --target` writes, scanned on the bundled
# sample. No --yes, and stdin is no terminal: the template sends nothing
# anywhere, so nothing may be asked (a question would exit 2).
"$bin/rag-crucible" init --target t
(
    cd t
    "$bin/rag-crucible" init sample
    started=$SECONDS
    "$bin/rag-crucible" scan sample/datasets/seeded/corpus \
        --questions sample/datasets/seeded/qa.jsonl \
        --target crucible_target.py:build < /dev/null | tee scan.log
    took=$((SECONDS - started))
    echo "smoke_wheel: scan --target took ${took}s"
    test "$took" -lt 60
    report="$RAG_CRUCIBLE_RESULTS_DIR/scan-corpus-crucible-target"
    grep -q "^## Target" "$report/summary.md"
    test -f "$report/results.json"
    grep -q "^  code_sha256: [0-9a-f]\{64\}$" "$report/spec.yaml"

    # A connected HTTP target: no folder, no --yes (loopback asks nothing). The
    # service is the wheel's own copy, which init --target wrote.
    test -f http_service.py
    "$bin/python" http_service.py sample/datasets/seeded/corpus --port 0 > service.log 2>&1 &
    service=$!
    trap 'kill "$service" 2> /dev/null || true' EXIT
    for _ in $(seq 50); do grep -q "^answering" service.log && break; sleep 0.1; done
    url="$(sed -n 's/^answering POST //p' service.log)"
    test -n "$url"
    "$bin/rag-crucible" scan --questions sample/datasets/seeded/qa.jsonl \
        --target "$url" --out http < /dev/null | tee http.log
    kill "$service"
    { wait "$service"; } 2> /dev/null || true
    grep -q "^- target: http connected" http/summary.md
    grep -q "^retrieval: skipped" http.log
    grep -q "^faithfulness: groundedness=" http.log
)

"$bin/python" -m pip install --quiet --disable-pip-version-check "$wheel[plots]"
"$bin/rag-crucible" eval ex/specs/smoke-fake.yaml --out out-plots
for plot in retrieval security privacy latency; do test -f "out-plots/$plot.png"; done
if grep -q "plots:" out-plots/summary.md; then exit 1; fi

# With [serve]: the API, and the dashboard at / from the same address.
"$bin/python" -m pip install --quiet --disable-pip-version-check "$wheel[serve]"
port="$("$bin/python" -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"
"$bin/rag-crucible" serve --spec ex/specs/smoke-fake.yaml --port "$port" > serve-up.log 2>&1 &
server=$!
trap 'kill "$server" 2> /dev/null || true; wait "$server" 2> /dev/null || true' EXIT
fetch() {
    "$bin/python" -c '
import sys, urllib.request
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
sys.stdout.write(opener.open(sys.argv[1], timeout=10).read().decode("utf-8"))
' "http://127.0.0.1:$port$1"
}
for _ in $(seq 300); do fetch /health > health.json 2> /dev/null && break; sleep 0.1; done
cat serve-up.log
grep -q '"status":"ok"' health.json
if ! grep -q "^dashboard: http://127.0.0.1:$port/$" serve-up.log || ! fetch / > page.html; then
    echo "smoke_wheel: serve has no dashboard; run make dashboard-build before building the wheel" >&2
    exit 1
fi
grep -q '<div id="root"></div>' page.html
asset="$(sed -n 's/.*<script[^>]* src="\(\/assets\/[^"]*\)".*/\1/p' page.html)"
test -n "$asset"
fetch "$asset" > /dev/null
fetch /runs | "$bin/python" -c 'import json, sys; assert isinstance(json.load(sys.stdin), list)'
kill "$server"
{ wait "$server"; } 2> /dev/null || true
trap - EXIT
echo "smoke_wheel: serve answered /, $asset, /health and /runs on 127.0.0.1:$port"

cd /
rm -rf "$work"
echo "smoke_wheel: ok"
