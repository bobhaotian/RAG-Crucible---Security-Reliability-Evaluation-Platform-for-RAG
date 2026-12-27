"""Measure ingest + retrieval-only eval wall time and peak memory by corpus size.

Generates a synthetic corpus (one fact per document) and a small QA set, then
runs `ingest` and a retrieval-only `eval` with the fake provider (no model, no
API key) so the numbers reflect rag-crucible's own cost, not a model's.

The numbers this script prints are the ones the README's corpus-scale table
reports. Re-run them on your machine; do not treat them as a claim about a size
not measured.

Usage:
    uv run python scripts/measure_corpus_scale.py --sizes 1000 5000 20000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import resource
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from rag_crucible.config import load_spec  # noqa: E402
from rag_crucible.eval import run_eval  # noqa: E402
from rag_crucible.index import open_saved_index  # noqa: E402
from rag_crucible.ingest import build_index  # noqa: E402
from rag_crucible.paths import index_dir_for  # noqa: E402
from rag_crucible.runner import new_run_id  # noqa: E402


def _peak_rss_mib() -> float:
    # ru_maxrss is kibibytes on Linux, bytes on macOS.
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024 * 1024)
    return rss / 1024


def _make_corpus(root: Path, n_docs: int, qa_count: int) -> None:
    corpus = root / "corpus"
    corpus.mkdir(parents=True)
    # One short document per "chunk" so the fixed chunker (350 tokens) yields
    # ~one chunk per document and the chunk count tracks the requested size.
    for i in range(n_docs):
        fact = f"The Helios benchmark widget {i} has calibration code W-{i:06d}."
        (corpus / f"doc-{i:06d}.md").write_text(
            f"# Widget {i}\n\n{fact}\n", encoding="utf-8"
        )
    qa_path = root / "qa.jsonl"
    # A handful of gold-labeled questions so retrieval eval has something to score.
    # The gold_fact appears verbatim in exactly one document (the label scheme).
    n_qa = min(qa_count, n_docs)
    with qa_path.open("w", encoding="utf-8") as fh:
        for i in range(n_qa):
            row = {
                "qid": f"q{i + 1:03d}",
                "question": f"What is the calibration code for benchmark widget {i}?",
                "answer": f"W-{i:06d}",
                "gold_doc": f"doc-{i:06d}.md",
                "gold_fact": f"The Helios benchmark widget {i} has calibration code W-{i:06d}.",
            }
            fh.write(json.dumps(row) + "\n")


def _write_spec(root: Path) -> Path:
    spec = {
        "name": "scale-measure",
        "seed": 42,
        "corpus": {"documents": "./corpus", "qa": "./qa.jsonl"},
        "ingest": {
            "filters": [],
            "chunker": {"type": "fixed", "size_tokens": 350, "overlap_tokens": 0},
        },
        "index": {"store": "faiss", "metric": "cosine"},
        "pipeline": {
            "embedder": {"provider": "fake", "model": "hash-64"},
            "retriever": {"k": 20},
            "reranker": {"provider": "fake", "model": "overlap", "enabled": False, "top_n": 5},
            "generator": {"provider": "fake", "model": "extractive", "temperature": 0.0, "max_tokens": 256},
        },
        "suites": {"retrieval": {"k_values": [1, 5, 10], "rerank_lift": False}},
    }
    path = root / "spec.yaml"
    # JSON is valid YAML, so no PyYAML writer needed.
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


async def _measure_one(n_docs: int, qa_count: int) -> dict[str, object]:
    work = Path(tempfile.mkdtemp(prefix="rag-crucible-scale-"))
    try:
        _make_corpus(work, n_docs, qa_count)
        spec_path = _write_spec(work)
        spec = load_spec(spec_path)

        index_dir = work / "index"
        t0 = time.perf_counter()
        report = await build_index(spec, index_dir)
        ingest_s = time.perf_counter() - t0
        ingest_rss = _peak_rss_mib()

        index, _meta = open_saved_index(index_dir)
        out = work / "out"
        out.mkdir()
        t1 = time.perf_counter()
        await run_eval(spec, index, run_id=new_run_id(), ingestion=report)
        eval_s = time.perf_counter() - t1
        eval_rss = _peak_rss_mib()

        return {
            "docs": n_docs,
            "chunks": report.chunks,
            "ingest_s": round(ingest_s, 2),
            "eval_s": round(eval_s, 2),
            "peak_rss_mib": round(max(ingest_rss, eval_rss), 1),
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[1000, 5000, 20000],
        help="Corpus sizes in documents (≈ chunks with the fixed chunker).",
    )
    parser.add_argument("--qa-count", type=int, default=20, help="Number of QA questions to generate.")
    args = parser.parse_args(argv)

    rows = []
    for n in args.sizes:
        row = asyncio.run(_measure_one(n, args.qa_count))
        rows.append(row)
        print(
            f"docs={row['docs']} chunks={row['chunks']} "
            f"ingest={row['ingest_s']}s eval={row['eval_s']}s peak_rss={row['peak_rss_mib']}MiB",
            flush=True,
        )

    print()
    print("| docs | chunks indexed | ingest wall time | retrieval-only eval wall time | peak RSS (process) |")
    print("|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['docs']} | {r['chunks']} | {r['ingest_s']} s | {r['eval_s']} s | {r['peak_rss_mib']} MiB |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
