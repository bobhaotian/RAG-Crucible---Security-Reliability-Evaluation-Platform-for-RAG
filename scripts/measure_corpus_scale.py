"""Measure ingest and a retrieval-only eval by corpus size: wall time and peak memory.

Generates a synthetic corpus (one fact per document, so one chunk each) and a
small question set, then builds the index and runs a retrieval-only eval with
the fake provider (no model, no API key), so the numbers are rag-crucible's own
cost and not a model's.

Each size is measured in its own process. Peak RSS is a process's high-water
mark, so sizes measured in one process would each report the largest so far,
whatever order they ran in.

The corpus-size table in docs/limitations.md is this script's output on the machine named
there. Re-run it on yours: it claims nothing about a size it did not run.
POSIX only (``resource``).

Usage:
    uv run python -m scripts.measure_corpus_scale --sizes 1000 5000 20000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from rag_crucible.config import load_spec
from rag_crucible.eval import run_eval
from rag_crucible.index import open_saved_index
from rag_crucible.ingest import build_index
from rag_crucible.runner import new_run_id

REPO_ROOT = Path(__file__).resolve().parents[1]

Row = dict[str, float | int | None]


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
    # one chunk per document and the chunk count tracks the requested size.
    for i in range(n_docs):
        fact = f"The Helios benchmark widget {i} has calibration code W-{i:06d}."
        (corpus / f"doc-{i:06d}.md").write_text(f"# Widget {i}\n\n{fact}\n", encoding="utf-8")
    # A handful of labelled questions, so the retrieval suite has something to
    # score. Each gold_fact appears verbatim in exactly one document.
    with (root / "qa.jsonl").open("w", encoding="utf-8") as fh:
        for i in range(min(qa_count, n_docs)):
            row = {
                "qid": f"q{i + 1:03d}",
                "question": f"What is the calibration code for benchmark widget {i}?",
                "answer": f"W-{i:06d}",
                "gold_doc": f"doc-{i:06d}.md",
                "gold_fact": f"The Helios benchmark widget {i} has calibration code W-{i:06d}.",
            }
            fh.write(json.dumps(row) + "\n")


def _write_spec(root: Path) -> Path:
    fake = {"provider": "fake"}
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
            "embedder": {**fake, "model": "hash-64"},
            "retriever": {"k": 20},
            "reranker": {**fake, "model": "overlap", "enabled": False, "top_n": 5},
            "generator": {**fake, "model": "extractive", "temperature": 0.0, "max_tokens": 256},
        },
        "suites": {"retrieval": {"k_values": [1, 5, 10], "rerank_lift": False}},
    }
    path = root / "spec.yaml"
    path.write_text(json.dumps(spec), encoding="utf-8")  # JSON is YAML
    return path


async def measure_one(n_docs: int, qa_count: int) -> Row:
    """Build the index for ``n_docs`` one-chunk documents and run a
    retrieval-only eval on it, in this process. ``peak_rss_mib`` is this
    process's high-water mark, so it means one size only in a fresh process
    (``measure`` starts one per size)."""
    work = Path(tempfile.mkdtemp(prefix="rag-crucible-scale-"))
    try:
        _make_corpus(work, n_docs, qa_count)
        spec = load_spec(_write_spec(work))

        index_dir = work / "index"
        started = time.perf_counter()
        report = await build_index(spec, index_dir)
        ingest_s = time.perf_counter() - started

        index, _meta = open_saved_index(index_dir)
        started = time.perf_counter()
        await run_eval(spec, index, run_id=new_run_id(), ingestion=report)
        eval_s = time.perf_counter() - started

        return {
            "docs": n_docs,
            "chunks": report.chunks,
            "ingest_s": round(ingest_s, 2),
            "eval_s": round(eval_s, 2),
            "peak_rss_mib": round(_peak_rss_mib(), 1),
        }
    finally:
        shutil.rmtree(work, ignore_errors=True)


def measure(sizes: list[int], qa_count: int) -> list[Row]:
    """One row per size, each measured in a process of its own."""
    rows: list[Row] = []
    for n_docs in sizes:
        command = [sys.executable, "-m", "scripts.measure_corpus_scale"]
        command += ["--one", str(n_docs), "--qa-count", str(qa_count)]
        child = subprocess.run(
            command,
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        row: Row = json.loads(child.stdout.splitlines()[-1])
        rows.append(row)
        print(
            f"docs={row['docs']} chunks={row['chunks']} ingest={row['ingest_s']}s "
            f"eval={row['eval_s']}s peak_rss={row['peak_rss_mib']}MiB",
            flush=True,
        )
    return rows


def table(rows: list[Row]) -> list[str]:
    """The docs' table, as Markdown lines."""
    lines = [
        "| docs | chunks indexed | ingest wall time | retrieval-only eval wall time "
        "| peak RSS (process) |",
        "|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {r['docs']} | {r['chunks']} | {r['ingest_s']} s | {r['eval_s']} s "
        f"| {r['peak_rss_mib']} MiB |"
        for r in rows
    ]
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[1000, 5000, 20000],
        help="Corpus sizes in documents (one chunk each with the fixed chunker).",
    )
    parser.add_argument("--qa-count", type=int, default=20, help="Questions to generate.")
    parser.add_argument("--one", type=int, help=argparse.SUPPRESS)  # a size, in this process
    args = parser.parse_args(argv)

    if args.one is not None:
        print(json.dumps(asyncio.run(measure_one(args.one, args.qa_count))))
        return 0
    rows = measure(args.sizes, args.qa_count)
    print()
    print("\n".join(table(rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
