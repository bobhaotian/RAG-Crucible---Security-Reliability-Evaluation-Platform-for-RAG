"""scripts/measure_corpus_scale.py measures what the table in docs/limitations.md says.

The numbers are a machine's, so no test holds one. These hold the shape: one
chunk per generated document, both phases timed, and one row per size, each
from a process of its own.
"""

from __future__ import annotations

from scripts import measure_corpus_scale as scale


async def test_one_size_indexes_one_chunk_per_document() -> None:
    row = await scale.measure_one(30, 5)

    assert row["docs"] == 30
    assert row["chunks"] == 30
    assert isinstance(row["ingest_s"], float) and row["ingest_s"] >= 0
    assert isinstance(row["eval_s"], float) and row["eval_s"] >= 0
    assert isinstance(row["peak_rss_mib"], float) and row["peak_rss_mib"] > 0


def test_each_size_is_measured_in_its_own_process_and_tabled() -> None:
    rows = scale.measure([20, 10], qa_count=3)

    assert [row["docs"] for row in rows] == [20, 10]
    assert [row["chunks"] for row in rows] == [20, 10]
    lines = scale.table(rows)
    assert lines[0].startswith("| docs | chunks indexed |")
    assert len(lines) == 2 + len(rows)
    assert lines[2].startswith("| 20 | 20 | ")
