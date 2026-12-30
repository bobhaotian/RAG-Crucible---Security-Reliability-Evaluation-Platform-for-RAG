"""``RunResults.corpus_digests``: which files a stored run read, as its spec
pinned them, so that the API's response can be held to a baseline (#73)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from rag_crucible.runner import ResultStore

from ...conftest import make_fake_spec


def test_a_stored_run_gives_the_digests_its_spec_was_pinned_to(
    tiny_corpus: Path, tmp_path: Path
) -> None:
    store = ResultStore(tmp_path / "runs.db")
    spec = make_fake_spec(tiny_corpus)
    run_id = store.submit_run(spec)
    pinned = spec.with_content_digests().corpus

    digests = store.get_results(run_id).corpus_digests

    assert pinned.documents_digest is not None
    assert digests == {
        "documents_digest": pinned.documents_digest,
        "qa_digest": pinned.qa_digest,
    }


@pytest.mark.parametrize(
    ("corpus", "digests"),
    [
        ({"documents": "/c"}, {}),  # a spec stored before digests were pinned
        ({"documents": "/c", "documents_digest": "d"}, {"documents_digest": "d"}),
        (
            {"documents_digest": None, "qa_digest": "q"},
            {"documents_digest": None, "qa_digest": "q"},
        ),
        (None, {}),
    ],
)
def test_a_digest_a_spec_did_not_record_is_left_out_and_not_none(
    tiny_corpus: Path, tmp_path: Path, corpus: object, digests: dict[str, str | None]
) -> None:
    """None says the run named no such file; a missing key, that nothing says."""
    path = tmp_path / "runs.db"
    store = ResultStore(path)
    run_id = store.submit_run(make_fake_spec(tiny_corpus))
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE runs SET spec_json = ?", (json.dumps({"corpus": corpus}),))

    assert store.get_results(run_id).corpus_digests == digests
