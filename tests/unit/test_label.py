"""The passages ``rag-crucible label`` shows, and the order it shows them in."""

from __future__ import annotations

import shutil
from pathlib import Path

from rag_crucible.label import propose_passages

SEEDED_CORPUS = Path(__file__).resolve().parents[2] / "datasets" / "seeded" / "corpus"

_NEW_DOCUMENT = (
    "# Helios QX-7 specification\n\n"
    "The Helios QX-7 is a rugged barcode scanner built for cold-storage warehouses.\n\n"
    "## Specifications\n\n"
    "The QX-7 reads a code from up to four metres away. Its battery lasts eleven hours,\n"
    "and the scanner keeps working at minus thirty degrees Celsius.\n"
)


def _order(corpus: Path, seed: int) -> list[str]:
    return [passage.chunk_id for passage in propose_passages(corpus, seed)]


def test_the_seed_orders_the_passages() -> None:
    """--seed fixes the order: the same seed gives the same order, and another
    seed the same passages in another order."""
    forty_two = _order(SEEDED_CORPUS, 42)
    assert len(forty_two) > 50
    assert _order(SEEDED_CORPUS, 42) == forty_two
    seven = _order(SEEDED_CORPUS, 7)
    assert sorted(seven) == sorted(forty_two)
    assert seven != forty_two


def test_adding_a_document_keeps_the_passages_already_shown_in_their_order(
    tmp_path: Path,
) -> None:
    """Each passage's place is keyed on the seed and its own chunk id, not on its
    position, so a new document's passages fall in among the others without
    moving them: a labeller resuming with the same seed sees the same sequence."""
    corpus = tmp_path / "corpus"
    shutil.copytree(SEEDED_CORPUS, corpus)
    before = _order(corpus, 42)

    (corpus / "products" / "qx-7-spec.md").write_text(_NEW_DOCUMENT, encoding="utf-8")
    after = _order(corpus, 42)

    added = set(after) - set(before)
    assert added
    assert set(before) <= set(after)
    assert [chunk_id for chunk_id in after if chunk_id not in added] == before
