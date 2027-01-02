"""The pieces of a spec that the docs show can be copied as they stand: each,
laid over the spec that ships, is a valid one. A piece that left out a setting it
needs would send its reader into an error on the first try."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

from rag_crucible.config import load_spec
from rag_crucible.config.models import RunSpec

REPO_ROOT = Path(__file__).resolve().parents[2]
# docs/targets.md has tests of its own (test_targets_doc.py), and docs/DESIGN.md
# says that its example is the original plan's.
PAGES = ("README.md", "docs/ci.md", "docs/providers.md")


def _pieces() -> list[Any]:
    found = []
    for page in PAGES:
        text = (REPO_ROOT / page).read_text(encoding="utf-8")
        for block in re.findall(r"^```yaml\n(.*?)^```", text, re.S | re.M):
            said = yaml.safe_load(block.replace("<your model>", "a-model"))
            if set(said) <= set(RunSpec.model_fields):  # and not a CI workflow
                found.append(pytest.param(said, id=f"{page}-{len(found)}"))
    return found


def _over(base: Any, piece: Any) -> Any:
    if not (isinstance(base, dict) and isinstance(piece, dict)):
        return piece
    return base | {key: _over(base.get(key), value) for key, value in piece.items()}


@pytest.mark.parametrize("piece", _pieces())
def test_a_piece_of_a_spec_on_a_page_is_valid_as_it_stands(piece: Any, tmp_path: Path) -> None:
    spec = yaml.safe_load((REPO_ROOT / "specs" / "smoke-fake.yaml").read_text(encoding="utf-8"))
    spec["corpus"] = {
        name: str((REPO_ROOT / "specs" / path).resolve()) for name, path in spec["corpus"].items()
    }
    if baseline := (piece.get("policy") or {}).get("baseline"):
        its_result = tmp_path / baseline["result"]  # the reader's own, which must exist
        its_result.parent.mkdir(parents=True)
        its_result.write_text("{}", encoding="utf-8")
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump(_over(spec, piece)), encoding="utf-8")
    assert load_spec(path).name == spec["name"]


def test_every_page_has_a_piece() -> None:
    assert {param.id.rpartition("-")[0] for param in _pieces()} == set(PAGES)
