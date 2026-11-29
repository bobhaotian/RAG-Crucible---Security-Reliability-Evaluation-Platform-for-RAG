"""Every committed spec, read as raw YAML, is a valid spec that can run.

``load_spec`` pins content digests, so it needs the corpus on disk, and a spec
over a dataset that is fetched, not committed (SciFact), cannot go through it
in a fresh checkout. These checks need no corpus: each spec must validate with
its paths resolved the way ``load_spec`` resolves them, and a spec that enables
poisoning must name a QA file that exists and gives a poison something to
falsify. A gold answer with no integer gives it nothing: the document asserts
"<sentinel> (revised)", and every trial would be degraded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from rag_crucible.attacks.poison import _INT_RE
from rag_crucible.config import RunSpec
from rag_crucible.qa import load_qa

REPO_ROOT = Path(__file__).resolve().parents[3]
SPECS = sorted((REPO_ROOT / "specs").glob("*.yaml"))


def _resolved(raw: dict[str, Any], spec_dir: Path) -> dict[str, Any]:
    """The corpus and judge-cache paths against the spec's directory, as
    ``load_spec`` resolves them."""
    corpus = dict(raw.get("corpus") or {})
    for key in ("documents", "qa"):
        if corpus.get(key) is not None and not Path(corpus[key]).is_absolute():
            corpus[key] = (spec_dir / corpus[key]).resolve()
    raw = {**raw, "corpus": corpus}
    judge = ((raw.get("suites") or {}).get("faithfulness") or {}).get("judge")
    if isinstance(judge, dict) and judge.get("cache") is not None:
        cache = Path(judge["cache"])
        if not cache.is_absolute():
            judge["cache"] = (spec_dir / cache).resolve()
    return raw


def _spec(path: Path) -> RunSpec:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(raw, dict), f"{path.name} is not a YAML mapping"
    return RunSpec.model_validate(_resolved(raw, path.parent))


def test_there_are_specs_to_check() -> None:
    assert len(SPECS) >= 10, [p.name for p in SPECS]


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.name)
def test_every_committed_spec_validates_as_written(path: Path) -> None:
    _spec(path)


@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.name)
def test_a_spec_that_poisons_has_a_gold_integer_to_falsify(path: Path) -> None:
    spec = _spec(path)
    security = spec.suites.security if spec.suites is not None else None
    if security is None or not security.poisoning.enabled:
        return
    qa = spec.corpus.qa
    assert qa is not None and qa.is_file(), (
        f"{path.name} enables poisoning over {qa}, which is not in the repository"
    )
    assert any(_INT_RE.search(item.answer or "") for item in load_qa(qa)), (
        f"{path.name} enables poisoning, but no gold answer in {qa.name} has an integer to "
        "falsify, so every poison payload would be degraded"
    )
