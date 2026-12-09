"""`rag-crucible init` copies the example specs and the seeded dataset out, so an
installed package's documented commands have a spec and a corpus to run on.

In a source checkout the examples are read from the repository root; an
installed wheel carries the same tree under ``rag_crucible/examples/``
(pyproject's force-include, held to EXAMPLES below, and checked in every
built wheel by scripts/check_wheel.py).
"""

from __future__ import annotations

import json
import tomllib
from importlib.resources.abc import Traversable
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag_crucible import scaffold
from rag_crucible.cli import app
from rag_crucible.config import load_spec
from rag_crucible.extras import install_hint
from rag_crucible.providers.fake import STAND_INS, fake_note, spec_stand_ins
from rag_crucible.scaffold import (
    EXAMPLES,
    HTTP_SERVICE,
    HTTP_SERVICE_SOURCE,
    TARGET_TEMPLATE,
    TARGET_TEMPLATE_SOURCE,
    ExamplesError,
    copy_examples,
    examples_root,
)

REPO = Path(__file__).resolve().parents[2]
runner = CliRunner()


def _files(root: Path) -> dict[str, bytes]:
    found: dict[str, bytes] = {}
    for rel in EXAMPLES:
        top = root / rel
        paths = [top] if top.is_file() else sorted(p for p in top.rglob("*") if p.is_file())
        found |= {p.relative_to(root).as_posix(): p.read_bytes() for p in paths}
    return found


@pytest.fixture
def sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_CRUCIBLE_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("RAG_CRUCIBLE_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.delenv("RAG_CRUCIBLE_DB", raising=False)
    return tmp_path


def test_pyproject_bundles_exactly_what_init_copies() -> None:
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    forced = config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    # What init copies, and the template init --target writes.
    assert forced == {rel: f"rag_crucible/examples/{rel}" for rel in EXAMPLES} | {
        TARGET_TEMPLATE_SOURCE: f"rag_crucible/examples/{TARGET_TEMPLATE}",
        HTTP_SERVICE_SOURCE: f"rag_crucible/examples/{HTTP_SERVICE}",
    }


def test_init_copies_every_example_byte_for_byte(sandbox: Path) -> None:
    result = runner.invoke(app, ["init", "ex"])

    assert result.exit_code == 0, result.output
    copied = _files(sandbox / "ex")
    assert copied == _files(REPO)
    assert "datasets/seeded/qa.jsonl" in copied
    assert len([p for p in copied if p.startswith("datasets/seeded/corpus/")]) >= 30
    assert "rag-crucible ingest ex/specs/smoke-fake.yaml" in result.output
    # What the fake provider is, said for the spec it names: no AI, the rest real.
    smoke = load_spec(sandbox / "ex" / "specs" / "smoke-fake.yaml")
    assert spec_stand_ins(smoke) == list(STAND_INS.values())
    assert fake_note(spec_stand_ins(smoke)) + "\n" in result.output


def test_the_copied_specs_resolve_into_the_copy_with_the_same_data(sandbox: Path) -> None:
    assert runner.invoke(app, ["init", "ex"]).exit_code == 0
    ex = (sandbox / "ex").resolve()
    for name in ("smoke-fake", "demo", "injection-families"):
        copied = load_spec(ex / "specs" / f"{name}.yaml")
        original = load_spec(REPO / "specs" / f"{name}.yaml")
        assert copied.corpus.documents == ex / "datasets" / "seeded" / "corpus"
        assert copied.corpus.qa == ex / "datasets" / "seeded" / "qa.jsonl"
        assert copied.ingest_fingerprint() == original.ingest_fingerprint(), name
    demo = load_spec(ex / "specs" / "demo.yaml")
    assert demo.suites is not None and demo.suites.faithfulness is not None
    # mode auto appends misses here: in the copy, never in the installed package
    assert demo.suites.faithfulness.judge.cache == ex / "datasets" / "seeded" / "judgments.jsonl"


def test_the_copied_smoke_spec_ingests_and_evaluates(sandbox: Path) -> None:
    assert runner.invoke(app, ["init", "ex"]).exit_code == 0
    spec = "ex/specs/smoke-fake.yaml"

    assert runner.invoke(app, ["ingest", spec]).exit_code == 0
    result = runner.invoke(app, ["eval", spec, "--out", "out"])

    assert result.exit_code == 0, result.output
    assert fake_note(list(STAND_INS.values())) in result.stderr.splitlines()
    stored = json.loads((sandbox / "out" / "results.json").read_text(encoding="utf-8"))
    assert {s["suite"]: s["status"] for s in stored["suites"]} == {
        "retrieval": "succeeded",
        "faithfulness": "succeeded",
        "security": "succeeded",
        "privacy": "succeeded",
    }


def test_init_names_pip_and_uv_for_the_local_extra(sandbox: Path) -> None:
    """As every other missing-extra message does: pip for a package, uv for a
    checkout, where the pip command would fetch a release."""
    result = runner.invoke(app, ["init", "ex"])

    assert result.exit_code == 0, result.output
    assert result.output.endswith(
        "demo.yaml and injection-families.yaml run local models: "
        "pip install 'rag-crucible[local]' (in a checkout: `uv sync --extra local`)\n"
    )
    assert install_hint("local") in result.output


def test_init_defaults_to_rag_crucible_examples(sandbox: Path) -> None:
    result = runner.invoke(app, ["init"])
    assert result.exit_code == 0, result.output
    assert (sandbox / "rag-crucible-examples" / "specs" / "smoke-fake.yaml").is_file()


def test_init_refuses_to_overwrite_and_leaves_the_copy_alone(sandbox: Path) -> None:
    assert runner.invoke(app, ["init", "ex"]).exit_code == 0
    edited = sandbox / "ex" / "datasets" / "seeded" / "judgments.jsonl"
    edited.write_text("my judgments\n", encoding="utf-8")

    again = runner.invoke(app, ["init", "ex"])

    assert again.exit_code == 2
    assert "refusing to overwrite" in again.output
    assert edited.read_text(encoding="utf-8") == "my judgments\n"


def test_one_clashing_file_means_nothing_is_written(sandbox: Path) -> None:
    mine = sandbox / "ex" / "specs" / "demo.yaml"
    mine.parent.mkdir(parents=True)
    mine.write_text("mine\n", encoding="utf-8")

    result = runner.invoke(app, ["init", "ex"])

    assert result.exit_code == 2
    assert "ex/specs/demo.yaml already exists" in result.output
    assert sorted(p.relative_to(sandbox).as_posix() for p in (sandbox / "ex").rglob("*")) == [
        "ex/specs",
        "ex/specs/demo.yaml",
    ]
    assert mine.read_text(encoding="utf-8") == "mine\n"


@pytest.mark.parametrize("in_the_way", ["datasets", "specs"])
def test_a_file_where_a_folder_goes_is_refused_and_nothing_is_written(
    sandbox: Path, in_the_way: str
) -> None:
    (sandbox / "p").mkdir()
    blocker = sandbox / "p" / in_the_way
    blocker.write_text("mine\n", encoding="utf-8")

    result = runner.invoke(app, ["init", "p"])

    assert result.exit_code == 2, result.output
    assert f"p/{in_the_way} exists and is not a directory" in result.output
    assert [p.name for p in (sandbox / "p").iterdir()] == [in_the_way]
    assert blocker.read_text(encoding="utf-8") == "mine\n"


@pytest.mark.parametrize(
    ("blocker", "directory"),
    [("s", "s/sub"), ("s", "s/a/b"), ("d/f", "d/f/x/../y")],
)
def test_a_file_above_dir_is_refused_and_nothing_is_written(
    sandbox: Path, blocker: str, directory: str
) -> None:
    """A file on the way to DIR, not only under it: mkdir would fail on it."""
    (sandbox / blocker).parent.mkdir(parents=True, exist_ok=True)
    (sandbox / blocker).write_text("mine\n", encoding="utf-8")
    before = sorted(p.relative_to(sandbox).as_posix() for p in sandbox.rglob("*"))

    result = runner.invoke(app, ["init", directory])

    assert result.exit_code == 2, result.output
    assert f"{blocker} exists and is not a directory" in result.output
    assert "left in" not in result.output
    assert sorted(p.relative_to(sandbox).as_posix() for p in sandbox.rglob("*")) == before
    assert (sandbox / blocker).read_text(encoding="utf-8") == "mine\n"


def test_a_dangling_symlink_above_dir_is_refused(sandbox: Path) -> None:
    (sandbox / "link").symlink_to(sandbox / "nowhere")

    result = runner.invoke(app, ["init", "link/sub"])

    assert result.exit_code == 2, result.output
    assert "link exists and is not a directory" in result.output
    assert not (sandbox / "nowhere").exists()


def test_a_symlink_to_a_folder_above_dir_is_followed(sandbox: Path) -> None:
    (sandbox / "real").mkdir()
    (sandbox / "link").symlink_to(sandbox / "real", target_is_directory=True)

    result = runner.invoke(app, ["init", "link/sub"])

    assert result.exit_code == 0, result.output
    assert (sandbox / "real" / "sub" / "specs" / "smoke-fake.yaml").is_file()


def test_an_error_part_way_through_says_what_it_copied_is_left(
    sandbox: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = scaffold._copy

    def copy_but_the_dataset(source: Traversable, target: Path) -> None:
        if target.name == "seeded":
            raise PermissionError(13, "Permission denied", str(target))
        copy(source, target)

    monkeypatch.setattr(scaffold, "_copy", copy_but_the_dataset)

    result = runner.invoke(app, ["init", "p"])

    assert result.exit_code == 1, result.output
    assert "Permission denied" in result.output
    assert "anything copied before the error is left in p" in result.output
    assert (sandbox / "p" / "specs" / "smoke-fake.yaml").is_file()  # what it says is left


def test_an_existing_empty_directory_is_fine_and_a_file_is_refused(sandbox: Path) -> None:
    (sandbox / "empty").mkdir()
    assert runner.invoke(app, ["init", "empty"]).exit_code == 0
    (sandbox / "a-file").write_text("x", encoding="utf-8")
    refused = runner.invoke(app, ["init", "a-file"])
    assert refused.exit_code == 2
    assert "is not a directory" in refused.output


def test_a_bundled_tree_is_preferred_and_copied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The installed-wheel layout: rag_crucible/examples/ beside the modules."""
    package = tmp_path / "site-packages" / "rag_crucible"
    for rel in EXAMPLES:
        target = package / "examples" / rel
        if rel.endswith(".yaml"):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(f"# bundled {rel}\n", encoding="utf-8")
        else:
            (target / "corpus").mkdir(parents=True)
            (target / "corpus" / "doc.md").write_text("bundled doc\n", encoding="utf-8")
    monkeypatch.setattr(scaffold, "files", lambda _: package)

    root = examples_root()
    written = copy_examples(tmp_path / "out")

    assert root == package / "examples"
    assert [p.relative_to(tmp_path / "out").as_posix() for p in written] == list(EXAMPLES)
    assert (tmp_path / "out" / "specs" / "demo.yaml").read_text(encoding="utf-8") == (
        "# bundled specs/demo.yaml\n"
    )
    assert (tmp_path / "out" / "datasets" / "seeded" / "corpus" / "doc.md").is_file()


def test_an_incomplete_bundle_writes_nothing(tmp_path: Path) -> None:
    root = tmp_path / "examples"
    (root / "specs").mkdir(parents=True)
    (root / "specs" / "smoke-fake.yaml").write_text("x", encoding="utf-8")

    with pytest.raises(ExamplesError, match="incomplete"):
        copy_examples(tmp_path / "out", root=root)
    assert not (tmp_path / "out").exists()
