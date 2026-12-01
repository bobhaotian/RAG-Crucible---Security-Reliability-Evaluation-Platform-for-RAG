"""Importing a target (RFC §2.4 as amended by A3) and what identifies its code (§7.6)."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest

from rag_crucible.targets.errors import TargetLoadError
from rag_crucible.targets.importer import (
    MAX_CODE_FILES,
    THIRD_PARTY_HINT,
    CodeFiles,
    code_files,
    code_sha256,
    import_target,
    target_git_state,
)
from rag_crucible.targets.refs import LocatedRef, locate, parse_ref
from rag_crucible.targets.scrub import ERROR_CHARS, Scrubber

REPO = Path(__file__).resolve().parents[3]


@pytest.fixture(autouse=True)
def _isolated_imports(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """Each test's sys.path and bytecode setting are put back, and the modules it
    imported from its tmp_path are forgotten."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    yield
    root = tmp_path.resolve()
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if isinstance(file, str) and Path(file).resolve().is_relative_to(root):
            del sys.modules[name]


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _located(ref: str, base: Path, app_dir: Path | None = None) -> LocatedRef:
    return locate(parse_ref(ref), base_dir=base, app_dir=app_dir or base)


# ------------------------------------------------------------------------------ import


def test_a_file_ref_is_imported_with_its_folder_first_and_siblings_import(tmp_path: Path) -> None:
    folder = tmp_path / "project"
    _write(folder / "t2a_helpers.py", "PREFIX = 'built:'\n")
    _write(
        folder / "t2a_target.py",
        "from t2a_helpers import PREFIX\n\ndef build(documents):\n    return PREFIX\n",
    )
    located = _located("t2a_target.py:build", folder)
    build = import_target(located, app_dir=folder)
    assert build([]) == "built:"
    assert sys.path[0] == str(folder.resolve())
    assert sys.modules["t2a_target"].__file__ == str((folder / "t2a_target.py").resolve())


def test_a_module_ref_is_imported_with_app_dir_first(tmp_path: Path) -> None:
    app = tmp_path / "app"
    _write(app / "t2a_pkg" / "__init__.py", "")
    _write(app / "t2a_pkg" / "rag.py", "def build(documents):\n    return 'module'\n")
    located = _located("t2a_pkg.rag:build", tmp_path, app)
    assert import_target(located, app_dir=app)([]) == "module"
    assert sys.path[0] == str(app.resolve())


def test_no_pycache_is_written_beside_the_target(tmp_path: Path) -> None:
    folder = tmp_path / "project"
    _write(folder / "t2a_sibling.py", "VALUE = 1\n")
    _write(folder / "t2a_nocache.py", "import t2a_sibling\n\ndef build(documents): ...\n")
    assert sys.dont_write_bytecode is False  # the fixture's setting: Python would write it
    import_target(_located("t2a_nocache.py:build", folder), app_dir=folder)
    assert sys.dont_write_bytecode is True
    assert list(folder.rglob("__pycache__")) == []


def test_a_dotted_attribute_is_followed(tmp_path: Path) -> None:
    _write(
        tmp_path / "t2a_dotted.py",
        "class Rag:\n    @staticmethod\n    def build(documents):\n        return 'ok'\n",
    )
    build = import_target(_located("t2a_dotted.py:Rag.build", tmp_path), app_dir=tmp_path)
    assert build([]) == "ok"


def test_a_missing_attribute_is_a_load_error(tmp_path: Path) -> None:
    _write(tmp_path / "t2a_noattr.py", "def other(documents): ...\n")
    with pytest.raises(TargetLoadError, match=r"t2a_noattr\.py has no attribute 'build'"):
        import_target(_located("t2a_noattr.py:build", tmp_path), app_dir=tmp_path)


def test_an_import_that_raises_is_a_load_error(tmp_path: Path) -> None:
    _write(tmp_path / "t2a_raises.py", "raise ValueError('bad config')\n")
    with pytest.raises(TargetLoadError) as caught:
        import_target(_located("t2a_raises.py:build", tmp_path), app_dir=tmp_path)
    assert str(caught.value) == (
        "importing t2a_raises.py:build raised ValueError: bad config (at t2a_raises.py:1)"
    )
    assert "t2a_raises" not in sys.modules
    _write(tmp_path / "t2a_exits.py", "import sys\nsys.exit(3)\n")
    with pytest.raises(TargetLoadError, match=r"raised SystemExit: 3 \(at t2a_exits\.py:2\)$"):
        import_target(_located("t2a_exits.py:build", tmp_path), app_dir=tmp_path)


def test_an_import_error_is_scrubbed_and_cut_keeping_its_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("T2A_SENTINEL_API_KEY", "sk-sentinel-0123456789")
    _write(
        tmp_path / "t2a_secret_import.py",
        "import os\n"
        "raise RuntimeError('401 Unauthorized: invalid key '"
        " + os.environ['T2A_SENTINEL_API_KEY'] + ' ' + 'y' * 900)\n",
    )
    with pytest.raises(TargetLoadError) as caught:
        import_target(_located("t2a_secret_import.py:build", tmp_path), app_dir=tmp_path)
    message = str(caught.value)
    assert "sk-sentinel-0123456789" not in message
    assert message.startswith(
        "importing t2a_secret_import.py:build raised RuntimeError: 401 Unauthorized: "
        "invalid key [redacted T2A_SENTINEL_API_KEY] yyy"
    )
    assert message.endswith("yyy… (at t2a_secret_import.py:2)")
    assert len(message) == ERROR_CHARS
    # Nothing chained to it carries the unscrubbed text into a printed traceback.
    assert caught.value.__suppress_context__ and caught.value.__cause__ is None


def test_a_module_refs_missing_own_module_says_where_to_run_from(tmp_path: Path) -> None:
    project = tmp_path / "project"
    _write(project / "pyproject.toml", "[project]\nname = 'x'\n")
    _write(project / "t2a_own_app" / "__init__.py", "")
    _write(project / "t2a_own_app" / "chain.py", "CHAIN = None\n")
    _write(
        project / "eval" / "t2a_own_target.py",
        "from t2a_own_app.chain import CHAIN\n\ndef build(documents): ...\n",
    )
    located = _located("t2a_own_target:build", project, project / "eval")
    with pytest.raises(TargetLoadError) as caught:
        import_target(located, app_dir=project / "eval")
    assert str(caught.value) == (
        "cannot import t2a_own_target:build: no module named 't2a_own_app', which is "
        f"part of your own code (`t2a_own_app` is in {project.resolve()}); run from the "
        "directory that holds `t2a_own_app`, or name the file: "
        "`--target path/to/t2a_own_target.py:build`"
    )


def test_a_file_refs_missing_own_module_names_the_module_ref_that_imports_it(
    tmp_path: Path,
) -> None:
    # A file ref puts only its own folder on sys.path: running from the project, or
    # naming the file, cannot help, so the message names a module ref that can.
    project = (tmp_path / "project").resolve()
    _write(project / "pyproject.toml", "[project]\nname = 'x'\n")
    _write(project / "t2a_fr_pkg" / "__init__.py", "")
    _write(project / "t2a_fr_pkg" / "util.py", "VALUE = 'imported'\n")
    _write(project / "t2a_fr_app" / "__init__.py", "")
    _write(
        project / "t2a_fr_app" / "t2a_fr_target.py",
        "from t2a_fr_pkg.util import VALUE\n\ndef build(documents):\n    return VALUE\n",
    )
    with pytest.raises(TargetLoadError) as caught:
        import_target(_located("t2a_fr_app/t2a_fr_target.py:build", project), app_dir=project)
    assert str(caught.value) == (
        "cannot import t2a_fr_app/t2a_fr_target.py:build: no module named 't2a_fr_pkg', which "
        f"is part of your own code (`t2a_fr_pkg` is in {project}); a file ref puts only its own "
        "folder on sys.path, so name it as a module instead: "
        "`--target t2a_fr_app.t2a_fr_target:build`, run from that folder (in a spec, that "
        "module ref with `target.app_dir` set to it)"
    )
    # The remedy works.
    located = _located("t2a_fr_app.t2a_fr_target:build", project, project)
    assert import_target(located, app_dir=project)([]) == "imported"


def test_a_file_refs_missing_own_module_in_its_own_folder_says_it_is_not_there(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "t2a_beside" / "__init__.py", "")
    _write(tmp_path / "t2a_beside_target.py", "import t2a_beside.missing\n")
    with pytest.raises(TargetLoadError) as caught:
        import_target(_located("t2a_beside_target.py:build", tmp_path), app_dir=tmp_path)
    assert str(caught.value) == (
        "cannot import t2a_beside_target.py:build: no module named 't2a_beside.missing', which "
        f"is part of your own code (`t2a_beside` is in {tmp_path.resolve()}); that folder is "
        "already on sys.path, so `t2a_beside.missing` itself is missing from it"
    )


def test_a_file_ref_whose_path_is_no_module_name_is_told_to_move_beside_the_module(
    tmp_path: Path,
) -> None:
    project = (tmp_path / "project").resolve()
    _write(project / "pyproject.toml", "[project]\nname = 'x'\n")
    _write(project / "t2a_mv_pkg" / "__init__.py", "")
    _write(project / "my-evals" / "t2a_mv_target.py", "import t2a_mv_pkg\n")
    with pytest.raises(TargetLoadError) as caught:
        import_target(_located("my-evals/t2a_mv_target.py:build", project), app_dir=project)
    assert str(caught.value).endswith(
        "; a file ref puts only its own folder on sys.path, and my-evals/t2a_mv_target.py is "
        "not a module name, so move t2a_mv_target.py into that folder"
    )


def _folder_of_length(base: Path, length: int) -> Path:
    """A folder under ``base`` whose resolved path is ``length`` characters long, in
    parts of at most 100 characters (under the 255 limit). A part adds itself and a
    "/", at least 2 characters, so no folder under ``base`` is one character longer
    than it: each part is sized never to leave that one, and the test is skipped when
    ``base`` is already longer than ``length`` or one character short of it."""
    folder = base.resolve()
    left = length - len(str(folder))
    if left < 0 or left == 1:
        pytest.skip(f"no folder under {folder} ({len(str(folder))} characters) is {length} long")
    while left > 0:
        part = min(100, left - 1)
        if left - (part + 1) == 1:
            part -= 1
        folder /= "p" * part
        left = length - len(str(folder))
    assert len(str(folder)) == length
    return folder


def test_folder_of_length_reaches_every_length_but_one_past_its_base(tmp_path: Path) -> None:
    base = tmp_path.resolve()
    # 102 and 203 left would leave 1 after parts of 100 characters and a "/".
    for left in (0, 2, 3, 100, 101, 102, 103, 202, 203, 300):
        folder = _folder_of_length(tmp_path, len(str(base)) + left)
        assert len(str(folder)) == len(str(base)) + left
        assert folder.is_relative_to(base)
        assert all(len(part) <= 100 for part in folder.relative_to(base).parts)


def test_folder_of_length_skips_when_no_folder_under_its_base_has_that_length(
    tmp_path: Path,
) -> None:
    base = tmp_path.resolve()
    for length in (len(str(base)) - 1, len(str(base)) + 1):
        with pytest.raises(pytest.skip.Exception, match=rf"is {length} long$"):
            _folder_of_length(tmp_path, length)


@pytest.mark.parametrize("absolute", [False, True])
def test_a_long_paths_missing_own_module_keeps_its_folder_and_remedy_within_500(
    tmp_path: Path, absolute: bool
) -> None:
    # The ref, which the user typed, is cut first; the module's name, the folder that
    # holds it and the remedy, which calls it "that folder", are kept whole.
    project = _folder_of_length(tmp_path, 187)
    _write(project / "pyproject.toml", "[project]\nname = 'x'\n")
    _write(project / "t2a_lp_pkg" / "__init__.py", "")
    target = _write(project / "t2a_lp_app" / "t2a_lp_target.py", "import t2a_lp_pkg.missing\n")
    ref = f"{target}:build" if absolute else "t2a_lp_app/t2a_lp_target.py:build"
    with pytest.raises(TargetLoadError) as caught:
        import_target(_located(ref, project), app_dir=project)
    message = str(caught.value)
    assert len(message) <= ERROR_CHARS
    assert message.startswith("cannot import ")
    assert message.endswith(
        ": no module named 't2a_lp_pkg', which is part of your own code "
        f"(`t2a_lp_pkg` is in {project}); a file ref puts only its own folder on sys.path, "
        "so name it as a module instead: `--target t2a_lp_app.t2a_lp_target:build`, run "
        "from that folder (in a spec, that module ref with `target.app_dir` set to it)"
    )


def test_a_long_module_refs_missing_own_module_keeps_its_folder_and_remedy_within_500(
    tmp_path: Path,
) -> None:
    # As for a file ref, the ref is cut first: the module's name, the folder that
    # holds it and where to run from are kept whole.
    project = _folder_of_length(tmp_path, 187)
    _write(project / "pyproject.toml", "[project]\nname = 'x'\n")
    _write(project / "t2a_lm_pkg" / "__init__.py", "")
    app = project / "eval"
    outer, inner = "t2a_lm_" + "p" * 93, "t2a_lm_" + "q" * 93
    _write(app / outer / "__init__.py", "")
    _write(app / outer / inner / "__init__.py", "")
    _write(app / outer / inner / "t2a_lm_target.py", "import t2a_lm_pkg.missing\n")
    ref = f"{outer}.{inner}.t2a_lm_target:build"
    with pytest.raises(TargetLoadError) as caught:
        import_target(_located(ref, project, app), app_dir=app)
    message = str(caught.value)
    assert len(message) == ERROR_CHARS
    assert message.startswith(f"cannot import {outer}.")
    assert message.endswith(
        "…: no module named 't2a_lm_pkg', which is part of your own code "
        f"(`t2a_lm_pkg` is in {project}); run from the directory that holds `t2a_lm_pkg`, "
        "or name the file: `--target path/to/t2a_lm_target.py:build`"
    )


def test_a_long_refs_missing_third_party_module_keeps_its_name(tmp_path: Path) -> None:
    folder = _folder_of_length(tmp_path, 400)
    target = _write(folder / "t2a_lp3.py", "import t2a_lp3_not_installed_anywhere\n")
    with pytest.raises(TargetLoadError) as caught:
        import_target(_located(f"{target}:build", folder), app_dir=folder)
    message = str(caught.value)
    assert len(message) <= ERROR_CHARS
    assert message.endswith(
        "…: no module named 't2a_lp3_not_installed_anywhere'. " + THIRD_PARTY_HINT
    )


def test_a_missing_modules_message_is_scrubbed(tmp_path: Path) -> None:
    secret = "sk-live-0123456789"
    project = (tmp_path / secret / "project").resolve()
    _write(project / "pyproject.toml", "[project]\nname = 'x'\n")
    _write(project / "t2a_sc_pkg" / "__init__.py", "")
    _write(project / "t2a_sc_app" / "t2a_sc_target.py", "import t2a_sc_pkg.missing\n")
    scrubber = Scrubber({"X_API_KEY": secret})
    with pytest.raises(TargetLoadError) as caught:
        import_target(
            _located("t2a_sc_app/t2a_sc_target.py:build", project),
            app_dir=project,
            scrubber=scrubber,
        )
    message = str(caught.value)
    assert f"(`t2a_sc_pkg` is in {tmp_path.resolve()}/[redacted X_API_KEY]/project)" in message
    assert secret not in message


def test_a_missing_third_party_module_says_to_install_rag_crucible_beside_it(
    tmp_path: Path,
) -> None:
    _write(tmp_path / "t2a_3p.py", "import t2a_not_installed_anywhere\n")
    with pytest.raises(TargetLoadError) as caught:
        import_target(_located("t2a_3p.py:build", tmp_path), app_dir=tmp_path)
    assert str(caught.value) == (
        "cannot import t2a_3p.py:build: no module named 't2a_not_installed_anywhere'. "
        + THIRD_PARTY_HINT
    )
    assert "uv add --dev rag-crucible" in THIRD_PARTY_HINT
    assert "pip install rag-crucible" in THIRD_PARTY_HINT


def test_a_file_named_like_an_imported_or_standard_module_is_refused(tmp_path: Path) -> None:
    _write(tmp_path / "json.py", "def build(documents): ...\n")
    with pytest.raises(TargetLoadError, match="a module named 'json' is already imported"):
        import_target(_located("json.py:build", tmp_path), app_dir=tmp_path)
    name = next(
        n
        for n in sorted(sys.stdlib_module_names)
        if n.isidentifier() and not n.startswith("_") and n not in sys.modules
    )
    _write(tmp_path / f"{name}.py", "def build(documents): ...\n")
    with pytest.raises(TargetLoadError, match="has the name of the standard library's"):
        import_target(_located(f"{name}.py:build", tmp_path), app_dir=tmp_path)
    assert name not in sys.modules


def test_importing_the_same_file_twice_returns_the_same_module(tmp_path: Path) -> None:
    _write(tmp_path / "t2a_twice.py", "COUNT = []\nCOUNT.append(1)\ndef build(documents): ...\n")
    located = _located("t2a_twice.py:build", tmp_path)
    assert import_target(located, app_dir=tmp_path) is import_target(located, app_dir=tmp_path)
    assert sys.modules["t2a_twice"].COUNT == [1]


# ------------------------------------------------------------------------ code identity


def test_the_code_digest_is_the_files_sha256(tmp_path: Path) -> None:
    file = _write(tmp_path / "t.py", "x = 1\n")
    assert code_sha256(file) == hashlib.sha256(b"x = 1\n").hexdigest()


def test_code_files_are_the_modules_imported_from_under_the_roots(tmp_path: Path) -> None:
    folder = tmp_path / "project"
    _write(folder / "t2a_cf_helper.py", "VALUE = 2\n")
    _write(folder / "t2a_cf_target.py", "import json\nimport t2a_cf_helper\ndef build(d): ...\n")
    import_target(_located("t2a_cf_target.py:build", folder), app_dir=folder)
    files = code_files([folder])
    assert files.files == (
        ("t2a_cf_helper.py", code_sha256(folder / "t2a_cf_helper.py")),
        ("t2a_cf_target.py", code_sha256(folder / "t2a_cf_target.py")),
    )
    assert not files.truncated
    assert len(files.digest) == 64


def test_code_files_leave_out_rag_crucible_and_installed_packages() -> None:
    files = code_files([REPO])  # the checkout holds rag_crucible/ and, here, .venv/
    paths = [path for path, _ in files.files]
    assert not any(p.startswith("rag_crucible/") for p in paths)
    assert not any("site-packages" in p for p in paths)
    assert "tests/unit/targets/test_importer.py" in paths


def test_a_file_changed_between_snapshots_keeps_its_first_digest_and_is_noted(
    tmp_path: Path,
) -> None:
    first = CodeFiles(files=(("a.py", "1" * 64), ("b.py", "2" * 64)))
    later = CodeFiles(files=(("a.py", "1" * 64), ("b.py", "3" * 64), ("c.py", "4" * 64)))
    merged = first.merged(later)
    assert merged.files == (("a.py", "1" * 64), ("b.py", "2" * 64), ("c.py", "4" * 64))
    assert merged.changed == ("b.py",)
    assert merged.digest != first.digest
    assert first.digest == CodeFiles(files=first.files).digest


def test_more_than_500_code_files_are_cut_and_the_record_says_so(tmp_path: Path) -> None:
    modules: dict[str, ModuleType] = {}
    for i in range(MAX_CODE_FILES + 1):
        module = ModuleType(f"m{i}")
        module.__file__ = str(_write(tmp_path / f"m{i:04d}.py", f"# {i}\n"))
        modules[module.__name__] = module
    files = code_files([tmp_path], modules=modules)
    assert len(files.files) == MAX_CODE_FILES
    assert files.truncated
    assert files.files[-1][0] == "m0499.py"


# ---------------------------------------------------------------------------- git state


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    _write(root / "app.py", "x = 1\n")
    _git(root, "add", "app.py")
    _git(root, "commit", "-q", "-m", "first")
    return root


def test_an_untracked_target_file_is_dirty(repo: Path) -> None:
    target = _write(repo / "crucible_target.py", "def build(documents): ...\n")
    commit, dirty = target_git_state(target)
    assert commit == _git(repo, "rev-parse", "HEAD")
    assert dirty is True


def test_a_committed_target_is_clean_until_a_code_file_changes(repo: Path) -> None:
    target = _write(repo / "crucible_target.py", "def build(documents): ...\n")
    _git(repo, "add", "crucible_target.py")
    _git(repo, "commit", "-q", "-m", "target")
    assert target_git_state(target, [repo / "app.py"]) == (_git(repo, "rev-parse", "HEAD"), False)
    (repo / "app.py").write_text("x = 2\n")
    assert target_git_state(target, [repo / "app.py"])[1] is True
    assert target_git_state(target)[1] is False  # app.py is not one of its code files


def test_an_ignored_target_file_is_dirty(repo: Path) -> None:
    _write(repo / ".gitignore", "crucible_target.py\n")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-q", "-m", "ignore")
    target = _write(repo / "crucible_target.py", "def build(documents): ...\n")
    assert target_git_state(target)[1] is True


def test_a_work_tree_without_a_commit_has_no_commit(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    root = tmp_path / "fresh"
    root.mkdir()
    _git(root, "init", "-q")
    target = _write(root / "crucible_target.py", "")
    assert target_git_state(target) == (None, True)


def test_outside_a_work_tree_nothing_is_known(tmp_path: Path) -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    outside = tmp_path / "not-a-repo"
    target = _write(outside / "crucible_target.py", "")
    ceiling = {"GIT_CEILING_DIRECTORIES": str(tmp_path)}
    with pytest.MonkeyPatch.context() as patch:
        for key, value in ceiling.items():
            patch.setenv(key, value)
        assert target_git_state(target) == (None, None)
