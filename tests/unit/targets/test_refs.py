"""Target refs (RFC §2.4 as amended by A3): parsing, locating without importing, where
code may come from, and lab or connected from the imported object's signature."""

from __future__ import annotations

import collections.abc
import functools
import os
import typing
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from rag_crucible.targets import Document, LabDocuments
from rag_crucible.targets.errors import TargetLoadError
from rag_crucible.targets.refs import (
    TargetRef,
    check_location,
    installed_dirs,
    locate,
    mode_of,
    parse_ref,
)
from tests.fixtures.targets.stubs import Runnable

# ------------------------------------------------------------------------------ parsing


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("crucible_target.py:build", {"kind": "file", "path": Path("crucible_target.py")}),
        ("./app/rag.py:make.build", {"kind": "file", "attr": "make.build"}),
        ("C:\\work\\rag.py:build", {"kind": "file", "path": Path("C:\\work\\rag.py")}),
        ("my_app.rag:build", {"kind": "module", "module": "my_app.rag", "attr": "build"}),
        ("rag:build", {"kind": "module", "module": "rag"}),
        ("http://localhost:8000/ask", {"kind": "url", "url": "http://localhost:8000/ask"}),
        ("HTTPS://rag.example.com/v1/ask", {"kind": "url"}),
        ("targets/lab.yaml", {"kind": "spec", "path": Path("targets/lab.yaml")}),
        ("lab.YML", {"kind": "spec"}),
    ],
)
def test_a_ref_is_parsed_without_reading_anything(text: str, expected: dict[str, Any]) -> None:
    ref = parse_ref(text)
    assert ref.text == text
    for key, value in expected.items():
        assert getattr(ref, key) == value


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("", "empty"),
        ("crucible_target.py", "naming the function after the colon"),
        ("rag.py:", "is not an attribute name"),
        ("rag.py:build-it", "is not an attribute name"),
        ("my-app.rag:build", "neither a .py file nor a module name"),
    ],
)
def test_a_malformed_ref_is_refused(text: str, fragment: str) -> None:
    with pytest.raises(TargetLoadError, match=fragment):
        parse_ref(text)


# ----------------------------------------------------------------------------- locating


def test_a_file_ref_is_read_against_the_base_folder(tmp_path: Path) -> None:
    (tmp_path / "crucible_target.py").write_text("def build(documents): ...\n")
    located = locate(parse_ref("crucible_target.py:build"), base_dir=tmp_path, app_dir=tmp_path)
    assert located.file == (tmp_path / "crucible_target.py").resolve()
    assert (located.module_name, located.import_root) == ("crucible_target", tmp_path.resolve())
    with pytest.raises(TargetLoadError, match="no file at"):
        locate(parse_ref("missing.py:build"), base_dir=tmp_path, app_dir=tmp_path)


def test_a_module_is_located_without_running_its_parent_packages_init(tmp_path: Path) -> None:
    sentinel = tmp_path / "parent-init-ran"
    package = tmp_path / "app" / "my_app"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(f"open({str(sentinel)!r}, 'w').write('ran')\n")
    (package / "rag.py").write_text("def build(documents): ...\n")
    app_dir = tmp_path / "app"
    located = locate(parse_ref("my_app.rag:build"), base_dir=tmp_path, app_dir=app_dir)
    assert located.file == (package / "rag.py").resolve()
    assert (located.module_name, located.import_root) == ("my_app.rag", app_dir.resolve())
    assert not sentinel.exists()


def test_a_module_may_be_a_package(tmp_path: Path) -> None:
    (tmp_path / "pkg" / "rag").mkdir(parents=True)
    (tmp_path / "pkg" / "rag" / "__init__.py").write_text("")
    located = locate(parse_ref("pkg.rag:build"), base_dir=tmp_path, app_dir=tmp_path)
    assert located.file == (tmp_path / "pkg" / "rag" / "__init__.py").resolve()


def test_app_dir_is_searched_before_sys_path(tmp_path: Path) -> None:
    for folder in ("first", "second"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "rag.py").write_text("")
    located = locate(
        parse_ref("rag:build"),
        base_dir=tmp_path,
        app_dir=tmp_path / "first",
        search_path=[str(tmp_path / "second")],
    )
    assert located.file.parent == (tmp_path / "first").resolve()
    found_later = locate(
        parse_ref("rag:build"),
        base_dir=tmp_path,
        app_dir=tmp_path / "nowhere",
        search_path=["", str(tmp_path / "second")],
    )
    assert found_later.file.parent == (tmp_path / "second").resolve()


def test_a_module_that_cannot_be_found_says_where_to_run_from(tmp_path: Path) -> None:
    with pytest.raises(TargetLoadError) as caught:
        locate(parse_ref("my_app.rag:build"), base_dir=tmp_path, app_dir=tmp_path, search_path=[])
    assert str(caught.value) == (
        f"cannot find my_app.rag (my_app/rag.py or my_app/rag/__init__.py) under app_dir "
        f"({tmp_path}) or on sys.path: run from the directory that holds `my_app`, or name "
        "the file: `--target path/to/rag.py:build`"
    )


def test_a_url_or_spec_ref_names_no_python_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        locate(parse_ref("http://localhost/ask"), base_dir=tmp_path, app_dir=tmp_path)


# ------------------------------------------------------------------- where code may be


def _located(tmp_path: Path, relative: str) -> Any:
    file = tmp_path / relative
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("def build(documents): ...\n")
    return locate(parse_ref(f"{file}:build"), base_dir=tmp_path, app_dir=tmp_path)


def test_a_file_under_the_spec_folder_or_app_dir_is_accepted(tmp_path: Path) -> None:
    check_location(_located(tmp_path, "specs/t.py"), roots=[tmp_path / "specs"], docs_dir=None)
    check_location(
        _located(tmp_path, "app/t.py"), roots=[tmp_path / "specs", tmp_path / "app"], docs_dir=None
    )


def test_a_file_outside_the_spec_folder_and_app_dir_is_refused(tmp_path: Path) -> None:
    located = _located(tmp_path, "elsewhere/t.py")
    with pytest.raises(TargetLoadError, match=r"outside .* a target's code must lie under"):
        check_location(located, roots=[tmp_path / "specs", tmp_path / "app"], docs_dir=None)


def test_a_symlink_into_the_root_is_judged_by_where_it_points(tmp_path: Path) -> None:
    real = _located(tmp_path, "elsewhere/t.py").file
    (tmp_path / "app").mkdir()
    link = tmp_path / "app" / "t.py"
    os.symlink(real, link)
    located = locate(parse_ref(f"{link}:build"), base_dir=tmp_path, app_dir=tmp_path)
    with pytest.raises(TargetLoadError, match="outside"):
        check_location(located, roots=[tmp_path / "app"], docs_dir=None)


def test_a_file_under_the_corpus_folder_is_refused_even_inside_a_root(tmp_path: Path) -> None:
    located = _located(tmp_path, "docs/crucible_target.py")
    with pytest.raises(TargetLoadError) as caught:
        check_location(located, roots=[tmp_path], docs_dir=tmp_path / "docs")
    assert "inside the corpus folder" in str(caught.value)
    assert "pinned by a digest over every file" in str(caught.value)


def test_os_system_is_refused_because_it_lies_outside_every_root(tmp_path: Path) -> None:
    located = locate(parse_ref("os:system"), base_dir=tmp_path, app_dir=tmp_path)
    assert any(located.file.is_relative_to(d) for d in installed_dirs())
    with pytest.raises(TargetLoadError, match="outside"):
        check_location(located, roots=[tmp_path], docs_dir=None)


# ---------------------------------------------------------------------- lab or connected


def build_annotated(d: LabDocuments) -> None: ...
def build_sequence(d: Sequence[Document]) -> None: ...
def build_list(d: list[Document]) -> None: ...
def build_typing_sequence(d: typing.Sequence[Document]) -> None: ...
def answer_annotated(x: str) -> None: ...
def build_named(documents): ...
def build_docs(docs, k=5): ...
def build_corpus(corpus): ...
def answer_question(question): ...
def answer_query(query): ...
def answer_q(q): ...
def answer_prompt(prompt): ...
def answer_text(text): ...
def annotation_beats_name(question: LabDocuments) -> None: ...
async def build_async(documents: object) -> None: ...


@pytest.mark.parametrize(
    ("obj", "mode"),
    [
        (build_annotated, "lab"),
        (build_sequence, "lab"),
        (build_list, "lab"),
        (build_typing_sequence, "lab"),
        (answer_annotated, "connected"),
        (build_named, "lab"),
        (build_docs, "lab"),
        (build_corpus, "lab"),
        (answer_question, "connected"),
        (answer_query, "connected"),
        (answer_q, "connected"),
        (answer_prompt, "connected"),
        (answer_text, "connected"),
        (annotation_beats_name, "lab"),
        (build_async, "lab"),
        (functools.partial(build_docs, k=3), "lab"),
    ],
)
def test_a_function_is_read_by_its_first_parameter(obj: Any, mode: str) -> None:
    assert mode_of(obj, "x.py:fn") == mode


@pytest.mark.parametrize(
    ("annotation", "mode"),
    [
        ("LabDocuments", "lab"),
        ("rag_crucible.targets.LabDocuments", "lab"),
        ("Sequence[Document]", "lab"),
        ("collections.abc.Sequence[Document]", "lab"),
        ("list[Document]", "lab"),
        ("str", "connected"),
        (str, "connected"),
        (collections.abc.Sequence[Document], "lab"),
        (list[Document], "lab"),
        (LabDocuments, "lab"),
    ],
)
def test_annotations_are_read_as_written_or_as_objects(annotation: Any, mode: str) -> None:
    def fn(arg): ...

    fn.__annotations__ = {"arg": annotation}
    assert mode_of(fn, "x.py:fn") == mode


def test_an_unknown_annotation_falls_back_to_the_name() -> None:
    def build(documents: list[dict[str, str]]) -> None: ...

    assert mode_of(build, "x.py:build") == "lab"


def test_a_class_is_read_by_its_init_and_a_bound_method_by_its_own_parameters() -> None:
    class LabRag:
        def __init__(self, documents: object) -> None: ...

        def ask(self, question: str) -> str:
            return question

    class Service:
        def __init__(self, question: object) -> None: ...

    assert mode_of(LabRag, "x.py:LabRag") == "lab"
    assert mode_of(Service, "x.py:Service") == "connected"
    assert mode_of(LabRag([]).ask, "x.py:rag.ask") == "connected"


def test_any_other_object_is_a_connected_answerer() -> None:
    class CallableLab:
        def __call__(self, documents: object) -> None: ...

    class CallableOther:
        def __call__(self, payload: object) -> None: ...

    assert mode_of(Runnable(lambda q: q), "x.py:chain") == "connected"
    assert mode_of(CallableOther(), "x.py:obj") == "connected"
    assert mode_of(CallableLab(), "x.py:obj") == "lab"


UNCLEAR = (
    "cannot tell whether my_app.rag:fn builds a lab (takes documents) or answers questions; "
    "name its first parameter `documents` or `question`, or annotate it, or write a spec "
    "with target.answer: (connected) or target.build: (lab), which names the mode"
)


def unclear_payload(payload): ...
def unclear_keyword_only(*, documents): ...
def unclear_no_parameters() -> None: ...


class NoInit:
    pass


@pytest.mark.parametrize(
    "obj", [unclear_payload, unclear_keyword_only, unclear_no_parameters, NoInit]
)
def test_anything_unclear_exits_with_the_same_message(obj: Any) -> None:
    with pytest.raises(TargetLoadError) as caught:
        mode_of(obj, "my_app.rag:fn")
    assert str(caught.value) == UNCLEAR


def test_target_ref_is_a_frozen_model() -> None:
    ref = TargetRef(text="a.py:b", kind="file", path=Path("a.py"), attr="b")
    with pytest.raises(ValueError):
        ref.attr = "c"  # type: ignore[misc]
