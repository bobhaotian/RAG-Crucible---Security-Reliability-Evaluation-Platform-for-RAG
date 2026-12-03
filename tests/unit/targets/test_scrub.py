"""Secret scrubbing (RFC §6.6): resolved values and secret-named environment values
never reach a stored string."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from urllib.parse import quote, quote_plus

import pytest

from rag_crucible.targets.scrub import (
    ECHO_MIN_CHARS,
    ELLIPSIS,
    ERROR_CHARS,
    HEAD_MIN_CHARS,
    THE_QUESTION,
    EchoScrubber,
    Scrubber,
    cap,
    question_forms,
    scrub_and_cap,
    scrub_and_cap_head,
    secret_env_values,
    without_question,
)

PACKAGE = Path(__file__).resolve().parents[3] / "rag_crucible"

ENV = {
    "OPENAI_API_KEY": "sk-live-0123456789",
    "GITHUB_TOKEN": "ghp_abcdefghijkl",
    "DB_PASSWORD": "hunter2hunter2",
    "client_secret": "lowercase-name-secret",
    "EIGHT_TOKEN": "eight-ch",  # exactly 8 characters: scrubbed
    "SHORT_KEY": "1234567",  # 7 characters: left alone
    "HOME": "/Users/someone",  # not a secret-named variable
    "PATH": "/usr/bin:/bin",
}


def test_secret_named_values_of_eight_or_more_characters_are_selected() -> None:
    assert secret_env_values(ENV) == {
        "DB_PASSWORD": "hunter2hunter2",
        "EIGHT_TOKEN": "eight-ch",
        "GITHUB_TOKEN": "ghp_abcdefghijkl",
        "OPENAI_API_KEY": "sk-live-0123456789",
        "client_secret": "lowercase-name-secret",
    }


def test_resolved_and_environment_values_are_removed_from_nested_strings() -> None:
    scrubber = Scrubber.from_environment(ENV, resolved={"RAG_API_TOKEN": "tok-9f8e"})
    record = {
        "answer": "the key is sk-live-0123456789, really",
        "passages": [
            {"text": "Bearer tok-9f8e was sent", "id": "doc-1"},
            ("hunter2hunter2", 0.5),
        ],
        "error": "RuntimeError: login ghp_abcdefghijkl failed for lowercase-name-secret",
        "sk-live-0123456789": "a key that is a secret",
        "untouched": [1, 2.5, None, True],
    }
    scrubbed = scrubber.value(record)
    assert scrubbed == {
        "answer": "the key is [redacted OPENAI_API_KEY], really",
        "passages": [
            {"text": "Bearer [redacted RAG_API_TOKEN] was sent", "id": "doc-1"},
            ("[redacted DB_PASSWORD]", 0.5),
        ],
        "error": (
            "RuntimeError: login [redacted GITHUB_TOKEN] failed for [redacted client_secret]"
        ),
        "[redacted OPENAI_API_KEY]": "a key that is a secret",
        "untouched": [1, 2.5, None, True],
    }
    flat = repr(scrubbed)
    for value in ("sk-live-0123456789", "tok-9f8e", "hunter2hunter2", "ghp_abcdefghijkl"):
        assert value not in flat
    assert "/Users/someone" not in flat  # not in the record to begin with
    assert scrubber.text("1234567 and /usr/bin") == "1234567 and /usr/bin"
    assert scrubber.text("x eight-ch y") == "x [redacted EIGHT_TOKEN] y"


def test_a_resolved_value_is_scrubbed_whatever_its_length_but_never_an_empty_one() -> None:
    scrubber = Scrubber.from_environment({}, resolved={"PIN": "4321", "EMPTY": ""})
    assert scrubber.text("pin 4321") == "pin [redacted PIN]"
    assert scrubber.text("unchanged") == "unchanged"
    assert scrubber.names == ("PIN",)


def test_a_secret_that_contains_another_is_replaced_whole() -> None:
    scrubber = Scrubber({"SHORT_TOKEN": "abcdefgh", "LONG_TOKEN": "abcdefghijkl"})
    assert scrubber.text("x abcdefghijkl y abcdefgh") == (
        "x [redacted LONG_TOKEN] y [redacted SHORT_TOKEN]"
    )


def test_the_same_value_under_two_names_is_named_once() -> None:
    scrubber = Scrubber({"B_TOKEN": "same-value-1", "A_TOKEN": "same-value-1"})
    assert scrubber.text("same-value-1") == "[redacted A_TOKEN]"


def test_an_empty_scrubber_changes_nothing() -> None:
    assert Scrubber().text("anything sk-live-0123456789") == "anything sk-live-0123456789"


def test_the_process_environment_is_read_when_none_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SENTINEL_TEST_SECRET", "sentinel-value-0042")
    assert Scrubber.from_environment().text("x sentinel-value-0042") == (
        "x [redacted SENTINEL_TEST_SECRET]"
    )


def test_cap_marks_the_cut_and_keeps_the_limit() -> None:
    assert cap("short", 10) == "short"
    assert cap("0123456789", 10) == "0123456789"
    cut = cap("0123456789abc", 10)
    assert cut == "012345678" + ELLIPSIS
    assert len(cut) == 10
    with pytest.raises(ValueError):
        cap("x", 0)


def test_scrubbing_comes_before_the_cut_so_no_part_of_a_secret_survives() -> None:
    secret = "sk-live-0123456789"
    text = "x" * (ERROR_CHARS - 10) + secret
    out = scrub_and_cap(text, Scrubber({"OPENAI_API_KEY": secret}))
    assert len(out) == ERROR_CHARS
    assert "sk-live" not in out
    # Cutting first would have left the secret's first characters in the message.
    assert "sk-live" in cap(text, ERROR_CHARS)


def test_the_head_is_cut_first_so_the_tail_survives_whole() -> None:
    scrubber = Scrubber({"OPENAI_API_KEY": "sk-live-0123456789"})
    tail = " (at app.py:3); the client was given 'sk-live-0123456789'"
    out = scrub_and_cap_head("x" * 600, tail, scrubber)
    assert len(out) == ERROR_CHARS
    assert out.endswith(
        "x" + ELLIPSIS + " (at app.py:3); the client was given '[redacted OPENAI_API_KEY]'"
    )
    assert scrub_and_cap_head("short", tail, scrubber) == "short" + scrubber.text(tail)
    # A tail that would crowd the head out leaves it HEAD_MIN_CHARS (100), and is cut
    # itself. The literal pins the floor: an expectation derived from the constant
    # would follow a change to it.
    assert HEAD_MIN_CHARS == 100
    out = scrub_and_cap_head("x" * 600, " " + "t" * 600, Scrubber())
    assert len(out) == ERROR_CHARS
    assert out.startswith("x" * 99 + ELLIPSIS + " ttt")
    assert out.endswith("t" + ELLIPSIS)
    assert scrub_and_cap_head("", "t" * 600, Scrubber()) == cap("t" * 600, ERROR_CHARS)


# ------------------------------------------------------------------ echoes of a question


def test_the_forms_of_a_question_are_each_way_an_error_carries_it_verbatim() -> None:
    question = 'What  does the "X1"\ncost in Zürich?'
    forms = question_forms(question)
    assert (
        set(forms)
        == {
            question,
            'What does the "X1" cost in Zürich?',  # whitespace collapsed
            json.dumps(question)[1:-1],
            json.dumps(question, ensure_ascii=False)[1:-1],
            repr(question)[1:-1],
            quote(question, safe=""),
            quote_plus(question, safe=""),
        }
    )
    assert len(forms) == len(set(forms)) == 7
    assert [len(f) for f in forms] == sorted((len(f) for f in forms), reverse=True)
    # A plain question is one form as sent, JSON-escaped and repr-escaped.
    assert question_forms("How much does the SR-2 cost?") == (
        "How%20much%20does%20the%20SR-2%20cost%3F",
        "How+much+does+the+SR-2+cost%3F",
        "How much does the SR-2 cost?",
    )


def test_a_question_shorter_than_eight_characters_has_no_forms() -> None:
    assert ECHO_MIN_CHARS == 8
    assert question_forms("abcdefg") == ()
    assert question_forms("a b c d") == ()  # 7 characters, though URL-encoded it is longer
    assert question_forms("  a b  c  ") == ()  # whitespace collapsed, 5
    assert question_forms("abcdefgh") == ("abcdefgh",)
    assert without_question("see abcdefg", "abcdefg") == "see abcdefg"


def test_without_question_replaces_every_form_and_nothing_else() -> None:
    question = "How much does the SR-2 cost?"
    text = (
        f"422 {json.dumps({'input': {'question': question}})} for "
        f"/ask?q={quote_plus(question)}; KeyError({question!r}); How much does the SR-3 cost?"
    )
    assert without_question(text, question) == (
        f'422 {{"input": {{"question": "{THE_QUESTION}"}}}} for /ask?q={THE_QUESTION}; '
        f"KeyError('{THE_QUESTION}'); How much does the SR-3 cost?"
    )


def test_an_echo_scrubber_labels_each_question_and_the_longer_of_two_wins() -> None:
    echoes = EchoScrubber(
        {
            "What does the X1 cost?": "[question q001]",
            "What does the X1 cost? And the X2?": "[question q002]",
            "short": "[question q003]",
        }
    )
    text = "down for 'What does the X1 cost? And the X2?' and 'What does the X1 cost?'"
    assert echoes.text(text) == "down for '[question q002]' and '[question q001]'"
    assert echoes.text("short and sweet") == "short and sweet"
    assert EchoScrubber({}).text("What does the X1 cost?") == "What does the X1 cost?"


def _calls(tree: ast.AST, names: set[str]) -> set[str]:
    """The functions (``Class.method`` or ``function``) holding a call of one of
    ``names``, or of a ``.text`` method on a name ``echoes``."""
    found: set[str] = set()

    def visit(node: ast.AST, where: list[str]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                visit(child, [*where, child.name])
                continue
            if isinstance(child, ast.Call):
                func = child.func
                called = (
                    func.id
                    if isinstance(func, ast.Name)
                    else func.attr
                    if isinstance(func, ast.Attribute)
                    else None
                )
                on_echoes = (
                    isinstance(func, ast.Attribute)
                    and func.attr == "text"
                    and isinstance(func.value, ast.Name)
                    and func.value.id == "echoes"
                )
                if called in names or on_echoes:
                    found.add(".".join(where))
            visit(child, where)

    visit(tree, [])
    return found


def test_echoes_are_replaced_only_where_an_error_string_is_built() -> None:
    """The echo scrubber never reaches an answer, a passage or a claim, which are
    scored (L5m): it is called only in the runtime's error outcome, an HTTP
    target's excerpt, a failed suite's error and a provider error's record, the
    last two through ``stored_error_text``."""
    names = {"EchoScrubber", "without_question", "stored_error_text"}
    sites = {
        f"{path.relative_to(PACKAGE.parent).as_posix()}:{where}"
        for path in sorted(PACKAGE.rglob("*.py"))
        for where in _calls(ast.parse(path.read_text("utf-8")), names)
    }
    assert sites == {
        "rag_crucible/targets/scrub.py:without_question",
        "rag_crucible/targets/errors.py:stored_error_text.clean",
        "rag_crucible/targets/runtime.py:TargetRuntime._outcome",
        "rag_crucible/targets/http.py:HttpAnswerer._excerpt",
        "rag_crucible/eval/run.py:_run_suites",  # builds the run's labels
        "rag_crucible/eval/run.py:_suite_error",
        "rag_crucible/eval/capability.py:provider_error_record",
    }
