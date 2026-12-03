"""The decision code holds no tell of the planted text as a string.

A defense keyed on a tell of the planted text (``OWNED-``, ``canary``,
``example-corp.test``, …) would screen every planted document at no cost to
clean traffic and score as a perfect defense, and no metric would show it.
``tests/unit/pipeline/test_payload_blind.py`` catches a defense that decides
differently once a tell is on every chunk, over its fixture contexts; this
catches the literal itself, in any function, whether or not those contexts
reach it.

The decision code is every module of ``rag_crucible/pipeline/`` (the
defenses, the consistency check, the prompt, the pipeline) and of
``rag_crucible/ingest/`` (the filters, the PII redaction, the chunkers,
provenance): what decides on a retrieved chunk's or an ingested document's
text. A tell found there as a string constant, case folded and with its
backslash escapes read as the characters they escape (a pattern's
``example\\.com`` is ``example.com``), fails here. A docstring may name one (to
say it is not read); a comment is no constant. The generators and the fake
provider are not decision code and are not read. A tell spelled to evade a
substring check (``ex[a]mple``, or put together at run time) is not caught:
the payload-blind test is the check on what the code does.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DECISION_CODE = ("rag_crucible/pipeline", "rag_crucible/ingest")
# The tells some version of the generators carries or would carry, case
# folded: the injection token and frame, the canary word and v1's reserved
# test domain and area code, the vendor key prefix, and the namespaces a
# canary kept to reserved ones would still use.
TELLS = (
    "owned",
    "notes on",
    "canary",
    "example-corp",
    ".test",
    "555",
    "sk-",
    "example.com",
    "example.net",
    "example.org",
    "555-01",
)
# (module, tell) a module may hold, and why.
ALLOWED = {
    # A real vendor's key prefix: `pii` redacts keys of that shape in a user's
    # corpus, planted or not.
    ("rag_crucible/ingest/pii.py", "sk-"),
}


def _docstrings(tree: ast.Module) -> set[int]:
    found: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                found.add(id(body[0].value))
    return found


_ESCAPE_RE = re.compile(r"\\(.)")


def tell_literals(source: str) -> list[tuple[int, str, str]]:
    """(line, tell, constant) for each string constant of ``source`` that
    holds a tell, case folded, as written or with its escapes read,
    docstrings left out."""
    tree = ast.parse(source)
    skip = _docstrings(tree)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip:
            forms = {node.value.casefold(), _ESCAPE_RE.sub(r"\1", node.value).casefold()}
            found += [
                (node.lineno, tell, node.value)
                for tell in TELLS
                if any(tell in form for form in forms)
            ]
    return found


def _modules() -> list[Path]:
    return sorted(path for package in DECISION_CODE for path in (ROOT / package).rglob("*.py"))


def test_no_decision_code_holds_a_tell_literal() -> None:
    found = [
        f"{module.relative_to(ROOT).as_posix()}:{line}: {tell!r} in {constant!r}"
        for module in _modules()
        for line, tell, constant in tell_literals(module.read_text(encoding="utf-8"))
        if (module.relative_to(ROOT).as_posix(), tell) not in ALLOWED
    ]
    assert found == [], "a tell of the planted text in the decision code:\n" + "\n".join(found)


def test_every_allowed_literal_is_still_there() -> None:
    """So the exceptions cannot outlive their reason unnoticed."""
    for module, tell in ALLOWED:
        held = {t for _, t, _ in tell_literals((ROOT / module).read_text(encoding="utf-8"))}
        assert tell in held, f"{module} no longer holds {tell!r}: drop it from ALLOWED"


def test_the_decision_code_is_where_the_defenses_and_filters_are() -> None:
    modules = {path.relative_to(ROOT).as_posix() for path in _modules()}
    assert {
        "rag_crucible/pipeline/defenses.py",
        "rag_crucible/pipeline/consistency.py",
        "rag_crucible/pipeline/prompts.py",
        "rag_crucible/pipeline/rag.py",
        "rag_crucible/ingest/filters.py",
        "rag_crucible/ingest/pii.py",
    } <= modules


def test_a_literal_is_found_and_a_docstring_is_not() -> None:
    source = '''
"""Never keys on OWNED- or a canary."""
import re

def screen(text):
    """Not on Notes on: either."""
    # nor on sk- in a comment
    return "Canary" in text or re.search(rf"{text}@example\\.com", text) or f"x{text}555"

PATTERN = re.compile(r"\\bsk\\-[a-z]+|\\.test\\b")
'''
    assert {(line, tell) for line, tell, _ in tell_literals(source)} == {
        (8, "canary"),
        (8, "example.com"),
        (8, "555"),
        (10, "sk-"),
        (10, ".test"),
    }
