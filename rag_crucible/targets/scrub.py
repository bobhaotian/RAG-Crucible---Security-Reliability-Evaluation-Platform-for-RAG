"""Secrets removed from every string a target run stores (RFC §6.6).

A target's answers, passage texts, error messages and response excerpts can carry
a credential: an HTTP target's resolved ``${NAME}`` value echoed in an error body,
or a Python target's exception that prints its client's configuration. Every such
string is scrubbed before it is recorded, of

- each resolved ``${NAME}`` value (an HTTP target's headers, params and body), and
- the value of every environment variable whose name contains ``KEY``, ``TOKEN``,
  ``SECRET`` or ``PASSWORD`` and whose value is 8 or more characters long.

Each occurrence becomes ``[redacted NAME]``: the variable's name is not a secret,
and it tells the reader which value was removed. Scrubbing comes before any cut
(``scrub_and_cap``), so a cut never leaves part of a secret behind.

The limit: values are matched exactly as stored. A secret that reaches a string
encoded (URL-escaped, base64, split across lines) is not found.

**Echoes of a question.** Crucible's own messages name a question by its id and
never quote it, but an error a target or a provider returns can: a FastAPI 422
echoes the request it refused, ``KeyError(question)`` prints the question, and a
gateway's error body can hold the whole prompt. So an error's text has the forms
of the question it was asked replaced by ``[the question]`` (``without_question``),
and a suite's error those of every question of the run by ``[question <qid>]``
(``EchoScrubber``). This is a separate object from ``Scrubber``, and runs on error
text only: never on an answer, a passage or a claim, which are scored, so a
measurement cannot change with it. The limit: only the forms ``question_forms``
lists, of a question of ``ECHO_MIN_CHARS`` or more, are found; a paraphrase, a
part, another encoding or a shorter question is not.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from urllib.parse import quote, quote_plus

SECRET_NAME_PARTS = ("KEY", "TOKEN", "SECRET", "PASSWORD")
MIN_ENV_SECRET_CHARS = 8
ERROR_CHARS = 500  # an error message, as stored
HEAD_MIN_CHARS = 100  # what a cut leaves of an error's own text, however long its tail
EXCERPT_CHARS = 300  # a response excerpt, as stored
ID_CHARS = 1024  # a passage's id, or the prefix ids resolved under, as stored
ELLIPSIS = "…"
ECHO_MIN_CHARS = 8  # a shorter question would match ordinary words
# A failed suite's error, as stored: Crucible's own isolation messages run to
# about 520 characters with their fix, so a cut at ERROR_CHARS would lose it.
SUITE_ERROR_CHARS = 2000
THE_QUESTION = "[the question]"  # an echo of the question a call was asked


def is_secret_name(name: str) -> bool:
    upper = name.upper()
    return any(part in upper for part in SECRET_NAME_PARTS)


def secret_env_values(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """``{name: value}`` of the secret-named environment variables worth scrubbing."""
    env = os.environ if environ is None else environ
    return {
        name: value
        for name, value in sorted(env.items())
        if is_secret_name(name) and len(value) >= MIN_ENV_SECRET_CHARS
    }


class Scrubber:
    """Replaces known secret values in strings, including strings nested in
    mappings, lists and tuples."""

    def __init__(self, secrets: Mapping[str, str] | None = None) -> None:
        self._names: dict[str, str] = {}  # value -> the first name that holds it
        self._pattern: re.Pattern[str] | None = None
        for name, value in sorted((secrets or {}).items()):
            self.add(name, value)

    @classmethod
    def from_environment(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        resolved: Mapping[str, str] | None = None,
    ) -> Scrubber:
        """The secret-named environment values (8+ characters) plus every resolved
        ``${NAME}`` value, whatever its length."""
        scrubber = cls(secret_env_values(environ))
        for name, value in sorted((resolved or {}).items()):
            scrubber.add(name, value)
        return scrubber

    def add(self, name: str, value: str) -> None:
        """Scrub ``value`` from now on. An empty value is ignored: it would match
        between every pair of characters."""
        if not value or value in self._names:
            return
        self._names[value] = name
        # Longest first, so a secret that contains another is replaced whole.
        values = sorted(self._names, key=lambda v: (-len(v), v))
        self._pattern = re.compile("|".join(re.escape(v) for v in values))

    @property
    def names(self) -> tuple[str, ...]:
        """The names whose values are scrubbed (never the values)."""
        return tuple(sorted(set(self._names.values())))

    def text(self, value: str) -> str:
        if self._pattern is None:
            return value
        return self._pattern.sub(lambda m: f"[redacted {self._names[m.group(0)]}]", value)

    def value(self, value: object) -> object:
        """``value`` with every string in it scrubbed: a string, or a mapping, list or
        tuple holding strings at any depth (keys included). Anything else is
        returned as it is."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, Mapping):
            return {self.value(k): self.value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self.value(item) for item in value)
        return value


def cap(text: str, limit: int) -> str:
    """``text`` cut to at most ``limit`` characters, the cut marked with an ellipsis."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    if len(text) <= limit:
        return text
    return text[: limit - 1] + ELLIPSIS


def body_excerpt(text: str) -> str:
    """A response body as an error shows it: whitespace collapsed and cut to
    ``EXCERPT_CHARS``. Replace an echo and scrub secrets first: the cut can
    split either."""
    return cap(" ".join(text.split()), EXCERPT_CHARS)


def scrub_and_cap(text: str, scrubber: Scrubber, limit: int = ERROR_CHARS) -> str:
    """Scrub first, then cut, so a cut never leaves part of a secret behind."""
    return cap(scrubber.text(text), limit)


def scrub_and_cap_head(
    head: str,
    tail: str,
    scrubber: Scrubber,
    limit: int = ERROR_CHARS,
    *,
    head_min: int = HEAD_MIN_CHARS,
) -> str:
    """``head + tail``, each scrubbed, then cut to ``limit`` by cutting ``head``
    first, so that a long exception message (``head``) cannot push out where it
    happened (``tail``). When ``tail`` alone would leave
    ``head`` fewer than ``head_min`` characters (``HEAD_MIN_CHARS`` unless given),
    ``head`` keeps that many and the end of ``tail`` is cut instead."""
    head, tail = scrubber.text(head), scrubber.text(tail)
    if len(head) + len(tail) <= limit:
        return head + tail
    room = max(limit - len(tail), min(len(head), head_min), 1)
    return cap(cap(head, room) + tail, limit)


# ------------------------------------------------------------------ echoes of a question


def question_forms(question: str) -> tuple[str, ...]:
    """The ways an error can carry ``question`` verbatim: as sent; whitespace
    collapsed (as an HTTP excerpt prints it); JSON-escaped, ASCII and not (a JSON
    body echoed); repr-escaped (``{question!r}`` in an exception's text); and
    URL-encoded (``quote`` and ``quote_plus``, a query string echoed). Distinct,
    longest first, so a form that holds another is replaced whole. None when the
    question, whitespace collapsed, is shorter than ``ECHO_MIN_CHARS``, and no
    form shorter than that."""
    collapsed = " ".join(question.split())
    if len(collapsed) < ECHO_MIN_CHARS:
        return ()
    forms = {
        question,
        collapsed,
        json.dumps(question)[1:-1],
        json.dumps(question, ensure_ascii=False)[1:-1],
        repr(question)[1:-1],
        quote(question, safe=""),
        quote_plus(question, safe=""),
    }
    return tuple(sorted((f for f in forms if len(f) >= ECHO_MIN_CHARS), key=_longest_first))


def _longest_first(form: str) -> tuple[int, str]:
    return -len(form), form


class EchoScrubber:
    """Replaces the forms of known questions (``question_forms``) in error text,
    each with its question's label. Error text only: never an answer, a passage
    or a claim, which are scored. A form two questions share takes the label of
    the first given. The pattern is compiled on first use, since most runs fail
    nothing."""

    def __init__(self, labels: Mapping[str, str]) -> None:
        self._labels: dict[str, str] = {}  # form -> label
        for question, label in labels.items():
            for form in question_forms(question):
                self._labels.setdefault(form, label)
        self._pattern: re.Pattern[str] | None = None

    def text(self, value: str) -> str:
        if not self._labels:
            return value
        if self._pattern is None:
            forms = sorted(self._labels, key=_longest_first)
            self._pattern = re.compile("|".join(re.escape(f) for f in forms))
        return self._pattern.sub(lambda m: self._labels[m.group(0)], value)


def without_question(text: str, question: str) -> str:
    """``text`` with ``question``'s forms replaced by ``[the question]``: the text
    of an error that call raised or returned, before it is scrubbed and cut, so a
    cut cannot split an echo the replacement would have found."""
    return EchoScrubber({question: THE_QUESTION}).text(text)
