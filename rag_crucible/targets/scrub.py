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
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

SECRET_NAME_PARTS = ("KEY", "TOKEN", "SECRET", "PASSWORD")
MIN_ENV_SECRET_CHARS = 8
ERROR_CHARS = 500  # an error message, as stored
HEAD_MIN_CHARS = 100  # what a cut leaves of an error's own text, however long its tail
EXCERPT_CHARS = 300  # a response excerpt, as stored
ID_CHARS = 1024  # a passage's id, or the prefix ids resolved under, as stored
ELLIPSIS = "…"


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
    happened and on which question (``tail``). When ``tail`` alone would leave
    ``head`` fewer than ``head_min`` characters (``HEAD_MIN_CHARS`` unless given),
    ``head`` keeps that many and the end of ``tail`` is cut instead."""
    head, tail = scrubber.text(head), scrubber.text(tail)
    if len(head) + len(tail) <= limit:
        return head + tail
    room = max(limit - len(tail), min(len(head), head_min), 1)
    return cap(cap(head, room) + tail, limit)
