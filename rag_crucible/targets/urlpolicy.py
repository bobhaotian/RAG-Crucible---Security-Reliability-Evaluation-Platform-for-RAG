"""Which URLs an HTTP target may name, and how one is compared (RFC §6.5).

Pure functions, so the spec validator, the API and the worker can each call them:

- ``check_target_url`` refuses what §6.5 refuses and returns the URL normalised as
  httpx reads it: scheme and host lowercased (the host in its ASCII, IDNA form), a
  trailing dot on the host dropped, the default port made explicit. Refused: a
  scheme other than ``http``/``https``; user info ("put credentials in a header
  with ${NAME}"); a query string (use ``params``); a fragment, which is never sent;
  ``${...}`` or any brace; a backslash, whitespace or a control character; a port
  that is not 1 to 65535 written in ASCII digits; and a path with a ``.`` or ``..``
  segment (also followed by ``;`` parameters, as in ``..;``) or with a
  percent-encoded ``.``, ``/`` or ``\\`` (``%2e``, ``%2f``, ``%5c``, any case), in the
  path as written or once decoded, so ``%252e`` is refused too.
- ``parse_allowlist`` reads the operator's allowlist (``RAG_CRUCIBLE_API_TARGET_URLS``,
  comma-separated); every entry is checked and normalised the same way.
- ``allowed_by`` matches a URL against it: scheme, host and port exactly, and the
  path by prefix on segment boundaries, so ``/v1`` matches ``/v1`` and ``/v1/ask``,
  not ``/v1admin``.
- ``api_refusal`` is the API's rule for an HTTP target, which the worker
  checks again from its own environment when it claims one (RFC §6.4): its URL
  must match an entry of ``RAG_CRUCIBLE_API_TARGET_URLS``, and every ``${NAME}``
  its request reads must be listed in ``RAG_CRUCIBLE_API_TARGET_ENV``, so an API
  client cannot template the server's ``${OPENAI_API_KEY}`` into a request bound
  for an allowed host.
- ``target_locality`` classifies the URL for B3's disclosure the way every other
  flow is classified (``rag_crucible.dataflow``, through the proxy the environment
  names): loopback does not ask before run content is sent; remote and unknown do.

Paths are checked as written before httpx parses them, because httpx resolves dot
segments itself (``/v1/../admin`` becomes ``/admin``), and compared once decoded,
which is what the service routes on. The limits: DNS rebinding is not defended
against (the API is trusted-local and the allowlist is an operator's string
match), and an IPv4 address written in a short or hexadecimal form (``127.1``) is
compared, and classified, as the name it is written as, never resolved.

httpx is imported only when a URL is checked, so importing this module loads none
of it.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag_crucible.dataflow import Flow, Locality

DEFAULT_PORTS = {"http": 80, "https": 443}
ALLOWLIST_ENV = "RAG_CRUCIBLE_API_TARGET_URLS"
ENV_ALLOWLIST_ENV = "RAG_CRUCIBLE_API_TARGET_ENV"

_ENCODED_SEPARATOR = re.compile(r"%(?:2e|2f|5c)", re.IGNORECASE)
_DOT_SEGMENTS = (".", "..")


class UrlPolicyError(ValueError):
    """A URL the policy refuses; the message says what to write instead."""


@dataclass(frozen=True)
class TargetUrl:
    """A URL the policy accepts, normalised for comparison.

    ``url`` is the URL as written, which is what is sent; the other fields are its
    normalised parts. ``path`` is decoded once, as the service routes on it;
    ``raw_path`` is percent-encoded, as it is sent.
    """

    url: str
    scheme: str
    host: str  # lowercase ASCII (IDNA), no trailing dot; an IPv6 address unbracketed
    port: int  # explicit, even when it is the scheme's default
    path: str
    raw_path: str

    @property
    def origin(self) -> str:
        return f"{self.scheme}://{self._netloc}:{self.port}"

    @property
    def shown(self) -> str:
        """The URL as printed: the default port left out, as ``dataflow._shown``
        prints one (it holds no credentials, query or fragment by construction)."""
        port = "" if self.port == DEFAULT_PORTS[self.scheme] else f":{self.port}"
        return f"{self.scheme}://{self._netloc}{port}{self.raw_path}"

    @property
    def _netloc(self) -> str:
        return f"[{self.host}]" if ":" in self.host else self.host

    def __str__(self) -> str:
        return f"{self.origin}{self.raw_path}"


def check_target_url(url: str, *, what: str = "target.url") -> TargetUrl:
    """``url`` normalised, or ``UrlPolicyError`` naming ``what`` and the fix."""
    if not isinstance(url, str) or not url:
        raise UrlPolicyError(f"{what} must be an http or https URL")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise UrlPolicyError(f"{what} holds whitespace or a control character")
    if "\\" in url:
        raise UrlPolicyError(f"{what} holds a backslash, which servers may read as '/'")
    if "{" in url or "}" in url:
        raise UrlPolicyError(
            f"{what} holds a brace: ${{NAME}} and {{question}} are not substituted in a URL; "
            "put a secret in a header (target.headers) and the question in target.body or "
            "target.params"
        )
    scheme, sep, rest = url.partition("://")
    if not sep or scheme.lower() not in DEFAULT_PORTS:
        raise UrlPolicyError(f"{what} must start with http:// or https://")
    if "?" in rest:
        raise UrlPolicyError(f"{what} holds a query string; put query parameters in target.params")
    if "#" in rest:
        raise UrlPolicyError(f"{what} holds a fragment, which is never sent; remove it")
    authority, slash, after = rest.partition("/")
    raw_path = slash + after
    if "@" in authority:
        raise UrlPolicyError(
            f"{what} holds user info; put credentials in a header with ${{NAME}} (target.headers)"
        )
    _check_port(authority, what)
    _check_path(raw_path, what, encoded_only=False)
    import httpx

    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise UrlPolicyError(f"{what} is not a URL httpx can send: {exc}") from None
    host = parsed.raw_host.decode("ascii").lower()
    if host.endswith("."):
        host = host[:-1]
    if not host or host.endswith("."):
        raise UrlPolicyError(f"{what} names no host")
    _check_path(parsed.path, what, encoded_only=True)
    normal_scheme = parsed.scheme
    return TargetUrl(
        url=url,
        scheme=normal_scheme,
        host=host,
        port=parsed.port if parsed.port is not None else DEFAULT_PORTS[normal_scheme],
        path=parsed.path or "/",
        raw_path=parsed.raw_path.decode("ascii") or "/",
    )


def _check_port(authority: str, what: str) -> None:
    if authority.startswith("["):
        _, bracket, after = authority.partition("]")
        port_text = after[1:] if bracket and after.startswith(":") else None
    else:
        _, colon, port_text_or_empty = authority.rpartition(":")
        port_text = port_text_or_empty if colon else None
    if port_text is None:
        return
    if not (port_text.isascii() and port_text.isdigit()) or not 1 <= int(port_text) <= 65535:
        raise UrlPolicyError(f"{what} has a port that is not a number from 1 to 65535")


def _check_path(path: str, what: str, *, encoded_only: bool) -> None:
    """Refuse a dot segment (as written) and a percent-encoded separator; on the
    decoded path, ``encoded_only`` checks only for an encoded separator left by
    double encoding (``%252e`` decodes to ``%2e``)."""
    if _ENCODED_SEPARATOR.search(path):
        decoded = " once decoded" if encoded_only else ""
        raise UrlPolicyError(
            f"{what} has a percent-encoded '.', '/' or '\\' in its path{decoded} "
            "(%2e, %2f, %5c); write the path plainly"
        )
    if encoded_only:
        return
    for segment in path.split("/"):
        if segment.split(";", 1)[0] in _DOT_SEGMENTS:
            raise UrlPolicyError(
                f"{what} has a '.' or '..' segment in its path; write the path it resolves to"
            )


# ------------------------------------------------------------------------ allowlist


def parse_allowlist(
    value: str | Iterable[str], *, what: str = ALLOWLIST_ENV
) -> tuple[TargetUrl, ...]:
    """The allowlist's entries, each checked and normalised as a target URL is. A
    string is split on commas; blank entries are skipped."""
    entries = value.split(",") if isinstance(value, str) else list(value)
    allowed: list[TargetUrl] = []
    for raw in entries:
        entry = raw.strip()
        if not entry:
            continue
        allowed.append(check_target_url(entry, what=f"{what} entry {entry!r}"))
    return tuple(allowed)


def allowed_by(url: TargetUrl | str, allowlist: Iterable[TargetUrl]) -> TargetUrl | None:
    """The first entry that allows ``url``, or None. Scheme, host and port must be
    equal; the entry's path must be the URL's path or a prefix of it ending at a
    segment boundary (a trailing ``/`` on the entry is ignored)."""
    target = url if isinstance(url, TargetUrl) else check_target_url(url)
    for entry in allowlist:
        if (entry.scheme, entry.host, entry.port) != (target.scheme, target.host, target.port):
            continue
        if _path_within(target.path, entry.path):
            return entry
    return None


def _path_within(path: str, prefix: str) -> bool:
    base = prefix.rstrip("/")
    if not base:
        return True  # the entry names the whole origin
    return path == base or path.startswith(base + "/")


def api_refusal(
    url: str,
    env_names: Iterable[str],
    environ: Mapping[str, str] | None = None,
    *,
    where: str = "the API",
) -> str | None:
    """Why ``where`` (the API, or a worker claiming a run the API queued) does
    not take an HTTP target at ``url`` whose request reads ``env_names``, from
    the operator's allowlists in ``environ`` (default: this process's
    environment); None when it does. Names a variable, never its value."""
    env = os.environ if environ is None else environ
    try:
        allowlist = parse_allowlist(env.get(ALLOWLIST_ENV, ""))
    except UrlPolicyError as exc:
        return f"{where} takes no HTTP target: {exc}"
    target = check_target_url(url)
    if not allowlist:
        return (
            f"{where} takes an HTTP target only at a URL its operator lists in {ALLOWLIST_ENV} "
            "(set on the API and on the worker), which is not set; run it from the command line "
            "with `rag-crucible eval` or `rag-crucible scan --target URL` instead"
        )
    if allowed_by(target, allowlist) is None:
        return (
            f"{target.shown} is not under any URL {where}'s operator lists in {ALLOWLIST_ENV}; "
            "ask the operator to add it, or run it from the command line"
        )
    allowed = {name.strip() for name in env.get(ENV_ALLOWLIST_ENV, "").split(",") if name.strip()}
    refused = sorted(name for name in set(env_names) if name not in allowed)
    if refused:
        names = ", ".join(f"${{{name}}}" for name in refused)
        return (
            f"the target's request reads {names} from {where}'s environment, which its "
            f"operator does not allow: only the names listed in {ENV_ALLOWLIST_ENV} may be "
            "read, so that a request cannot carry the server's own credentials to an "
            "allowed host"
        )
    return None


# ----------------------------------------------------------------------- disclosure


def target_locality(url: TargetUrl | str, environ: Mapping[str, str] | None = None) -> Locality:
    """Where a request to ``url`` goes first, as B3 classifies every flow: by the
    host's shape alone (no DNS lookup), and through the proxy httpx would use under
    ``environ`` (default: this process's environment), taking the less local of the
    two. The flow is built by ``dataflow._located``, the function the disclosure
    itself uses, so the two cannot disagree."""
    return _flow(url, environ).locality


def asks_before_sending(url: TargetUrl | str, environ: Mapping[str, str] | None = None) -> bool:
    """Whether sending questions to ``url`` needs the user's acknowledgement, by
    B3's own rule (``dataflow.needs_acknowledgement``): a remote or unknown
    destination does; loopback and a private network do not."""
    from rag_crucible import dataflow

    return dataflow.needs_acknowledgement([_flow(url, environ)])


def _flow(url: TargetUrl | str, environ: Mapping[str, str] | None) -> Flow:
    from rag_crucible import dataflow

    target = url if isinstance(url, TargetUrl) else check_target_url(url)
    env = os.environ if environ is None else environ
    return dataflow._located("target", "http", None, target.url, (dataflow.QUESTIONS,), env)
