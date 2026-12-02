"""The URL policy of an HTTP target (RFC §6.5): what a URL may hold, how it is
normalised, how the operator's allowlist matches it, and how B3 classifies it."""

from __future__ import annotations

import json
import re
import subprocess
import sys

import pytest

from rag_crucible.targets.urlpolicy import (
    TargetUrl,
    UrlPolicyError,
    allowed_by,
    asks_before_sending,
    check_target_url,
    parse_allowlist,
    target_locality,
)

# ------------------------------------------------------------------------- refusals


@pytest.mark.parametrize(
    ("url", "says"),
    [
        ("ftp://rag.example.com/ask", "must start with http:// or https://"),
        ("file:///etc/passwd", "must start with http:// or https://"),
        ("rag.example.com/ask", "must start with http:// or https://"),
        ("http:/rag.example.com/ask", "must start with http:// or https://"),
        ("", "must be an http or https URL"),
        ("https://user:pw@rag.example.com/ask", "user info; put credentials in a header"),
        ("https://token@rag.example.com/ask", "user info"),
        ("https://rag.example.com/ask?code=abc", "query string; put query parameters in"),
        ("https://rag.example.com/ask#frag", "fragment, which is never sent"),
        ("https://rag.example.com/${TOKEN}/ask", "brace"),
        ("https://rag.example.com/ask/{question}", "brace"),
        ("https://rag.example.com/a b", "whitespace or a control character"),
        ("https://rag.example.com/a\tb", "whitespace or a control character"),
        ("https://rag.example.com/v1\\..\\admin", "backslash"),
        ("https://rag.example.com:0/ask", "port that is not a number from 1 to 65535"),
        ("https://rag.example.com:65536/ask", "port that is not a number from 1 to 65535"),
        ("https://rag.example.com:+443/ask", "port that is not a number"),
        ("https://rag.example.com:8_080/ask", "port that is not a number"),
        ("https://[::1]:99999/ask", "port that is not a number"),
        ("https://:443/ask", "names no host"),
    ],
)
def test_a_url_holding_what_the_policy_refuses_is_refused(url: str, says: str) -> None:
    with pytest.raises(UrlPolicyError, match=re.escape(says)):
        check_target_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://rag.example.com/v1/../admin",
        "https://rag.example.com/v1/./ask",
        "https://rag.example.com/..",
        "https://rag.example.com/v1/..;/admin",  # path parameters on a dot segment
        "https://rag.example.com/v1/.;x/ask",
    ],
)
def test_a_dot_segment_is_refused_before_httpx_resolves_it_away(url: str) -> None:
    with pytest.raises(UrlPolicyError, match=r"'\.' or '\.\.' segment"):
        check_target_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://rag.example.com/v1/%2e%2e/admin",
        "https://rag.example.com/v1/%2E%2e/admin",
        "https://rag.example.com/v1/.%2e/admin",
        "https://rag.example.com/v1%2fadmin",
        "https://rag.example.com/v1%2Fadmin",
        "https://rag.example.com/v1%5cadmin",
        "https://rag.example.com/v1%5C..%5Cadmin",
    ],
)
def test_a_percent_encoded_dot_slash_or_backslash_is_refused_in_any_case(url: str) -> None:
    with pytest.raises(
        UrlPolicyError, match=re.escape("percent-encoded '.', '/' or '\\' in its path (")
    ):
        check_target_url(url)


def test_a_double_encoded_dot_is_refused_once_decoded() -> None:
    with pytest.raises(UrlPolicyError, match="in its path once decoded"):
        check_target_url("https://rag.example.com/v1/%252e%252e/admin")


def test_the_message_names_what_it_checked() -> None:
    with pytest.raises(UrlPolicyError, match=r"^RAG_X entry 'ftp://h' must start"):
        check_target_url("ftp://h", what="RAG_X entry 'ftp://h'")


# --------------------------------------------------------------------- normalisation


def test_scheme_and_host_are_lowercased_and_the_default_port_made_explicit() -> None:
    url = check_target_url("HTTPS://RAG.Example.COM/V1/Ask")
    assert (url.scheme, url.host, url.port, url.path) == (
        "https",
        "rag.example.com",
        443,
        "/V1/Ask",
    )
    assert check_target_url("http://rag.example.com/").port == 80
    assert str(check_target_url("http://rag.example.com")) == "http://rag.example.com:80/"


def test_a_trailing_dot_on_the_host_is_dropped_and_the_url_as_written_is_kept() -> None:
    url = check_target_url("https://rag.example.com./v1/ask")
    assert url.host == "rag.example.com"
    assert url.url == "https://rag.example.com./v1/ask"  # what is sent


def test_an_explicit_default_port_normalises_to_the_same_url() -> None:
    explicit = check_target_url("https://rag.example.com:443/v1/ask")
    implicit = check_target_url("https://rag.example.com/v1/ask")
    assert (explicit.origin, explicit.path) == (implicit.origin, implicit.path)
    assert explicit.shown == implicit.shown == "https://rag.example.com/v1/ask"


def test_an_international_host_is_compared_in_its_idna_form() -> None:
    assert check_target_url("https://münchen.example/ask").host == "xn--mnchen-3ya.example"


def test_an_ipv6_host_is_unbracketed_and_shown_bracketed() -> None:
    url = check_target_url("http://[::1]:8000/ask")
    assert (url.host, url.port, url.shown) == ("::1", 8000, "http://[::1]:8000/ask")


def test_the_path_is_compared_decoded_once() -> None:
    url = check_target_url("https://rag.example.com/v%31/ask")
    assert (url.path, url.raw_path) == ("/v1/ask", "/v%31/ask")


# ------------------------------------------------------------------------ allowlist

ALLOW = "https://rag.example.com/v1, http://127.0.0.1:8000 ,,  https://kb.example.com/api/"


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://rag.example.com/v1", True),
        ("https://rag.example.com/v1/ask", True),
        ("https://rag.example.com/v1/", True),
        ("https://rag.example.com/v1admin", False),  # a prefix, not on a segment boundary
        ("https://rag.example.com/v2/ask", False),
        ("https://rag.example.com/", False),
        ("https://rag.example.com/V1/ask", False),  # paths are case-sensitive
        ("https://rag.example.com./v1/ask", True),  # a trailing-dot host
        ("https://RAG.example.com/v1/ask", True),
        ("https://rag.example.com:443/v1/ask", True),  # an explicit default port
        ("https://rag.example.com:8443/v1/ask", False),
        ("http://rag.example.com/v1/ask", False),  # another scheme (and port)
        ("http://rag.example.com:443/v1/ask", False),  # the same host and port, another scheme
        ("https://evil.rag.example.com/v1/ask", False),
        ("https://rag.example.com.evil.example/v1/ask", False),
        ("https://rag.example.com/v%31/ask", True),  # decoded, it is /v1/ask
        ("http://127.0.0.1:8000/", True),  # an entry with no path allows the origin
        ("http://127.0.0.1:8000/anything/at/all", True),
        ("http://127.0.0.1/ask", False),
        ("http://localhost:8000/ask", False),  # names are compared, never resolved
        ("https://kb.example.com/api", True),  # an entry's trailing slash is ignored
        ("https://kb.example.com/api/search", True),
        ("https://kb.example.com/apix", False),
    ],
)
def test_the_allowlist_matches_scheme_host_and_port_exactly_and_the_path_on_segments(
    url: str, allowed: bool
) -> None:
    assert (allowed_by(url, parse_allowlist(ALLOW)) is not None) is allowed


@pytest.mark.parametrize(
    "url",
    [
        "https://rag.example.com/v1/../admin",
        "https://rag.example.com/v1/%2e%2e/admin",
        "https://rag.example.com/v1/%2E%2E/admin",
        "https://rag.example.com/v1/..%2fadmin",
    ],
)
def test_a_path_that_would_climb_out_of_an_allowed_prefix_is_refused_not_matched(
    url: str,
) -> None:
    with pytest.raises(UrlPolicyError):
        allowed_by(url, parse_allowlist(ALLOW))


def test_an_entry_with_a_trailing_dot_or_default_port_matches_the_plain_url() -> None:
    allowlist = parse_allowlist(["https://rag.example.com.:443/v1"])
    assert allowed_by("https://rag.example.com/v1/ask", allowlist) == allowlist[0]


def test_the_allowlist_skips_blank_entries_and_refuses_a_bad_one_naming_it() -> None:
    assert [str(e) for e in parse_allowlist(ALLOW)] == [
        "https://rag.example.com:443/v1",
        "http://127.0.0.1:8000/",
        "https://kb.example.com:443/api/",
    ]
    assert parse_allowlist("") == () == parse_allowlist(" , ")
    with pytest.raises(
        UrlPolicyError, match=r"RAG_CRUCIBLE_API_TARGET_URLS entry 'https://h/v1\?x=1'"
    ):
        parse_allowlist("https://ok.example.com, https://h/v1?x=1")
    with pytest.raises(UrlPolicyError, match="segment"):
        parse_allowlist("https://h/v1/../")


def test_allowed_by_takes_a_checked_url_too() -> None:
    url = check_target_url("https://rag.example.com/v1/ask")
    assert isinstance(url, TargetUrl)
    assert allowed_by(url, parse_allowlist(ALLOW)) is not None
    assert allowed_by(url, ()) is None


# ----------------------------------------------------------------------- disclosure


@pytest.mark.parametrize(
    ("url", "locality", "asks"),
    [
        ("http://127.0.0.1:8000/ask", "loopback", False),
        ("http://localhost:8000/ask", "loopback", False),
        ("http://localhost.:8000/ask", "loopback", False),
        ("http://[::1]:8000/ask", "loopback", False),
        ("http://10.1.2.3/ask", "private_network", False),
        ("https://rag.example.com/v1/ask", "remote", True),
        ("http://rag/ask", "unknown", True),  # a name with no dot
    ],
)
def test_loopback_does_not_ask_and_remote_and_unknown_do(
    url: str, locality: str, asks: bool
) -> None:
    assert target_locality(url, {}) == locality
    assert asks_before_sending(url, {}) is asks


def test_a_loopback_target_behind_a_remote_proxy_is_remote_unless_no_proxy_names_it() -> None:
    proxied = {"HTTP_PROXY": "http://proxy.example.com:3128"}
    assert target_locality("http://127.0.0.1:8000/ask", proxied) == "remote"
    assert asks_before_sending("http://127.0.0.1:8000/ask", proxied)
    exempt = {**proxied, "NO_PROXY": "127.0.0.1"}
    assert target_locality("http://127.0.0.1:8000/ask", exempt) == "loopback"
    assert not asks_before_sending("http://127.0.0.1:8000/ask", exempt)


def test_importing_the_url_policy_loads_neither_httpx_nor_the_index() -> None:
    probe = (
        "import json, sys\n"
        "import rag_crucible.targets.urlpolicy\n"
        "print(json.dumps(sorted(m for m in ('httpx', 'faiss', 'numpy', 'torch', "
        "'rag_crucible.dataflow') if m in sys.modules)))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, timeout=120, check=True
    )
    assert json.loads(out.stdout) == []
