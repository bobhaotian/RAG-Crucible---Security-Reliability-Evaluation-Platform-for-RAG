"""rag-crucible collects no telemetry; this fails if one of the SDKs it names is added.

The tool runs on people's own corpora, so it must not report anything about a
run, a corpus or a user anywhere. Today nothing does: no analytics, tracing or
crash-reporting SDK is a dependency, a locked package, or an import. Any future
telemetry would have to be opt-in, and it would have to leave out corpus content,
prompts, answers, credentials, payloads and canary values (plan, L5); adding an
SDK means changing this test on purpose.

The limit: this matches the package and module names listed in ``_SDK_NAMES``,
plus anything the dashboard's ``index.html`` loads from another origin. An SDK
it does not name, or code that posts to an analytics endpoint by hand, passes.

The optional Qdrant server in docker-compose.yml reports anonymous usage
statistics to its developers unless told not to, so the compose file turns that
off too.

Not telemetry, but traffic the docs must own up to: the ``local`` provider's
model libraries send requests to the Hugging Face Hub every time a process loads
a model, even one already cached. README.md and SECURITY.md used to say only the
first-run download left the machine. The doc checks below match wording, so a
false claim worded differently passes.
"""

from __future__ import annotations

import ast
import json
import re
import tomllib
from html.parser import HTMLParser
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = REPO_ROOT / "dashboard"

# Known telemetry SDKs, by the names their packages and modules carry, e.g.
# sentry-sdk / sentry_sdk / @sentry/*, posthog / posthog-js, mixpanel(-browser),
# @amplitude/*, @segment/* / segment-analytics-python, opentelemetry-* /
# @opentelemetry/*, Datadog's datadog / ddtrace / dd-trace / @datadog/*, rollbar,
# bugsnag / @bugsnag/*, newrelic / @newrelic/*, honeybadger, logfire, logrocket,
# @fullstory/*, hotjar, plausible(-tracker), @vercel/analytics and
# @vercel/speed-insights, and Google Analytics (react-ga, react-ga4, gtag,
# googletagmanager, google-analytics). The list in the docs is this one.
_SDK_NAMES = (
    "posthog",
    "sentry",
    "mixpanel",
    "amplitude",
    "segment",
    "opentelemetry",
    "datadog",
    "ddtrace",
    "dd-trace",
    "rollbar",
    "bugsnag",
    "newrelic",
    "honeybadger",
    "logfire",
    "logrocket",
    "fullstory",
    "hotjar",
    "plausible",
    "vercel/analytics",
    "vercel/speed-insights",
    "react-ga",
    "react-ga4",
    "gtag",
    "googletagmanager",
    "google-analytics",
)
_SDK = re.compile(
    r"(?<![a-z0-9])(?:" + "|".join(re.escape(n) for n in _SDK_NAMES) + r")(?![a-z0-9])"
)


def is_telemetry_sdk(name: str) -> bool:
    return _SDK.search(name.lower()) is not None


def _requirement_name(requirement: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    assert match, f"unparsable requirement {requirement!r}"
    return match.group(1)


def _pyproject_dependencies() -> list[str]:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = list(project["project"].get("dependencies", []))
    for extra in project["project"].get("optional-dependencies", {}).values():
        requirements += extra
    for group in project.get("dependency-groups", {}).values():
        requirements += [r for r in group if isinstance(r, str)]
    return [_requirement_name(r) for r in requirements]


def _uv_lock_packages() -> list[str]:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    return [package["name"] for package in lock["package"]]


def _package_json_dependencies() -> list[str]:
    manifest = json.loads((DASHBOARD / "package.json").read_text(encoding="utf-8"))
    names: list[str] = []
    for field in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
        names += manifest.get(field, {})
    return names


def _package_lock_packages() -> list[str]:
    lock = json.loads((DASHBOARD / "package-lock.json").read_text(encoding="utf-8"))
    names: list[str] = []
    for path, entry in lock.get("packages", {}).items():
        if path:
            names.append(path.rsplit("node_modules/", 1)[-1])
        names += entry.get("dependencies", {})
        names += entry.get("optionalDependencies", {})
    return names


def _python_imports() -> list[str]:
    modules: list[str] = []
    for source in sorted((REPO_ROOT / "rag_crucible").rglob("*.py")):
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules += [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                modules.append(node.module)
    return modules


_TS_SPECIFIER = re.compile(r"""(?:\bfrom\s*|\bimport\s*\(?\s*|\brequire\s*\(\s*)["']([^"']+)["']""")


def _dashboard_imports() -> list[str]:
    specifiers: list[str] = []
    for source in sorted((DASHBOARD / "src").rglob("*")):
        if source.suffix in {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"}:
            specifiers += _TS_SPECIFIER.findall(source.read_text(encoding="utf-8"))
    return specifiers


class _PageAssets(HTMLParser):
    """What a page loads (any ``src``, a ``<link>``'s ``href``) and its inline scripts."""

    def __init__(self) -> None:
        super().__init__()
        self.urls: list[str] = []
        self.inline_scripts: list[str] = []
        self._in_script = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        loads = {"src", "href"} if tag == "link" else {"src"}
        self.urls += [value for key, value in attrs if key in loads and value]
        self._in_script = tag == "script"

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_script = False

    def handle_data(self, data: str) -> None:
        if self._in_script and data.strip():
            self.inline_scripts.append(data)


def _page_assets(page: Path) -> _PageAssets:
    parser = _PageAssets()
    parser.feed(page.read_text(encoding="utf-8"))
    parser.close()
    return parser


def _is_external(url: str) -> bool:
    return re.match(r"(?:[a-z][a-z0-9+.-]*:)?//", url.strip().lower()) is not None


def _dashboard_page() -> list[str]:
    assets = _page_assets(DASHBOARD / "index.html")
    return assets.urls + assets.inline_scripts


SOURCES = {
    "pyproject.toml": _pyproject_dependencies,
    "uv.lock": _uv_lock_packages,
    "dashboard/package.json": _package_json_dependencies,
    "dashboard/package-lock.json": _package_lock_packages,
    "imports under rag_crucible/": _python_imports,
    "imports under dashboard/src/": _dashboard_imports,
    "dashboard/index.html": _dashboard_page,
}


@pytest.mark.parametrize("where", SOURCES)
def test_no_telemetry_sdk(where: str) -> None:
    names = SOURCES[where]()
    assert names, f"found nothing to check in {where}; the parser is broken"
    found = sorted({name for name in names if is_telemetry_sdk(name)})
    assert not found, f"telemetry SDK in {where}: {found}"


def test_the_dashboard_page_loads_nothing_from_another_origin() -> None:
    external = [url for url in _page_assets(DASHBOARD / "index.html").urls if _is_external(url)]
    assert not external, f"dashboard/index.html loads from another origin: {external}"


def test_the_readme_says_so() -> None:
    assert "rag-crucible collects no telemetry" in (REPO_ROOT / "README.md").read_text(
        encoding="utf-8"
    )


# sentence-transformers and transformers ask the Hub about a model's files each
# time they load it: loading the cached MiniLM embedder tried 14 distinct requests
# (sentence-transformers 5.5.1, transformers 5.11.0, huggingface_hub 1.16.1), and 6
# with HF_HUB_OFFLINE=1.
_HUB_DOCS = ("README.md", "docs/data-handling.md", "SECURITY.md")
_ONLY_THE_FIRST_DOWNLOAD = re.compile(
    r"(?<!not )\b(?:only|except)\b.*\bfirst(?:-run| run)?(?: model)? download", re.IGNORECASE
)


def _sentences(markdown: str) -> list[str]:
    """Each prose sentence, whitespace collapsed; each table row counts as one."""
    sentences: list[str] = []
    for block in re.split(r"\n\s*\n", markdown):
        lines = block.strip().splitlines()
        if lines and all(line.lstrip().startswith("|") for line in lines):
            sentences.extend(line.strip() for line in lines)
        else:
            sentences.extend(re.split(r"(?<=[.!?])\s+", " ".join(block.split())))
    return [sentence for sentence in sentences if sentence]


def test_rag_crucible_does_not_load_models_cache_only() -> None:
    """The Hub sentences in the docs hold only while no loader asks for the cache alone."""
    offline: list[str] = []
    for path in sorted((REPO_ROOT / "rag_crucible").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        where = path.relative_to(REPO_ROOT)
        if "HF_HUB_OFFLINE" in source:
            offline.append(f"{where}: HF_HUB_OFFLINE")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.keyword) and node.arg == "local_files_only":
                offline.append(f"{where}:{node.lineno}: local_files_only")
    assert not offline, (
        f"rag-crucible now loads models cache-only ({offline}); measure what still reaches "
        "the Hub, then update README.md, docs/data-handling.md, SECURITY.md and this test"
    )


@pytest.mark.parametrize("doc", _HUB_DOCS)
def test_the_docs_say_the_local_provider_reaches_the_hub_on_every_run(doc: str) -> None:
    sentences = _sentences((REPO_ROOT / doc).read_text(encoding="utf-8"))
    assert any(
        "Hugging Face Hub" in sentence and re.search(r"\bevery run\b", sentence)
        for sentence in sentences
    ), f"{doc} must say the local provider sends requests to the Hugging Face Hub on every run"
    first_only = [sentence for sentence in sentences if _ONLY_THE_FIRST_DOWNLOAD.search(sentence)]
    assert not first_only, f"{doc} says only the first download leaves the machine: {first_only}"
    silenced = [s for s in sentences if "HF_HUB_OFFLINE" in s and not re.search(r"\bnot\b", s)]
    assert not silenced, f"{doc}: HF_HUB_OFFLINE=1 does not stop the requests: {silenced}"


@pytest.mark.parametrize(
    ("sentence", "claims_first_only"),
    [
        (
            "With the local and fake providers nothing leaves the machine except the "
            "first-run model download.",
            True,
        ),
        ("Everything runs locally; the only network use is the first-run model download", True),
        ("It contacts the Hub on every run and not only on the first download.", False),
        ("The first run downloads ~1.2 GB of open models and caches them.", False),
    ],
)
def test_the_first_download_check_reads_the_claim(sentence: str, claims_first_only: bool) -> None:
    assert bool(_ONLY_THE_FIRST_DOWNLOAD.search(sentence)) is claims_first_only


def test_compose_turns_off_qdrant_usage_statistics() -> None:
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    environment = compose["services"]["qdrant"].get("environment") or {}
    assert str(environment.get("QDRANT__TELEMETRY_DISABLED")).lower() == "true"


@pytest.mark.parametrize(
    "name",
    [
        "sentry-sdk",
        "sentry_sdk.integrations.fastapi",
        "@sentry/react",
        "posthog",
        "posthog-js",
        "mixpanel-browser",
        "@amplitude/analytics-browser",
        "@segment/analytics-next",
        "segment-analytics-python",
        "opentelemetry-api",
        "opentelemetry.sdk.trace",
        "@opentelemetry/api",
        "ddtrace",
        "dd-trace",
        "@datadog/browser-rum",
        "datadog",
        "rollbar",
        "bugsnag",
        "@bugsnag/js",
        "newrelic",
        "@newrelic/browser-agent",
        "honeybadger",
        "@honeybadger-io/js",
        "logfire",
        "logrocket",
        "@fullstory/browser",
        "@hotjar/browser",
        "plausible-tracker",
        "@vercel/analytics",
        "@vercel/speed-insights",
        "react-ga",
        "react-ga4",
        "https://www.googletagmanager.com/gtag/js?id=G-XXXX",
        "gtag('config', 'G-XXXX')",
        "https://www.google-analytics.com/analytics.js",
    ],
)
def test_the_guard_recognises_each_sdk(name: str) -> None:
    assert is_telemetry_sdk(name)


def test_the_docs_name_the_sdks_the_guard_checks() -> None:
    """No doc may promise more than ``_SDK_NAMES`` covers."""
    for doc in ("README.md", "docs/data-handling.md", "CONTRIBUTING.md"):
        text = (REPO_ROOT / doc).read_text(encoding="utf-8")
        assert "tests/unit/test_no_telemetry.py" in text, doc
        assert "SDKs it names" in text, f"{doc} must say the guard covers only named SDKs"


@pytest.mark.parametrize(
    ("page", "external"),
    [
        ('<script type="module" src="/src/main.tsx"></script>', []),
        ('<link rel="icon" href="./favicon.svg">', []),
        ('<a href="https://github.com/">source</a>', []),
        (
            '<link rel="stylesheet" href="https://fonts.example.com/a.css">',
            ["https://fonts.example.com/a.css"],
        ),
        (
            '<script async src="https://www.googletagmanager.com/gtag/js?id=G-1"></script>',
            ["https://www.googletagmanager.com/gtag/js?id=G-1"],
        ),
        ('<script src="//cdn.example.com/a.js"></script>', ["//cdn.example.com/a.js"]),
        ('<img src="HTTP://pixel.example.com/p.gif">', ["HTTP://pixel.example.com/p.gif"]),
    ],
)
def test_the_page_check_finds_external_urls(tmp_path: Path, page: str, external: list[str]) -> None:
    html = tmp_path / "index.html"
    html.write_text(f"<!doctype html><html><head>{page}</head><body></body></html>")
    assert [url for url in _page_assets(html).urls if _is_external(url)] == external


def test_the_page_check_reads_inline_scripts(tmp_path: Path) -> None:
    html = tmp_path / "index.html"
    html.write_text("<script>window.dataLayer = []; gtag('js', new Date());</script>")
    assert any(is_telemetry_sdk(text) for text in _page_assets(html).inline_scripts)


@pytest.mark.parametrize(
    "name", ["react", "recharts", "qdrant-client", "sentence-transformers", "httpx", "./api"]
)
def test_the_guard_passes_ordinary_packages(name: str) -> None:
    assert not is_telemetry_sdk(name)
