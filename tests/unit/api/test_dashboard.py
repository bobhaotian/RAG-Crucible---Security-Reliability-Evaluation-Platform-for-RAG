"""The dashboard build is served at / by create_app, after every API route,
and only when its directory holds an index.html; `serve` says where it is, or
how to get it."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import rag_crucible.api.main as api_main
from rag_crucible.api.main import create_app
from rag_crucible.cli import app as cli_app

REPO_ROOT = Path(__file__).resolve().parents[3]
PAGE = '<!doctype html><title>dashboard</title><script src="/assets/app.js"></script>'


def _build(directory: Path, *, index: bool = True) -> Path:
    """A dashboard build as `make dashboard-build` lays it out."""
    (directory / "assets").mkdir(parents=True)
    (directory / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (directory / "favicon.svg").write_text("<svg/>", encoding="utf-8")
    if index:
        (directory / "index.html").write_text(PAGE, encoding="utf-8")
    return directory


def _client(tmp_path: Path, dashboard: Path) -> TestClient:
    return TestClient(create_app(db_path=tmp_path / "crucible.db", dashboard_dir=dashboard))


def test_the_page_and_its_files_are_served(tmp_path: Path) -> None:
    client = _client(tmp_path, _build(tmp_path / "dash"))

    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert page.text == PAGE
    # The dashboard keeps the run it shows in the query string.
    assert client.get("/?run=r1&drill=security").text == PAGE
    assert client.head("/").status_code == 200
    assert client.get("/assets/app.js").text == "console.log(1)"
    assert client.get("/favicon.svg").text == "<svg/>"


def test_the_api_keeps_its_routes(tmp_path: Path) -> None:
    # A build entry named like an API route shadows nothing: the routes come first.
    dashboard = _build(tmp_path / "dash")
    (dashboard / "health").write_text("not the API", encoding="utf-8")
    (dashboard / "runs").mkdir()
    (dashboard / "runs" / "r1").write_text("not the API", encoding="utf-8")
    client = _client(tmp_path, dashboard)

    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/runs").json() == []
    assert client.get("/runs/r1").json() == {"detail": "no run r1"}
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/" not in schema["paths"]
    assert "/runs" in schema["paths"]


def test_any_other_path_answers_as_before(tmp_path: Path) -> None:
    client = _client(tmp_path, _build(tmp_path / "dash"))

    for path in ("/elsewhere", "/assets/missing.js", "/runs/r1/missing"):
        response = client.get(path)
        assert response.status_code == 404, path
        assert response.json() == {"detail": "Not Found"}, path
    assert client.get("/runs/", follow_redirects=False).status_code == 307


@pytest.mark.parametrize("layout", ["absent", "no index.html"])
def test_nothing_is_served_without_an_index(tmp_path: Path, layout: str) -> None:
    dashboard = tmp_path / "dash"
    if layout == "no index.html":
        _build(dashboard, index=False)
    app = create_app(db_path=tmp_path / "crucible.db", dashboard_dir=dashboard)
    bare = create_app(db_path=tmp_path / "crucible.db", dashboard_dir=tmp_path / "none")
    client = TestClient(app)

    assert [getattr(r, "path", None) for r in app.routes] == [
        getattr(r, "path", None) for r in bare.routes
    ]
    for path in ("/", "/favicon.svg", "/assets/app.js"):
        assert client.get(path).status_code == 404, path
    assert client.get("/health").status_code == 200


def test_the_default_directory_is_the_packaged_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_main, "DASHBOARD_DIR", _build(tmp_path / "dash"))

    assert TestClient(create_app(db_path=tmp_path / "crucible.db")).get("/").text == PAGE


def _serve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *args: str) -> str:
    import uvicorn

    started: list[object] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: started.append(app))
    spec = REPO_ROOT / "specs" / "smoke-fake.yaml"
    served = CliRunner().invoke(
        cli_app, ["serve", "--spec", str(spec), "--db", str(tmp_path / "s.db"), *args]
    )
    assert served.exit_code == 0, served.output
    assert len(started) == 1
    return served.stderr


def test_serve_prints_the_dashboard_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_main, "DASHBOARD_DIR", _build(tmp_path / "dash"))

    assert "dashboard: http://127.0.0.1:8000/\n" in _serve(tmp_path, monkeypatch)
    assert "dashboard: http://[::1]:9000/\n" in _serve(
        tmp_path, monkeypatch, "--host", "::1", "--port", "9000"
    )


def test_serve_says_how_to_get_the_dashboard_when_it_is_not_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_main, "DASHBOARD_DIR", tmp_path / "none")

    stderr = _serve(tmp_path, monkeypatch)

    assert "dashboard: not in this install" in stderr
    assert "`make dashboard-build`" in stderr
    # An installed wheel does not read the checkout: it has to be built again.
    assert "build and install the wheel again" in stderr
    assert "`docker compose up`" in stderr
