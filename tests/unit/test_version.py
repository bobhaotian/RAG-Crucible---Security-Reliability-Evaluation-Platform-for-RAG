"""One version number: ``rag_crucible.__version__``, the one ``rag-crucible
version`` prints and every result records. The package metadata, the lock
file and the API's OpenAPI schema each carry it, and a release that bumps
one of them must bump them all (.github/workflows/release.yml's header)."""

from __future__ import annotations

import tomllib
from pathlib import Path

from fastapi.testclient import TestClient

from rag_crucible import __version__
from rag_crucible.api.main import create_app

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_pyproject_names_the_package_version() -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["version"] == __version__


def test_the_lock_file_names_the_package_version() -> None:
    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    (package,) = [p for p in lock["package"] if p["name"] == "rag-crucible"]
    assert package["version"] == __version__, "run `uv lock` after a version bump"


def test_the_openapi_schema_names_the_package_version(tmp_path: Path) -> None:
    app = create_app(db_path=tmp_path / "crucible.db", dashboard_dir=tmp_path / "none")
    schema = TestClient(app).get("/openapi.json").json()
    assert schema["info"]["version"] == __version__
