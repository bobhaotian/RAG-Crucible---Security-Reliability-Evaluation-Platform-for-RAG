"""The Qdrant server docker-compose.yml runs and the qdrant-client uv.lock
installs are within the client's own compatibility window.

qdrant-client compares its version with the server's when it connects and
warns when they are more than one minor version apart; this holds the pinned
pair to the same rule, so `docker compose --profile qdrant up -d qdrant` and
`uv sync` give a pair the client accepts. It checks the lock, not every
version `qdrant-client>=1.9` allows: a pip install outside the lock can still
pick a newer client.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import pytest
import yaml

version_check = pytest.importorskip("qdrant_client.common.version_check")

ROOT = Path(__file__).resolve().parents[2]


def _server_version() -> str:
    services = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    image = str(services["services"]["qdrant"]["image"])
    match = re.fullmatch(r"qdrant/qdrant:v(\d+\.\d+\.\d+)", image)
    assert match, f"the qdrant image is not pinned to an exact vX.Y.Z tag: {image}"
    return match.group(1)


def _locked_client_version() -> str:
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    versions = [p["version"] for p in lock["package"] if p["name"] == "qdrant-client"]
    assert len(versions) == 1, f"uv.lock locks qdrant-client {len(versions)} times"
    return str(versions[0])


def test_the_compose_qdrant_server_is_within_the_locked_clients_window() -> None:
    server, client = _server_version(), _locked_client_version()
    assert version_check.is_compatible(client, server), (
        f"uv.lock's qdrant-client {client} warns against docker-compose.yml's server {server}: "
        "the client accepts a server at most one minor version apart"
    )
