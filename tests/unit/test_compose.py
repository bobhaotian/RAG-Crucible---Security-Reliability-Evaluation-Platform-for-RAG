"""The compose stack is trusted-local: no published port listens beyond loopback."""

from __future__ import annotations

from pathlib import Path

import yaml

COMPOSE = Path(__file__).resolve().parents[2] / "docker-compose.yml"


def test_every_published_port_binds_the_loopback_interface_only() -> None:
    services = yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]
    published = {
        name: [str(port) for port in service.get("ports", [])] for name, service in services.items()
    }

    assert any(published.values()), "the stack publishes no port; update this test"
    for name, ports in published.items():
        for port in ports:
            assert port.startswith("127.0.0.1:"), f"{name} publishes {port} on every interface"
